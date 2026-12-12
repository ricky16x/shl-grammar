# SHL Spoken Grammar Scoring (PyTorch, CPU-only)

This pipeline predicts a spoken-English grammar score from **1 to 5** for an audio clip and its transcript. It uses frozen **wav2vec 2.0** and **BERT** encoders, trainable sequence layers on top of each, text-to-audio cross-attention, three-way gated fusion and an MLP head. It is built to the specification in `Instructions.pdf`.

| File | Purpose |
|---|---|
| `train.py` | Everything needed for training: audio I/O, transcript generation, `Dataset`/collate, model, optimizer, scheduler, metrics and checkpoints |
| `test.py` | Inference and evaluation. It imports the model and data components from `train.py` and writes `preds.csv` |
| `requirements.txt` | Python dependencies (CPU wheels) |
| `train_log.txt` | Full console output from the 6-epoch CPU training run |
| `Claude.txt` | Exported Claude Code session transcript |

## 1. Dataset structure (as found on disk)

```
dataset/
├── csvs/train.csv   # "filename","label"  -> 68 rows, labels 1.0–5.0 in 0.5 steps
├── csvs/test.csv    # "filename"          -> 32 rows, NO labels
├── audios/train/<filename>.wav   (68 files)
└── audios/test/<filename>.wav    (32 files)
```

* The mapping is `audios/<split>/<filename>.wav`. No files are missing and no IDs are duplicated within a CSV.
* The label distribution is skewed toward the middle: 25 × 3.0, 15 × 2.0, 12 × 2.5, and very few at 1.0, 1.5, 4.0, 4.5 or 5.0.
* **The audio is heterogeneous, unlike the "mono 16 kHz" description in the PDF.** 75 files are PCM WAV at 8, 16, 22.05, 44.1 or 48 kHz, and 9 of them are stereo. **25 files are AAC audio in an MP4 container with a `.wav` extension.** `load_audio` checks the file's magic bytes. RIFF files are read with `soundfile`; anything else is decoded with `ffmpeg`. Every clip is then down-mixed to mono and resampled to 16 kHz. Durations run from 23.8 to 61.0 s (mean 51.4 s).
* **No transcripts are provided.** The text stream needs one, so `train.py` generates transcripts once by greedy CTC decoding with the same frozen checkpoint (`facebook/wav2vec2-base-960h`, which has a CTC head). They are cached in `cache/transcripts_<split>_<model>.csv`, which is Git-ignored. CTC output is verbatim (no grammar "correction" as in seq2seq ASR), which suits grammar scoring. If you have human transcripts, put them in that CSV (`sample_id,transcript`) and they will be used instead.
* `audio_160` appears in both `train.csv` and `test.csv`, but the two are **different recordings** (different format, duration and hash). Transcript caches are keyed per split, so they never collide.
* **Train/validation split:** no split is predefined, so `train.csv` is split deterministically, **80/20 with seed 42 (54 / 14)**. IDs are grouped by base ID (for example `audio_369` and `audio_369_2`) so that related clips cannot leak across the split. Groups are sorted by label with a seeded tie-break and sampled at even intervals, so validation covers the whole score range. `test.csv` is used only for inference; no test split is invented from the labelled data.

## 2. Model architecture

| Block | Implementation |
|---|---|
| Audio encoder | `facebook/wav2vec2-base-960h`, **frozen** (`requires_grad=False`, always in `eval()`). It runs on each clip without padding, because the base model's group-norm feature extractor would otherwise leak padding into real frames |
| Audio stream | Softmax-weighted sum of all 13 hidden states (one learnable scalar per layer) → `Linear(768→d)` → `TransformerEncoderLayer(d, 4 heads)` with a frame key-padding mask → masked attention pooling → **a** |
| Text encoder | `bert-base-uncased`, **frozen** |
| Text stream | Softmax-weighted sum of all 13 hidden states → `Linear(768→d)` → **BiGRU** (`d/2` per direction) on `pack_padded_sequence`, so padding influences neither direction → [masked mean ; masked max] → `Linear(2d→d)` → **t** |
| Cross-modal | `MultiheadAttention(d, 4)`: Q = GRU token sequence, K = V = audio frame sequence, with the audio key-padding mask → residual + LayerNorm → masked mean over valid tokens → **c** |
| Fusion | `Linear(3d→3d)` on `[a;t;c]`, reshaped to `[B,3,d]` → softmax over the **3 sources for each dimension** → `Σ wᵢ·sourceᵢ` |
| Head | `Linear(d,d) → GELU → Dropout → Linear(d,1)`; **score = 1 + 4·sigmoid(logit)** |

**How predictions stay in 1–5:** the sigmoid maps the logit to (0, 1), and scaling by 4 and shifting by 1 maps that to (1, 5), or exactly 1 or 5 when float32 saturates. The bound holds for any input, and unlike hard clamping it never zeroes the gradient. The default `d` is 256 (`--model_dim`).

Parameter counts: 203,853,952 frozen and 2,531,868 trainable at `d=256` (both are printed at startup).

## 3. Training setup

* **Loss:** `λ_L1·L1 + λ_MSE·MSE`, with defaults `--lambda_l1 0.5 --lambda_mse 0.5`. MSE matches the RMSE metric and penalises large misses. L1 is robust to the half-point rater noise visible in the labels. Weighting them equally keeps the total on the same scale as each term.
* **Optimizer:** AdamW with weight decay 0.01. Biases, LayerNorm parameters and layer-weight scalars get no decay. There are exactly **4 groups**, all printed at startup:
  `seq_decay` / `seq_no_decay` (projections, Transformer layer, attention pooling, GRU, cross-attention and its LayerNorm), lr `--lr_sequence 1e-5`;
  `head_decay` / `head_no_decay` (layer-mix scalars, fusion gate, MLP head), lr `--lr_head 1e-3`.
  The low sequence learning rate limits overfitting of the roughly 1.9 M-parameter sequence stack on only 54 training clips. The small head (scalars, gate, MLP) needs a higher rate to move within a few epochs. With very few epochs, `--lr_sequence 1e-4` is worth trying.
* **Schedule:** linear warmup over `--warmup_ratio` (default 0.1) of the total steps, then cosine decay to 0. Total steps = epochs × batches per epoch, and the scheduler is stepped once after every `optimizer.step()`.
* **Gradient clipping:** `--grad_clip 1.0`. The pre-clip gradient norm is printed for every step, and the mean and last value for every epoch.
* **Augmentation (training only):** random gain in U(−6, +6) dB, then Gaussian noise at an SNR drawn from U(15, 30) dB, applied after truncation. Each sample uses its own `torch.Generator` seeded from `(seed, epoch, sample index)`. The draws are therefore reproducible, differ every epoch, and never repeat across `--num_workers 2` workers. `worker_init_fn` also seeds Python and NumPy in each worker. Validation and test datasets are built with `train=False`, so no augmentation is applied there.
* **Order of data processing (per the spec):** read from disk → mono → 16 kHz → truncate to the first `--max_audio_sec` → augmentation (training only) → wav2vec normalisation (zero mean, unit variance over the un-padded signal). Batches are padded dynamically and carry audio and text masks.
* **Metrics:** Pearson r and RMSE, computed over **all** validation predictions at once rather than averaged per batch. Pearson is reported as `nan` when it is undefined (fewer than 2 samples or constant predictions).

## 4. Installation (CPU only)

```bash
python3 -m venv ~/.venvs/shl-grammar          # keep the venv outside the repo
source ~/.venvs/shl-grammar/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
sudo apt install ffmpeg                        # needed for the MP4/AAC files
```

Pretrained weights (about 1 GB in total) download on first use into the standard Hugging Face cache (`~/.cache/huggingface`), outside the repository.

## 5. Training (CPU)

```bash
python train.py --dataset_dir ./dataset --device cpu
# all options:
python train.py --dataset_dir ./dataset --device cpu --epochs 10 --batch_size 4 \
  --lr_sequence 1e-5 --lr_head 1e-3 --lambda_l1 0.5 --lambda_mse 0.5 \
  --max_audio_sec 30 --warmup_ratio 0.1 --num_workers 2 --seed 42 \
  --model_dim 256 --checkpoint_dir checkpoints
```

`--device` accepts only `cpu`. CUDA is hidden through `CUDA_VISIBLE_DEVICES=""` before torch is imported, so it is never initialised. The first run also transcribes the audio (measured: about 8 min for the 68 training clips and about 4.5 min for the 32 test clips on a 12-core CPU) and caches the result.

At startup the script prints the device, dataset and split sizes, frozen and trainable parameter counts, the 4 optimizer groups (lr, weight decay, sizes) and the schedule. For each epoch it prints train L1, MSE and total loss, the gradient norm, validation Pearson and RMSE, and the epoch time.

## 6. Inference / evaluation

```bash
# held-out validation split (labelled -> prints Pearson / RMSE)
python test.py --checkpoint checkpoints/best.pt --dataset_dir ./dataset --split val --output preds.csv
# provided test set (unlabelled -> true_score left empty, metrics reported as unavailable)
python test.py --checkpoint checkpoints/best.pt --dataset_dir ./dataset --split test --output preds_test.csv
```

Committed results from the final `best.pt`: [`preds.csv`](preds.csv) is the validation split (14 clips, with true scores), and [`preds_test.csv`](preds_test.csv) is the unlabelled test split (32 clips). `test.csv` has no labels, so `true_score` is empty there and no metric can be computed.

Each file has the columns `sample_id,true_score,predicted_score`, in the original CSV order (no shuffling; the script asserts this). Augmentation is disabled. `--max_audio_sec` defaults to the value used in training.

## 7. Checkpoints

`checkpoints/latest.pt` is written every epoch. `checkpoints/best.pt` is written whenever validation RMSE improves. Each checkpoint holds the model state dict (**trainable weights only**; the frozen encoders are re-loaded from the HF cache, so a checkpoint is about 30 MB, including the AdamW state, instead of about 800 MB), the optimizer and scheduler state dicts, the epoch, the full config, the best and current validation metrics, the seed, and the train/validation IDs. Checkpoints are loaded with `torch.load(..., map_location="cpu", weights_only=True)`, and loading fails if any non-encoder key is missing or unexpected.

## 8. Results (real CPU run)

The full console output is in [`train_log.txt`](train_log.txt). Command: `python train.py --dataset_dir ./dataset --device cpu --epochs 6`, all other arguments at their defaults. Hardware: Ryzen 5 5600H, about 4.8 min per epoch.

| Epoch | Train loss | Val Pearson | Val RMSE |
|---|---|---|---|
| 1 | 0.647 | 0.626 | 0.751 |
| 2 | 0.583 | 0.602 | 0.712 |
| 3 | 0.599 | 0.602 | 0.700 |
| 4 | 0.542 | 0.619 | 0.675 |
| 5 | 0.516 | 0.620 | 0.668 |
| 6 | 0.526 | 0.621 | **0.668** (best) |

Additional validation agreement (not required by the spec; this is regression, so accuracy and F1 only apply after rounding): exact match after rounding to the nearest 0.5 is 4/14, within ±0.5 is 9/14, within ±1.0 is 12/14, and MAE is 0.51.

For reference, always predicting the training mean (2.87) gives a validation RMSE of about 0.754. `test.py --split val` on `checkpoints/best.pt` reproduces Pearson 0.6205 and RMSE 0.6678 exactly. Predictions are still compressed toward the mean (2.47–2.99 on validation), which is expected with 54 training clips and only 84 optimizer steps. With only 14 validation clips, these numbers are noisy.

## 9. Data privacy and Git

`dataset/`, audio files, checkpoints (`*.pt` etc.), the transcript cache (`cache/`), virtual environments and model caches are all listed in `.gitignore`. `git check-ignore dataset/` confirms the dataset is excluded. The dataset is never modified.

## 10. Known limitations

* There are only 68 labelled clips (54 for training), so validation metrics on 14 clips are very noisy. Treat them as a smoke test, not as a measure of model quality.
* Transcripts are ASR output (wav2vec2-base-960h greedy CTC: no punctuation, some word errors on accented or spontaneous speech). These errors feed into the text stream.
* The spec puts normalisation after augmentation. As a result, the per-utterance wav2vec normalisation cancels most of the random-gain effect, and gain mainly changes the absolute noise level before normalisation. The order is kept because the spec requires it.
* The frozen wav2vec2 encoder runs clip by clip (no padding), which is exact but slower than batched inference. CPU time is dominated by the two frozen encoders. With the default `--max_audio_sec 30`, one epoch (54 training plus 14 validation clips) took about 5 min (307 s) on a Ryzen 5 5600H (6 cores / 12 threads). `--max_audio_sec 60` uses the full clips at roughly twice the cost.

## 11. AI assistance disclosure

This project was implemented with help from **Claude Code** (Anthropic), which inspected the dataset, wrote the code and ran the verification tests listed in the session. All outputs were checked by running them.

* Claude Code session (public link or exported transcript): [**`Claude.txt`**](Claude.txt)
