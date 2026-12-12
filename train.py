#!/usr/bin/env python3
"""SHL Spoken Grammar Scoring -- training script (CPU only).

Everything needed for training lives in this file: audio decoding, transcript
generation, the dataset / collate function, the multimodal model, the optimizer
and scheduler set-up, metrics and checkpoint utilities. ``test.py`` imports the
reusable pieces from here.

Model (see Instructions.pdf):
    wav2vec 2.0 (frozen) -> softmax layer mix -> Linear(d) -> TransformerEncoderLayer(4 heads)
        -> masked attention pooling                                   => audio vector a
    BERT (frozen) -> softmax layer mix -> Linear(d) -> packed BiGRU
        -> [masked mean ; masked max] -> Linear(d)                    => text vector t
    text tokens (Q) attend to audio frames (K, V) + residual + LayerNorm
        -> masked mean over text tokens                              => cross vector c
    3-way gated fusion (per-source, per-dimension softmax) -> MLP -> 1 + 4*sigmoid(.)
"""
import os

# CPU ONLY: hide every GPU from PyTorch *before* it is imported so CUDA is never
# initialised or selected, even on machines where it is available.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import csv
import math
import random
import re
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

DEVICE = torch.device("cpu")
TARGET_SR = 16_000
ID_COLUMN = "filename"
LABEL_COLUMN = "label"
SCORE_MIN, SCORE_MAX = 1.0, 5.0
DEFAULT_AUDIO_MODEL = "facebook/wav2vec2-base-960h"
DEFAULT_TEXT_MODEL = "bert-base-uncased"


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU) RNGs."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker its own, reproducible RNG streams.

    PyTorch already seeds each worker's torch RNG with ``base_seed + worker_id``
    (base_seed is drawn from the loader's seeded generator), so we derive the
    Python / NumPy seeds from it. The augmentation itself additionally uses a
    per-(seed, epoch, sample) generator (see ``GrammarDataset``), so draws never
    repeat across workers and do not depend on which worker loads a sample.
    """
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.set_num_threads(1)  # workers only decode/resample; avoid oversubscription


# --------------------------------------------------------------------------------------
# Metadata, splits, audio I/O
# --------------------------------------------------------------------------------------
def read_metadata(csv_path: str, require_labels: bool):
    """Return [(sample_id, score)] in original file order. Score is NaN if unlabeled."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if ID_COLUMN not in cols:
            raise ValueError(f"{csv_path}: expected column '{ID_COLUMN}', found {cols}")
        has_labels = LABEL_COLUMN in cols
        if require_labels and not has_labels:
            raise ValueError(f"{csv_path}: labels required but column '{LABEL_COLUMN}' missing")
        records, seen = [], set()
        for line_no, row in enumerate(reader, start=2):
            sid = (row[ID_COLUMN] or "").strip()
            if not sid:
                raise ValueError(f"{csv_path}:{line_no}: empty '{ID_COLUMN}'")
            if sid in seen:
                raise ValueError(f"{csv_path}:{line_no}: duplicate sample id '{sid}'")
            seen.add(sid)
            score = float("nan")
            if has_labels:
                try:
                    score = float(row[LABEL_COLUMN])
                except (TypeError, ValueError):
                    raise ValueError(f"{csv_path}:{line_no}: invalid label {row[LABEL_COLUMN]!r}")
                if not (SCORE_MIN <= score <= SCORE_MAX):
                    raise ValueError(f"{csv_path}:{line_no}: label {score} outside [1, 5]")
            records.append((sid, score))
    if not records:
        raise ValueError(f"{csv_path}: no samples")
    return records, has_labels


def check_audio_files(records, audio_dir):
    missing = [sid for sid, _ in records if not os.path.isfile(os.path.join(audio_dir, sid + ".wav"))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} audio file(s) missing in {audio_dir}: {missing[:10]}")


def speaker_group(sample_id: str) -> str:
    """IDs like 'audio_369_2' / 'audio_369' share a base id; keep them in one split."""
    m = re.match(r"^(.*?_\d+)(?:_\d+)?$", sample_id)
    return m.group(1) if m else sample_id


def split_train_val(records, val_ratio: float, seed: int):
    """Deterministic, label-stratified, group-aware train/validation split.

    Groups (base ids) are sorted by mean label with a seeded random tie-break, then
    ``n_val`` groups are taken at evenly spaced positions (systematic sampling), so the
    validation set covers the whole score range. Groups never straddle the split.
    Original CSV order is preserved inside each subset.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("--val_ratio must be in (0, 1)")
    groups = {}
    for sid, score in records:
        groups.setdefault(speaker_group(sid), []).append(score)
    rng = random.Random(seed)
    keys = sorted(groups)  # deterministic starting order
    tiebreak = {k: rng.random() for k in keys}
    order = sorted(keys, key=lambda k: (float(np.mean(groups[k])), tiebreak[k]))
    n_val = max(1, round(len(order) * val_ratio))
    stride = len(order) / n_val
    offset = rng.random() * stride
    val_groups = {order[min(len(order) - 1, int(offset + i * stride))] for i in range(n_val)}
    train = [r for r in records if speaker_group(r[0]) not in val_groups]
    val = [r for r in records if speaker_group(r[0]) in val_groups]
    assert not {speaker_group(s) for s, _ in train} & {speaker_group(s) for s, _ in val}
    return train, val


def _ffmpeg_decode(path: str, max_sec):
    """Decode any container ffmpeg understands (e.g. AAC/MP4 mislabelled as .wav)
    to mono float32 at 16 kHz."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"{path} is not a RIFF/WAV file and ffmpeg is not installed to decode it")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path]
    if max_sec:
        cmd += ["-t", str(max_sec)]
    cmd += ["-vn", "-ac", "1", "-ar", str(TARGET_SR), "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {proc.stderr.decode(errors='replace')[:300]}")
    return torch.from_numpy(np.frombuffer(proc.stdout, dtype=np.float32).copy()), TARGET_SR


def load_audio(path: str, max_sec=None) -> torch.Tensor:
    """Read a file from disk -> mono float32 waveform at 16 kHz, truncated to the first
    ``max_sec`` seconds. Only the needed frames are read."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Audio file not found: {path}")
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic in (b"RIFF", b"RIFX", b"RF64", b"fLaC", b"OggS"):
        sr = sf.info(path).samplerate
        frames = -1 if not max_sec else int(math.ceil(max_sec * sr))
        data, sr = sf.read(path, frames=frames, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data).mean(dim=1)  # [N, C] -> mono [N]
    else:  # ~25% of the provided ".wav" files are actually AAC in an MP4 container
        wav, sr = _ffmpeg_decode(path, max_sec)
    if sr != TARGET_SR:
        wav = AF.resample(wav, sr, TARGET_SR)
    if max_sec:
        wav = wav[: int(max_sec * TARGET_SR)]
    if wav.numel() < TARGET_SR // 10:
        raise ValueError(f"Audio too short or empty: {path} ({wav.numel()} samples)")
    if not torch.isfinite(wav).all():
        raise ValueError(f"Non-finite samples in {path}")
    return wav.contiguous()


def augment_waveform(wav: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Training-only augmentation, in the required order:
    1) random gain in [-6, +6] dB, 2) additive Gaussian noise at SNR in [15, 30] dB."""
    gain_db = torch.empty(1).uniform_(-6.0, 6.0, generator=gen).item()
    wav = wav * (10.0 ** (gain_db / 20.0))
    snr_db = torch.empty(1).uniform_(15.0, 30.0, generator=gen).item()
    signal_power = wav.pow(2).mean().clamp_min(1e-10)
    noise_std = torch.sqrt(signal_power / (10.0 ** (snr_db / 10.0)))
    return wav + torch.randn(wav.shape, generator=gen) * noise_std


def preprocess_waveform(wav: torch.Tensor) -> torch.Tensor:
    """wav2vec 2.0 input normalisation (zero mean / unit variance per utterance), computed
    on the un-padded signal so padding never affects the statistics."""
    return (wav - wav.mean()) / torch.sqrt(wav.var(unbiased=False) + 1e-7)


# --------------------------------------------------------------------------------------
# Transcripts (the dataset ships no transcripts -> CTC ASR with the frozen wav2vec 2.0)
# --------------------------------------------------------------------------------------
def transcript_cache_path(cache_dir, split_name, asr_model):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", asr_model).strip("-")
    return os.path.join(cache_dir, f"transcripts_{split_name}_{slug}.csv")


def get_transcripts(records, audio_dir, split_name, cache_dir, asr_model):
    """Return {sample_id: transcript}. Transcripts are generated once with greedy CTC
    decoding of the full recording and cached in ``cache_dir`` (git-ignored). A user can
    also drop real transcripts into that CSV (columns: sample_id,transcript)."""
    path = transcript_cache_path(cache_dir, split_name, asr_model)
    cached = {}
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8") as f:
            cached = {r["sample_id"]: r["transcript"] for r in csv.DictReader(f)}
    missing = [sid for sid, _ in records if sid not in cached]
    if missing:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        print(f"[asr] transcribing {len(missing)} '{split_name}' file(s) with {asr_model} (CPU) ...")
        processor = Wav2Vec2Processor.from_pretrained(asr_model)
        asr = Wav2Vec2ForCTC.from_pretrained(asr_model).to(DEVICE).eval()
        t0 = time.time()
        with torch.no_grad():
            for i, sid in enumerate(missing, 1):
                wav = preprocess_waveform(load_audio(os.path.join(audio_dir, sid + ".wav")))
                ids = asr(wav.unsqueeze(0)).logits.argmax(-1)
                cached[sid] = processor.batch_decode(ids)[0].strip().lower()
                if i % 10 == 0 or i == len(missing):
                    print(f"[asr]   {i}/{len(missing)} ({time.time() - t0:.0f}s)")
        del asr
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "transcript"])
            for sid in sorted(cached):
                w.writerow([sid, cached[sid]])
    return {sid: cached[sid] for sid, _ in records}


# --------------------------------------------------------------------------------------
# Dataset + collate
# --------------------------------------------------------------------------------------
class GrammarDataset(Dataset):
    """Lazily reads each wav from disk in ``__getitem__`` (nothing is preloaded).

    Pipeline per sample: read -> mono -> resample to 16 kHz -> truncate to first
    ``max_audio_sec`` -> (train only) gain + noise augmentation -> normalisation.
    """

    def __init__(self, records, audio_dir, transcripts, max_audio_sec, train: bool, seed: int = 0):
        self.records = list(records)
        self.audio_dir = audio_dir
        self.transcripts = transcripts
        self.max_audio_sec = max_audio_sec
        self.train = train
        self.seed = seed
        self.epoch = 0
        check_audio_files(self.records, audio_dir)
        missing_text = [sid for sid, _ in self.records if sid not in transcripts]
        if missing_text:
            raise KeyError(f"No transcript for {missing_text[:10]}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        sid, score = self.records[idx]
        wav = load_audio(os.path.join(self.audio_dir, sid + ".wav"), self.max_audio_sec)
        if self.train:
            # Generator keyed on (seed, epoch, sample index): reproducible for a fixed seed,
            # different every epoch, and never shared between workers.
            state = np.random.SeedSequence([self.seed, self.epoch, idx]).generate_state(2)
            gen = torch.Generator().manual_seed(int(state[0]) << 32 | int(state[1]))
            wav = augment_waveform(wav, gen)
        wav = preprocess_waveform(wav)
        return {"sample_id": sid, "waveform": wav, "text": self.transcripts[sid],
                "score": float(score), "index": idx}


class Collator:
    """Dynamic padding of variable-length audio + tokenisation of transcripts."""

    def __init__(self, tokenizer, max_text_len: int = 512):
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len

    def __call__(self, batch):
        lengths = torch.tensor([b["waveform"].numel() for b in batch], dtype=torch.long)
        waveforms = pad_sequence([b["waveform"] for b in batch], batch_first=True)  # zero pad
        audio_mask = torch.arange(waveforms.size(1))[None, :] < lengths[:, None]  # True = real
        enc = self.tokenizer([b["text"] for b in batch], padding=True, truncation=True,
                             max_length=self.max_text_len, return_tensors="pt")
        return {
            "sample_ids": [b["sample_id"] for b in batch],
            "indices": torch.tensor([b["index"] for b in batch], dtype=torch.long),
            "waveforms": waveforms,
            "wave_lengths": lengths,
            "wave_mask": audio_mask,
            "input_ids": enc["input_ids"],
            "text_mask": enc["attention_mask"].bool(),
            "scores": torch.tensor([b["score"] for b in batch], dtype=torch.float32),
        }


def make_loader(dataset, collator, batch_size, shuffle, num_workers, seed):
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collator, worker_init_fn=worker_init_fn, generator=gen,
                      pin_memory=False, drop_last=False)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def masked_mean(x, mask):
    """x: [B, T, D], mask: [B, T] bool (True = valid)."""
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp_min(1.0)


def masked_max(x, mask):
    return x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values


class LayerMix(nn.Module):
    """Learnable softmax-normalised weighted sum of encoder hidden layers (1 scalar / layer)."""

    def __init__(self, num_layers: int):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))  # uniform at init

    def forward(self, hidden_states):  # [L, ..., H]
        return torch.tensordot(torch.softmax(self.layer_logits, dim=0), hidden_states, dims=1)


class AttentionPooling(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, mask):
        logits = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        w = torch.softmax(logits, dim=1)
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)


class GatedFusion(nn.Module):
    """Three-way gate: logits per source AND per dimension from [a; t; c], softmax across
    the 3 sources independently for every dimension (weights sum to 1 per dimension)."""

    def __init__(self, d):
        super().__init__()
        self.gate = nn.Linear(3 * d, 3 * d)

    def forward(self, a, t, c):
        sources = torch.stack([a, t, c], dim=1)  # [B, 3, d]
        logits = self.gate(torch.cat([a, t, c], dim=-1)).view_as(sources)
        weights = torch.softmax(logits, dim=1)  # over the source axis
        return (weights * sources).sum(dim=1), weights


class GrammarScorer(nn.Module):
    def __init__(self, audio_model=DEFAULT_AUDIO_MODEL, text_model=DEFAULT_TEXT_MODEL,
                 d=256, n_heads=4, dropout=0.1):
        super().__init__()
        from transformers import AutoModel, Wav2Vec2Model
        from transformers.utils import logging as hf_logging

        if d % 2 or d % n_heads:
            raise ValueError("--model_dim must be even and divisible by the number of heads (4)")
        hf_logging.set_verbosity_error()
        # ---- frozen pretrained encoders ----
        self.wav2vec = Wav2Vec2Model.from_pretrained(audio_model)
        self.bert = AutoModel.from_pretrained(text_model)
        for enc in (self.wav2vec, self.bert):
            enc.requires_grad_(False)
            enc.eval()
        n_audio_layers = self.wav2vec.config.num_hidden_layers + 1  # + embedding output
        n_text_layers = self.bert.config.num_hidden_layers + 1
        # ---- audio stream ----
        self.audio_layer_mix = LayerMix(n_audio_layers)
        self.audio_proj = nn.Linear(self.wav2vec.config.hidden_size, d)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True)
        self.audio_pool = AttentionPooling(d)
        # ---- text stream ----
        self.text_layer_mix = LayerMix(n_text_layers)
        self.text_proj = nn.Linear(self.bert.config.hidden_size, d)
        self.text_gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.text_pool_proj = nn.Linear(2 * d, d)
        # ---- cross-modal attention (text queries -> audio keys/values) ----
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        # ---- fusion + head ----
        self.fusion = GatedFusion(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.wav2vec.eval()  # frozen encoders: dropout/LayerDrop/SpecAugment always off
        self.bert.eval()
        return self

    def frozen_state_prefixes(self):
        return ("wav2vec.", "bert.")

    # -- audio --
    def encode_audio(self, waveforms, wave_lengths):
        """Run the frozen wav2vec 2.0 on each clip *without padding* (the base model uses
        group-norm feature extraction over time, so padding would leak into real frames),
        then mix layers, pad frame sequences and build the frame key-padding mask."""
        per_clip = []
        with torch.no_grad():
            for wav, n in zip(waveforms, wave_lengths.tolist()):
                out = self.wav2vec(wav[:n].unsqueeze(0), output_hidden_states=True)
                per_clip.append(torch.cat(out.hidden_states, dim=0))  # [L, T_i, H]
        mixed = [self.audio_layer_mix(h) for h in per_clip]  # grad flows to layer weights
        frame_lens = torch.tensor([m.size(0) for m in mixed], dtype=torch.long)
        seq = pad_sequence(mixed, batch_first=True)  # [B, T, H]
        mask = torch.arange(seq.size(1))[None, :] < frame_lens[:, None]
        return seq, mask

    def forward(self, waveforms, wave_lengths, input_ids, text_mask, **_):
        # Audio stream
        audio_feats, audio_mask = self.encode_audio(waveforms, wave_lengths)
        audio_seq = self.audio_transformer(self.audio_proj(audio_feats), src_key_padding_mask=~audio_mask)
        a = self.audio_pool(audio_seq, audio_mask)

        # Text stream
        with torch.no_grad():
            bert_out = self.bert(input_ids=input_ids, attention_mask=text_mask.long(), output_hidden_states=True)
            text_hidden = torch.stack(bert_out.hidden_states, dim=0)  # [L, B, T, H]
        x = self.text_proj(self.text_layer_mix(text_hidden))
        text_lens = text_mask.sum(1)
        packed = pack_padded_sequence(x, text_lens.cpu(), batch_first=True, enforce_sorted=False)
        gru_out, _ = self.text_gru(packed)
        text_seq, _ = pad_packed_sequence(gru_out, batch_first=True, total_length=x.size(1))
        t = self.text_pool_proj(torch.cat([masked_mean(text_seq, text_mask),
                                           masked_max(text_seq, text_mask)], dim=-1))

        # Cross-modal attention: Q = text tokens, K = V = audio frames (audio pad mask)
        attended, _ = self.cross_attn(text_seq, audio_seq, audio_seq, key_padding_mask=~audio_mask)
        c = masked_mean(self.cross_norm(text_seq + attended), text_mask)

        fused, gate_weights = self.fusion(a, t, c)
        logits = self.head(fused).squeeze(-1)
        # Range constraint: sigmoid maps the unbounded logit to (0, 1); scaling by 4 and
        # shifting by 1 keeps every prediction within [1, 5] for any input (open interval
        # mathematically; float saturation can reach the end points), while staying
        # smooth/differentiable everywhere (unlike hard clamping, which kills gradients).
        score = 1.0 + 4.0 * torch.sigmoid(logits)
        return {"score": score, "gate_weights": gate_weights}


def load_trainable_state(model, state_dict):
    """Load a checkpoint that stores only the trainable (non-encoder) weights."""
    result = model.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in result.missing_keys if not k.startswith(model.frozen_state_prefixes())]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch. missing={bad_missing} unexpected={result.unexpected_keys}")


def count_parameters(model):
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return frozen, trainable


# --------------------------------------------------------------------------------------
# Optimizer / scheduler
# --------------------------------------------------------------------------------------
HEAD_PREFIXES = ("audio_layer_mix.", "text_layer_mix.", "fusion.", "head.")


def build_param_groups(model, lr_sequence, lr_head, weight_decay=0.01):
    """Exactly four AdamW groups:
       sequence layers (projections, Transformer, attention pooling, GRU, cross-attention,
       cross LayerNorm) x {decay, no-decay} and layer-mix scalars / gate / MLP head x {decay,
       no-decay}. No decay for biases, LayerNorm parameters and layer-weight scalars."""
    layernorm_params = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    buckets = {k: [] for k in ("seq_decay", "seq_no_decay", "head_decay", "head_no_decay")}
    names = {k: [] for k in buckets}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith(HEAD_PREFIXES)
        no_decay = ("bias" in name.rsplit(".", 1)[-1] or id(p) in layernorm_params
                    or "layer_logits" in name)
        key = ("head" if is_head else "seq") + ("_no_decay" if no_decay else "_decay")
        buckets[key].append(p)
        names[key].append(name)
    lrs = {"seq": lr_sequence, "head": lr_head}
    groups = []
    for key, params in buckets.items():
        if not params:
            raise RuntimeError(f"Parameter group '{key}' is empty")
        groups.append({"name": key, "params": params, "lr": lrs[key.split("_")[0]],
                       "weight_decay": 0.0 if "no_decay" in key else weight_decay,
                       "param_names": names[key]})
    all_ids = [id(p) for g in groups for p in g["params"]]
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(all_ids) == len(set(all_ids)) == len(trainable_ids) and set(all_ids) == trainable_ids, \
        "every trainable parameter must appear in exactly one group"
    return groups


def build_optimizer(model, lr_sequence, lr_head, weight_decay=0.01):
    groups = build_param_groups(model, lr_sequence, lr_head, weight_decay)
    opt_groups = [{k: v for k, v in g.items() if k != "param_names"} for g in groups]
    return torch.optim.AdamW(opt_groups), groups


def warmup_cosine_lambda(total_steps: int, warmup_steps: int):
    def fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)  # linear warmup to the base lr
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))  # cosine decay to 0
    return fn


def build_scheduler(optimizer, total_steps, warmup_ratio):
    warmup_steps = int(round(warmup_ratio * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine_lambda(total_steps, warmup_steps))
    return sched, warmup_steps


# --------------------------------------------------------------------------------------
# Metrics / evaluation / checkpoints
# --------------------------------------------------------------------------------------
def compute_metrics(preds, targets):
    """Pearson r and RMSE over the WHOLE set (not averaged per batch).
    Pearson is NaN when undefined (< 2 samples or zero variance)."""
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if p.size == 0:
        return {"pearson": float("nan"), "rmse": float("nan"), "n": 0}
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    if p.size < 2 or p.std() < 1e-12 or y.std() < 1e-12:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(p, y)[0, 1])
    return {"pearson": pearson, "rmse": rmse, "n": int(p.size)}


@torch.no_grad()
def predict(model, loader):
    """Return (sample_ids, true_scores, predictions) in loader order."""
    model.eval()
    ids, trues, preds = [], [], []
    for batch in loader:
        out = model(**batch)
        ids += batch["sample_ids"]
        trues += batch["scores"].tolist()
        preds += out["score"].tolist()
    return ids, trues, preds


def save_checkpoint(path, model, optimizer, scheduler, epoch, config, best_metrics, val_metrics, extra=None):
    """Only the trainable weights are stored; the frozen encoders are re-loaded from the
    Hugging Face cache, which keeps checkpoints a few MB instead of ~800 MB."""
    prefixes = model.frozen_state_prefixes()
    state = {k: v for k, v in model.state_dict().items() if not k.startswith(prefixes)}
    ckpt = {"model_state_dict": state, "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch, "config": config,
            "best_val_metrics": best_metrics, "val_metrics": val_metrics, "seed": config["seed"]}
    if extra:
        ckpt.update(extra)
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def build_model_from_config(cfg):
    model = GrammarScorer(audio_model=cfg["audio_model"], text_model=cfg["text_model"],
                          d=cfg["model_dim"], dropout=cfg["dropout"])
    return model.to(DEVICE)


def load_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def labelled_records(args):
    records, _ = read_metadata(os.path.join(args.dataset_dir, "csvs", "train.csv"), require_labels=True)
    return records


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the spoken grammar scorer (CPU only).")
    p.add_argument("--dataset_dir", default="./dataset")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr_sequence", type=float, default=1e-5,
                   help="LR for projections / Transformer / GRU / cross-attention")
    p.add_argument("--lr_head", type=float, default=1e-3, help="LR for layer-mix scalars, gate, MLP head")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lambda_l1", type=float, default=0.5)
    p.add_argument("--lambda_mse", type=float, default=0.5)
    p.add_argument("--max_audio_sec", type=float, default=30.0)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", choices=["cpu"], help="CPU only by design")
    p.add_argument("--model_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--cache_dir", default="cache", help="where generated transcripts are cached")
    p.add_argument("--audio_model", default=DEFAULT_AUDIO_MODEL)
    p.add_argument("--text_model", default=DEFAULT_TEXT_MODEL)
    p.add_argument("--asr_model", default=None, help="CTC model for transcripts (default: --audio_model)")
    p.add_argument("--num_threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--max_train_batches", type=int, default=0, help="debug: limit batches per epoch")
    args = p.parse_args(argv)
    args.asr_model = args.asr_model or args.audio_model
    if args.epochs < 1 or args.batch_size < 1:
        p.error("--epochs and --batch_size must be >= 1")
    if not 0.0 <= args.warmup_ratio < 1.0:
        p.error("--warmup_ratio must be in [0, 1)")
    return args


def fmt(x):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    seed_everything(args.seed)
    print(f"Device: {DEVICE} (CUDA hidden; torch {torch.__version__}, {torch.get_num_threads()} threads)")

    records = labelled_records(args)
    audio_dir = os.path.join(args.dataset_dir, "audios", "train")
    check_audio_files(records, audio_dir)
    train_recs, val_recs = split_train_val(records, args.val_ratio, args.seed)
    print(f"Dataset: {len(records)} labelled samples -> train {len(train_recs)} / val {len(val_recs)} "
          f"(seeded stratified group split, val_ratio={args.val_ratio})")

    transcripts = get_transcripts(records, audio_dir, "train", args.cache_dir, args.asr_model)
    tokenizer = load_tokenizer(args.text_model)
    collator = Collator(tokenizer)
    train_ds = GrammarDataset(train_recs, audio_dir, transcripts, args.max_audio_sec, train=True, seed=args.seed)
    val_ds = GrammarDataset(val_recs, audio_dir, transcripts, args.max_audio_sec, train=False)
    train_loader = make_loader(train_ds, collator, args.batch_size, True, args.num_workers, args.seed)
    val_loader = make_loader(val_ds, collator, args.batch_size, False, args.num_workers, args.seed)

    config = vars(args).copy()
    model = build_model_from_config(config)
    frozen, trainable = count_parameters(model)
    print(f"Parameters: frozen {frozen:,} | trainable {trainable:,}")

    optimizer, groups = build_optimizer(model, args.lr_sequence, args.lr_head, args.weight_decay)
    print("Optimizer: AdamW, 4 parameter groups")
    for g in groups:
        print(f"  [{g['name']:>13}] lr={g['lr']:.1e} weight_decay={g['weight_decay']} "
              f"tensors={len(g['params'])} params={sum(p.numel() for p in g['params']):,}")

    steps_per_epoch = len(train_loader) if not args.max_train_batches else min(len(train_loader), args.max_train_batches)
    total_steps = steps_per_epoch * args.epochs
    scheduler, warmup_steps = build_scheduler(optimizer, total_steps, args.warmup_ratio)
    print(f"Schedule: {total_steps} optimizer steps ({steps_per_epoch}/epoch), warmup {warmup_steps}, then cosine")
    print(f"Loss: {args.lambda_l1} * L1 + {args.lambda_mse} * MSE | grad clip {args.grad_clip}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    best = {"rmse": float("inf"), "pearson": float("nan"), "epoch": 0}
    split_info = {"train_ids": [s for s, _ in train_recs], "val_ids": [s for s, _ in val_recs]}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        sums = {"l1": 0.0, "mse": 0.0, "total": 0.0}
        n_seen, grad_norms = 0, []
        for step, batch in enumerate(train_loader):
            if args.max_train_batches and step >= args.max_train_batches:
                break
            y = batch["scores"]
            pred = model(**batch)["score"]
            l1 = F.l1_loss(pred, y)
            mse = F.mse_loss(pred, y)
            loss = args.lambda_l1 * l1 + args.lambda_mse * mse
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norms.append(float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)))
            optimizer.step()
            scheduler.step()  # exactly once per optimizer step
            bs = y.numel()
            n_seen += bs
            sums["l1"] += l1.item() * bs
            sums["mse"] += mse.item() * bs
            sums["total"] += loss.item() * bs
            print(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} loss {loss.item():.4f} "
                  f"grad_norm {grad_norms[-1]:.3f}", flush=True)
        train_l = {k: v / max(1, n_seen) for k, v in sums.items()}

        _, trues, preds = predict(model, val_loader)
        val = compute_metrics(preds, trues)
        is_best = val["rmse"] < best["rmse"]
        if is_best:
            best = {"rmse": val["rmse"], "pearson": val["pearson"], "epoch": epoch}
        save_checkpoint(os.path.join(args.checkpoint_dir, "latest.pt"), model, optimizer, scheduler,
                        epoch, config, best, val, split_info)
        if is_best:
            shutil.copyfile(os.path.join(args.checkpoint_dir, "latest.pt"),
                            os.path.join(args.checkpoint_dir, "best.pt"))
        print(f"Epoch {epoch}/{args.epochs} | train L1 {train_l['l1']:.4f} MSE {train_l['mse']:.4f} "
              f"total {train_l['total']:.4f} | grad_norm mean {np.mean(grad_norms):.3f} "
              f"last {grad_norms[-1]:.3f} (pre-clip) | val Pearson {fmt(val['pearson'])} "
              f"RMSE {fmt(val['rmse'])} | lr_seq {scheduler.get_last_lr()[0]:.2e} "
              f"lr_head {scheduler.get_last_lr()[2]:.2e} | {time.time() - t0:.1f}s"
              f"{' | new best -> best.pt' if is_best else ''}", flush=True)

    print(f"Done. Best val RMSE {fmt(best['rmse'])} (Pearson {fmt(best['pearson'])}) at epoch {best['epoch']}. "
          f"Checkpoints in {args.checkpoint_dir}/")


if __name__ == "__main__":
    main()
