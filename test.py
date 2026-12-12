#!/usr/bin/env python3
"""SHL Spoken Grammar Scoring -- inference / evaluation script (CPU only).

Loads a checkpoint written by train.py, rebuilds the identical architecture from the
stored config, runs the model without augmentation in the original file order, prints
whole-set Pearson / RMSE (when labels exist) and writes preds.csv with the columns
``sample_id,true_score,predicted_score``.

Splits:
  --split test  : dataset/csvs/test.csv + dataset/audios/test (unlabelled in the provided
                  data -> true_score is left empty and metrics are reported as unavailable)
  --split val   : the held-out validation subset of train.csv stored in the checkpoint
  --split train : all of dataset/csvs/train.csv
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, never initialise CUDA

import argparse
import csv
import math

import torch

from train import (DEVICE, Collator, GrammarDataset, build_model_from_config, compute_metrics,
                   fmt, get_transcripts, load_checkpoint, load_tokenizer, load_trainable_state,
                   make_loader, predict, read_metadata)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a grammar-scoring checkpoint (CPU only).")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--dataset_dir", default="./dataset")
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--output", default="preds.csv")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_audio_sec", type=float, default=None, help="default: value used in training")
    p.add_argument("--cache_dir", default=None, help="transcript cache (default: value used in training)")
    p.add_argument("--device", default="cpu", choices=["cpu"])
    p.add_argument("--num_threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.num_threads)
    ckpt = load_checkpoint(args.checkpoint)  # map_location="cpu"
    cfg = ckpt["config"]
    print(f"Device: {DEVICE} | checkpoint {args.checkpoint} (epoch {ckpt['epoch']}, "
          f"best val {ckpt['best_val_metrics']})")

    csv_name = "test" if args.split == "test" else "train"
    records, has_labels = read_metadata(os.path.join(args.dataset_dir, "csvs", f"{csv_name}.csv"),
                                        require_labels=args.split != "test")
    if args.split == "val":
        val_ids = set(ckpt["val_ids"])
        records = [r for r in records if r[0] in val_ids]  # keeps original CSV order
        if len(records) != len(val_ids):
            raise ValueError("Validation ids stored in the checkpoint are missing from train.csv")
    audio_dir = os.path.join(args.dataset_dir, "audios", csv_name)
    print(f"Split '{args.split}': {len(records)} samples from {audio_dir} (labels: {has_labels})")

    transcripts = get_transcripts(records, audio_dir, csv_name, args.cache_dir or cfg["cache_dir"],
                                  cfg["asr_model"])
    max_sec = args.max_audio_sec or cfg["max_audio_sec"]
    dataset = GrammarDataset(records, audio_dir, transcripts, max_sec, train=False)  # no augmentation
    loader = make_loader(dataset, Collator(load_tokenizer(cfg["text_model"])), args.batch_size,
                         shuffle=False, num_workers=args.num_workers, seed=cfg["seed"])

    model = build_model_from_config(cfg)
    load_trainable_state(model, ckpt["model_state_dict"])
    model.eval()

    ids, trues, preds = predict(model, loader)
    assert ids == [sid for sid, _ in records], "prediction order differs from file order"

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "true_score", "predicted_score"])
        for sid, y, p in zip(ids, trues, preds):
            w.writerow([sid, "" if math.isnan(y) else f"{y:g}", f"{p:.4f}"])
    print(f"Wrote {len(ids)} predictions to {args.output} "
          f"(range {min(preds):.3f} - {max(preds):.3f})")

    if has_labels:
        m = compute_metrics(preds, trues)
        print(f"Metrics over all {m['n']} samples: Pearson {fmt(m['pearson'])} | RMSE {fmt(m['rmse'])}")
    else:
        print("Metrics: unavailable -- this split has no ground-truth labels "
              "(use --split val for held-out metrics).")


if __name__ == "__main__":
    main()
