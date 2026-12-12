#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run cMeth inference with the supplied trained checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import CMeth
from utils import (
    calculate_metrics,
    format_metric_line,
    evaluation_probabilities,
    load_weights,
    METRIC_NAMES,
    write_summary,
    load_frame,
    load_reference_pool,
    predict_fixed_pool,
    sha256_file,
)


ROOT = Path(__file__).resolve().parent
DATASET_ORDER = [
    "human_5mC",
    "5hmC_H.sapiens",
    "4mC_C.equisetifolia",
    "4mC_S.cerevisiae",
    "6mA_C.equisetifolia",
    "6mA_R.chinensis",
    "6mA_S.cerevisiae",
    "6mA_Tolypocladium",
]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    return device


def load_model(checkpoint: Path, device: torch.device) -> CMeth:
    model = CMeth(
        4, 2,
        use_spectic_conv1d=True,
        use_spectic_transformer=True,
    )
    state = load_weights(checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def run_one(
    dataset: str,
    checkpoint_root: str | Path,
    output_root: str | Path,
    device: torch.device,
) -> dict:
    checkpoint_root = Path(checkpoint_root)
    output_root = Path(output_root)
    model_dir = checkpoint_root / dataset
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing configuration: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_dir = ROOT / "datasets" / dataset
    train_path = dataset_dir / "train.tsv"
    test_path = dataset_dir / "test.tsv"
    if sha256_file(train_path) != config["train_sha256"]:
        raise RuntimeError(f"{dataset}: training data checksum mismatch")
    if sha256_file(test_path) != config["test_sha256"]:
        raise RuntimeError(f"{dataset}: test data checksum mismatch")

    checkpoint = model_dir / config["checkpoint"]
    pool_path = model_dir / config["reference_pool"]
    if sha256_file(checkpoint) != config["checkpoint_sha256"]:
        raise RuntimeError(f"{dataset}: checkpoint checksum mismatch")
    if sha256_file(pool_path) != config["reference_pool_sha256"]:
        raise RuntimeError(f"{dataset}: reference-pool checksum mismatch")

    train_frame = load_frame(train_path)
    test_frame = load_frame(test_path)
    if set(train_frame.text).intersection(set(test_frame.text)):
        raise RuntimeError(f"{dataset}: exact sequence overlap between training and test sets")
    pool_frame, pool_cpu = load_reference_pool(pool_path, train_frame, test_frame)
    pool_x = pool_cpu.to(device)

    model = load_model(checkpoint, device)
    probabilities = predict_fixed_pool(
        model,
        test_frame["text"].tolist(),
        pool_x,
        device,
        int(config["inference_batch_size"]),
        int(config["reference_chunk"]),
    )

    probabilities = evaluation_probabilities(probabilities, config)
    labels = test_frame["label"].to_numpy(dtype=np.int64)
    threshold = 0.5 if dataset == "human_5mC" else float(config["threshold"])
    metrics = calculate_metrics(labels, probabilities, threshold)
    metrics = {name: metrics[name] for name in METRIC_NAMES}

    result_dir = output_root / dataset
    result_dir.mkdir(parents=True, exist_ok=True)
    prediction_frame = pd.DataFrame({
        "sequence": test_frame["text"],
        "label": labels,
        "probability_positive": probabilities,
        "prediction": (probabilities >= threshold).astype(np.int64),
    })
    prediction_frame.to_csv(result_dir / "predictions.csv", index=False)

    report = {"dataset": dataset, **metrics}
    (result_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Reproduce cMeth benchmark predictions.")
    parser.add_argument("--dataset", default="all", choices=["all"] + DATASET_ORDER)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = resolve_device(args.device)
    chosen = DATASET_ORDER if args.dataset == "all" else [args.dataset]
    rows = []
    checkpoint_root = Path(args.checkpoint_root)
    output_dir = Path(args.output_dir)
    if not checkpoint_root.is_absolute():
        checkpoint_root = ROOT / checkpoint_root
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    for dataset in chosen:
        result = run_one(dataset, checkpoint_root, output_dir, device)
        rows.append(result)
        print(format_metric_line(dataset, result), flush=True)
        write_summary(rows, output_dir / "benchmark_metrics.csv")


if __name__ == "__main__":
    main()
