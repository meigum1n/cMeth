"""Evaluate cMeth using the released or newly trained checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import CMeth, build_model
from utils import (
    DATASET_ORDER,
    METRIC_NAMES,
    ROOT,
    calculate_metrics,
    evaluation_probabilities,
    format_metric_line,
    load_frame,
    load_reference_pool,
    load_weights,
    predict_fixed_pool,
    resolve_device,
    sha256_file,
    write_summary,
)


def load_model(checkpoint: Path, device: torch.device) -> CMeth:
    model = build_model()
    model.load_state_dict(load_weights(checkpoint), strict=True)
    model.to(device)
    model.eval()
    return model


def run_one(
    dataset: str,
    checkpoint_root: str | Path,
    output_root: str | Path,
    device: torch.device,
) -> dict:
    """Load the dataset and checkpoint, run inference, and save the results."""
    model_dir = Path(checkpoint_root) / dataset
    output_root = Path(output_root)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing configuration: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    dataset_dir = ROOT / "datasets" / dataset
    train_path = dataset_dir / "train.tsv"
    test_path = dataset_dir / "test.tsv"
    checkpoint = model_dir / config["checkpoint"]
    pool_path = model_dir / config["reference_pool"]

    # Verify the released data, model and reference pool before inference.
    for path, key, description in (
        (train_path, "train_sha256", "training data"),
        (test_path, "test_sha256", "test data"),
        (checkpoint, "checkpoint_sha256", "checkpoint"),
        (pool_path, "reference_pool_sha256", "reference-pool"),
    ):
        if sha256_file(path) != config[key]:
            raise RuntimeError(f"{dataset}: {description} checksum mismatch")

    train_frame = load_frame(train_path)
    test_frame = load_frame(test_path)
    if set(train_frame.text).intersection(set(test_frame.text)):
        raise RuntimeError(f"{dataset}: exact sequence overlap between training and test sets")
    _, pool_cpu = load_reference_pool(pool_path, train_frame, test_frame)
    pool_x = pool_cpu.to(device)

    model = load_model(checkpoint, device)
    probabilities = predict_fixed_pool(
        model, test_frame["text"].tolist(), pool_x, device,
        int(config["inference_batch_size"]), int(config["reference_chunk"]),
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
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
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
    checkpoint_root = ROOT / args.checkpoint_root
    output_dir = ROOT / args.output_dir

    rows = []
    for dataset in chosen:
        result = run_one(dataset, checkpoint_root, output_dir, device)
        rows.append(result)
        print(format_metric_line(dataset, result), flush=True)
        write_summary(rows, output_dir / "benchmark_metrics.csv")


if __name__ == "__main__":
    main()
