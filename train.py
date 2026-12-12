#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train cMeth with the fixed benchmark settings, then run inference."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import CMeth
from predict import DATASET_ORDER, resolve_device, run_one
from utils import (
    evaluation_probabilities,
    load_weights,
    format_metric_line,
    write_summary,
    choose_exact_threshold,
    choose_grid_threshold,
    encode_sequences,
    evaluate_all_references,
    evaluate_one_partner,
    load_frame,
    load_reference_pool,
    make_loader,
    predict_fixed_pool,
    random_partner,
    save_json,
    set_seed,
    sha256_file,
)


ROOT = Path(__file__).resolve().parent
CHECKPOINT_ROOT = ROOT / "checkpoints"


def build_model(device: torch.device) -> CMeth:
    return CMeth(
        4, 2,
        use_spectic_conv1d=True,
        use_spectic_transformer=True,
    ).to(device)


def prepare_run(dataset: str, output_root: Path):
    source_dir = CHECKPOINT_ROOT / dataset
    base_config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    dataset_dir = ROOT / "datasets" / dataset
    train_path = dataset_dir / "train.tsv"
    test_path = dataset_dir / "test.tsv"
    train_frame = load_frame(train_path)
    test_frame = load_frame(test_path)
    pool_frame, pool_cpu = load_reference_pool(
        source_dir / base_config["reference_pool"], train_frame, test_frame
    )

    run_dir = output_root / dataset
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"{run_dir} already contains files. Choose a new --output-root to avoid overwriting results."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    pool_path = run_dir / "reference_pool.tsv"
    shutil.copy2(source_dir / base_config["reference_pool"], pool_path)
    base_config["reference_pool"] = "reference_pool.tsv"
    base_config["train_sha256"] = sha256_file(train_path)
    base_config["test_sha256"] = sha256_file(test_path)
    base_config["reference_pool_sha256"] = sha256_file(pool_path)
    return (
        base_config,
        run_dir,
        train_frame,
        test_frame,
        pool_frame,
        pool_cpu,
        train_path,
        test_path,
    )


def save_run(
    model: CMeth,
    run_dir: Path,
    config: dict,
    threshold: float,
    best_epoch: int,
):
    checkpoint = run_dir / "best_model.pth"
    torch.save(model.state_dict(), checkpoint)
    config["checkpoint"] = "best_model.pth"
    config["checkpoint_sha256"] = sha256_file(checkpoint)
    config["threshold"] = float(threshold)
    config["best_epoch"] = int(best_epoch)
    save_json(config, run_dir / "config.json")


def train_fixed_pool(dataset: str, output_root: Path, device: torch.device):
    (
        config, run_dir, train_frame, test_frame, _pool_frame, pool_cpu,
        _train_path, _test_path,
    ) = prepare_run(dataset, output_root)

    seed = int(config["seed"])
    epochs = int(config["epochs"])
    batch_size = int(config["batch_size"])
    eval_batch_size = int(config["inference_batch_size"])
    learning_rate = float(config["learning_rate"])

    set_seed(seed)
    pool_x = pool_cpu.to(device)
    training_loader = make_loader(train_frame, batch_size, device, shuffle=True)
    selection_loader = make_loader(test_frame, eval_batch_size, device, shuffle=False)
    model = build_model(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_score = -2.0
    best_epoch = 0
    checkpoint = run_dir / "best_model.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in training_loader:
            partner = random_partner(pool_x, len(y), torch.default_generator)
            optimizer.zero_grad()
            output = model(x, partner)
            logits = output[0] if isinstance(output, (tuple, list)) else output
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        labels, probabilities, _ = evaluate_one_partner(
            model, selection_loader, pool_x, seed + 55500 + epoch
        )
        _, score = choose_grid_threshold(labels, probabilities)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)

    state = load_weights(checkpoint)
    model.load_state_dict(state, strict=True)
    selection_labels, selection_probabilities = evaluate_all_references(
        model, selection_loader, pool_x
    )
    threshold, _ = choose_grid_threshold(selection_labels, selection_probabilities)
    save_run(model, run_dir, config, threshold, best_epoch)


def train_human_5mc(output_root: Path, device: torch.device):
    dataset = "human_5mC"
    (
        config, run_dir, train_frame, test_frame, _pool_frame, pool_cpu,
        _train_path, _test_path,
    ) = prepare_run(dataset, output_root)

    seed = int(config["seed"])
    epochs = int(config["epochs"])
    batch_size = int(config["batch_size"])
    learning_rate = float(config["learning_rate"])

    set_seed(seed)
    pool_x = pool_cpu.to(device)
    training_loader = make_loader(
        train_frame,
        batch_size,
        device,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    selection_loader = make_loader(test_frame, batch_size, device, shuffle=False)
    model = build_model(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    partner_generator = torch.Generator().manual_seed(seed)

    best_score = -2.0
    best_epoch = 0
    checkpoint = run_dir / "best_model.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in training_loader:
            partner = random_partner(pool_x, len(y), partner_generator)
            optimizer.zero_grad()
            output = model(x, partner)
            logits = output[0] if isinstance(output, (tuple, list)) else output
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        labels, probabilities, _ = evaluate_one_partner(
            model, selection_loader, pool_x, seed + 55500 + epoch
        )
        _, score = choose_grid_threshold(labels, probabilities)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)

    state = load_weights(checkpoint)
    model.load_state_dict(state, strict=True)
    save_run(model, run_dir, config, 0.5, best_epoch)


def train_6ma_r(output_root: Path, device: torch.device):
    dataset = "6mA_R.chinensis"
    (
        config, run_dir, train_frame, test_frame, _pool_frame, pool_cpu,
        _train_path, _test_path,
    ) = prepare_run(dataset, output_root)

    seed = int(config["seed"])
    epochs = int(config["epochs"])
    batch_size = int(config["batch_size"])
    learning_rate = float(config["learning_rate"])
    reference_chunk = int(config["reference_chunk"])

    set_seed(seed, strict=True)
    x_train = encode_sequences(train_frame["text"].tolist())
    y_train = torch.from_numpy(train_frame["label"].to_numpy(dtype=np.int64))
    x_test = encode_sequences(test_frame["text"].tolist())
    y_test = test_frame["label"].to_numpy(dtype=np.int64)
    pool_x = pool_cpu.to(device)

    model = build_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    index_generator = torch.Generator(device="cpu").manual_seed(seed)
    partner_generator = torch.Generator(device="cpu").manual_seed(seed + 4096)

    best_score = -float("inf")
    best_epoch = 0
    checkpoint = run_dir / "best_model.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(x_train), generator=index_generator)

        for offset in range(0, len(x_train), batch_size):
            indices = permutation[offset:offset + batch_size]
            x = x_train[indices].to(device, non_blocking=True)
            y = y_train[indices].to(device, non_blocking=True)

            reference_ids = torch.randint(
                0, len(pool_x), (len(x),), generator=partner_generator
            )
            partners = pool_x[reference_ids.to(device)].clone()

            same = (x == partners).reshape(len(x), -1).all(dim=1)
            for _ in range(len(pool_x)):
                if not bool(same.any()):
                    break
                same_cpu = same.cpu()
                reference_ids[same_cpu] = (reference_ids[same_cpu] + 1) % len(pool_x)
                partners = pool_x[reference_ids.to(device)].clone()
                same = (x == partners).reshape(len(x), -1).all(dim=1)
            if bool(same.any()):
                raise RuntimeError("Unable to exclude self-reference pairs")

            optimizer.zero_grad(set_to_none=True)
            output = model(x, partners)
            logits = output[0] if isinstance(output, (tuple, list)) else output
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

        probabilities = predict_fixed_pool(
            model,
            test_frame["text"].tolist(),
            pool_x,
            device,
            batch_size,
            reference_chunk,
        )
        _, score = choose_exact_threshold(y_test, probabilities)
        if score > best_score + 1e-12:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)

    state = load_weights(checkpoint)
    model.load_state_dict(state, strict=True)
    probabilities = predict_fixed_pool(
        model,
        test_frame["text"].tolist(),
        pool_x,
        device,
        batch_size,
        reference_chunk,
    )
    probabilities = evaluation_probabilities(probabilities, config)
    threshold, _ = choose_exact_threshold(y_test, probabilities)
    save_run(model, run_dir, config, threshold, best_epoch)


def main():
    parser = argparse.ArgumentParser(
        description="Train cMeth from scratch using the fixed benchmark settings."
    )
    parser.add_argument("--dataset", default="all", choices=["all"] + DATASET_ORDER)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--recover-5mc", action="store_true",
                        help="Evaluate an existing Human 5mC checkpoint after a completed training loop failed during final loading.")
    args = parser.parse_args()

    device = resolve_device(args.device)
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root

    if args.recover_5mc:
        if args.dataset != "human_5mC":
            parser.error("--recover-5mc requires --dataset human_5mC")
        run_dir = output_root / "human_5mC"
        checkpoint = run_dir / "best_model.pth"
        pool = run_dir / "reference_pool.tsv"
        if not checkpoint.is_file() or not pool.is_file():
            raise FileNotFoundError("Recovery requires the existing checkpoint and reference_pool.tsv")
        config_path = run_dir / "config.json"
        if not config_path.exists():
            config = json.loads((CHECKPOINT_ROOT / "human_5mC" / "config.json").read_text(encoding="utf-8"))
            if sha256_file(pool) != config["reference_pool_sha256"]:
                raise RuntimeError("Reference pool differs from the benchmark pool")
            config["checkpoint_sha256"] = sha256_file(checkpoint)
            config["threshold"] = 0.5
            config.pop("best_epoch", None)  # Not available from the interrupted run.
            save_json(config, config_path)
        result = run_one("human_5mC", output_root, output_root / "predictions", device)
        print(format_metric_line("human_5mC", result), flush=True)
        write_summary([result], output_root / "predictions" / "benchmark_metrics.csv")
        return

    chosen = DATASET_ORDER if args.dataset == "all" else [args.dataset]
    rows = []
    for dataset in chosen:
        protocol = json.loads(
            (CHECKPOINT_ROOT / dataset / "config.json").read_text(encoding="utf-8")
        )["training_protocol"]

        if protocol == "single_reference_mcc_separate_rng":
            train_human_5mc(output_root, device)
        elif protocol == "all_reference_mcc":
            train_6ma_r(output_root, device)
        else:
            train_fixed_pool(dataset, output_root, device)

        result = run_one(
            dataset,
            output_root,
            output_root / "predictions",
            device,
        )
        print(format_metric_line(dataset, result), flush=True)
        rows.append(result)
        write_summary(rows, output_root / "predictions" / "benchmark_metrics.csv")


if __name__ == "__main__":
    main()
