"""Data processing, reference sampling, inference and evaluation utilities."""

from __future__ import annotations

import hashlib
import inspect
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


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
BASE_TO_ID = {"A": 0, "T": 1, "C": 2, "G": 3}
ONE_HOT = np.eye(4, dtype=np.float32)
METRIC_NAMES = ("ACC", "MCC", "F1", "Precision", "Recall", "Specificity", "AUROC", "AUPRC")


# Runtime and file handling

def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    return device


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(value: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def load_weights(path: str | Path):
    """Load a trusted state dict on CPU, including with older PyTorch releases."""
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    return torch.load(path, **kwargs)


def set_seed(seed: int, strict: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if strict:
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)


# Sequence encoding and data loading

def load_frame(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t")
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError(f"{path}: expected 'text' and 'label' columns")
    frame = frame.copy()
    frame["text"] = frame["text"].astype(str).str.upper().str.strip()
    frame["label"] = frame["label"].astype(int)
    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"{path}: labels must be binary 0/1")
    valid = frame["text"].map(
        lambda seq: len(seq) == 41 and all(base in BASE_TO_ID for base in seq)
    )
    if not valid.all():
        raise ValueError(f"{path}: each sequence must be 41 nt and contain only A/T/C/G")
    return frame.reset_index(drop=True)


def encode_sequences(sequences) -> torch.Tensor:
    encoded = []
    for sequence in sequences:
        sequence = str(sequence).upper()
        if len(sequence) != 41:
            raise ValueError(f"Expected a 41-nt sequence, got length {len(sequence)}")
        try:
            encoded.append(ONE_HOT[[BASE_TO_ID[base] for base in sequence]])
        except KeyError as exc:
            raise ValueError(f"Invalid nucleotide in sequence {sequence}") from exc
    if not encoded:
        raise ValueError("Cannot encode an empty sequence collection")
    return torch.from_numpy(np.stack(encoded)).float()


def make_loader(
    frame: pd.DataFrame,
    batch_size: int,
    device: torch.device,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
) -> DataLoader:
    x = encode_sequences(frame["text"].tolist()).to(device)
    y = torch.tensor(frame["label"].to_numpy(), dtype=torch.long, device=device)
    return DataLoader(
        TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle,
        generator=generator, num_workers=0,
    )


def load_reference_pool(
    pool_path: str | Path,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, torch.Tensor]:
    pool = pd.read_csv(pool_path, sep="\t")
    if not {"text", "label"}.issubset(pool.columns):
        raise ValueError(f"{pool_path}: expected 'text' and 'label' columns")
    pool = pool.copy()
    pool["text"] = pool["text"].astype(str).str.upper().str.strip()
    pool["label"] = pool["label"].astype(int)
    if len(pool) != 20:
        raise ValueError(f"{pool_path}: expected exactly 20 reference sequences")
    if int((pool["label"] == 1).sum()) != 10 or int((pool["label"] == 0).sum()) != 10:
        raise ValueError(f"{pool_path}: expected 10 positive and 10 negative references")
    if pool["text"].nunique() != 20:
        raise ValueError(f"{pool_path}: reference sequences must be unique")
    train_records = set(zip(train_frame["text"], train_frame["label"].astype(int)))
    if any((seq, int(label)) not in train_records for seq, label in zip(pool.text, pool.label)):
        raise ValueError(f"{pool_path}: every reference must be present in the training set")
    if set(pool.text).intersection(set(test_frame.text)):
        raise ValueError(f"{pool_path}: reference sequences overlap the test set")
    return pool, encode_sequences(pool["text"].tolist())


# Reference sampling and inference

def logits_from_output(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def random_partner(pool_x: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    ids = torch.randint(0, pool_x.shape[0], (count,), generator=generator)
    return pool_x.index_select(0, ids.to(pool_x.device))


def evaluate_one_partner(
    model: torch.nn.Module,
    loader: DataLoader,
    pool_x: torch.Tensor,
    seed: int,
    criterion: torch.nn.Module | None = None,
):
    generator = torch.Generator().manual_seed(int(seed))
    model.eval()
    labels, probabilities = [], []
    loss_sum, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            partner = random_partner(pool_x, len(y), generator)
            logits = logits_from_output(model(x, partner))
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(y.cpu().numpy())
            if criterion is not None:
                loss_sum += float(criterion(logits, y).item()) * len(y)
            count += len(y)
    y_true = np.concatenate(labels)
    p = np.concatenate(probabilities)
    return y_true, p, (loss_sum / count if criterion is not None else None)


def evaluate_all_references(model: torch.nn.Module, loader: DataLoader, pool_x: torch.Tensor):
    """Average positive-class probabilities over all 20 references."""
    model.eval()
    labels, probabilities = [], []
    with torch.no_grad():
        for x, y in loader:
            summed = torch.zeros(len(y), dtype=torch.float32, device=x.device)
            for index in range(len(pool_x)):
                partner = pool_x[index:index + 1].expand(len(y), -1, -1)
                logits = logits_from_output(model(x, partner))
                summed += torch.softmax(logits, dim=1)[:, 1]
            labels.append(y.cpu().numpy())
            probabilities.append((summed / len(pool_x)).cpu().numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def predict_fixed_pool(
    model: torch.nn.Module,
    sequences,
    pool_x: torch.Tensor,
    device: torch.device,
    batch_size: int,
    reference_chunk: int,
) -> np.ndarray:
    """Predict each target against the entire reference pool in batches."""
    x = encode_sequences(sequences)
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = x[start:start + batch_size].to(device)
            n_target = len(xb)
            accumulated = torch.zeros(n_target, dtype=torch.float32, device=device)
            for offset in range(0, len(pool_x), reference_chunk):
                refs = pool_x[offset:offset + reference_chunk]
                n_ref = len(refs)
                targets = xb.repeat_interleave(n_ref, dim=0)
                partners = (
                    refs.unsqueeze(0)
                    .expand(n_target, -1, -1, -1)
                    .reshape(n_target * n_ref, 41, 4)
                )
                logits = logits_from_output(model(targets, partners))
                p = torch.softmax(logits, dim=1)[:, 1].reshape(n_target, n_ref)
                accumulated += p.sum(dim=1) / len(pool_x)
            predictions.append(accumulated.cpu().numpy())
    return np.concatenate(predictions)


# Threshold selection and performance metrics

def evaluation_probabilities(probabilities, config: dict) -> np.ndarray:
    """Preserve the numerical precision of the benchmark evaluation."""
    p = np.asarray(probabilities, dtype=np.float64)
    decimals = config.get("probability_decimals")
    if decimals is not None:
        p = np.round(p, int(decimals))
    return p


def choose_grid_threshold(y_true, probabilities) -> tuple[float, float]:
    """Search the original threshold grid (0.005–0.995)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities)
    best_score, best_threshold = -2.0, None
    for threshold in np.linspace(0.0, 1.0, 201)[1:-1]:
        prediction = (probabilities >= threshold).astype(np.int64)
        score = matthews_corrcoef(y_true, prediction)
        if score > best_score:
            best_score, best_threshold = float(score), float(threshold)
    return float(best_threshold), float(best_score)


def choose_exact_threshold(y_true, probabilities) -> tuple[float, float]:
    """Maximize MCC over the distinct observed probabilities."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    positive = int(ys.sum())
    negative = len(ys) - positive
    cumulative_positive = np.cumsum(ys)
    cumulative_negative = np.cumsum(1 - ys)
    endpoints = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    tp = cumulative_positive[endpoints].astype(float)
    fp = cumulative_negative[endpoints].astype(float)
    fn = float(positive) - tp
    tn = float(negative) - fp
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    scores = np.divide(
        tp * tn - fp * fn, denominator,
        out=np.zeros_like(tp), where=denominator > 0,
    )
    index = int(np.argmax(scores))
    return float(ps[endpoints[index]]), float(scores[index])


def calculate_metrics(y_true, probabilities, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    prediction = (p >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "ACC": float(accuracy_score(y, prediction)),
        "MCC": float(matthews_corrcoef(y, prediction)),
        "F1": float(f1_score(y, prediction, zero_division=0)),
        "Precision": float(precision_score(y, prediction, zero_division=0)),
        "Recall": float(recall_score(y, prediction, zero_division=0)),
        "Specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(average_precision_score(y, p)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def format_metric_line(dataset: str, metrics: dict) -> str:
    values = " ".join(f"{name}={metrics[name]:.4f}" for name in METRIC_NAMES)
    return f"{dataset}: {values}"


def write_summary(rows: list, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["dataset", *METRIC_NAMES]).to_csv(path, index=False)
