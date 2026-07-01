#!/usr/bin/env python
"""PyTorch GPU multinomial-logistic stacker over all OOF/test predictions.

The script discovers matching prediction pairs from:

  artifacts/oof/*.npy
  artifacts/test/*.npy

and, optionally:

  artifacts/low_cv/oof/*.npy
  artifacts/low_cv/test/*.npy

It trains a proper K-fold multiclass logistic regression stacker with Adam on
GPU, writes OOF/test .npy files, and writes a Kaggle submission CSV.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight


ID = "id"
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
INT_TO_CLASS = {i: c for c, i in CLASS_TO_INT.items()}
EPS = 1e-6
LOGIT_CLIP = 20.0


@dataclass(frozen=True)
class Pair:
    name: str
    oof_path: Path
    test_path: Path
    source: str


@dataclass(frozen=True)
class Candidate:
    name: str
    feature_mode: str
    lr: float
    weight_decay: float
    epochs: int
    batch_size: int | None
    seed_offset: int


class TorchMulticlassLR(nn.Module):
    def __init__(self, in_features: int, out_features: int = 3) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clip_probs(pred: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float32)
    pred = np.clip(pred, EPS, 1.0 - EPS)
    row_sum = pred.sum(axis=1, keepdims=True)
    pred = pred / np.where(row_sum <= 0, 1.0, row_sum)
    return pred.astype(np.float32)


def prob_to_logit(pred: np.ndarray) -> np.ndarray:
    pred = clip_probs(pred)
    return np.clip(np.log(pred / (1.0 - pred)), -LOGIT_CLIP, LOGIT_CLIP).astype(np.float32)


def prob_values_to_logit(pred: np.ndarray) -> np.ndarray:
    pred = np.clip(np.asarray(pred, dtype=np.float32), EPS, 1.0 - EPS)
    return np.clip(np.log(pred / (1.0 - pred)), -LOGIT_CLIP, LOGIT_CLIP).astype(np.float32)


def multiclass_score(y_true: np.ndarray, pred: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, pred.argmax(axis=1))


def base_from_oof(path: Path) -> str | None:
    if path.suffix != ".npy":
        return None
    if path.name.startswith("oof_"):
        return path.stem[len("oof_") :]
    if re.fullmatch(r"xgb_\d+", path.stem):
        return path.stem
    return None


def find_test_pred(test_dir: Path, name: str) -> Path | None:
    candidates = [
        test_dir / f"test_pred_{name}.npy",
        test_dir / f"test_{name}.npy",
        test_dir / f"pred_{name}.npy",
    ]
    if name.startswith("xgb_"):
        suffix = name[len("xgb_") :]
        candidates.extend(
            [
                test_dir / f"test_pred_{suffix}.npy",
                test_dir / f"test_{suffix}.npy",
                test_dir / f"pred_{suffix}.npy",
                test_dir / f"test_pred_oof_{suffix}.npy",
            ]
        )
    return next((path for path in candidates if path.exists()), None)


def excluded_by_name(
    name: str,
    run_name: str,
    include_stackers: bool,
    exclude_name_tokens: tuple[str, ...] = (),
) -> bool:
    name_l = name.lower()
    if "zone.identifier" in name_l:
        return True
    if any(token in name_l for token in exclude_name_tokens):
        return True
    if name_l.startswith(run_name.lower()):
        return True
    if name_l.startswith(f"{run_name.lower()}_"):
        return True
    stacker_prefixes = (
        "satck",
        "stack",
        "lr_stacker",
        "gpu_lr_stacker",
        "torch_lr_all",
        "ensemble_balacc",
        "balacc_ensemble",
        "blend",
        "tabpfn_all",
        "tabfn_all",
        "tabpfn3_stacker",
    )
    if not include_stackers and (name_l.startswith(stacker_prefixes) or "stacker" in name_l):
        return True
    return False


def discover_pairs(
    root: Path,
    include_low_cv: bool,
    include_stackers: bool,
    run_name: str,
    exclude_name_tokens: tuple[str, ...] = (),
) -> list[Pair]:
    search_dirs = [(root / "artifacts" / "oof", root / "artifacts" / "test", "accepted")]
    if include_low_cv:
        search_dirs.append(
            (
                root / "artifacts" / "low_cv" / "oof",
                root / "artifacts" / "low_cv" / "test",
                "low_cv",
            )
        )
    if include_stackers:
        search_dirs.append(
            (
                root / "artifacts" / "stackers" / "oof",
                root / "artifacts" / "stackers" / "test",
                "stackers",
            )
        )
        if include_low_cv:
            search_dirs.append(
                (
                    root / "artifacts" / "stackers" / "low_cv" / "oof",
                    root / "artifacts" / "stackers" / "low_cv" / "test",
                    "stackers_low_cv",
                )
            )

    pairs: list[Pair] = []
    seen_names: set[str] = set()
    for oof_dir, test_dir, source in search_dirs:
        if not oof_dir.exists() or not test_dir.exists():
            continue
        for oof_path in sorted(oof_dir.glob("*.npy")):
            name = base_from_oof(oof_path)
            if name is None:
                continue
            if excluded_by_name(
                name,
                run_name=run_name,
                include_stackers=include_stackers,
                exclude_name_tokens=exclude_name_tokens,
            ):
                continue
            if name in seen_names:
                print(f"Skip duplicate model name: {name}", flush=True)
                continue
            test_path = find_test_pred(test_dir, name)
            if test_path is None:
                print(f"Skip missing test pair: {name}", flush=True)
                continue
            pairs.append(Pair(name=name, oof_path=oof_path, test_path=test_path, source=source))
            seen_names.add(name)
    return pairs


def load_prediction(path: Path, expected_rows: int) -> np.ndarray:
    pred = np.load(path)
    if pred.ndim == 3:
        pred = pred.mean(axis=0)
    if pred.shape != (expected_rows, len(CLASSES)):
        raise ValueError(f"{path}: shape {pred.shape}, expected {(expected_rows, len(CLASSES))}")
    if not np.isfinite(pred).all():
        raise ValueError(f"{path}: contains non-finite values")
    return clip_probs(pred)


def load_all_predictions(
    pairs: list[Pair],
    y: np.ndarray,
    n_test: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    oofs: list[np.ndarray] = []
    tests: list[np.ndarray] = []
    rows: list[dict[str, object]] = []

    print("\nLoading prediction pairs", flush=True)
    for pair in pairs:
        oof = load_prediction(pair.oof_path, len(y))
        test = load_prediction(pair.test_path, n_test)
        cv = multiclass_score(y, oof)
        ll = log_loss(y, oof, labels=list(range(len(CLASSES))))
        rows.append(
            {
                "name": pair.name,
                "source": pair.source,
                "cv": cv,
                "logloss": ll,
                "oof_path": str(pair.oof_path),
                "test_path": str(pair.test_path),
            }
        )
        oofs.append(oof)
        tests.append(test)
        print(f"  {pair.name:28s} {pair.source:8s} cv={cv:.6f} logloss={ll:.6f}", flush=True)

    summary = pd.DataFrame(rows).sort_values(["cv", "logloss"], ascending=[False, True])
    summary = summary.reset_index(drop=True)
    oof3 = np.stack(oofs, axis=1).astype(np.float32)
    test3 = np.stack(tests, axis=1).astype(np.float32)
    return oof3, test3, summary


def build_features(pred3d: np.ndarray, feature_mode: str) -> np.ndarray:
    n_rows, n_models, n_classes = pred3d.shape
    flat_prob = pred3d.reshape(n_rows, n_models * n_classes).astype(np.float32)

    if feature_mode == "prob":
        return flat_prob

    flat_logit = prob_values_to_logit(pred3d).reshape(n_rows, n_models * n_classes)
    if feature_mode == "logit":
        return flat_logit

    if feature_mode == "both":
        return np.concatenate([flat_prob, flat_logit], axis=1).astype(np.float32)

    if feature_mode == "both_stats":
        mean = pred3d.mean(axis=1)
        std = pred3d.std(axis=1)
        mn = pred3d.min(axis=1)
        mx = pred3d.max(axis=1)
        winners = pred3d.argmax(axis=2)
        votes = np.stack([(winners == cls).mean(axis=1) for cls in range(n_classes)], axis=1)
        confidence = pred3d.max(axis=2)
        sorted_pred = np.sort(pred3d, axis=2)
        gap = sorted_pred[:, :, -1] - sorted_pred[:, :, -2]
        entropy = -(pred3d * np.log(np.clip(pred3d, EPS, 1.0))).sum(axis=2)
        stats = np.concatenate(
            [
                mean,
                std,
                mn,
                mx,
                mx - mn,
                votes.astype(np.float32),
                confidence.mean(axis=1, keepdims=True),
                confidence.std(axis=1, keepdims=True),
                gap.mean(axis=1, keepdims=True),
                gap.std(axis=1, keepdims=True),
                entropy.mean(axis=1, keepdims=True),
                entropy.std(axis=1, keepdims=True),
            ],
            axis=1,
        ).astype(np.float32)
        return np.concatenate([flat_prob, flat_logit, stats], axis=1).astype(np.float32)

    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def make_candidates(args: argparse.Namespace) -> list[Candidate]:
    if args.quick:
        return [
            Candidate(
                name="logit_lr0p020_wd1e-4",
                feature_mode="logit",
                lr=0.020,
                weight_decay=1e-4,
                epochs=max(40, min(args.epochs, 120)),
                batch_size=None,
                seed_offset=0,
            )
        ]

    return [
        Candidate("logit_lr0p020_wd1e-4", "logit", 0.020, 1e-4, args.epochs, None, 0),
        Candidate("logit_lr0p010_wd3e-4", "logit", 0.010, 3e-4, args.epochs, None, 100),
        Candidate("both_lr0p010_wd3e-4", "both", 0.010, 3e-4, args.epochs, None, 200),
        Candidate("bothstats_lr0p006_wd5e-4", "both_stats", 0.006, 5e-4, args.epochs, None, 300),
    ]


def fit_one_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    candidate: Candidate,
    seed: int,
    device: torch.device,
    class_boost: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    seed_everything(seed)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    model = TorchMulticlassLR(X_train.shape[1], len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=candidate.lr,
        weight_decay=candidate.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(reduction="none")

    cw = np.ones(len(CLASSES), dtype=np.float32)
    present_classes = np.unique(y_train)
    present_weights = compute_class_weight(class_weight="balanced", classes=present_classes, y=y_train)
    cw[present_classes] = present_weights.astype(np.float32)
    for cls, boost in class_boost.items():
        cw[cls] *= boost
    sample_weight = cw[y_train].astype(np.float32)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)

    if candidate.batch_size is None or candidate.batch_size >= len(y_train):
        X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
        y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
        weight_t = torch.tensor(sample_weight, dtype=torch.float32, device=device)
        for _ in range(candidate.epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = (criterion(model(X_train_t), y_train_t) * weight_t).mean()
            loss.backward()
            optimizer.step()
        del X_train_t, y_train_t, weight_t
    else:
        rng = np.random.default_rng(seed)
        X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
        y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
        weight_t = torch.tensor(sample_weight, dtype=torch.float32, device=device)
        n_batches = math.ceil(len(y_train) / candidate.batch_size)
        for _ in range(candidate.epochs):
            order = rng.permutation(len(y_train))
            for batch in range(n_batches):
                idx = order[batch * candidate.batch_size : (batch + 1) * candidate.batch_size]
                idx_t = torch.tensor(idx, dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(X_train_t.index_select(0, idx_t))
                loss = (criterion(logits, y_train_t.index_select(0, idx_t)) * weight_t.index_select(0, idx_t)).mean()
                loss.backward()
                optimizer.step()
        del X_train_t, y_train_t, weight_t

    model.eval()
    with torch.no_grad():
        val_pred = torch.softmax(model(X_val_t), dim=1).cpu().numpy()
        test_pred = torch.softmax(model(X_test_t), dim=1).cpu().numpy()

    del model, optimizer, X_val_t, X_test_t
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return clip_probs(val_pred), clip_probs(test_pred)


def train_candidate(
    X: np.ndarray,
    X_test: np.ndarray,
    y: np.ndarray,
    n_test: int,
    candidate: Candidate,
    folds: int,
    seed: int,
    device: torch.device,
    class_boost: dict[int, float],
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((n_test, len(CLASSES)), dtype=np.float32)
    fold_scores: list[float] = []

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + candidate.seed_offset)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        t0 = time.time()
        val_pred, fold_test = fit_one_fold(
            X_train=X[tr_idx],
            y_train=y[tr_idx],
            X_val=X[va_idx],
            X_test=X_test,
            candidate=candidate,
            seed=seed + candidate.seed_offset + fold,
            device=device,
            class_boost=class_boost,
        )
        oof[va_idx] = val_pred
        test_pred += fold_test / folds
        score = multiclass_score(y[va_idx], val_pred)
        fold_scores.append(score)
        print(
            f"{candidate.name} fold {fold}/{folds}: "
            f"BAC={score:.6f} elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    return clip_probs(oof), clip_probs(test_pred), fold_scores


def next_version(root: Path, run_name: str) -> int:
    pattern = re.compile(rf"oof_{re.escape(run_name)}_v(\d+)\.npy$")
    versions: list[int] = []
    for oof_dir in [root / "artifacts" / "oof", root / "artifacts" / "stackers" / "oof"]:
        for path in oof_dir.glob(f"oof_{run_name}_v*.npy"):
            match = pattern.match(path.name)
            if match:
                versions.append(int(match.group(1)))
    return max(versions, default=0) + 1


def save_outputs(
    root: Path,
    save_name: str,
    oof: np.ndarray,
    test_pred: np.ndarray,
    sample_submission: pd.DataFrame,
    summary: pd.DataFrame,
    model_summary: pd.DataFrame,
    cv: float,
) -> None:
    oof_dir = root / "artifacts" / "stackers" / "oof"
    test_dir = root / "artifacts" / "stackers" / "test"
    report_dir = root / "artifacts" / "stackers" / "reports"
    sub_dir = root / "submissions" / "stackers"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    oof_path = oof_dir / f"oof_{save_name}.npy"
    test_path = test_dir / f"test_pred_{save_name}.npy"
    sub_path = sub_dir / f"submission_{save_name}.csv"
    score_sub_path = sub_dir / f"submission_{save_name}_auc_na_cv_{cv:.6f}.csv"
    summary_path = report_dir / f"summary_{save_name}.csv"
    model_summary_path = report_dir / f"base_models_{save_name}.csv"

    np.save(oof_path, clip_probs(oof).astype(np.float32))
    np.save(test_path, clip_probs(test_pred).astype(np.float32))

    sub = sample_submission.copy()
    sub[TARGET] = test_pred.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    sub.to_csv(score_sub_path, index=False)
    summary.to_csv(summary_path, index=False)
    model_summary.to_csv(model_summary_path, index=False)

    print("\nSaved outputs", flush=True)
    print("OOF:", oof_path, flush=True)
    print("Test:", test_path, flush=True)
    print("Submission:", sub_path, flush=True)
    print("Score submission:", score_sub_path, flush=True)
    print("Candidate summary:", summary_path, flush=True)
    print("Base model summary:", model_summary_path, flush=True)


def parse_class_boost(raw: str) -> dict[int, float]:
    if not raw:
        return {}
    result: dict[int, float] = {}
    for part in raw.split(","):
        key, value = part.split("=", 1)
        key = key.strip()
        if key in CLASS_TO_INT:
            cls = CLASS_TO_INT[key]
        else:
            cls = int(key)
        result[cls] = float(value)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-name", default="torch_lr_all")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--include-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true")
    parser.add_argument("--exclude-stackers", action="store_true")
    parser.add_argument(
        "--exclude-name-contains",
        default="",
        help="Comma-separated name tokens to exclude, for example: tabpfn,tabfn.",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument(
        "--class-boost",
        default="",
        help="Optional class boosts, e.g. STAR=1.02,QSO=1.01 or 2=1.02",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    seed_everything(args.seed)

    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(device_name)

    train = pd.read_csv(root / "input" / "train.csv", usecols=[ID, TARGET])
    test = pd.read_csv(root / "input" / "test.csv", usecols=[ID])
    sample_submission = pd.read_csv(root / "input" / "sample_submission.csv")
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()
    n_test = len(test)

    if args.sample_rows is not None:
        rng = np.random.default_rng(args.seed)
        sample_idx = np.sort(rng.choice(len(y), size=min(args.sample_rows, len(y)), replace=False))
        y_for_load = y
    else:
        sample_idx = None
        y_for_load = y

    version = args.version if args.version is not None else next_version(root, args.run_name)
    save_name = f"{args.run_name}_v{version}"
    include_stackers = args.include_stackers and not args.exclude_stackers
    exclude_name_tokens = tuple(
        token.strip().lower()
        for token in args.exclude_name_contains.split(",")
        if token.strip()
    )

    print("Project root:", root, flush=True)
    print("Run name:", save_name, flush=True)
    print("Device:", device, flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Train/test:", train.shape, test.shape, flush=True)
    print(
        "include_low_cv:",
        args.include_low_cv,
        "include_stackers:",
        include_stackers,
        "exclude_name_contains:",
        ",".join(exclude_name_tokens) if exclude_name_tokens else "",
        flush=True,
    )

    pairs = discover_pairs(
        root=root,
        include_low_cv=args.include_low_cv,
        include_stackers=include_stackers,
        run_name=args.run_name,
        exclude_name_tokens=exclude_name_tokens,
    )
    if len(pairs) < 3:
        raise RuntimeError(f"Need at least 3 prediction pairs; found {len(pairs)}")
    print(f"Discovered prediction pairs: {len(pairs)}", flush=True)

    oof3, test3, model_summary = load_all_predictions(pairs, y_for_load, n_test)
    print("\nTop base models by OOF CV", flush=True)
    print(model_summary[["name", "source", "cv", "logloss"]].head(30).to_string(index=False), flush=True)

    if sample_idx is not None:
        print(f"\nSample mode: using {len(sample_idx)} train rows for smoke test", flush=True)
        oof3_train = oof3[sample_idx]
        y_train = y[sample_idx]
    else:
        oof3_train = oof3
        y_train = y

    candidates = make_candidates(args)
    class_boost = parse_class_boost(args.class_boost)
    candidate_rows: list[dict[str, object]] = []
    best_score = -1.0
    best_name = ""
    best_oof: np.ndarray | None = None
    best_test: np.ndarray | None = None

    for candidate in candidates:
        print("\n" + "=" * 84, flush=True)
        print("Candidate:", json.dumps(candidate.__dict__, sort_keys=True), flush=True)
        print("=" * 84, flush=True)
        X = build_features(oof3_train, candidate.feature_mode)
        X_test = build_features(test3, candidate.feature_mode)
        print("Features:", X.shape, X_test.shape, flush=True)

        oof, test_pred, fold_scores = train_candidate(
            X=X,
            X_test=X_test,
            y=y_train,
            n_test=n_test,
            candidate=candidate,
            folds=args.folds,
            seed=args.seed,
            device=device,
            class_boost=class_boost,
        )
        score = multiclass_score(y_train, oof)
        ll = log_loss(y_train, oof, labels=list(range(len(CLASSES))))
        row = {
            "candidate": candidate.name,
            "feature_mode": candidate.feature_mode,
            "lr": candidate.lr,
            "weight_decay": candidate.weight_decay,
            "epochs": candidate.epochs,
            "cv": score,
            "logloss": ll,
            "fold_scores": "|".join(f"{s:.6f}" for s in fold_scores),
        }
        candidate_rows.append(row)
        print(f"Candidate OOF CV: {score:.6f} logloss={ll:.6f}", flush=True)

        if score > best_score:
            best_score = score
            best_name = candidate.name
            best_oof = oof
            best_test = test_pred

        del X, X_test
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = pd.DataFrame(candidate_rows).sort_values(["cv", "logloss"], ascending=[False, True])
    summary = summary.reset_index(drop=True)
    print("\nCandidate summary", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"\nBest candidate: {best_name} CV={best_score:.6f}", flush=True)

    if best_oof is None or best_test is None:
        raise RuntimeError("No candidate completed")

    if sample_idx is not None:
        print("Sample mode: not saving outputs.", flush=True)
    elif args.no_save:
        print("No-save mode: outputs were not written.", flush=True)
    else:
        save_outputs(
            root,
            save_name,
            best_oof,
            best_test,
            sample_submission,
            summary,
            model_summary,
            best_score,
        )


if __name__ == "__main__":
    main()
