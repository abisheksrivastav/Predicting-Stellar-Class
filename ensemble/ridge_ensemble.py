#!/usr/bin/env python
"""Regularized ridge-only ensemble for Playground Series S6E6.

The ensemble consumes existing OOF/test probability pairs and trains a
class-wise ridge regression meta-model. Penalties are normalized by training
weight, so alpha values remain meaningful as the dataset size changes.

There is deliberately no hill climb or OOF-tuned class-offset step here.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from ridge_hill_ensemble import (
    CLASS_TO_INT,
    CLASSES,
    ID,
    INT_TO_CLASS,
    TARGET,
    bac_score,
    class_indices,
    clip_probs,
    load_model_tensor,
    safe_logloss,
)


def parse_float_list(value: str) -> list[float]:
    values = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    if not values or any(item <= 0 for item in values):
        raise ValueError("All ridge alphas must be positive")
    return values


def feature_transform(values: np.ndarray, mode: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if mode == "prob":
        return values
    if mode == "logprob":
        return np.log(np.clip(values, 1e-6, 1.0)).astype(np.float32)
    if mode == "logit":
        p = np.clip(values, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).astype(np.float32)
    raise ValueError(f"Unknown feature mode: {mode}")


def weighted_stats(
    values: np.ndarray,
    weights: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    total_weight = float(weights.sum())
    n_features = values.shape[1]
    sum_x = np.zeros(n_features, dtype=np.float64)
    sum_x2 = np.zeros(n_features, dtype=np.float64)
    for start in range(0, len(values), chunk_size):
        stop = min(start + chunk_size, len(values))
        x = np.asarray(values[start:stop], dtype=np.float64)
        w = np.asarray(weights[start:stop], dtype=np.float64)[:, None]
        sum_x += np.sum(x * w, axis=0)
        sum_x2 += np.sum(x * x * w, axis=0)
    mean = sum_x / total_weight
    variance = np.maximum(sum_x2 / total_weight - mean * mean, 1e-8)
    return mean, np.sqrt(variance)


def ridge_coefficients(
    values: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    alphas: list[float],
    chunk_size: int,
) -> tuple[np.ndarray, float]:
    """Solve every normalized ridge penalty from one eigendecomposition."""
    n_features = values.shape[1]
    total_weight = float(weights.sum())
    target_mean = float(np.dot(weights.astype(np.float64), target) / total_weight)
    xtx = np.zeros((n_features, n_features), dtype=np.float64)
    xty = np.zeros(n_features, dtype=np.float64)

    for start in range(0, len(values), chunk_size):
        stop = min(start + chunk_size, len(values))
        x = (np.asarray(values[start:stop], dtype=np.float64) - mean) / scale
        w = np.asarray(weights[start:stop], dtype=np.float64)
        yc = np.asarray(target[start:stop], dtype=np.float64) - target_mean
        xtx += x.T @ (x * w[:, None])
        xty += x.T @ (yc * w)

    xtx /= total_weight
    xty /= total_weight
    eigenvalues, eigenvectors = np.linalg.eigh(xtx)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    projected = eigenvectors.T @ xty
    coefficients = np.column_stack(
        [eigenvectors @ (projected / (eigenvalues + alpha)) for alpha in alphas]
    )
    return coefficients.astype(np.float32), target_mean


def predict_scores(
    values: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    chunk_size: int,
) -> np.ndarray:
    result = np.empty((len(values), coefficients.shape[1]), dtype=np.float32)
    mean32 = mean.astype(np.float32)
    scale32 = scale.astype(np.float32)
    for start in range(0, len(values), chunk_size):
        stop = min(start + chunk_size, len(values))
        x = (np.asarray(values[start:stop], dtype=np.float32) - mean32) / scale32
        result[start:stop] = intercept + x @ coefficients
    return result


def weighted_stats_indexed(
    values: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    total_weight = float(weights.sum())
    n_features = values.shape[1]
    sum_x = np.zeros(n_features, dtype=np.float64)
    sum_x2 = np.zeros(n_features, dtype=np.float64)
    for start in range(0, len(indices), chunk_size):
        stop = min(start + chunk_size, len(indices))
        x = np.asarray(values[indices[start:stop]], dtype=np.float64)
        w = np.asarray(weights[start:stop], dtype=np.float64)[:, None]
        sum_x += np.sum(x * w, axis=0)
        sum_x2 += np.sum(x * x * w, axis=0)
    mean = sum_x / total_weight
    variance = np.maximum(sum_x2 / total_weight - mean * mean, 1e-8)
    return mean, np.sqrt(variance)


def ridge_coefficients_multi_indexed(
    values: np.ndarray,
    indices: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    alphas: list[float],
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit all classes and penalties from one normalized Gram matrix."""
    n_features = values.shape[1]
    n_targets = targets.shape[1]
    total_weight = float(weights.sum())
    target_mean = np.sum(targets * weights[:, None], axis=0, dtype=np.float64) / total_weight
    xtx = np.zeros((n_features, n_features), dtype=np.float64)
    xty = np.zeros((n_features, n_targets), dtype=np.float64)

    for start in range(0, len(indices), chunk_size):
        stop = min(start + chunk_size, len(indices))
        x = (np.asarray(values[indices[start:stop]], dtype=np.float64) - mean) / scale
        w = np.asarray(weights[start:stop], dtype=np.float64)
        yc = np.asarray(targets[start:stop], dtype=np.float64) - target_mean
        xtx += x.T @ (x * w[:, None])
        xty += x.T @ (yc * w[:, None])

    xtx /= total_weight
    xty /= total_weight
    eigenvalues, eigenvectors = np.linalg.eigh(xtx)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    projected = eigenvectors.T @ xty
    coefficients = np.stack(
        [
            eigenvectors @ (projected / (eigenvalues[:, None] + alpha))
            for alpha in alphas
        ],
        axis=2,
    )
    return coefficients.astype(np.float32), target_mean.astype(np.float32)


def predict_scores_multi(
    values: np.ndarray,
    indices: np.ndarray | None,
    mean: np.ndarray,
    scale: np.ndarray,
    coefficients: np.ndarray,
    intercept: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    n_rows = len(values) if indices is None else len(indices)
    n_targets = coefficients.shape[1]
    n_alphas = coefficients.shape[2]
    flat_coefficients = coefficients.reshape(coefficients.shape[0], -1)
    result = np.empty((n_rows, n_alphas, n_targets), dtype=np.float32)
    mean32 = mean.astype(np.float32)
    scale32 = scale.astype(np.float32)
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        rows = slice(start, stop) if indices is None else indices[start:stop]
        x = (np.asarray(values[rows], dtype=np.float32) - mean32) / scale32
        raw = (x @ flat_coefficients).reshape(stop - start, n_targets, n_alphas)
        result[start:stop] = np.transpose(raw + intercept[None, :, None], (0, 2, 1))
    return result


def softmax_alpha(scores: np.ndarray) -> np.ndarray:
    """Softmax a (rows, alphas, classes) score tensor."""
    scores = scores - scores.max(axis=2, keepdims=True)
    exp_scores = np.exp(scores).astype(np.float32)
    return exp_scores / exp_scores.sum(axis=2, keepdims=True)


def train_alpha_grid(
    y: np.ndarray,
    oof3d: np.ndarray,
    test3d: np.ndarray,
    alphas: list[float],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_alphas = len(alphas)
    oof_scores = np.zeros((len(y), n_alphas, len(CLASSES)), dtype=np.float32)
    test_scores = np.zeros((len(test3d), n_alphas, len(CLASSES)), dtype=np.float32)
    fold_scores = np.zeros((args.folds, n_alphas), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    all_class_oof = None
    all_class_test = None
    if args.feature_scope == "all_classes":
        all_class_oof = feature_transform(
            oof3d.reshape(len(oof3d), -1), args.feature_mode
        )
        all_class_test = feature_transform(
            test3d.reshape(len(test3d), -1), args.feature_mode
        )

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), 1):
        print("\n" + "=" * 72, flush=True)
        print(f"Fold {fold}/{args.folds}", flush=True)
        print("=" * 72, flush=True)
        y_train = y[train_idx]
        weights = compute_sample_weight("balanced", y_train).astype(np.float32)

        if args.feature_scope == "all_classes":
            targets = np.eye(len(CLASSES), dtype=np.float32)[y_train]
            mean, scale = weighted_stats_indexed(
                all_class_oof, train_idx, weights, args.chunk_size
            )
            coefficients, intercept = ridge_coefficients_multi_indexed(
                all_class_oof,
                train_idx,
                targets,
                weights,
                mean,
                scale,
                alphas,
                args.chunk_size,
            )
            oof_scores[valid_idx] = predict_scores_multi(
                all_class_oof,
                valid_idx,
                mean,
                scale,
                coefficients,
                intercept,
                args.chunk_size,
            )
            test_scores += predict_scores_multi(
                all_class_test,
                None,
                mean,
                scale,
                coefficients,
                intercept,
                args.chunk_size,
            ) / args.folds
            del targets, coefficients
            gc.collect()
        else:
            for cls in range(len(CLASSES)):
                train_values = feature_transform(oof3d[train_idx, :, cls], args.feature_mode)
                valid_values = feature_transform(oof3d[valid_idx, :, cls], args.feature_mode)
                test_values = feature_transform(test3d[:, :, cls], args.feature_mode)
                target = (y_train == cls).astype(np.float32)

                mean, scale = weighted_stats(train_values, weights, args.chunk_size)
                coefficients, intercept = ridge_coefficients(
                    train_values,
                    target,
                    weights,
                    mean,
                    scale,
                    alphas,
                    args.chunk_size,
                )
                oof_scores[valid_idx, :, cls] = predict_scores(
                    valid_values,
                    mean,
                    scale,
                    coefficients,
                    intercept,
                    args.chunk_size,
                )
                test_scores[:, :, cls] += predict_scores(
                    test_values,
                    mean,
                    scale,
                    coefficients,
                    intercept,
                    args.chunk_size,
                ) / args.folds
                del train_values, valid_values, test_values, coefficients
                gc.collect()

        valid_probs = softmax_alpha(oof_scores[valid_idx])
        valid_class_idx = class_indices(y[valid_idx])
        for alpha_idx, alpha in enumerate(alphas):
            fold_scores[fold - 1, alpha_idx] = bac_score(
                valid_probs[:, alpha_idx, :], valid_class_idx
            )
            print(
                f"  alpha={alpha:<9g} BAC={fold_scores[fold - 1, alpha_idx]:.6f}",
                flush=True,
            )

    return softmax_alpha(oof_scores), softmax_alpha(test_scores), fold_scores


def choose_alpha(alphas: list[float], fold_scores: np.ndarray, rule: str) -> int:
    means = fold_scores.mean(axis=0)
    best_idx = int(np.argmax(means))
    if rule == "best":
        return best_idx
    standard_error = float(fold_scores[:, best_idx].std(ddof=1) / math.sqrt(len(fold_scores)))
    threshold = means[best_idx] - standard_error
    eligible = [idx for idx, score in enumerate(means) if score >= threshold]
    return max(eligible, key=lambda idx: alphas[idx])


def next_version(root: Path, run_name: str) -> int:
    pattern = re.compile(rf"(?:oof_|submission_){re.escape(run_name)}_v(\d+)")
    versions: list[int] = []
    for parent in [root / "artifacts" / "stackers", root / "submissions" / "stackers"]:
        if not parent.exists():
            continue
        for path in parent.rglob(f"*{run_name}_v*"):
            match = pattern.search(path.name)
            if match:
                versions.append(int(match.group(1)))
    return max(versions, default=0) + 1


def save_outputs(
    root: Path,
    run_name: str,
    version: int,
    cv: float,
    oof: np.ndarray,
    test_pred: np.ndarray,
    accept_cv: float,
    force: bool,
) -> dict[str, str]:
    status = "accepted" if cv >= accept_cv else "low_cv"
    if status == "accepted":
        oof_dir = root / "artifacts" / "stackers" / "oof"
        test_dir = root / "artifacts" / "stackers" / "test"
    else:
        oof_dir = root / "artifacts" / "stackers" / "low_cv" / "oof"
        test_dir = root / "artifacts" / "stackers" / "low_cv" / "test"
    sub_dir = root / "submissions" / "stackers"
    report_dir = root / "artifacts" / "stackers" / "reports"
    for directory in [oof_dir, test_dir, sub_dir, report_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    model_name = f"{run_name}_v{version}"
    paths = {
        "oof": oof_dir / f"oof_{model_name}.npy",
        "test": test_dir / f"test_pred_{model_name}.npy",
        "submission": sub_dir / f"submission_{model_name}.csv",
        "scored_submission": sub_dir
        / f"submission_{model_name}_auc_na_cv_{cv:.6f}_no_{version}.csv",
    }
    for path in paths.values():
        if path.exists() and not force:
            raise FileExistsError(f"Refusing to overwrite {path}; use --force")

    np.save(paths["oof"], clip_probs(oof))
    np.save(paths["test"], clip_probs(test_pred))
    submission = pd.read_csv(root / "input" / "sample_submission.csv")
    submission[TARGET] = np.argmax(test_pred, axis=1)
    submission[TARGET] = submission[TARGET].map(INT_TO_CLASS)
    submission.to_csv(paths["submission"], index=False)
    submission.to_csv(paths["scored_submission"], index=False)

    print(f"\nSave status: {status}", flush=True)
    for label, path in paths.items():
        print(f"Saved {label}: {path}", flush=True)
    return {key: str(value) for key, value in paths.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ridge-only OOF ensemble (no hill climb).")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-name", default="ridge_only_ensemble")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--alphas",
        default="0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1.0",
        help="Sample-size-normalized ridge penalties.",
    )
    parser.add_argument("--feature-mode", choices=["prob", "logprob", "logit"], default="logprob")
    parser.add_argument(
        "--feature-scope",
        choices=["all_classes", "same_class"],
        default="same_class",
        help="Use matching-class probabilities by default; all_classes remains available for experiments.",
    )
    parser.add_argument("--selection-rule", choices=["one_se", "best"], default="one_se")
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--accept-cv", type=float, default=0.9700)
    parser.add_argument("--include-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true")
    parser.add_argument("--include-tabpfn-stackers", action="store_true")
    parser.add_argument("--include-satck-source", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    train = pd.read_csv(root / "input" / "train.csv", usecols=[ID, TARGET])
    test = pd.read_csv(root / "input" / "test.csv", usecols=[ID])
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()
    class_idx = class_indices(y)
    alphas = parse_float_list(args.alphas)

    # Reuse the mature artifact discovery/validation logic without invoking its
    # ridge or hill-climb training paths.
    args.ridge_feature_mode = args.feature_mode
    oof3d, test3d, names, base_summary = load_model_tensor(root, y, len(test), args, class_idx)
    if not args.include_tabpfn_stackers:
        keep = [idx for idx, name in enumerate(names) if not name.lower().startswith("tabpfn_artifact")]
        if len(keep) != len(names):
            removed = [name for idx, name in enumerate(names) if idx not in set(keep)]
            print("Excluded TabPFN stacker artifacts:", removed, flush=True)
            oof3d = oof3d[:, keep, :]
            test3d = test3d[:, keep, :]
            names = [names[idx] for idx in keep]
            base_summary = base_summary[base_summary["name"].isin(names)].reset_index(drop=True)

    print("Project root:", root, flush=True)
    print("Run name:", args.run_name, flush=True)
    print("Base models:", len(names), flush=True)
    print("Alphas:", alphas, flush=True)
    print("Selection rule:", args.selection_rule, flush=True)
    print("Hill climb: disabled", flush=True)
    print(base_summary[["name", "source", "family", "cv", "logloss"]].to_string(index=False), flush=True)

    oof_grid, test_grid, fold_scores = train_alpha_grid(y, oof3d, test3d, alphas, args)
    rows: list[dict[str, Any]] = []
    for idx, alpha in enumerate(alphas):
        rows.append(
            {
                "alpha": alpha,
                "mean_fold_cv": float(fold_scores[:, idx].mean()),
                "std_fold_cv": float(fold_scores[:, idx].std(ddof=1)),
                "overall_oof_cv": bac_score(oof_grid[:, idx, :], class_idx),
                "logloss": safe_logloss(y, oof_grid[:, idx, :]),
                **{f"fold_{fold + 1}": fold_scores[fold, idx] for fold in range(args.folds)},
            }
        )
    results = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
    selected_idx = choose_alpha(alphas, fold_scores, args.selection_rule)
    selected_alpha = alphas[selected_idx]
    selected_oof = clip_probs(oof_grid[:, selected_idx, :])
    selected_test = clip_probs(test_grid[:, selected_idx, :])
    selected_cv = bac_score(selected_oof, class_idx)

    print("\nAlpha summary", flush=True)
    print(results.to_string(index=False), flush=True)
    print(
        f"\nSelected alpha={selected_alpha:g} by {args.selection_rule}; "
        f"OOF BAC={selected_cv:.6f} logloss={safe_logloss(y, selected_oof):.6f}",
        flush=True,
    )

    version = next_version(root, args.run_name)
    paths = save_outputs(
        root,
        args.run_name,
        version,
        selected_cv,
        selected_oof,
        selected_test,
        args.accept_cv,
        args.force,
    )
    report_dir = root / "artifacts" / "stackers" / "reports"
    results_path = report_dir / f"{args.run_name}_v{version}_alphas.csv"
    models_path = report_dir / f"{args.run_name}_v{version}_base_models.csv"
    metadata_path = report_dir / f"{args.run_name}_v{version}_metadata.json"
    results.to_csv(results_path, index=False)
    base_summary.to_csv(models_path, index=False)
    metadata = {
        "run_name": args.run_name,
        "version": version,
        "selected_alpha": selected_alpha,
        "selection_rule": args.selection_rule,
        "cv": selected_cv,
        "logloss": safe_logloss(y, selected_oof),
        "base_models": len(names),
        "hill_climb": False,
        "paths": paths,
        "args": vars(args),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    print("Saved alpha report:", results_path, flush=True)
    print("Saved model report:", models_path, flush=True)
    print("Saved metadata:", metadata_path, flush=True)


if __name__ == "__main__":
    main()
