#!/usr/bin/env python
"""Ridge + hill-climb ensemble for Playground Series S6E6.

This script is intentionally separate from satck.py. It reads existing
OOF/test prediction pairs, trains ridge meta-models on OOF predictions, runs
a balanced-accuracy hill climb over probability blends, then saves versioned
stacker outputs.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

ID = "id"
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
INT_TO_CLASS = {i: c for c, i in CLASS_TO_INT.items()}
EPS = 1e-6


def clip_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)
    p = np.nan_to_num(p, nan=1.0 / len(CLASSES), posinf=1.0 - EPS, neginf=EPS)
    p = np.clip(p, EPS, 1.0 - EPS)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def softmax_np(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z).astype(np.float32)
    return clip_probs(ez / ez.sum(axis=1, keepdims=True))


def logit_np(p: np.ndarray) -> np.ndarray:
    p = clip_probs(p)
    return np.log(p / (1.0 - p)).astype(np.float32)


def logprob_np(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(clip_probs(p), EPS, 1.0)).astype(np.float32)


def class_indices(y: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(y == c) for c in range(len(CLASSES))]


def bac_from_labels(pred: np.ndarray, class_idx: list[np.ndarray]) -> float:
    scores = []
    for cls, idx in enumerate(class_idx):
        if len(idx):
            scores.append(float(np.mean(pred[idx] == cls)))
    return float(np.mean(scores))


def bac_score(probs: np.ndarray, class_idx: list[np.ndarray]) -> float:
    return bac_from_labels(np.asarray(probs).argmax(axis=1), class_idx)


def safe_logloss(y: np.ndarray, probs: np.ndarray) -> float:
    return float(log_loss(y, clip_probs(probs), labels=[0, 1, 2]))


def base_from_oof(path: Path) -> str | None:
    if path.name.startswith("oof_") and path.suffix == ".npy":
        return path.stem[len("oof_") :]
    if path.name.startswith("xgb_") and path.suffix == ".npy":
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
            ]
        )
    for path in candidates:
        if path.exists():
            return path
    return None


def is_tabpfn_name(name: str) -> bool:
    lowered = name.lower()
    return "tabpfn" in lowered or "tabfn" in lowered


def is_stacker_name(name: str) -> bool:
    lowered = name.lower()
    prefixes = (
        "satck",
        "stack",
        "lr_stacker",
        "gpu_lr_stacker",
        "torch_lr_all",
        "ensemble_balacc",
        "balacc_ensemble",
        "ridge_hill",
        "ridge_ensemble",
        "hill_ensemble",
        "blend",
        "tabpfn_all",
        "tabfn_all",
        "tabpfn3_stacker",
    )
    return lowered.startswith(prefixes) or "stacker" in lowered


def infer_family(name: str) -> str:
    lowered = name.lower()
    checks = [
        ("xrealmlp", "xrealmlp"),
        ("realmlp_pytorch", "realmlp_pytorch"),
        ("realmlp", "realmlp"),
        ("catboost", "catboost"),
        ("cat_", "catboost"),
        ("xgb", "xgb"),
        ("lgbm", "lgbm"),
        ("tabpfn", "tabpfn"),
        ("tabfn", "tabpfn"),
        ("tabm", "tabm"),
        ("tabcl", "tabcl"),
        ("torch_lr", "torch_lr"),
        ("lr_stacker", "lr_stacker"),
        ("logreg", "logreg"),
        ("autoglounn", "autoglounn"),
        ("automl", "automl"),
        ("nn", "nn"),
    ]
    for token, family in checks:
        if token in lowered:
            return family
    return "other"


def should_skip_name(
    name: str,
    run_name: str,
    include_stackers: bool,
    include_tabpfn_stackers: bool,
    include_satck_source: bool,
) -> bool:
    lowered = name.lower()
    if "zone.identifier" in lowered:
        return True
    if lowered.startswith(run_name.lower()):
        return True
    if not include_satck_source and lowered.startswith("satck"):
        return True
    if is_stacker_name(name):
        if include_stackers:
            return False
        if include_tabpfn_stackers and is_tabpfn_name(name):
            return False
        return True
    return False


def discover_model_pairs(
    root: Path,
    include_low_cv: bool,
    include_stackers: bool,
    include_tabpfn_stackers: bool,
    include_satck_source: bool,
    run_name: str,
) -> list[tuple[str, Path, Path, str]]:
    search_dirs = [(root / "artifacts" / "oof", root / "artifacts" / "test", "accepted")]
    if include_low_cv:
        search_dirs.append(
            (
                root / "artifacts" / "low_cv" / "oof",
                root / "artifacts" / "low_cv" / "test",
                "low_cv",
            )
        )
    if include_stackers or include_tabpfn_stackers:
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

    pairs: list[tuple[str, Path, Path, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for oof_dir, test_dir, source in search_dirs:
        if not oof_dir.exists() or not test_dir.exists():
            continue
        oof_paths = sorted(oof_dir.glob("oof_*.npy")) + sorted(oof_dir.glob("xgb_*.npy"))
        for oof_path in oof_paths:
            name = base_from_oof(oof_path)
            if not name:
                continue
            if should_skip_name(
                name=name,
                run_name=run_name,
                include_stackers=include_stackers,
                include_tabpfn_stackers=include_tabpfn_stackers,
                include_satck_source=include_satck_source,
            ):
                continue
            test_path = find_test_pred(test_dir, name)
            if test_path is None:
                print(f"Skip missing test pair: {name}", flush=True)
                continue
            key = (name, str(oof_path), str(test_path))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((name, oof_path, test_path, source))
    return pairs


def load_preds(path: Path, expected_rows: int) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr.mean(axis=0)
    if arr.shape != (expected_rows, len(CLASSES)):
        raise ValueError(f"{path}: shape {arr.shape}, expected {(expected_rows, len(CLASSES))}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: contains non-finite values")
    return clip_probs(arr)


def load_model_tensor(
    root: Path,
    y: np.ndarray,
    n_test: int,
    args: argparse.Namespace,
    class_idx: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    pairs = discover_model_pairs(
        root=root,
        include_low_cv=args.include_low_cv,
        include_stackers=args.include_stackers,
        include_tabpfn_stackers=args.include_tabpfn_stackers,
        include_satck_source=args.include_satck_source,
        run_name=args.run_name,
    )
    oofs: list[np.ndarray] = []
    tests: list[np.ndarray] = []
    names: list[str] = []
    rows: list[dict[str, Any]] = []
    for name, oof_path, test_path, source in pairs:
        try:
            oof = load_preds(oof_path, len(y))
            tst = load_preds(test_path, n_test)
        except Exception as exc:
            print(f"Skip bad pair {name}: {exc}", flush=True)
            continue
        cv = bac_score(oof, class_idx)
        oofs.append(oof)
        tests.append(tst)
        names.append(name)
        rows.append(
            {
                "name": name,
                "source": source,
                "family": infer_family(name),
                "cv": cv,
                "logloss": safe_logloss(y, oof),
                "oof_path": str(oof_path),
                "test_path": str(test_path),
            }
        )
    if len(names) < 3:
        raise RuntimeError("Need at least 3 valid OOF/test prediction pairs")
    summary = pd.DataFrame(rows).sort_values("cv", ascending=False).reset_index(drop=True)
    return (
        np.stack(oofs, axis=1).astype(np.float32),
        np.stack(tests, axis=1).astype(np.float32),
        names,
        summary,
    )


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def make_meta_features(pred3d: np.ndarray, mode: str) -> np.ndarray:
    n_rows, n_models, n_classes = pred3d.shape
    pieces = []
    if mode in {"logit", "both", "all"}:
        pieces.append(logit_np(pred3d.reshape(-1, n_classes)).reshape(n_rows, n_models * n_classes))
    if mode in {"logprob", "both", "all"}:
        pieces.append(logprob_np(pred3d.reshape(-1, n_classes)).reshape(n_rows, n_models * n_classes))
    if mode in {"prob", "both", "all"}:
        pieces.append(pred3d.reshape(n_rows, n_models * n_classes).astype(np.float32))
    if not pieces:
        raise ValueError(f"Unknown feature mode: {mode}")
    return np.concatenate(pieces, axis=1).astype(np.float32)


def one_hot(y: np.ndarray) -> np.ndarray:
    out = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    out[np.arange(len(y)), y.astype(int)] = 1.0
    return out


def fit_predict_ridge_regression(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_tr).astype(np.float32)
    model = Ridge(alpha=alpha, fit_intercept=True, solver="lsqr", max_iter=3000, tol=1e-4)
    model.fit(X_tr_s, one_hot(y_tr), sample_weight=sample_weight)
    val_score = model.predict(X_val_s)
    test_score = model.predict(X_test_s)
    return softmax_np(val_score), softmax_np(test_score)


def fit_predict_ridge_classifier(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_tr).astype(np.float32)
    model = RidgeClassifier(alpha=alpha, fit_intercept=True, class_weight=None)
    model.fit(X_tr_s, y_tr, sample_weight=sample_weight)
    val_score = model.decision_function(X_val_s)
    test_score = model.decision_function(X_test_s)
    return softmax_np(val_score), softmax_np(test_score)


def train_ridge_candidates(
    y: np.ndarray,
    class_idx: list[np.ndarray],
    oof3d: np.ndarray,
    test3d: np.ndarray,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    features = make_meta_features(oof3d, args.ridge_feature_mode)
    test_features = make_meta_features(test3d, args.ridge_feature_mode)
    alphas = parse_float_list(args.ridge_alphas)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    candidates: list[dict[str, Any]] = []
    for family in args.ridge_families.split(","):
        family = family.strip()
        if not family:
            continue
        for alpha in alphas:
            name = f"ridge_{family}_a{str(alpha).replace('.', 'p')}_{args.ridge_feature_mode}"
            oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
            test = np.zeros((test_features.shape[0], len(CLASSES)), dtype=np.float32)
            print("\n" + "=" * 72, flush=True)
            print(name, flush=True)
            print("=" * 72, flush=True)
            for fold, (tr_idx, va_idx) in enumerate(skf.split(features, y), start=1):
                if family == "reg":
                    val_pred, test_pred = fit_predict_ridge_regression(
                        features[tr_idx],
                        y[tr_idx],
                        features[va_idx],
                        test_features,
                        alpha,
                    )
                elif family == "clf":
                    val_pred, test_pred = fit_predict_ridge_classifier(
                        features[tr_idx],
                        y[tr_idx],
                        features[va_idx],
                        test_features,
                        alpha,
                    )
                else:
                    raise ValueError(f"Unknown ridge family: {family}")
                oof[va_idx] = val_pred
                test += test_pred / args.folds
                fold_class_idx = class_indices(y[va_idx])
                print(f"Fold {fold} BAC: {bac_score(oof[va_idx], fold_class_idx):.6f}", flush=True)
                gc.collect()
            score = bac_score(oof, class_idx)
            ll = safe_logloss(y, oof)
            print(f"{name} OOF BAC: {score:.6f} logloss={ll:.6f}", flush=True)
            candidates.append(
                {
                    "kind": "ridge",
                    "name": name,
                    "cv": score,
                    "logloss": ll,
                    "oof": clip_probs(oof),
                    "test": clip_probs(test),
                    "details": {
                        "alpha": alpha,
                        "family": family,
                        "feature_mode": args.ridge_feature_mode,
                        "folds": args.folds,
                    },
                }
            )
    return candidates


def top_indices(summary: pd.DataFrame, names: list[str], k: int) -> list[int]:
    top_names = summary.head(k)["name"].tolist()
    name_to_idx = {name: i for i, name in enumerate(names)}
    return [name_to_idx[name] for name in top_names if name in name_to_idx]


def greedy_hill_blend(
    class_idx: list[np.ndarray],
    oof3d: np.ndarray,
    test3d: np.ndarray,
    names: list[str],
    summary: pd.DataFrame,
    pool_size: int,
    steps: int,
    alphas: list[float],
    min_delta: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pool = top_indices(summary, names, min(pool_size, len(names)))
    cur_idx = pool[0]
    cur_oof = oof3d[:, cur_idx, :].copy()
    cur_test = test3d[:, cur_idx, :].copy()
    cur_score = bac_score(cur_oof, class_idx)
    weights: dict[str, float] = {names[cur_idx]: 1.0}
    trace = []
    for step in range(1, steps + 1):
        best_score = cur_score
        best_idx = None
        best_alpha = None
        best_oof = None
        for idx in pool:
            base_oof = oof3d[:, idx, :]
            for alpha in alphas:
                cand = (1.0 - alpha) * cur_oof + alpha * base_oof
                score = bac_score(cand, class_idx)
                if score > best_score + min_delta:
                    best_score = score
                    best_idx = idx
                    best_alpha = alpha
                    best_oof = cand.astype(np.float32)
        if best_idx is None or best_alpha is None or best_oof is None:
            break
        for key in list(weights):
            weights[key] *= 1.0 - best_alpha
        weights[names[best_idx]] = weights.get(names[best_idx], 0.0) + best_alpha
        cur_oof = best_oof
        cur_test = ((1.0 - best_alpha) * cur_test + best_alpha * test3d[:, best_idx, :]).astype(
            np.float32
        )
        cur_score = best_score
        trace.append({"step": step, "add": names[best_idx], "alpha": best_alpha, "cv": cur_score})
        print(
            f"Hill step {step:02d}: add {names[best_idx]} alpha={best_alpha:.3f} cv={cur_score:.6f}",
            flush=True,
        )
    weights = {k: float(v) for k, v in sorted(weights.items(), key=lambda x: -x[1]) if v > 1e-6}
    return clip_probs(cur_oof), clip_probs(cur_test), {"weights": weights, "trace": trace}


def tune_class_offsets(
    y: np.ndarray,
    oof: np.ndarray,
    test: np.ndarray,
    class_idx: list[np.ndarray],
    rounds: int,
    span: float,
    grid_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    log_oof = np.log(np.clip(oof, EPS, 1.0))
    offsets = np.zeros(len(CLASSES), dtype=np.float32)
    best = bac_from_labels(np.argmax(log_oof + offsets[None, :], axis=1), class_idx)
    cur_span = float(span)
    for _ in range(rounds):
        improved = False
        deltas = np.linspace(-cur_span, cur_span, grid_points, dtype=np.float32)
        for cls in range(len(CLASSES)):
            best_cls = best
            best_offsets = offsets.copy()
            for delta in deltas:
                trial = offsets.copy()
                trial[cls] += delta
                trial -= trial.mean()
                score = bac_from_labels(np.argmax(log_oof + trial[None, :], axis=1), class_idx)
                if score > best_cls:
                    best_cls = score
                    best_offsets = trial
            if best_cls > best:
                best = best_cls
                offsets = best_offsets
                improved = True
        cur_span *= 0.5
        if not improved and cur_span < 0.003:
            break
    oof_adj = softmax_np(np.log(np.clip(oof, EPS, 1.0)) + offsets[None, :])
    test_adj = softmax_np(np.log(np.clip(test, EPS, 1.0)) + offsets[None, :])
    return oof_adj, test_adj, offsets


def next_version(root: Path, run_name: str) -> int:
    pattern = re.compile(rf"^oof_{re.escape(run_name)}_v(\d+)\.npy$")
    versions = []
    for oof_dir in [root / "artifacts" / "stackers" / "oof", root / "artifacts" / "oof"]:
        for path in oof_dir.glob(f"oof_{run_name}_v*.npy"):
            m = pattern.match(path.name)
            if m:
                versions.append(int(m.group(1)))
    return max(versions, default=0) + 1


def output_dirs(root: Path) -> tuple[Path, Path, Path, Path]:
    oof_dir = root / "artifacts" / "stackers" / "oof"
    test_dir = root / "artifacts" / "stackers" / "test"
    sub_dir = root / "submissions" / "stackers"
    meta_dir = root / "artifacts" / "stackers" / "metadata"
    for path in [oof_dir, test_dir, sub_dir, meta_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return oof_dir, test_dir, sub_dir, meta_dir


def save_candidate(
    root: Path,
    save_name: str,
    version: int,
    cand: dict[str, Any],
    y: np.ndarray,
    class_idx: list[np.ndarray],
    force: bool,
) -> dict[str, str]:
    oof_dir, test_dir, sub_dir, _ = output_dirs(root)
    full_name = f"{save_name}_v{version}"
    cv = float(cand["cv"])
    oof_path = oof_dir / f"oof_{full_name}.npy"
    test_path = test_dir / f"test_pred_{full_name}.npy"
    sub_path = sub_dir / f"submission_{full_name}_auc_na_cv_{cv:.6f}_no_{version}.csv"
    for path in [oof_path, test_path, sub_path]:
        if path.exists() and not force:
            raise FileExistsError(f"Refusing to overwrite {path}; rerun with --force")
    oof = clip_probs(cand["oof"]).astype(np.float32)
    test = clip_probs(cand["test"]).astype(np.float32)
    np.save(oof_path, oof)
    np.save(test_path, test)
    sub = pd.read_csv(root / "input" / "sample_submission.csv")
    sub[TARGET] = test.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    print(f"Saved {save_name}: cv={bac_score(oof, class_idx):.6f} logloss={safe_logloss(y, oof):.6f}", flush=True)
    print("  OOF:", oof_path, flush=True)
    print("  Test:", test_path, flush=True)
    print("  Submission:", sub_path, flush=True)
    return {"oof": str(oof_path), "test": str(test_path), "submission": str(sub_path)}


def candidate_table(candidates: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for cand in candidates:
        rows.append(
            {
                "kind": cand["kind"],
                "name": cand["name"],
                "cv": cand["cv"],
                "logloss": cand["logloss"],
                "details": json.dumps(cand.get("details", {}), sort_keys=True),
            }
        )
    return pd.DataFrame(rows).sort_values(["cv", "logloss"], ascending=[False, True])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ridge and hill-climb ensembles.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-name", default="ridge_hill_ensemble")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--include-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true")
    parser.add_argument("--include-tabpfn-stackers", action="store_true")
    parser.add_argument("--include-satck-source", action="store_true")
    parser.add_argument("--ridge-alphas", default="0.03,0.05,0.08,0.1,0.15,0.2,0.3,0.5,0.8,1.0,1.5,2.0,3.0")
    parser.add_argument("--ridge-feature-mode", choices=["prob", "logit", "logprob", "both", "all"], default="both")
    parser.add_argument("--ridge-families", default="reg,clf", help="Comma list from: reg,clf")
    parser.add_argument("--skip-ridge", action="store_true")
    parser.add_argument("--skip-hill", action="store_true")
    parser.add_argument("--hill-pool", type=int, default=60)
    parser.add_argument("--hill-steps", type=int, default=50)
    parser.add_argument("--hill-alphas", default="0.01,0.02,0.03,0.04,0.06,0.08,0.10,0.15,0.20,0.30")
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--offset-rounds", type=int, default=3)
    parser.add_argument("--offset-span", type=float, default=0.12)
    parser.add_argument("--offset-grid-points", type=int, default=13)
    parser.add_argument("--no-offsets", action="store_true")
    parser.add_argument("--save", action="store_true", help="Write OOF/test/submission outputs.")
    parser.add_argument("--save-all", action="store_true", help="When --save is used, also save best ridge and best hill.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    train = pd.read_csv(root / "input" / "train.csv", usecols=[ID, TARGET])
    test = pd.read_csv(root / "input" / "test.csv", usecols=[ID])
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()
    class_idx = class_indices(y)

    print("Project root:", root, flush=True)
    print("Run name:", args.run_name, flush=True)
    print("include_low_cv:", args.include_low_cv, flush=True)
    print("include_stackers:", args.include_stackers, flush=True)
    print("include_tabpfn_stackers:", args.include_tabpfn_stackers, flush=True)

    oof3d, test3d, names, summary = load_model_tensor(root, y, len(test), args, class_idx)
    print(f"OOF tensor: {oof3d.shape} Test tensor: {test3d.shape}", flush=True)
    print("Used base models:", len(names), flush=True)
    print(summary[["name", "source", "family", "cv", "logloss"]].head(120).to_string(index=False), flush=True)

    candidates: list[dict[str, Any]] = []
    if not args.skip_ridge:
        candidates.extend(train_ridge_candidates(y, class_idx, oof3d, test3d, args))

    if not args.skip_hill:
        hill_oof, hill_test, details = greedy_hill_blend(
            class_idx=class_idx,
            oof3d=oof3d,
            test3d=test3d,
            names=names,
            summary=summary,
            pool_size=args.hill_pool,
            steps=args.hill_steps,
            alphas=parse_float_list(args.hill_alphas),
            min_delta=args.min_delta,
        )
        candidates.append(
            {
                "kind": "hill",
                "name": "hill_prob_greedy",
                "cv": bac_score(hill_oof, class_idx),
                "logloss": safe_logloss(y, hill_oof),
                "oof": hill_oof,
                "test": hill_test,
                "details": details,
            }
        )

    if not args.no_offsets:
        extra = []
        for cand in candidates:
            oof_adj, test_adj, offsets = tune_class_offsets(
                y=y,
                oof=cand["oof"],
                test=cand["test"],
                class_idx=class_idx,
                rounds=args.offset_rounds,
                span=args.offset_span,
                grid_points=args.offset_grid_points,
            )
            extra.append(
                {
                    "kind": f"{cand['kind']}_offset",
                    "name": f"{cand['name']}_offset",
                    "cv": bac_score(oof_adj, class_idx),
                    "logloss": safe_logloss(y, oof_adj),
                    "oof": oof_adj,
                    "test": test_adj,
                    "details": {**cand.get("details", {}), "offsets": offsets.tolist()},
                }
            )
        candidates.extend(extra)

    table = candidate_table(candidates)
    print("\nCandidate summary")
    print(table[["kind", "name", "cv", "logloss"]].to_string(index=False), flush=True)
    best_row = table.iloc[0]
    best = next(c for c in candidates if c["kind"] == best_row["kind"] and c["name"] == best_row["name"])
    print("\nBest candidate:")
    print(json.dumps({k: best[k] for k in ["kind", "name", "cv", "logloss"]}, indent=2), flush=True)

    version = next_version(root, args.run_name)
    _, _, _, meta_dir = output_dirs(root)
    table.to_csv(meta_dir / f"{args.run_name}_v{version}_candidates.csv", index=False)
    summary.to_csv(meta_dir / f"{args.run_name}_v{version}_base_models.csv", index=False)

    saved = {}
    if args.save:
        saved["overall"] = save_candidate(root, args.run_name, version, best, y, class_idx, args.force)
        if args.save_all:
            ridge_rows = table[table["kind"].str.startswith("ridge")]
            if len(ridge_rows):
                row = ridge_rows.iloc[0]
                cand = next(c for c in candidates if c["kind"] == row["kind"] and c["name"] == row["name"])
                saved["ridge"] = save_candidate(root, "ridge_ensemble", version, cand, y, class_idx, args.force)
            hill_rows = table[table["kind"].str.startswith("hill")]
            if len(hill_rows):
                row = hill_rows.iloc[0]
                cand = next(c for c in candidates if c["kind"] == row["kind"] and c["name"] == row["name"])
                saved["hill"] = save_candidate(root, "hill_ensemble", version, cand, y, class_idx, args.force)
    else:
        print("\nNo OOF/test/submission saved. Use --save only if you want outputs.", flush=True)

    meta = {
        "run_name": args.run_name,
        "version": version,
        "best": {k: best[k] for k in ["kind", "name", "cv", "logloss"]},
        "args": vars(args),
        "saved": saved,
    }
    with open(meta_dir / f"{args.run_name}_v{version}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
