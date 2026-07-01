#!/usr/bin/env python
"""TabPFN ensemble over all OOF/test prediction files.

This stacker discovers all matching OOF/test prediction pairs, converts model
probabilities into stack features, appends the original competition features,
then trains a K-fold TabPFN multiclass stacker.

Outputs:
  artifacts/oof/oof_tabpfn_all_v{n}.npy
  artifacts/test/test_pred_tabpfn_all_v{n}.npy
  submissions/submission_tabpfn_all_v{n}.csv
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import gc
import importlib
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


ID = "id"
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
INT_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
EPS = 1e-6
LOGIT_CLIP = 20.0


@dataclass(frozen=True)
class Pair:
    name: str
    oof_path: Path
    test_path: Path
    source: str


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


def get_test_dir(artifact_root: Path) -> Path | None:
    for dirname in ["test", "test_pred", "test_preds", "pred", "preds"]:
        path = artifact_root / dirname
        if path.exists():
            return path
    return None


def has_oof_test_dirs(artifact_root: Path) -> bool:
    return (artifact_root / "oof").exists() and get_test_dir(artifact_root) is not None


def resolve_artifact_root(root: Path, artifact_root: Path | None) -> Path:
    if artifact_root is None:
        return root / "artifacts"
    artifact_root = artifact_root.resolve()
    if has_oof_test_dirs(artifact_root):
        return artifact_root
    if has_oof_test_dirs(artifact_root / "artifacts"):
        return artifact_root / "artifacts"
    return artifact_root


def discover_pairs(
    artifact_root: Path,
    include_low_cv: bool,
    include_stackers: bool,
    run_name: str,
) -> list[Pair]:
    test_dir = get_test_dir(artifact_root)
    search_dirs = []
    if test_dir is not None:
        search_dirs.append((artifact_root / "oof", test_dir, "accepted"))
    if include_low_cv:
        low_cv_root = artifact_root / "low_cv"
        low_cv_test_dir = get_test_dir(low_cv_root)
        if low_cv_test_dir is not None:
            search_dirs.append((low_cv_root / "oof", low_cv_test_dir, "low_cv"))
    if include_stackers:
        stacker_root = artifact_root / "stackers"
        stacker_test_dir = get_test_dir(stacker_root)
        if stacker_test_dir is not None:
            search_dirs.append((stacker_root / "oof", stacker_test_dir, "stackers"))
        if include_low_cv:
            stacker_low_cv_root = stacker_root / "low_cv"
            stacker_low_cv_test_dir = get_test_dir(stacker_low_cv_root)
            if stacker_low_cv_test_dir is not None:
                search_dirs.append((stacker_low_cv_root / "oof", stacker_low_cv_test_dir, "stackers_low_cv"))

    pairs: list[Pair] = []
    seen_names: set[str] = set()
    for oof_dir, test_dir, source in search_dirs:
        if not oof_dir.exists() or not test_dir.exists():
            continue
        for oof_path in sorted(oof_dir.glob("*.npy")):
            name = base_from_oof(oof_path)
            if name is None:
                continue
            if "Zone.Identifier" in name:
                continue
            if name.startswith(run_name) or name.startswith(f"{run_name}_"):
                continue
            name_l = name.lower()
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
    return np.stack(oofs, axis=1).astype(np.float32), np.stack(tests, axis=1).astype(np.float32), summary


def build_stack_features(pred3d: np.ndarray, mode: str) -> np.ndarray:
    n_rows, n_models, n_classes = pred3d.shape
    flat_prob = pred3d.reshape(n_rows, n_models * n_classes).astype(np.float32)
    flat_logit = prob_values_to_logit(pred3d).reshape(n_rows, n_models * n_classes)
    if mode == "prob":
        return flat_prob
    if mode == "logit":
        return flat_logit
    if mode == "both":
        return np.concatenate([flat_prob, flat_logit], axis=1).astype(np.float32)
    raise ValueError(f"Unknown feature mode: {mode}")


def make_raw_features(train: pd.DataFrame, test: pd.DataFrame, scale_raw: bool) -> tuple[np.ndarray, np.ndarray]:
    X_raw = train.drop(columns=[TARGET])
    if ID in X_raw.columns:
        X_raw = X_raw.drop(columns=[ID])
    T_raw = test.copy()
    if ID in T_raw.columns:
        T_raw = T_raw.drop(columns=[ID])

    X_raw = X_raw.apply(pd.to_numeric, errors="coerce")
    T_raw = T_raw.apply(pd.to_numeric, errors="coerce")
    med = X_raw.median(numeric_only=True)
    X_raw = X_raw.fillna(med).fillna(0.0).astype(np.float32)
    T_raw = T_raw.fillna(med).fillna(0.0).astype(np.float32)

    if scale_raw:
        scaler = StandardScaler()
        X_arr = scaler.fit_transform(X_raw).astype(np.float32)
        T_arr = scaler.transform(T_raw).astype(np.float32)
    else:
        X_arr = X_raw.to_numpy(dtype=np.float32)
        T_arr = T_raw.to_numpy(dtype=np.float32)
    return X_arr, T_arr


def parse_devices(raw: str):
    if raw != "auto":
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        return parts if len(parts) > 1 else parts[0]
    if torch.cuda.is_available():
        if torch.cuda.device_count() >= 2:
            return ["cuda:0", "cuda:1"]
        return "cuda:0"
    return "cpu"


def ensure_tabpfn(install_tabpfn: bool):
    try:
        return importlib.import_module("tabpfn").TabPFNClassifier
    except ModuleNotFoundError:
        if not install_tabpfn:
            raise ModuleNotFoundError(
                "No module named 'tabpfn'. Install it first, or rerun this script with "
                "--install-tabpfn. Example:\n"
                "  /home/abishek/miniconda3/envs/rapids-26.02/bin/python -m pip install tabpfn\n"
                "or:\n"
                "  /home/abishek/miniconda3/envs/rapids-26.02/bin/python -u "
                "ensemble/tabpfn_all_oof.py --install-tabpfn ..."
            ) from None
        print("Installing tabpfn...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn"])
        return importlib.import_module("tabpfn").TabPFNClassifier


@contextlib.contextmanager
def block_dask_imports():
    """Prevent LightGBM from importing Dask/CuPy inside RAPIDS environments."""
    orig_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (
            name == "dask"
            or name.startswith("dask.")
            or name == "distributed"
            or name.startswith("distributed.")
        ):
            raise ImportError("Dask disabled while importing LightGBM for TabPFN")
        return orig_import(name, globals, locals, fromlist, level)

    builtins.__import__ = guarded_import
    try:
        yield
    finally:
        builtins.__import__ = orig_import


def make_tabpfn_classifier(TabPFNClassifier, args: argparse.Namespace, devices, seed: int):
    kwargs = {
        "device": devices,
        "n_estimators": args.n_estimators,
        "balance_probabilities": True,
        "random_state": seed,
    }
    if args.ignore_pretraining_limits:
        kwargs["ignore_pretraining_limits"] = True

    while True:
        try:
            return TabPFNClassifier(**kwargs)
        except TypeError as exc:
            message = str(exc)
            removed = False
            for key in ["ignore_pretraining_limits", "random_state", "balance_probabilities"]:
                if key in kwargs and key in message:
                    print(f"TabPFN does not accept {key}; retrying without it.", flush=True)
                    kwargs.pop(key)
                    removed = True
                    break
            if not removed:
                raise


def explain_tabpfn_runtime_error(exc: Exception) -> None:
    text = str(exc)
    cls_name = exc.__class__.__name__
    if cls_name == "TabPFNLicenseError" or "License not yet accepted" in text:
        raise RuntimeError(
            "TabPFN model license is not accepted yet. This is not a training/code error.\n"
            "Local fix:\n"
            "  1. Open this URL and accept the license:\n"
            "     https://ux.priorlabs.ai/accept-license?hf_repo_id=tabpfn_3\n"
            "  2. Rerun the same command.\n"
            "Kaggle/offline fix:\n"
            "  Use the cached model input and pass:\n"
            "     --model-cache-dir /kaggle/input/models/prior-labsai/tabpfn-3/pytorch/default/1"
        ) from exc
    raise exc


def align_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    proba = np.asarray(proba, dtype=np.float32)
    aligned = np.zeros((proba.shape[0], len(CLASSES)), dtype=np.float32)
    for col_idx, cls in enumerate(classes):
        aligned[:, int(cls)] = proba[:, col_idx]
    return clip_probs(aligned)


def train_tabpfn_cv(
    X: np.ndarray,
    X_test: np.ndarray,
    y: np.ndarray,
    args: argparse.Namespace,
    devices,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    TabPFNClassifier = ensure_tabpfn(args.install_tabpfn)
    oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((X_test.shape[0], len(CLASSES)), dtype=np.float32)
    fold_scores: list[float] = []
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        t0 = time.time()
        clf = make_tabpfn_classifier(
            TabPFNClassifier=TabPFNClassifier,
            args=args,
            devices=devices,
            seed=args.seed + fold,
        )
        if args.max_train_rows_per_fold > 0 and len(tr_idx) > args.max_train_rows_per_fold:
            rng = np.random.default_rng(args.seed + fold)
            sampled = []
            per_class = max(1, args.max_train_rows_per_fold // len(CLASSES))
            for cls in range(len(CLASSES)):
                cls_idx = tr_idx[y[tr_idx] == cls]
                take = min(len(cls_idx), per_class)
                sampled.append(rng.choice(cls_idx, size=take, replace=False))
            sampled_idx = np.concatenate(sampled)
            if len(sampled_idx) < args.max_train_rows_per_fold:
                remaining = np.setdiff1d(tr_idx, sampled_idx, assume_unique=False)
                extra = min(len(remaining), args.max_train_rows_per_fold - len(sampled_idx))
                sampled_idx = np.concatenate(
                    [sampled_idx, rng.choice(remaining, size=extra, replace=False)]
                )
            tr_fit_idx = np.sort(sampled_idx)
            print(f"Fold {fold}: sampled train rows {len(tr_fit_idx):,}/{len(tr_idx):,}", flush=True)
        else:
            tr_fit_idx = tr_idx

        try:
            with block_dask_imports():
                clf.fit(X[tr_fit_idx], y[tr_fit_idx])
        except Exception as exc:
            explain_tabpfn_runtime_error(exc)
        val_proba = align_proba(clf.predict_proba(X[va_idx]), clf.classes_)
        fold_test = align_proba(clf.predict_proba(X_test), clf.classes_)
        oof[va_idx] = val_proba
        test_pred += fold_test / args.folds
        score = multiclass_score(y[va_idx], val_proba)
        fold_scores.append(score)
        print(
            f"Fold {fold}/{args.folds}: BAC={score:.6f} "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        del clf, val_proba, fold_test
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return clip_probs(oof), clip_probs(test_pred), fold_scores


def fit_full_test_pred(
    X: np.ndarray,
    X_test: np.ndarray,
    y: np.ndarray,
    args: argparse.Namespace,
    devices,
) -> np.ndarray:
    TabPFNClassifier = ensure_tabpfn(args.install_tabpfn)
    clf = make_tabpfn_classifier(
        TabPFNClassifier=TabPFNClassifier,
        args=args,
        devices=devices,
        seed=args.seed + 999,
    )
    print("Fitting full-data TabPFN model for test predictions...", flush=True)
    try:
        with block_dask_imports():
            clf.fit(X, y)
    except Exception as exc:
        explain_tabpfn_runtime_error(exc)
    test_pred = align_proba(clf.predict_proba(X_test), clf.classes_)
    del clf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return test_pred


def next_version(output_root: Path, run_name: str) -> int:
    pattern = re.compile(rf"oof_{re.escape(run_name)}_v(\d+)\.npy$")
    versions: list[int] = []
    for oof_dir in [output_root / "artifacts" / "oof", output_root / "artifacts" / "stackers" / "oof"]:
        for path in oof_dir.glob(f"oof_{run_name}_v*.npy"):
            match = pattern.match(path.name)
            if match:
                versions.append(int(match.group(1)))
    return max(versions, default=0) + 1


def save_outputs(
    output_root: Path,
    save_name: str,
    oof: np.ndarray,
    test_pred: np.ndarray,
    sample_submission: pd.DataFrame,
    model_summary: pd.DataFrame,
    fold_scores: list[float],
    cv: float,
) -> None:
    oof_dir = output_root / "artifacts" / "stackers" / "oof"
    test_dir = output_root / "artifacts" / "stackers" / "test"
    report_dir = output_root / "artifacts" / "stackers" / "reports"
    sub_dir = output_root / "submissions" / "stackers"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    oof_path = oof_dir / f"oof_{save_name}.npy"
    test_path = test_dir / f"test_pred_{save_name}.npy"
    sub_path = sub_dir / f"submission_{save_name}.csv"
    score_sub_path = sub_dir / f"submission_{save_name}_auc_na_cv_{cv:.6f}.csv"
    model_summary_path = report_dir / f"base_models_{save_name}.csv"
    fold_path = report_dir / f"folds_{save_name}.csv"

    np.save(oof_path, clip_probs(oof).astype(np.float32))
    np.save(test_path, clip_probs(test_pred).astype(np.float32))

    sub = sample_submission.copy()
    sub[TARGET] = test_pred.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    sub.to_csv(score_sub_path, index=False)

    model_summary.to_csv(model_summary_path, index=False)
    pd.DataFrame({"fold": range(1, len(fold_scores) + 1), "cv": fold_scores}).to_csv(
        fold_path, index=False
    )

    print("\nSaved outputs", flush=True)
    print("OOF:", oof_path, flush=True)
    print("Test:", test_path, flush=True)
    print("Submission:", sub_path, flush=True)
    print("Score submission:", score_sub_path, flush=True)
    print("Base model summary:", model_summary_path, flush=True)
    print("Fold scores:", fold_path, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run-name", default="tabpfn_all")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--feature-mode", choices=["prob", "logit", "both"], default="logit")
    parser.add_argument("--include-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true")
    parser.add_argument("--exclude-stackers", action="store_true")
    parser.add_argument("--no-raw", action="store_true")
    parser.add_argument("--scale-raw", action="store_true")
    parser.add_argument("--full-fit-test", action="store_true")
    parser.add_argument("--max-train-rows-per-fold", type=int, default=0)
    parser.add_argument("--install-tabpfn", action="store_true")
    parser.add_argument("--ignore-pretraining-limits", action="store_true", default=True)
    parser.add_argument("--model-cache-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    data_dir = (args.data_dir or (root / "input")).resolve()
    artifact_root = resolve_artifact_root(root, args.artifact_root)
    output_root = (args.output_root or root).resolve()
    include_stackers = args.include_stackers and not args.exclude_stackers
    devices = parse_devices(args.devices)
    seed_everything(args.seed)

    if args.model_cache_dir:
        cache_dir = Path(args.model_cache_dir)
        if str(cache_dir).startswith("/kaggle/input") and not cache_dir.exists():
            print(
                f"Requested TabPFN cache dir does not exist and /kaggle/input is read-only: {cache_dir}. "
                "Using /kaggle/working/tabpfn_cache instead.",
                flush=True,
            )
            cache_dir = Path("/kaggle/working/tabpfn_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TABPFN_MODEL_CACHE_DIR"] = str(cache_dir)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()

    print("Project root:", root, flush=True)
    print("Data dir:", data_dir, flush=True)
    print("Artifact root:", artifact_root, flush=True)
    print("Output root:", output_root, flush=True)
    print("Devices:", devices, flush=True)
    print("Torch CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU count:", torch.cuda.device_count(), flush=True)
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
    print("Train/test:", train.shape, test.shape, flush=True)
    print("include_low_cv:", args.include_low_cv, "include_stackers:", include_stackers, flush=True)

    pairs = discover_pairs(
        artifact_root=artifact_root,
        include_low_cv=args.include_low_cv,
        include_stackers=include_stackers,
        run_name=args.run_name,
    )
    if len(pairs) < 3:
        raise RuntimeError(f"Need at least 3 prediction pairs; found {len(pairs)}")
    print(f"Discovered prediction pairs: {len(pairs)}", flush=True)

    oof3, test3, model_summary = load_all_predictions(pairs, y, len(test))
    print("\nTop base models by OOF CV", flush=True)
    print(model_summary[["name", "source", "cv", "logloss"]].head(35).to_string(index=False), flush=True)

    X_stack = build_stack_features(oof3, args.feature_mode)
    T_stack = build_stack_features(test3, args.feature_mode)
    print("\nStack features:", X_stack.shape, T_stack.shape, flush=True)

    if not args.no_raw:
        X_raw, T_raw = make_raw_features(train, test, scale_raw=args.scale_raw)
        X = np.concatenate([X_stack, X_raw], axis=1).astype(np.float32)
        X_test = np.concatenate([T_stack, T_raw], axis=1).astype(np.float32)
        print("Raw features:", X_raw.shape, T_raw.shape, "scale_raw:", args.scale_raw, flush=True)
    else:
        X = X_stack
        X_test = T_stack
        print("Raw features disabled", flush=True)

    del oof3, test3, X_stack, T_stack
    gc.collect()

    version = args.version if args.version is not None else next_version(output_root, args.run_name)
    save_name = f"{args.run_name}_v{version}"
    print("Save name:", save_name, flush=True)
    print("Final features:", X.shape, X_test.shape, flush=True)

    if args.dry_run:
        print("Dry run complete; TabPFN training was not started.", flush=True)
        return

    oof, test_pred, fold_scores = train_tabpfn_cv(
        X=X,
        X_test=X_test,
        y=y,
        args=args,
        devices=devices,
    )
    cv = multiclass_score(y, oof)
    ll = log_loss(y, oof, labels=list(range(len(CLASSES))))
    print("\nFold scores:", [f"{s:.6f}" for s in fold_scores], flush=True)
    print(f"Overall OOF CV: {cv:.6f} logloss={ll:.6f}", flush=True)

    if args.full_fit_test:
        test_pred = fit_full_test_pred(X, X_test, y, args, devices)

    if args.no_save:
        print("No-save mode: outputs were not written.", flush=True)
    else:
        save_outputs(
            output_root=output_root,
            save_name=save_name,
            oof=oof,
            test_pred=test_pred,
            sample_submission=sample_submission,
            model_summary=model_summary,
            fold_scores=fold_scores,
            cv=cv,
        )


if __name__ == "__main__":
    main()
