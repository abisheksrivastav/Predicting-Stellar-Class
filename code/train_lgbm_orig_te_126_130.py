#!/usr/bin/env python
"""Train five LightGBM models with RealMLP-style FE and original target stats.

Outputs:
  artifacts/oof/oof_lgbm_126.npy ... oof_lgbm_130.npy
  artifacts/test/test_pred_lgbm_126.npy ... test_pred_lgbm_130.npy
  submissions/submission_lgbm_126_auc_na_cv_*.csv ...
"""

from __future__ import annotations

import argparse
import gc
import importlib.abc
import sys
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold


warnings.filterwarnings("ignore")


class BlockOptionalDask(importlib.abc.MetaPathFinder):
    """LightGBM imports optional dask, which imports broken cupy in this env."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "dask" or fullname.startswith("dask."):
            raise ImportError("blocked optional dask import for LightGBM")
        return None


sys.meta_path.insert(0, BlockOptionalDask())

import lightgbm as lgb  # noqa: E402
from lightgbm import LGBMClassifier, early_stopping, log_evaluation  # noqa: E402

from train_xgb_orig_te_120_124 import (  # noqa: E402
    CLASS_NAMES,
    ID,
    INT_TO_CLASS,
    TARGET,
    add_fold_target_encoding,
    add_original_target_stats,
    build_features,
    class_weights,
    default_data_dir,
    default_root,
    encode_categories,
    load_orig_if_requested,
    metric,
    read_competition_data,
    resolve_orig_te_cols,
    seed_everything,
)


def variant_configs() -> dict[int, dict[str, Any]]:
    base = {
        "seed": 12642,
        "feature_set": "wide_binfreq_te",
        "te_smooth": 16.0,
        "orig_te_policy": "strong",
        "orig_te_smooth": 44.0,
        "use_orig_rows": False,
        "use_class_weights": True,
        "class_weight_power": 0.92,
        "description": "",
        "lgbm_params": {
            "objective": "multiclass",
            "num_class": len(CLASS_NAMES),
            "metric": "multi_logloss",
            "boosting_type": "gbdt",
            "learning_rate": 0.024,
            "n_estimators": 4500,
            "early_stopping_rounds": 180,
            "num_leaves": 96,
            "max_depth": -1,
            "min_child_samples": 80,
            "min_child_weight": 1e-3,
            "subsample": 0.84,
            "subsample_freq": 1,
            "colsample_bytree": 0.74,
            "reg_alpha": 0.25,
            "reg_lambda": 5.0,
            "min_split_gain": 0.02,
            "max_bin": 511,
            "extra_trees": False,
            "force_col_wise": True,
            "verbosity": -1,
        },
    }
    specs = {
        126: {
            "description": "LGBM wide_binfreq + original strong target stats.",
            "updates": {
                "seed": 12620,
                "feature_set": "wide_binfreq_te",
                "te_smooth": 16.0,
                "orig_te_policy": "strong",
                "orig_te_smooth": 40.0,
                "class_weight_power": 0.92,
                "lgbm_params": {
                    "learning_rate": 0.023,
                    "n_estimators": 4800,
                    "early_stopping_rounds": 200,
                    "num_leaves": 96,
                    "min_child_samples": 70,
                    "subsample": 0.84,
                    "colsample_bytree": 0.75,
                    "reg_alpha": 0.22,
                    "reg_lambda": 4.8,
                    "min_split_gain": 0.015,
                    "max_bin": 511,
                },
            },
        },
        127: {
            "description": "LGBM sky_flux + combo/category original target stats.",
            "updates": {
                "seed": 12621,
                "feature_set": "sky_flux_te",
                "te_smooth": 12.0,
                "orig_te_policy": "cat_combo",
                "orig_te_smooth": 34.0,
                "class_weight_power": 0.94,
                "lgbm_params": {
                    "learning_rate": 0.029,
                    "n_estimators": 3800,
                    "early_stopping_rounds": 170,
                    "num_leaves": 72,
                    "min_child_samples": 55,
                    "subsample": 0.86,
                    "colsample_bytree": 0.79,
                    "reg_alpha": 0.18,
                    "reg_lambda": 4.0,
                    "min_split_gain": 0.01,
                    "max_bin": 383,
                },
            },
        },
        128: {
            "description": "LGBM binfreq + original combo/bin stats plus orig rows.",
            "updates": {
                "seed": 12622,
                "feature_set": "binfreq_te",
                "te_smooth": 10.0,
                "orig_te_policy": "combo_bins",
                "orig_te_smooth": 58.0,
                "use_orig_rows": True,
                "class_weight_power": 0.90,
                "lgbm_params": {
                    "learning_rate": 0.019,
                    "n_estimators": 5200,
                    "early_stopping_rounds": 220,
                    "num_leaves": 128,
                    "min_child_samples": 95,
                    "subsample": 0.82,
                    "colsample_bytree": 0.72,
                    "reg_alpha": 0.36,
                    "reg_lambda": 5.8,
                    "min_split_gain": 0.03,
                    "max_bin": 511,
                    "extra_trees": True,
                },
            },
        },
        129: {
            "description": "LGBM wide_binfreq + all categorical original stats.",
            "updates": {
                "seed": 12623,
                "feature_set": "wide_binfreq_te",
                "te_smooth": 24.0,
                "orig_te_policy": "all_cat",
                "orig_te_smooth": 78.0,
                "class_weight_power": 0.88,
                "lgbm_params": {
                    "learning_rate": 0.015,
                    "n_estimators": 6500,
                    "early_stopping_rounds": 260,
                    "num_leaves": 160,
                    "min_child_samples": 130,
                    "subsample": 0.80,
                    "colsample_bytree": 0.68,
                    "reg_alpha": 0.55,
                    "reg_lambda": 7.2,
                    "min_split_gain": 0.05,
                    "max_bin": 767,
                },
            },
        },
        130: {
            "description": "LGBM wide_te faster diversity model with orig rows.",
            "updates": {
                "seed": 12624,
                "feature_set": "wide_te",
                "te_smooth": 8.0,
                "orig_te_policy": "strong",
                "orig_te_smooth": 28.0,
                "use_orig_rows": True,
                "class_weight_power": 1.0,
                "lgbm_params": {
                    "learning_rate": 0.034,
                    "n_estimators": 3400,
                    "early_stopping_rounds": 150,
                    "num_leaves": 56,
                    "max_depth": 8,
                    "min_child_samples": 45,
                    "subsample": 0.88,
                    "colsample_bytree": 0.82,
                    "reg_alpha": 0.10,
                    "reg_lambda": 3.2,
                    "min_split_gain": 0.0,
                    "max_bin": 383,
                    "extra_trees": True,
                },
            },
        },
    }

    out: dict[int, dict[str, Any]] = {}
    for vid, spec in specs.items():
        cfg = deepcopy(base)
        for key, value in spec["updates"].items():
            if key == "lgbm_params":
                cfg["lgbm_params"].update(value)
            else:
                cfg[key] = value
        cfg["description"] = spec["description"]
        out[vid] = cfg
    return out


def parse_variants(raw: str, available: dict[int, dict[str, Any]]) -> list[int]:
    if raw == "all":
        return sorted(available)
    ids: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        vid = int(token)
        if vid not in available:
            raise ValueError(f"Unknown variant {vid}; available={sorted(available)}")
        ids.append(vid)
    return ids


def clean_lgbm_frame(df: pd.DataFrame, features: list[str], cat_cols: list[str]) -> pd.DataFrame:
    out = df[features].copy()
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    cat_set = set(cat_cols)
    for col in features:
        if col in cat_set:
            out[col] = out[col].fillna(-1).astype("int32")
        else:
            out[col] = out[col].astype("float32")
    return out


def make_lgbm_params(cfg: dict[str, Any], seed: int, device_type: str, n_jobs: int) -> dict[str, Any]:
    params = deepcopy(cfg["lgbm_params"])
    params.update(
        {
            "random_state": seed,
            "n_jobs": n_jobs,
            "device_type": device_type,
        }
    )
    return params


def train_variant(
    root: Path,
    data_dir: Path,
    variant_id: int,
    cfg: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    orig: pd.DataFrame | None,
    folds: int,
    device_type: str,
    n_jobs: int,
    verbose_eval: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    print("=" * 80, flush=True)
    print(f"lgbm_{variant_id}: {cfg['description']}", flush=True)
    print("=" * 80, flush=True)
    seed_everything(cfg["seed"])

    X, y, X_test, _, test_id, cat_cols, combo_names, X_orig, y_orig = build_features(
        train=train,
        test=test,
        feature_set=cfg["feature_set"],
        orig=orig,
    )
    orig_te_cols = resolve_orig_te_cols(
        X=X,
        cat_cols=cat_cols,
        combo_names=combo_names,
        policy=cfg["orig_te_policy"],
    )
    print(
        f"Original target-stat policy={cfg['orig_te_policy']} "
        f"cols={len(orig_te_cols)} smooth={cfg['orig_te_smooth']} "
        f"use_orig_rows={cfg['use_orig_rows']}",
        flush=True,
    )

    y_np = y.to_numpy(dtype=np.int32)
    oof = np.zeros((len(X), len(CLASS_NAMES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASS_NAMES)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg["seed"])
    fold_scores: list[float] = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_np)), y_np), start=1):
        fold_seed = cfg["seed"] + 100 * fold
        print(f"Fold {fold}/{folds} seed={fold_seed}", flush=True)
        X_tr = X.iloc[tr_idx].copy()
        X_va = X.iloc[va_idx].copy()
        X_te = X_test.copy()
        X_or = None if X_orig is None else X_orig.copy()
        y_tr = y_np[tr_idx]
        y_va = y_np[va_idx]

        X_or_for_stats = X_or
        X_tr, X_va, X_te, X_or, added_te = add_fold_target_encoding(
            X_tr=X_tr,
            y_tr=y_tr,
            X_va=X_va,
            X_te=X_te,
            X_orig=X_or if cfg["use_orig_rows"] else None,
            te_cols=combo_names,
            seed=fold_seed,
            folds=min(5, folds),
            smooth=cfg["te_smooth"],
        )
        if not cfg["use_orig_rows"]:
            X_or = X_or_for_stats

        X_tr, X_va, X_te, X_or, added_orig_te = add_original_target_stats(
            X_tr=X_tr,
            X_va=X_va,
            X_te=X_te,
            X_or=X_or,
            y_orig=y_orig,
            cols=orig_te_cols,
            smooth=float(cfg["orig_te_smooth"]),
        )

        X_tr, X_va, X_te, X_or = encode_categories(
            X_tr,
            X_va,
            X_te,
            X_or if cfg["use_orig_rows"] else None,
            cat_cols,
        )

        if cfg["use_orig_rows"] and X_or is not None and y_orig is not None:
            X_fit = pd.concat([X_tr, X_or], axis=0, ignore_index=True)
            y_fit = np.concatenate([y_tr, y_orig.astype(np.int32)])
        else:
            X_fit = X_tr
            y_fit = y_tr

        features = list(X_fit.columns)
        cat_present = [c for c in cat_cols if c in features]
        X_fit_lgb = clean_lgbm_frame(X_fit, features, cat_present)
        X_va_lgb = clean_lgbm_frame(X_va, features, cat_present)
        X_te_lgb = clean_lgbm_frame(X_te, features, cat_present)
        print(
            f"  train={X_fit_lgb.shape} valid={X_va_lgb.shape} test={X_te_lgb.shape} "
            f"cat={len(cat_present)} added_te={len(added_te)} "
            f"added_orig_te={len(added_orig_te)}",
            flush=True,
        )

        sample_weight = (
            class_weights(y_fit, cfg["class_weight_power"])
            if cfg["use_class_weights"]
            else None
        )
        valid_weight = (
            class_weights(y_va, cfg["class_weight_power"])
            if cfg["use_class_weights"]
            else None
        )

        model = LGBMClassifier(
            **make_lgbm_params(cfg, fold_seed, device_type=device_type, n_jobs=n_jobs)
        )
        model.fit(
            X_fit_lgb,
            y_fit,
            sample_weight=sample_weight,
            eval_set=[(X_va_lgb, y_va)],
            eval_sample_weight=[valid_weight] if valid_weight is not None else None,
            categorical_feature=cat_present,
            callbacks=[
                early_stopping(
                    stopping_rounds=int(cfg["lgbm_params"]["early_stopping_rounds"]),
                    verbose=False,
                ),
                log_evaluation(period=verbose_eval),
            ],
        )

        va_probs = model.predict_proba(X_va_lgb).astype(np.float32)
        te_probs = model.predict_proba(X_te_lgb).astype(np.float32)
        oof[va_idx] = va_probs
        test_pred += te_probs / folds
        score = metric(y_va, va_probs)
        fold_scores.append(score)
        print(
            f"  fold score={score:.6f} best_iteration={model.best_iteration_}",
            flush=True,
        )

        del model, X_tr, X_va, X_te, X_or, X_fit
        del X_fit_lgb, X_va_lgb, X_te_lgb, sample_weight, valid_weight
        del va_probs, te_probs
        gc.collect()

    cv = metric(y_np, oof)
    ll = log_loss(y_np, np.clip(oof, 1e-15, 1.0 - 1e-15), labels=[0, 1, 2])
    print(
        f"lgbm_{variant_id} OOF CV={cv:.6f} logloss={ll:.6f} "
        f"folds={[round(s, 6) for s in fold_scores]}",
        flush=True,
    )
    return oof, test_pred, cv, ll


def save_variant(
    root: Path,
    data_dir: Path,
    variant_id: int,
    oof: np.ndarray,
    test_pred: np.ndarray,
    cv: float,
    ll: float,
) -> None:
    oof_dir = root / "artifacts" / "oof"
    test_dir = root / "artifacts" / "test"
    sub_dir = root / "submissions"
    report_dir = root / "artifacts" / "reports"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    oof_path = oof_dir / f"oof_lgbm_{variant_id}.npy"
    test_path = test_dir / f"test_pred_lgbm_{variant_id}.npy"
    np.save(oof_path, oof.astype(np.float32))
    np.save(test_path, test_pred.astype(np.float32))

    sub = pd.read_csv(data_dir / "sample_submission.csv")
    sub[TARGET] = np.argmax(test_pred, axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub_path = sub_dir / f"submission_lgbm_{variant_id}_auc_na_cv_{cv:.6f}.csv"
    sub.to_csv(sub_path, index=False)

    pd.DataFrame([{"name": f"lgbm_{variant_id}", "cv": cv, "logloss": ll}]).to_csv(
        report_dir / f"lgbm_{variant_id}_metrics.csv", index=False
    )

    print(f"Saved lgbm_{variant_id}", flush=True)
    print(f"  {oof_path}", flush=True)
    print(f"  {test_path}", flush=True)
    print(f"  {sub_path}", flush=True)

    if root == Path("/kaggle/working"):
        np.save(root / f"oof_lgbm_{variant_id}.npy", oof.astype(np.float32))
        np.save(root / f"test_pred_lgbm_{variant_id}.npy", test_pred.astype(np.float32))
        sub.to_csv(root / f"submission_lgbm_{variant_id}_cv_{cv:.6f}.csv", index=False)
        print("Saved flat Kaggle outputs in /kaggle/working", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--orig-path", type=Path, default=None)
    parser.add_argument("--variants", default="126,127,128,129,130")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--n-estimators-override", type=int, default=None)
    parser.add_argument("--early-stopping-override", type=int, default=None)
    parser.add_argument("--device-type", choices=["cpu", "gpu", "cuda"], default="cpu")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--verbose-eval", type=int, default=0)
    parser.add_argument("--no-save", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring extra notebook/runtime args: {unknown}", flush=True)
    return args


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    data_dir = args.data_dir.resolve() if args.data_dir else default_data_dir(root).resolve()
    available = variant_configs()
    variant_ids = parse_variants(args.variants, available)

    train, test = read_competition_data(data_dir)
    if args.sample_rows is not None:
        train = (
            train.groupby(TARGET, group_keys=False)
            .sample(frac=min(1.0, args.sample_rows / len(train)), random_state=42)
            .sort_values(ID)
            .reset_index(drop=True)
        )
        test = (
            test.sample(n=min(max(args.sample_rows // 2, 1000), len(test)), random_state=42)
            .sort_values(ID)
            .reset_index(drop=True)
        )
        print(f"Using sample rows: train={len(train)} test={len(test)}", flush=True)

    orig_path = args.orig_path
    if orig_path is None:
        local_orig = data_dir / "star_classification.csv"
        kaggle_orig = Path(
            "/kaggle/input/datasets/fedesoriano/stellar-classification-dataset-sdss17/star_classification.csv"
        )
        orig_path = local_orig if local_orig.exists() else kaggle_orig
    orig = load_orig_if_requested(orig_path, train.columns.tolist())

    print(f"LightGBM version: {lgb.__version__}", flush=True)
    print(f"Root: {root}", flush=True)
    print(f"Data dir: {data_dir}", flush=True)
    print(f"Orig path: {orig_path}", flush=True)
    print(f"Train={train.shape} Test={test.shape}", flush=True)
    print(
        f"Variants={variant_ids} folds={args.folds} device_type={args.device_type} "
        f"n_jobs={args.n_jobs}",
        flush=True,
    )

    for variant_id in variant_ids:
        cfg = deepcopy(available[variant_id])
        if args.n_estimators_override is not None:
            cfg["lgbm_params"]["n_estimators"] = args.n_estimators_override
        if args.early_stopping_override is not None:
            cfg["lgbm_params"]["early_stopping_rounds"] = args.early_stopping_override

        oof, test_pred, cv, ll = train_variant(
            root=root,
            data_dir=data_dir,
            variant_id=variant_id,
            cfg=cfg,
            train=train,
            test=test,
            orig=orig,
            folds=args.folds,
            device_type=args.device_type,
            n_jobs=args.n_jobs,
            verbose_eval=args.verbose_eval,
        )
        if not args.no_save:
            save_variant(root, data_dir, variant_id, oof, test_pred, cv, ll)


if __name__ == "__main__":
    main()
