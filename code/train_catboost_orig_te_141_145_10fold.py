#!/usr/bin/env python
"""Train CatBoost 141-145 with strong FE, original target stats, and 10 folds.

Kaggle outputs:
  /kaggle/working/oof_catboost_141.npy ... oof_catboost_145.npy
  /kaggle/working/test_pred_catboost_141.npy ... test_pred_catboost_145.npy
  /kaggle/working/submission_catboost_141_auc_na_cv_*.csv ...

The same files are also saved under:
  /kaggle/working/artifacts/oof
  /kaggle/working/artifacts/test
  /kaggle/working/submissions
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import time
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder
from sklearn.utils.class_weight import compute_class_weight


warnings.filterwarnings("ignore")

ID = "id"
TARGET = "class"
CLASS_NAMES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INT_TO_CLASS = {idx: name for name, idx in CLASS_TO_INT.items()}
EPS = 1e-6

COMP_DIR = Path("/kaggle/input/competitions/playground-series-s6e6")
ORIG_PATH = Path(
    "/kaggle/input/datasets/fedesoriano/stellar-classification-dataset-sdss17/star_classification.csv"
)
OUT_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()

FOLDS = 10
VARIANTS = [141, 142, 143, 144, 145]
USE_ORIG_ROWS_FOR_FIT = True
ORIG_TE_SMOOTH = 48.0
FOLD_TE_SMOOTH: float | str = "auto"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def metric(y_true: np.ndarray, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, np.argmax(probs, axis=1))


def clip_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return p / p.sum(axis=1, keepdims=True)


def spectral_type(g: pd.Series, r: pd.Series) -> pd.Series:
    return pd.cut(
        r - g,
        [-np.inf, -1, -0.5, 0, np.inf],
        labels=["M", "G/K", "A/F", "O/B"],
    ).astype(str)


def galaxy_population(u: pd.Series, r: pd.Series) -> pd.Series:
    return pd.cut(
        u - r,
        [-np.inf, 2.2, np.inf],
        labels=["Blue_Cloud", "Red_Sequence"],
    ).astype(str)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(COMP_DIR / "train.csv")
    test = pd.read_csv(COMP_DIR / "test.csv")
    if not ORIG_PATH.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {ORIG_PATH}. Attach the SDSS17 dataset."
        )
    orig = pd.read_csv(ORIG_PATH)
    if "spectral_type" not in orig.columns:
        orig["spectral_type"] = spectral_type(orig["g"], orig["r"])
    if "galaxy_population" not in orig.columns:
        orig["galaxy_population"] = galaxy_population(orig["u"], orig["r"])
    orig[TARGET] = orig[TARGET].map(CLASS_TO_INT)
    keep = [c for c in train.columns if c != ID]
    orig = orig[[c for c in keep if c in orig.columns]].copy()
    orig = orig[orig[TARGET].isin([0, 1, 2])].reset_index(drop=True)
    print(f"train={train.shape} test={test.shape} orig={orig.shape}", flush=True)
    return train, test, orig


def variant_configs() -> dict[int, dict[str, Any]]:
    base = {
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "task_type": "GPU",
        "devices": "0",
        "allow_writing_files": False,
        "od_type": "Iter",
        "verbose": 250,
        "border_count": 254,
        "random_seed": 42,
    }
    configs = {
        141: {
            "seed": 9141,
            "description": "Depth 8 Bayesian, balanced strong regularization.",
            "params": {
                "iterations": 8500,
                "learning_rate": 0.034,
                "depth": 8,
                "l2_leaf_reg": 8.5,
                "random_strength": 0.75,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 0.55,
                "od_wait": 450,
            },
        },
        142: {
            "seed": 9142,
            "description": "Depth 7 Bernoulli, faster diverse learner.",
            "params": {
                "iterations": 8000,
                "learning_rate": 0.042,
                "depth": 7,
                "l2_leaf_reg": 5.5,
                "random_strength": 1.10,
                "bootstrap_type": "Bernoulli",
                "subsample": 0.84,
                "od_wait": 420,
            },
        },
        143: {
            "seed": 9143,
            "description": "Depth 9 lower LR, high-capacity smooth model.",
            "params": {
                "iterations": 10000,
                "learning_rate": 0.026,
                "depth": 9,
                "l2_leaf_reg": 12.0,
                "random_strength": 0.95,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 0.80,
                "border_count": 192,
                "od_wait": 550,
            },
        },
        144: {
            "seed": 9144,
            "description": "Depth 6 higher LR, strong low-depth diversity.",
            "params": {
                "iterations": 7500,
                "learning_rate": 0.050,
                "depth": 6,
                "l2_leaf_reg": 4.0,
                "random_strength": 1.35,
                "bootstrap_type": "Bernoulli",
                "subsample": 0.78,
                "od_wait": 380,
            },
        },
        145: {
            "seed": 9145,
            "description": "Depth 8 low LR, heavier regularization.",
            "params": {
                "iterations": 11000,
                "learning_rate": 0.022,
                "depth": 8,
                "l2_leaf_reg": 16.0,
                "random_strength": 1.25,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 1.05,
                "border_count": 192,
                "od_wait": 600,
            },
        },
    }
    out: dict[int, dict[str, Any]] = {}
    for vid, spec in configs.items():
        params = deepcopy(base)
        params.update(spec["params"])
        params["random_seed"] = spec["seed"]
        out[vid] = {
            "name": f"catboost_{vid}",
            "seed": spec["seed"],
            "description": spec["description"],
            "params": params,
        }
    return out


def build_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    orig: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    np.ndarray,
    pd.Series,
    list[str],
    list[str],
]:
    train = train.copy()
    test = test.copy()
    orig = orig.copy()
    train[TARGET] = train[TARGET].map(CLASS_TO_INT).astype(int)

    y = train[TARGET].copy()
    train_id = train[ID].copy()
    test_id = test[ID].copy()
    X = train.drop([ID, TARGET], axis=1)
    X_test = test.drop([ID], axis=1)
    y_orig = orig[TARGET].astype(int).to_numpy()
    X_orig = orig.drop([TARGET], axis=1).reindex(columns=X.columns)

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()
    category_map: dict[str, Any] = {}

    color_pairs = [
        ("u", "g"),
        ("g", "r"),
        ("r", "i"),
        ("i", "z"),
        ("u", "z"),
        ("u", "r"),
        ("u", "i"),
        ("g", "i"),
        ("g", "z"),
        ("r", "z"),
    ]
    combo_specs = [
        ("alpha_cat_", "delta_cat_"),
        ("u_cat_", "z_cat_"),
        ("alpha_cat_", "delta_cat_", "redshift_cat_"),
        ("g_cat_", "r_cat_"),
        ("u_cat_", "g_cat_", "r_cat_"),
        ("redshift_cat_", "u_cat_", "z_cat_"),
    ]

    def feature_engineering(df: pd.DataFrame, fit: bool = False):
        df = df.copy()
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

        df["_g_/_redshift"] = (df["g"] / (df["redshift"] + EPS)).astype("float32")
        df["_i_/_redshift"] = (df["i"] / (df["redshift"] + EPS)).astype("float32")
        df["_Distance_Modulus"] = (
            6.0 * np.log10(np.abs(df["redshift"]) + EPS)
        ).astype("float32")

        for a, b in color_pairs:
            df[f"_{a}-{b}"] = (df[a] - df[b]).astype("float32")

        mag = df[["u", "g", "r", "i", "z"]].astype("float32")
        df["_ugriz_mean"] = mag.mean(axis=1).astype("float32")
        df["_ugriz_std"] = mag.std(axis=1).fillna(0).astype("float32")
        df["_ugriz_min"] = mag.min(axis=1).astype("float32")
        df["_ugriz_max"] = mag.max(axis=1).astype("float32")
        df["_ugriz_range"] = (df["_ugriz_max"] - df["_ugriz_min"]).astype("float32")
        df["_color_mean"] = df[["_u-g", "_g-r", "_r-i", "_i-z"]].mean(axis=1).astype(
            "float32"
        )
        df["_color_std"] = (
            df[["_u-g", "_g-r", "_r-i", "_i-z"]].std(axis=1).fillna(0).astype("float32")
        )

        alpha_rad = np.deg2rad(df["alpha"].astype("float32"))
        delta_rad = np.deg2rad(df["delta"].astype("float32"))
        df["_alpha_sin"] = np.sin(alpha_rad).astype("float32")
        df["_alpha_cos"] = np.cos(alpha_rad).astype("float32")
        df["_delta_sin"] = np.sin(delta_rad).astype("float32")
        df["_delta_cos"] = np.cos(delta_rad).astype("float32")
        df["_sky_x"] = (df["_delta_cos"] * df["_alpha_cos"]).astype("float32")
        df["_sky_y"] = (df["_delta_cos"] * df["_alpha_sin"]).astype("float32")
        df["_sky_z"] = df["_delta_sin"].astype("float32")

        clipped = np.clip(mag, -30, 30).astype("float32")
        flux = np.power(np.float32(10.0), np.float32(-0.4) * clipped).astype("float32")
        flux_sum = flux.sum(axis=1).replace(0, np.nan).fillna(1e-12).astype("float32")
        df["_flux_sum"] = flux_sum.astype("float32")
        for band in ["u", "g", "r", "i", "z"]:
            df[f"_flux_{band}"] = flux[band].astype("float32")
            df[f"_flux_{band}_frac"] = (flux[band] / flux_sum).astype("float32")
            df[f"_redshift_x_{band}"] = (df["redshift"] * df[band]).astype("float32")
        df["_log1p_abs_redshift"] = np.log1p(np.abs(df["redshift"])).astype("float32")
        df["_sqrt_abs_redshift"] = np.sqrt(np.abs(df["redshift"])).astype("float32")
        df["_redshift_x_g-r"] = (df["redshift"] * df["_g-r"]).astype("float32")
        df["_redshift_x_u-z"] = (df["redshift"] * df["_u-z"]).astype("float32")

        for col in cat_cols:
            values = df[col].astype(str).fillna("__NA__")
            if fit:
                codes, uniques = pd.factorize(values, sort=False)
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = values.map(code_map).fillna(-1).astype("int32")
            df[col] = np.asarray(codes, dtype=np.int32)

        for col in num_cols:
            cat_name = f"{col}_cat_"
            floored = np.floor(df[col]).astype("float32")
            if fit:
                codes, uniques = pd.factorize(floored, sort=False)
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = floored.map(code_map).fillna(-1).astype("int32")
            df[cat_name] = np.asarray(codes, dtype=np.int32)

        bin_config = {
            "delta": [100, 500],
            "redshift": [64, 128],
            "alpha": [64],
            "_g-r": [64],
            "_u-z": [64],
            "_ugriz_mean": [64],
            "_ugriz_range": [64],
        }
        for col, bins_list in bin_config.items():
            if col not in df.columns:
                continue
            for n_bins in bins_list:
                bin_name = f"{col}_{n_bins}_quantile_bin_"
                if fit:
                    kb = KBinsDiscretizer(
                        n_bins=n_bins,
                        encode="ordinal",
                        strategy="quantile",
                        subsample=None,
                    )
                    binned = kb.fit_transform(df[[col]]).ravel().astype("int32")
                    category_map[bin_name] = kb
                else:
                    kb = category_map[bin_name]
                    binned = kb.transform(df[[col]]).ravel().astype("int32")
                df[bin_name] = binned.astype("int32")

        combo_names = []
        extra_combo_specs = [
            ("redshift_64_quantile_bin_", "_g-r_64_quantile_bin_"),
            ("redshift_64_quantile_bin_", "_u-z_64_quantile_bin_"),
            ("_ugriz_mean_64_quantile_bin_", "_ugriz_range_64_quantile_bin_"),
            ("alpha_64_quantile_bin_", "delta_100_quantile_bin_"),
        ]
        for cols in combo_specs + extra_combo_specs:
            if not all(c in df.columns for c in cols):
                continue
            combo_name = "_".join(cols) + "_"
            combo_names.append(combo_name)
            combo = df[cols[0]].astype(str)
            for col in cols[1:]:
                combo = combo + "_" + df[col].astype(str)
            if fit:
                codes, uniques = pd.factorize(combo, sort=False)
                category_map[combo_name] = uniques
            else:
                uniques = category_map[combo_name]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = combo.map(code_map).fillna(-1).astype("int32")
            df[combo_name] = np.asarray(codes, dtype=np.int32)

        freq_cols = [c for c in df.columns if c.endswith("_") or c in cat_cols]
        for col in list(dict.fromkeys(freq_cols)):
            freq_name = f"_{col}_freq"
            key = f"{freq_name}_map"
            values = df[col].astype(str).fillna("__NA__")
            if fit:
                vc = values.value_counts(dropna=False)
                category_map[key] = vc
            else:
                vc = category_map[key]
            df[freq_name] = values.map(vc).fillna(0).astype("float32")

        new_cat_cols = [c for c in df.columns if c.endswith("_")]
        return df, new_cat_cols, combo_names

    X, new_cat_cols, combo_names = feature_engineering(X, fit=True)
    X_test, _, _ = feature_engineering(X_test, fit=False)
    X_orig, _, _ = feature_engineering(X_orig, fit=False)
    cat_cols = sorted(list(dict.fromkeys(cat_cols + new_cat_cols)))

    X = X.reindex(sorted(X.columns), axis=1).replace([np.inf, -np.inf], np.nan)
    X_test = X_test.reindex(X.columns, axis=1).replace([np.inf, -np.inf], np.nan)
    X_orig = X_orig.reindex(X.columns, axis=1).replace([np.inf, -np.inf], np.nan)

    print(f"FE shapes: X={X.shape} test={X_test.shape} orig={X_orig.shape}", flush=True)
    print(f"cat_cols={len(cat_cols)} combo_names={combo_names}", flush=True)
    return X, y, X_test, test_id, X_orig, y_orig, train_id, cat_cols, combo_names


def orig_target_stat_cols(X: pd.DataFrame, cat_cols: list[str], combo_names: list[str]) -> list[str]:
    preferred = [
        "spectral_type",
        "galaxy_population",
        "alpha_cat__delta_cat__",
        "u_cat__z_cat__",
        "alpha_cat__delta_cat__redshift_cat__",
        "redshift_cat__u_cat__z_cat__",
        "redshift_64_quantile_bin___g-r_64_quantile_bin__",
        "redshift_64_quantile_bin___u-z_64_quantile_bin__",
        "_ugriz_mean_64_quantile_bin___ugriz_range_64_quantile_bin__",
        "alpha_64_quantile_bin__delta_100_quantile_bin__",
    ]
    cols = [c for c in preferred if c in X.columns]
    cols.extend([c for c in combo_names if c in X.columns])
    cols.extend([c for c in cat_cols if c in X.columns])
    return list(dict.fromkeys(cols))


def add_original_target_stats(
    X: pd.DataFrame,
    X_test: pd.DataFrame,
    X_orig: pd.DataFrame,
    y_orig: np.ndarray,
    cols: list[str],
    smooth: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    global_probs = np.bincount(y_orig.astype(np.int32), minlength=len(CLASS_NAMES)).astype(
        np.float32
    )
    global_probs /= global_probs.sum()
    added: list[str] = []
    for col in cols:
        if col not in X_orig.columns:
            continue
        key = X_orig[col].astype(str).fillna("__NA__")
        counts = key.value_counts(dropna=False).astype(np.float32)
        for cls, cls_name in enumerate(CLASS_NAMES):
            cls_counts = key[y_orig == cls].value_counts(dropna=False).astype(np.float32)
            stat = (cls_counts.reindex(counts.index).fillna(0.0) + smooth * global_probs[cls]) / (
                counts + smooth
            )
            new_col = f"ORGTE_{col}_{cls_name}"
            for frame in (X, X_test, X_orig):
                frame[new_col] = (
                    frame[col]
                    .astype(str)
                    .fillna("__NA__")
                    .map(stat)
                    .fillna(global_probs[cls])
                    .astype("float32")
                )
            added.append(new_col)
    return X, X_test, X_orig, added


def fold_te_cols(X: pd.DataFrame, cat_cols: list[str], combo_names: list[str]) -> list[str]:
    cols = []
    cols.extend([c for c in combo_names if c in X.columns])
    cols.extend([c for c in cat_cols if c in X.columns])
    keep = []
    for col in cols:
        nunique = int(X[col].nunique(dropna=False))
        if 2 <= nunique <= 20000:
            keep.append(col)
    return list(dict.fromkeys(keep))


def add_fold_target_encoding(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    X_or: pd.DataFrame | None,
    te_cols: list[str],
    seed: int,
    folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str]]:
    te_cols = [c for c in te_cols if c in X_tr.columns]
    if not te_cols:
        return X_tr, X_va, X_te, X_or, []
    enc = TargetEncoder(cv=folds, smooth=FOLD_TE_SMOOTH, shuffle=True, random_state=seed)
    tr_enc = enc.fit_transform(X_tr[te_cols].astype(str), y_tr)
    va_enc = enc.transform(X_va[te_cols].astype(str))
    te_enc = enc.transform(X_te[te_cols].astype(str))
    or_enc = None if X_or is None else enc.transform(X_or[te_cols].astype(str))
    if tr_enc.shape[1] == len(te_cols) * len(CLASS_NAMES):
        names = [f"TE_{col}_{cls}" for col in te_cols for cls in CLASS_NAMES]
    else:
        names = [f"TE_{i}" for i in range(tr_enc.shape[1])]
    X_tr[names] = tr_enc.astype("float32")
    X_va[names] = va_enc.astype("float32")
    X_te[names] = te_enc.astype("float32")
    if X_or is not None and or_enc is not None:
        X_or[names] = or_enc.astype("float32")
    return X_tr, X_va, X_te, X_or, names


def prepare_catboost_frame(X: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    X = X.copy()
    for col in cat_cols:
        if col in X.columns:
            X[col] = X[col].astype("int32").astype(str)
    for col in X.columns:
        if col not in cat_cols and X[col].dtype == "float64":
            X[col] = X[col].astype("float32")
    return X


def make_pool(X: pd.DataFrame, y=None, cat_cols: list[str] | None = None) -> Pool:
    cat_cols = [c for c in (cat_cols or []) if c in X.columns]
    X = prepare_catboost_frame(X, cat_cols)
    if y is None:
        return Pool(X, cat_features=cat_cols)
    return Pool(X, label=y, cat_features=cat_cols)


def class_weights_for(y: np.ndarray) -> list[float]:
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=y,
    )
    return [float(x) for x in weights]


def save_outputs(
    name: str,
    oof: np.ndarray,
    test_pred: np.ndarray,
    test_id: pd.Series,
    meta: dict[str, Any],
) -> None:
    oof = clip_probs(oof).astype(np.float32)
    test_pred = clip_probs(test_pred).astype(np.float32)
    oof_dir = OUT_ROOT / "artifacts" / "oof"
    test_dir = OUT_ROOT / "artifacts" / "test"
    sub_dir = OUT_ROOT / "submissions"
    meta_dir = OUT_ROOT / "artifacts" / "metadata"
    for d in [oof_dir, test_dir, sub_dir, meta_dir]:
        d.mkdir(parents=True, exist_ok=True)

    cv = meta["cv"]
    np.save(oof_dir / f"oof_{name}.npy", oof)
    np.save(test_dir / f"test_pred_{name}.npy", test_pred)
    np.save(OUT_ROOT / f"oof_{name}.npy", oof)
    np.save(OUT_ROOT / f"test_pred_{name}.npy", test_pred)

    sub = pd.DataFrame(
        {
            ID: test_id,
            TARGET: [INT_TO_CLASS[i] for i in np.argmax(test_pred, axis=1)],
        }
    )
    sub_name = f"submission_{name}_auc_na_cv_{cv:.6f}.csv"
    sub.to_csv(sub_dir / sub_name, index=False)
    sub.to_csv(OUT_ROOT / sub_name, index=False)
    sub.to_csv(OUT_ROOT / f"submission_{name}.csv", index=False)

    with open(meta_dir / f"{name}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Saved:", flush=True)
    print(f"  {OUT_ROOT / f'oof_{name}.npy'}", flush=True)
    print(f"  {OUT_ROOT / f'test_pred_{name}.npy'}", flush=True)
    print(f"  {OUT_ROOT / sub_name}", flush=True)


def run_variant(
    variant_id: int,
    spec: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    test_id: pd.Series,
    X_orig: pd.DataFrame,
    y_orig: np.ndarray,
    cat_cols: list[str],
    te_cols: list[str],
) -> dict[str, Any]:
    name = spec["name"]
    seed = int(spec["seed"])
    seed_everything(seed)
    params = deepcopy(spec["params"])
    print("=" * 80, flush=True)
    print(f"{name}: {spec['description']}", flush=True)
    print(json.dumps(params, sort_keys=True), flush=True)
    print("=" * 80, flush=True)

    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros((len(X), len(CLASS_NAMES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASS_NAMES)), dtype=np.float32)
    fold_scores = []
    fold_losses = []
    t0 = time.time()

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\nFold {fold}/{FOLDS}", flush=True)
        X_tr = X.iloc[tr_idx].copy()
        y_tr = y.iloc[tr_idx].to_numpy()
        X_va = X.iloc[va_idx].copy()
        y_va = y.iloc[va_idx].to_numpy()
        X_te = X_test.copy()
        X_or = X_orig.copy() if USE_ORIG_ROWS_FOR_FIT else None

        X_tr, X_va, X_te, X_or, te_names = add_fold_target_encoding(
            X_tr,
            y_tr,
            X_va,
            X_te,
            X_or,
            te_cols=te_cols,
            seed=seed + fold,
            folds=FOLDS,
        )
        if USE_ORIG_ROWS_FOR_FIT and X_or is not None:
            X_fit = pd.concat([X_tr, X_or], axis=0, ignore_index=True)
            y_fit = np.concatenate([y_tr, y_orig])
        else:
            X_fit = X_tr
            y_fit = y_tr

        fold_params = deepcopy(params)
        fold_params["random_seed"] = seed + fold
        fold_params["class_weights"] = class_weights_for(y_fit)

        if fold == 1:
            print(
                f"features={X_fit.shape[1]} fold_te_features={len(te_names)} "
                f"fit_rows={len(X_fit):,} cat_cols={len(cat_cols)}",
                flush=True,
            )

        model = CatBoostClassifier(**fold_params)
        train_pool = make_pool(X_fit, y_fit, cat_cols)
        val_pool = make_pool(X_va, y_va, cat_cols)
        test_pool = make_pool(X_te, None, cat_cols)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

        val_prob = model.predict_proba(val_pool).astype(np.float32)
        tst_prob = model.predict_proba(test_pool).astype(np.float32)
        oof[va_idx] = clip_probs(val_prob)
        test_pred += clip_probs(tst_prob) / FOLDS

        fold_score = metric(y_va, val_prob)
        fold_loss = log_loss(y_va, val_prob, labels=np.arange(len(CLASS_NAMES)))
        fold_scores.append(float(fold_score))
        fold_losses.append(float(fold_loss))
        print(
            f"Fold {fold} BAC={fold_score:.6f} logloss={fold_loss:.6f}",
            flush=True,
        )

        del model, train_pool, val_pool, test_pool
        del X_tr, X_va, X_te, X_or, X_fit, y_fit
        gc.collect()

    cv = metric(y.to_numpy(), oof)
    ll = log_loss(y.to_numpy(), oof, labels=np.arange(len(CLASS_NAMES)))
    meta = {
        "variant_id": int(variant_id),
        "name": name,
        "description": spec["description"],
        "cv": float(cv),
        "logloss": float(ll),
        "fold_scores": fold_scores,
        "fold_loglosses": fold_losses,
        "folds": FOLDS,
        "use_orig_rows_for_fit": USE_ORIG_ROWS_FOR_FIT,
        "orig_te_smooth": ORIG_TE_SMOOTH,
        "fold_te_smooth": FOLD_TE_SMOOTH,
        "params": params,
        "elapsed_seconds": float(time.time() - t0),
    }
    print(f"\n{name} Overall OOF BAC={cv:.6f} logloss={ll:.6f}", flush=True)
    save_outputs(name, oof, test_pred, test_id, meta)
    return meta


def main() -> None:
    print("Output root:", OUT_ROOT, flush=True)
    print("Variants:", VARIANTS, flush=True)
    print("10-fold CatBoost GPU with original dataset target stats.", flush=True)
    train, test, orig = load_data()
    X, y, X_test, test_id, X_orig, y_orig, train_id, cat_cols, combo_names = build_features(
        train, test, orig
    )
    del train, test, orig, train_id
    gc.collect()

    org_cols = orig_target_stat_cols(X, cat_cols, combo_names)
    X, X_test, X_orig, org_added = add_original_target_stats(
        X, X_test, X_orig, y_orig, org_cols, smooth=ORIG_TE_SMOOTH
    )
    te_cols = fold_te_cols(X, cat_cols, combo_names)
    print(f"Original target-stat cols={len(org_cols)} added_features={len(org_added)}", flush=True)
    print(f"Fold target-encoding cols={len(te_cols)}", flush=True)

    configs = variant_configs()
    all_meta = []
    for variant_id in VARIANTS:
        meta = run_variant(
            variant_id,
            configs[variant_id],
            X,
            y,
            X_test,
            test_id,
            X_orig,
            y_orig,
            cat_cols,
            te_cols,
        )
        all_meta.append(meta)
        gc.collect()

    summary = pd.DataFrame(
        [
            {
                "name": m["name"],
                "cv": m["cv"],
                "logloss": m["logloss"],
                "folds": m["folds"],
                "elapsed_seconds": m["elapsed_seconds"],
            }
            for m in all_meta
        ]
    ).sort_values("cv", ascending=False)
    summary.to_csv(OUT_ROOT / "catboost_141_145_summary.csv", index=False)
    print("\nSummary")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
