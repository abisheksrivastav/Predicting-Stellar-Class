#!/usr/bin/env python
"""Train and save AutoGluon GPU variants 82-86 for Playground Series S6E6.

The output spelling intentionally follows the requested stacker name:
  artifacts/oof/oof_autoglounn_{82..86}.npy
  artifacts/test/test_pred_autoglounn_{82..86}.npy

Each variant uses 5-fold OOF training by default, different feature engineering,
and different AutoGluon/CatBoost/XGBoost parameters. All completed variants are
saved, with no CV threshold.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import time
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
try:
    from autogluon.tabular import TabularPredictor
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "AutoGluon is not installed in this Python environment. "
        "Install it with: python -m pip install autogluon.tabular"
    ) from exc
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder


warnings.filterwarnings("ignore")

ID = "id"
TARGET = "class"
CLASS_NAMES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INT_TO_CLASS = {idx: name for name, idx in CLASS_TO_INT.items()}
RAW_NUM_COLS = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
BANDS = ["u", "g", "r", "i", "z"]
EPS = 1e-6


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def variant_configs() -> dict[int, dict[str, Any]]:
    return {
        82: {
            "name": "autoglounn_82",
            "feature_set": "realmlp70",
            "seed": 9082,
            "description": "AutoGluon 82: RealMLP-70 feature set, balanced CAT/XGB.",
            "hyperparameters": {
                "CAT": {
                    "iterations": 3500,
                    "learning_rate": 0.040,
                    "depth": 8,
                    "l2_leaf_reg": 6.0,
                    "random_strength": 0.7,
                    "bootstrap_type": "Bayesian",
                    "bagging_temperature": 0.55,
                },
                "XGB": {
                    "n_estimators": 1800,
                    "learning_rate": 0.030,
                    "max_depth": 5,
                    "min_child_weight": 3.0,
                    "subsample": 0.90,
                    "colsample_bytree": 0.88,
                    "reg_alpha": 0.03,
                    "reg_lambda": 2.0,
                },
            },
        },
        83: {
            "name": "autoglounn_83",
            "feature_set": "color_sky",
            "seed": 9083,
            "description": "AutoGluon 83: richer colors and sky trig features.",
            "hyperparameters": {
                "CAT": {
                    "iterations": 4200,
                    "learning_rate": 0.032,
                    "depth": 9,
                    "l2_leaf_reg": 9.0,
                    "random_strength": 1.0,
                    "bootstrap_type": "Bayesian",
                    "bagging_temperature": 0.80,
                },
                "XGB": {
                    "n_estimators": 2200,
                    "learning_rate": 0.026,
                    "max_depth": 5,
                    "min_child_weight": 4.0,
                    "subsample": 0.86,
                    "colsample_bytree": 0.84,
                    "reg_alpha": 0.08,
                    "reg_lambda": 3.0,
                },
            },
        },
        84: {
            "name": "autoglounn_84",
            "feature_set": "flux_redshift",
            "seed": 9084,
            "description": "AutoGluon 84: flux proxies and redshift interactions.",
            "hyperparameters": {
                "CAT": {
                    "iterations": 4500,
                    "learning_rate": 0.030,
                    "depth": 7,
                    "l2_leaf_reg": 5.0,
                    "random_strength": 1.25,
                    "bootstrap_type": "Bayesian",
                    "bagging_temperature": 1.10,
                },
                "XGB": {
                    "n_estimators": 2400,
                    "learning_rate": 0.024,
                    "max_depth": 4,
                    "min_child_weight": 2.5,
                    "subsample": 0.92,
                    "colsample_bytree": 0.90,
                    "reg_alpha": 0.02,
                    "reg_lambda": 1.8,
                },
            },
        },
        85: {
            "name": "autoglounn_85",
            "feature_set": "bin_freq",
            "seed": 9085,
            "description": "AutoGluon 85: quantile bins and frequency encodings.",
            "hyperparameters": {
                "CAT": {
                    "iterations": 4000,
                    "learning_rate": 0.034,
                    "depth": 8,
                    "l2_leaf_reg": 10.5,
                    "random_strength": 0.9,
                    "bootstrap_type": "Bayesian",
                    "bagging_temperature": 0.65,
                },
                "XGB": {
                    "n_estimators": 2100,
                    "learning_rate": 0.028,
                    "max_depth": 6,
                    "min_child_weight": 5.0,
                    "subsample": 0.84,
                    "colsample_bytree": 0.80,
                    "reg_alpha": 0.12,
                    "reg_lambda": 3.5,
                },
            },
        },
        86: {
            "name": "autoglounn_86",
            "feature_set": "wide_combo",
            "seed": 9086,
            "description": "AutoGluon 86: wide color/redshift/category combos.",
            "hyperparameters": {
                "CAT": {
                    "iterations": 5000,
                    "learning_rate": 0.026,
                    "depth": 9,
                    "l2_leaf_reg": 12.0,
                    "random_strength": 1.15,
                    "bootstrap_type": "Bayesian",
                    "bagging_temperature": 0.75,
                },
                "XGB": {
                    "n_estimators": 2600,
                    "learning_rate": 0.022,
                    "max_depth": 5,
                    "min_child_weight": 4.5,
                    "subsample": 0.88,
                    "colsample_bytree": 0.82,
                    "reg_alpha": 0.10,
                    "reg_lambda": 4.0,
                },
            },
        },
    }


def load_data(data_dir: Path, sample_rows: int | None = None):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    if sample_rows is not None and sample_rows < len(train):
        train = (
            train.groupby(TARGET, group_keys=False)
            .sample(frac=sample_rows / len(train), random_state=42)
            .sort_values(ID)
            .reset_index(drop=True)
        )
        test = (
            test.sample(n=min(max(sample_rows // 2, 1000), len(test)), random_state=42)
            .sort_values(ID)
            .reset_index(drop=True)
        )
        print(f"Using sample rows: train={len(train)} test={len(test)}", flush=True)
    return train, test


def cat_key(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("__NA__").astype(str)


def clean_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in RAW_NUM_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df


def add_qbin(
    df: pd.DataFrame,
    col: str,
    bins: int,
    category_map: dict[str, Any],
    fit: bool,
) -> str:
    name = f"{col}_{bins}_quantile_bin_"
    if fit:
        kb = KBinsDiscretizer(
            n_bins=bins,
            encode="ordinal",
            strategy="quantile",
            subsample=None,
        )
        values = kb.fit_transform(df[[col]]).ravel().astype("int32")
        category_map[name] = kb
    else:
        kb = category_map[name]
        values = kb.transform(df[[col]]).ravel().astype("int32")
    df[name] = values.astype("int32").astype(str)
    return name


def add_common_realmlp70_features(
    df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    category_map: dict[str, Any],
    fit: bool,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = clean_numeric_frame(df)
    df["_g_/_redshift"] = (df["g"] / (df["redshift"] + EPS)).astype("float32")
    df["_i_/_redshift"] = (df["i"] / (df["redshift"] + EPS)).astype("float32")
    for a, b in [("u", "g"), ("g", "r"), ("i", "z"), ("r", "z"), ("u", "z")]:
        df[f"_{a}-{b}"] = (df[a] - df[b]).astype("float32")

    out_cat_cols = []
    for col in cat_cols:
        if fit:
            codes, uniques = pd.factorize(cat_key(df[col]), sort=False)
            category_map[col] = uniques
        else:
            uniques = category_map[col]
            code_map = {cat: i for i, cat in enumerate(uniques)}
            codes = cat_key(df[col]).map(code_map).fillna(-1).astype("int32")
        df[col] = np.asarray(codes, dtype=np.int32).astype(str)
        out_cat_cols.append(col)

    for col in num_cols:
        cat_name = f"{col}_cat_"
        floored = np.floor(df[col].astype("float32"))
        if fit:
            codes, uniques = pd.factorize(floored, sort=False)
            category_map[col] = uniques
        else:
            uniques = category_map[col]
            code_map = {cat: i for i, cat in enumerate(uniques)}
            codes = floored.map(code_map).fillna(-1).astype("int32")
        df[cat_name] = np.asarray(codes, dtype=np.int32).astype(str)
        out_cat_cols.append(cat_name)

    for bins in [100, 500]:
        out_cat_cols.append(add_qbin(df, "delta", bins, category_map, fit))

    combo_names = []
    for cols in sorted([("alpha_cat_", "delta_cat_"), ("u_cat_", "z_cat_")]):
        combo_name = "_".join(cols) + "_"
        combo_names.append(combo_name)
        combo_series = cat_key(df[cols[0]])
        for col in cols[1:]:
            combo_series = combo_series + "_" + cat_key(df[col])
        if fit:
            codes, uniques = pd.factorize(combo_series, sort=False)
            category_map[combo_name] = uniques
        else:
            uniques = category_map[combo_name]
            code_map = {cat: i for i, cat in enumerate(uniques)}
            codes = combo_series.map(code_map).fillna(-1).astype("int32")
        df[combo_name] = np.asarray(codes, dtype=np.int32).astype(str)
        out_cat_cols.append(combo_name)

    return df, out_cat_cols, combo_names


def add_variant_features(
    df: pd.DataFrame,
    feature_set: str,
    cat_cols: list[str],
    combo_names: list[str],
    category_map: dict[str, Any],
    fit: bool,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = df.copy()
    added_cat_cols: list[str] = []
    mag = df[BANDS].astype("float32")

    if feature_set in {"color_sky", "flux_redshift", "bin_freq", "wide_combo"}:
        for a, b in [
            ("u", "r"),
            ("u", "i"),
            ("g", "i"),
            ("g", "z"),
            ("r", "i"),
        ]:
            df[f"_{a}-{b}"] = (df[a] - df[b]).astype("float32")
        df["_ugriz_mean"] = mag.mean(axis=1).astype("float32")
        df["_ugriz_std"] = mag.std(axis=1).fillna(0).astype("float32")
        df["_ugriz_min"] = mag.min(axis=1).astype("float32")
        df["_ugriz_max"] = mag.max(axis=1).astype("float32")
        df["_ugriz_range"] = (df["_ugriz_max"] - df["_ugriz_min"]).astype("float32")
        df["_color_mean"] = (
            df[["_u-g", "_g-r", "_r-i", "_i-z"]]
            .mean(axis=1)
            .astype("float32")
        )
        df["_color_std"] = (
            df[["_u-g", "_g-r", "_r-i", "_i-z"]]
            .std(axis=1)
            .fillna(0)
            .astype("float32")
        )

    if feature_set in {"color_sky", "wide_combo"}:
        alpha_rad = np.deg2rad(df["alpha"].astype("float32"))
        delta_rad = np.deg2rad(df["delta"].astype("float32"))
        df["_alpha_sin"] = np.sin(alpha_rad).astype("float32")
        df["_alpha_cos"] = np.cos(alpha_rad).astype("float32")
        df["_delta_sin"] = np.sin(delta_rad).astype("float32")
        df["_delta_cos"] = np.cos(delta_rad).astype("float32")
        df["_sky_x"] = (df["_delta_cos"] * df["_alpha_cos"]).astype("float32")
        df["_sky_y"] = (df["_delta_cos"] * df["_alpha_sin"]).astype("float32")
        df["_sky_z"] = df["_delta_sin"].astype("float32")

    if feature_set in {"flux_redshift", "wide_combo"}:
        clipped = np.clip(mag, -30, 30)
        flux = np.power(np.float32(10.0), np.float32(-0.4) * clipped).astype("float32")
        flux_sum = flux.sum(axis=1).replace(0, np.nan).fillna(1e-12).astype("float32")
        for band in BANDS:
            df[f"_flux_{band}"] = flux[band].astype("float32")
            df[f"_flux_{band}_frac"] = (flux[band] / flux_sum).astype("float32")
            df[f"_redshift_x_{band}"] = (df["redshift"] * df[band]).astype("float32")
        df["_flux_sum"] = flux_sum.astype("float32")
        df["_log1p_abs_redshift"] = np.log1p(np.abs(df["redshift"])).astype("float32")
        df["_sqrt_abs_redshift"] = np.sqrt(np.abs(df["redshift"])).astype("float32")
        df["_redshift_x_g-r"] = (df["redshift"] * df["_g-r"]).astype("float32")
        df["_redshift_x_u-z"] = (df["redshift"] * df["_u-z"]).astype("float32")

    if feature_set in {"bin_freq", "wide_combo"}:
        for col, bins_list in {
            "redshift": [64, 128],
            "alpha": [64],
            "_g-r": [64],
            "_u-z": [64],
            "_ugriz_mean": [64],
            "_ugriz_range": [64],
        }.items():
            if col in df.columns:
                for bins in bins_list:
                    added_cat_cols.append(add_qbin(df, col, bins, category_map, fit))

        for cols in [
            ("redshift_64_quantile_bin_", "_g-r_64_quantile_bin_"),
            ("redshift_64_quantile_bin_", "_u-z_64_quantile_bin_"),
            ("_ugriz_mean_64_quantile_bin_", "_ugriz_range_64_quantile_bin_"),
        ]:
            if all(col in df.columns for col in cols):
                combo_name = "_".join(cols) + "_"
                combo_names.append(combo_name)
                combo_series = cat_key(df[cols[0]])
                for col in cols[1:]:
                    combo_series = combo_series + "_" + cat_key(df[col])
                if fit:
                    codes, uniques = pd.factorize(combo_series, sort=False)
                    category_map[combo_name] = uniques
                else:
                    uniques = category_map[combo_name]
                    code_map = {cat: i for i, cat in enumerate(uniques)}
                    codes = combo_series.map(code_map).fillna(-1).astype("int32")
                df[combo_name] = np.asarray(codes, dtype=np.int32).astype(str)
                added_cat_cols.append(combo_name)

        for col in list(dict.fromkeys(cat_cols + added_cat_cols)):
            if col in df.columns:
                freq_name = f"_{col}_freq"
                if fit:
                    vc = cat_key(df[col]).value_counts(dropna=False)
                    category_map[f"{freq_name}_map"] = vc
                else:
                    vc = category_map[f"{freq_name}_map"]
                df[freq_name] = cat_key(df[col]).map(vc).fillna(0).astype("float32")

    if feature_set == "wide_combo":
        for cols in [
            ("spectral_type", "galaxy_population"),
            ("spectral_type", "redshift_64_quantile_bin_"),
            ("galaxy_population", "_u-z_64_quantile_bin_"),
            ("alpha_64_quantile_bin_", "delta_100_quantile_bin_"),
        ]:
            if all(col in df.columns for col in cols):
                combo_name = "_".join(cols) + "_"
                combo_names.append(combo_name)
                combo_series = cat_key(df[cols[0]])
                for col in cols[1:]:
                    combo_series = combo_series + "_" + cat_key(df[col])
                if fit:
                    codes, uniques = pd.factorize(combo_series, sort=False)
                    category_map[combo_name] = uniques
                else:
                    uniques = category_map[combo_name]
                    code_map = {cat: i for i, cat in enumerate(uniques)}
                    codes = combo_series.map(code_map).fillna(-1).astype("int32")
                df[combo_name] = np.asarray(codes, dtype=np.int32).astype(str)
                added_cat_cols.append(combo_name)

    combo_names = list(dict.fromkeys(combo_names))
    return df, added_cat_cols, combo_names


def build_features(train: pd.DataFrame, test: pd.DataFrame, feature_set: str):
    train = train.copy()
    test = test.copy()
    train[TARGET] = train[TARGET].map(CLASS_TO_INT)
    X = train.drop([ID, TARGET], axis=1)
    y = train[TARGET].astype(int).copy()
    train_id = train[ID].copy()
    X_test = test.drop([ID], axis=1)
    test_id = test[ID].copy()

    base_cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    base_num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    category_map: dict[str, Any] = {}

    X, cat_cols, combo_names = add_common_realmlp70_features(
        X, base_cat_cols, base_num_cols, category_map, fit=True
    )
    X_test, _, _ = add_common_realmlp70_features(
        X_test, base_cat_cols, base_num_cols, category_map, fit=False
    )
    X, added_cat_cols, combo_names = add_variant_features(
        X, feature_set, cat_cols, combo_names, category_map, fit=True
    )
    X_test, _, combo_names = add_variant_features(
        X_test, feature_set, cat_cols, combo_names, category_map, fit=False
    )
    cat_cols = list(dict.fromkeys(cat_cols + added_cat_cols))
    for col in cat_cols:
        if col in X.columns:
            X[col] = cat_key(X[col]).astype("category")
            X_test[col] = cat_key(X_test[col]).astype("category")

    X = X.replace([np.inf, -np.inf], np.nan).reindex(sorted(X.columns), axis=1)
    X_test = X_test.replace([np.inf, -np.inf], np.nan).reindex(sorted(X_test.columns), axis=1)
    print(
        f"feature_set={feature_set} X={X.shape} X_test={X_test.shape} "
        f"cat_cols={len(cat_cols)} combo_names={combo_names}",
        flush=True,
    )
    return X, y, X_test, train_id, test_id, cat_cols, combo_names


def metric(y_true, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, np.argmax(probs, axis=1))


def proba_to_array(proba: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(proba, pd.DataFrame):
        out = np.zeros((len(proba), len(CLASS_NAMES)), dtype=np.float32)
        for cls in range(len(CLASS_NAMES)):
            if cls in proba.columns:
                out[:, cls] = proba[cls].to_numpy(dtype=np.float32)
            elif str(cls) in proba.columns:
                out[:, cls] = proba[str(cls)].to_numpy(dtype=np.float32)
            elif CLASS_NAMES[cls] in proba.columns:
                out[:, cls] = proba[CLASS_NAMES[cls]].to_numpy(dtype=np.float32)
        row_sum = out.sum(axis=1, keepdims=True)
        out = out / np.where(row_sum <= 0, 1.0, row_sum)
        return out.astype(np.float32)
    return np.asarray(proba, dtype=np.float32)


def add_fold_target_encoding(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    X_tst: pd.DataFrame,
    combo_names: list[str],
    folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    te_cols = [col for col in combo_names if col in X_tr.columns]
    if not te_cols:
        return X_tr, X_val, X_tst, []
    encoder = TargetEncoder(cv=folds, smooth="auto", shuffle=True, random_state=seed)
    tr_enc = encoder.fit_transform(X_tr[te_cols], y_tr)
    val_enc = encoder.transform(X_val[te_cols])
    tst_enc = encoder.transform(X_tst[te_cols])
    te_names = [
        f"_{col}TE_class{cls}"
        for col in te_cols
        for cls in range(len(CLASS_NAMES))
    ]
    X_tr[te_names] = tr_enc.astype("float32")
    X_val[te_names] = val_enc.astype("float32")
    X_tst[te_names] = tst_enc.astype("float32")
    return X_tr, X_val, X_tst, te_names


def make_hyperparameters(
    raw_hyperparameters: dict[str, dict[str, Any]],
    num_gpus: int,
    quick_test: bool,
) -> dict[str, dict[str, Any]]:
    hyperparameters = deepcopy(raw_hyperparameters)
    use_gpu = num_gpus > 0

    if "CAT" in hyperparameters:
        cat = hyperparameters["CAT"]
        if quick_test:
            cat["iterations"] = min(int(cat.get("iterations", 100)), 25)
        if use_gpu:
            cat["task_type"] = "GPU"
            cat["devices"] = "0"
            cat["ag_args_fit"] = {"num_gpus": 1}
        else:
            cat["task_type"] = "CPU"
            cat.pop("devices", None)
            cat["ag_args_fit"] = {"num_gpus": 0}

    if "XGB" in hyperparameters:
        xgb = hyperparameters["XGB"]
        if quick_test:
            xgb["n_estimators"] = min(int(xgb.get("n_estimators", 100)), 25)
        xgb["tree_method"] = "hist"
        xgb["device"] = "cuda" if use_gpu else "cpu"
        xgb["ag_args_fit"] = {"num_gpus": 1 if use_gpu else 0}

    return hyperparameters


def run_variant(
    variant_id: int,
    spec: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    test_id: pd.Series,
    combo_names: list[str],
    folds: int,
    root: Path,
    time_limit: int | None,
    num_gpus: int,
    num_cpus: int | str,
    verbosity: int,
    quick_test: bool,
    no_save: bool,
    keep_models: bool,
) -> dict[str, Any]:
    name = spec["name"]
    seed = int(spec["seed"])
    seed_everything(seed)
    hyperparameters = make_hyperparameters(spec["hyperparameters"], num_gpus, quick_test)
    print("=" * 72, flush=True)
    print(f"Variant {variant_id}: {name}", flush=True)
    print(spec["description"], flush=True)
    print(f"Hyperparameters: {json.dumps(hyperparameters, sort_keys=True)}", flush=True)
    print("=" * 72, flush=True)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_preds = np.zeros((len(X), len(CLASS_NAMES)), dtype=np.float32)
    test_preds = np.zeros((len(X_test), len(CLASS_NAMES)), dtype=np.float32)
    fold_scores = []
    fold_loglosses = []
    start_time = time.time()
    model_root = root / "artifacts" / "autoglounn_models" / name
    if model_root.exists() and not keep_models:
        shutil.rmtree(model_root)
    model_root.mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr = X.iloc[tr_idx].copy()
        X_val = X.iloc[val_idx].copy()
        X_tst = X_test.copy()
        y_tr = y.iloc[tr_idx]
        y_val = y.iloc[val_idx]
        X_tr, X_val, X_tst, te_names = add_fold_target_encoding(
            X_tr, y_tr, X_val, X_tst, combo_names, folds, seed
        )
        if fold == 1:
            print(f"len(FEATURES): {len(X_tr.columns)} te_cols={len(te_names)}", flush=True)

        train_data = X_tr.copy()
        val_data = X_val.copy()
        train_data[TARGET] = y_tr.to_numpy(dtype=np.int32)
        val_data[TARGET] = y_val.to_numpy(dtype=np.int32)
        fold_path = model_root / f"fold_{fold}"
        if fold_path.exists():
            shutil.rmtree(fold_path)

        print(f"Fold {fold}/{folds}", flush=True)
        predictor = TabularPredictor(
            label=TARGET,
            problem_type="multiclass",
            eval_metric="balanced_accuracy",
            path=str(fold_path),
            verbosity=verbosity,
        )
        predictor.fit(
            train_data=train_data,
            tuning_data=val_data,
            presets="medium_quality",
            hyperparameters=hyperparameters,
            time_limit=time_limit,
            num_gpus=num_gpus,
            num_cpus=num_cpus,
            fit_weighted_ensemble=True,
            calibrate_decision_threshold=False,
        )
        val_probs = proba_to_array(predictor.predict_proba(X_val))
        tst_probs = proba_to_array(predictor.predict_proba(X_tst))
        oof_preds[val_idx] = val_probs
        test_preds += tst_probs / folds

        fold_score = metric(y_val, val_probs)
        fold_ll = log_loss(y_val, val_probs, labels=np.arange(len(CLASS_NAMES)))
        fold_scores.append(float(fold_score))
        fold_loglosses.append(float(fold_ll))
        print(
            f"Fold {fold} balanced_acc={fold_score:.6f} logloss={fold_ll:.6f}",
            flush=True,
        )

        del predictor, train_data, val_data, X_tr, X_val, X_tst
        gc.collect()
        if not keep_models and fold_path.exists():
            shutil.rmtree(fold_path, ignore_errors=True)

    cv_score = metric(y, oof_preds)
    cv_logloss = log_loss(y, oof_preds, labels=np.arange(len(CLASS_NAMES)))
    elapsed = time.time() - start_time
    print(f"Overall OOF balanced_acc={cv_score:.6f} logloss={cv_logloss:.6f}", flush=True)
    print(f"Elapsed seconds: {elapsed:.1f}", flush=True)

    meta = {
        "variant_id": variant_id,
        "name": name,
        "feature_set": spec["feature_set"],
        "description": spec["description"],
        "cv_score": float(cv_score),
        "cv_logloss": float(cv_logloss),
        "fold_scores": fold_scores,
        "fold_loglosses": fold_loglosses,
        "folds": folds,
        "time_limit_per_fold": time_limit,
        "num_gpus": num_gpus,
        "elapsed_seconds": float(elapsed),
        "class_names": CLASS_NAMES,
    }
    if not no_save:
        save_outputs(root, name, oof_preds, test_preds, test_id, meta)
    if not keep_models and model_root.exists():
        shutil.rmtree(model_root, ignore_errors=True)
    return meta


def save_outputs(
    root: Path,
    name: str,
    oof_preds: np.ndarray,
    test_preds: np.ndarray,
    test_id: pd.Series,
    meta: dict[str, Any],
) -> None:
    oof_dir = root / "artifacts" / "oof"
    test_dir = root / "artifacts" / "test"
    sub_dir = root / "submissions"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"oof_{name}.npy", oof_preds.astype(np.float32))
    np.save(test_dir / f"test_pred_{name}.npy", test_preds.astype(np.float32))
    sub = pd.DataFrame(
        {
            ID: test_id,
            TARGET: [INT_TO_CLASS[i] for i in np.argmax(test_preds, axis=1)],
        }
    )
    sub.to_csv(sub_dir / f"submission_{name}.csv", index=False)
    print(
        f"Saved {name}: "
        f"{oof_dir / f'oof_{name}.npy'} and "
        f"{test_dir / f'test_pred_{name}.npy'}",
        flush=True,
    )
    print(f"Saved {sub_dir / f'submission_{name}.csv'}", flush=True)

    if root == Path("/kaggle/working"):
        np.save(root / f"oof_{name}.npy", oof_preds.astype(np.float32))
        np.save(root / f"test_pred_{name}.npy", test_preds.astype(np.float32))
        sub.to_csv(root / f"submission_{name}.csv", index=False)
        print(f"Saved Kaggle flat outputs in {root}", flush=True)


def parse_variants(raw: str, available: dict[int, dict[str, Any]]) -> list[int]:
    if raw == "all":
        return sorted(available)
    ids = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        variant_id = int(token)
        if variant_id not in available:
            raise ValueError(f"Unknown variant {variant_id}; available={sorted(available)}")
        ids.append(variant_id)
    return ids


def default_root() -> Path:
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        return kaggle_working
    if "__file__" not in globals():
        return Path.cwd()
    return Path(__file__).resolve().parents[1]


def default_data_dir(root: Path) -> Path:
    kaggle_data = Path("/kaggle/input/competitions/playground-series-s6e6")
    if kaggle_data.exists():
        return kaggle_data
    return root / "input"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--variants", default="82,83,84,85,86", help="Comma list or 'all'.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--time-limit", type=int, default=600, help="AutoGluon fit seconds per fold.")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--num-cpus", default="auto")
    parser.add_argument("--verbosity", type=int, default=2)
    parser.add_argument("--quick-test", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--keep-models", action="store_true")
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

    print(f"Project root: {root}", flush=True)
    print(f"Data dir: {data_dir}", flush=True)
    print(f"AutoGluon num_gpus={args.num_gpus} time_limit_per_fold={args.time_limit}", flush=True)

    train, test = load_data(data_dir, sample_rows=args.sample_rows)
    for variant_id in variant_ids:
        spec = deepcopy(available[variant_id])
        X, y, X_test, train_id, test_id, cat_cols, combo_names = build_features(
            train, test, spec["feature_set"]
        )
        run_variant(
            variant_id=variant_id,
            spec=spec,
            X=X,
            y=y,
            X_test=X_test,
            test_id=test_id,
            combo_names=combo_names,
            folds=args.folds,
            root=root,
            time_limit=args.time_limit,
            num_gpus=args.num_gpus,
            num_cpus=args.num_cpus,
            verbosity=args.verbosity,
            quick_test=args.quick_test,
            no_save=args.no_save,
            keep_models=args.keep_models,
        )
        del X, y, X_test, train_id, test_id, cat_cols, combo_names
        gc.collect()


if __name__ == "__main__":
    main()
