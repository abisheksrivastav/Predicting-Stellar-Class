#!/usr/bin/env python
"""Train five GPU XGBoost models with RealMLP/XRealMLP feature engineering.

This 120-124 set adds original-dataset class target-stat columns from
input/star_classification.csv. The original rows are not added to the training
folds by default; use --use-orig-rows if you want that extra augmentation too.

Outputs:
  artifacts/oof/oof_xgb_120.npy ... oof_xgb_124.npy
  artifacts/test/test_pred_xgb_120.npy ... test_pred_xgb_124.npy
  submissions/submission_xgb_120_auc_na_cv_*.csv ... submission_xgb_124_auc_na_cv_*.csv

On Kaggle, flat copies are also written to /kaggle/working.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

ID = "id"
TARGET = "class"
CLASS_TO_INT = {"GALAXY": 0, "QSO": 1, "STAR": 2}
INT_TO_CLASS = {v: k for k, v in CLASS_TO_INT.items()}
CLASS_NAMES = [INT_TO_CLASS[i] for i in range(len(INT_TO_CLASS))]
EPS = 1e-6


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def metric(y_true: np.ndarray, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, np.argmax(probs, axis=1))


def default_root() -> Path:
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        return kaggle_working
    if "__file__" in globals():
        path = Path(__file__).resolve()
        for parent in [path.parent, *path.parents]:
            if (parent / "input" / "train.csv").exists():
                return parent
        return path.parent
    return Path.cwd()


def default_data_dir(root: Path) -> Path:
    kaggle_data = Path("/kaggle/input/competitions/playground-series-s6e6")
    if kaggle_data.exists():
        return kaggle_data
    return root / "input"


def read_competition_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    return train, test


def load_orig_if_requested(path: Path | None, train_cols: list[str]) -> pd.DataFrame | None:
    if path is None:
        return None
    if not path.exists():
        print(f"Original dataset not found, skipping: {path}", flush=True)
        return None
    orig = pd.read_csv(path)
    if TARGET not in orig.columns:
        print(f"Original dataset has no {TARGET}; skipping: {path}", flush=True)
        return None
    if "spectral_type" in train_cols and "spectral_type" not in orig.columns:
        orig["spectral_type"] = pd.cut(
            orig["r"] - orig["g"],
            [-np.inf, -1, -0.5, 0, np.inf],
            labels=["M", "G/K", "A/F", "O/B"],
        ).astype(str)
    if "galaxy_population" in train_cols and "galaxy_population" not in orig.columns:
        orig["galaxy_population"] = pd.cut(
            orig["u"] - orig["r"],
            [-np.inf, 2.2, np.inf],
            labels=["Blue_Cloud", "Red_Sequence"],
        ).astype(str)
    keep = [c for c in train_cols if c != ID]
    out = pd.DataFrame(index=orig.index)
    for c in keep:
        if c in orig.columns:
            out[c] = orig[c]
        elif c != TARGET:
            out[c] = np.nan
    out[TARGET] = orig[TARGET]
    if out[TARGET].dtype == "object":
        out[TARGET] = out[TARGET].map(CLASS_TO_INT)
    out = out[out[TARGET].isin([0, 1, 2])].reset_index(drop=True)
    print(f"Loaded original rows for optional augmentation: {out.shape}", flush=True)
    return out


def resolve_orig_te_cols(
    X: pd.DataFrame,
    cat_cols: list[str],
    combo_names: list[str],
    policy: str,
) -> list[str]:
    cols: list[str] = []
    if policy in {"combo", "cat_combo", "combo_bins", "all_cat"}:
        cols.extend(combo_names)
    if policy in {"cat_combo", "all_cat"}:
        cols.extend(cat_cols)
    if policy in {"combo_bins", "all_cat"}:
        cols.extend([c for c in X.columns if c.endswith("_bin_") or c.endswith("_cat_")])
    if policy == "strong":
        preferred = [
            "alpha_cat__delta_cat__",
            "u_cat__z_cat__",
            "alpha_cat__delta_cat__redshift_cat__",
            "redshift_cat__u_cat__z_cat__",
            "redshift_64_quantile_bin___g-r_64_quantile_bin__",
            "redshift_64_quantile_bin___u-z_64_quantile_bin__",
            "spectral_type",
            "galaxy_population",
        ]
        cols.extend([c for c in preferred if c in X.columns])
    if policy == "density":
        preferred = [
            "redshift_16_quantile_bin_",
            "redshift_32_quantile_bin_",
            "redshift_64_quantile_bin_",
            "_g-r_16_quantile_bin_",
            "_g-r_32_quantile_bin_",
            "_u-g_16_quantile_bin_",
            "_u-z_16_quantile_bin_",
            "_r-i_16_quantile_bin_",
            "redshift_16_quantile_bin___g-r_16_quantile_bin__",
            "redshift_32_quantile_bin___g-r_32_quantile_bin__",
            "redshift_16_quantile_bin___u-g_16_quantile_bin__",
            "redshift_16_quantile_bin___u-z_16_quantile_bin__",
            "redshift_16_quantile_bin___r-i_16_quantile_bin__",
            "spectral_type_redshift_16_quantile_bin__",
            "galaxy_population_redshift_16_quantile_bin__",
            "spectral_type",
            "galaxy_population",
        ]
        cols.extend([c for c in preferred if c in X.columns])
    return list(dict.fromkeys([c for c in cols if c in X.columns]))


def resolve_fold_te_cols(
    X: pd.DataFrame,
    cat_cols: list[str],
    combo_names: list[str],
    policy: str,
) -> list[str]:
    if policy == "combo":
        cols = combo_names
    elif policy == "all_cat":
        cols = cat_cols
    elif policy == "density":
        dense_bins = [
            c for c in cat_cols
            if any(
                token in c
                for token in (
                    "redshift_16_", "redshift_32_", "redshift_64_",
                    "_g-r_16_", "_g-r_32_", "_u-g_16_", "_u-z_16_", "_r-i_16_",
                )
            )
        ]
        cols = ["spectral_type", "galaxy_population", *dense_bins, *combo_names]
    else:
        raise ValueError(f"Unknown fold_te_policy={policy!r}")
    return list(dict.fromkeys([c for c in cols if c in X.columns]))


def add_original_target_stats(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    X_or: pd.DataFrame | None,
    y_orig: np.ndarray | None,
    cols: list[str],
    smooth: float,
    include_support: bool = False,
    prior_probs: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str]]:
    if X_or is None or y_orig is None or len(cols) == 0:
        return X_tr, X_va, X_te, X_or, []

    if prior_probs is None:
        global_probs = np.bincount(
            y_orig.astype(np.int32), minlength=len(CLASS_NAMES)
        ).astype(np.float32)
        global_probs = global_probs / global_probs.sum()
    else:
        global_probs = np.asarray(prior_probs, dtype=np.float32)
        global_probs = global_probs / global_probs.sum()
    added: list[str] = []

    for col in cols:
        if col not in X_or.columns or col not in X_tr.columns:
            continue
        key = X_or[col].astype(str).fillna("__NA__")
        counts = key.value_counts(dropna=False).astype(np.float32)
        if include_support:
            support_col = f"ORGSUPPORT_{col}"
            log_support = np.log1p(counts).astype(np.float32)
            for frame in (X_tr, X_va, X_te):
                frame[support_col] = (
                    frame[col]
                    .astype(str)
                    .fillna("__NA__")
                    .map(log_support)
                    .fillna(0.0)
                    .astype("float32")
                )
            X_or[support_col] = (
                X_or[col]
                .astype(str)
                .fillna("__NA__")
                .map(log_support)
                .fillna(0.0)
                .astype("float32")
            )
            added.append(support_col)
        for cls, cls_name in enumerate(CLASS_NAMES):
            cls_counts = key[y_orig == cls].value_counts(dropna=False).astype(np.float32)
            stat = (cls_counts.reindex(counts.index).fillna(0.0) + smooth * global_probs[cls]) / (
                counts + smooth
            )
            new_col = f"ORGTE_{col}_{cls_name}"
            for frame in (X_tr, X_va, X_te):
                frame[new_col] = (
                    frame[col]
                    .astype(str)
                    .fillna("__NA__")
                    .map(stat)
                    .fillna(global_probs[cls])
                    .astype("float32")
                )
            X_or[new_col] = (
                X_or[col]
                .astype(str)
                .fillna("__NA__")
                .map(stat)
                .fillna(global_probs[cls])
                .astype("float32")
            )
            added.append(new_col)
    return X_tr, X_va, X_te, X_or, added


def build_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_set: str,
    orig: pd.DataFrame | None = None,
):
    """Same feature engineering family as kaggle_xrealmlp_102_106_5fold.py."""
    train = train.copy()
    test = test.copy()
    train[TARGET] = train[TARGET].map(CLASS_TO_INT)
    X = train.drop([ID, TARGET], axis=1)
    y = train[TARGET].astype(int).copy()
    train_id = train[ID].copy()
    X_test = test.drop([ID], axis=1)
    test_id = test[ID].copy()

    X_orig = None
    y_orig = None
    if orig is not None:
        orig = orig.copy()
        y_orig = orig[TARGET].astype(int).to_numpy()
        X_orig = orig.reindex(columns=X.columns)

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    category_map: dict[str, Any] = {}
    wide_sets = {
        "wide_te", "sky_flux_te", "binfreq_te", "wide_binfreq_te",
        "physics_density_te", "physics_density_compact_te",
    }
    sky_sets = {
        "sky_flux_te", "wide_binfreq_te", "physics_density_te", "physics_density_compact_te",
    }
    binfreq_sets = {"binfreq_te", "wide_binfreq_te", "physics_density_te"}
    density_sets = {"physics_density_te", "physics_density_compact_te"}
    color_pairs = [
        ("u", "g"),
        ("g", "r"),
        ("i", "z"),
        ("r", "z"),
        ("u", "z"),
    ]
    important_combos = sorted(
        [
            ("alpha_cat_", "delta_cat_"),
            ("u_cat_", "z_cat_"),
        ]
    )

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

        if feature_set in wide_sets:
            for a, b in [
                ("u", "r"),
                ("u", "i"),
                ("g", "i"),
                ("g", "z"),
                ("r", "i"),
                ("r", "u"),
            ]:
                df[f"_{a}-{b}"] = (df[a] - df[b]).astype("float32")
            mag = df[["u", "g", "r", "i", "z"]].astype("float32")
            df["_ugriz_mean"] = mag.mean(axis=1).astype("float32")
            df["_ugriz_std"] = mag.std(axis=1).fillna(0).astype("float32")
            df["_ugriz_min"] = mag.min(axis=1).astype("float32")
            df["_ugriz_max"] = mag.max(axis=1).astype("float32")
            df["_ugriz_range"] = (df["_ugriz_max"] - df["_ugriz_min"]).astype("float32")
            df["_color_mean"] = (
                df[["_u-g", "_g-r", "_r-i", "_i-z"]].mean(axis=1).astype("float32")
            )
            df["_color_std"] = (
                df[["_u-g", "_g-r", "_r-i", "_i-z"]]
                .std(axis=1)
                .fillna(0)
                .astype("float32")
            )

        if feature_set in sky_sets:
            alpha_rad = np.deg2rad(df["alpha"].astype("float32"))
            delta_rad = np.deg2rad(df["delta"].astype("float32"))
            df["_alpha_sin"] = np.sin(alpha_rad).astype("float32")
            df["_alpha_cos"] = np.cos(alpha_rad).astype("float32")
            df["_delta_sin"] = np.sin(delta_rad).astype("float32")
            df["_delta_cos"] = np.cos(delta_rad).astype("float32")
            df["_sky_x"] = (df["_delta_cos"] * df["_alpha_cos"]).astype("float32")
            df["_sky_y"] = (df["_delta_cos"] * df["_alpha_sin"]).astype("float32")
            df["_sky_z"] = df["_delta_sin"].astype("float32")

            clipped = np.clip(df[["u", "g", "r", "i", "z"]].astype("float32"), -30, 30)
            flux = np.power(np.float32(10.0), np.float32(-0.4) * clipped).astype("float32")
            flux_sum = flux.sum(axis=1).replace(0, np.nan).fillna(1e-12).astype("float32")
            for band in ["u", "g", "r", "i", "z"]:
                df[f"_flux_{band}"] = flux[band].astype("float32")
                df[f"_flux_{band}_frac"] = (flux[band] / flux_sum).astype("float32")
                df[f"_redshift_x_{band}"] = (df["redshift"] * df[band]).astype("float32")
            df["_flux_sum"] = flux_sum.astype("float32")
            df["_log1p_abs_redshift"] = np.log1p(np.abs(df["redshift"])).astype("float32")
            df["_sqrt_abs_redshift"] = np.sqrt(np.abs(df["redshift"])).astype("float32")
            df["_redshift_x_g-r"] = (df["redshift"] * df["_g-r"]).astype("float32")
            df["_redshift_x_u-z"] = (df["redshift"] * df["_u-z"]).astype("float32")

        if feature_set in density_sets:
            one_plus_z = 1.0 + np.abs(df["redshift"])
            df["_redshift_sq"] = np.square(df["redshift"]).astype("float32")
            df["_redshift_signed_log"] = np.sign(df["redshift"]) * np.log1p(
                np.abs(df["redshift"])
            )
            df["_ug_gr_curvature"] = (df["_u-g"] - df["_g-r"]).astype("float32")
            df["_gr_ri_curvature"] = (df["_g-r"] - df["_r-i"]).astype("float32")
            df["_ri_iz_curvature"] = (df["_r-i"] - df["_i-z"]).astype("float32")
            for color in ["_u-g", "_g-r", "_r-i", "_i-z", "_u-z"]:
                safe = color.strip("_").replace("-", "m")
                df[f"_rest_{safe}"] = (df[color] / one_plus_z).astype("float32")
                df[f"_z_x_{safe}"] = (df["redshift"] * df[color]).astype("float32")

        for col in cat_cols:
            if fit:
                codes, uniques = df[col].factorize()
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = df[col].map(code_map).fillna(-1).astype("int32")
            df[col] = codes
            df[col] = df[col].astype("category")

        for col in num_cols:
            cat_name = f"{col}_cat_"
            if fit:
                codes, uniques = np.floor(df[col]).factorize()
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = np.floor(df[col]).map(code_map).fillna(-1).astype("int32")
            df[cat_name] = codes
            df[cat_name] = df[cat_name].astype("category")

        bin_config = {"delta": [100, 500]}
        if feature_set in binfreq_sets:
            bin_config.update(
                {
                    "redshift": [64, 128],
                    "alpha": [64],
                    "_g-r": [64],
                    "_u-z": [64],
                    "_ugriz_mean": [64],
                    "_ugriz_range": [64],
                }
            )
        if feature_set in density_sets:
            bin_config.update(
                {
                    "redshift": [16, 32, 64, 128],
                    "_g-r": [16, 32, 64],
                    "_u-g": [16, 32],
                    "_u-z": [16, 32, 64],
                    "_r-i": [16, 32],
                    "_i-z": [16, 32],
                    "_ugriz_mean": [16, 32, 64],
                    "_ugriz_range": [16, 32, 64],
                }
            )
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
                df[bin_name] = binned
                df[bin_name] = df[bin_name].astype("category")

        combo_specs = list(important_combos)
        if feature_set in wide_sets:
            combo_specs.extend(
                [
                    ("alpha_cat_", "delta_cat_", "redshift_cat_"),
                    ("g_cat_", "r_cat_"),
                    ("u_cat_", "g_cat_", "r_cat_"),
                    ("redshift_cat_", "u_cat_", "z_cat_"),
                ]
            )
        if feature_set in binfreq_sets:
            combo_specs.extend(
                [
                    ("redshift_64_quantile_bin_", "_g-r_64_quantile_bin_"),
                    ("redshift_64_quantile_bin_", "_u-z_64_quantile_bin_"),
                    ("_ugriz_mean_64_quantile_bin_", "_ugriz_range_64_quantile_bin_"),
                    ("alpha_64_quantile_bin_", "delta_100_quantile_bin_"),
                ]
            )
        if feature_set in density_sets:
            combo_specs.extend(
                [
                    ("redshift_16_quantile_bin_", "_g-r_16_quantile_bin_"),
                    ("redshift_32_quantile_bin_", "_g-r_32_quantile_bin_"),
                    ("redshift_16_quantile_bin_", "_u-g_16_quantile_bin_"),
                    ("redshift_16_quantile_bin_", "_u-z_16_quantile_bin_"),
                    ("redshift_16_quantile_bin_", "_r-i_16_quantile_bin_"),
                    ("spectral_type", "redshift_16_quantile_bin_"),
                    ("galaxy_population", "redshift_16_quantile_bin_"),
                    ("_g-r_16_quantile_bin_", "_r-i_16_quantile_bin_"),
                ]
            )
        if feature_set == "physics_density_compact_te":
            combo_specs.extend(
                [
                    ("redshift_64_quantile_bin_", "_g-r_64_quantile_bin_"),
                    ("redshift_64_quantile_bin_", "_u-z_64_quantile_bin_"),
                    ("_ugriz_mean_64_quantile_bin_", "_ugriz_range_64_quantile_bin_"),
                ]
            )

        combo_names = []
        for cols in combo_specs:
            if not all(col in df.columns for col in cols):
                continue
            combo_name = "_".join(cols) + "_"
            combo_names.append(combo_name)
            combo_series = df[cols[0]].astype(str)
            for col in cols[1:]:
                combo_series = combo_series + "_" + df[col].astype(str)
            if fit:
                codes, uniques = pd.factorize(combo_series, sort=False)
                category_map[combo_name] = uniques
            else:
                uniques = category_map[combo_name]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = combo_series.map(code_map).fillna(-1).astype("int32")
            df[combo_name] = codes
            df[combo_name] = df[combo_name].astype("category")

        if feature_set in binfreq_sets:
            freq_cols = [col for col in df.columns if col.endswith("_") or col in cat_cols]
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

        new_cat_cols = [col for col in df.columns if col.endswith("_")]
        new_num_cols = [col for col in df.columns if col.startswith("_")]
        return df, new_cat_cols, new_num_cols, combo_names

    X, new_cat_cols, new_num_cols, combo_names = feature_engineering(X, fit=True)
    X_test, _, _, combo_names = feature_engineering(X_test, fit=False)
    if X_orig is not None:
        X_orig, _, _, _ = feature_engineering(X_orig, fit=False)
    cat_cols += new_cat_cols
    num_cols += new_num_cols
    cat_cols = sorted(cat_cols)
    X = X.reindex(sorted(X.columns), axis=1)
    X_test = X_test.reindex(sorted(X_test.columns), axis=1)
    if X_orig is not None:
        X_orig = X_orig.reindex(X.columns, axis=1)

    print(f"X shape: {X.shape}  X_test shape: {X_test.shape}", flush=True)
    if X_orig is not None:
        print(f"X_orig shape: {X_orig.shape}", flush=True)
    print(
        f"feature_set={feature_set} cat_cols={len(cat_cols)} "
        f"num_cols={len(num_cols)} combo_names={combo_names}",
        flush=True,
    )
    return X, y, X_test, train_id, test_id, cat_cols, combo_names, X_orig, y_orig


def add_fold_target_encoding(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    X_orig: pd.DataFrame | None,
    te_cols: list[str],
    seed: int,
    folds: int,
    smooth: float | str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str]]:
    te_cols = [c for c in te_cols if c in X_tr.columns]
    if not te_cols:
        return X_tr, X_va, X_te, X_orig, []

    enc = TargetEncoder(cv=folds, smooth=smooth, shuffle=True, random_state=seed)
    tr_enc = enc.fit_transform(X_tr[te_cols].astype(str), y_tr)
    va_enc = enc.transform(X_va[te_cols].astype(str))
    te_enc = enc.transform(X_te[te_cols].astype(str))
    orig_enc = None if X_orig is None else enc.transform(X_orig[te_cols].astype(str))

    n_classes = len(CLASS_NAMES)
    if tr_enc.shape[1] == len(te_cols) * n_classes:
        names = [
            f"TE_{col}_{cls}"
            for col in te_cols
            for cls in CLASS_NAMES
        ]
    else:
        names = [f"TE_{i}" for i in range(tr_enc.shape[1])]

    X_tr[names] = tr_enc.astype("float32")
    X_va[names] = va_enc.astype("float32")
    X_te[names] = te_enc.astype("float32")
    if X_orig is not None and orig_enc is not None:
        X_orig[names] = orig_enc.astype("float32")
    return X_tr, X_va, X_te, X_orig, names


def encode_categories(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    X_orig: pd.DataFrame | None,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    for col in cat_cols:
        if col not in X_tr.columns:
            continue
        pieces = [
            X_tr[col].astype(str),
            X_va[col].astype(str),
            X_te[col].astype(str),
        ]
        if X_orig is not None:
            pieces.append(X_orig[col].astype(str))
        vals = pd.concat(pieces, ignore_index=True)
        codes, _ = pd.factorize(vals, sort=True)
        n_tr = len(X_tr)
        n_va = len(X_va)
        n_te = len(X_te)
        X_tr[col] = codes[:n_tr].astype("int32")
        X_va[col] = codes[n_tr : n_tr + n_va].astype("int32")
        X_te[col] = codes[n_tr + n_va : n_tr + n_va + n_te].astype("int32")
        if X_orig is not None:
            X_orig[col] = codes[n_tr + n_va + n_te :].astype("int32")
    return X_tr, X_va, X_te, X_orig


def make_xgb_params(cfg: dict[str, Any], seed: int, allow_cpu: bool = False) -> dict[str, Any]:
    params = {
        "objective": "multi:softprob",
        "num_class": len(CLASS_NAMES),
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": "cpu" if allow_cpu else "cuda",
        "random_state": seed,
        "n_jobs": 4,
        "verbosity": 1,
    }
    params.update(cfg["xgb_params"])
    return params


def assert_xgb_cuda_available(allow_cpu_fallback: bool = False) -> None:
    rng = np.random.default_rng(123)
    X_probe = rng.normal(size=(512, 8)).astype(np.float32)
    y_probe = rng.integers(0, len(CLASS_NAMES), size=512, dtype=np.int32)
    try:
        probe = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=len(CLASS_NAMES),
            eval_metric="mlogloss",
            tree_method="hist",
            device="cuda",
            n_estimators=1,
            max_depth=2,
            verbosity=0,
        )
        probe.fit(X_probe, y_probe, verbose=False)
        config = json.loads(probe.get_booster().save_config())
    except Exception as exc:
        if allow_cpu_fallback:
            print(f"WARNING: XGBoost CUDA probe failed; using CPU fallback: {exc}", flush=True)
            return
        raise RuntimeError("XGBoost CUDA probe failed; enable GPU before full training.") from exc

    actual_device = config["learner"]["generic_param"].get("device", "")
    if not str(actual_device).startswith("cuda"):
        if allow_cpu_fallback:
            print(f"WARNING: XGBoost fell back to {actual_device}; continuing.", flush=True)
            return
        raise RuntimeError(f"XGBoost is using {actual_device}, not CUDA.")
    print("XGBoost CUDA probe OK.", flush=True)


def assert_booster_on_cuda(model: xgb.XGBClassifier, allow_cpu_fallback: bool = False) -> None:
    if allow_cpu_fallback:
        return
    config = json.loads(model.get_booster().save_config())
    actual_device = config["learner"]["generic_param"].get("device", "")
    if not str(actual_device).startswith("cuda"):
        raise RuntimeError(f"XGBoost trained on {actual_device}, not CUDA.")


def class_weights(y: np.ndarray, power: float = 1.0) -> np.ndarray:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    mapper = dict(zip(classes, weights))
    out = np.array([mapper[c] for c in y], dtype=np.float32)
    if power != 1.0:
        out = np.power(out, power).astype(np.float32)
    return out


def to_xgb_matrix(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    arr = df[features].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=-999.0, posinf=999.0, neginf=-999.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def variant_configs() -> dict[int, dict[str, Any]]:
    base = {
        "seed": 12042,
        "feature_set": "wide_binfreq_te",
        "te_smooth": "auto",
        "orig_te_policy": "strong",
        "orig_te_smooth": 48.0,
        "use_class_weights": True,
        "class_weight_power": 0.92,
        "verbose_eval": False,
        "description": "",
        "xgb_params": {
            "learning_rate": 0.018,
            "n_estimators": 3600,
            "early_stopping_rounds": 180,
            "max_depth": 0,
            "max_leaves": 72,
            "grow_policy": "lossguide",
            "min_child_weight": 11,
            "gamma": 0.14,
            "reg_alpha": 0.35,
            "reg_lambda": 5.0,
            "subsample": 0.84,
            "colsample_bytree": 0.74,
            "colsample_bylevel": 0.86,
            "max_bin": 768,
        },
    }
    specs = {
        120: {
            "description": "RealMLP wide_binfreq FE plus original strong target-stat columns.",
            "updates": {
                "seed": 12020,
                "feature_set": "wide_binfreq_te",
                "te_smooth": 16.0,
                "orig_te_policy": "strong",
                "orig_te_smooth": 40.0,
                "xgb_params": {
                    "learning_rate": 0.017,
                    "n_estimators": 3800,
                    "early_stopping_rounds": 200,
                    "max_leaves": 80,
                    "min_child_weight": 10,
                    "gamma": 0.12,
                    "reg_alpha": 0.32,
                    "reg_lambda": 4.8,
                    "subsample": 0.84,
                    "colsample_bytree": 0.74,
                    "colsample_bylevel": 0.86,
                    "max_bin": 768,
                },
            },
        },
        121: {
            "description": "RealMLP sky_flux FE plus combo/category original target stats.",
            "updates": {
                "seed": 12021,
                "feature_set": "sky_flux_te",
                "te_smooth": 12.0,
                "orig_te_policy": "cat_combo",
                "orig_te_smooth": 32.0,
                "class_weight_power": 0.94,
                "xgb_params": {
                    "learning_rate": 0.020,
                    "n_estimators": 3300,
                    "early_stopping_rounds": 170,
                    "max_leaves": 68,
                    "min_child_weight": 9,
                    "gamma": 0.10,
                    "reg_alpha": 0.28,
                    "reg_lambda": 4.2,
                    "subsample": 0.84,
                    "colsample_bytree": 0.78,
                    "colsample_bylevel": 0.88,
                    "max_bin": 640,
                },
            },
        },
        122: {
            "description": "RealMLP binfreq FE plus original combo/bin target stats.",
            "updates": {
                "seed": 12022,
                "feature_set": "binfreq_te",
                "te_smooth": 10.0,
                "orig_te_policy": "combo_bins",
                "orig_te_smooth": 56.0,
                "class_weight_power": 0.90,
                "xgb_params": {
                    "learning_rate": 0.018,
                    "n_estimators": 3600,
                    "early_stopping_rounds": 190,
                    "max_leaves": 84,
                    "min_child_weight": 12,
                    "gamma": 0.18,
                    "reg_alpha": 0.42,
                    "reg_lambda": 5.5,
                    "subsample": 0.82,
                    "colsample_bytree": 0.74,
                    "colsample_bylevel": 0.86,
                    "max_bin": 768,
                },
            },
        },
        123: {
            "description": "Wide original target stats, lower LR, stronger regularization.",
            "updates": {
                "seed": 12023,
                "feature_set": "wide_binfreq_te",
                "te_smooth": 24.0,
                "orig_te_policy": "all_cat",
                "orig_te_smooth": 72.0,
                "class_weight_power": 0.88,
                "xgb_params": {
                    "learning_rate": 0.014,
                    "n_estimators": 4600,
                    "early_stopping_rounds": 240,
                    "max_leaves": 96,
                    "min_child_weight": 15,
                    "gamma": 0.24,
                    "reg_alpha": 0.55,
                    "reg_lambda": 6.5,
                    "subsample": 0.80,
                    "colsample_bytree": 0.68,
                    "colsample_bylevel": 0.82,
                    "max_bin": 1024,
                },
            },
        },
        124: {
            "description": "Diversity model: wide FE, lighter gamma, stronger class balance.",
            "updates": {
                "seed": 12024,
                "feature_set": "wide_te",
                "te_smooth": 8.0,
                "orig_te_policy": "strong",
                "orig_te_smooth": 24.0,
                "class_weight_power": 1.00,
                "xgb_params": {
                    "learning_rate": 0.023,
                    "n_estimators": 3000,
                    "early_stopping_rounds": 150,
                    "max_leaves": 60,
                    "min_child_weight": 7,
                    "gamma": 0.06,
                    "reg_alpha": 0.18,
                    "reg_lambda": 3.4,
                    "subsample": 0.88,
                    "colsample_bytree": 0.80,
                    "colsample_bylevel": 0.90,
                    "max_bin": 640,
                },
            },
        },
    }
    out = {}
    for vid, spec in specs.items():
        cfg = deepcopy(base)
        for key, value in spec["updates"].items():
            if key == "xgb_params":
                cfg["xgb_params"].update(value)
            else:
                cfg[key] = value
        cfg["description"] = spec["description"]
        out[vid] = cfg
    return out


def train_variant(
    root: Path,
    data_dir: Path,
    variant_id: int,
    cfg: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    orig: pd.DataFrame | None,
    folds: int,
    allow_cpu_fallback: bool,
    use_orig_rows: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    print("=" * 80, flush=True)
    print(f"xgb_{variant_id}: {cfg['description']}", flush=True)
    print("=" * 80, flush=True)
    seed_everything(cfg["seed"])
    X, y, X_test, train_id, test_id, cat_cols, combo_names, X_orig, y_orig = build_features(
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
    fold_te_cols = resolve_fold_te_cols(
        X=X,
        cat_cols=cat_cols,
        combo_names=combo_names,
        policy=cfg.get("fold_te_policy", "combo"),
    )
    orig_row_weight = float(cfg.get("orig_row_weight", 1.0))
    print(
        f"Original target-stat policy={cfg['orig_te_policy']} "
        f"cols={len(orig_te_cols)} smooth={cfg['orig_te_smooth']} "
        f"fold_te_policy={cfg.get('fold_te_policy', 'combo')} fold_te_cols={len(fold_te_cols)} "
        f"use_orig_rows={use_orig_rows} orig_row_weight={orig_row_weight}",
        flush=True,
    )

    y_np = y.to_numpy(dtype=np.int32)
    oof = np.zeros((len(X), len(CLASS_NAMES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASS_NAMES)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg["seed"])
    fold_scores = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_np)), y_np), start=1):
        fold_seed = cfg["seed"] + fold * 100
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
            X_orig=X_or if use_orig_rows else None,
            te_cols=fold_te_cols,
            seed=fold_seed,
            folds=min(5, folds),
            smooth=cfg["te_smooth"],
        )
        if not use_orig_rows:
            X_or = X_or_for_stats
        orig_te_prior = cfg.get("orig_te_prior", "original")
        if orig_te_prior == "competition":
            prior_probs = np.bincount(y_tr, minlength=len(CLASS_NAMES)).astype(np.float32)
        elif orig_te_prior == "uniform":
            prior_probs = np.ones(len(CLASS_NAMES), dtype=np.float32)
        elif orig_te_prior == "original":
            prior_probs = None
        else:
            raise ValueError(f"Unknown orig_te_prior={orig_te_prior!r}")
        X_tr, X_va, X_te, X_or, added_orig_te = add_original_target_stats(
            X_tr=X_tr,
            X_va=X_va,
            X_te=X_te,
            X_or=X_or,
            y_orig=y_orig,
            cols=orig_te_cols,
            smooth=float(cfg["orig_te_smooth"]),
            include_support=bool(cfg.get("orig_te_support", False)),
            prior_probs=prior_probs,
        )
        if cfg.get("drop_raw_combo", False):
            raw_combo_cols = [c for c in combo_names if c in X_tr.columns]
            for frame in (X_tr, X_va, X_te, X_or):
                if frame is not None:
                    frame.drop(columns=raw_combo_cols, inplace=True, errors="ignore")
        X_tr, X_va, X_te, X_or = encode_categories(
            X_tr,
            X_va,
            X_te,
            X_or if use_orig_rows else None,
            cat_cols,
        )

        if use_orig_rows and X_or is not None and y_orig is not None:
            X_fit = pd.concat([X_tr, X_or], axis=0, ignore_index=True)
            y_fit = np.concatenate([y_tr, y_orig.astype(np.int32)])
        else:
            X_fit = X_tr
            y_fit = y_tr

        features = list(X_fit.columns)
        X_fit_np = to_xgb_matrix(X_fit, features)
        X_va_np = to_xgb_matrix(X_va, features)
        X_te_np = to_xgb_matrix(X_te, features)
        print(
            f"  train={X_fit_np.shape} valid={X_va_np.shape} test={X_te_np.shape} "
            f"added_te={len(added_te)} added_orig_te={len(added_orig_te)}",
            flush=True,
        )

        if cfg["use_class_weights"]:
            if use_orig_rows and X_or is not None and y_orig is not None:
                comp_weight = class_weights(y_tr, cfg["class_weight_power"])
                external_weight = (
                    class_weights(y_orig.astype(np.int32), cfg["class_weight_power"])
                    * orig_row_weight
                )
                sample_weight = np.concatenate([comp_weight, external_weight]).astype(np.float32)
            else:
                sample_weight = class_weights(y_fit, cfg["class_weight_power"])
        elif use_orig_rows and X_or is not None and y_orig is not None:
            sample_weight = np.concatenate(
                [
                    np.ones(len(y_tr), dtype=np.float32),
                    np.full(len(y_orig), orig_row_weight, dtype=np.float32),
                ]
            )
        else:
            sample_weight = None
        valid_weight = (
            class_weights(y_va, cfg["class_weight_power"])
            if cfg["use_class_weights"]
            else None
        )

        model = xgb.XGBClassifier(
            **make_xgb_params(cfg, fold_seed, allow_cpu=allow_cpu_fallback)
        )
        model.fit(
            X_fit_np,
            y_fit,
            sample_weight=sample_weight,
            eval_set=[(X_va_np, y_va)],
            sample_weight_eval_set=[valid_weight] if valid_weight is not None else None,
            verbose=cfg["verbose_eval"],
        )
        assert_booster_on_cuda(model, allow_cpu_fallback=allow_cpu_fallback)

        va_probs = model.predict_proba(X_va_np).astype(np.float32)
        te_probs = model.predict_proba(X_te_np).astype(np.float32)
        oof[va_idx] = va_probs
        test_pred += te_probs / folds
        score = metric(y_va, va_probs)
        fold_scores.append(score)
        best_iter = getattr(model, "best_iteration", None)
        print(f"  fold score={score:.6f} best_iteration={best_iter}", flush=True)

        del model, X_tr, X_va, X_te, X_or, X_fit, X_fit_np, X_va_np, X_te_np
        del sample_weight, valid_weight, va_probs, te_probs
        gc.collect()

    cv = metric(y_np, oof)
    ll = log_loss(y_np, np.clip(oof, 1e-15, 1.0 - 1e-15), labels=[0, 1, 2])
    print(f"xgb_{variant_id} OOF CV={cv:.6f} logloss={ll:.6f}", flush=True)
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
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    oof_path = oof_dir / f"oof_xgb_{variant_id}.npy"
    test_path = test_dir / f"test_pred_xgb_{variant_id}.npy"
    np.save(oof_path, oof.astype(np.float32))
    np.save(test_path, test_pred.astype(np.float32))

    sub = pd.read_csv(data_dir / "sample_submission.csv")
    sub[TARGET] = np.argmax(test_pred, axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub_path = sub_dir / f"submission_xgb_{variant_id}_auc_na_cv_{cv:.6f}.csv"
    sub.to_csv(sub_path, index=False)

    report_dir = root / "artifacts" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"name": f"xgb_{variant_id}", "cv": cv, "logloss": ll}]
    ).to_csv(report_dir / f"xgb_{variant_id}_metrics.csv", index=False)

    print(f"Saved xgb_{variant_id}", flush=True)
    print(f"  {oof_path}", flush=True)
    print(f"  {test_path}", flush=True)
    print(f"  {sub_path}", flush=True)

    if root == Path("/kaggle/working"):
        np.save(root / f"oof_xgb_{variant_id}.npy", oof.astype(np.float32))
        np.save(root / f"test_pred_xgb_{variant_id}.npy", test_pred.astype(np.float32))
        sub.to_csv(root / f"submission_xgb_{variant_id}_cv_{cv:.6f}.csv", index=False)
        print("Saved flat Kaggle outputs in /kaggle/working", flush=True)


def parse_variants(raw: str, available: dict[int, dict[str, Any]]) -> list[int]:
    if raw == "all":
        return sorted(available)
    ids = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        vid = int(token)
        if vid not in available:
            raise ValueError(f"Unknown variant {vid}; available={sorted(available)}")
        ids.append(vid)
    return ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--variants", default="120,121,122,123,124")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--n-estimators-override", type=int, default=None)
    parser.add_argument("--early-stopping-override", type=int, default=None)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--verbose-eval", type=int, default=None)
    parser.add_argument("--use-orig-te", action="store_true", default=True)
    parser.add_argument("--no-orig-te", dest="use_orig_te", action="store_false")
    parser.add_argument("--use-orig-rows", action="store_true")
    parser.add_argument(
        "--orig-path",
        type=Path,
        default=None,
    )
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
        test = test.sample(
            n=min(max(args.sample_rows // 2, 1000), len(test)), random_state=42
        ).sort_values(ID).reset_index(drop=True)
        print(f"Using sample rows: train={len(train)} test={len(test)}", flush=True)
    orig_path = args.orig_path
    if orig_path is None:
        local_orig = data_dir / "star_classification.csv"
        kaggle_orig = Path(
            "/kaggle/input/datasets/fedesoriano/stellar-classification-dataset-sdss17/star_classification.csv"
        )
        orig_path = local_orig if local_orig.exists() else kaggle_orig
    orig = (
        load_orig_if_requested(orig_path, train.columns.tolist())
        if (args.use_orig_te or args.use_orig_rows)
        else None
    )

    print(f"XGBoost version: {xgb.__version__}", flush=True)
    print(f"Root: {root}", flush=True)
    print(f"Data dir: {data_dir}", flush=True)
    print(f"Train={train.shape} Test={test.shape}", flush=True)
    print(f"Variants={variant_ids} folds={args.folds}", flush=True)
    print(
        f"use_orig_te={args.use_orig_te} use_orig_rows={args.use_orig_rows} "
        f"orig_path={orig_path}",
        flush=True,
    )
    assert_xgb_cuda_available(allow_cpu_fallback=args.allow_cpu_fallback)

    for variant_id in variant_ids:
        cfg = deepcopy(available[variant_id])
        if args.verbose_eval is not None:
            cfg["verbose_eval"] = args.verbose_eval
        if args.n_estimators_override is not None:
            cfg["xgb_params"]["n_estimators"] = args.n_estimators_override
        if args.early_stopping_override is not None:
            cfg["xgb_params"]["early_stopping_rounds"] = args.early_stopping_override
        oof, test_pred, cv, ll = train_variant(
            root=root,
            data_dir=data_dir,
            variant_id=variant_id,
            cfg=cfg,
            train=train,
            test=test,
            orig=orig,
            folds=args.folds,
            allow_cpu_fallback=args.allow_cpu_fallback,
            use_orig_rows=args.use_orig_rows,
        )
        if not args.no_save:
            save_variant(root, data_dir, variant_id, oof, test_pred, cv, ll)


if __name__ == "__main__":
    main()
