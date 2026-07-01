#!/usr/bin/env python
"""Train and save XGBoost 61-66 variants for Playground Series S6E6.

Variants 61-63 use 5 folds. Variants 64-66 use 10 folds. Every completed
variant is saved with stacker-friendly names:
  artifacts/oof/oof_xgb_{n}.npy
  artifacts/test/test_pred_xgb_{n}.npy
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.class_weight import compute_class_weight


warnings.filterwarnings("ignore")

ID_COL = "id"
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
INT_TO_CLASS = {i: c for c, i in CLASS_TO_INT.items()}

RAW_NUM_COLS = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
BANDS = ["u", "g", "r", "i", "z"]
EPS = 1e-6


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def clean_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("float32")


def cat_key(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("__NA__").astype(str)


def spectral_type_from_gr(g: pd.Series, r: pd.Series) -> pd.Series:
    return pd.cut(
        r - g,
        [-np.inf, -1, -0.5, 0, np.inf],
        labels=["M", "G/K", "A/F", "O/B"],
    ).astype(str)


def galaxy_population_from_ur(u: pd.Series, r: pd.Series) -> pd.Series:
    return pd.cut(
        u - r,
        [-np.inf, 2.2, np.inf],
        labels=["Blue_Cloud", "Red_Sequence"],
    ).astype(str)


def add_safe_ratio(out: pd.DataFrame, num: str, den: str, name: str, signed: bool) -> None:
    den_values = out[den].astype("float32")
    if signed:
        safe_den = den_values.where(den_values.abs() >= EPS, np.sign(den_values) * EPS)
        safe_den = safe_den.replace(0, EPS)
    else:
        safe_den = den_values.abs() + EPS
    out[name] = (out[num].astype("float32") / safe_den).astype("float32")


def add_qbin_features(
    out: pd.DataFrame, cols: list[str], qbins: list[int], cat_cols: list[str]
) -> None:
    for c in cols:
        if c not in out.columns:
            continue
        values = clean_num(out[c])
        for q in qbins:
            name = f"{c}_qbin{q}"
            try:
                codes = pd.qcut(values, q=q, labels=False, duplicates="drop")
            except ValueError:
                codes = pd.Series(np.full(len(out), -1), index=out.index)
            out[name] = codes.fillna(-1).astype("int16").astype(str)
            cat_cols.append(name)


def add_frequency_features(out: pd.DataFrame, cat_cols: list[str]) -> None:
    for c in list(dict.fromkeys(cat_cols)):
        if c not in out.columns:
            continue
        key = cat_key(out[c])
        vc = key.value_counts(dropna=False)
        freq = key.map(vc).fillna(0).astype("float32")
        out[f"{c}_freq"] = freq
        out[f"{c}_freq_log1p"] = np.log1p(freq).astype("float32")


def build_feature_matrix(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_base = train.drop(columns=[TARGET]).copy()
    test_base = test.copy()
    train_base["_source"] = "train"
    test_base["_source"] = "test"
    all_df = pd.concat([train_base, test_base], axis=0, ignore_index=True)

    out = all_df.copy()
    for c in RAW_NUM_COLS:
        out[c] = clean_num(out[c])
    out["spectral_type"] = cat_key(out["spectral_type"])
    out["galaxy_population"] = cat_key(out["galaxy_population"])
    cat_cols = ["spectral_type", "galaxy_population"]

    color_pairs = [
        ("u", "g"),
        ("g", "r"),
        ("r", "i"),
        ("i", "z"),
        ("u", "r"),
    ]
    if cfg["feature_level"] >= 2:
        color_pairs += [("u", "i"), ("u", "z"), ("g", "i"), ("g", "z"), ("r", "z")]
    for a, b in color_pairs:
        out[f"{a}_{b}"] = (out[a] - out[b]).astype("float32")

    band_values = out[BANDS].to_numpy(dtype=np.float32)
    out["mag_mean"] = np.nanmean(band_values, axis=1).astype("float32")
    out["mag_std"] = np.nanstd(band_values, axis=1).astype("float32")
    out["mag_min"] = np.nanmin(band_values, axis=1).astype("float32")
    out["mag_max"] = np.nanmax(band_values, axis=1).astype("float32")
    out["mag_range"] = (out["mag_max"] - out["mag_min"]).astype("float32")

    x = np.arange(len(BANDS), dtype=np.float32)
    x_centered = x - x.mean()
    centered = band_values - np.nanmean(band_values, axis=1, keepdims=True)
    out["mag_slope"] = (centered.dot(x_centered) / np.sum(x_centered**2)).astype(
        "float32"
    )
    out["mag_curvature"] = (out["u"] - 2 * out["r"] + out["z"]).astype("float32")
    out["blue_curvature"] = (out["u"] - 2 * out["g"] + out["r"]).astype("float32")
    out["red_curvature"] = (out["r"] - 2 * out["i"] + out["z"]).astype("float32")

    for b in BANDS:
        out[f"redshift_{b}"] = (out["redshift"] * out[b]).astype("float32")

    alpha_rad = out["alpha"].astype("float32") * np.float32(np.pi / 180.0)
    delta_rad = out["delta"].astype("float32") * np.float32(np.pi / 180.0)
    out["alpha_sin"] = np.sin(alpha_rad).astype("float32")
    out["alpha_cos"] = np.cos(alpha_rad).astype("float32")
    out["delta_sin"] = np.sin(delta_rad).astype("float32")
    out["delta_cos"] = np.cos(delta_rad).astype("float32")

    spectral_map = {"O/B": 0, "A/F": 1, "G/K": 2, "M": 3}
    out["spectral_ord"] = out["spectral_type"].map(spectral_map).fillna(-1).astype(
        "float32"
    )

    if cfg["feature_level"] >= 2:
        clipped = np.clip(out[BANDS].to_numpy(dtype=np.float32), -30, 30)
        flux_values = np.power(np.float32(10.0), np.float32(-0.4) * clipped)
        for i, b in enumerate(BANDS):
            out[f"flux_{b}"] = flux_values[:, i].astype("float32")
        out["flux_mean"] = np.nanmean(flux_values, axis=1).astype("float32")
        out["flux_std"] = np.nanstd(flux_values, axis=1).astype("float32")
        out["flux_min"] = np.nanmin(flux_values, axis=1).astype("float32")
        out["flux_max"] = np.nanmax(flux_values, axis=1).astype("float32")
        out["flux_range"] = (out["flux_max"] - out["flux_min"]).astype("float32")

    if cfg["feature_level"] >= 3:
        out["mag_argmin"] = np.nanargmin(
            np.where(np.isnan(band_values), np.inf, band_values), axis=1
        ).astype("int16")
        out["mag_argmax"] = np.nanargmax(
            np.where(np.isnan(band_values), -np.inf, band_values), axis=1
        ).astype("int16")
        for b in BANDS:
            add_safe_ratio(out, b, "redshift", f"{b}_over_redshift", signed=False)
            add_safe_ratio(
                out, b, "redshift", f"{b}_over_redshift_signed", signed=True
            )
        out["sky_x"] = (np.cos(delta_rad) * np.cos(alpha_rad)).astype("float32")
        out["sky_y"] = (np.cos(delta_rad) * np.sin(alpha_rad)).astype("float32")
        out["sky_z"] = np.sin(delta_rad).astype("float32")
        out["redshift_abs"] = out["redshift"].abs().astype("float32")
        out["redshift_log1p_abs"] = np.log1p(out["redshift_abs"]).astype("float32")
        out["redshift_is_neg"] = (out["redshift"] < 0).astype("int8")
        for coord in ["sky_x", "sky_y", "sky_z"]:
            out[f"redshift_{coord}"] = (out["redshift"] * out[coord]).astype("float32")
            out[f"redshift_abs_{coord}"] = (out["redshift_abs"] * out[coord]).astype(
                "float32"
            )
        distmod_proxy = np.float32(5.0) * np.log10(out["redshift_abs"] + EPS)
        out["redshift_distmod_proxy"] = distmod_proxy.astype("float32")
        for b in BANDS:
            out[f"{b}_absmag_proxy"] = (out[b] - distmod_proxy).astype("float32")
        out["mag_mean_absmag_proxy"] = (out["mag_mean"] - distmod_proxy).astype(
            "float32"
        )

        out["redshift_phys_bin"] = pd.cut(
            out["redshift"],
            [-np.inf, 0.05, 0.10, 0.30, 0.60, np.inf],
            labels=False,
        ).fillna(-1).astype("int8").astype(str)
        out["g_r_color_bin"] = pd.cut(
            out["g_r"],
            [-np.inf, 0.0, 0.4, 0.8, 1.2, np.inf],
            labels=False,
        ).fillna(-1).astype("int8").astype(str)
        out["spectral_type_calc"] = spectral_type_from_gr(out["g"], out["r"])
        out["galaxy_population_calc"] = galaxy_population_from_ur(out["u"], out["r"])
        for c in ["redshift_phys_bin", "g_r_color_bin", "spectral_type_calc", "galaxy_population_calc"]:
            cat_cols.append(c)
        out["spectral_x_pop"] = cat_key(out["spectral_type"]) + "__" + cat_key(
            out["galaxy_population"]
        )
        out["spectral_calc_x_pop_calc"] = cat_key(out["spectral_type_calc"]) + "__" + cat_key(
            out["galaxy_population_calc"]
        )
        out["redshift_phys_x_g_r_color"] = cat_key(out["redshift_phys_bin"]) + "__" + cat_key(
            out["g_r_color_bin"]
        )
        out["redshift_phys_x_spectral"] = cat_key(out["redshift_phys_bin"]) + "__" + cat_key(
            out["spectral_type"]
        )
        out["redshift_phys_x_pop"] = cat_key(out["redshift_phys_bin"]) + "__" + cat_key(
            out["galaxy_population"]
        )
        out["redshift_phys_x_spectral_pop"] = cat_key(out["redshift_phys_bin"]) + "__" + cat_key(
            out["spectral_x_pop"]
        )
        cat_cols.extend(
            [
                "spectral_x_pop",
                "spectral_calc_x_pop_calc",
                "redshift_phys_x_g_r_color",
                "redshift_phys_x_spectral",
                "redshift_phys_x_pop",
                "redshift_phys_x_spectral_pop",
            ]
        )

        for c in ["u_g", "g_r", "r_i", "i_z", "u_r", "g_i", "r_z"]:
            if c in out.columns:
                out[f"{c}_x_redshift"] = (out[c] * out["redshift"]).astype("float32")
                out[f"{c}_abs"] = out[c].abs().astype("float32")
                add_safe_ratio(
                    out, c, "redshift", f"{c}_over_redshift_signed", signed=True
                )
        out["color_plane_radius_ug_gr"] = np.sqrt(out["u_g"] ** 2 + out["g_r"] ** 2).astype(
            "float32"
        )
        out["color_plane_angle_ug_gr"] = np.arctan2(out["u_g"], out["g_r"] + EPS).astype(
            "float32"
        )
        out["color_plane_radius_ri_iz"] = np.sqrt(out["r_i"] ** 2 + out["i_z"] ** 2).astype(
            "float32"
        )
        out["color_plane_angle_ri_iz"] = np.arctan2(out["r_i"], out["i_z"] + EPS).astype(
            "float32"
        )

    if cfg["artifact_features"]:
        for c in RAW_NUM_COLS:
            name = f"art_{c}_floor"
            out[name] = np.floor(out[c].fillna(-999999)).astype("int32").astype(str)
            cat_cols.append(name)
        out["art_alpha_floor_x_delta_floor"] = cat_key(out["art_alpha_floor"]) + "__" + cat_key(
            out["art_delta_floor"]
        )
        out["art_u_floor_x_z_floor"] = cat_key(out["art_u_floor"]) + "__" + cat_key(
            out["art_z_floor"]
        )
        cat_cols.extend(["art_alpha_floor_x_delta_floor", "art_u_floor_x_z_floor"])
        color_bin_specs = [
            ("u_g", 2.0, "half"),
            ("g_r", 2.0, "half"),
            ("r_i", 2.0, "half"),
            ("i_z", 2.0, "half"),
            ("u_r", 1.0, "one"),
            ("redshift", 10.0, "tenth"),
            ("alpha", 0.2, "deg5"),
            ("delta", 0.2, "deg5"),
        ]
        for c, scale, tag in color_bin_specs:
            if c in out.columns:
                name = f"art_{c}_{tag}"
                out[name] = (
                    np.floor(out[c].fillna(-999999).astype("float32") * np.float32(scale))
                    .astype("int32")
                    .astype(str)
                )
                cat_cols.append(name)
        for a, b, name in [
            ("art_u_g_half", "art_redshift_tenth", "art_u_g_half_x_redshift_tenth"),
            ("art_g_r_half", "art_redshift_tenth", "art_g_r_half_x_redshift_tenth"),
            ("art_alpha_deg5", "art_delta_deg5", "art_alpha_deg5_x_delta_deg5"),
        ]:
            if a in out.columns and b in out.columns:
                out[name] = cat_key(out[a]) + "__" + cat_key(out[b])
                cat_cols.append(name)

    qbin_cols = RAW_NUM_COLS + [
        c
        for c in ["u_g", "g_r", "r_i", "i_z", "u_r", "mag_mean", "mag_range"]
        if c in out.columns
    ]
    add_qbin_features(out, qbin_cols, cfg["qbins"], cat_cols)
    for a, b in [
        ("alpha_qbin64", "delta_qbin64"),
        ("u_g_qbin64", "g_r_qbin64"),
        ("redshift_qbin64", "mag_mean_qbin64"),
    ]:
        if a in out.columns and b in out.columns:
            name = f"{a}__x__{b}"
            out[name] = cat_key(out[a]) + "__" + cat_key(out[b])
            cat_cols.append(name)

    if cfg["frequency_features"]:
        add_frequency_features(out, cat_cols)

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.drop(columns=[c for c in [ID_COL, "_source"] if c in out.columns])
    cat_cols = [c for c in dict.fromkeys(cat_cols) if c in out.columns]

    n_train = len(train)
    X = out.iloc[:n_train].reset_index(drop=True)
    X_test = out.iloc[n_train:].reset_index(drop=True)
    return X, X_test, cat_cols


def select_te_cols(cat_cols: list[str], cfg: dict[str, Any]) -> list[str]:
    if cfg["te_mode"] == "none":
        return []
    core = [
        "spectral_type",
        "galaxy_population",
        "spectral_type_calc",
        "galaxy_population_calc",
        "spectral_x_pop",
        "redshift_phys_bin",
        "g_r_color_bin",
        "redshift_phys_x_g_r_color",
        "redshift_phys_x_spectral",
        "redshift_phys_x_pop",
        "alpha_qbin64",
        "delta_qbin64",
        "redshift_qbin64",
        "mag_mean_qbin64",
        "redshift_qbin64__x__mag_mean_qbin64",
        "u_g_qbin64",
        "g_r_qbin64",
        "u_g_qbin64__x__g_r_qbin64",
        "art_u_g_half_x_redshift_tenth",
        "art_g_r_half_x_redshift_tenth",
        "art_alpha_deg5_x_delta_deg5",
        "art_u_floor_x_z_floor",
    ]
    if cfg["te_mode"] == "core":
        selected = [c for c in core if c in cat_cols]
    else:
        selected = list(cat_cols)
    return selected[: cfg["max_te_cols"]]


def encode_categories_three(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for c in cat_cols:
        if c not in X_tr.columns:
            continue
        vals = pd.concat(
            [cat_key(X_tr[c]), cat_key(X_va[c]), cat_key(X_te[c])],
            ignore_index=True,
        )
        codes, _ = pd.factorize(vals, sort=True)
        n_tr = len(X_tr)
        n_va = len(X_va)
        X_tr[c] = codes[:n_tr].astype("int32")
        X_va[c] = codes[n_tr : n_tr + n_va].astype("int32")
        X_te[c] = codes[n_tr + n_va :].astype("int32")
    return X_tr, X_va, X_te


def add_fold_target_encoding(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    te_cols: list[str],
    seed: int,
    folds: int,
    smooth: float | str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    te_cols = [c for c in te_cols if c in X_tr.columns]
    if not te_cols:
        return X_tr, X_va, X_te, []

    enc = TargetEncoder(cv=folds, smooth=smooth, shuffle=True, random_state=seed)
    tr_enc = enc.fit_transform(X_tr[te_cols].astype(str), y_tr)
    va_enc = enc.transform(X_va[te_cols].astype(str))
    te_enc = enc.transform(X_te[te_cols].astype(str))
    classes = list(getattr(enc, "classes_", np.arange(len(CLASSES))))

    names = []
    for c in te_cols:
        for cls in classes:
            cls_name = INT_TO_CLASS.get(int(cls), str(cls))
            names.append(f"TE_{c}_{cls_name}")

    X_tr[names] = tr_enc.astype("float32")
    X_va[names] = va_enc.astype("float32")
    X_te[names] = te_enc.astype("float32")
    return X_tr, X_va, X_te, names


def numeric_feature_cols(X: pd.DataFrame, cat_cols: list[str], cfg: dict[str, Any]) -> list[str]:
    cols = []
    for c in X.columns:
        if c in cat_cols:
            if cfg["use_cat_codes"]:
                cols.append(c)
        elif pd.api.types.is_numeric_dtype(X[c]):
            cols.append(c)
    include_patterns = cfg.get("include_patterns")
    if include_patterns:
        kept = []
        for c in cols:
            if any(p in c for p in include_patterns) or c in RAW_NUM_COLS:
                kept.append(c)
        cols = kept
    return list(dict.fromkeys(cols))


def make_xgb_params(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    params = {
        "objective": "multi:softprob",
        "num_class": len(CLASSES),
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "device": "cuda:0",
        "sampling_method": "gradient_based",
        "random_state": seed,
        "n_jobs": 4,
        "verbosity": 1,
    }
    params.update(cfg["xgb_params"])
    return params


def assert_xgb_cuda_available(allow_cpu_fallback: bool = False) -> None:
    rng = np.random.default_rng(123)
    X_probe = rng.normal(size=(512, 8)).astype(np.float32)
    y_probe = rng.integers(0, len(CLASSES), size=512, dtype=np.int32)
    try:
        probe = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=len(CLASSES),
            eval_metric="mlogloss",
            tree_method="hist",
            device="cuda:0",
            sampling_method="gradient_based",
            n_estimators=1,
            max_depth=2,
            verbosity=0,
        )
        probe.fit(X_probe, y_probe, verbose=False)
        config = json.loads(probe.get_booster().save_config())
    except Exception as exc:
        if allow_cpu_fallback:
            print(f"WARNING: XGBoost CUDA probe failed; continuing on CPU: {exc}", flush=True)
            return
        raise RuntimeError(
            "XGBoost CUDA probe failed. This run would not use GPU. "
            "Fix WSL/CUDA visibility before running full training."
        ) from exc

    actual_device = config["learner"]["generic_param"].get("device", "")
    if not str(actual_device).startswith("cuda"):
        if allow_cpu_fallback:
            print(
                f"WARNING: XGBoost fell back to {actual_device}; continuing because requested.",
                flush=True,
            )
            return
        raise RuntimeError(
            f"XGBoost is falling back to {actual_device}. GPU is not available to Python. "
            "Check that /dev/dxg exists in WSL and CUDA initializes before running."
        )
    print("XGBoost CUDA probe OK.", flush=True)


def assert_booster_on_cuda(model: xgb.XGBClassifier) -> None:
    config = json.loads(model.get_booster().save_config())
    actual_device = config["learner"]["generic_param"].get("device", "")
    if not str(actual_device).startswith("cuda"):
        raise RuntimeError(
            f"XGBoost trained on {actual_device}, not CUDA. Stopping to avoid CPU run."
        )


def class_weights(y: np.ndarray, power: float) -> np.ndarray:
    classes = np.unique(y)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    mapper = dict(zip(classes, cw))
    weights = np.array([mapper[c] for c in y], dtype=np.float32)
    if power != 1.0:
        weights = np.power(weights, power).astype(np.float32)
    return weights


def train_variant(
    root: Path,
    variant_id: int,
    cfg: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    folds: int,
    sample_rows: int | None,
) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    print("=" * 80, flush=True)
    print(f"xgb_{variant_id}: {cfg['description']}", flush=True)
    print("=" * 80, flush=True)
    seed_everything(cfg["seed"])

    X, X_test, cat_cols = build_feature_matrix(train, test, cfg)
    te_cols = select_te_cols(cat_cols, cfg)
    print(
        f"feature matrix: X={X.shape} X_test={X_test.shape} "
        f"cat_cols={len(cat_cols)} te_cols={len(te_cols)}",
        flush=True,
    )

    if sample_rows is not None and sample_rows < len(X):
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg["seed"])
        use_idx, _ = next(splitter.split(np.zeros(len(y)), y))
        use_idx = use_idx[:sample_rows]
        X = X.iloc[use_idx].reset_index(drop=True)
        y_use = y[use_idx]
        print(f"sample mode train rows={len(X)}", flush=True)
    else:
        y_use = y

    y_cpu = y_use.astype(int)
    oof = np.zeros((len(X), len(CLASSES)), dtype=np.float32)
    test_pred = np.zeros((len(X_test), len(CLASSES)), dtype=np.float32)
    fold_scores = []

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg["seed"])
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y_cpu)), y_cpu), start=1):
        fold_seed = cfg["seed"] + fold * 100
        print(f"Fold {fold}/{folds} seed={fold_seed}", flush=True)
        X_tr = X.iloc[tr_idx].copy()
        X_va = X.iloc[va_idx].copy()
        X_te = X_test.copy()
        y_tr = y_cpu[tr_idx]
        y_va = y_cpu[va_idx]

        X_tr, X_va, X_te, added_te = add_fold_target_encoding(
            X_tr,
            y_tr,
            X_va,
            X_te,
            te_cols=te_cols,
            seed=fold_seed,
            folds=min(5, folds),
            smooth=cfg["te_smooth"],
        )
        X_tr, X_va, X_te = encode_categories_three(X_tr, X_va, X_te, cat_cols)

        features = numeric_feature_cols(X_tr, cat_cols, cfg)
        X_tr_np = X_tr[features].to_numpy(dtype=np.float32)
        X_va_np = X_va[features].to_numpy(dtype=np.float32)
        X_te_np = X_te[features].to_numpy(dtype=np.float32)
        print(
            f"  train={X_tr_np.shape} valid={X_va_np.shape} "
            f"test={X_te_np.shape} added_te={len(added_te)}",
            flush=True,
        )

        sample_weight = (
            class_weights(y_tr, cfg["class_weight_power"])
            if cfg["use_class_weights"]
            else None
        )
        valid_weight = (
            class_weights(y_va, cfg["class_weight_power"])
            if cfg["use_class_weights"]
            else None
        )

        model = xgb.XGBClassifier(**make_xgb_params(cfg, fold_seed))
        model.fit(
            X_tr_np,
            y_tr,
            sample_weight=sample_weight,
            eval_set=[(X_va_np, y_va)],
            sample_weight_eval_set=[valid_weight] if valid_weight is not None else None,
            verbose=cfg["verbose_eval"],
        )
        assert_booster_on_cuda(model)

        va_probs = model.predict_proba(X_va_np).astype(np.float32)
        te_probs = model.predict_proba(X_te_np).astype(np.float32)
        oof[va_idx] = va_probs
        test_pred += te_probs / folds

        score = balanced_accuracy_score(y_va, va_probs.argmax(axis=1))
        fold_scores.append(score)
        best_iter = getattr(model, "best_iteration", None)
        print(f"  fold score={score:.6f} best_iteration={best_iter}", flush=True)

        del model, X_tr, X_va, X_te, X_tr_np, X_va_np, X_te_np
        del sample_weight, valid_weight, va_probs, te_probs
        gc.collect()

    cv = balanced_accuracy_score(y_cpu, oof.argmax(axis=1))
    print(f"xgb_{variant_id} OOF CV={cv:.6f}", flush=True)
    return oof, test_pred, cv, fold_scores


def existing_best_xgb_cv(root: Path, y: np.ndarray) -> float | None:
    scores = []
    patterns = ["xgb_*.npy", "oof_xgb_*.npy"]
    paths = []
    for pattern in patterns:
        paths.extend(sorted((root / "artifacts" / "oof").glob(pattern)))
    for path in paths:
        arr = np.load(path)
        if arr.shape == (len(y), len(CLASSES)):
            scores.append(balanced_accuracy_score(y, arr.argmax(axis=1)))
    return max(scores) if scores else None


def save_variant(
    root: Path,
    variant_id: int,
    oof: np.ndarray,
    test_pred: np.ndarray,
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

    sample = pd.read_csv(root / "input" / "sample_submission.csv")
    sample[TARGET] = test_pred.argmax(axis=1)
    sample[TARGET] = sample[TARGET].map(INT_TO_CLASS)
    sub_path = sub_dir / f"submission_xgb_{variant_id}.csv"
    sample.to_csv(sub_path, index=False)
    print(f"Saved xgb_{variant_id}", flush=True)
    print(f"  {oof_path}", flush=True)
    print(f"  {test_path}", flush=True)
    print(f"  {sub_path}", flush=True)


def variant_configs() -> dict[int, dict[str, Any]]:
    base = {
        "seed": 42,
        "description": "",
        "feature_level": 1,
        "artifact_features": False,
        "frequency_features": False,
        "qbins": [16],
        "te_mode": "none",
        "max_te_cols": 0,
        "te_smooth": "auto",
        "use_cat_codes": True,
        "use_class_weights": True,
        "class_weight_power": 1.0,
        "verbose_eval": False,
        "include_patterns": None,
        "xgb_params": {
            "learning_rate": 0.045,
            "n_estimators": 900,
            "early_stopping_rounds": 60,
            "max_depth": 8,
            "min_child_weight": 8,
            "gamma": 0.0,
            "reg_alpha": 0.10,
            "reg_lambda": 2.0,
            "subsample": 0.86,
            "colsample_bytree": 0.80,
            "max_bin": 256,
        },
    }
    specs: dict[int, dict[str, Any]] = {
        10: {
            "description": "Light XGB baseline: raw, colors, stats, qbin16.",
            "updates": {},
        },
        11: {
            "description": "Adds flux/extra colors plus qbin16/64 and core target encoding.",
            "updates": {
                "seed": 43,
                "feature_level": 2,
                "qbins": [16, 64],
                "te_mode": "core",
                "max_te_cols": 12,
                "xgb_params": {
                    "learning_rate": 0.035,
                    "n_estimators": 1400,
                    "early_stopping_rounds": 90,
                    "max_depth": 0,
                    "max_leaves": 48,
                    "grow_policy": "lossguide",
                    "min_child_weight": 9,
                    "gamma": 0.05,
                    "reg_alpha": 0.18,
                    "reg_lambda": 3.0,
                    "subsample": 0.86,
                    "colsample_bytree": 0.78,
                    "max_bin": 384,
                },
            },
        },
        12: {
            "description": "Full physics/sky features, artifact bins, frequencies, more TE.",
            "updates": {
                "seed": 44,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64],
                "te_mode": "core",
                "max_te_cols": 18,
                "xgb_params": {
                    "learning_rate": 0.028,
                    "n_estimators": 1800,
                    "early_stopping_rounds": 110,
                    "max_depth": 0,
                    "max_leaves": 56,
                    "grow_policy": "lossguide",
                    "min_child_weight": 9,
                    "gamma": 0.08,
                    "reg_alpha": 0.22,
                    "reg_lambda": 3.5,
                    "subsample": 0.84,
                    "colsample_bytree": 0.76,
                    "colsample_bylevel": 0.90,
                    "max_bin": 512,
                },
            },
        },
        13: {
            "description": "Full features with qbin256, stronger regularization, wider leaves.",
            "updates": {
                "seed": 45,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 256],
                "te_mode": "core",
                "max_te_cols": 22,
                "te_smooth": 16.0,
                "xgb_params": {
                    "learning_rate": 0.022,
                    "n_estimators": 2400,
                    "early_stopping_rounds": 140,
                    "max_depth": 0,
                    "max_leaves": 64,
                    "grow_policy": "lossguide",
                    "min_child_weight": 10,
                    "gamma": 0.12,
                    "reg_alpha": 0.28,
                    "reg_lambda": 4.0,
                    "subsample": 0.83,
                    "colsample_bytree": 0.74,
                    "colsample_bylevel": 0.88,
                    "max_bin": 640,
                },
            },
        },
        14: {
            "description": "EXP-style lossguide run with more TE and deeper histogram bins.",
            "updates": {
                "seed": 46,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 256],
                "te_mode": "core",
                "max_te_cols": 26,
                "te_smooth": 12.0,
                "xgb_params": {
                    "learning_rate": 0.018,
                    "n_estimators": 3000,
                    "early_stopping_rounds": 160,
                    "max_depth": 0,
                    "max_leaves": 72,
                    "grow_policy": "lossguide",
                    "min_child_weight": 10,
                    "gamma": 0.18,
                    "reg_alpha": 0.30,
                    "reg_lambda": 4.4,
                    "subsample": 0.82,
                    "colsample_bytree": 0.74,
                    "colsample_bylevel": 0.86,
                    "max_bin": 768,
                },
            },
        },
        15: {
            "description": "Lower LR, more class-weight smoothing, all target encodable columns.",
            "updates": {
                "seed": 47,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 256],
                "te_mode": "all",
                "max_te_cols": 32,
                "te_smooth": 20.0,
                "class_weight_power": 0.9,
                "xgb_params": {
                    "learning_rate": 0.016,
                    "n_estimators": 3400,
                    "early_stopping_rounds": 180,
                    "max_depth": 0,
                    "max_leaves": 80,
                    "grow_policy": "lossguide",
                    "min_child_weight": 12,
                    "gamma": 0.20,
                    "reg_alpha": 0.35,
                    "reg_lambda": 4.8,
                    "subsample": 0.82,
                    "colsample_bytree": 0.72,
                    "colsample_bylevel": 0.86,
                    "max_bin": 896,
                },
            },
        },
        16: {
            "description": "Alternate all-TE run with lighter regularization and qbin64 focus.",
            "updates": {
                "seed": 48,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64],
                "te_mode": "all",
                "max_te_cols": 36,
                "te_smooth": 8.0,
                "xgb_params": {
                    "learning_rate": 0.020,
                    "n_estimators": 2800,
                    "early_stopping_rounds": 150,
                    "max_depth": 0,
                    "max_leaves": 68,
                    "grow_policy": "lossguide",
                    "min_child_weight": 8,
                    "gamma": 0.10,
                    "reg_alpha": 0.20,
                    "reg_lambda": 3.2,
                    "subsample": 0.85,
                    "colsample_bytree": 0.76,
                    "colsample_bylevel": 0.90,
                    "max_bin": 640,
                },
            },
        },
        61: {
            "description": "5-fold public full FE, qbin16/64/256, core TE, lossguide leaves72.",
            "updates": {
                "seed": 8061,
                "folds": 5,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 256],
                "te_mode": "core",
                "max_te_cols": 26,
                "te_smooth": 12.0,
                "xgb_params": {
                    "learning_rate": 0.018,
                    "n_estimators": 3000,
                    "early_stopping_rounds": 160,
                    "max_depth": 0,
                    "max_leaves": 72,
                    "grow_policy": "lossguide",
                    "min_child_weight": 10,
                    "gamma": 0.16,
                    "reg_alpha": 0.30,
                    "reg_lambda": 4.4,
                    "subsample": 0.82,
                    "colsample_bytree": 0.74,
                    "colsample_bylevel": 0.86,
                    "max_bin": 768,
                },
            },
        },
        62: {
            "description": "5-fold all-TE, lower LR, class-weight smoothing, wider leaves.",
            "updates": {
                "seed": 8062,
                "folds": 5,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 256],
                "te_mode": "all",
                "max_te_cols": 34,
                "te_smooth": 20.0,
                "class_weight_power": 0.90,
                "xgb_params": {
                    "learning_rate": 0.016,
                    "n_estimators": 3400,
                    "early_stopping_rounds": 180,
                    "max_depth": 0,
                    "max_leaves": 80,
                    "grow_policy": "lossguide",
                    "min_child_weight": 12,
                    "gamma": 0.20,
                    "reg_alpha": 0.35,
                    "reg_lambda": 4.8,
                    "subsample": 0.82,
                    "colsample_bytree": 0.72,
                    "colsample_bylevel": 0.86,
                    "max_bin": 896,
                },
            },
        },
        63: {
            "description": "5-fold all-TE qbin64 focus, lighter regularization for diversity.",
            "updates": {
                "seed": 8063,
                "folds": 5,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64],
                "te_mode": "all",
                "max_te_cols": 38,
                "te_smooth": 8.0,
                "xgb_params": {
                    "learning_rate": 0.020,
                    "n_estimators": 2800,
                    "early_stopping_rounds": 150,
                    "max_depth": 0,
                    "max_leaves": 68,
                    "grow_policy": "lossguide",
                    "min_child_weight": 8,
                    "gamma": 0.10,
                    "reg_alpha": 0.20,
                    "reg_lambda": 3.2,
                    "subsample": 0.85,
                    "colsample_bytree": 0.76,
                    "colsample_bylevel": 0.90,
                    "max_bin": 640,
                },
            },
        },
        64: {
            "description": "10-fold core-TE full FE, stable conservative leaves64.",
            "updates": {
                "seed": 8064,
                "folds": 10,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 256],
                "te_mode": "core",
                "max_te_cols": 24,
                "te_smooth": 16.0,
                "xgb_params": {
                    "learning_rate": 0.020,
                    "n_estimators": 2600,
                    "early_stopping_rounds": 140,
                    "max_depth": 0,
                    "max_leaves": 64,
                    "grow_policy": "lossguide",
                    "min_child_weight": 10,
                    "gamma": 0.12,
                    "reg_alpha": 0.28,
                    "reg_lambda": 4.0,
                    "subsample": 0.83,
                    "colsample_bytree": 0.74,
                    "colsample_bylevel": 0.88,
                    "max_bin": 768,
                },
            },
        },
        65: {
            "description": "10-fold all-TE full FE, smoother weights and leaves72.",
            "updates": {
                "seed": 8065,
                "folds": 10,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 256],
                "te_mode": "all",
                "max_te_cols": 34,
                "te_smooth": 18.0,
                "class_weight_power": 0.95,
                "xgb_params": {
                    "learning_rate": 0.017,
                    "n_estimators": 3200,
                    "early_stopping_rounds": 170,
                    "max_depth": 0,
                    "max_leaves": 72,
                    "grow_policy": "lossguide",
                    "min_child_weight": 11,
                    "gamma": 0.18,
                    "reg_alpha": 0.33,
                    "reg_lambda": 4.6,
                    "subsample": 0.82,
                    "colsample_bytree": 0.73,
                    "colsample_bylevel": 0.86,
                    "max_bin": 896,
                },
            },
        },
        66: {
            "description": "10-fold widest qbins with all TE, strongest regularization.",
            "updates": {
                "seed": 8066,
                "folds": 10,
                "feature_level": 3,
                "artifact_features": True,
                "frequency_features": True,
                "qbins": [16, 64, 128, 256],
                "te_mode": "all",
                "max_te_cols": 40,
                "te_smooth": 24.0,
                "class_weight_power": 0.90,
                "xgb_params": {
                    "learning_rate": 0.014,
                    "n_estimators": 3800,
                    "early_stopping_rounds": 200,
                    "max_depth": 0,
                    "max_leaves": 88,
                    "grow_policy": "lossguide",
                    "min_child_weight": 13,
                    "gamma": 0.24,
                    "reg_alpha": 0.42,
                    "reg_lambda": 5.2,
                    "subsample": 0.80,
                    "colsample_bytree": 0.70,
                    "colsample_bylevel": 0.84,
                    "max_bin": 1024,
                },
            },
        },
    }
    out = {}
    for variant_id, spec in specs.items():
        cfg = deepcopy(base)
        for key, value in spec["updates"].items():
            if key == "xgb_params":
                cfg["xgb_params"].update(value)
            else:
                cfg[key] = value
        cfg["description"] = spec["description"]
        out[variant_id] = cfg
    return out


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        if "__file__" in globals()
        else Path.cwd(),
    )
    parser.add_argument("--variants", default="61,62,63,64,65,66")
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--verbose-eval", type=int, default=None)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring extra notebook/runtime args: {unknown}", flush=True)
    return args


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    available = variant_configs()
    variant_ids = parse_variants(args.variants, available)
    train = pd.read_csv(root / "input" / "train.csv")
    test = pd.read_csv(root / "input" / "test.csv")
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()

    print(f"XGBoost version: {xgb.__version__}", flush=True)
    print(f"Train={train.shape} Test={test.shape}", flush=True)
    print(f"Variants={variant_ids}", flush=True)
    assert_xgb_cuda_available(allow_cpu_fallback=args.allow_cpu_fallback)

    for variant_id in variant_ids:
        cfg = deepcopy(available[variant_id])
        if args.verbose_eval is not None:
            cfg["verbose_eval"] = args.verbose_eval
        folds = int(args.folds or cfg.get("folds", 5))
        print(f"xgb_{variant_id} configured folds={folds}", flush=True)
        oof, test_pred, cv, folds = train_variant(
            root=root,
            variant_id=variant_id,
            cfg=cfg,
            train=train,
            test=test,
            y=y,
            folds=folds,
            sample_rows=args.sample_rows,
        )
        if args.sample_rows is not None:
            print("Sample run: skipping save.", flush=True)
            continue

        print(f"xgb_{variant_id} CV={cv:.6f}; saving completed variant.", flush=True)
        if not args.no_save:
            save_variant(root, variant_id, oof, test_pred)


if __name__ == "__main__":
    main()
