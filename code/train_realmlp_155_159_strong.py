#!/usr/bin/env python
"""Train five RealMLP-100-derived candidates (155-159).

The batch keeps RealMLP 100's proven smooth-clipped backbone and tests focused
astronomy feature profiles. Target encoding is fitted independently inside
each outer fold by the reused trainer, so validation and test rows never
contribute target values.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import KBinsDiscretizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import kaggle_realmlp_97_101_5fold as realmlp_base  # noqa: E402


ID = realmlp_base.ID
TARGET = realmlp_base.TARGET
CLASS_TO_INT = realmlp_base.CLASS_TO_INT


def realmlp100_config() -> dict[str, Any]:
    cfg = realmlp_base.base_config()
    cfg.update(
        {
            "n_ens": 8,
            "embed_dim": 12,
            "onehot_thresh": 12,
            "hidden_dims": [704, 640, 512],
            "dropout": 0.060,
            "p_drop_sched": "flat_cos",
            "pbld_hidden_dim": 26,
            "pbld_out_dim": 6,
            "pbld_freq_scale": 4.25,
            "pbld_lr_factor": 0.070,
            "lr": 0.0076,
            "weight_decay": 0.0160,
            "ema_decay": 0.9981,
            "ls_eps": 0.038,
            "tfms": ["median_center", "robust_scale", "smooth_clip"],
            "epochs": 10,
            "train_bs": 256,
            "eval_bs": 8192,
            "split_seed": 9200,
        }
    )
    return cfg


def variant_configs() -> dict[int, dict[str, Any]]:
    base = realmlp100_config()
    variants = {
        155: {
            "description": "RealMLP 100 replication with a fresh seed and longer EMA training.",
            "feature_profile": "baseline",
            "updates": {
                "random_state": 15542,
                "epochs": 11,
                "lr": 0.0073,
                "ema_decay": 0.99815,
            },
        },
        156: {
            "description": "RealMLP 100 backbone with a 12-member internal ensemble to reduce seed variance.",
            "feature_profile": "baseline",
            "updates": {
                "random_state": 15642,
                "n_ens": 12,
                "epochs": 10,
                "train_bs": 384,
            },
        },
        157: {
            "description": "RealMLP 100 with all ten photometric color indices and no redundant summaries.",
            "feature_profile": "color_indices",
            "updates": {
                "random_state": 15742,
                "n_ens": 10,
                "epochs": 10,
                "train_bs": 384,
            },
        },
        158: {
            "description": "All ten color indices with RealMLP 100's original seed and parameters.",
            "feature_profile": "color_indices",
            "updates": {
                "random_state": 9200,
            },
        },
        159: {
            "description": "All-color FE with compact color bins and focused spectral/color interactions.",
            "feature_profile": "color_bins",
            "updates": {
                "random_state": 15942,
                "n_ens": 10,
                "onehot_thresh": 14,
                "dropout": 0.055,
                "p_drop_sched": "flat_cos",
                "lr": 0.0072,
                "weight_decay": 0.0165,
                "epochs": 11,
                "train_bs": 384,
            },
        },
    }
    output = {}
    for variant_id, spec in variants.items():
        cfg = deepcopy(base)
        cfg.update(spec["updates"])
        output[variant_id] = {
            "name": f"realmlp_{variant_id}",
            "description": spec["description"],
            "feature_set": spec["feature_profile"],
            "config": cfg,
        }
    return output


def profile_options(profile: str) -> dict[str, bool]:
    return {
        "all_colors": profile
        in {"color_indices", "color_bins", "colors", "interactions", "combined"},
        "photo_summary": profile in {"colors", "interactions", "combined"},
        "redshift": profile in {"redshift", "interactions", "combined"},
        "interaction_bins": profile in {"color_bins", "interactions", "combined"},
        "sky": profile == "combined",
    }


def build_features(train: pd.DataFrame, test: pd.DataFrame, profile: str):
    train = train.copy()
    test = test.copy()
    train[TARGET] = train[TARGET].map(CLASS_TO_INT)
    X = train.drop([ID, TARGET], axis=1)
    y = train[TARGET].copy()
    X_test = test.drop(columns=[ID])
    train_id = train[ID].copy()
    test_id = test[ID].copy()

    raw_cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    raw_num_cols = X.select_dtypes(exclude=["object", "category", "bool"]).columns.tolist()
    category_map: dict[str, Any] = {}
    options = profile_options(profile)

    base_color_pairs = [("u", "g"), ("g", "r"), ("i", "z"), ("r", "z"), ("u", "z")]
    all_color_pairs = list(combinations(["u", "g", "r", "i", "z"], 2))
    color_pairs = all_color_pairs if options["all_colors"] else base_color_pairs

    def add_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        redshift = df["redshift"].astype(np.float64)
        safe_redshift = redshift + np.where(redshift >= 0, 1e-6, -1e-6)
        df["_g_/_redshift"] = (df["g"] / safe_redshift).clip(-1e5, 1e5).astype("float32")
        df["_i_/_redshift"] = (df["i"] / safe_redshift).clip(-1e5, 1e5).astype("float32")
        df["_Distance_Modulus"] = (6.0 * np.log10(np.abs(redshift) + 1e-6)).astype("float32")
        for left, right in color_pairs:
            df[f"_{left}-{right}"] = (df[left] - df[right]).astype("float32")

        if options["photo_summary"]:
            mags = df[["u", "g", "r", "i", "z"]].to_numpy(dtype=np.float64)
            df["_photo_mean"] = np.mean(mags, axis=1).astype("float32")
            df["_photo_std"] = np.std(mags, axis=1).astype("float32")
            df["_photo_range"] = (np.max(mags, axis=1) - np.min(mags, axis=1)).astype("float32")
            df["_photo_slope"] = ((df["z"] - df["u"]) / 4.0).astype("float32")
            df["_blue_mean"] = ((df["u"] + df["g"]) / 2.0).astype("float32")
            df["_red_mean"] = ((df["r"] + df["i"] + df["z"]) / 3.0).astype("float32")

        if options["redshift"]:
            one_plus = np.maximum(1.0 + redshift, 1e-4)
            df["_redshift_signed_log"] = (np.sign(redshift) * np.log1p(np.abs(redshift))).astype("float32")
            df["_redshift_inv_abs"] = (1.0 / (np.abs(redshift) + 0.02)).clip(0, 50).astype("float32")
            df["_g-r_/_1pz"] = ((df["g"] - df["r"]) / one_plus).astype("float32")
            df["_u-z_/_1pz"] = ((df["u"] - df["z"]) / one_plus).astype("float32")
            df["_photo_mean_/_1pz"] = (
                df[["u", "g", "r", "i", "z"]].mean(axis=1) / one_plus
            ).astype("float32")

        if options["sky"]:
            alpha_rad = np.deg2rad(df["alpha"].astype(np.float64))
            delta_rad = np.deg2rad(df["delta"].astype(np.float64))
            df["_alpha_sin"] = np.sin(alpha_rad).astype("float32")
            df["_alpha_cos"] = np.cos(alpha_rad).astype("float32")
            df["_delta_sin"] = np.sin(delta_rad).astype("float32")
            df["_delta_cos"] = np.cos(delta_rad).astype("float32")
        return df

    X = add_numeric_features(X)
    X_test = add_numeric_features(X_test)

    def encode_base_categories(df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        for col in raw_cat_cols:
            if fit:
                codes, uniques = pd.factorize(df[col], sort=False)
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                mapping = {value: idx for idx, value in enumerate(uniques)}
                codes = df[col].map(mapping).fillna(-1).astype("int32")
            df[col] = pd.Series(codes, index=df.index).astype("category")

        for col in raw_num_cols:
            cat_name = f"{col}_cat_"
            floored = np.floor(df[col])
            if fit:
                codes, uniques = pd.factorize(floored, sort=False)
                category_map[col] = uniques
            else:
                mapping = {value: idx for idx, value in enumerate(category_map[col])}
                codes = floored.map(mapping).fillna(-1).astype("int32")
            df[cat_name] = pd.Series(codes, index=df.index).astype("category")
        return df

    X = encode_base_categories(X, fit=True)
    X_test = encode_base_categories(X_test, fit=False)

    bin_config: dict[str, list[int]] = {"delta": [100, 500]}
    if options["redshift"]:
        bin_config["redshift"] = [64, 128]
    if options["interaction_bins"]:
        bin_config.update({"_g-r": [64], "_u-z": [64], "_photo_std": [32]})

    for col, bin_counts in bin_config.items():
        if col not in X.columns:
            continue
        for n_bins in bin_counts:
            bin_name = f"{col}_{n_bins}_quantile_bin_"
            discretizer = KBinsDiscretizer(
                n_bins=n_bins,
                encode="ordinal",
                strategy="quantile",
                subsample=None,
            )
            X[bin_name] = discretizer.fit_transform(X[[col]]).ravel().astype("int32")
            X_test[bin_name] = discretizer.transform(X_test[[col]]).ravel().astype("int32")
            X[bin_name] = X[bin_name].astype("category")
            X_test[bin_name] = X_test[bin_name].astype("category")

    combo_specs: list[tuple[str, ...]] = [
        ("alpha_cat_", "delta_cat_"),
        ("u_cat_", "z_cat_"),
    ]
    if options["redshift"]:
        combo_specs.extend(
            [
                ("spectral_type", "redshift_64_quantile_bin_"),
                ("galaxy_population", "redshift_64_quantile_bin_"),
                ("redshift_cat_", "u_cat_", "z_cat_"),
            ]
        )
    if options["interaction_bins"]:
        combo_specs.extend(
            [
                ("spectral_type", "galaxy_population"),
                ("_g-r_64_quantile_bin_", "redshift_64_quantile_bin_"),
                ("_u-z_64_quantile_bin_", "redshift_64_quantile_bin_"),
                ("spectral_type", "_g-r_64_quantile_bin_"),
            ]
        )

    combo_names: list[str] = []
    for columns in combo_specs:
        if not all(col in X.columns for col in columns):
            continue
        combo_name = "_".join(columns) + "_"
        combo_names.append(combo_name)
        train_key = X[columns[0]].astype(str)
        test_key = X_test[columns[0]].astype(str)
        for col in columns[1:]:
            train_key = train_key + "_" + X[col].astype(str)
            test_key = test_key + "_" + X_test[col].astype(str)
        codes, uniques = pd.factorize(train_key, sort=False)
        mapping = {value: idx for idx, value in enumerate(uniques)}
        X[combo_name] = pd.Series(codes, index=X.index).astype("category")
        X_test[combo_name] = test_key.map(mapping).fillna(-1).astype("int32").astype("category")

    cat_cols = sorted(X.select_dtypes(include=["category"]).columns.tolist())
    X = X.reindex(sorted(X.columns), axis=1)
    X_test = X_test.reindex(X.columns, axis=1)
    print(
        f"profile={profile} X={X.shape} test={X_test.shape} "
        f"categorical={len(cat_cols)} TE_combos={len(combo_names)}",
        flush=True,
    )
    return X, y, X_test, train_id, test_id, cat_cols, combo_names


def parse_ids(value: str, available: dict[int, dict[str, Any]]) -> list[int]:
    if value.strip().lower() == "all":
        return sorted(available)
    result = [int(token.strip()) for token in value.split(",") if token.strip()]
    unknown = sorted(set(result) - set(available))
    if unknown:
        raise ValueError(f"Unknown variants {unknown}; available={sorted(available)}")
    return result


def default_root() -> Path:
    return Path("/kaggle/working") if Path("/kaggle/working").exists() else PROJECT_ROOT


def default_data_dir(root: Path) -> Path:
    kaggle = Path("/kaggle/input/competitions/playground-series-s6e6")
    return kaggle if kaggle.exists() else root / "input"


def save_run_metadata(root: Path, spec: dict[str, Any], result: dict[str, Any]) -> None:
    metadata_dir = root / "artifacts" / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / f"{spec['name']}_meta.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)

    submission = root / "submissions" / f"submission_{spec['name']}.csv"
    if submission.exists():
        scored = root / "submissions" / (
            f"submission_{spec['name']}_auc_na_cv_{result['cv_score']:.6f}.csv"
        )
        pd.read_csv(submission).to_csv(scored, index=False)
        print("Saved scored submission:", scored, flush=True)
    print("Saved metadata:", metadata_path, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--variants", default="155,156,157,158,159")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--verbosity", type=int, default=1)
    parser.add_argument("--no-save", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        print("Ignoring notebook/runtime arguments:", unknown, flush=True)
    return args


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    data_dir = args.data_dir.resolve() if args.data_dir else default_data_dir(root).resolve()
    variants = variant_configs()
    variant_ids = parse_ids(args.variants, variants)

    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    elif args.device != "cpu":
        raise RuntimeError("CUDA is required for a full run; use --device cpu only for smoke tests")

    train, test = realmlp_base.load_data(data_dir, sample_rows=args.sample_rows)
    for variant_id in variant_ids:
        spec = deepcopy(variants[variant_id])
        for artifact in [
            root / "artifacts" / "oof" / f"oof_{spec['name']}.npy",
            root / "artifacts" / "test" / f"test_pred_{spec['name']}.npy",
        ]:
            if artifact.exists() and not args.no_save:
                raise FileExistsError(f"Refusing to overwrite existing artifact: {artifact}")

        print("\n" + "#" * 80, flush=True)
        print(f"Building variant {variant_id}: {spec['description']}", flush=True)
        print("#" * 80, flush=True)
        X, y, X_test, train_id, test_id, cat_cols, combo_names = build_features(
            train, test, spec["feature_set"]
        )
        if args.epochs_override is not None:
            spec["config"]["epochs"] = args.epochs_override
        if args.device is not None:
            spec["config"]["device"] = args.device
        spec["config"]["verbosity"] = args.verbosity

        result = realmlp_base.run_variant(
            variant_id=variant_id,
            spec=spec,
            X=X,
            y=y,
            X_test=X_test,
            train_id=train_id,
            test_id=test_id,
            cat_cols=cat_cols,
            combo_names=combo_names,
            folds=args.folds,
            root=root,
            no_save=args.no_save,
        )
        if not args.no_save:
            save_run_metadata(root, spec, result)
        del X, y, X_test, train_id, test_id, cat_cols, combo_names
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
