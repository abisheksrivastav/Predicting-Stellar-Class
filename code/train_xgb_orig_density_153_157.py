#!/usr/bin/env python
"""Train XGB 153-157 with multiresolution original-data density features.

The original SDSS rows are useful as a target-stat reference, but their raw
distribution differs from the competition data. These variants compare no
augmentation against low-weight augmentation while keeping validation folds
strictly competition-only.
"""

from __future__ import annotations

import argparse
import gc
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from train_xgb_elite_131_135 import apply_logit_offsets, tune_offsets
from train_xgb_orig_te_120_124 import (
    TARGET,
    assert_xgb_cuda_available,
    default_data_dir,
    default_root,
    load_orig_if_requested,
    metric,
    read_competition_data,
    save_variant,
    train_variant,
    variant_configs as old_variant_configs,
)


BEST_XGB_CV = 0.968783


def variant_configs() -> dict[int, dict[str, Any]]:
    base = deepcopy(old_variant_configs()[121])
    base.update(
        {
            "feature_set": "physics_density_te",
            "fold_te_policy": "density",
            "orig_te_policy": "density",
            "orig_te_smooth": 18.0,
            "orig_te_support": True,
            "orig_te_prior": "competition",
            "te_smooth": 12.0,
            "drop_raw_combo": True,
            "use_orig_rows": False,
            "orig_row_weight": 0.0,
            "class_weight_power": 0.98,
        }
    )
    base["xgb_params"].update(
        {
            "learning_rate": 0.018,
            "n_estimators": 4600,
            "early_stopping_rounds": 220,
            "max_depth": 0,
            "max_leaves": 72,
            "grow_policy": "lossguide",
            "min_child_weight": 10,
            "gamma": 0.08,
            "reg_alpha": 0.24,
            "reg_lambda": 4.5,
            "subsample": 0.86,
            "colsample_bytree": 0.74,
            "colsample_bylevel": 0.88,
            "max_bin": 768,
        }
    )

    specs: dict[int, dict[str, Any]] = {
        153: {
            "description": (
                "Multiresolution redshift/color density target statistics from original SDSS; "
                "dense fold TE; raw interaction IDs removed."
            ),
            "updates": {"seed": 15353},
        },
        154: {
            "description": (
                "XGB 153 plus original SDSS rows at 0.02 weight to add weak external support "
                "without dominating competition rows."
            ),
            "updates": {
                "seed": 13131,
                "feature_set": "sky_flux_te",
                "fold_te_policy": "combo",
                "orig_te_policy": "cat_combo",
                "orig_te_smooth": 28.0,
                "orig_te_support": False,
                "orig_te_prior": "original",
                "te_smooth": 10.0,
                "drop_raw_combo": False,
                "class_weight_power": 0.98,
                "use_orig_rows": True,
                "orig_row_weight": 0.02,
                "xgb_params": {
                    "learning_rate": 0.0175,
                    "n_estimators": 4400,
                    "early_stopping_rounds": 220,
                    "max_leaves": 76,
                    "min_child_weight": 8,
                    "gamma": 0.08,
                    "reg_alpha": 0.22,
                    "reg_lambda": 4.8,
                    "subsample": 0.86,
                    "colsample_bytree": 0.77,
                    "colsample_bylevel": 0.88,
                    "max_bin": 768,
                },
            },
        },
        155: {
            "description": (
                "Low-weight original augmentation at 0.05 with smaller leaves and stronger "
                "regularization for distribution-shift resistance."
            ),
            "updates": {
                "seed": 13131,
                "feature_set": "sky_flux_te",
                "fold_te_policy": "combo",
                "orig_te_policy": "cat_combo",
                "orig_te_support": False,
                "orig_te_prior": "original",
                "drop_raw_combo": False,
                "use_orig_rows": True,
                "orig_row_weight": 0.05,
                "orig_te_smooth": 28.0,
                "te_smooth": 10.0,
                "class_weight_power": 0.98,
                "xgb_params": {
                    "learning_rate": 0.0175,
                    "n_estimators": 4400,
                    "early_stopping_rounds": 220,
                    "max_leaves": 76,
                    "min_child_weight": 8,
                    "gamma": 0.08,
                    "reg_alpha": 0.22,
                    "reg_lambda": 4.8,
                    "subsample": 0.86,
                    "colsample_bytree": 0.77,
                    "colsample_bylevel": 0.88,
                    "max_bin": 768,
                },
            },
        },
        156: {
            "description": (
                "Density features without original rows; keeps raw interaction IDs and uses "
                "stronger balanced-class pressure for STAR recall."
            ),
            "updates": {
                "seed": 15656,
                "drop_raw_combo": False,
                "class_weight_power": 1.02,
                "orig_te_smooth": 14.0,
                "xgb_params": {
                    "max_leaves": 80,
                    "min_child_weight": 9,
                    "gamma": 0.07,
                    "reg_alpha": 0.20,
                    "reg_lambda": 4.2,
                    "colsample_bytree": 0.77,
                },
            },
        },
        157: {
            "description": (
                "Original density features with compact combo-only fold TE to test whether the "
                "wider cross-fitted encoding is adding signal or noise."
            ),
            "updates": {
                "seed": 15757,
                "feature_set": "physics_density_compact_te",
                "fold_te_policy": "combo",
                "drop_raw_combo": True,
                "orig_te_smooth": 20.0,
                "class_weight_power": 0.96,
                "xgb_params": {
                    "learning_rate": 0.018,
                    "max_leaves": 76,
                    "min_child_weight": 10,
                    "gamma": 0.09,
                    "reg_alpha": 0.26,
                    "reg_lambda": 4.7,
                },
            },
        },
    }

    variants: dict[int, dict[str, Any]] = {}
    for variant_id, spec in specs.items():
        cfg = deepcopy(base)
        for key, value in spec["updates"].items():
            if key == "xgb_params":
                cfg["xgb_params"].update(value)
            else:
                cfg[key] = value
        cfg["description"] = spec["description"]
        variants[variant_id] = cfg
    return variants


def parse_variants(raw: str, available: dict[int, dict[str, Any]]) -> list[int]:
    if raw == "all":
        return sorted(available)
    selected = [int(token.strip()) for token in raw.split(",") if token.strip()]
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"Unknown variants {unknown}; available={sorted(available)}")
    return selected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--orig-path", type=Path, default=None)
    parser.add_argument("--variants", default="all")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--n-estimators-override", type=int, default=None)
    parser.add_argument("--early-stopping-override", type=int, default=None)
    parser.add_argument("--accept-threshold", type=float, default=BEST_XGB_CV)
    parser.add_argument("--save-all", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-offsets", action="store_true")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--verbose-eval", type=int, default=None)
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
        frac = min(1.0, args.sample_rows / len(train))
        train = (
            train.groupby(TARGET, group_keys=False)
            .sample(frac=frac, random_state=42)
            .sort_values("id")
            .reset_index(drop=True)
        )
        test = test.sample(
            n=min(max(args.sample_rows // 2, 1000), len(test)), random_state=42
        ).sort_values("id").reset_index(drop=True)

    orig_path = args.orig_path
    if orig_path is None:
        local_orig = data_dir / "star_classification.csv"
        kaggle_orig = Path(
            "/kaggle/input/datasets/fedesoriano/stellar-classification-dataset-sdss17/"
            "star_classification.csv"
        )
        orig_path = local_orig if local_orig.exists() else kaggle_orig
    orig = load_orig_if_requested(orig_path, train.columns.tolist())
    if orig is None:
        raise FileNotFoundError(f"Original SDSS data is required: {orig_path}")

    assert_xgb_cuda_available(allow_cpu_fallback=args.allow_cpu_fallback)
    y = train[TARGET].map({"GALAXY": 0, "QSO": 1, "STAR": 2}).to_numpy()
    screening = args.folds != 5 or args.sample_rows is not None
    if screening:
        print("Screening mode: artifacts and submissions will not be saved.", flush=True)

    report_rows = []
    for variant_id in variant_ids:
        cfg = deepcopy(available[variant_id])
        if args.verbose_eval is not None:
            cfg["verbose_eval"] = args.verbose_eval
        if args.n_estimators_override is not None:
            cfg["xgb_params"]["n_estimators"] = args.n_estimators_override
        if args.early_stopping_override is not None:
            cfg["xgb_params"]["early_stopping_rounds"] = args.early_stopping_override

        oof, test_pred, raw_cv, raw_ll = train_variant(
            root=root,
            data_dir=data_dir,
            variant_id=variant_id,
            cfg=cfg,
            train=train,
            test=test,
            orig=orig,
            folds=args.folds,
            allow_cpu_fallback=args.allow_cpu_fallback,
            use_orig_rows=bool(cfg.get("use_orig_rows", False)),
        )

        offsets = np.zeros(3, dtype=np.float32)
        final_oof, final_test, final_cv = oof, test_pred, raw_cv
        if not args.no_offsets:
            offsets, offset_cv = tune_offsets(y, oof, max_abs=0.045)
            if offset_cv > raw_cv:
                final_oof = apply_logit_offsets(oof, offsets)
                final_test = apply_logit_offsets(test_pred, offsets)
                final_cv = offset_cv
        final_ll = log_loss(y, np.clip(final_oof, 1e-15, 1.0 - 1e-15), labels=[0, 1, 2])
        accepted = final_cv > args.accept_threshold or args.save_all
        can_save = accepted and not args.no_save and not screening
        print(
            f"xgb_{variant_id}: raw_cv={raw_cv:.6f} final_cv={final_cv:.6f} "
            f"raw_ll={raw_ll:.6f} final_ll={final_ll:.6f} "
            f"offsets={offsets.tolist()} save={can_save}",
            flush=True,
        )
        report_rows.append(
            {
                "name": f"xgb_{variant_id}",
                "folds": args.folds,
                "raw_cv": raw_cv,
                "final_cv": final_cv,
                "raw_logloss": raw_ll,
                "final_logloss": final_ll,
                "orig_row_weight": cfg.get("orig_row_weight", 0.0),
                "offset_galaxy": float(offsets[0]),
                "offset_qso": float(offsets[1]),
                "offset_star": float(offsets[2]),
                "saved": can_save,
                "description": cfg["description"],
            }
        )
        if can_save:
            save_variant(root, data_dir, variant_id, final_oof, final_test, final_cv, final_ll)
        del oof, test_pred, final_oof, final_test
        gc.collect()

    report_dir = root / "artifacts" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    suffix = "screen" if screening else "report"
    report_path = report_dir / f"xgb_orig_density_153_157_{suffix}.csv"
    pd.DataFrame(report_rows).to_csv(report_path, index=False)
    print("Saved report:", report_path, flush=True)


if __name__ == "__main__":
    main()
