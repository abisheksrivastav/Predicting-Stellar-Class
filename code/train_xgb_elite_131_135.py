#!/usr/bin/env python
"""Train elite XGB 131-135 candidates from the all-model audit.

The audit showed the strongest single XGBs are 120-124, especially:
  - xgb_121: best balanced accuracy, stronger STAR recall
  - xgb_123: best XGB logloss, stronger GALAXY recall
  - xgb_120/122: stable wide_binfreq/original-target-stat variants

This batch keeps that feature family, varies the useful tradeoffs, and applies
a small OOF-learned logit-offset postprocess because the competition metric is
balanced accuracy rather than logloss.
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

from train_xgb_orig_te_120_124 import (
    CLASS_NAMES,
    ID,
    TARGET,
    default_data_dir,
    default_root,
    load_orig_if_requested,
    metric,
    read_competition_data,
    save_variant,
    train_variant,
    variant_configs as previous_variant_configs,
)


BEST_OLD_XGB_CV = 0.968423


def variant_configs() -> dict[int, dict[str, Any]]:
    old = previous_variant_configs()
    base = deepcopy(old[121])
    specs = {
        131: {
            "base": 121,
            "description": (
                "Elite xgb_121 successor: sky/flux FE, cat+combo original stats, "
                "slightly stronger STAR/QSO boundary regularization."
            ),
            "updates": {
                "seed": 13131,
                "feature_set": "sky_flux_te",
                "te_smooth": 10.0,
                "orig_te_policy": "cat_combo",
                "orig_te_smooth": 28.0,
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
        132: {
            "base": 123,
            "description": (
                "Elite xgb_123 successor: wide_binfreq FE with all categorical "
                "original stats, tuned for low logloss plus offset BAC."
            ),
            "updates": {
                "seed": 13132,
                "feature_set": "wide_binfreq_te",
                "te_smooth": 20.0,
                "orig_te_policy": "all_cat",
                "orig_te_smooth": 64.0,
                "class_weight_power": 0.90,
                "xgb_params": {
                    "learning_rate": 0.0125,
                    "n_estimators": 6200,
                    "early_stopping_rounds": 300,
                    "max_leaves": 112,
                    "min_child_weight": 18,
                    "gamma": 0.20,
                    "reg_alpha": 0.62,
                    "reg_lambda": 7.2,
                    "subsample": 0.80,
                    "colsample_bytree": 0.66,
                    "colsample_bylevel": 0.80,
                    "max_bin": 1024,
                },
            },
        },
        133: {
            "base": 120,
            "description": (
                "Elite xgb_120 successor: wide_binfreq strong original stats, "
                "without original-row augmentation because the augmented run "
                "hurt balanced accuracy."
            ),
            "updates": {
                "seed": 13133,
                "feature_set": "wide_binfreq_te",
                "te_smooth": 12.0,
                "orig_te_policy": "strong",
                "orig_te_smooth": 32.0,
                "use_orig_rows": False,
                "class_weight_power": 0.99,
                "xgb_params": {
                    "learning_rate": 0.0160,
                    "n_estimators": 4700,
                    "early_stopping_rounds": 240,
                    "max_leaves": 88,
                    "min_child_weight": 10,
                    "gamma": 0.10,
                    "reg_alpha": 0.30,
                    "reg_lambda": 5.0,
                    "subsample": 0.85,
                    "colsample_bytree": 0.74,
                    "colsample_bylevel": 0.86,
                    "max_bin": 768,
                },
            },
        },
        134: {
            "base": 124,
            "description": (
                "Elite STAR-recall model: wide FE, strong class weights, and "
                "shallower trees to stabilize minority boundaries without "
                "using original rows."
            ),
            "updates": {
                "seed": 13134,
                "feature_set": "wide_te",
                "te_smooth": 7.0,
                "orig_te_policy": "strong",
                "orig_te_smooth": 26.0,
                "use_orig_rows": False,
                "class_weight_power": 1.06,
                "xgb_params": {
                    "learning_rate": 0.020,
                    "n_estimators": 3800,
                    "early_stopping_rounds": 200,
                    "max_depth": 8,
                    "max_leaves": 64,
                    "min_child_weight": 7,
                    "gamma": 0.05,
                    "reg_alpha": 0.14,
                    "reg_lambda": 3.8,
                    "subsample": 0.88,
                    "colsample_bytree": 0.80,
                    "colsample_bylevel": 0.90,
                    "max_bin": 640,
                },
            },
        },
        135: {
            "base": 122,
            "description": (
                "Elite binfreq model: combo/bin original stats, higher leaves, "
                "and stronger regularization to recover low-logloss XGB behavior."
            ),
            "updates": {
                "seed": 13135,
                "feature_set": "binfreq_te",
                "te_smooth": 9.0,
                "orig_te_policy": "combo_bins",
                "orig_te_smooth": 52.0,
                "class_weight_power": 0.93,
                "xgb_params": {
                    "learning_rate": 0.0165,
                    "n_estimators": 4600,
                    "early_stopping_rounds": 240,
                    "max_leaves": 104,
                    "min_child_weight": 13,
                    "gamma": 0.16,
                    "reg_alpha": 0.46,
                    "reg_lambda": 6.0,
                    "subsample": 0.82,
                    "colsample_bytree": 0.73,
                    "colsample_bylevel": 0.85,
                    "max_bin": 768,
                },
            },
        },
    }

    out: dict[int, dict[str, Any]] = {}
    for vid, spec in specs.items():
        cfg = deepcopy(old[spec["base"]])
        for key, value in spec["updates"].items():
            if key == "xgb_params":
                cfg["xgb_params"].update(value)
            else:
                cfg[key] = value
        cfg.setdefault("use_orig_rows", False)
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


def apply_logit_offsets(probs: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-15, 1.0))
    logits = logits + offsets.reshape(1, -1)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return (exp_logits / exp_logits.sum(axis=1, keepdims=True)).astype(np.float32)


def tune_offsets(y: np.ndarray, probs: np.ndarray, max_abs: float = 0.055) -> tuple[np.ndarray, float]:
    offsets = np.zeros(3, dtype=np.float32)
    best = metric(y, probs)
    for step in [0.030, 0.015, 0.0075, 0.003, 0.0015]:
        improved = True
        while improved:
            improved = False
            for cls in range(3):
                for sign in [1.0, -1.0]:
                    cand = offsets.copy()
                    cand[cls] = np.clip(cand[cls] + sign * step, -max_abs, max_abs)
                    cand -= cand.mean()
                    score = metric(y, apply_logit_offsets(probs, cand))
                    if score > best + 1e-12:
                        offsets = cand
                        best = score
                        improved = True
    return offsets.astype(np.float32), float(best)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--orig-path", type=Path, default=None)
    parser.add_argument("--variants", default="131,132,133,134,135")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--n-estimators-override", type=int, default=None)
    parser.add_argument("--early-stopping-override", type=int, default=None)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--verbose-eval", type=int, default=None)
    parser.add_argument("--accept-threshold", type=float, default=BEST_OLD_XGB_CV)
    parser.add_argument("--save-all", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-offsets", action="store_true")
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
    y = train[TARGET].map({"GALAXY": 0, "QSO": 1, "STAR": 2}).to_numpy()

    print(f"Root: {root}", flush=True)
    print(f"Data dir: {data_dir}", flush=True)
    print(f"Orig path: {orig_path}", flush=True)
    print(f"Variants={variant_ids} folds={args.folds}", flush=True)
    print(f"accept_threshold={args.accept_threshold:.6f} save_all={args.save_all}", flush=True)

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
        final_oof = oof
        final_test = test_pred
        final_cv = raw_cv
        if not args.no_offsets:
            offsets, offset_cv = tune_offsets(y, oof)
            if offset_cv > raw_cv:
                final_oof = apply_logit_offsets(oof, offsets)
                final_test = apply_logit_offsets(test_pred, offsets)
                final_cv = offset_cv
        final_ll = log_loss(y, np.clip(final_oof, 1e-15, 1.0 - 1e-15), labels=[0, 1, 2])
        accepted = final_cv >= args.accept_threshold or args.save_all
        print(
            f"xgb_{variant_id}: raw_cv={raw_cv:.6f} final_cv={final_cv:.6f} "
            f"raw_ll={raw_ll:.6f} final_ll={final_ll:.6f} "
            f"offsets={offsets.tolist()} accepted={accepted}",
            flush=True,
        )
        report_rows.append(
            {
                "name": f"xgb_{variant_id}",
                "raw_cv": raw_cv,
                "final_cv": final_cv,
                "raw_logloss": raw_ll,
                "final_logloss": final_ll,
                "offset_galaxy": float(offsets[0]),
                "offset_qso": float(offsets[1]),
                "offset_star": float(offsets[2]),
                "accepted": bool(accepted and not args.no_save),
                "description": cfg["description"],
            }
        )
        if accepted and not args.no_save:
            save_variant(root, data_dir, variant_id, final_oof, final_test, final_cv, final_ll)
        else:
            print(f"Not saved: xgb_{variant_id} did not beat threshold.", flush=True)
        del oof, test_pred, final_oof, final_test
        gc.collect()

    report_dir = root / "artifacts" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(report_dir / "xgb_elite_131_135_report.csv", index=False)
    print(f"Saved report: {report_dir / 'xgb_elite_131_135_report.csv'}", flush=True)


if __name__ == "__main__":
    main()
