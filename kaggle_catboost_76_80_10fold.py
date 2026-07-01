#!/usr/bin/env python
"""Train and save CatBoost 76-80 10-fold candidates for Playground Series S6E6.

This batch uses the same feature engineering as RealMLP 70-74:
  - original numeric and categorical columns
  - g/redshift and i/redshift ratios
  - five color differences
  - floored numeric categorical artifacts
  - delta quantile bins
  - two combo categorical features with fold target encoding

Every completed variant is saved for stacking.

Local outputs:
  artifacts/oof/oof_catboost_{76..80}.npy
  artifacts/test/test_pred_catboost_{76..80}.npy

Kaggle outputs:
  /kaggle/working/oof_catboost_{76..80}.npy
  /kaggle/working/test_pred_catboost_{76..80}.npy
"""

from __future__ import annotations

import argparse
import gc
import json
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def variant_configs() -> dict[int, dict[str, Any]]:
    base_params = {
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "task_type": "GPU",
        "devices": "0",
        "allow_writing_files": False,
        "od_type": "Iter",
        "verbose": 250,
        "random_seed": 42,
    }
    variants = {
        76: {
            "description": "CatBoost 76: balanced baseline, depth 8, moderate LR.",
            "seed": 8076,
            "params": {
                "iterations": 5000,
                "learning_rate": 0.045,
                "depth": 8,
                "l2_leaf_reg": 6.0,
                "random_strength": 0.65,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 0.45,
                "border_count": 254,
                "od_wait": 300,
            },
        },
        77: {
            "description": "CatBoost 77: deeper trees with stronger regularization.",
            "seed": 8077,
            "params": {
                "iterations": 6000,
                "learning_rate": 0.035,
                "depth": 9,
                "l2_leaf_reg": 9.0,
                "random_strength": 0.9,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 0.75,
                "border_count": 254,
                "od_wait": 350,
            },
        },
        78: {
            "description": "CatBoost 78: shallower high-iteration model for diversity.",
            "seed": 8078,
            "params": {
                "iterations": 7000,
                "learning_rate": 0.030,
                "depth": 7,
                "l2_leaf_reg": 4.5,
                "random_strength": 1.15,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 1.0,
                "border_count": 254,
                "od_wait": 400,
            },
        },
        79: {
            "description": "CatBoost 79: Bernoulli bootstrap, depth 8.",
            "seed": 8079,
            "params": {
                "iterations": 5500,
                "learning_rate": 0.040,
                "depth": 8,
                "l2_leaf_reg": 7.5,
                "random_strength": 0.75,
                "bootstrap_type": "Bernoulli",
                "subsample": 0.82,
                "border_count": 192,
                "od_wait": 320,
            },
        },
        80: {
            "description": "CatBoost 80: lower LR, depth 9, stronger smoothing.",
            "seed": 8080,
            "params": {
                "iterations": 7500,
                "learning_rate": 0.026,
                "depth": 9,
                "l2_leaf_reg": 12.0,
                "random_strength": 1.1,
                "bootstrap_type": "Bayesian",
                "bagging_temperature": 0.6,
                "border_count": 192,
                "od_wait": 450,
            },
        },
    }

    out: dict[int, dict[str, Any]] = {}
    for variant_id, spec in variants.items():
        params = deepcopy(base_params)
        params.update(spec["params"])
        params["random_seed"] = spec["seed"]
        out[variant_id] = {
            "name": f"catboost_{variant_id}",
            "description": spec["description"],
            "seed": spec["seed"],
            "params": params,
        }
    return out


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


def build_features(train: pd.DataFrame, test: pd.DataFrame):
    train = train.copy()
    test = test.copy()
    train[TARGET] = train[TARGET].map(CLASS_TO_INT)
    X = train.drop([ID, TARGET], axis=1)
    train_id = train[ID].copy()
    y = train[TARGET].copy()
    X_test = test.drop([ID], axis=1)
    test_id = test[ID].copy()

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    category_map: dict[str, Any] = {}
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
        df["_g_/_redshift"] = (df["g"] / (df["redshift"] + 1e-6)).astype("float32")
        df["_i_/_redshift"] = (df["i"] / (df["redshift"] + 1e-6)).astype("float32")
        for a, b in color_pairs:
            df[f"_{a}-{b}"] = (df[a] - df[b]).astype("float32")

        for col in cat_cols:
            if fit:
                codes, uniques = df[col].factorize()
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = df[col].map(code_map).fillna(-1).astype("int32")
            df[col] = np.asarray(codes, dtype=np.int32)

        for col in num_cols:
            cat_name = f"{col}_cat_"
            if fit:
                codes, uniques = np.floor(df[col]).factorize()
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = np.floor(df[col]).map(code_map).fillna(-1).astype("int32")
            df[cat_name] = np.asarray(codes, dtype=np.int32)

        bin_config = {"delta": [100, 500]}
        for col, bins_list in bin_config.items():
            for n_bins in bins_list:
                for strategy in ["quantile"]:
                    bin_name = f"{col}_{n_bins}_{strategy}_bin_"
                    if fit:
                        kb = KBinsDiscretizer(
                            n_bins=n_bins,
                            encode="ordinal",
                            strategy=strategy,
                            subsample=None,
                        )
                        binned = kb.fit_transform(df[[col]]).ravel().astype("int32")
                        category_map[bin_name] = kb
                    else:
                        kb = category_map[bin_name]
                        binned = kb.transform(df[[col]]).ravel().astype("int32")
                    df[bin_name] = binned.astype("int32")

        combo_names = []
        for cols in important_combos:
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
            df[combo_name] = np.asarray(codes, dtype=np.int32)

        new_cat_cols = [col for col in df.columns if col.endswith("_")]
        new_num_cols = [col for col in df.columns if col.startswith("_")]
        return df, new_cat_cols, new_num_cols, combo_names

    X, new_cat_cols, new_num_cols, combo_names = feature_engineering(X, fit=True)
    X_test, _, _, combo_names = feature_engineering(X_test, fit=False)
    cat_cols += new_cat_cols
    num_cols += new_num_cols
    cat_cols = sorted(cat_cols)
    X = X.reindex(sorted(X.columns), axis=1)
    X_test = X_test.reindex(sorted(X_test.columns), axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    print(f"X shape: {X.shape}  X_test shape: {X_test.shape}", flush=True)
    print(
        f"same_as=realmlp_70 cat_cols={len(cat_cols)} "
        f"num_cols={len(num_cols)} combo_names={combo_names}",
        flush=True,
    )
    return X, y, X_test, train_id, test_id, cat_cols, combo_names


def metric(y_true, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, np.argmax(probs, axis=1))


def class_weights_for(y: np.ndarray) -> list[float]:
    classes = np.arange(len(CLASS_NAMES))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return [float(w) for w in weights]


def apply_fold_target_encoding(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    X_tst: pd.DataFrame,
    combo_names: list[str],
    folds: int,
    seed: int,
):
    te_cols = [c for c in combo_names if c in X_tr.columns]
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


def make_pool(X: pd.DataFrame, y=None, cat_cols: list[str] | None = None) -> Pool:
    cat_cols = [c for c in (cat_cols or []) if c in X.columns]
    if y is None:
        return Pool(X, cat_features=cat_cols)
    return Pool(X, label=y, cat_features=cat_cols)


def run_variant(
    variant_id: int,
    spec: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    test_id: pd.Series,
    cat_cols: list[str],
    combo_names: list[str],
    folds: int,
    root: Path,
    no_save: bool = False,
) -> dict[str, Any]:
    name = spec["name"]
    seed = int(spec["seed"])
    seed_everything(seed)
    params = deepcopy(spec["params"])

    print("=" * 72, flush=True)
    print(f"Variant {variant_id}: {name}", flush=True)
    print(spec["description"], flush=True)
    print(f"Params: {json.dumps(params, sort_keys=True)}", flush=True)
    print("=" * 72, flush=True)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_preds = np.zeros((len(X), len(CLASS_NAMES)), dtype=np.float32)
    test_preds = np.zeros((len(X_test), len(CLASS_NAMES)), dtype=np.float32)
    fold_scores = []
    fold_loglosses = []
    start_time = time.time()

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr = X.iloc[tr_idx].copy()
        X_val = X.iloc[val_idx].copy()
        X_tst = X_test.copy()
        y_tr = y.iloc[tr_idx]
        y_val = y.iloc[val_idx]

        X_tr, X_val, X_tst, te_names = apply_fold_target_encoding(
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            X_tst=X_tst,
            combo_names=combo_names,
            folds=folds,
            seed=seed,
        )

        if fold == 1:
            print(
                f"len(FEATURES): {len(X_tr.columns)} "
                f"cat_cols={len(cat_cols)} te_cols={len(te_names)}",
                flush=True,
            )
        print(f"Fold {fold}/{folds}", flush=True)

        fold_params = deepcopy(params)
        fold_params["random_seed"] = seed + fold
        fold_params["class_weights"] = class_weights_for(np.asarray(y_tr))
        model = CatBoostClassifier(**fold_params)
        train_pool = make_pool(X_tr, y_tr, cat_cols=cat_cols)
        val_pool = make_pool(X_val, y_val, cat_cols=cat_cols)
        test_pool = make_pool(X_tst, cat_cols=cat_cols)
        model.fit(
            train_pool,
            eval_set=val_pool,
            use_best_model=True,
        )

        val_probs = model.predict_proba(val_pool).astype(np.float32)
        tst_probs = model.predict_proba(test_pool).astype(np.float32)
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

        del model, train_pool, val_pool, test_pool, X_tr, X_val, X_tst
        gc.collect()

    cv_score = metric(y, oof_preds)
    cv_logloss = log_loss(y, oof_preds, labels=np.arange(len(CLASS_NAMES)))
    elapsed = time.time() - start_time
    print(
        f"Overall OOF balanced_acc={cv_score:.6f} logloss={cv_logloss:.6f}",
        flush=True,
    )
    print(f"Elapsed seconds: {elapsed:.1f}", flush=True)

    meta = {
        "variant_id": variant_id,
        "name": name,
        "description": spec["description"],
        "cv_score": float(cv_score),
        "cv_logloss": float(cv_logloss),
        "fold_scores": fold_scores,
        "fold_loglosses": fold_loglosses,
        "folds": folds,
        "elapsed_seconds": float(elapsed),
        "params": params,
        "feature_engineering": "realmlp_70",
        "class_names": CLASS_NAMES,
    }
    if not no_save:
        save_outputs(root, name, oof_preds, test_preds, test_id, meta)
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
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root(),
        help="Output/project root. Local default is competition folder; Kaggle default is /kaggle/working.",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--variants", default="76,77,78,79,80", help="Comma list or 'all'.")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--task-type", choices=["GPU", "CPU"], default=None)
    parser.add_argument("--devices", default=None)
    parser.add_argument("--iterations-override", type=int, default=None)
    parser.add_argument("--verbose", type=int, default=None)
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
    print("CatBoost GPU requested by default; use --task-type CPU only for smoke tests.", flush=True)

    train, test = load_data(data_dir, sample_rows=args.sample_rows)
    X, y, X_test, train_id, test_id, cat_cols, combo_names = build_features(train, test)
    del train, test, train_id
    gc.collect()

    for variant_id in variant_ids:
        spec = deepcopy(available[variant_id])
        if args.task_type is not None:
            spec["params"]["task_type"] = args.task_type
        if args.devices is not None:
            spec["params"]["devices"] = args.devices
        if args.iterations_override is not None:
            spec["params"]["iterations"] = args.iterations_override
        if args.verbose is not None:
            spec["params"]["verbose"] = args.verbose

        run_variant(
            variant_id=variant_id,
            spec=spec,
            X=X,
            y=y,
            X_test=X_test,
            test_id=test_id,
            cat_cols=cat_cols,
            combo_names=combo_names,
            folds=args.folds,
            root=root,
            no_save=args.no_save,
        )
        gc.collect()


if __name__ == "__main__":
    main()
