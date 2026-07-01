#!/usr/bin/env python
"""Train 5 PyTorch multinomial logistic models with strong RealMLP-style FE.

Outputs:
  artifacts/oof/oof_torch_logreg_136.npy ... oof_torch_logreg_140.npy
  artifacts/test/test_pred_torch_logreg_136.npy ... test_pred_torch_logreg_140.npy
  submissions/submission_torch_logreg_136.csv ... submission_torch_logreg_140.csv

The feature engineering mirrors the strong RealMLP notebook family:
  - redshift ratios and color differences
  - floor-coded numeric categorical features
  - delta quantile bins
  - alpha/delta and u/z interaction categories
  - fold-safe target encoding

Each variant changes only linear-model inputs/regularization/training knobs.
"""

from __future__ import annotations

import argparse
import gc
import random
import time
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, QuantileTransformer, RobustScaler, StandardScaler, TargetEncoder
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

ID = "id"
TARGET = "class"
CLASS_TO_INT = {"GALAXY": 0, "QSO": 1, "STAR": 2}
INT_TO_CLASS = {v: k for k, v in CLASS_TO_INT.items()}
CLASS_NAMES = [INT_TO_CLASS[i] for i in range(3)]
EPS = 1e-7


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_root() -> Path:
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        return kaggle_working
    return Path(__file__).resolve().parents[1]


def default_data_dir(root: Path) -> Path:
    kaggle_data = Path("/kaggle/input/competitions/playground-series-s6e6")
    if kaggle_data.exists():
        return kaggle_data
    return root / "input"


def read_data(data_dir: Path, sample_rows: int | None = None):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    if sample_rows is not None:
        train = train.sample(n=min(sample_rows, len(train)), random_state=42).sort_values(ID)
        test = test.sample(n=min(max(sample_rows // 2, 1000), len(test)), random_state=42).sort_values(ID)
        print(f"Using sample rows: train={len(train)} test={len(test)}", flush=True)
    return train, test


def build_realmlp_features(train: pd.DataFrame, test: pd.DataFrame):
    train = train.copy()
    test = test.copy()
    train[TARGET] = train[TARGET].map(CLASS_TO_INT)
    X = train.drop([ID, TARGET], axis=1)
    y = train[TARGET].astype(int)
    train_id = train[ID].copy()
    X_test = test.drop([ID], axis=1)
    test_id = test[ID].copy()

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    category_map: dict[str, Any] = {}
    color_pairs = [("u", "g"), ("g", "r"), ("i", "z"), ("r", "z"), ("u", "z")]
    important_combos = sorted([("alpha_cat_", "delta_cat_"), ("u_cat_", "z_cat_")])

    def feature_engineering(df: pd.DataFrame, fit: bool = False):
        df = df.copy()
        df["_g_/_redshift"] = (df["g"] / (df["redshift"] + 1e-6)).astype("float32")
        df["_i_/_redshift"] = (df["i"] / (df["redshift"] + 1e-6)).astype("float32")
        df["_Distance_Modulus"] = (6.0 * np.log10(np.abs(df["redshift"]) + 1e-6)).astype("float32")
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

        for col, bins_list in {"delta": [100, 500]}.items():
            for n_bins in bins_list:
                bin_name = f"{col}_{n_bins}_quantile_bin_"
                if fit:
                    kb = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile", subsample=None)
                    binned = kb.fit_transform(df[[col]]).ravel().astype("int32")
                    category_map[bin_name] = kb
                else:
                    kb = category_map[bin_name]
                    binned = kb.transform(df[[col]]).ravel().astype("int32")
                df[bin_name] = binned
                df[bin_name] = df[bin_name].astype("category")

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
            df[combo_name] = codes
            df[combo_name] = df[combo_name].astype("category")

        new_cat_cols = [col for col in df.columns if col.endswith("_")]
        return df, new_cat_cols, combo_names

    X, new_cat_cols, combo_names = feature_engineering(X, fit=True)
    X_test, _, combo_names = feature_engineering(X_test, fit=False)
    cat_cols = sorted(list(dict.fromkeys(cat_cols + new_cat_cols)))
    X = X.reindex(sorted(X.columns), axis=1)
    X_test = X_test.reindex(sorted(X_test.columns), axis=1)
    print(f"X shape={X.shape} X_test shape={X_test.shape} cat_cols={len(cat_cols)} combo_names={combo_names}", flush=True)
    return X, y, X_test, train_id, test_id, cat_cols, combo_names


def clean_float_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.fillna(0.0).astype("float32")


def select_te_cols(cat_cols: list[str], combo_names: list[str], mode: str) -> list[str]:
    bin_cols = [c for c in cat_cols if "_quantile_bin_" in c]
    if mode == "combo":
        cols = list(combo_names)
    elif mode == "combo_bin":
        cols = list(combo_names) + bin_cols
    elif mode == "all_cat":
        cols = list(cat_cols)
    elif mode == "floor_cat":
        cols = [c for c in cat_cols if c.endswith("_cat_")]
    else:
        raise ValueError(f"Unknown te_mode={mode}")
    return [c for c in dict.fromkeys(cols) if c in cat_cols]


def categorical_codes(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = {}
    for col in cols:
        ser = df[col]
        if hasattr(ser, "cat"):
            out[f"{col}_code"] = ser.cat.codes.astype("float32")
        else:
            out[f"{col}_code"] = pd.Categorical(ser).codes.astype("float32")
    return pd.DataFrame(out, index=df.index)


def frequency_features(x_tr: pd.DataFrame, x: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = {}
    n = max(len(x_tr), 1)
    for col in cols:
        vc = x_tr[col].astype(str).value_counts(dropna=False)
        out[f"{col}_freq"] = x[col].astype(str).map(vc).fillna(0).astype("float32") / n
    return pd.DataFrame(out, index=x.index)


def make_design_matrices(
    x_tr: pd.DataFrame,
    y_tr: pd.Series,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    cat_cols: list[str],
    combo_names: list[str],
    spec: dict[str, Any],
    folds: int,
):
    num_cols = [c for c in x_tr.columns if c not in cat_cols]
    tr_parts = [clean_float_frame(x_tr[num_cols])]
    va_parts = [clean_float_frame(x_val[num_cols])]
    te_parts = [clean_float_frame(x_test[num_cols])]

    if spec["include_cat_codes"]:
        tr_parts.append(categorical_codes(x_tr, cat_cols))
        va_parts.append(categorical_codes(x_val, cat_cols))
        te_parts.append(categorical_codes(x_test, cat_cols))

    if spec["include_freq"]:
        tr_parts.append(frequency_features(x_tr, x_tr, cat_cols))
        va_parts.append(frequency_features(x_tr, x_val, cat_cols))
        te_parts.append(frequency_features(x_tr, x_test, cat_cols))

    te_cols = select_te_cols(cat_cols, combo_names, spec["te_mode"])
    if te_cols:
        encoder = TargetEncoder(cv=folds, smooth=spec["te_smooth"], shuffle=True, random_state=spec["seed"])
        tr_enc = encoder.fit_transform(x_tr[te_cols], y_tr)
        va_enc = encoder.transform(x_val[te_cols])
        ts_enc = encoder.transform(x_test[te_cols])
        te_names = [f"{col}_TE_{cls}" for col in te_cols for cls in range(3)]
        tr_parts.append(pd.DataFrame(tr_enc, columns=te_names, index=x_tr.index).astype("float32"))
        va_parts.append(pd.DataFrame(va_enc, columns=te_names, index=x_val.index).astype("float32"))
        te_parts.append(pd.DataFrame(ts_enc, columns=te_names, index=x_test.index).astype("float32"))

    X_tr = pd.concat(tr_parts, axis=1).to_numpy(dtype=np.float32)
    X_va = pd.concat(va_parts, axis=1).to_numpy(dtype=np.float32)
    X_ts = pd.concat(te_parts, axis=1).to_numpy(dtype=np.float32)

    if spec["scaler"] == "standard":
        scaler = StandardScaler()
    elif spec["scaler"] == "robust":
        scaler = RobustScaler(quantile_range=(10.0, 90.0))
    elif spec["scaler"] == "quantile":
        scaler = QuantileTransformer(
            n_quantiles=min(2000, len(X_tr)),
            output_distribution="normal",
            random_state=spec["seed"],
            subsample=None,
        )
    else:
        raise ValueError(f"Unknown scaler={spec['scaler']}")

    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_va = scaler.transform(X_va).astype(np.float32)
    X_ts = scaler.transform(X_ts).astype(np.float32)

    clip_value = spec.get("smooth_clip")
    if clip_value:
        X_tr = X_tr / np.sqrt(1.0 + (X_tr / clip_value) ** 2)
        X_va = X_va / np.sqrt(1.0 + (X_va / clip_value) ** 2)
        X_ts = X_ts / np.sqrt(1.0 + (X_ts / clip_value) ** 2)

    return X_tr.astype(np.float32), X_va.astype(np.float32), X_ts.astype(np.float32)


class TorchLogReg(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 3)

    def forward(self, x):
        return self.linear(x)


def fit_predict_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    spec: dict[str, Any],
    device: torch.device,
):
    model = TorchLogReg(X_tr.shape[1]).to(device)
    class_values = np.array([0, 1, 2])
    weights = compute_class_weight("balanced", classes=class_values, y=y_tr)
    weights = np.power(weights, spec["class_weight_power"]).astype(np.float32)
    weights[2] *= spec["star_boost"]

    X_tr_t = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    X_test_t = torch.as_tensor(X_test, dtype=torch.float32, device=device)
    class_weight_t = torch.as_tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weight_t, label_smoothing=spec["label_smoothing"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=spec["lr"],
        weight_decay=spec["weight_decay"],
        betas=spec["betas"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=spec["epochs"], eta_min=spec["lr"] * 0.05)

    best_score = -np.inf
    best_state = None
    wait = 0
    eval_every = spec["eval_every"]
    for epoch in range(spec["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(X_tr_t), y_tr_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), spec["grad_clip"])
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % eval_every == 0 or epoch == spec["epochs"] - 1:
            model.eval()
            with torch.no_grad():
                val_prob = torch.softmax(model(X_val_t), dim=1).detach().cpu().numpy()
            score = balanced_accuracy_score(y_val, val_prob.argmax(axis=1))
            if score > best_score + 1e-7:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += eval_every
                if wait >= spec["patience"]:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.softmax(model(X_val_t), dim=1).detach().cpu().numpy()
        test_prob = torch.softmax(model(X_test_t), dim=1).detach().cpu().numpy()

    del model, optimizer, scheduler, X_tr_t, y_tr_t, X_val_t, X_test_t, class_weight_t
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clip_probs(val_prob), clip_probs(test_prob), float(best_score)


def clip_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)
    p = np.clip(p, EPS, 1.0 - EPS)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def metric(y_true: np.ndarray | pd.Series, probs: np.ndarray) -> float:
    return balanced_accuracy_score(np.asarray(y_true), probs.argmax(axis=1))


def variant_configs() -> dict[int, dict[str, Any]]:
    base = {
        "folds": 5,
        "epochs": 900,
        "eval_every": 25,
        "patience": 175,
        "grad_clip": 5.0,
        "betas": (0.9, 0.98),
        "include_cat_codes": True,
        "include_freq": True,
        "smooth_clip": 5.0,
        "star_boost": 1.0,
    }
    specs = {
        136: {
            **base,
            "name": "torch_logreg_136",
            "seed": 13642,
            "description": "Combo TE + frequency/codes, standard scaling, mild regularization.",
            "te_mode": "combo",
            "te_smooth": "auto",
            "scaler": "standard",
            "lr": 0.035,
            "weight_decay": 2.0e-4,
            "label_smoothing": 0.010,
            "class_weight_power": 1.00,
        },
        137: {
            **base,
            "name": "torch_logreg_137",
            "seed": 13742,
            "description": "All categorical TE, robust scaling, stronger regularization.",
            "te_mode": "all_cat",
            "te_smooth": 18.0,
            "scaler": "robust",
            "lr": 0.025,
            "weight_decay": 6.0e-4,
            "label_smoothing": 0.020,
            "class_weight_power": 0.95,
            "smooth_clip": 4.0,
        },
        138: {
            **base,
            "name": "torch_logreg_138",
            "seed": 13842,
            "description": "Combo+delta-bin TE with quantile-normalized linear input.",
            "te_mode": "combo_bin",
            "te_smooth": 8.0,
            "scaler": "quantile",
            "lr": 0.020,
            "weight_decay": 1.2e-4,
            "label_smoothing": 0.015,
            "class_weight_power": 1.03,
            "star_boost": 1.015,
        },
        139: {
            **base,
            "name": "torch_logreg_139",
            "seed": 13942,
            "description": "Floor-category TE, high shrinkage, lower class-weight pressure.",
            "te_mode": "floor_cat",
            "te_smooth": 32.0,
            "scaler": "standard",
            "lr": 0.030,
            "weight_decay": 1.0e-3,
            "label_smoothing": 0.030,
            "class_weight_power": 0.88,
            "smooth_clip": 3.5,
        },
        140: {
            **base,
            "name": "torch_logreg_140",
            "seed": 14042,
            "description": "All categorical TE, long cosine fit, STAR-leaning balanced accuracy variant.",
            "te_mode": "all_cat",
            "te_smooth": 7.0,
            "scaler": "standard",
            "lr": 0.018,
            "weight_decay": 8.0e-5,
            "label_smoothing": 0.005,
            "class_weight_power": 1.08,
            "star_boost": 1.025,
            "epochs": 1100,
            "patience": 225,
        },
    }
    return specs


def save_outputs(root: Path, name: str, oof: np.ndarray, test_pred: np.ndarray, test_id: pd.Series) -> None:
    oof_dir = root / "artifacts" / "oof"
    test_dir = root / "artifacts" / "test"
    sub_dir = root / "submissions"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"oof_{name}.npy", oof.astype(np.float32))
    np.save(test_dir / f"test_pred_{name}.npy", test_pred.astype(np.float32))
    sub = pd.DataFrame({ID: test_id, TARGET: [INT_TO_CLASS[i] for i in test_pred.argmax(axis=1)]})
    sub.to_csv(sub_dir / f"submission_{name}.csv", index=False)
    print(f"Saved {oof_dir / f'oof_{name}.npy'}", flush=True)
    print(f"Saved {test_dir / f'test_pred_{name}.npy'}", flush=True)
    print(f"Saved {sub_dir / f'submission_{name}.csv'}", flush=True)
    if root == Path("/kaggle/working"):
        np.save(root / f"oof_{name}.npy", oof.astype(np.float32))
        np.save(root / f"test_pred_{name}.npy", test_pred.astype(np.float32))
        sub.to_csv(root / f"submission_{name}.csv", index=False)


def parse_variants(raw: str, available: dict[int, dict[str, Any]]) -> list[int]:
    if raw == "all":
        return sorted(available)
    out = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        variant_id = int(token)
        if variant_id not in available:
            raise ValueError(f"Unknown variant {variant_id}; available={sorted(available)}")
        out.append(variant_id)
    return out


def run_variant(
    spec: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    test_id: pd.Series,
    cat_cols: list[str],
    combo_names: list[str],
    root: Path,
    device: torch.device,
    no_save: bool,
):
    seed_everything(spec["seed"])
    name = spec["name"]
    folds = int(spec["folds"])
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=spec["seed"])
    oof = np.zeros((len(X), 3), dtype=np.float32)
    test_pred = np.zeros((len(X_test), 3), dtype=np.float32)
    fold_scores = []
    print("\n" + "=" * 72, flush=True)
    print(f"{name}: {spec['description']}", flush=True)
    print(
        f"te_mode={spec['te_mode']} scaler={spec['scaler']} lr={spec['lr']} "
        f"wd={spec['weight_decay']} ls={spec['label_smoothing']}",
        flush=True,
    )
    print("=" * 72, flush=True)
    start_time = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        x_tr = X.iloc[tr_idx].copy()
        x_va = X.iloc[va_idx].copy()
        x_ts = X_test.copy()
        y_tr = y.iloc[tr_idx].to_numpy(dtype=np.int64)
        y_va = y.iloc[va_idx].to_numpy(dtype=np.int64)
        X_tr, X_va, X_ts = make_design_matrices(
            x_tr, y.iloc[tr_idx], x_va, x_ts, cat_cols, combo_names, spec, folds
        )
        if fold == 1:
            print(f"Linear features: {X_tr.shape[1]}", flush=True)
        val_prob, tst_prob, best_epoch_score = fit_predict_fold(X_tr, y_tr, X_va, y_va, X_ts, spec, device)
        oof[va_idx] = val_prob
        test_pred += tst_prob / folds
        score = metric(y_va, val_prob)
        fold_scores.append(score)
        print(f"Fold {fold}/{folds} BAC={score:.6f} best_epoch_BAC={best_epoch_score:.6f}", flush=True)
        del x_tr, x_va, x_ts, X_tr, X_va, X_ts, val_prob, tst_prob
        gc.collect()
    cv = metric(y, oof)
    print(f"{name} OOF BAC={cv:.6f} folds={[round(float(s), 6) for s in fold_scores]}", flush=True)
    print(f"Elapsed minutes: {(time.time() - start_time) / 60:.1f}", flush=True)
    if not no_save:
        save_outputs(root, name, clip_probs(oof), clip_probs(test_pred), test_id)
    return {"name": name, "cv": cv, "fold_scores": fold_scores}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--variants", default="136,137,138,139,140", help="Comma list or all.")
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--device", default=None, choices=[None, "cuda", "cpu"])
    parser.add_argument("--epochs-override", type=int, default=None)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"Ignoring notebook/runtime args: {unknown}", flush=True)
    return args


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    data_dir = args.data_dir.resolve() if args.data_dir else default_data_dir(root).resolve()
    specs = variant_configs()
    variant_ids = parse_variants(args.variants, specs)
    if args.epochs_override is not None:
        for spec in specs.values():
            spec["epochs"] = args.epochs_override

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version: {torch.__version__}", flush=True)
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    train, test = read_data(data_dir, args.sample_rows)
    X, y, X_test, train_id, test_id, cat_cols, combo_names = build_realmlp_features(train, test)
    del train, test, train_id
    gc.collect()

    rows = []
    for variant_id in variant_ids:
        spec = deepcopy(specs[variant_id])
        rows.append(run_variant(spec, X, y, X_test, test_id, cat_cols, combo_names, root, device, args.no_save))
    print("\nSummary", flush=True)
    print(pd.DataFrame(rows).sort_values("cv", ascending=False).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
