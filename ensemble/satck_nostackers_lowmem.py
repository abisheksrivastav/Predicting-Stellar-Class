#!/usr/bin/env python
"""Memory-bounded no-stacker satck variant for Playground Series S6E6.

This is adapted from the pasted S6E5 binary stacker, but corrected for the
S6E6 3-class target:
  GALAXY, QSO, STAR

It reads local OOF/test .npy prediction pairs, builds L1 stackers, then trains
L2 logistic-regression stackers over base + L1 predictions. It saves only if
the best satck result improves the current accepted OOF CV.
"""

from __future__ import annotations

import argparse
import builtins
import gc
import json
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

HAS_XGB = True
HAS_LGBM = True
HAS_CAT = True
HAS_TORCH = True

try:
    from xgboost import XGBClassifier
except Exception as exc:
    HAS_XGB = False
    print("XGBoost unavailable:", repr(exc), flush=True)

try:
    _orig_import = builtins.__import__

    def _block_dask_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (
            name == "dask"
            or name.startswith("dask.")
            or name == "distributed"
            or name.startswith("distributed.")
        ):
            raise ImportError("Dask disabled for LightGBM import in satck.py")
        return _orig_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _block_dask_import
    try:
        from lightgbm import LGBMClassifier
    finally:
        builtins.__import__ = _orig_import
except Exception as exc:
    HAS_LGBM = False
    print("LightGBM unavailable:", repr(exc), flush=True)

try:
    from catboost import CatBoostClassifier
except Exception as exc:
    HAS_CAT = False
    print("CatBoost unavailable:", repr(exc), flush=True)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception as exc:
    HAS_TORCH = False
    print("PyTorch unavailable:", repr(exc), flush=True)


ID = "id"
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
INT_TO_CLASS = {i: c for c, i in CLASS_TO_INT.items()}
EPS = 1e-6


class CFG:
    SEED = 42
    RUN_NAME = "satck_nostackers_lowmem"
    L1_FOLDS = 5
    L2_FOLDS = 5
    TOP_L2_BLEND = 5
    USE_XGB_CUDA = True
    USE_CATBOOST_GPU = True
    USE_TORCH_CUDA = True
    USE_TORCH_MLP = True
    USE_TORCH_L2 = False
    USE_LGBM_GPU = False
    USE_LGBM_L1 = True
    FAST_LOCAL = False
    INCLUDE_LOW_CV = True
    INCLUDE_STACKERS = False
    EXCLUDE_NAME_PREFIXES = ("satck",)
    EXCLUDE_NAME_TOKENS = ("Zone.Identifier",)
    TORCH_L2_EPOCHS = 220
    TORCH_L2_LR = 0.035
    TORCH_L2_PATIENCE = 35
    L2_C_OPTIONS = [0.003, 0.005, 0.008, 0.010, 0.015, 0.020]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def clip_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)
    p = np.clip(p, EPS, 1.0 - EPS)
    row_sum = p.sum(axis=1, keepdims=True)
    p = p / np.where(row_sum <= 0, 1.0, row_sum)
    return p.astype(np.float32)


def logit_np(p: np.ndarray) -> np.ndarray:
    p = clip_probs(p)
    return np.log(p / (1.0 - p)).astype(np.float32)


def multiclass_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, probs.argmax(axis=1))


def excluded_model_name(name: str) -> bool:
    return (
        any(name.startswith(prefix) for prefix in CFG.EXCLUDE_NAME_PREFIXES)
        or any(token in name for token in CFG.EXCLUDE_NAME_TOKENS)
    )


def is_stacker_name(name: str) -> bool:
    name_l = name.lower()
    prefixes = (
        "satck",
        "stack",
        "lr_stacker",
        "gpu_lr_stacker",
        "torch_lr_all",
        "ensemble_balacc",
        "balacc_ensemble",
        "blend",
        "tabpfn_all",
        "tabfn_all",
        "tabpfn3_stacker",
    )
    return name_l.startswith(prefixes) or "stacker" in name_l


def is_tabpfn_stacker_name(name: str) -> bool:
    name_l = name.lower()
    return "tabpfn" in name_l or "tabfn" in name_l


def base_from_oof(path: Path) -> str:
    if path.name.startswith("oof_"):
        return path.stem[len("oof_") :]
    if path.name.startswith("xgb_"):
        return path.stem
    raise ValueError(f"Unsupported OOF file name: {path}")


def find_test_pred(test_dir: Path, name: str) -> Path | None:
    candidates = [
        test_dir / f"test_pred_{name}.npy",
        test_dir / f"test_{name}.npy",
        test_dir / f"pred_{name}.npy",
    ]
    if name.startswith("xgb_"):
        suffix = name[len("xgb_") :]
        candidates.extend(
            [
                test_dir / f"test_pred_{suffix}.npy",
                test_dir / f"test_{suffix}.npy",
                test_dir / f"pred_{suffix}.npy",
            ]
        )
    for path in candidates:
        if path.exists():
            return path
    return None


def discover_model_pairs(
    root: Path,
    include_low_cv: bool,
    include_stackers: bool,
    include_tabpfn_stackers: bool,
    exclude_name_tokens: tuple[str, ...] = (),
):
    search_dirs = [(root / "artifacts" / "oof", root / "artifacts" / "test", "accepted")]
    if include_low_cv:
        search_dirs.append(
            (
                root / "artifacts" / "low_cv" / "oof",
                root / "artifacts" / "low_cv" / "test",
                "low_cv",
            )
        )
    if include_stackers or include_tabpfn_stackers:
        search_dirs.append(
            (
                root / "artifacts" / "stackers" / "oof",
                root / "artifacts" / "stackers" / "test",
                "stackers",
            )
        )
        if include_low_cv:
            search_dirs.append(
                (
                    root / "artifacts" / "stackers" / "low_cv" / "oof",
                    root / "artifacts" / "stackers" / "low_cv" / "test",
                    "stackers_low_cv",
                )
            )

    pairs = []
    seen = set()
    for oof_dir, test_dir, source in search_dirs:
        oof_paths = sorted(oof_dir.glob("oof_*.npy")) + sorted(oof_dir.glob("xgb_*.npy"))
        for oof_path in oof_paths:
            try:
                name = base_from_oof(oof_path)
            except ValueError:
                continue
            name_l = name.lower()
            if any(token in name_l for token in exclude_name_tokens):
                continue
            allow_tabpfn_stacker = (
                source.startswith("stackers")
                and include_tabpfn_stackers
                and is_tabpfn_stacker_name(name)
            )
            if not include_stackers and is_stacker_name(name) and not allow_tabpfn_stacker:
                continue
            if source.startswith("stackers") and include_tabpfn_stackers and not include_stackers:
                if not is_tabpfn_stacker_name(name):
                    continue
            if excluded_model_name(name):
                continue
            test_path = find_test_pred(test_dir, name)
            if test_path is None:
                print(f"Skip missing test pair: {name}", flush=True)
                continue
            key = (name, str(oof_path), str(test_path))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((name, oof_path, test_path, source))
    return pairs


def load_preds(path: Path, expected_rows: int) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr.mean(axis=0)
    if arr.shape != (expected_rows, len(CLASSES)):
        raise ValueError(f"{path}: shape {arr.shape}, expected {(expected_rows, len(CLASSES))}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: contains non-finite values")
    return clip_probs(arr)


def load_model_tensor(
    root: Path,
    y: np.ndarray,
    n_test: int,
    include_low_cv: bool,
    include_stackers: bool,
    include_tabpfn_stackers: bool,
    exclude_name_tokens: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    pairs = discover_model_pairs(
        root,
        include_low_cv,
        include_stackers,
        include_tabpfn_stackers,
        exclude_name_tokens=exclude_name_tokens,
    )
    oofs, tests, used, rows = [], [], [], []
    for name, oof_path, test_path, source in pairs:
        oof = load_preds(oof_path, len(y))
        tst = load_preds(test_path, n_test)
        oofs.append(oof)
        tests.append(tst)
        used.append(name)
        rows.append(
            {
                "name": name,
                "source": source,
                "cv": multiclass_score(y, oof),
                "logloss": log_loss(y, oof, labels=[0, 1, 2]),
                "oof_path": str(oof_path),
                "test_path": str(test_path),
            }
        )
    if len(used) < 3:
        raise RuntimeError("Need at least 3 prediction sources for stacking")
    summary = pd.DataFrame(rows).sort_values("cv", ascending=False).reset_index(drop=True)
    return (
        np.stack(oofs, axis=1).astype(np.float32),
        np.stack(tests, axis=1).astype(np.float32),
        used,
        summary,
    )


def build_meta_features(pred3d: np.ndarray, mode: str = "full") -> np.ndarray:
    pred = clip_probs(pred3d.reshape(-1, pred3d.shape[-1])).reshape(pred3d.shape)
    n, m, c = pred.shape
    flat = pred.reshape(n, m * c)
    lg = logit_np(flat)

    class_mean = pred.mean(axis=1)
    class_std = pred.std(axis=1)
    class_min = pred.min(axis=1)
    class_max = pred.max(axis=1)
    class_range = class_max - class_min
    vote = np.zeros((n, c), dtype=np.float32)
    winners = pred.argmax(axis=2)
    for cls in range(c):
        vote[:, cls] = (winners == cls).mean(axis=1)

    conf = pred.max(axis=2)
    sorted_pred = np.sort(pred, axis=2)
    gap = sorted_pred[:, :, -1] - sorted_pred[:, :, -2]
    entropy = -(pred * np.log(np.clip(pred, EPS, 1.0))).sum(axis=2)

    agg = np.concatenate(
        [
            class_mean,
            class_std,
            class_min,
            class_max,
            class_range,
            vote,
            conf.mean(axis=1, keepdims=True),
            conf.std(axis=1, keepdims=True),
            conf.min(axis=1, keepdims=True),
            conf.max(axis=1, keepdims=True),
            gap.mean(axis=1, keepdims=True),
            gap.std(axis=1, keepdims=True),
            entropy.mean(axis=1, keepdims=True),
            entropy.std(axis=1, keepdims=True),
        ],
        axis=1,
    )

    if mode == "linear":
        return np.concatenate([lg, agg], axis=1).astype(np.float32)
    return np.concatenate([flat, lg, agg], axis=1).astype(np.float32)


def clear_memory() -> None:
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def sample_weights(y: np.ndarray) -> np.ndarray:
    return compute_sample_weight(class_weight="balanced", y=y).astype(np.float32)


def fit_predict_xgb(X_tr, y_tr, X_val, X_tst, params, seed):
    params = dict(params)
    params["random_state"] = seed
    if CFG.USE_XGB_CUDA and HAS_TORCH and torch.cuda.is_available():
        params["device"] = "cuda"
        params["tree_method"] = "hist"
    else:
        params["tree_method"] = "hist"
        params.pop("device", None)
    model = XGBClassifier(**params)
    model.fit(X_tr, y_tr, sample_weight=sample_weights(y_tr))
    val = model.predict_proba(X_val).astype(np.float32)
    tst = model.predict_proba(X_tst).astype(np.float32)
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


def fit_predict_lgbm(X_tr, y_tr, X_val, X_tst, params, seed):
    params = dict(params)
    params["random_state"] = seed
    if CFG.USE_LGBM_GPU:
        params["device_type"] = "gpu"
    else:
        params.pop("device_type", None)
        params.pop("device", None)
    model = LGBMClassifier(**params)
    model.fit(X_tr, y_tr, sample_weight=sample_weights(y_tr))
    val = model.predict_proba(X_val).astype(np.float32)
    tst = model.predict_proba(X_tst).astype(np.float32)
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


def fit_predict_cat(X_tr, y_tr, X_val, X_tst, params, seed):
    params = dict(params)
    params["random_seed"] = seed
    if CFG.USE_CATBOOST_GPU and HAS_TORCH and torch.cuda.is_available():
        params["task_type"] = "GPU"
        params["devices"] = "0"
    else:
        params["task_type"] = "CPU"
        params.pop("devices", None)
    model = CatBoostClassifier(**params)
    model.fit(X_tr, y_tr, sample_weight=sample_weights(y_tr))
    val = model.predict_proba(X_val).astype(np.float32)
    tst = model.predict_proba(X_tst).astype(np.float32)
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


if HAS_TORCH:

    class TorchMLP(nn.Module):
        def __init__(self, in_dim, out_dim=3, hidden=(96, 48), dropout=0.06):
            super().__init__()
            layers = []
            prev = in_dim
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, out_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)


def fit_predict_mlp(X_tr, y_tr, X_val, X_tst, params, seed):
    if not HAS_TORCH:
        raise RuntimeError("Torch unavailable")
    use_cuda = CFG.USE_TORCH_CUDA and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_tst = scaler.transform(X_tst).astype(np.float32)

    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_idx, es_idx = next(inner.split(X_tr, y_tr))
    X_fit, y_fit = X_tr[fit_idx], y_tr[fit_idx]
    X_es, y_es = X_tr[es_idx], y_tr[es_idx]

    torch.manual_seed(seed)
    model = TorchMLP(
        X_tr.shape[1],
        out_dim=len(CLASSES),
        hidden=params.get("hidden", (96, 48)),
        dropout=params.get("dropout", 0.06),
    ).to(device)
    weights = compute_sample_weight(class_weight="balanced", y=y_fit).astype(np.float32)
    ds = TensorDataset(
        torch.tensor(X_fit, dtype=torch.float32),
        torch.tensor(y_fit, dtype=torch.long),
        torch.tensor(weights, dtype=torch.float32),
    )
    loader = DataLoader(
        ds,
        batch_size=params.get("batch_size", 8192),
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    X_es_t = torch.tensor(X_es, dtype=torch.float32, device=device)
    y_es_t = torch.tensor(y_es, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=params.get("lr", 1e-3),
        weight_decay=params.get("weight_decay", 1e-3),
    )
    crit = nn.CrossEntropyLoss(reduction="none")
    best_loss, best_state, wait = 1e9, None, 0
    max_epochs = 40 if CFG.FAST_LOCAL else params.get("max_epochs", 100)
    patience = 8 if CFG.FAST_LOCAL else params.get("patience", 14)
    for _ in range(max_epochs):
        model.train()
        for xb, yb, wb in loader:
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            wb = wb.to(device, non_blocking=use_cuda)
            opt.zero_grad(set_to_none=True)
            loss = (crit(model(xb), yb) * wb).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            es_loss = crit(model(X_es_t), y_es_t).mean().item()
        if es_loss < best_loss - 1e-6:
            best_loss = es_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val = torch.softmax(model(torch.tensor(X_val, dtype=torch.float32, device=device)), dim=1).cpu().numpy()
        tst = torch.softmax(model(torch.tensor(X_tst, dtype=torch.float32, device=device)), dim=1).cpu().numpy()
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


def l1_configs() -> list[dict[str, Any]]:
    configs = []
    if HAS_XGB:
        configs += [
            {
                "name": "l1_xgb_d2",
                "kind": "xgb",
                "family": "tree",
                "params": {
                    "n_estimators": 500,
                    "learning_rate": 0.025,
                    "max_depth": 2,
                    "min_child_weight": 8,
                    "subsample": 0.90,
                    "colsample_bytree": 0.90,
                    "reg_alpha": 0.20,
                    "reg_lambda": 8.0,
                    "objective": "multi:softprob",
                    "num_class": 3,
                    "eval_metric": "mlogloss",
                    "n_jobs": 1,
                },
            },
            {
                "name": "l1_xgb_d3",
                "kind": "xgb",
                "family": "tree",
                "params": {
                    "n_estimators": 420,
                    "learning_rate": 0.020,
                    "max_depth": 3,
                    "min_child_weight": 12,
                    "subsample": 0.86,
                    "colsample_bytree": 0.86,
                    "reg_alpha": 0.30,
                    "reg_lambda": 12.0,
                    "objective": "multi:softprob",
                    "num_class": 3,
                    "eval_metric": "mlogloss",
                    "n_jobs": 1,
                },
            },
        ]
    if HAS_LGBM and CFG.USE_LGBM_L1:
        configs += [
            {
                "name": "l1_lgbm_leaf7",
                "kind": "lgbm",
                "family": "tree",
                "params": {
                    "n_estimators": 520,
                    "learning_rate": 0.030,
                    "num_leaves": 7,
                    "max_depth": 3,
                    "min_child_samples": 100,
                    "subsample": 0.90,
                    "colsample_bytree": 0.90,
                    "reg_alpha": 0.10,
                    "reg_lambda": 7.0,
                    "objective": "multiclass",
                    "num_class": 3,
                    "verbose": -1,
                    "n_jobs": 2,
                },
            },
            {
                "name": "l1_lgbm_leaf15",
                "kind": "lgbm",
                "family": "tree",
                "params": {
                    "n_estimators": 420,
                    "learning_rate": 0.025,
                    "num_leaves": 15,
                    "max_depth": 4,
                    "min_child_samples": 140,
                    "subsample": 0.86,
                    "colsample_bytree": 0.86,
                    "reg_alpha": 0.25,
                    "reg_lambda": 10.0,
                    "objective": "multiclass",
                    "num_class": 3,
                    "verbose": -1,
                    "n_jobs": 2,
                },
            },
        ]
    if HAS_CAT:
        configs += [
            {
                "name": "l1_cat_d2",
                "kind": "cat",
                "family": "tree",
                "params": {
                    "iterations": 500,
                    "learning_rate": 0.035,
                    "depth": 2,
                    "l2_leaf_reg": 8.0,
                    "loss_function": "MultiClass",
                    "eval_metric": "MultiClass",
                    "verbose": False,
                    "allow_writing_files": False,
                },
            },
            {
                "name": "l1_cat_d3",
                "kind": "cat",
                "family": "tree",
                "params": {
                    "iterations": 420,
                    "learning_rate": 0.028,
                    "depth": 3,
                    "l2_leaf_reg": 10.0,
                    "loss_function": "MultiClass",
                    "eval_metric": "MultiClass",
                    "verbose": False,
                    "allow_writing_files": False,
                },
            },
        ]
    if HAS_TORCH and CFG.USE_TORCH_MLP:
        configs += [
            {
                "name": "l1_mlp_64x32",
                "kind": "mlp",
                "family": "linear",
                "params": {
                    "hidden": (64, 32),
                    "dropout": 0.06,
                    "lr": 0.0010,
                    "weight_decay": 0.0015,
                    "batch_size": 8192,
                    "max_epochs": 80,
                    "patience": 12,
                },
            }
        ]
    return configs


def fit_predict_l1(cfg, X_tr, y_tr, X_val, X_tst, seed):
    if cfg["kind"] == "xgb":
        return fit_predict_xgb(X_tr, y_tr, X_val, X_tst, cfg["params"], seed)
    if cfg["kind"] == "lgbm":
        return fit_predict_lgbm(X_tr, y_tr, X_val, X_tst, cfg["params"], seed)
    if cfg["kind"] == "cat":
        return fit_predict_cat(X_tr, y_tr, X_val, X_tst, cfg["params"], seed)
    if cfg["kind"] == "mlp":
        return fit_predict_mlp(X_tr, y_tr, X_val, X_tst, cfg["params"], seed)
    raise ValueError(cfg["kind"])


def train_l1_models(
    X_tree,
    T_tree,
    X_linear,
    T_linear,
    y,
    n_test,
    configs_override=None,
):
    configs = l1_configs() if configs_override is None else configs_override
    print("L1 configs:", [c["name"] for c in configs], flush=True)
    l1_oof, l1_test, rows = {}, {}, []
    skf = StratifiedKFold(n_splits=CFG.L1_FOLDS, shuffle=True, random_state=CFG.SEED)
    for cfg_i, cfg in enumerate(configs):
        name = cfg["name"]
        X_stack = X_tree if cfg["family"] == "tree" else X_linear
        T_stack = T_tree if cfg["family"] == "tree" else T_linear
        oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        tst = np.zeros((n_test, len(CLASSES)), dtype=np.float32)
        failed = False
        print("\n" + "=" * 72, flush=True)
        print("L1", name, flush=True)
        print("=" * 72, flush=True)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_stack, y), start=1):
            seed_index = int(cfg.get("_seed_index", cfg_i))
            seed = CFG.SEED + seed_index * 1000 + fold
            try:
                val_pred, test_pred = fit_predict_l1(
                    cfg,
                    X_stack[tr_idx],
                    y[tr_idx],
                    X_stack[va_idx],
                    T_stack,
                    seed,
                )
            except Exception as exc:
                print("FAILED", name, "fold", fold, repr(exc), flush=True)
                failed = True
                break
            oof[va_idx] = val_pred
            tst += test_pred / CFG.L1_FOLDS
            fold_score = multiclass_score(y[va_idx], val_pred)
            print(f"Fold {fold} BAC: {fold_score:.6f}", flush=True)
        if failed:
            continue
        score = multiclass_score(y, oof)
        ll = log_loss(y, oof, labels=[0, 1, 2])
        print(f"{name} OOF BAC: {score:.6f}", flush=True)
        l1_oof[name] = oof
        l1_test[name] = tst
        rows.append({"name": name, "kind": cfg["kind"], "family": cfg["family"], "cv": score, "logloss": ll})
    if not l1_oof:
        raise RuntimeError("No L1 models completed")
    return l1_oof, l1_test, pd.DataFrame(rows).sort_values("cv", ascending=False)


def fit_predict_logreg_l2(X_tr, y_tr, X_val, X_tst, c_value):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_tst_s = scaler.transform(X_tst)
    model = LogisticRegression(
        C=c_value,
        penalty="l2",
        solver="lbfgs",
        max_iter=5000,
        random_state=CFG.SEED,
        class_weight="balanced",
    )
    model.fit(X_tr_s, y_tr)
    val = model.predict_proba(X_val_s).astype(np.float32)
    tst = model.predict_proba(X_tst_s).astype(np.float32)
    del model, scaler, X_tr_s, X_val_s, X_tst_s
    clear_memory()
    return val, tst


def fit_predict_torch_l2(X_tr, y_tr, X_val, y_val, X_tst, c_value):
    if not HAS_TORCH or not torch.cuda.is_available():
        return fit_predict_logreg_l2(X_tr, y_tr, X_val, X_tst, c_value)

    device = torch.device("cuda")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_tst = scaler.transform(X_tst).astype(np.float32)

    model = nn.Linear(X_tr.shape[1], len(CLASSES)).to(device)
    weight_decay = 1.0 / max(c_value * len(y_tr), 1.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.weight, "weight_decay": weight_decay},
            {"params": model.bias, "weight_decay": 0.0},
        ],
        lr=CFG.TORCH_L2_LR,
    )
    criterion = nn.CrossEntropyLoss(reduction="none")

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    sw_t = torch.tensor(sample_weights(y_tr), dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)
    X_tst_t = torch.tensor(X_tst, dtype=torch.float32, device=device)

    best_state = None
    best_val_loss = float("inf")
    wait = 0
    eval_every = 10
    for epoch in range(CFG.TORCH_L2_EPOCHS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = (criterion(model(X_tr_t), y_tr_t) * sw_t).mean()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % eval_every == 0 or epoch == CFG.TORCH_L2_EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X_val_t), y_val_t).mean().item()
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= CFG.TORCH_L2_PATIENCE:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val = torch.softmax(model(X_val_t), dim=1).cpu().numpy()
        tst = torch.softmax(model(X_tst_t), dim=1).cpu().numpy()

    del model, optimizer, X_tr_t, y_tr_t, sw_t, X_val_t, y_val_t, X_tst_t
    clear_memory()
    return clip_probs(val), clip_probs(tst)


def train_l2_models(X_l2, T_l2, y, n_test):
    if CFG.L2_C_OPTIONS is not None:
        c_options = CFG.L2_C_OPTIONS
    elif CFG.FAST_LOCAL:
        c_options = [0.005, 0.010, 0.030, 0.080, 0.200]
    else:
        c_options = [0.003, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030, 0.050, 0.080, 0.100, 0.150, 0.200, 0.300, 0.500, 0.800, 1.000]
    print("L2 C grid:", c_options, flush=True)
    l2_oof, l2_test, rows = {}, {}, []
    skf = StratifiedKFold(n_splits=CFG.L2_FOLDS, shuffle=True, random_state=CFG.SEED)
    for c_value in c_options:
        name = f"l2_logreg_C{str(c_value).replace('.', 'p')}"
        oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        tst = np.zeros((n_test, len(CLASSES)), dtype=np.float32)
        print("\n" + "=" * 72, flush=True)
        print("L2", name, flush=True)
        print("=" * 72, flush=True)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_l2, y), start=1):
            if CFG.USE_TORCH_L2:
                val_pred, test_pred = fit_predict_torch_l2(
                    X_l2[tr_idx],
                    y[tr_idx],
                    X_l2[va_idx],
                    y[va_idx],
                    T_l2,
                    c_value,
                )
            else:
                val_pred, test_pred = fit_predict_logreg_l2(
                    X_l2[tr_idx],
                    y[tr_idx],
                    X_l2[va_idx],
                    T_l2,
                    c_value,
                )
            oof[va_idx] = clip_probs(val_pred)
            tst += clip_probs(test_pred) / CFG.L2_FOLDS
            print(f"Fold {fold} BAC: {multiclass_score(y[va_idx], oof[va_idx]):.6f}", flush=True)
        score = multiclass_score(y, oof)
        ll = log_loss(y, oof, labels=[0, 1, 2])
        print(f"{name} OOF BAC: {score:.6f}", flush=True)
        l2_oof[name] = oof
        l2_test[name] = tst
        rows.append({"name": name, "C": c_value, "cv": score, "logloss": ll})
    return l2_oof, l2_test, pd.DataFrame(rows).sort_values("cv", ascending=False)


def existing_best_cv(root: Path, y: np.ndarray) -> float | None:
    scores = []
    paths = []
    for oof_dir in [root / "artifacts" / "oof", root / "artifacts" / "stackers" / "oof"]:
        paths.extend(sorted(oof_dir.glob("oof_*.npy")))
        paths.extend(sorted(oof_dir.glob("xgb_*.npy")))
    for path in paths:
        arr = np.load(path)
        if arr.shape == (len(y), len(CLASSES)):
            scores.append(multiclass_score(y, arr))
    return max(scores) if scores else None


def save_result(
    root: Path,
    name: str,
    oof: np.ndarray,
    test_pred: np.ndarray,
    sample_submission: pd.DataFrame,
    cv: float | None = None,
):
    oof_dir = root / "artifacts" / "stackers" / "oof"
    test_dir = root / "artifacts" / "stackers" / "test"
    sub_dir = root / "submissions" / "stackers"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_dir / f"oof_{name}.npy"
    test_path = test_dir / f"test_pred_{name}.npy"
    sub_path = sub_dir / f"submission_{name}.csv"
    score_sub_path = sub_dir / f"submission_{name}_auc_na_cv_{cv:.6f}.csv" if cv is not None else None
    np.save(oof_path, clip_probs(oof).astype(np.float32))
    np.save(test_path, clip_probs(test_pred).astype(np.float32))
    sub = sample_submission.copy()
    sub[TARGET] = test_pred.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    if score_sub_path is not None:
        sub.to_csv(score_sub_path, index=False)
    print("Saved files", flush=True)
    print("OOF:", oof_path, flush=True)
    print("Test:", test_path, flush=True)
    print("Submission:", sub_path, flush=True)
    if score_sub_path is not None:
        print("Score submission:", score_sub_path, flush=True)


def save_latest_result(
    root: Path,
    name: str,
    oof: np.ndarray,
    test_pred: np.ndarray,
    sample_submission: pd.DataFrame,
    suffix: str = "_latest",
    cv: float | None = None,
) -> tuple[Path, Path, Path]:
    oof_dir = root / "artifacts" / "stackers" / "oof"
    test_dir = root / "artifacts" / "stackers" / "test"
    sub_dir = root / "submissions" / "stackers"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_dir / f"oof_{name}{suffix}.npy"
    test_path = test_dir / f"test_pred_{name}{suffix}.npy"
    sub_path = sub_dir / f"submission_{name}{suffix}.csv"
    score_sub_path = (
        sub_dir / f"submission_{name}{suffix}_auc_na_cv_{cv:.6f}.csv" if cv is not None else None
    )
    np.save(oof_path, clip_probs(oof).astype(np.float32))
    np.save(test_path, clip_probs(test_pred).astype(np.float32))
    sub = sample_submission.copy()
    sub[TARGET] = test_pred.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    if score_sub_path is not None:
        sub.to_csv(score_sub_path, index=False)
    print("Saved latest files", flush=True)
    print("OOF:", oof_path, flush=True)
    print("Test:", test_path, flush=True)
    print("Submission:", sub_path, flush=True)
    if score_sub_path is not None:
        print("Score submission:", score_sub_path, flush=True)
    return oof_path, test_path, sub_path


def save_submission_csv(
    root: Path,
    name: str,
    test_pred: np.ndarray,
    sample_submission: pd.DataFrame,
    cv: float | None = None,
) -> Path:
    sub_dir = root / "submissions" / "stackers"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_path = sub_dir / f"submission_{name}.csv"
    score_sub_path = sub_dir / f"submission_{name}_auc_na_cv_{cv:.6f}.csv" if cv is not None else None
    sub = sample_submission.copy()
    sub[TARGET] = test_pred.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    if score_sub_path is not None:
        sub.to_csv(score_sub_path, index=False)
    print("Submission:", sub_path, flush=True)
    if score_sub_path is not None:
        print("Score submission:", score_sub_path, flush=True)
    return sub_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-name", default=CFG.RUN_NAME)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--fast-local", action="store_true")
    parser.add_argument("--gpu-l2", action="store_true", help="Use PyTorch CUDA logistic regression for L2.")
    parser.add_argument("--torch-l2-epochs", type=int, default=CFG.TORCH_L2_EPOCHS)
    parser.add_argument("--torch-l2-lr", type=float, default=CFG.TORCH_L2_LR)
    parser.add_argument("--disable-lgbm-l1", action="store_true", help="Skip CPU LightGBM L1 configs.")
    parser.add_argument(
        "--l2-fast-grid",
        action="store_true",
        help="Run only the strong low-memory L2 C grid: 0.003,0.005,0.008,0.01,0.015,0.02.",
    )
    parser.add_argument(
        "--l2-c-values",
        default=None,
        help="Comma-separated L2 logistic C values, for example: 0.003,0.005,0.008,0.01.",
    )
    parser.add_argument("--include-low-cv", action="store_true", default=CFG.INCLUDE_LOW_CV)
    parser.add_argument("--exclude-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true", default=CFG.INCLUDE_STACKERS)
    parser.add_argument(
        "--include-tabpfn-stackers",
        action="store_true",
        help="Include only TabPFN/TabFN stacker outputs from artifacts/stackers.",
    )
    parser.add_argument("--exclude-stackers", action="store_true")
    parser.add_argument(
        "--exclude-name-contains",
        default="",
        help="Comma-separated lowercase/uppercase name tokens to exclude, for example: tabpfn,tabfn.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    CFG.RUN_NAME = args.run_name
    CFG.FAST_LOCAL = args.fast_local
    CFG.USE_TORCH_L2 = args.gpu_l2
    CFG.TORCH_L2_EPOCHS = args.torch_l2_epochs
    CFG.TORCH_L2_LR = args.torch_l2_lr
    CFG.USE_LGBM_L1 = not args.disable_lgbm_l1
    if args.l2_c_values:
        CFG.L2_C_OPTIONS = [float(x.strip()) for x in args.l2_c_values.split(",") if x.strip()]
    elif args.l2_fast_grid:
        CFG.L2_C_OPTIONS = [0.003, 0.005, 0.008, 0.010, 0.015, 0.020]
    include_low_cv = args.include_low_cv and not args.exclude_low_cv
    # This entry point is intentionally strict: recursive stacker artifacts are
    # never admitted, even if an include flag is passed accidentally.
    include_stackers = False
    include_tabpfn_stackers = False
    exclude_name_tokens = tuple(
        token.strip().lower()
        for token in args.exclude_name_contains.split(",")
        if token.strip()
    )
    seed_everything(CFG.SEED)

    train = pd.read_csv(root / "input" / "train.csv", usecols=[ID, TARGET])
    test = pd.read_csv(root / "input" / "test.csv", usecols=[ID])
    sample_submission = pd.read_csv(root / "input" / "sample_submission.csv")
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()

    print("Project root:", root, flush=True)
    print("Torch CUDA:", HAS_TORCH and torch.cuda.is_available(), flush=True)
    if HAS_TORCH and torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Train/test:", train.shape, test.shape, flush=True)
    print(
        "include_low_cv:",
        include_low_cv,
        "include_stackers:",
        include_stackers,
        "include_tabpfn_stackers:",
        include_tabpfn_stackers,
        "exclude_name_contains:",
        ",".join(exclude_name_tokens) if exclude_name_tokens else "",
        flush=True,
    )
    print(
        "gpu_l2:",
        CFG.USE_TORCH_L2,
        "torch_l2_epochs:",
        CFG.TORCH_L2_EPOCHS,
        "torch_l2_lr:",
        CFG.TORCH_L2_LR,
        "use_lgbm_l1:",
        CFG.USE_LGBM_L1,
        flush=True,
    )

    base_oof3, base_test3, base_names, base_summary = load_model_tensor(
        root,
        y,
        len(test),
        include_low_cv=include_low_cv,
        include_stackers=include_stackers,
        include_tabpfn_stackers=include_tabpfn_stackers,
        exclude_name_tokens=exclude_name_tokens,
    )
    print("Used base models:", len(base_names), flush=True)
    print(base_summary[["name", "source", "cv", "logloss"]].to_string(index=False), flush=True)

    indexed_configs = []
    for config_index, config in enumerate(l1_configs()):
        config = dict(config)
        config["_seed_index"] = config_index
        indexed_configs.append(config)
    tree_configs = [config for config in indexed_configs if config["family"] == "tree"]
    linear_configs = [config for config in indexed_configs if config["family"] == "linear"]

    # Tree and linear matrices used to coexist here. On the full artifact set
    # that costs multiple extra gigabytes and is the main reason the process is
    # killed. Train each family before constructing the next representation.
    X_l1_tree = build_meta_features(base_oof3, mode="full")
    T_l1_tree = build_meta_features(base_test3, mode="full")
    print("L1 tree features:", X_l1_tree.shape, T_l1_tree.shape, flush=True)
    tree_oof, tree_test, tree_summary = train_l1_models(
        X_l1_tree,
        T_l1_tree,
        None,
        None,
        y,
        len(test),
        configs_override=tree_configs,
    )
    del X_l1_tree, T_l1_tree
    clear_memory()

    linear_oof, linear_test, linear_summary = {}, {}, pd.DataFrame()
    if linear_configs:
        X_l1_linear = build_meta_features(base_oof3, mode="linear")
        T_l1_linear = build_meta_features(base_test3, mode="linear")
        print("L1 linear features:", X_l1_linear.shape, T_l1_linear.shape, flush=True)
        linear_oof, linear_test, linear_summary = train_l1_models(
            None,
            None,
            X_l1_linear,
            T_l1_linear,
            y,
            len(test),
            configs_override=linear_configs,
        )
        del X_l1_linear, T_l1_linear
        clear_memory()

    l1_oof = {**tree_oof, **linear_oof}
    l1_test = {**tree_test, **linear_test}
    l1_summary = pd.concat(
        [frame for frame in [tree_summary, linear_summary] if not frame.empty],
        ignore_index=True,
    ).sort_values("cv", ascending=False)
    print("L1 summary", flush=True)
    print(l1_summary.to_string(index=False), flush=True)

    all_oof3 = np.concatenate([base_oof3, np.stack([l1_oof[k] for k in l1_oof], axis=1)], axis=1)
    all_test3 = np.concatenate([base_test3, np.stack([l1_test[k] for k in l1_test], axis=1)], axis=1)
    X_l2 = build_meta_features(all_oof3, mode="linear")
    T_l2 = build_meta_features(all_test3, mode="linear")
    print("L2 source tensor:", all_oof3.shape, all_test3.shape, flush=True)
    print("L2 feature matrix:", X_l2.shape, T_l2.shape, flush=True)
    del all_oof3, all_test3, base_oof3, base_test3
    clear_memory()

    l2_oof, l2_test, l2_summary = train_l2_models(X_l2, T_l2, y, len(test))
    print("L2 summary", flush=True)
    print(l2_summary.head(20).to_string(index=False), flush=True)

    summary_records = []
    for _, base_row in base_summary.iterrows():
        summary_records.append(
            {
                "kind": "base",
                "name": base_row["name"],
                "cv": float(base_row["cv"]),
                "logloss": float(base_row["logloss"]),
            }
        )
    for _, row in l1_summary.iterrows():
        r = row.to_dict()
        r["kind"] = "l1"
        summary_records.append(r)
    for _, row in l2_summary.iterrows():
        r = row.to_dict()
        r["kind"] = "l2"
        summary_records.append(r)

    top_l2 = l2_summary.head(CFG.TOP_L2_BLEND)["name"].tolist()
    if len(top_l2) >= 2:
        blend_oof = np.stack([l2_oof[n] for n in top_l2], axis=0).mean(axis=0).astype(np.float32)
        blend_test = np.stack([l2_test[n] for n in top_l2], axis=0).mean(axis=0).astype(np.float32)
        blend_name = f"l2_top{len(top_l2)}_equal"
        l2_oof[blend_name] = blend_oof
        l2_test[blend_name] = blend_test
        summary_records.append(
            {
                "kind": "l2_blend",
                "name": blend_name,
                "cv": multiclass_score(y, blend_oof),
                "logloss": log_loss(y, blend_oof, labels=[0, 1, 2]),
                "members": "|".join(top_l2),
            }
        )

    summary = pd.DataFrame(summary_records).sort_values("cv", ascending=False).reset_index(drop=True)
    print("Overall summary", flush=True)
    print(summary.head(30).to_string(index=False), flush=True)
    best = summary.iloc[0]
    best_name = best["name"]
    if best["kind"] in ["l2", "l2_blend"]:
        best_oof, best_test = l2_oof[best_name], l2_test[best_name]
    elif best["kind"] == "l1":
        best_oof, best_test = l1_oof[best_name], l1_test[best_name]
    else:
        base_row = base_summary.loc[base_summary["name"] == best_name].iloc[0]
        best_oof = load_preds(Path(base_row["oof_path"]), len(y))
        best_test = load_preds(Path(base_row["test_path"]), len(test))

    best_before = existing_best_cv(root, y)
    print("Best satck candidate:", best.to_dict(), flush=True)
    print(f"Best accepted CV before satck: {best_before:.6f}" if best_before is not None else "No previous best", flush=True)
    accepted = best_before is None or float(best["cv"]) > best_before
    print("Save status:", "accepted" if accepted else "not_saved", flush=True)
    if accepted and not args.no_save:
        save_result(root, CFG.RUN_NAME, best_oof, best_test, sample_submission, float(best["cv"]))
    elif args.no_save:
        print("No-save mode: outputs not written.", flush=True)
    else:
        save_latest_result(root, CFG.RUN_NAME, best_oof, best_test, sample_submission, cv=float(best["cv"]))
        save_submission_csv(root, CFG.RUN_NAME, best_test, sample_submission, cv=float(best["cv"]))
        print(
            "No improvement; best OOF/test arrays not overwritten, "
            "latest files written, submission_satck.csv overwritten for leaderboard test.",
            flush=True,
        )


if __name__ == "__main__":
    main()
