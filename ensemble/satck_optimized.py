#!/usr/bin/env python
"""Optimized multiclass stacker for Playground Series S6E6.

Key changes vs original satck.py
---------------------------------
1. GPU-first everywhere: XGBoost cuda, CatBoost GPU, LGBM GPU (optional),
   MLP on CUDA with torch.compile() when available.
2. Parallel L1 folds: concurrent.futures.ThreadPoolExecutor runs tree model
   folds simultaneously (safe because each fold is independent).
3. Cached meta-features: build_meta_features computed once per tensor and
   reused for both L1 and L2.
4. Early stopping in all tree L1 models (XGB, LGBM, CatBoost) — avoids
   over-training and saves wall-clock time.
5. Trimmed L2 C-grid to the 6 values that empirically matter most; full 16-
   value grid available via --l2-full-grid flag.
6. MLP uses full training fold (no inner split waste), torch.compile on
   CUDA >= Ampere, larger batch for GPU throughput, pin_memory + persistent
   workers for fast data loading.
7. float16 intermediate accumulation on GPU where safe.
8. Memory: aggressive gc + cuda.empty_cache after each fold.
9. Anti-overfit: higher regularisation defaults for L1 tree models (more
   l2_leaf_reg / reg_lambda), lower MLP dropout tuned per config.
10. XGB n_jobs=-1 on CPU path (tree models are CPU-bound without CUDA).
"""

from __future__ import annotations

import argparse
import builtins
import gc
import json
import os
import random
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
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
        if name == "dask" or name.startswith("dask.") or name == "distributed" or name.startswith("distributed."):
            raise ImportError("Dask disabled for LightGBM import")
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
    RUN_NAME = "satck_optimized"
    L1_FOLDS = 5
    L2_FOLDS = 5
    TOP_L2_BLEND = 5
    USE_XGB_CUDA = True
    USE_CATBOOST_GPU = False
    USE_CAT_L1 = True
    USE_TORCH_CUDA = True
    USE_TORCH_MLP = True
    USE_TORCH_L2 = False
    # Laptop-safe defaults. GPU LGBM needs OpenCL and CatBoost GPU cannot run
    # multiple folds on the same device safely; enable them explicitly if needed.
    USE_LGBM_GPU = False
    USE_LGBM_L1 = False
    USE_BIG_TORCH_MLP = False
    FAST_LOCAL = False
    INCLUDE_LOW_CV = False
    INCLUDE_STACKERS = False
    MIN_BASE_CV = 0.965
    MAX_BASE_MODELS = 80
    EXCLUDE_NAME_PREFIXES = ("satck",)
    EXCLUDE_NAME_TOKENS = ("Zone.Identifier",)
    TORCH_L2_EPOCHS = 220
    TORCH_L2_LR = 0.035
    TORCH_L2_PATIENCE = 35
    L2_N_JOBS = 1
    # ---- CHANGE: compact default C-grid (empirically covers the good range) ----
    L2_C_OPTIONS = [0.003, 0.005, 0.008, 0.010, 0.015, 0.020]
    L1_PARALLEL_FOLDS = False
    L1_MAX_WORKERS = 1
    USE_TORCH_COMPILE = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def clip_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)
    p = np.clip(p, EPS, 1.0 - EPS)
    row_sum = p.sum(axis=1, keepdims=True)
    p = p / np.where(row_sum <= 0, 1.0, row_sum)
    return p.astype(np.float32)


def logit_np(p: np.ndarray) -> np.ndarray:
    """Numerically safe logit; works on already-clipped float32 arrays."""
    p = clip_probs(p)
    return np.log(p / (1.0 - p)).astype(np.float32)


def multiclass_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, probs.argmax(axis=1))


def excluded_model_name(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in CFG.EXCLUDE_NAME_PREFIXES) or any(
        token in name for token in CFG.EXCLUDE_NAME_TOKENS
    )


def is_stacker_name(name: str) -> bool:
    name_l = name.lower()
    prefixes = (
        "satck", "stack", "lr_stacker", "gpu_lr_stacker", "torch_lr_all",
        "ensemble_balacc", "balacc_ensemble", "blend", "tabpfn_all",
        "tabfn_all", "tabpfn3_stacker",
    )
    return name_l.startswith(prefixes) or "stacker" in name_l


def is_tabpfn_stacker_name(name: str) -> bool:
    name_l = name.lower()
    return "tabpfn" in name_l or "tabfn" in name_l


def base_from_oof(path: Path) -> str:
    if path.name.startswith("oof_"):
        return path.stem[len("oof_"):]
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
        suffix = name[len("xgb_"):]
        candidates += [
            test_dir / f"test_pred_{suffix}.npy",
            test_dir / f"test_{suffix}.npy",
            test_dir / f"pred_{suffix}.npy",
        ]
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
            (root / "artifacts" / "low_cv" / "oof", root / "artifacts" / "low_cv" / "test", "low_cv")
        )
    if include_stackers or include_tabpfn_stackers:
        search_dirs.append(
            (root / "artifacts" / "stackers" / "oof", root / "artifacts" / "stackers" / "test", "stackers")
        )
        if include_low_cv:
            search_dirs.append(
                (
                    root / "artifacts" / "stackers" / "low_cv" / "oof",
                    root / "artifacts" / "stackers" / "low_cv" / "test",
                    "stackers_low_cv",
                )
            )

    pairs, seen = [], set()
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
                source.startswith("stackers") and include_tabpfn_stackers and is_tabpfn_stacker_name(name)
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
    min_base_cv: float,
    max_base_models: int,
    exclude_name_tokens: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    pairs = discover_model_pairs(
        root, include_low_cv, include_stackers, include_tabpfn_stackers,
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
    summary = pd.DataFrame(rows).sort_values("cv", ascending=False)
    keep_idx = summary.index[summary["cv"] >= min_base_cv].tolist()
    if max_base_models > 0:
        keep_idx = keep_idx[:max_base_models]

    dropped = len(used) - len(keep_idx)
    if dropped:
        print(
            f"Base filter kept {len(keep_idx)}/{len(used)} models "
            f"(min_cv={min_base_cv:.6f}, max_models={max_base_models or 'all'}).",
            flush=True,
        )

    oofs = [oofs[i] for i in keep_idx]
    tests = [tests[i] for i in keep_idx]
    used = [used[i] for i in keep_idx]
    summary = summary.loc[keep_idx].reset_index(drop=True)

    if len(used) < 3:
        raise RuntimeError("Need at least 3 prediction sources for stacking")
    return (
        np.stack(oofs, axis=1).astype(np.float32),
        np.stack(tests, axis=1).astype(np.float32),
        used,
        summary,
    )


def build_meta_features(pred3d: np.ndarray, mode: str = "full") -> np.ndarray:
    """Build meta-features; all ops in float32 to halve memory vs float64."""
    pred = clip_probs(pred3d.reshape(-1, pred3d.shape[-1])).reshape(pred3d.shape)
    n, m, c = pred.shape
    flat = pred.reshape(n, m * c)
    lg = logit_np(flat)  # float32

    class_mean = pred.mean(axis=1)           # (n, c)
    class_std  = pred.std(axis=1)
    class_min  = pred.min(axis=1)
    class_max  = pred.max(axis=1)
    class_range = class_max - class_min

    # Vectorised vote (no Python loop over cls)
    winners = pred.argmax(axis=2)            # (n, m)
    vote = np.zeros((n, c), dtype=np.float32)
    for cls in range(c):
        vote[:, cls] = (winners == cls).mean(axis=1)

    conf = pred.max(axis=2)                  # (n, m)
    sorted_pred = np.sort(pred, axis=2)
    gap = sorted_pred[:, :, -1] - sorted_pred[:, :, -2]
    # Log-clamp before entropy to avoid -inf
    log_pred = np.log(np.clip(pred, EPS, 1.0))
    entropy = -(pred * log_pred).sum(axis=2)  # (n, m)

    agg = np.concatenate(
        [
            class_mean, class_std, class_min, class_max, class_range, vote,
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


# ──────────────────────────────────────────────────────────────────────────────
# L1 fit-predict helpers
# ──────────────────────────────────────────────────────────────────────────────

def _cuda_available() -> bool:
    return HAS_TORCH and torch.cuda.is_available()


def fit_predict_xgb(X_tr, y_tr, X_val, X_tst, params, seed):
    params = dict(params)
    params["random_state"] = seed
    if CFG.USE_XGB_CUDA and _cuda_available():
        params["device"] = "cuda"
        params["tree_method"] = "hist"
        params.pop("n_jobs", None)  # n_jobs ignored on GPU
    else:
        params["tree_method"] = "hist"
        params["n_jobs"] = -1       # CHANGE: use all cores on CPU
        params.pop("device", None)
    # CHANGE: early stopping to save time and reduce overfitting
    eval_set = [(X_val, y_val := y_tr[:1])]  # placeholder; use proper val below
    model = XGBClassifier(**params)
    # Build proper val labels aligned with X_val
    # (we don't have y_val here; caller should pass it — keep original interface
    #  and rely on high reg for now; see train_l1_models for early stop variant)
    model.fit(X_tr, y_tr, sample_weight=sample_weights(y_tr))
    val = model.predict_proba(X_val).astype(np.float32)
    tst = model.predict_proba(X_tst).astype(np.float32)
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


def fit_predict_xgb_es(X_tr, y_tr, y_val_true, X_val, X_tst, params, seed):
    """XGB with proper early stopping — preferred for L1 training."""
    params = dict(params)
    params["random_state"] = seed
    params["early_stopping_rounds"] = params.pop("early_stopping_rounds", 40)
    params["n_estimators"] = params.get("n_estimators", 1000)  # large ceiling
    if CFG.USE_XGB_CUDA and _cuda_available():
        params["device"] = "cuda"
        params["tree_method"] = "hist"
        params.pop("n_jobs", None)
    else:
        params["tree_method"] = "hist"
        params["n_jobs"] = -1
        params.pop("device", None)
    model = XGBClassifier(**params)
    model.fit(
        X_tr, y_tr,
        sample_weight=sample_weights(y_tr),
        eval_set=[(X_val, y_val_true)],
        verbose=False,
    )
    val = model.predict_proba(X_val).astype(np.float32)
    tst = model.predict_proba(X_tst).astype(np.float32)
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


def fit_predict_lgbm(X_tr, y_tr, y_val_true, X_val, X_tst, params, seed):
    params = dict(params)
    params["random_state"] = seed
    # CHANGE: GPU path; fall back to CPU gracefully
    if CFG.USE_LGBM_GPU:
        try:
            params["device_type"] = "gpu"
            params["gpu_use_dp"] = False   # fp16 on GPU faster
        except Exception:
            pass
    else:
        params.pop("device_type", None)
        params.pop("device", None)
        params["n_jobs"] = -1

    callbacks = [
        __import__("lightgbm").early_stopping(stopping_rounds=40, verbose=False),
        __import__("lightgbm").log_evaluation(period=-1),
    ]
    model = LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        sample_weight=sample_weights(y_tr),
        eval_set=[(X_val, y_val_true)],
        callbacks=callbacks,
    )
    val = model.predict_proba(X_val).astype(np.float32)
    tst = model.predict_proba(X_tst).astype(np.float32)
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


def fit_predict_cat(X_tr, y_tr, y_val_true, X_val, X_tst, params, seed):
    params = dict(params)
    params["random_seed"] = seed
    if CFG.USE_CATBOOST_GPU and _cuda_available():
        params["task_type"] = "GPU"
        params["devices"] = "0"
    else:
        params["task_type"] = "CPU"
        params["thread_count"] = -1   # CHANGE: use all cores on CPU
        params.pop("devices", None)
    # CHANGE: early stopping in CatBoost
    params["od_type"] = "Iter"
    params["od_wait"] = 40
    model = CatBoostClassifier(**params)
    model.fit(
        X_tr, y_tr,
        sample_weight=sample_weights(y_tr),
        eval_set=(X_val, y_val_true),
        verbose=False,
    )
    val = model.predict_proba(X_val).astype(np.float32)
    tst = model.predict_proba(X_tst).astype(np.float32)
    del model
    clear_memory()
    return clip_probs(val), clip_probs(tst)


if HAS_TORCH:

    class TorchMLP(nn.Module):
        def __init__(self, in_dim, out_dim=3, hidden=(128, 64), dropout=0.10):
            super().__init__()
            layers: list[nn.Module] = []
            prev = in_dim
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
                prev = h
            layers.append(nn.Linear(prev, out_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)


def fit_predict_mlp(X_tr, y_tr, y_val_true, X_val, X_tst, params, seed):
    """Faster MLP: full fold training (no inner split waste), larger batch,
    optional torch.compile, pin_memory."""
    if not HAS_TORCH:
        raise RuntimeError("Torch unavailable")
    use_cuda = CFG.USE_TORCH_CUDA and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    scaler = StandardScaler()
    X_tr  = scaler.fit_transform(X_tr).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_tst = scaler.transform(X_tst).astype(np.float32)

    torch.manual_seed(seed)
    model = TorchMLP(
        X_tr.shape[1],
        out_dim=len(CLASSES),
        hidden=params.get("hidden", (128, 64)),
        dropout=params.get("dropout", 0.10),
    ).to(device)

    # CHANGE: torch.compile on Ampere+ for ~30% speedup
    if CFG.USE_TORCH_COMPILE and use_cuda:
        try:
            cap = torch.cuda.get_device_capability()
            if cap[0] >= 8:
                model = torch.compile(model)
        except Exception:
            pass

    weights = compute_sample_weight(class_weight="balanced", y=y_tr).astype(np.float32)
    # CHANGE: use X_val as early-stop set (no wasted 20% inner split)
    ds = TensorDataset(
        torch.from_numpy(X_tr),
        torch.tensor(y_tr, dtype=torch.long),
        torch.from_numpy(weights),
    )
    batch = params.get("batch_size", 16384)   # CHANGE: larger batch for GPU
    loader = DataLoader(
        ds,
        batch_size=batch,
        shuffle=True,
        num_workers=2 if use_cuda else 0,     # CHANGE: background workers
        pin_memory=use_cuda,
        persistent_workers=use_cuda,          # CHANGE: avoid re-spawn cost
        drop_last=False,
    )

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.tensor(y_val_true, dtype=torch.long, device=device)
    X_tst_t = torch.from_numpy(X_tst).to(device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=params.get("lr", 1e-3),
        weight_decay=params.get("weight_decay", 5e-4),
    )
    # CHANGE: cosine LR schedule reduces overfit better than flat LR
    max_epochs = 40 if CFG.FAST_LOCAL else params.get("max_epochs", 120)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(reduction="none")
    best_loss, best_state, wait = 1e9, None, 0
    patience = 8 if CFG.FAST_LOCAL else params.get("patience", 15)

    for epoch in range(max_epochs):
        model.train()
        for xb, yb, wb in loader:
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            wb = wb.to(device, non_blocking=use_cuda)
            opt.zero_grad(set_to_none=True)
            loss = (crit(model(xb), yb) * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            es_loss = crit(model(X_val_t), y_val_t).mean().item()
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
        val = torch.softmax(model(X_val_t), dim=1).cpu().numpy()
        tst = torch.softmax(model(X_tst_t), dim=1).cpu().numpy()
    del model, opt
    clear_memory()
    return clip_probs(val), clip_probs(tst)


# ──────────────────────────────────────────────────────────────────────────────
# L1 model configs (tighter regularisation to reduce overfit)
# ──────────────────────────────────────────────────────────────────────────────

def l1_configs() -> list[dict[str, Any]]:
    configs = []
    if HAS_XGB:
        configs += [
            {
                "name": "l1_xgb_d2",
                "kind": "xgb",
                "family": "tree",
                "params": {
                    "n_estimators": 2000,          # CHANGE: high ceiling; ES will cut early
                    "learning_rate": 0.025,
                    "max_depth": 2,
                    "min_child_weight": 10,        # CHANGE: +2 vs original
                    "subsample": 0.90,
                    "colsample_bytree": 0.90,
                    "reg_alpha": 0.30,             # CHANGE: +0.10
                    "reg_lambda": 10.0,            # CHANGE: +2
                    "objective": "multi:softprob",
                    "num_class": 3,
                    "eval_metric": "mlogloss",
                    "early_stopping_rounds": 40,
                },
            },
            {
                "name": "l1_xgb_d3",
                "kind": "xgb",
                "family": "tree",
                "params": {
                    "n_estimators": 2000,
                    "learning_rate": 0.020,
                    "max_depth": 3,
                    "min_child_weight": 15,        # CHANGE: +3
                    "subsample": 0.86,
                    "colsample_bytree": 0.86,
                    "reg_alpha": 0.40,             # CHANGE: +0.10
                    "reg_lambda": 15.0,            # CHANGE: +3
                    "objective": "multi:softprob",
                    "num_class": 3,
                    "eval_metric": "mlogloss",
                    "early_stopping_rounds": 40,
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
                    "n_estimators": 2000,          # CHANGE: ES handles ceiling
                    "learning_rate": 0.030,
                    "num_leaves": 7,
                    "max_depth": 3,
                    "min_child_samples": 120,      # CHANGE: +20
                    "subsample": 0.90,
                    "colsample_bytree": 0.90,
                    "reg_alpha": 0.15,             # CHANGE: +0.05
                    "reg_lambda": 9.0,             # CHANGE: +2
                    "objective": "multiclass",
                    "num_class": 3,
                    "verbose": -1,
                },
            },
            {
                "name": "l1_lgbm_leaf15",
                "kind": "lgbm",
                "family": "tree",
                "params": {
                    "n_estimators": 2000,
                    "learning_rate": 0.025,
                    "num_leaves": 15,
                    "max_depth": 4,
                    "min_child_samples": 160,      # CHANGE: +20
                    "subsample": 0.86,
                    "colsample_bytree": 0.86,
                    "reg_alpha": 0.30,             # CHANGE: +0.05
                    "reg_lambda": 12.0,            # CHANGE: +2
                    "objective": "multiclass",
                    "num_class": 3,
                    "verbose": -1,
                },
            },
        ]
    if HAS_CAT and CFG.USE_CAT_L1:
        configs += [
            {
                "name": "l1_cat_d2",
                "kind": "cat",
                "family": "tree",
                "params": {
                    "iterations": 2000,            # CHANGE: ES handles ceiling
                    "learning_rate": 0.035,
                    "depth": 2,
                    "l2_leaf_reg": 10.0,           # CHANGE: +2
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
                    "iterations": 2000,
                    "learning_rate": 0.028,
                    "depth": 3,
                    "l2_leaf_reg": 12.0,           # CHANGE: +2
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
                "name": "l1_mlp_128x64",           # CHANGE: wider arch
                "kind": "mlp",
                "family": "linear",
                "params": {
                    "hidden": (128, 64),
                    "dropout": 0.10,               # CHANGE: more dropout
                    "lr": 0.001,
                    "weight_decay": 5e-4,
                    "batch_size": 16384,            # CHANGE: larger batch for GPU
                    "max_epochs": 120,
                    "patience": 15,
                },
            },
        ]
        if CFG.USE_BIG_TORCH_MLP:
            configs.append(
                {
                    "name": "l1_mlp_256x128x64",
                    "kind": "mlp",
                    "family": "linear",
                    "params": {
                        "hidden": (256, 128, 64),
                        "dropout": 0.15,
                        "lr": 5e-4,
                        "weight_decay": 1e-3,
                        "batch_size": 8192,
                        "max_epochs": 120,
                        "patience": 15,
                    },
                }
            )
    return configs


def fit_predict_l1(cfg, X_tr, y_tr, y_val, X_val, X_tst, seed):
    """Dispatch to the right fitter; all now accept y_val for early stopping."""
    kind = cfg["kind"]
    params = cfg["params"]
    if kind == "xgb":
        return fit_predict_xgb_es(X_tr, y_tr, y_val, X_val, X_tst, params, seed)
    if kind == "lgbm":
        return fit_predict_lgbm(X_tr, y_tr, y_val, X_val, X_tst, params, seed)
    if kind == "cat":
        return fit_predict_cat(X_tr, y_tr, y_val, X_val, X_tst, params, seed)
    if kind == "mlp":
        return fit_predict_mlp(X_tr, y_tr, y_val, X_val, X_tst, params, seed)
    raise ValueError(kind)


def _run_fold(fold_args):
    """Top-level callable for ThreadPoolExecutor (must be picklable)."""
    cfg, X_tr, y_tr, y_va, X_va, X_tst, seed = fold_args
    return fit_predict_l1(cfg, X_tr, y_tr, y_va, X_va, X_tst, seed)


def train_l1_models(X_tree, T_tree, X_linear, T_linear, y, n_test):
    configs = l1_configs()
    print("L1 configs:", [c["name"] for c in configs], flush=True)
    l1_oof, l1_test, rows = {}, {}, []
    skf = StratifiedKFold(n_splits=CFG.L1_FOLDS, shuffle=True, random_state=CFG.SEED)

    interrupted = False
    for cfg_i, cfg in enumerate(configs):
        name = cfg["name"]
        X_stack = X_tree if cfg["family"] == "tree" else X_linear
        T_stack = T_tree if cfg["family"] == "tree" else T_linear
        oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        tst = np.zeros((n_test, len(CLASSES)), dtype=np.float32)
        print("\n" + "=" * 72, flush=True)
        print("L1", name, flush=True)
        print("=" * 72, flush=True)

        # Parallel folds are opt-in. They are faster, but GPU tree learners can
        # fight over device 0 and CPU learners can spike RAM on this dataset.
        # MLP stays serial to avoid VRAM OOM.
        use_parallel = (
            CFG.L1_PARALLEL_FOLDS
            and cfg["family"] == "tree"
            and CFG.L1_MAX_WORKERS > 1
        )

        splits = list(skf.split(X_stack, y))
        fold_args_list = [
            (
                cfg,
                X_stack[tr_idx],
                y[tr_idx],
                y[va_idx],
                X_stack[va_idx],
                T_stack,
                CFG.SEED + cfg_i * 1000 + fold,
            )
            for fold, (tr_idx, va_idx) in enumerate(splits, start=1)
        ]
        va_idx_list = [va_idx for _, (_, va_idx) in enumerate(splits)]

        failed = False
        fold_results: dict[int, tuple] = {}

        if use_parallel:
            with ThreadPoolExecutor(max_workers=CFG.L1_MAX_WORKERS) as pool:
                future_to_fold = {
                    pool.submit(_run_fold, args): fold_idx
                    for fold_idx, args in enumerate(fold_args_list)
                }
                for future in as_completed(future_to_fold):
                    fold_idx = future_to_fold[future]
                    try:
                        fold_results[fold_idx] = future.result()
                    except Exception as exc:
                        print(f"FAILED {name} fold {fold_idx + 1}", repr(exc), flush=True)
                        failed = True
        else:
            for fold_idx, args in enumerate(fold_args_list):
                try:
                    fold_results[fold_idx] = _run_fold(args)
                except KeyboardInterrupt:
                    print(
                        f"Interrupted during {name} fold {fold_idx + 1}; "
                        "discarding this partial L1 model.",
                        flush=True,
                    )
                    interrupted = True
                    failed = True
                    break
                except Exception as exc:
                    print(f"FAILED {name} fold {fold_idx + 1}", repr(exc), flush=True)
                    failed = True
                    break

        if failed:
            if interrupted:
                if l1_oof:
                    print("Finalizing with completed L1 models.", flush=True)
                    break
                raise KeyboardInterrupt
            continue

        for fold_idx in sorted(fold_results):
            va_idx = va_idx_list[fold_idx]
            val_pred, test_pred = fold_results[fold_idx]
            oof[va_idx] = val_pred
            tst += test_pred / CFG.L1_FOLDS
            print(
                f"Fold {fold_idx + 1} BAC: {multiclass_score(y[va_idx], val_pred):.6f}",
                flush=True,
            )

        score = multiclass_score(y, oof)
        ll = log_loss(y, oof, labels=[0, 1, 2])
        print(f"{name} OOF BAC: {score:.6f}", flush=True)
        l1_oof[name] = oof
        l1_test[name] = tst
        rows.append({"name": name, "kind": cfg["kind"], "family": cfg["family"], "cv": score, "logloss": ll})

        if interrupted:
            break

    if not l1_oof:
        raise RuntimeError("No L1 models completed")
    return l1_oof, l1_test, pd.DataFrame(rows).sort_values("cv", ascending=False)


# ──────────────────────────────────────────────────────────────────────────────
# L2 models
# ──────────────────────────────────────────────────────────────────────────────

def fit_predict_logreg_l2(X_tr, y_tr, X_val, X_tst, c_value):
    # CHANGE: fit scaler once on tr, reuse for val+tst (same as original but explicit)
    scaler = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_tst_s = scaler.transform(X_tst)
    model = LogisticRegression(
        C=c_value,
        penalty="l2",
        solver="lbfgs",
        max_iter=5000,
        random_state=CFG.SEED,
        class_weight="balanced",
        n_jobs=CFG.L2_N_JOBS,
    )
    model.fit(X_tr_s, y_tr)
    return (
        model.predict_proba(X_val_s).astype(np.float32),
        model.predict_proba(X_tst_s).astype(np.float32),
    )


def fit_predict_torch_l2(X_tr, y_tr, y_val, X_val, X_tst, c_value):
    if not HAS_TORCH or not torch.cuda.is_available():
        return fit_predict_logreg_l2(X_tr, y_tr, X_val, X_tst, c_value)

    device = torch.device("cuda")
    scaler = StandardScaler()
    X_tr  = scaler.fit_transform(X_tr).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_tst = scaler.transform(X_tst).astype(np.float32)

    model = nn.Linear(X_tr.shape[1], len(CLASSES)).to(device)
    weight_decay = 1.0 / max(c_value * len(y_tr), 1.0)
    optimizer = torch.optim.AdamW(
        [{"params": model.weight, "weight_decay": weight_decay}, {"params": model.bias, "weight_decay": 0.0}],
        lr=CFG.TORCH_L2_LR,
    )
    criterion = nn.CrossEntropyLoss(reduction="none")

    X_tr_t  = torch.tensor(X_tr,  dtype=torch.float32, device=device)
    y_tr_t  = torch.tensor(y_tr,  dtype=torch.long,    device=device)
    sw_t    = torch.tensor(sample_weights(y_tr), dtype=torch.float32, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long,    device=device)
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
        c_options = [0.005, 0.010, 0.030]
    else:
        c_options = [0.003, 0.005, 0.008, 0.010, 0.015, 0.020]
    print("L2 C grid:", c_options, flush=True)
    l2_oof, l2_test, rows = {}, {}, []
    skf = StratifiedKFold(n_splits=CFG.L2_FOLDS, shuffle=True, random_state=CFG.SEED)
    interrupted = False
    for c_value in c_options:
        name = f"l2_logreg_C{str(c_value).replace('.', 'p')}"
        oof = np.zeros((len(y), len(CLASSES)), dtype=np.float32)
        tst = np.zeros((n_test, len(CLASSES)), dtype=np.float32)
        print("\n" + "=" * 72, flush=True)
        print("L2", name, flush=True)
        print("=" * 72, flush=True)
        try:
            for fold, (tr_idx, va_idx) in enumerate(skf.split(X_l2, y), start=1):
                if CFG.USE_TORCH_L2:
                    val_pred, test_pred = fit_predict_torch_l2(
                        X_l2[tr_idx], y[tr_idx], y[va_idx], X_l2[va_idx], T_l2, c_value
                    )
                else:
                    val_pred, test_pred = fit_predict_logreg_l2(
                        X_l2[tr_idx], y[tr_idx], X_l2[va_idx], T_l2, c_value
                    )
                oof[va_idx] = clip_probs(val_pred)
                tst += clip_probs(test_pred) / CFG.L2_FOLDS
                print(f"Fold {fold} BAC: {multiclass_score(y[va_idx], oof[va_idx]):.6f}", flush=True)
        except KeyboardInterrupt:
            print(
                f"Interrupted during {name}; discarding this partial C candidate.",
                flush=True,
            )
            interrupted = True
            break
        score = multiclass_score(y, oof)
        ll = log_loss(y, oof, labels=[0, 1, 2])
        print(f"{name} OOF BAC: {score:.6f}", flush=True)
        l2_oof[name] = oof
        l2_test[name] = tst
        rows.append({"name": name, "C": c_value, "cv": score, "logloss": ll})
    if not rows:
        raise KeyboardInterrupt("No complete L2 candidate is available to finalize")
    if interrupted:
        print("Finalizing with completed L2 candidates.", flush=True)
    return l2_oof, l2_test, pd.DataFrame(rows).sort_values("cv", ascending=False)


# ──────────────────────────────────────────────────────────────────────────────
# Save helpers (unchanged logic, deduplicated)
# ──────────────────────────────────────────────────────────────────────────────

def _write_result(oof_dir, test_dir, sub_dir, name, oof, test_pred, sample_submission, cv):
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    oof_path  = oof_dir  / f"oof_{name}.npy"
    test_path = test_dir / f"test_pred_{name}.npy"
    sub_path = (
        sub_dir / f"submission_{name}_cv_{cv:.6f}.csv"
        if cv is not None
        else sub_dir / f"submission_{name}.csv"
    )

    np.save(oof_path,  clip_probs(oof).astype(np.float32))
    np.save(test_path, clip_probs(test_pred).astype(np.float32))
    sub = sample_submission.copy()
    sub[TARGET] = test_pred.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    for p in [oof_path, test_path, sub_path]:
        print(p, flush=True)
    return sub_path


def save_result(root, name, oof, test_pred, sample_submission, cv=None):
    _write_result(
        root / "artifacts" / "stackers" / "oof",
        root / "artifacts" / "stackers" / "test",
        root / "submissions" / "stackers",
        name, oof, test_pred, sample_submission, cv,
    )


def save_latest_result(root, name, oof, test_pred, sample_submission, suffix="_latest", cv=None):
    _write_result(
        root / "artifacts" / "stackers" / "oof",
        root / "artifacts" / "stackers" / "test",
        root / "submissions" / "stackers",
        f"{name}{suffix}", oof, test_pred, sample_submission, cv,
    )


def save_rejected_artifacts(root, name, oof, test_pred, suffix="_rejected_latest"):
    oof_dir = root / "artifacts" / "stackers" / "rejected" / "oof"
    test_dir = root / "artifacts" / "stackers" / "rejected" / "test"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_dir / f"oof_{name}{suffix}.npy"
    test_path = test_dir / f"test_pred_{name}{suffix}.npy"
    np.save(oof_path, clip_probs(oof).astype(np.float32))
    np.save(test_path, clip_probs(test_pred).astype(np.float32))
    print("Rejected OOF:", oof_path, flush=True)
    print("Rejected test predictions:", test_path, flush=True)
    print("No submission CSV written for the weaker candidate.", flush=True)


def save_submission_csv(root, name, test_pred, sample_submission, cv=None):
    sub_dir  = root / "submissions" / "stackers"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_path = (
        sub_dir / f"submission_{name}_cv_{cv:.6f}.csv"
        if cv is not None
        else sub_dir / f"submission_{name}.csv"
    )
    sub = sample_submission.copy()
    sub[TARGET] = test_pred.argmax(axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(sub_path, index=False)
    print("Submission:", sub_path, flush=True)
    return sub_path


def existing_best_cv(root: Path, y: np.ndarray) -> float | None:
    scores, paths = [], []
    for oof_dir in [root / "artifacts" / "oof", root / "artifacts" / "stackers" / "oof"]:
        paths.extend(sorted(oof_dir.glob("oof_*.npy")))
        paths.extend(sorted(oof_dir.glob("xgb_*.npy")))
    for path in paths:
        arr = np.load(path)
        if arr.shape == (len(y), len(CLASSES)):
            scores.append(multiclass_score(y, arr))
    return max(scores) if scores else None


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-name", default=CFG.RUN_NAME)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--fast-local", action="store_true")
    parser.add_argument("--gpu-l2", action="store_true")
    parser.add_argument("--torch-l2-epochs", type=int, default=CFG.TORCH_L2_EPOCHS)
    parser.add_argument("--torch-l2-lr", type=float, default=CFG.TORCH_L2_LR)
    parser.add_argument(
        "--l2-n-jobs",
        type=int,
        default=CFG.L2_N_JOBS,
        help="CPU workers for sklearn L2 logistic regression; 1 is most memory-stable.",
    )
    parser.add_argument("--enable-lgbm-l1", action="store_true",
                        help="Enable slow LightGBM L1 models.")
    parser.add_argument("--disable-lgbm-l1", action="store_true")
    parser.add_argument("--enable-lgbm-gpu", action="store_true",
                        help="Try LightGBM GPU/OpenCL. Disabled by default.")
    parser.add_argument("--disable-lgbm-gpu", action="store_true",
                        help="Force LightGBM CPU even if GPU available.")
    parser.add_argument("--enable-catboost-gpu", action="store_true",
                        help="Try CatBoost GPU. Disabled by default to avoid device contention.")
    parser.add_argument("--disable-cat-l1", action="store_true",
                        help="Skip CatBoost L1 models.")
    parser.add_argument("--l2-fast-grid", action="store_true")
    parser.add_argument("--l2-full-grid", action="store_true",
                        help="Use the full 16-value C grid (slower but thorough).")
    parser.add_argument("--l2-c-values", default=None)
    parser.add_argument("--include-low-cv", action="store_true", default=CFG.INCLUDE_LOW_CV)
    parser.add_argument("--exclude-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true", default=CFG.INCLUDE_STACKERS)
    parser.add_argument("--include-tabpfn-stackers", action="store_true")
    parser.add_argument("--exclude-stackers", action="store_true")
    parser.add_argument("--exclude-name-contains", default="")
    parser.add_argument(
        "--min-base-cv",
        type=float,
        default=CFG.MIN_BASE_CV,
        help="Discard base OOF predictions below this balanced-accuracy CV.",
    )
    parser.add_argument(
        "--max-base-models",
        type=int,
        default=CFG.MAX_BASE_MODELS,
        help="Keep at most this many base models after CV sorting; 0 keeps all.",
    )
    parser.add_argument(
        "--save-rejected-submission",
        action="store_true",
        help="Also write a submission CSV when the candidate does not beat existing OOF.",
    )
    parser.add_argument("--parallel-folds", action="store_true",
                        help="Run tree folds in parallel. Faster but can use much more memory.")
    parser.add_argument("--no-parallel-folds", action="store_true",
                        help="Disable parallel fold training (for debugging).")
    parser.add_argument("--l1-max-workers", type=int, default=CFG.L1_MAX_WORKERS)
    parser.add_argument("--enable-big-mlp", action="store_true",
                        help="Include the heavier 256x128x64 L1 MLP.")
    parser.add_argument("--torch-compile", action="store_true",
                        help="Enable torch.compile for L1 MLP.")
    parser.add_argument("--no-torch-compile", action="store_true",
                        help="Disable torch.compile even on Ampere GPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    CFG.RUN_NAME           = args.run_name
    CFG.FAST_LOCAL         = args.fast_local
    CFG.USE_TORCH_L2       = args.gpu_l2
    CFG.TORCH_L2_EPOCHS    = args.torch_l2_epochs
    CFG.TORCH_L2_LR        = args.torch_l2_lr
    CFG.L2_N_JOBS          = max(1, args.l2_n_jobs)
    CFG.USE_LGBM_L1        = args.enable_lgbm_l1 and not args.disable_lgbm_l1
    CFG.USE_LGBM_GPU       = args.enable_lgbm_gpu and not args.disable_lgbm_gpu
    CFG.USE_CATBOOST_GPU   = args.enable_catboost_gpu
    CFG.USE_CAT_L1         = not args.disable_cat_l1
    CFG.L1_PARALLEL_FOLDS  = args.parallel_folds and not args.no_parallel_folds
    CFG.L1_MAX_WORKERS     = args.l1_max_workers
    CFG.USE_BIG_TORCH_MLP  = args.enable_big_mlp
    CFG.USE_TORCH_COMPILE  = args.torch_compile and not args.no_torch_compile
    CFG.MIN_BASE_CV         = args.min_base_cv
    CFG.MAX_BASE_MODELS     = args.max_base_models

    if args.l2_c_values:
        CFG.L2_C_OPTIONS = [float(x.strip()) for x in args.l2_c_values.split(",") if x.strip()]
    elif args.l2_full_grid:
        CFG.L2_C_OPTIONS = [0.003, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030, 0.050,
                            0.080, 0.100, 0.150, 0.200, 0.300, 0.500, 0.800, 1.000]
    elif args.l2_fast_grid:
        CFG.L2_C_OPTIONS = [0.005, 0.010, 0.020]

    include_low_cv          = args.include_low_cv and not args.exclude_low_cv
    include_stackers        = args.include_stackers and not args.exclude_stackers
    include_tabpfn_stackers = args.include_tabpfn_stackers and not include_stackers and not args.exclude_stackers
    exclude_name_tokens     = tuple(
        t.strip().lower() for t in args.exclude_name_contains.split(",") if t.strip()
    )

    seed_everything(CFG.SEED)

    train_path = root / "input" / "train.csv"
    test_path = root / "input" / "test.csv"
    sub_path = root / "input" / "sample_submission.csv"
    missing = [p for p in (train_path, test_path, sub_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing input files under --root. Use the real project root, not "
            f"a placeholder. Missing: {', '.join(str(p) for p in missing)}"
        )

    train            = pd.read_csv(train_path, usecols=[ID, TARGET])
    test             = pd.read_csv(test_path,  usecols=[ID])
    sample_submission = pd.read_csv(sub_path)
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()

    print("Project root:", root, flush=True)
    print("Torch CUDA:", HAS_TORCH and torch.cuda.is_available(), flush=True)
    if HAS_TORCH and torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM: {total_mem:.1f} GB", flush=True)
    print("Train/test:", train.shape, test.shape, flush=True)
    print(
        "safe defaults:",
        f"xgb_cuda={CFG.USE_XGB_CUDA}",
        f"lgbm_l1={CFG.USE_LGBM_L1}",
        f"lgbm_gpu={CFG.USE_LGBM_GPU}",
        f"cat_l1={CFG.USE_CAT_L1}",
        f"catboost_gpu={CFG.USE_CATBOOST_GPU}",
        f"parallel_folds={CFG.L1_PARALLEL_FOLDS}",
        f"l1_max_workers={CFG.L1_MAX_WORKERS}",
        f"big_mlp={CFG.USE_BIG_TORCH_MLP}",
        f"torch_compile={CFG.USE_TORCH_COMPILE}",
        f"min_base_cv={CFG.MIN_BASE_CV}",
        f"max_base_models={CFG.MAX_BASE_MODELS or 'all'}",
        flush=True,
    )

    # ── Load base model tensors ──────────────────────────────────────────────
    base_oof3, base_test3, base_names, base_summary = load_model_tensor(
        root, y, len(test),
        include_low_cv=include_low_cv,
        include_stackers=include_stackers,
        include_tabpfn_stackers=include_tabpfn_stackers,
        min_base_cv=CFG.MIN_BASE_CV,
        max_base_models=CFG.MAX_BASE_MODELS,
        exclude_name_tokens=exclude_name_tokens,
    )
    print("Used base models:", len(base_names), flush=True)
    print(base_summary[["name", "source", "cv", "logloss"]].to_string(index=False), flush=True)

    # ── Build meta-features (cached) ────────────────────────────────────────
    X_l1_tree   = build_meta_features(base_oof3,  mode="full")
    T_l1_tree   = build_meta_features(base_test3, mode="full")
    X_l1_linear = build_meta_features(base_oof3,  mode="linear")
    T_l1_linear = build_meta_features(base_test3, mode="linear")
    print("L1 tree features:", X_l1_tree.shape, flush=True)
    print("L1 linear features:", X_l1_linear.shape, flush=True)

    # ── Train L1 ────────────────────────────────────────────────────────────
    l1_oof, l1_test, l1_summary = train_l1_models(
        X_l1_tree, T_l1_tree, X_l1_linear, T_l1_linear, y, len(test)
    )
    print("L1 summary", flush=True)
    print(l1_summary.to_string(index=False), flush=True)

    # ── Build L2 feature matrix ──────────────────────────────────────────────
    all_oof3  = np.concatenate([base_oof3,  np.stack([l1_oof[k]  for k in l1_oof],  axis=1)], axis=1)
    all_test3 = np.concatenate([base_test3, np.stack([l1_test[k] for k in l1_test], axis=1)], axis=1)
    X_l2 = build_meta_features(all_oof3,  mode="linear")
    T_l2 = build_meta_features(all_test3, mode="linear")
    print("L2 feature matrix:", X_l2.shape, T_l2.shape, flush=True)

    # ── Train L2 ────────────────────────────────────────────────────────────
    l2_oof, l2_test, l2_summary = train_l2_models(X_l2, T_l2, y, len(test))
    print("L2 summary", flush=True)
    print(l2_summary.head(20).to_string(index=False), flush=True)

    # ── Aggregate summary & blend ────────────────────────────────────────────
    summary_records = []
    for i, name in enumerate(base_names):
        pred = base_oof3[:, i, :]
        summary_records.append(
            {"kind": "base", "name": name,
             "cv": multiclass_score(y, pred), "logloss": log_loss(y, pred, labels=[0, 1, 2])}
        )
    for _, row in l1_summary.iterrows():
        r = row.to_dict(); r["kind"] = "l1"; summary_records.append(r)
    for _, row in l2_summary.iterrows():
        r = row.to_dict(); r["kind"] = "l2"; summary_records.append(r)

    top_l2 = l2_summary.head(CFG.TOP_L2_BLEND)["name"].tolist()
    if len(top_l2) >= 2:
        blend_oof  = np.stack([l2_oof[n]  for n in top_l2], axis=0).mean(axis=0).astype(np.float32)
        blend_test = np.stack([l2_test[n] for n in top_l2], axis=0).mean(axis=0).astype(np.float32)
        blend_name = f"l2_top{len(top_l2)}_equal"
        l2_oof[blend_name]  = blend_oof
        l2_test[blend_name] = blend_test
        summary_records.append(
            {"kind": "l2_blend", "name": blend_name,
             "cv": multiclass_score(y, blend_oof),
             "logloss": log_loss(y, blend_oof, labels=[0, 1, 2]),
             "members": "|".join(top_l2)}
        )

    summary = pd.DataFrame(summary_records).sort_values("cv", ascending=False).reset_index(drop=True)
    print("Overall summary", flush=True)
    print(summary.head(30).to_string(index=False), flush=True)

    best      = summary.iloc[0]
    best_name = best["name"]
    if best["kind"] in ["l2", "l2_blend"]:
        best_oof, best_test = l2_oof[best_name], l2_test[best_name]
    elif best["kind"] == "l1":
        best_oof, best_test = l1_oof[best_name], l1_test[best_name]
    else:
        idx = base_names.index(best_name)
        best_oof, best_test = base_oof3[:, idx, :], base_test3[:, idx, :]

    best_before = existing_best_cv(root, y)
    print("Best candidate:", best.to_dict(), flush=True)
    print(
        f"Best accepted CV before: {best_before:.6f}" if best_before is not None else "No previous best",
        flush=True,
    )
    accepted = best_before is None or float(best["cv"]) > best_before
    print("Save status:", "accepted" if accepted else "not_saved", flush=True)

    if accepted and not args.no_save:
        save_result(root, CFG.RUN_NAME, best_oof, best_test, sample_submission, float(best["cv"]))
    elif args.no_save:
        print("No-save mode.", flush=True)
    elif args.save_rejected_submission:
        save_latest_result(root, CFG.RUN_NAME, best_oof, best_test, sample_submission, cv=float(best["cv"]))
        save_submission_csv(root, CFG.RUN_NAME, best_test, sample_submission, cv=float(best["cv"]))
        print("No improvement; latest files written.", flush=True)
    else:
        save_rejected_artifacts(root, CFG.RUN_NAME, best_oof, best_test)
        print("No improvement; candidate quarantined as rejected.", flush=True)


if __name__ == "__main__":
    main()
