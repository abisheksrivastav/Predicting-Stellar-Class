#!/usr/bin/env python
"""Train and save RealMLP FT-Feature-Tokenizer 110-114 candidates.

This batch keeps the pasted notebook feature engineering fixed, but replaces
the PBLD/flat input block with an FT-Transformer-style feature tokenizer:
numerical features and categorical features become tokens, a CLS token attends
over them, and the CLS representation is passed to a RealMLP-style ensemble
head. Every completed variant is saved for stacking.

Every completed variant is saved so the arrays can be used by downstream
stackers.

Local outputs:
  artifacts/oof/oof_realmlp_{110..114}.npy
  artifacts/test/test_pred_realmlp_{110..114}.npy

Kaggle outputs:
  /kaggle/working/oof_realmlp_{110..114}.npy
  /kaggle/working/test_pred_realmlp_{110..114}.npy
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
import torch.nn.functional as F
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder
from sklearn.utils.class_weight import compute_class_weight


warnings.filterwarnings("ignore")

ID = "id"
TARGET = "class"
CLASS_TO_INT = {"GALAXY": 0, "QSO": 1, "STAR": 2}
INT_TO_CLASS = {v: k for k, v in CLASS_TO_INT.items()}
CLASS_NAMES = [INT_TO_CLASS[i] for i in range(len(INT_TO_CLASS))]


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NumericalPreprocessor(BaseEstimator, TransformerMixin):
    """Apply the notebook's numerical transform sequence."""

    def __init__(self, tfms: list[str]):
        self._tfms = [
            t
            for t in tfms
            if t in ("median_center", "robust_scale", "smooth_clip", "l2_normalize")
        ]

    def fit(self, X: np.ndarray, y: Any = None):
        if "median_center" in self._tfms or "robust_scale" in self._tfms:
            self._median = np.median(X, axis=0)
            q_diff = np.quantile(X, 0.75, axis=0) - np.quantile(X, 0.25, axis=0)
            zero_idx = q_diff == 0.0
            q_diff[zero_idx] = 0.5 * (
                X.max(axis=0)[zero_idx] - X.min(axis=0)[zero_idx]
            )
            self._iqr_factors = 1.0 / (q_diff + 1e-30)
            self._iqr_factors[q_diff == 0.0] = 0.0
        return self

    def transform(self, X: np.ndarray, y: Any = None) -> np.ndarray:
        X = X.copy().astype(np.float32)
        for tfm in self._tfms:
            if tfm == "median_center":
                X -= self._median[None, :]
            elif tfm == "robust_scale":
                X *= self._iqr_factors[None, :]
            elif tfm == "smooth_clip":
                X = X / np.sqrt(1 + (X / 3) ** 2)
            elif tfm == "l2_normalize":
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                X /= np.where(norms == 0, 1.0, norms)
        return X


class FTFeatureTokenizer(nn.Module):
    def __init__(
        self,
        n_ens: int,
        n_numerical: int,
        cat_dims: list[int],
        token_dim: int,
    ):
        super().__init__()
        self.n_ens = n_ens
        self.n_numerical = n_numerical
        self.cat_dims = cat_dims
        self.token_dim = token_dim

        self.cls = nn.Parameter(torch.randn(n_ens, 1, token_dim) * 0.02)
        self.num_weight = nn.Parameter(
            torch.randn(n_ens, n_numerical, token_dim) / math.sqrt(max(1, n_numerical))
        )
        self.num_bias = nn.Parameter(torch.zeros(n_ens, n_numerical, token_dim))

        self.cat_embeddings = nn.ModuleList()
        for dim in cat_dims:
            self.cat_embeddings.append(
                nn.ModuleList([nn.Embedding(dim, token_dim) for _ in range(n_ens)])
            )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        batch_size = x_num.shape[0]
        tokens = [self.cls.unsqueeze(0).expand(batch_size, -1, -1, -1)]

        if self.n_numerical:
            num_tokens = (
                x_num.unsqueeze(1).unsqueeze(-1) * self.num_weight.unsqueeze(0)
                + self.num_bias.unsqueeze(0)
            )
            tokens.append(num_tokens)

        cat_tokens = []
        for feat_idx, emb_list in enumerate(self.cat_embeddings):
            per_ens = []
            indices = x_cat[:, feat_idx].long()
            for ens_idx, emb in enumerate(emb_list):
                per_ens.append(emb(indices).unsqueeze(1))
            cat_tokens.append(torch.cat(per_ens, dim=1).unsqueeze(2))
        if cat_tokens:
            tokens.append(torch.cat(cat_tokens, dim=2))

        return torch.cat(tokens, dim=2)


class ScalingLayer(nn.Module):
    def __init__(self, n_ens: int, n_features: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n_ens, n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale[None, :, :]


class NTPLinear(nn.Module):
    def __init__(self, n_ens: int, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(n_ens, in_features, out_features))
        self.bias = nn.Parameter(torch.randn(n_ens, out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.einsum("bk...i,kio->bk...o", x, self.weight) / math.sqrt(
            self.in_features
        )
        if self.bias is not None:
            bias_shape = [1, self.bias.shape[0]] + [1] * (x.ndim - 3) + [
                self.bias.shape[1]
            ]
            x = x + self.bias.view(*bias_shape)
        return x


class FTTransformerBlock(nn.Module):
    def __init__(
        self,
        n_ens: int,
        token_dim: int,
        n_heads: int,
        ffn_mult: float,
        attn_dropout: float,
        ffn_dropout: float,
        activation=nn.SiLU,
    ):
        super().__init__()
        if token_dim % n_heads != 0:
            raise ValueError(f"token_dim={token_dim} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = token_dim // n_heads
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)
        self.qkv = NTPLinear(n_ens, token_dim, token_dim * 3)
        self.out_proj = NTPLinear(n_ens, token_dim, token_dim)
        hidden_dim = int(token_dim * ffn_mult)
        self.ffn = nn.Sequential(
            NTPLinear(n_ens, token_dim, hidden_dim),
            activation(),
            nn.Dropout(ffn_dropout),
            NTPLinear(n_ens, hidden_dim, token_dim),
        )
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.resid_dropout = nn.Dropout(ffn_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(self.norm1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        bsz, n_ens, n_tokens, token_dim = q.shape
        q = q.view(bsz, n_ens, n_tokens, self.n_heads, self.head_dim).transpose(2, 3)
        k = k.view(bsz, n_ens, n_tokens, self.n_heads, self.head_dim).transpose(2, 3)
        v = v.view(bsz, n_ens, n_tokens, self.n_heads, self.head_dim).transpose(2, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v).transpose(2, 3).reshape(
            bsz, n_ens, n_tokens, token_dim
        )
        x = x + self.resid_dropout(self.out_proj(out))
        x = x + self.resid_dropout(self.ffn(self.norm2(x)))
        return x


class RealMLP(nn.Module):
    def __init__(self, output_dim: int, cat_dims: list[int], n_numerical: int, cfg: dict):
        super().__init__()
        n_ens = cfg["n_ens"]
        token_dim = cfg["token_dim"]
        self.n_ens = n_ens

        self.tokenizer = FTFeatureTokenizer(
            n_ens=n_ens,
            n_numerical=n_numerical,
            cat_dims=cat_dims,
            token_dim=token_dim,
        )
        self.token_blocks = nn.ModuleList(
            [
                FTTransformerBlock(
                    n_ens=n_ens,
                    token_dim=token_dim,
                    n_heads=cfg["attention_heads"],
                    ffn_mult=cfg["token_ffn_mult"],
                    attn_dropout=cfg["attention_dropout"],
                    ffn_dropout=cfg["token_ffn_dropout"],
                    activation=cfg["activation"],
                )
                for _ in range(cfg["n_token_blocks"])
            ]
        )

        total_dim = token_dim
        hidden_dims = cfg["hidden_dims"]
        act = cfg["activation"]

        layers: list[nn.Module] = []
        if cfg["add_front_scale"]:
            layers.append(ScalingLayer(n_ens=n_ens, n_features=total_dim))

        self._dropout_modules: list[nn.Dropout] = []
        in_dim = total_dim
        for i, out_dim_h in enumerate(hidden_dims):
            linear = NTPLinear(n_ens=n_ens, in_features=in_dim, out_features=out_dim_h)
            if i == 0:
                self.first_linear = linear
            drop = nn.Dropout(cfg["dropout"])
            self._dropout_modules.append(drop)
            layers += [linear, act(), drop]
            in_dim = out_dim_h

        self.hidden = nn.Sequential(*layers)
        self.output_layer = NTPLinear(
            n_ens=n_ens, in_features=in_dim, out_features=output_dim
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x = self.tokenizer(x_num, x_cat)
        for block in self.token_blocks:
            x = block(x)
        x = x[:, :, 0, :]
        x = self.hidden(x)
        x = self.output_layer(x)
        return F.softmax(x, dim=2)


def apply_schedule(
    init_value: float, progress: float, sched: str, flat_ratio: float = 0.3
) -> float:
    if sched == "constant":
        return init_value
    if sched == "cos":
        return init_value * (math.cos(math.pi * progress) + 1) / 2
    if sched == "flat_cos":
        if progress < flat_ratio:
            return init_value
        t = (progress - flat_ratio) / (1 - flat_ratio)
        return init_value * (math.cos(math.pi * t) + 1) / 2
    if sched == "flat_anneal":
        if progress < flat_ratio:
            return init_value
        t = (progress - flat_ratio) / (1 - flat_ratio)
        return init_value * (1 - t)
    if sched == "sqrt_cos":
        return init_value * math.sqrt((math.cos(math.pi * progress) + 1) / 2)
    if sched == "expm4t":
        return init_value * math.exp(-4 * progress)
    raise ValueError(f"Unknown schedule: {sched}")


def get_parameter_groups(model: RealMLP, p: dict) -> list[dict]:
    first_linear_weight_id = id(model.first_linear.weight)
    scale_p, token_p, first_w_p, other_w_p, bias_p = [], [], [], [], []

    for name, param in model.named_parameters():
        if "tokenizer" in name or "token_blocks" in name:
            token_p.append(param)
        elif "scale" in name:
            scale_p.append(param)
        elif id(param) == first_linear_weight_id:
            first_w_p.append(param)
        elif "bias" in name:
            bias_p.append(param)
        else:
            other_w_p.append(param)

    lr = p["lr"]
    wd = p["weight_decay"]
    groups = [
        {
            "params": scale_p,
            "lr": lr * p["lr_scale_mult"],
            "weight_decay": wd * p["wd_scale_mult"],
            "group": "scale",
        },
        {
            "params": token_p,
            "lr": lr * p["token_lr_factor"],
            "weight_decay": wd,
            "group": "tokenizer",
        },
        {
            "params": first_w_p,
            "lr": lr * p["first_layer_lr_factor"],
            "weight_decay": wd * p["first_layer_wd_factor"],
            "group": "first_w",
        },
        {
            "params": other_w_p,
            "lr": lr,
            "weight_decay": wd,
            "group": "other_w",
        },
        {
            "params": bias_p,
            "lr": lr * p["lr_bias_mult"],
            "weight_decay": wd * p["wd_bias_mult"],
            "group": "bias",
        },
    ]
    return [g for g in groups if g["params"]]


def smooth_ce_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    ls: float = 0.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    n_classes = y_pred.size(1)
    y_smooth = torch.full_like(y_pred, ls / n_classes)
    y_smooth.scatter_(1, y_true.unsqueeze(1), 1.0 - ls + ls / n_classes)
    per_sample_loss = -(y_smooth * torch.log(y_pred.clamp(1e-15, 1))).sum(dim=1)
    if class_weights is not None:
        sample_weights = class_weights[y_true]
        return (per_sample_loss * sample_weights).sum() / sample_weights.sum()
    return per_sample_loss.mean()


class RealMLP_TD_Classifier(BaseEstimator):
    def __init__(self, **kwargs):
        self.params = {**base_config(), **kwargs}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train,
        X_val: pd.DataFrame,
        y_val,
        cat_col_names: list[str] | None = None,
        ckpt_path: str | Path = "realmlp_ckpt.pth",
        X_test: pd.DataFrame | None = None,
    ):
        p = self.params
        dev = torch.device(p["device"] if torch.cuda.is_available() else "cpu")
        verbose = p["verbosity"]
        cat_col_names = cat_col_names or []
        num_col_names = [c for c in X_train.columns if c not in cat_col_names]

        X_tr_num = X_train[num_col_names].values.astype(np.float32)
        X_val_num = X_val[num_col_names].values.astype(np.float32)
        X_tr_cat = X_train[cat_col_names].values.astype(np.int64)
        X_val_cat = X_val[cat_col_names].values.astype(np.int64)
        y_tr = np.asarray(y_train)
        y_v = np.asarray(y_val)

        self.preprocessor_ = NumericalPreprocessor(p["tfms"])
        self.preprocessor_.fit(X_tr_num)
        X_tr_num = self.preprocessor_.transform(X_tr_num)
        X_val_num = self.preprocessor_.transform(X_val_num)

        self.cat_col_names_ = cat_col_names
        self.num_col_names_ = num_col_names
        if cat_col_names:
            all_cat = [X_tr_cat, X_val_cat]
            if X_test is not None:
                all_cat.append(X_test[cat_col_names].values.astype(np.int64))
            cat_dims = (np.concatenate(all_cat, axis=0).max(axis=0) + 1).tolist()
        else:
            cat_dims = []
        self.cat_dims_ = cat_dims

        if cat_dims:
            cat_max = np.array(cat_dims) - 1
            X_tr_cat = np.clip(X_tr_cat, 0, cat_max)
            X_val_cat = np.clip(X_val_cat, 0, cat_max)

        classes = np.unique(y_tr)
        self.classes_ = classes
        weights_np = compute_class_weight(
            class_weight="balanced", classes=classes, y=y_tr
        )
        class_weights = torch.as_tensor(weights_np, dtype=torch.float32, device=dev)

        n_classes = len(classes)
        self.model_ = RealMLP(
            output_dim=n_classes,
            cat_dims=cat_dims,
            n_numerical=X_tr_num.shape[1],
            cfg=p,
        ).to(dev)

        param_groups = get_parameter_groups(self.model_, p)
        for group in param_groups:
            group["lr_base"] = group["lr"]
        optimizer = torch.optim.AdamW(param_groups, betas=(p["mom"], p["sq_mom"]))

        Xtn = torch.as_tensor(X_tr_num, dtype=torch.float32, device=dev)
        Xtc = torch.as_tensor(X_tr_cat, dtype=torch.long, device=dev)
        ytt = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
        Xvn = torch.as_tensor(X_val_num, dtype=torch.float32, device=dev)
        Xvc = torch.as_tensor(X_val_cat, dtype=torch.long, device=dev)

        n_ens = p["n_ens"]
        train_bs = p["train_bs"]
        eval_bs = p["eval_bs"]
        epochs = p["epochs"]
        lr_sched = p["lr_sched"]
        flat_ratio = p["flat_ratio"]
        ema_decay = p["ema_decay"]
        total_steps = max(1, epochs * len(y_tr))
        train_order = np.arange(len(y_tr))

        best_score = -np.inf
        best_epoch = 0
        best_val_probs = None
        ema_state = None
        if ema_decay > 0:
            ema_state = {
                k: v.detach().clone() for k, v in self.model_.state_dict().items()
            }
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        self.ckpt_path_ = ckpt_path

        for epoch in range(epochs):
            self.model_.train()
            for start in range(0, len(y_tr), train_bs):
                progress = (epoch * len(y_tr) + start) / total_steps
                idx_batch = train_order[start : start + train_bs]

                for group in optimizer.param_groups:
                    group["lr"] = apply_schedule(
                        group["lr_base"], progress, lr_sched, flat_ratio
                    )

                optimizer.zero_grad(set_to_none=True)
                y_pred = self.model_(Xtn[idx_batch], Xtc[idx_batch])

                ls_val = apply_schedule(
                    p["ls_eps"], progress, p["ls_eps_sched"], flat_ratio
                )
                drop_val = apply_schedule(
                    p["dropout"], progress, p["p_drop_sched"], flat_ratio
                )
                for dropout_module in self.model_._dropout_modules:
                    dropout_module.p = drop_val

                loss = smooth_ce_loss(
                    ytt[idx_batch].repeat_interleave(n_ens),
                    y_pred.reshape(-1, n_classes),
                    ls=ls_val,
                    class_weights=class_weights,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), p["grad_clip"])
                optimizer.step()

                if ema_state is not None:
                    with torch.no_grad():
                        model_state = self.model_.state_dict()
                        for key, value in model_state.items():
                            if torch.is_floating_point(value):
                                ema_state[key].mul_(ema_decay).add_(
                                    value.detach(), alpha=1.0 - ema_decay
                                )
                            else:
                                ema_state[key].copy_(value)

            np.random.shuffle(train_order)

            self.model_.eval()
            eval_state = None
            live_state = None
            if ema_state is not None:
                live_state = {
                    k: v.detach().clone()
                    for k, v in self.model_.state_dict().items()
                }
                self.model_.load_state_dict(ema_state, strict=True)
                eval_state = {
                    k: v.detach().clone() for k, v in ema_state.items()
                }

            with torch.no_grad():
                val_probs = np.concatenate(
                    [
                        self.model_(Xvn[s : s + eval_bs], Xvc[s : s + eval_bs])
                        .mean(dim=1)
                        .cpu()
                        .numpy()
                        for s in range(0, len(y_v), eval_bs)
                    ],
                    axis=0,
                )
            if live_state is not None:
                self.model_.load_state_dict(live_state, strict=True)

            epoch_score = balanced_accuracy_score(y_v, np.argmax(val_probs, axis=1))
            improved = epoch_score > best_score
            if improved:
                best_score = epoch_score
                best_epoch = epoch + 1
                best_val_probs = val_probs.copy()
                state_src = eval_state if eval_state is not None else self.model_.state_dict()
                torch.save(
                    {k: v.detach().clone() for k, v in state_src.items()}, ckpt_path
                )

            if verbose >= 2:
                marker = " *" if improved else ""
                print(
                    f"  epoch {epoch + 1}/{epochs} "
                    f"score={epoch_score:.5f} best={best_score:.5f} "
                    f"ls={ls_val:.4f} drop={drop_val:.4f}{marker}",
                    flush=True,
                )

            if p["use_early_stopping"]:
                patience = (
                    best_epoch * p["early_stopping_multiplicative_patience"]
                    + p["early_stopping_additive_patience"]
                )
                if (epoch + 1) > patience:
                    if verbose >= 1:
                        print(
                            f"  Early stopping at epoch {epoch + 1} "
                            f"(best epoch {best_epoch})",
                            flush=True,
                        )
                    break

        self.model_.load_state_dict(torch.load(ckpt_path, map_location=dev))
        self.best_score_ = best_score
        self.best_val_probs_ = best_val_probs
        self._dev = dev
        if verbose >= 1:
            print(f"  best score: {best_score:.5f} (epoch {best_epoch})", flush=True)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        eval_bs = self.params["eval_bs"]
        X_num = self.preprocessor_.transform(
            X[self.num_col_names_].values.astype(np.float32)
        )
        X_cat = X[self.cat_col_names_].values.astype(np.int64)
        if len(self.cat_dims_):
            X_cat = np.clip(X_cat, 0, np.array(self.cat_dims_) - 1)
        Xn = torch.as_tensor(X_num, dtype=torch.float32, device=self._dev)
        Xc = torch.as_tensor(X_cat, dtype=torch.long, device=self._dev)
        self.model_.eval()
        with torch.no_grad():
            return np.concatenate(
                [
                    self.model_(Xn[s : s + eval_bs], Xc[s : s + eval_bs])
                    .mean(dim=1)
                    .cpu()
                    .numpy()
                    for s in range(0, len(X_num), eval_bs)
                ],
                axis=0,
            )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def base_config() -> dict:
    return {
        "n_ens": 6,
        "token_dim": 48,
        "n_token_blocks": 2,
        "attention_heads": 4,
        "attention_dropout": 0.06,
        "token_ffn_mult": 2.0,
        "token_ffn_dropout": 0.06,
        "hidden_dims": [512, 384],
        "dropout": 0.055,
        "p_drop_sched": "flat_cos",
        "activation": nn.SiLU,
        "add_front_scale": True,
        "token_lr_factor": 0.65,
        "lr": 0.0085,
        "mom": 0.9,
        "sq_mom": 0.98,
        "lr_sched": "flat_cos",
        "flat_ratio": 0.3,
        "first_layer_lr_factor": 1.0,
        "first_layer_wd_factor": 0.1,
        "lr_scale_mult": 8.0,
        "lr_bias_mult": 0.1,
        "weight_decay": 0.014,
        "wd_scale_mult": 0.1,
        "wd_bias_mult": 0.5,
        "ema_decay": 0.9978,
        "grad_clip": 1.0,
        "ls_eps": 0.035,
        "ls_eps_sched": "cos",
        "tfms": ["median_center", "robust_scale"],
        "epochs": 8,
        "train_bs": 384,
        "eval_bs": 8192,
        "verbosity": 2,
        "use_early_stopping": False,
        "early_stopping_additive_patience": 10,
        "early_stopping_multiplicative_patience": 1,
        "device": "cuda",
        "random_state": 42,
    }


def variant_configs() -> dict[int, dict]:
    base = base_config()
    variants = {
        110: {
            "description": (
                "RealMLP 110 FT: compact 48-dim tokenizer, two attention "
                "blocks, and a balanced RealMLP head."
            ),
            "feature_set": "pasted",
            "updates": {
                "random_state": 9310,
                "n_ens": 6,
                "token_dim": 48,
                "n_token_blocks": 2,
                "attention_heads": 4,
                "attention_dropout": 0.055,
                "token_ffn_mult": 2.0,
                "token_ffn_dropout": 0.055,
                "hidden_dims": [512, 384],
                "dropout": 0.052,
                "token_lr_factor": 0.65,
                "lr": 0.0084,
                "weight_decay": 0.0140,
                "ema_decay": 0.9978,
                "ls_eps": 0.034,
                "tfms": ["median_center", "robust_scale"],
                "epochs": 8,
                "train_bs": 384,
                "eval_bs": 8192,
            },
        },
        111: {
            "description": (
                "RealMLP 111 FT: wider 64-dim tokens with slightly stronger "
                "regularization and slower learning."
            ),
            "feature_set": "pasted",
            "updates": {
                "random_state": 9311,
                "n_ens": 6,
                "token_dim": 64,
                "n_token_blocks": 2,
                "attention_heads": 4,
                "attention_dropout": 0.065,
                "token_ffn_mult": 2.0,
                "token_ffn_dropout": 0.060,
                "hidden_dims": [640, 448],
                "dropout": 0.056,
                "token_lr_factor": 0.58,
                "lr": 0.0076,
                "weight_decay": 0.0155,
                "ema_decay": 0.9980,
                "ls_eps": 0.036,
                "tfms": ["median_center", "robust_scale"],
                "epochs": 8,
                "train_bs": 320,
                "eval_bs": 8192,
            },
        },
        112: {
            "description": (
                "RealMLP 112 FT: deeper three-block 48-dim tokenizer with "
                "six attention heads for a different token interaction pattern."
            ),
            "feature_set": "pasted",
            "updates": {
                "random_state": 9312,
                "n_ens": 5,
                "token_dim": 48,
                "n_token_blocks": 3,
                "attention_heads": 6,
                "attention_dropout": 0.060,
                "token_ffn_mult": 2.5,
                "token_ffn_dropout": 0.060,
                "hidden_dims": [576, 384],
                "dropout": 0.048,
                "p_drop_sched": "flat_cos",
                "token_lr_factor": 0.62,
                "lr": 0.0080,
                "weight_decay": 0.0148,
                "ema_decay": 0.99785,
                "ls_eps": 0.032,
                "tfms": ["median_center", "robust_scale"],
                "epochs": 8,
                "train_bs": 384,
                "eval_bs": 8192,
            },
        },
        113: {
            "description": (
                "RealMLP 113 FT: 72-dim tokens and smooth-clipped numerical "
                "features for a higher-capacity but regularized model."
            ),
            "feature_set": "pasted",
            "updates": {
                "random_state": 9313,
                "n_ens": 5,
                "token_dim": 72,
                "n_token_blocks": 2,
                "attention_heads": 6,
                "attention_dropout": 0.070,
                "token_ffn_mult": 2.0,
                "token_ffn_dropout": 0.065,
                "hidden_dims": [704, 512],
                "dropout": 0.060,
                "p_drop_sched": "flat_cos",
                "token_lr_factor": 0.52,
                "lr": 0.0068,
                "weight_decay": 0.0165,
                "ema_decay": 0.9981,
                "ls_eps": 0.038,
                "tfms": ["median_center", "robust_scale", "smooth_clip"],
                "epochs": 9,
                "train_bs": 256,
                "eval_bs": 8192,
            },
        },
        114: {
            "description": (
                "RealMLP 114 FT: 64-dim, eight-head, three-block tokenizer "
                "with a narrower MLP head for ensemble diversity."
            ),
            "feature_set": "pasted",
            "updates": {
                "random_state": 9314,
                "n_ens": 6,
                "token_dim": 64,
                "n_token_blocks": 3,
                "attention_heads": 8,
                "attention_dropout": 0.075,
                "token_ffn_mult": 1.75,
                "token_ffn_dropout": 0.070,
                "hidden_dims": [512, 512, 320],
                "dropout": 0.058,
                "p_drop_sched": "flat_cos",
                "token_lr_factor": 0.55,
                "lr_scale_mult": 9.5,
                "lr": 0.0072,
                "weight_decay": 0.0158,
                "ema_decay": 0.9980,
                "ls_eps": 0.034,
                "tfms": ["median_center", "robust_scale", "smooth_clip"],
                "epochs": 9,
                "train_bs": 320,
                "eval_bs": 8192,
            },
        },
    }
    out: dict[int, dict] = {}
    for variant_id, spec in variants.items():
        cfg = deepcopy(base)
        cfg.update(spec["updates"])
        out[variant_id] = {
            "name": f"realmlp_{variant_id}",
            "description": spec["description"],
            "feature_set": spec["feature_set"],
            "config": cfg,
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
        test = test.sample(
            n=min(max(sample_rows // 2, 1000), len(test)), random_state=42
        ).sort_values(ID)
        print(f"Using sample rows: train={len(train)} test={len(test)}", flush=True)
    return train, test


def build_features(train: pd.DataFrame, test: pd.DataFrame, feature_set: str):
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
    important_combos = [
        ("alpha_cat_", "delta_cat_"),
        ("u_cat_", "z_cat_"),
    ]
    important_combos = sorted(important_combos)

    def feature_engineering(df: pd.DataFrame, fit: bool = False):
        df = df.copy()
        df["_g_/_redshift"] = (df["g"] / (df["redshift"] + 1e-6)).astype("float32")
        df["_i_/_redshift"] = (df["i"] / (df["redshift"] + 1e-6)).astype("float32")
        df["_Distance_Modulus"] = (
            6.0 * np.log10(np.abs(df["redshift"]) + 1e-6)
        ).astype("float32")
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
        new_num_cols = [col for col in df.columns if col.startswith("_")]
        return df, new_cat_cols, new_num_cols, combo_names

    X, new_cat_cols, new_num_cols, combo_names = feature_engineering(X, fit=True)
    X_test, _, _, combo_names = feature_engineering(X_test, fit=False)
    cat_cols += new_cat_cols
    num_cols += new_num_cols
    cat_cols = sorted(cat_cols)
    X = X.reindex(sorted(X.columns), axis=1)
    X_test = X_test.reindex(sorted(X_test.columns), axis=1)

    print(f"X shape: {X.shape}  X_test shape: {X_test.shape}", flush=True)
    print(
        f"feature_set={feature_set} cat_cols={len(cat_cols)} "
        f"num_cols={len(num_cols)} combo_names={combo_names}",
        flush=True,
    )
    return X, y, X_test, train_id, test_id, cat_cols, combo_names


def metric(y_true, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, np.argmax(probs, axis=1))


def run_variant(
    variant_id: int,
    spec: dict,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    train_id: pd.Series,
    test_id: pd.Series,
    cat_cols: list[str],
    combo_names: list[str],
    folds: int,
    root: Path,
    no_save: bool = False,
) -> dict:
    cfg = deepcopy(spec["config"])
    seed = int(cfg["random_state"])
    seed_everything(seed)

    name = spec["name"]
    print("=" * 72, flush=True)
    print(f"Variant {variant_id}: {name}", flush=True)
    print(spec["description"], flush=True)
    print(f"Config: {json.dumps(serializable_config(cfg), sort_keys=True)}", flush=True)
    print("=" * 72, flush=True)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_preds = np.zeros((len(X), len(CLASS_NAMES)), dtype=np.float32)
    test_preds = np.zeros((len(X_test), len(CLASS_NAMES)), dtype=np.float32)
    fold_scores = []
    start_time = time.time()

    ckpt_dir = root / "artifacts" / "realmlp" / "tmp_ckpts" / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr = X.iloc[tr_idx].copy()
        X_val = X.iloc[val_idx].copy()
        X_tst = X_test.copy()

        te_cols = combo_names
        encoder = TargetEncoder(
            cv=folds, smooth="auto", shuffle=True, random_state=seed
        )
        tr_enc = encoder.fit_transform(X_tr[te_cols], y.iloc[tr_idx])
        val_enc = encoder.transform(X_val[te_cols])
        tst_enc = encoder.transform(X_tst[te_cols])

        te_names = [
            f"_{col}TE_class{cls}"
            for col in te_cols
            for cls in range(len(CLASS_NAMES))
        ]
        X_tr[te_names] = tr_enc
        X_val[te_names] = val_enc
        X_tst[te_names] = tst_enc

        if fold == 1:
            print(f"len(FEATURES): {len(X_tr.columns)}", flush=True)
        print(f"Fold {fold}/{folds}", flush=True)

        model = RealMLP_TD_Classifier(**cfg)
        model.fit(
            X_tr,
            y.iloc[tr_idx],
            X_val,
            y.iloc[val_idx],
            cat_col_names=cat_cols,
            ckpt_path=ckpt_dir / f"{name}_fold{fold}.pth",
            X_test=X_tst,
        )
        oof_preds[val_idx] = model.best_val_probs_
        test_preds += model.predict_proba(X_tst).astype(np.float32) / folds

        fold_score = metric(y.iloc[val_idx], oof_preds[val_idx])
        fold_scores.append(fold_score)
        print(f"Fold {fold} score: {fold_score:.6f}", flush=True)

        del model, X_tr, X_val, X_tst
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cv_score = metric(y, oof_preds)
    elapsed = time.time() - start_time
    print(f"Overall OOF score: {cv_score:.6f}", flush=True)
    print(f"Elapsed seconds: {elapsed:.1f}", flush=True)

    meta = {
        "variant_id": variant_id,
        "name": name,
        "description": spec["description"],
        "cv_score": float(cv_score),
        "fold_scores": [float(s) for s in fold_scores],
        "folds": folds,
        "elapsed_seconds": float(elapsed),
        "config": serializable_config(cfg),
        "class_names": CLASS_NAMES,
        "feature_engineering": spec["feature_set"],
    }

    if no_save:
        meta["accepted"] = False
        meta["save_dir"] = None
        cleanup_ckpts(ckpt_dir)
        return meta

    meta["accepted"] = True
    meta["best_cv_before"] = None
    save_outputs(root, name, oof_preds, test_preds, test_id, meta)
    cleanup_ckpts(ckpt_dir)
    return meta


def save_outputs(
    root: Path,
    name: str,
    oof_preds: np.ndarray,
    test_preds: np.ndarray,
    test_id: pd.Series,
    meta: dict,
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


def cleanup_ckpts(ckpt_dir: Path) -> None:
    if not ckpt_dir.exists():
        return
    for path in ckpt_dir.glob("*.pth"):
        path.unlink(missing_ok=True)
    try:
        ckpt_dir.rmdir()
    except OSError:
        pass


def serializable_config(cfg: dict) -> dict:
    out = {}
    for key, value in cfg.items():
        if isinstance(value, type) and issubclass(value, nn.Module):
            out[key] = value.__name__
        else:
            out[key] = value
    return out


def parse_variants(raw: str, available: dict[int, dict]) -> list[int]:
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
    here = Path(__file__).resolve().parent
    for candidate in [here, here.parent, Path.cwd(), Path.cwd().parent]:
        if (candidate / "input" / "train.csv").exists() or (candidate / "input").exists():
            return candidate
    return here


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
    parser.add_argument("--variants", default="110,111,112,113,114", help="Comma list or 'all'.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--device", default=None, choices=[None, "cuda", "cpu"])
    parser.add_argument("--verbosity", type=int, default=None)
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

    print(f"PyTorch version: {torch.__version__}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    elif args.device != "cpu":
        raise RuntimeError(
            "CUDA is not available. Refusing to start full RealMLP training on CPU. "
            "Restart Windows/WSL or run with --device cpu only for a small smoke test."
        )

    train, test = load_data(data_dir, sample_rows=args.sample_rows)

    for variant_id in variant_ids:
        spec = deepcopy(available[variant_id])
        feature_set = spec["feature_set"]
        print(f"\nBuilding features for variant {variant_id}: {feature_set}", flush=True)
        X, y, X_test, train_id, test_id, cat_cols, combo_names = build_features(
            train, test, feature_set=feature_set
        )
        if args.epochs_override is not None:
            spec["config"]["epochs"] = args.epochs_override
        if args.device is not None:
            spec["config"]["device"] = args.device
        if args.verbosity is not None:
            spec["config"]["verbosity"] = args.verbosity

        run_variant(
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

        del X, y, X_test, train_id, test_id, cat_cols, combo_names
        gc.collect()


if __name__ == "__main__":
    main()
