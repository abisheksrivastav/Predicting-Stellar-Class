#!/usr/bin/env python
"""Train RealMLP 58-60 candidates for Playground Series S6E6.

This batch adds stronger fold-safe feature engineering on top of the earlier
RealMLP variants: broader target encoding, PCA components and KNN class/density
features. KNN train features are generated with inner OOF splits to avoid target
leakage.

Local accepted outputs:
  artifacts/oof/oof_realmlp_{58..60}.npy
  artifacts/test/test_pred_realmlp_{58..60}.npy

Kaggle accepted outputs:
  /kaggle/working/oof_realmlp_{58..60}.npy
  /kaggle/working/test_pred_realmlp_{58..60}.npy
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
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler, TargetEncoder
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


class CategoricalFeatureLayer(nn.Module):
    def __init__(
        self,
        n_ens: int,
        cat_dims: list[int],
        embed_dim: int = 8,
        onehot_thresh: int = 8,
    ):
        super().__init__()
        self.n_ens = n_ens
        self.cat_dims = cat_dims
        self.onehot_features: list[int] = []
        self.embed_layers = nn.ModuleList()
        self._embed_feature_indices: list[int] = []

        for i, dim in enumerate(cat_dims):
            if dim <= onehot_thresh:
                self.onehot_features.append(i)
            else:
                emb = nn.ModuleList(
                    [nn.Embedding(dim, embed_dim) for _ in range(n_ens)]
                )
                self.embed_layers.append(emb)
                self._embed_feature_indices.append(i)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_ens, _ = x.shape
        features: list[torch.Tensor] = []

        if self.onehot_features:
            onehot_x = x[:, :, self.onehot_features]
            onehot_dims = [self.cat_dims[i] for i in self.onehot_features]
            total_oh = sum(onehot_dims)
            encoded = torch.zeros(batch_size, n_ens, total_oh, device=x.device)
            start = 0
            for idx, dim in enumerate(onehot_dims):
                pos = onehot_x[:, :, idx : idx + 1].long()
                encoded.scatter_(2, pos + start, 1.0)
                start += dim
            features.append(encoded)

        for emb_list, feat_idx in zip(self.embed_layers, self._embed_feature_indices):
            feat_embs = []
            for model_idx in range(self.n_ens):
                indices = x[:, model_idx, feat_idx : feat_idx + 1].long()
                feat_embs.append(emb_list[model_idx](indices))
            features.append(torch.cat(feat_embs, dim=1))

        if not features:
            return torch.empty(batch_size, n_ens, 0, device=x.device)
        return torch.cat(features, dim=2)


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
        x = torch.einsum("bki,kio->bko", x, self.weight) / math.sqrt(self.in_features)
        if self.bias is not None:
            x = x + self.bias
        return x


class PBLDEmbedding(nn.Module):
    """Periodic Basis with Learned Decay embedding for numerical features."""

    def __init__(
        self,
        n_ens: int,
        n_features: int,
        hidden_dim: int = 16,
        out_dim: int = 4,
        freq_scale: float = 0.1,
        activation=nn.GELU,
    ):
        super().__init__()
        self.n_ens = n_ens
        self.n_features = n_features
        self.out_dim = out_dim
        self.w1 = nn.Parameter(torch.randn(n_ens, n_features, hidden_dim) * freq_scale)
        self.b1 = nn.Parameter(torch.randn(n_ens, n_features, hidden_dim))
        self.w2 = nn.Parameter(
            torch.randn(n_ens, n_features, hidden_dim, out_dim - 1)
            / math.sqrt(hidden_dim)
        )
        self.b2 = nn.Parameter(torch.zeros(n_ens, n_features, out_dim - 1))
        self.act = activation()
        nn.init.uniform_(self.b1, -math.pi, math.pi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        periodic = torch.cos(
            2
            * math.pi
            * (x.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0))
        )
        transformed = self.act(
            torch.einsum("bkfh,kfhd->bkfd", periodic, self.w2)
            + self.b2.unsqueeze(0)
        )
        feat = torch.cat([x.unsqueeze(-1), transformed], dim=-1)
        return feat.flatten(start_dim=2)


class RealMLP(nn.Module):
    def __init__(self, output_dim: int, cat_dims: list[int], n_numerical: int, cfg: dict):
        super().__init__()
        n_ens = cfg["n_ens"]
        embed_dim = cfg["embed_dim"]
        self.n_ens = n_ens

        self.cate = CategoricalFeatureLayer(
            n_ens=n_ens,
            cat_dims=cat_dims,
            embed_dim=embed_dim,
            onehot_thresh=cfg["onehot_thresh"],
        )
        self.num_embed = PBLDEmbedding(
            n_ens=n_ens,
            n_features=n_numerical,
            hidden_dim=cfg["pbld_hidden_dim"],
            out_dim=cfg["pbld_out_dim"],
            freq_scale=cfg["pbld_freq_scale"],
            activation=cfg["pbld_activation"],
        )

        num_emb_dim = n_numerical * cfg["pbld_out_dim"]
        cat_emb_dim = sum(
            c if c <= cfg["onehot_thresh"] else embed_dim for c in cat_dims
        )
        total_dim = num_emb_dim + cat_emb_dim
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
        x_num = x_num.unsqueeze(1).expand(-1, self.n_ens, -1)
        x_cat = x_cat.unsqueeze(1).expand(-1, self.n_ens, -1)
        x_num = self.num_embed(x_num)
        x_cat = self.cate(x_cat)
        combined = torch.cat([x_num, x_cat], dim=2)
        x = self.hidden(combined)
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
    scale_p, pbld_p, first_w_p, other_w_p, bias_p = [], [], [], [], []

    for name, param in model.named_parameters():
        if "num_embed" in name:
            pbld_p.append(param)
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
            "params": pbld_p,
            "lr": lr * p["pbld_lr_factor"],
            "weight_decay": wd,
            "group": "pbld",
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
        "n_ens": 8,
        "embed_dim": 8,
        "onehot_thresh": 8,
        "hidden_dims": [512, 512, 512],
        "dropout": 0.06,
        "p_drop_sched": "expm4t",
        "activation": nn.SiLU,
        "add_front_scale": True,
        "pbld_hidden_dim": 20,
        "pbld_out_dim": 5,
        "pbld_freq_scale": 5.0,
        "pbld_activation": nn.PReLU,
        "pbld_lr_factor": 0.093,
        "lr": 0.01,
        "mom": 0.9,
        "sq_mom": 0.98,
        "lr_sched": "flat_cos",
        "flat_ratio": 0.3,
        "first_layer_lr_factor": 1.0,
        "first_layer_wd_factor": 0.1,
        "lr_scale_mult": 10.0,
        "lr_bias_mult": 0.1,
        "weight_decay": 0.013,
        "wd_scale_mult": 0.1,
        "wd_bias_mult": 0.5,
        "ema_decay": 0.997875,
        "grad_clip": 1.2,
        "ls_eps": 0.04,
        "ls_eps_sched": "cos",
        "tfms": ["median_center", "robust_scale"],
        "epochs": 6,
        "train_bs": 256,
        "eval_bs": 10240,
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
        58: {
            "description": (
                "RealMLP 58: color-rich features with broad target encoding, "
                "PCA components and moderate fold-safe KNN features."
            ),
            "feature_set": "color_rich",
            "updates": {
                "random_state": 7058,
                "n_ens": 8,
                "embed_dim": 12,
                "onehot_thresh": 12,
                "hidden_dims": [768, 640, 512],
                "dropout": 0.045,
                "p_drop_sched": "flat_cos",
                "pbld_hidden_dim": 28,
                "pbld_out_dim": 6,
                "pbld_freq_scale": 3.75,
                "pbld_lr_factor": 0.070,
                "lr": 0.0075,
                "weight_decay": 0.0160,
                "ls_eps": 0.030,
                "tfms": ["median_center", "robust_scale", "smooth_clip"],
                "epochs": 10,
                "train_bs": 256,
                "eval_bs": 8192,
                "target_encode_max_cols": 22,
                "te_smooth": "auto",
                "pca_components": 8,
                "knn_enabled": True,
                "knn_neighbors": 48,
                "knn_inner_folds": 3,
                "knn_ref_rows": 80000,
            },
        },
        59: {
            "description": (
                "RealMLP 59: redshift-rich interactions with stronger TE, "
                "10 PCA components and distance-weighted KNN probabilities."
            ),
            "feature_set": "redshift_rich",
            "updates": {
                "random_state": 7059,
                "n_ens": 8,
                "embed_dim": 11,
                "onehot_thresh": 12,
                "hidden_dims": [768, 768, 384],
                "dropout": 0.055,
                "p_drop_sched": "flat_cos",
                "pbld_hidden_dim": 32,
                "pbld_out_dim": 6,
                "pbld_freq_scale": 4.25,
                "pbld_lr_factor": 0.065,
                "lr": 0.0070,
                "weight_decay": 0.0170,
                "ls_eps": 0.035,
                "tfms": ["median_center", "robust_scale", "smooth_clip"],
                "epochs": 11,
                "train_bs": 256,
                "eval_bs": 8192,
                "target_encode_max_cols": 28,
                "te_smooth": "auto",
                "pca_components": 10,
                "knn_enabled": True,
                "knn_neighbors": 64,
                "knn_inner_folds": 3,
                "knn_ref_rows": 120000,
            },
        },
        60: {
            "description": (
                "RealMLP 60: widest color/redshift/flux feature set with "
                "extra target encoding, PCA and a larger KNN reference set."
            ),
            "feature_set": "wide_pbld",
            "updates": {
                "random_state": 7060,
                "n_ens": 6,
                "embed_dim": 12,
                "onehot_thresh": 12,
                "hidden_dims": [896, 640, 448],
                "dropout": 0.060,
                "p_drop_sched": "flat_cos",
                "pbld_hidden_dim": 28,
                "pbld_out_dim": 7,
                "pbld_freq_scale": 3.5,
                "pbld_lr_factor": 0.060,
                "lr": 0.0068,
                "weight_decay": 0.0180,
                "ls_eps": 0.040,
                "tfms": ["median_center", "robust_scale", "smooth_clip"],
                "epochs": 11,
                "train_bs": 192,
                "eval_bs": 8192,
                "target_encode_max_cols": 34,
                "te_smooth": "auto",
                "pca_components": 12,
                "knn_enabled": True,
                "knn_neighbors": 96,
                "knn_inner_folds": 3,
                "knn_ref_rows": 140000,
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
    mag_cols = ["u", "g", "r", "i", "z"]
    adjacent_pairs = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]
    color_pairs = adjacent_pairs + [("u", "r"), ("u", "i"), ("u", "z"), ("g", "i"), ("g", "z"), ("r", "z")]
    if feature_set == "notebook_plus":
        color_pairs = [("u", "g"), ("g", "r"), ("i", "z"), ("g", "i"), ("r", "z")]
    important_combos = [
        ("alpha_cat_", "delta_cat_"),
        ("u_cat_", "z_cat_"),
        ("spectral_type", "galaxy_population"),
        ("redshift_128_quantile_bin_", "_g-r_64_quantile_bin_"),
        ("galaxy_population", "redshift_128_quantile_bin_"),
    ]
    if feature_set in {"color_rich", "flux_proxy", "wide_pbld"}:
        important_combos += [
            ("spectral_type", "_u-z_64_quantile_bin_"),
            ("_g-r_64_quantile_bin_", "_u-z_64_quantile_bin_"),
        ]
    if feature_set in {"redshift_rich", "wide_pbld"}:
        important_combos += [
            ("redshift_256_quantile_bin_", "_redshift_x_g-r_64_quantile_bin_"),
            ("galaxy_population", "_redshift_x_u-z_64_quantile_bin_"),
        ]
    if feature_set == "sky_rich":
        important_combos += [
            ("alpha_128_quantile_bin_", "delta_128_quantile_bin_"),
            ("spectral_type", "_abs_delta_64_quantile_bin_"),
        ]
    important_combos = sorted(important_combos)

    def feature_engineering(df: pd.DataFrame, fit: bool = False):
        df = df.copy()
        redshift_safe = df["redshift"].replace(0, np.nan).fillna(1e-6)
        one_plus_z = (1.0 + df["redshift"]).replace(0, np.nan).fillna(1e-6)
        df["_g_/_redshift"] = (df["g"] / redshift_safe).astype("float32")
        df["_i_/_redshift"] = (df["i"] / redshift_safe).astype("float32")
        df["_r_/_redshift"] = (df["r"] / redshift_safe).astype("float32")
        df["_z_/_redshift"] = (df["z"] / redshift_safe).astype("float32")
        df["_g_/_1plus_redshift"] = (df["g"] / one_plus_z).astype("float32")
        df["_r_/_1plus_redshift"] = (df["r"] / one_plus_z).astype("float32")
        df["_i_/_1plus_redshift"] = (df["i"] / one_plus_z).astype("float32")
        for a, b in color_pairs:
            df[f"_{a}-{b}"] = (df[a] - df[b]).astype("float32")
        if "_g-r" not in df.columns:
            df["_g-r"] = (df["g"] - df["r"]).astype("float32")
        if "_u-z" not in df.columns:
            df["_u-z"] = (df["u"] - df["z"]).astype("float32")

        mag = df[mag_cols].astype("float32")
        adj_colors = pd.DataFrame(
            {
                "_u-g": df["u"] - df["g"],
                "_g-r": df["g"] - df["r"],
                "_r-i": df["r"] - df["i"],
                "_i-z": df["i"] - df["z"],
            },
            index=df.index,
        ).astype("float32")
        df["_ugriz_mean"] = mag.mean(axis=1).astype("float32")
        df["_ugriz_std"] = mag.std(axis=1).fillna(0).astype("float32")
        df["_ugriz_min"] = mag.min(axis=1).astype("float32")
        df["_ugriz_max"] = mag.max(axis=1).astype("float32")
        df["_ugriz_range"] = (df["_ugriz_max"] - df["_ugriz_min"]).astype("float32")
        df["_adj_color_mean"] = adj_colors.mean(axis=1).astype("float32")
        df["_adj_color_std"] = adj_colors.std(axis=1).fillna(0).astype("float32")
        df["_redshift_x_ugriz_mean"] = (
            df["redshift"] * df["_ugriz_mean"]
        ).astype("float32")
        df["_redshift_x_g-r"] = (df["redshift"] * df["_g-r"]).astype("float32")
        df["_redshift_x_u-z"] = (df["redshift"] * df["_u-z"]).astype("float32")

        if feature_set in {"redshift_rich", "wide_pbld"}:
            df["_log1p_redshift"] = np.log1p(np.maximum(df["redshift"], 0)).astype("float32")
            df["_sqrt_redshift"] = np.sqrt(np.maximum(df["redshift"], 0)).astype("float32")
            df["_redshift_sq"] = (df["redshift"] ** 2).astype("float32")
            df["_redshift_x_ugriz_range"] = (
                df["redshift"] * df["_ugriz_range"]
            ).astype("float32")
            df["_redshift_x_adj_color_mean"] = (
                df["redshift"] * df["_adj_color_mean"]
            ).astype("float32")

        if feature_set in {"flux_proxy", "wide_pbld"}:
            flux = np.power(10.0, -0.4 * mag).astype("float32")
            flux_sum = flux.sum(axis=1).replace(0, np.nan).fillna(1e-12)
            df["_flux_u"] = flux["u"].astype("float32")
            df["_flux_g"] = flux["g"].astype("float32")
            df["_flux_r"] = flux["r"].astype("float32")
            df["_flux_i"] = flux["i"].astype("float32")
            df["_flux_z"] = flux["z"].astype("float32")
            df["_flux_sum"] = flux_sum.astype("float32")
            df["_flux_g_frac"] = (flux["g"] / flux_sum).astype("float32")
            df["_flux_r_frac"] = (flux["r"] / flux_sum).astype("float32")
            df["_flux_i_frac"] = (flux["i"] / flux_sum).astype("float32")
            df["_flux_z_frac"] = (flux["z"] / flux_sum).astype("float32")

        alpha_rad = np.deg2rad(df["alpha"].astype("float32"))
        delta_rad = np.deg2rad(df["delta"].astype("float32"))
        df["_alpha_sin"] = np.sin(alpha_rad).astype("float32")
        df["_alpha_cos"] = np.cos(alpha_rad).astype("float32")
        df["_delta_sin"] = np.sin(delta_rad).astype("float32")
        df["_delta_cos"] = np.cos(delta_rad).astype("float32")
        df["_abs_delta"] = np.abs(df["delta"]).astype("float32")
        if feature_set in {"sky_rich", "wide_pbld"}:
            df["_alpha_x_delta"] = (df["alpha"] * df["delta"]).astype("float32")
            df["_sin_alpha_x_cos_delta"] = (
                df["_alpha_sin"] * df["_delta_cos"]
            ).astype("float32")
            df["_cos_alpha_x_cos_delta"] = (
                df["_alpha_cos"] * df["_delta_cos"]
            ).astype("float32")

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
            floored = np.floor(df[col])
            if fit:
                codes, uniques = pd.factorize(floored, sort=False)
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = floored.map(code_map).fillna(-1).astype("int32")
            df[cat_name] = codes
            df[cat_name] = df[cat_name].astype("category")

        bin_config = {
            "delta": [100, 500],
            "alpha": [128],
            "redshift": [64, 128, 256],
            "_g-r": [64],
            "_u-z": [64],
            "_ugriz_mean": [64],
            "_ugriz_range": [64],
        }
        if feature_set == "notebook_plus":
            bin_config = {"delta": [100, 500], "redshift": [128], "_g-r": [64]}
        if feature_set in {"redshift_rich", "wide_pbld"}:
            bin_config.update(
                {
                    "_redshift_x_g-r": [64],
                    "_redshift_x_u-z": [64],
                    "_redshift_x_ugriz_range": [64],
                    "_log1p_redshift": [64],
                }
            )
        if feature_set == "sky_rich":
            bin_config.update({"delta": [128, 512], "_abs_delta": [64]})
        if feature_set in {"flux_proxy", "wide_pbld"}:
            bin_config.update({"_flux_sum": [64], "_flux_g_frac": [64], "_flux_r_frac": [64]})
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
        f"feature_set={feature_set} cat_cols={len(cat_cols)} num_cols={len(num_cols)} combo_names={combo_names}",
        flush=True,
    )
    return X, y, X_test, train_id, test_id, cat_cols, combo_names


def metric(y_true, probs: np.ndarray) -> float:
    return balanced_accuracy_score(y_true, np.argmax(probs, axis=1))


def select_target_encoding_cols(
    X: pd.DataFrame, combo_names: list[str], cfg: dict
) -> list[str]:
    max_cols = cfg.get("target_encode_max_cols")
    if not max_cols:
        return combo_names

    cat_like = X.select_dtypes(include=["category"]).columns.tolist()
    chosen: list[str] = []

    def add(col: str) -> None:
        if col in X.columns and col not in chosen:
            chosen.append(col)

    for col in combo_names:
        add(col)
    for col in ("spectral_type", "galaxy_population"):
        add(col)
    for col in cat_like:
        if "_bin_" in col:
            add(col)
    for col in cat_like:
        if col.endswith("_"):
            add(col)
    for col in cat_like:
        add(col)
    return chosen[: int(max_cols)]


def numeric_cols_for_meta(X: pd.DataFrame, cat_cols: list[str]) -> list[str]:
    cat_set = set(cat_cols)
    return [
        col
        for col in X.columns
        if col not in cat_set and pd.api.types.is_numeric_dtype(X[col])
    ]


def to_float_matrix(X: pd.DataFrame, cols: list[str]) -> np.ndarray:
    mat = X[cols].to_numpy(dtype=np.float32, copy=True)
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)


def add_pca_features(
    X_tr: pd.DataFrame,
    X_val: pd.DataFrame,
    X_tst: pd.DataFrame,
    cat_cols: list[str],
    cfg: dict,
    seed: int,
) -> list[str]:
    n_components = int(cfg.get("pca_components") or 0)
    if n_components <= 0:
        return []

    source_cols = numeric_cols_for_meta(X_tr, cat_cols)
    n_components = min(n_components, len(source_cols), max(1, len(X_tr) - 1))
    if n_components <= 0:
        return []

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(to_float_matrix(X_tr, source_cols))
    pca = PCA(n_components=n_components, random_state=seed)
    tr_pca = pca.fit_transform(X_tr_scaled).astype(np.float32)
    val_pca = pca.transform(scaler.transform(to_float_matrix(X_val, source_cols))).astype(
        np.float32
    )
    tst_pca = pca.transform(scaler.transform(to_float_matrix(X_tst, source_cols))).astype(
        np.float32
    )

    pca_cols = [f"_pca_{i:02d}" for i in range(n_components)]
    for i, col in enumerate(pca_cols):
        X_tr[col] = tr_pca[:, i]
        X_val[col] = val_pca[:, i]
        X_tst[col] = tst_pca[:, i]
    return pca_cols


def stratified_reference_indices(
    y: np.ndarray, max_rows: int | None, seed: int
) -> np.ndarray:
    n_rows = len(y)
    if not max_rows or n_rows <= max_rows:
        return np.arange(n_rows)

    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_class = max(1, max_rows // len(classes))
    chosen_parts = []
    chosen_mask = np.zeros(n_rows, dtype=bool)
    for cls in classes:
        cls_idx = np.flatnonzero(y == cls)
        take = min(len(cls_idx), per_class)
        picked = rng.choice(cls_idx, size=take, replace=False)
        chosen_parts.append(picked)
        chosen_mask[picked] = True

    chosen = np.concatenate(chosen_parts) if chosen_parts else np.array([], dtype=int)
    remaining = max_rows - len(chosen)
    if remaining > 0:
        pool = np.flatnonzero(~chosen_mask)
        if len(pool):
            extra = rng.choice(pool, size=min(remaining, len(pool)), replace=False)
            chosen = np.concatenate([chosen, extra])
    return np.sort(chosen)


def fit_knn_features(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_query: np.ndarray,
    n_neighbors: int,
    ref_rows: int | None,
    seed: int,
) -> np.ndarray:
    ref_idx = stratified_reference_indices(y_fit, ref_rows, seed)
    k = max(1, min(int(n_neighbors), len(ref_idx)))
    knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
    knn.fit(X_fit[ref_idx], y_fit[ref_idx])

    raw_probs = knn.predict_proba(X_query)
    probs = np.zeros((len(X_query), len(CLASS_NAMES)), dtype=np.float32)
    for src_idx, cls in enumerate(knn.classes_):
        probs[:, int(cls)] = raw_probs[:, src_idx]

    dists, _ = knn.kneighbors(X_query, n_neighbors=k, return_distance=True)
    dist_stats = np.column_stack(
        [dists[:, 0], dists.mean(axis=1), dists.std(axis=1)]
    ).astype(np.float32)
    return np.hstack([probs, dist_stats]).astype(np.float32)


def select_knn_source_cols(X: pd.DataFrame, pca_cols: list[str]) -> list[str]:
    preferred = [
        "alpha",
        "delta",
        "u",
        "g",
        "r",
        "i",
        "z",
        "redshift",
        "_g-r",
        "_u-z",
        "_ugriz_mean",
        "_ugriz_range",
        "_redshift_x_g-r",
        "_redshift_x_u-z",
        "_log1p_redshift",
        "_flux_sum",
        "_flux_g_frac",
        "_flux_r_frac",
    ] + pca_cols
    return [
        col
        for col in preferred
        if col in X.columns and pd.api.types.is_numeric_dtype(X[col])
    ]


def add_knn_features(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    X_tst: pd.DataFrame,
    pca_cols: list[str],
    cfg: dict,
    seed: int,
) -> list[str]:
    if not cfg.get("knn_enabled", False):
        return []

    source_cols = select_knn_source_cols(X_tr, pca_cols)
    if not source_cols:
        return []

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(to_float_matrix(X_tr, source_cols)).astype(np.float32)
    Xval = scaler.transform(to_float_matrix(X_val, source_cols)).astype(np.float32)
    Xtst = scaler.transform(to_float_matrix(X_tst, source_cols)).astype(np.float32)
    y_arr = np.asarray(y_tr)

    n_neighbors = int(cfg.get("knn_neighbors", 64))
    ref_rows = int(cfg.get("knn_ref_rows", 120000))
    inner_folds = int(cfg.get("knn_inner_folds", 3))
    class_counts = np.bincount(y_arr, minlength=len(CLASS_NAMES))
    min_class_count = int(class_counts[class_counts > 0].min())
    if min_class_count < 2:
        return []
    inner_folds = min(inner_folds, min_class_count)

    tr_knn = np.zeros((len(X_tr), len(CLASS_NAMES) + 3), dtype=np.float32)
    inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 31)
    for inner_idx, (fit_idx, hold_idx) in enumerate(inner.split(Xtr, y_arr), 1):
        tr_knn[hold_idx] = fit_knn_features(
            Xtr[fit_idx],
            y_arr[fit_idx],
            Xtr[hold_idx],
            n_neighbors=n_neighbors,
            ref_rows=ref_rows,
            seed=seed + 100 * inner_idx,
        )

    val_knn = fit_knn_features(
        Xtr, y_arr, Xval, n_neighbors=n_neighbors, ref_rows=ref_rows, seed=seed + 997
    )
    tst_knn = fit_knn_features(
        Xtr, y_arr, Xtst, n_neighbors=n_neighbors, ref_rows=ref_rows, seed=seed + 1997
    )

    knn_cols = [f"_knn_p_{name}" for name in CLASS_NAMES] + [
        "_knn_d_min",
        "_knn_d_mean",
        "_knn_d_std",
    ]
    for i, col in enumerate(knn_cols):
        X_tr[col] = tr_knn[:, i]
        X_val[col] = val_knn[:, i]
        X_tst[col] = tst_knn[:, i]
    return knn_cols


def add_meta_features(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    X_tst: pd.DataFrame,
    cat_cols: list[str],
    cfg: dict,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pca_cols = add_pca_features(X_tr, X_val, X_tst, cat_cols, cfg, seed)
    knn_cols = add_knn_features(X_tr, y_tr, X_val, X_tst, pca_cols, cfg, seed)
    if pca_cols or knn_cols:
        print(
            f"Added meta features: pca={len(pca_cols)} knn={len(knn_cols)}",
            flush=True,
        )
    return X_tr, X_val, X_tst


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
    min_delta: float = 0.0,
    accept_threshold: float | None = None,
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

        te_cols = select_target_encoding_cols(X_tr, combo_names, cfg)
        encoder = TargetEncoder(
            cv=folds,
            smooth=cfg.get("te_smooth", "auto"),
            shuffle=True,
            random_state=seed,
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

        X_tr, X_val, X_tst = add_meta_features(
            X_tr,
            y.iloc[tr_idx],
            X_val,
            X_tst,
            cat_cols,
            cfg,
            seed + fold,
        )

        if fold == 1:
            print(
                f"len(FEATURES): {len(X_tr.columns)}  target_encoded={len(te_cols)}",
                flush=True,
            )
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

    accepted, best_before = is_improving_realmlp(
        root, y, cv_score, min_delta, accept_threshold
    )
    meta["accepted"] = accepted
    meta["best_cv_before"] = best_before
    if accepted:
        save_outputs(root, name, oof_preds, test_preds, test_id, meta)
    else:
        print(
            f"Not saved: {name} CV={cv_score:.9f} did not beat "
            f"RealMLP threshold/best {best_before:.9f}",
            flush=True,
        )
    cleanup_ckpts(ckpt_dir)
    return meta


def is_improving_realmlp(
    root: Path,
    y: pd.Series,
    cv_score: float,
    min_delta: float,
    accept_threshold: float | None = None,
) -> tuple[bool, float | None]:
    oof_dir = root / "artifacts" / "oof"
    existing_scores = []
    for path in sorted(oof_dir.glob("oof_realmlp*.npy")):
        try:
            existing_scores.append(metric(y, np.load(path)))
        except Exception as exc:
            print(f"Skipping CV scan for {path}: {exc}", flush=True)
    if accept_threshold is not None:
        existing_scores.append(float(accept_threshold))
    if not existing_scores:
        return True, None
    best = float(max(existing_scores))
    return cv_score > best + min_delta, best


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
    parser.add_argument("--variants", default="58,59,60", help="Comma list or 'all'.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--sample-rows", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument(
        "--accept-threshold",
        type=float,
        default=0.969038978,
        help="CV threshold for Kaggle/no-existing-artifact runs.",
    )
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
            min_delta=args.min_delta,
            accept_threshold=args.accept_threshold,
        )

        del X, y, X_test, train_id, test_id, cat_cols, combo_names
        gc.collect()


if __name__ == "__main__":
    main()
