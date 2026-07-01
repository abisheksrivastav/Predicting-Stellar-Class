#!/usr/bin/env python
"""Balanced-accuracy ensemble blender for Playground Series S6E6.

This is intentionally separate from satck.py. It reads existing OOF/test
prediction pairs from artifacts/oof and artifacts/test, tries several blend
families that are useful for balanced accuracy, then writes new versioned
outputs only.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

warnings.filterwarnings("ignore")

ID = "id"
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
INT_TO_CLASS = {i: c for c, i in CLASS_TO_INT.items()}
EPS = 1e-6


def clip_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)
    p = np.clip(p, EPS, 1.0 - EPS)
    row_sum = p.sum(axis=1, keepdims=True)
    p = p / np.where(row_sum <= 0, 1.0, row_sum)
    return p.astype(np.float32)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float32, copy=False)
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z).astype(np.float32)
    return clip_probs(ez / ez.sum(axis=1, keepdims=True))


def class_indices(y: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(y == c) for c in range(len(CLASSES))]


def bac_from_labels(pred: np.ndarray, class_idx: list[np.ndarray]) -> float:
    scores = []
    for cls, idx in enumerate(class_idx):
        if len(idx) == 0:
            continue
        scores.append(float(np.mean(pred[idx] == cls)))
    return float(np.mean(scores))


def bac_score(probs: np.ndarray, class_idx: list[np.ndarray]) -> float:
    return bac_from_labels(np.asarray(probs).argmax(axis=1), class_idx)


def safe_logloss(y: np.ndarray, probs: np.ndarray) -> float:
    return float(log_loss(y, clip_probs(probs), labels=[0, 1, 2]))


def base_from_oof(path: Path) -> str | None:
    if path.name.startswith("oof_") and path.suffix == ".npy":
        return path.stem[len("oof_") :]
    if path.name.startswith("xgb_") and path.suffix == ".npy":
        return path.stem
    return None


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


def infer_family(name: str) -> str:
    n = name.lower()
    checks = [
        ("xrealmlp", "xrealmlp"),
        ("realmlp_pytorch", "realmlp_pytorch"),
        ("realmlp", "realmlp"),
        ("catboost", "catboost"),
        ("cat_", "catboost"),
        ("xgb", "xgb"),
        ("lgbm", "lgbm"),
        ("tabpfn", "tabpfn"),
        ("tabm", "tabm"),
        ("tabcl", "tabcl"),
        ("torch_lr", "torch_lr"),
        ("lr_stacker", "lr_stacker"),
        ("logreg", "logreg"),
        ("autoglounn", "autoglounn"),
        ("nn", "nn"),
    ]
    for token, family in checks:
        if token in n:
            return family
    return "other"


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


def should_skip_name(
    name: str,
    run_name: str,
    include_stackers: bool,
    include_satck_source: bool,
    include_tabpfn_stackers: bool = False,
    exclude_name_tokens: tuple[str, ...] = (),
) -> bool:
    lowered = name.lower()
    if "zone.identifier" in lowered:
        return True
    if any(token in lowered for token in exclude_name_tokens):
        return True
    if lowered.startswith(run_name.lower()):
        return True
    if not include_satck_source and lowered.startswith("satck"):
        return True
    if not include_stackers and is_stacker_name(name):
        if include_tabpfn_stackers and is_tabpfn_stacker_name(name):
            return False
        return True
    return False


def discover_model_pairs(
    root: Path,
    include_low_cv: bool,
    include_stackers: bool,
    include_satck_source: bool,
    run_name: str,
    include_tabpfn_stackers: bool = False,
    exclude_name_tokens: tuple[str, ...] = (),
) -> list[tuple[str, Path, Path, str]]:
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

    pairs: list[tuple[str, Path, Path, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for oof_dir, test_dir, source in search_dirs:
        if not oof_dir.exists() or not test_dir.exists():
            continue
        oof_paths = sorted(oof_dir.glob("oof_*.npy")) + sorted(oof_dir.glob("xgb_*.npy"))
        for oof_path in oof_paths:
            name = base_from_oof(oof_path)
            if not name or should_skip_name(
                name,
                run_name,
                include_stackers,
                include_satck_source,
                include_tabpfn_stackers=include_tabpfn_stackers,
                exclude_name_tokens=exclude_name_tokens,
            ):
                continue
            if source.startswith("stackers") and include_tabpfn_stackers and not include_stackers:
                if not is_tabpfn_stacker_name(name):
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
    args: argparse.Namespace,
    class_idx: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    pairs = discover_model_pairs(
        root=root,
        include_low_cv=args.include_low_cv,
        include_stackers=args.include_stackers,
        include_satck_source=args.include_satck_source,
        run_name=args.run_name,
        include_tabpfn_stackers=args.include_tabpfn_stackers,
        exclude_name_tokens=tuple(
            token.strip().lower()
            for token in args.exclude_name_contains.split(",")
            if token.strip()
        ),
    )

    oofs: list[np.ndarray] = []
    tests: list[np.ndarray] = []
    used: list[str] = []
    rows: list[dict[str, Any]] = []
    for name, oof_path, test_path, source in pairs:
        try:
            oof = load_preds(oof_path, len(y))
            tst = load_preds(test_path, n_test)
        except Exception as exc:
            print(f"Skip bad pair {name}: {exc}", flush=True)
            continue

        cv = bac_score(oof, class_idx)
        oofs.append(oof)
        tests.append(tst)
        used.append(name)
        rows.append(
            {
                "name": name,
                "source": source,
                "family": infer_family(name),
                "cv": cv,
                "logloss": safe_logloss(y, oof),
                "oof_path": str(oof_path),
                "test_path": str(test_path),
            }
        )

    if len(used) < 3:
        raise RuntimeError("Need at least 3 valid OOF/test prediction pairs")

    summary = pd.DataFrame(rows).sort_values("cv", ascending=False).reset_index(drop=True)
    oof3d = np.stack(oofs, axis=1).astype(np.float32)
    test3d = np.stack(tests, axis=1).astype(np.float32)
    return oof3d, test3d, used, summary


def parse_int_list(text: str) -> list[int]:
    return sorted({int(x.strip()) for x in text.split(",") if x.strip()})


def parse_float_list(text: str) -> list[float]:
    return sorted({float(x.strip()) for x in text.split(",") if x.strip()})


def weighted_prob_blend(pred3d: np.ndarray, indices: list[int], weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float32)
    weights = weights / weights.sum()
    return clip_probs(np.tensordot(pred3d[:, indices, :], weights, axes=([1], [0])))


def logprob_blend(pred3d: np.ndarray, indices: list[int], weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float32)
    weights = weights / weights.sum()
    logp = np.log(np.clip(pred3d[:, indices, :], EPS, 1.0))
    z = np.tensordot(logp, weights, axes=([1], [0]))
    return softmax_np(z)


def rank_blend(pred3d: np.ndarray, indices: list[int], weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float32)
    weights = weights / weights.sum()
    out = np.zeros((pred3d.shape[0], len(CLASSES)), dtype=np.float32)
    denom = max(pred3d.shape[0] - 1, 1)
    for weight, idx in zip(weights, indices):
        ranked = np.empty((pred3d.shape[0], len(CLASSES)), dtype=np.float32)
        for cls in range(len(CLASSES)):
            order = np.argsort(pred3d[:, idx, cls])
            vals = np.empty(pred3d.shape[0], dtype=np.float32)
            vals[order] = np.arange(pred3d.shape[0], dtype=np.float32) / denom
            ranked[:, cls] = vals + EPS
        out += weight * clip_probs(ranked)
    return clip_probs(out)


def top_indices(summary: pd.DataFrame, names: list[str], k: int) -> list[int]:
    top_names = summary.head(k)["name"].tolist()
    name_to_idx = {name: i for i, name in enumerate(names)}
    return [name_to_idx[name] for name in top_names]


def family_best_indices(summary: pd.DataFrame, names: list[str]) -> list[int]:
    name_to_idx = {name: i for i, name in enumerate(names)}
    keep = []
    for _, grp in summary.groupby("family", sort=False):
        best_name = grp.sort_values("cv", ascending=False).iloc[0]["name"]
        keep.append(name_to_idx[best_name])
    return keep


def add_candidate(
    candidates: list[dict[str, Any]],
    y: np.ndarray,
    class_idx: list[np.ndarray],
    kind: str,
    name: str,
    oof: np.ndarray,
    test: np.ndarray,
    details: dict[str, Any] | None = None,
) -> None:
    oof = clip_probs(oof)
    test = clip_probs(test)
    candidates.append(
        {
            "kind": kind,
            "name": name,
            "cv": bac_score(oof, class_idx),
            "logloss": safe_logloss(y, oof),
            "oof": oof,
            "test": test,
            "details": details or {},
        }
    )


def tune_class_offsets(
    y: np.ndarray,
    oof: np.ndarray,
    test: np.ndarray,
    class_idx: list[np.ndarray],
    rounds: int,
    span: float,
    grid_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    log_oof = np.log(np.clip(oof, EPS, 1.0))
    offsets = np.zeros(len(CLASSES), dtype=np.float32)
    best_score = bac_from_labels(np.argmax(log_oof + offsets[None, :], axis=1), class_idx)

    step_span = float(span)
    for _ in range(rounds):
        improved = False
        deltas = np.linspace(-step_span, step_span, grid_points, dtype=np.float32)
        for cls in range(len(CLASSES)):
            best_cls_score = best_score
            best_cls_offsets = offsets.copy()
            for delta in deltas:
                trial = offsets.copy()
                trial[cls] += delta
                trial -= trial.mean()
                pred = np.argmax(log_oof + trial[None, :], axis=1)
                score = bac_from_labels(pred, class_idx)
                if score > best_cls_score:
                    best_cls_score = score
                    best_cls_offsets = trial
            if best_cls_score > best_score:
                best_score = best_cls_score
                offsets = best_cls_offsets
                improved = True
        step_span *= 0.5
        if not improved and step_span < 0.003:
            break

    adj_oof = softmax_np(np.log(np.clip(oof, EPS, 1.0)) + offsets[None, :])
    adj_test = softmax_np(np.log(np.clip(test, EPS, 1.0)) + offsets[None, :])
    return adj_oof, adj_test, offsets, best_score


def greedy_hill_blend(
    y: np.ndarray,
    class_idx: list[np.ndarray],
    oof3d: np.ndarray,
    test3d: np.ndarray,
    names: list[str],
    summary: pd.DataFrame,
    pool_size: int,
    steps: int,
    alphas: list[float],
    min_delta: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pool = top_indices(summary, names, min(pool_size, len(names)))
    cur_idx = pool[0]
    cur_oof = oof3d[:, cur_idx, :].copy()
    cur_test = test3d[:, cur_idx, :].copy()
    cur_score = bac_score(cur_oof, class_idx)
    weights = {names[cur_idx]: 1.0}
    trace = []

    for step in range(1, steps + 1):
        best_score = cur_score
        best_idx = None
        best_alpha = None
        best_oof = None
        for idx in pool:
            base_oof = oof3d[:, idx, :]
            for alpha in alphas:
                cand = (1.0 - alpha) * cur_oof + alpha * base_oof
                score = bac_score(cand, class_idx)
                if score > best_score + min_delta:
                    best_score = score
                    best_idx = idx
                    best_alpha = alpha
                    best_oof = cand.astype(np.float32)
        if best_idx is None or best_alpha is None or best_oof is None:
            break

        for key in list(weights):
            weights[key] *= 1.0 - best_alpha
        weights[names[best_idx]] = weights.get(names[best_idx], 0.0) + best_alpha
        cur_oof = best_oof
        cur_test = ((1.0 - best_alpha) * cur_test + best_alpha * test3d[:, best_idx, :]).astype(
            np.float32
        )
        cur_score = best_score
        trace.append(
            {
                "step": step,
                "add": names[best_idx],
                "alpha": float(best_alpha),
                "cv": float(cur_score),
            }
        )
        print(
            f"Hill step {step:02d}: add {names[best_idx]} alpha={best_alpha:.3f} cv={cur_score:.6f}",
            flush=True,
        )

    weights = {k: float(v) for k, v in sorted(weights.items(), key=lambda x: -x[1]) if v > 1e-6}
    return clip_probs(cur_oof), clip_probs(cur_test), {"weights": weights, "trace": trace}


def next_version(root: Path, run_name: str) -> int:
    pattern = re.compile(rf"^oof_{re.escape(run_name)}_v(\d+)\.npy$")
    versions = []
    for oof_dir in [root / "artifacts" / "oof", root / "artifacts" / "stackers" / "oof"]:
        for path in oof_dir.glob(f"oof_{run_name}_v*.npy"):
            m = pattern.match(path.name)
            if m:
                versions.append(int(m.group(1)))
    return max(versions, default=0) + 1


def filename_token(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return token or "model"


def prepare_output_paths(root: Path, run_name: str, version: int) -> dict[str, Path]:
    return {
        "oof": root / "artifacts" / "stackers" / "oof" / f"oof_{run_name}_v{version}.npy",
        "test": root / "artifacts" / "stackers" / "test" / f"test_pred_{run_name}_v{version}.npy",
        "submission": root
        / "submissions"
        / "stackers"
        / f"submission_{run_name}_auc_na_cv_PLACEHOLDER_no_{version}.csv",
        "candidates": root / "artifacts" / "stackers" / "metadata" / f"{run_name}_v{version}_candidates.csv",
        "base_summary": root / "artifacts" / "stackers" / "metadata" / f"{run_name}_v{version}_base_models.csv",
        "members": root / "artifacts" / "stackers" / "metadata" / f"{run_name}_v{version}_members.csv",
        "meta": root / "artifacts" / "stackers" / "metadata" / f"{run_name}_v{version}_meta.json",
    }


def save_submission(root: Path, path: Path, test_pred: np.ndarray) -> None:
    sub = pd.read_csv(root / "input" / "sample_submission.csv")
    sub[TARGET] = np.argmax(test_pred, axis=1)
    sub[TARGET] = sub[TARGET].map(INT_TO_CLASS)
    sub.to_csv(path, index=False)


def candidate_rows(candidates: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for cand in candidates:
        rows.append(
            {
                "kind": cand["kind"],
                "name": cand["name"],
                "cv": cand["cv"],
                "logloss": cand["logloss"],
                "details": json.dumps(cand.get("details", {}), sort_keys=True),
            }
        )
    return pd.DataFrame(rows).sort_values(["cv", "logloss"], ascending=[False, True])


def build_candidates(
    y: np.ndarray,
    class_idx: list[np.ndarray],
    oof3d: np.ndarray,
    test3d: np.ndarray,
    names: list[str],
    summary: pd.DataFrame,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    best_name = summary.iloc[0]["name"]
    best_idx = names.index(best_name)
    add_candidate(
        candidates,
        y,
        class_idx,
        "base",
        f"best_single_{best_name}",
        oof3d[:, best_idx, :],
        test3d[:, best_idx, :],
        {"member": best_name},
    )

    top_ks = [k for k in parse_int_list(args.top_ks) if k <= len(names)]
    if len(names) not in top_ks:
        top_ks.append(len(names))

    for k in top_ks:
        idx = top_indices(summary, names, k)
        cv_values = summary.head(k)["cv"].to_numpy(dtype=np.float32)
        equal = np.ones(k, dtype=np.float32) / k
        cv_weight = np.maximum(cv_values - cv_values.min() + 1e-5, 1e-5)
        cv_weight = cv_weight**args.cv_weight_power
        cv_weight = cv_weight / cv_weight.sum()
        member_names = [names[i] for i in idx]

        add_candidate(
            candidates,
            y,
            class_idx,
            "prob_equal",
            f"top{k}_prob_equal",
            weighted_prob_blend(oof3d, idx, equal),
            weighted_prob_blend(test3d, idx, equal),
            {"members": member_names},
        )
        add_candidate(
            candidates,
            y,
            class_idx,
            "prob_cv_weight",
            f"top{k}_prob_cv_weight",
            weighted_prob_blend(oof3d, idx, cv_weight),
            weighted_prob_blend(test3d, idx, cv_weight),
            {"members": member_names, "weights": cv_weight.tolist()},
        )
        add_candidate(
            candidates,
            y,
            class_idx,
            "logprob_equal",
            f"top{k}_logprob_equal",
            logprob_blend(oof3d, idx, equal),
            logprob_blend(test3d, idx, equal),
            {"members": member_names},
        )

    rank_k = min(args.rank_top_k, len(names))
    if rank_k >= 3:
        idx = top_indices(summary, names, rank_k)
        equal = np.ones(rank_k, dtype=np.float32) / rank_k
        add_candidate(
            candidates,
            y,
            class_idx,
            "rank_equal",
            f"top{rank_k}_rank_equal",
            rank_blend(oof3d, idx, equal),
            rank_blend(test3d, idx, equal),
            {"members": [names[i] for i in idx]},
        )

    if args.family_blend:
        idx = family_best_indices(summary, names)
        if len(idx) >= 3:
            equal = np.ones(len(idx), dtype=np.float32) / len(idx)
            add_candidate(
                candidates,
                y,
                class_idx,
                "family_best_equal",
                "family_best_prob_equal",
                weighted_prob_blend(oof3d, idx, equal),
                weighted_prob_blend(test3d, idx, equal),
                {"members": [names[i] for i in idx]},
            )
            add_candidate(
                candidates,
                y,
                class_idx,
                "family_best_logprob",
                "family_best_logprob_equal",
                logprob_blend(oof3d, idx, equal),
                logprob_blend(test3d, idx, equal),
                {"members": [names[i] for i in idx]},
            )

    if args.hill_steps > 0:
        hill_oof, hill_test, hill_details = greedy_hill_blend(
            y=y,
            class_idx=class_idx,
            oof3d=oof3d,
            test3d=test3d,
            names=names,
            summary=summary,
            pool_size=args.hill_pool,
            steps=args.hill_steps,
            alphas=parse_float_list(args.hill_alphas),
            min_delta=args.min_delta,
        )
        add_candidate(
            candidates,
            y,
            class_idx,
            "hill_prob",
            "hill_prob_greedy",
            hill_oof,
            hill_test,
            hill_details,
        )

    if not args.no_offsets:
        base_for_offsets = sorted(candidates, key=lambda d: d["cv"], reverse=True)[
            : args.offset_candidate_limit
        ]
        for cand in base_for_offsets:
            adj_oof, adj_test, offsets, offset_score = tune_class_offsets(
                y=y,
                oof=cand["oof"],
                test=cand["test"],
                class_idx=class_idx,
                rounds=args.offset_rounds,
                span=args.offset_span,
                grid_points=args.offset_grid_points,
            )
            if offset_score >= cand["cv"] + args.min_delta:
                add_candidate(
                    candidates,
                    y,
                    class_idx,
                    f"{cand['kind']}_offset",
                    f"{cand['name']}_offset",
                    adj_oof,
                    adj_test,
                    {"parent": cand["name"], "offsets": offsets.tolist()},
                )

    return sorted(candidates, key=lambda d: (d["cv"], -d["logloss"]), reverse=True)


def build_arg_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Create a new balanced-accuracy ensemble from all OOF/test artifacts."
    )
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--run-name", default="ensemble_balacc")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--include-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true")
    parser.add_argument(
        "--include-tabpfn-stackers",
        action="store_true",
        help="Include only TabPFN/TabFN stacker outputs when --include-stackers is not used.",
    )
    parser.add_argument("--include-satck-source", action="store_true")
    parser.add_argument(
        "--exclude-name-contains",
        default="",
        help="Comma-separated name tokens to exclude, for example: tabpfn,tabfn.",
    )
    parser.add_argument("--top-ks", default="3,5,10,20,40,80")
    parser.add_argument("--cv-weight-power", type=float, default=2.0)
    parser.add_argument("--rank-top-k", type=int, default=20)
    parser.add_argument("--no-family-blend", dest="family_blend", action="store_false")
    parser.set_defaults(family_blend=True)
    parser.add_argument("--hill-pool", type=int, default=50)
    parser.add_argument("--hill-steps", type=int, default=40, help="Set 0 to disable hill climb.")
    parser.add_argument("--hill-alphas", default="0.02,0.04,0.06,0.08,0.10,0.15,0.20,0.30")
    parser.add_argument("--min-delta", type=float, default=1e-7)
    parser.add_argument("--no-offsets", action="store_true")
    parser.add_argument("--offset-candidate-limit", type=int, default=12)
    parser.add_argument("--offset-rounds", type=int, default=6)
    parser.add_argument("--offset-span", type=float, default=0.18)
    parser.add_argument("--offset-grid-points", type=int, default=9)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    root = args.root.resolve()
    input_dir = root / "input"
    if not (input_dir / "train.csv").exists():
        raise FileNotFoundError(f"Missing train.csv at {input_dir / 'train.csv'}")
    if not (input_dir / "test.csv").exists():
        raise FileNotFoundError(f"Missing test.csv at {input_dir / 'test.csv'}")

    train = pd.read_csv(input_dir / "train.csv", usecols=[ID, TARGET])
    test = pd.read_csv(input_dir / "test.csv", usecols=[ID])
    y = train[TARGET].map(CLASS_TO_INT).astype(int).to_numpy()
    class_idx = class_indices(y)

    print(f"Project root: {root}")
    print(f"Run name: {args.run_name}")
    print(f"Train/test rows: {len(train):,} / {len(test):,}")
    print(
        f"include_low_cv={args.include_low_cv} "
        f"include_stackers={args.include_stackers} "
        f"include_tabpfn_stackers={args.include_tabpfn_stackers} "
        f"include_satck_source={args.include_satck_source}",
        flush=True,
    )

    oof3d, test3d, names, summary = load_model_tensor(root, y, len(test), args, class_idx)
    print(f"Used base models: {len(names)}")
    print(summary[["name", "source", "family", "cv", "logloss"]].head(80).to_string(index=False))
    print(f"OOF tensor: {oof3d.shape} Test tensor: {test3d.shape}", flush=True)

    candidates = build_candidates(y, class_idx, oof3d, test3d, names, summary, args)
    cand_df = candidate_rows(candidates)
    print("\nCandidate summary")
    print(cand_df[["kind", "name", "cv", "logloss"]].head(40).to_string(index=False))

    best = candidates[0]
    version = args.version if args.version is not None else next_version(root, args.run_name)
    paths = prepare_output_paths(root, args.run_name, version)
    cv_tag = f"{best['cv']:.6f}"
    paths["submission"] = (
        paths["submission"].parent
        / (
            f"submission_{filename_token(args.run_name)}_"
            f"{filename_token(best['name'])}_auc_na_cv_{cv_tag}_no_{version}.csv"
        )
    )

    print("\nBest new ensemble candidate:")
    print(
        json.dumps(
            {
                "kind": best["kind"],
                "name": best["name"],
                "cv": best["cv"],
                "logloss": best["logloss"],
                "version": version,
            },
            indent=2,
        )
    )

    if args.no_save:
        print("\n--no-save used; no files written.")
        return

    for key in ["oof", "test", "submission", "candidates", "base_summary", "members", "meta"]:
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    existing = [path for path in paths.values() if path.exists()]
    if existing and not args.force:
        raise FileExistsError(
            "Refusing to overwrite existing new-ensemble outputs. "
            f"Use --version with a fresh number or --force. Existing: {existing}"
        )

    np.save(paths["oof"], best["oof"].astype(np.float32))
    np.save(paths["test"], best["test"].astype(np.float32))
    save_submission(root, paths["submission"], best["test"])
    summary.to_csv(paths["base_summary"], index=False)
    cand_df.to_csv(paths["candidates"], index=False)

    members = best.get("details", {}).get("weights")
    if isinstance(members, dict):
        pd.DataFrame(
            [{"member": member, "weight": weight} for member, weight in members.items()]
        ).to_csv(paths["members"], index=False)
    else:
        pd.DataFrame([{"details": json.dumps(best.get("details", {}), sort_keys=True)}]).to_csv(
            paths["members"], index=False
        )

    meta = {
        "run_name": args.run_name,
        "version": version,
        "best_kind": best["kind"],
        "best_name": best["name"],
        "cv": best["cv"],
        "logloss": best["logloss"],
        "submission": str(paths["submission"]),
        "oof": str(paths["oof"]),
        "test": str(paths["test"]),
        "args": vars(args) | {"root": str(root)},
    }
    paths["meta"].write_text(json.dumps(meta, indent=2, sort_keys=True))

    print("\nSaved new ensemble outputs")
    print(f"OOF: {paths['oof']}")
    print(f"Test: {paths['test']}")
    print(f"Submission: {paths['submission']}")
    print(f"Base summary: {paths['base_summary']}")
    print(f"Candidates: {paths['candidates']}")
    print(f"Members: {paths['members']}")
    print(f"Meta: {paths['meta']}")


if __name__ == "__main__":
    main()
