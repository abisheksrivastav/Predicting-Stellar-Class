#!/usr/bin/env python
"""Clean Chris Deotte style GPU logistic-regression stacker for PS S6E6.

Discovers local OOF/test prediction arrays, trains a multi-seed PyTorch
multinomial logistic stacker, and saves .npy outputs plus a submission CSV.

Default input policy is conservative:
  - accepted base OOF/test files only
  - no low-CV files
  - no previous stackers, including torch_lr_all, satck, ensemble_balacc,
    lr_stacker, and TabPFN artifact stackers

Use flags to opt those back in for experiments.
"""

from __future__ import annotations

import argparse
import gc
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight


TARGET = "class"
TARGET_MAP = {"GALAXY": 0, "QSO": 1, "STAR": 2}
INV_MAP = {v: k for k, v in TARGET_MAP.items()}
EPS = 1e-15
LOGIT_CLIP = 30.0


class PyTorchMultiLogReg(nn.Module):
    def __init__(self, in_features: int, out_features: int = 3):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), EPS, 1.0 - EPS)
    return np.clip(np.log(p / (1.0 - p)), -LOGIT_CLIP, LOGIT_CLIP).astype(np.float32)


def load_preds(path: Path, expected_rows: int) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 3:
        arr = arr.mean(axis=0)
    if arr.shape != (expected_rows, 3):
        raise ValueError(f"{path}: shape {arr.shape} != {(expected_rows, 3)}")
    return arr.astype(np.float32)


def base_from_oof(path: Path) -> str:
    if path.suffix != ".npy":
        raise ValueError(f"Not an npy file: {path}")
    if path.name.startswith("oof_"):
        return path.stem[len("oof_") :]
    if path.name.startswith("xgb_"):
        return path.stem
    raise ValueError(f"Unsupported OOF file name: {path}")


def find_test_pred(test_dir: Path, base: str) -> Path | None:
    candidates = [
        test_dir / f"test_pred_{base}.npy",
        test_dir / f"pred_{base}.npy",
    ]
    if base.startswith("xgb_"):
        suffix = base[len("xgb_") :]
        candidates.extend(
            [
                test_dir / f"test_pred_{suffix}.npy",
                test_dir / f"pred_{suffix}.npy",
            ]
        )
    for path in candidates:
        if path.exists():
            return path
    return None


STACKER_PREFIXES = (
    "satck",
    "stack",
    "lr_stacker",
    "gpu_lr_stacker",
    "chris_lr_stacker",
    "torch_lr_all",
    "ensemble_balacc",
    "balacc_ensemble",
    "ridge_hill",
    "ridge_",
    "hill_",
    "blend",
    "tabpfn_all",
    "tabfn_all",
    "tabpfn3_stacker",
    "tabpfn_artifact",
)


def is_tabpfn_name(name: str) -> bool:
    name_l = name.lower()
    return "tabpfn" in name_l or "tabfn" in name_l


def is_stacker_name(name: str) -> bool:
    name_l = name.lower()
    return name_l.startswith(STACKER_PREFIXES) or "stacker" in name_l


def discover_pairs(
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
            base = base_from_oof(oof_path)
            base_l = base.lower()
            if any(token in base_l for token in exclude_name_tokens):
                continue

            is_stacker = is_stacker_name(base_l)
            is_tabpfn = is_tabpfn_name(base_l)
            if source.startswith("stackers") and not include_stackers:
                if not (include_tabpfn_stackers and is_tabpfn):
                    continue
            if source.startswith("stackers") and include_tabpfn_stackers and not include_stackers:
                if not is_tabpfn:
                    continue
            if source in {"accepted", "low_cv"} and is_stacker and not include_stackers:
                if not (include_tabpfn_stackers and is_tabpfn):
                    continue
            if not include_stackers and not include_tabpfn_stackers and is_stacker:
                continue

            test_path = find_test_pred(test_dir, base)
            if test_path is None:
                print(f"SKIP {base}: missing matching test prediction in {test_dir}")
                continue
            key = (base, str(oof_path), str(test_path))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((base, oof_path, test_path, source))
    return pairs


def next_version(root: Path, run_name: str) -> int:
    pattern = re.compile(rf"oof_{re.escape(run_name)}_v(\d+)\.npy$")
    versions = []
    for path in (root / "artifacts").glob(f"**/oof_{run_name}_v*.npy"):
        match = pattern.match(path.name)
        if match:
            versions.append(int(match.group(1)))
    return max(versions, default=0) + 1


def existing_best_cv(root: Path, y: np.ndarray) -> float | None:
    scores = []
    oof_paths = []
    for oof_dir in [root / "artifacts" / "oof", root / "artifacts" / "stackers" / "oof"]:
        oof_paths += sorted(oof_dir.glob("oof_*.npy"))
        oof_paths += sorted(oof_dir.glob("xgb_*.npy"))
    for path in oof_paths:
        arr = np.load(path)
        if arr.shape == (len(y), 3):
            scores.append(balanced_accuracy_score(y, arr.argmax(axis=1)))
    return max(scores) if scores else None


def train_stacker(
    loaded_oofs: list[np.ndarray],
    loaded_tests: list[np.ndarray],
    display_names: list[str],
    y: np.ndarray,
    n_test: int,
    seeds: list[int],
    n_folds: int,
    epochs: int,
    c_value: float,
    boost: float,
    device: torch.device,
):
    n_models = len(loaded_oofs)
    x_test = np.concatenate(loaded_tests, axis=1).astype(np.float32)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32, device=device)

    oof_sum = np.zeros((len(y), 3), dtype=np.float64)
    test_sum = np.zeros((n_test, 3), dtype=np.float64)
    all_fold_accs = []
    x_oof_matrix = np.zeros((len(y), n_models * 3), dtype=np.float32)

    for si, seed in enumerate(seeds):
        set_seed(seed)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        oof_this = np.zeros((len(y), 3), dtype=np.float32)
        test_this = np.zeros((n_test, 3), dtype=np.float32)
        seed_accs = []

        for fold, (tr_idx, val_idx) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
            t0 = time.time()
            x_tr = np.concatenate([o[tr_idx, :] for o in loaded_oofs], axis=1).astype(
                np.float32
            )
            x_val = np.concatenate([o[val_idx, :] for o in loaded_oofs], axis=1).astype(
                np.float32
            )
            if si == len(seeds) - 1:
                x_oof_matrix[val_idx, :] = x_val

            y_tr = y[tr_idx]
            y_val = y[val_idx]

            classes = np.unique(y_tr)
            cw = compute_class_weight("balanced", classes=classes, y=y_tr)
            class_weight = dict(zip(classes, cw))
            class_weight[2] = class_weight[2] * boost
            sample_weights = np.array([class_weight[c] for c in y_tr], dtype=np.float32)

            x_tr_t = torch.tensor(x_tr, dtype=torch.float32, device=device)
            y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
            sw_t = torch.tensor(sample_weights, dtype=torch.float32, device=device)
            x_val_t = torch.tensor(x_val, dtype=torch.float32, device=device)

            model = PyTorchMultiLogReg(in_features=x_tr.shape[1], out_features=3).to(
                device
            )
            criterion = nn.CrossEntropyLoss(reduction="none")
            weight_decay_mapped = 1.0 / (c_value * len(y_tr))
            optimizer = optim.Adam(
                [
                    {
                        "params": model.linear.weight,
                        "weight_decay": weight_decay_mapped,
                    },
                    {"params": model.linear.bias, "weight_decay": 0.0},
                ],
                lr=0.01,
            )

            model.train()
            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                logits = model(x_tr_t)
                loss = (criterion(logits, y_tr_t) * sw_t).mean()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_prob = torch.softmax(model(x_val_t), dim=1).cpu().numpy()
                oof_this[val_idx] = val_prob
                test_this += (
                    torch.softmax(model(x_test_tensor), dim=1).cpu().numpy() / n_folds
                )

            fold_acc = balanced_accuracy_score(y_val, val_prob.argmax(axis=1))
            seed_accs.append(fold_acc)
            print(
                f"Seed {seed} fold {fold}: BAC={fold_acc:.6f} | "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )

            del model, x_tr_t, y_tr_t, sw_t, x_val_t, x_tr, x_val
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        oof_sum += oof_this
        test_sum += test_this

        seed_bac = balanced_accuracy_score(y, oof_this.argmax(axis=1))
        all_fold_accs.extend(seed_accs)
        print(
            f"Seed {seed}: OOF BAC={seed_bac:.6f} | "
            f"folds={[f'{a:.6f}' for a in seed_accs]}",
            flush=True,
        )

    oof = (oof_sum / len(seeds)).astype(np.float32)
    test_preds = (test_sum / len(seeds)).astype(np.float32)
    return oof, test_preds, all_fold_accs, x_oof_matrix


def save_outputs(
    root: Path,
    run_name: str,
    version: int,
    oof: np.ndarray,
    test_preds: np.ndarray,
    accepted: bool,
    cv: float,
    loaded_models: pd.DataFrame,
):
    name = f"{run_name}_v{version}"
    if accepted:
        oof_dir = root / "artifacts" / "stackers" / "oof"
        test_dir = root / "artifacts" / "stackers" / "test"
    else:
        oof_dir = root / "artifacts" / "stackers" / "low_cv" / "oof"
        test_dir = root / "artifacts" / "stackers" / "low_cv" / "test"
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_dir / f"oof_{name}.npy"
    test_path = test_dir / f"test_pred_{name}.npy"
    np.save(oof_path, oof.astype(np.float32))
    np.save(test_path, test_preds.astype(np.float32))

    sample_sub = pd.read_csv(root / "input" / "sample_submission.csv")
    sample_sub[TARGET] = test_preds.argmax(axis=1)
    sample_sub[TARGET] = sample_sub[TARGET].map(INV_MAP)
    sub_dir = root / "submissions" / "stackers"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_path = sub_dir / f"submission_{name}.csv"
    score_sub_path = sub_dir / f"submission_{name}_auc_na_cv_{cv:.6f}_no_{version}.csv"
    sample_sub.to_csv(sub_path, index=False)
    sample_sub.to_csv(score_sub_path, index=False)

    report_dir = root / "artifacts" / "stackers" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{name}_loaded_models.csv"
    loaded_models.to_csv(report_path, index=False)

    print(f"Saved {oof_path} shape={oof.shape}", flush=True)
    print(f"Saved {test_path} shape={test_preds.shape}", flush=True)
    print(f"Saved {sub_path} shape={sample_sub.shape}", flush=True)
    print(f"Saved {score_sub_path} shape={sample_sub.shape}", flush=True)
    print(f"Saved {report_path} shape={loaded_models.shape}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--run-name", default="chris_lr_stacker_clean")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--c", type=float, default=1e-1)
    parser.add_argument("--boost", type=float, default=1.0)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--include-low-cv", action="store_true")
    parser.add_argument("--include-stackers", action="store_true")
    parser.add_argument(
        "--include-tabpfn-stackers",
        action="store_true",
        help="Include only TabPFN/TabFN stacker-like files without enabling all stackers.",
    )
    parser.add_argument(
        "--exclude-name-contains",
        default="",
        help="Comma-separated name tokens to exclude, for example: tabpfn,tabfn.",
    )
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    version = args.version if args.version is not None else next_version(root, args.run_name)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    exclude_name_tokens = tuple(
        token.strip().lower()
        for token in args.exclude_name_contains.split(",")
        if token.strip()
    )

    train = pd.read_csv(root / "input" / "train.csv", usecols=[TARGET])
    test = pd.read_csv(root / "input" / "test.csv", usecols=["id"])
    y = train[TARGET].map(TARGET_MAP).astype(int).values
    n_test = len(test)

    pairs = discover_pairs(
        root,
        include_low_cv=args.include_low_cv,
        include_stackers=args.include_stackers,
        include_tabpfn_stackers=args.include_tabpfn_stackers,
        exclude_name_tokens=exclude_name_tokens,
    )
    if not pairs:
        raise RuntimeError("No OOF/test prediction pairs found.")

    print(f"Using device: {device}", flush=True)
    print(f"Seeds: {seeds}", flush=True)
    print(f"Run name: {args.run_name}", flush=True)
    print(f"Version: {version}", flush=True)
    print(f"Train: {len(y):,} | Test: {n_test:,}", flush=True)
    print(
        "include_low_cv:",
        args.include_low_cv,
        "include_stackers:",
        args.include_stackers,
        "include_tabpfn_stackers:",
        args.include_tabpfn_stackers,
        "exclude_name_contains:",
        ",".join(exclude_name_tokens) if exclude_name_tokens else "",
        flush=True,
    )
    print(f"Total models discovered: {len(pairs)}", flush=True)

    loaded_oofs, loaded_tests, display_names = [], [], []
    rows = []
    print("\nLoading models:", flush=True)
    for name, oof_path, test_path, source in pairs:
        raw_oof = load_preds(oof_path, len(y))
        raw_test = load_preds(test_path, n_test)
        cv = balanced_accuracy_score(y, raw_oof.argmax(axis=1))
        oof = prob_to_logit(raw_oof)
        test_pred = prob_to_logit(raw_test)
        loaded_oofs.append(oof)
        loaded_tests.append(test_pred)
        display_names.append(name)
        rows.append(
            {
                "name": name,
                "source": source,
                "cv": cv,
                "oof_path": str(oof_path),
                "test_path": str(test_path),
            }
        )
        print(
            f"  {name:28s} source={source:14s} cv={cv:.6f} "
            f"OOF={oof.shape} TEST={test_pred.shape}",
            flush=True,
        )

    loaded_models = pd.DataFrame(rows).sort_values("cv", ascending=False)
    print("\nTop loaded models:", flush=True)
    print(loaded_models[["name", "source", "cv"]].head(40).to_string(index=False), flush=True)

    print(
        f"\nModels: {len(loaded_oofs)} | LR input features: {len(loaded_oofs) * 3}",
        flush=True,
    )
    oof, test_preds, all_fold_accs, _ = train_stacker(
        loaded_oofs=loaded_oofs,
        loaded_tests=loaded_tests,
        display_names=display_names,
        y=y,
        n_test=n_test,
        seeds=seeds,
        n_folds=args.folds,
        epochs=args.epochs,
        c_value=args.c,
        boost=args.boost,
        device=device,
    )

    oof_hard = oof.argmax(axis=1)
    overall = balanced_accuracy_score(y, oof_hard)
    best_before = existing_best_cv(root, y)
    accepted = best_before is None or overall > best_before + args.min_delta

    print(
        f"\nMean fold BAC across all {len(seeds) * args.folds} folds: "
        f"{np.mean(all_fold_accs):.6f} +/- {np.std(all_fold_accs):.6f}",
        flush=True,
    )
    print(f"Overall OOF Balanced ACC ({len(seeds)}-seed avg): {overall:.6f}", flush=True)
    if best_before is not None:
        print(f"Best accepted CV before stacker: {best_before:.6f}", flush=True)
    print(f"Save status: {'accepted' if accepted else 'low_cv'}", flush=True)

    for k, label in INV_MAP.items():
        mask = y == k
        cls_acc = (oof_hard[mask] == k).mean()
        print(
            f"  {label:>6s} accuracy: {cls_acc:.6f} "
            f"({(oof_hard[mask] == k).sum()}/{mask.sum()})",
            flush=True,
        )

    cm = confusion_matrix(y, oof_hard)
    print("\nConfusion Matrix (rows=true, cols=pred):", flush=True)
    print(
        pd.DataFrame(
            cm,
            index=[f"True {INV_MAP[i]}" for i in range(3)],
            columns=[f"Pred {INV_MAP[i]}" for i in range(3)],
        ),
        flush=True,
    )

    if args.no_save:
        print("No-save mode: outputs were not written.", flush=True)
    else:
        save_outputs(
            root=root,
            run_name=args.run_name,
            version=version,
            oof=oof,
            test_preds=test_preds,
            accepted=accepted,
            cv=overall,
            loaded_models=loaded_models,
        )


if __name__ == "__main__":
    main()
