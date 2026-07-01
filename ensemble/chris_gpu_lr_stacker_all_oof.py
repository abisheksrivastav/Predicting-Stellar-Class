#!/usr/bin/env python
"""Compatibility entrypoint for the clean Chris-style LR stacker.

The old version of this file had a hardcoded STACKING_FILES list that included
previous stackers. Delegate to chris_gpu_lr_stacker_clean.py so the default
input policy is no low-CV and no stackers.
"""

if __name__ == "__main__":
    from chris_gpu_lr_stacker_clean import main

    main()
    raise SystemExit

# %% [markdown]
# # GPU Logistic Regression Stacker - Chris Deotte Style
#
# This notebook uses your uploaded `artifacts/oof` and `artifacts/test` prediction files.
# It follows the PyTorch multinomial logistic regression stacker pattern from Chris Deotte's code.

# %%
import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

try:
    from IPython.display import display
except Exception:
    def display(obj):
        print(obj)

# %%
N_FOLDS = 5
N_SEEDS = 5
SEEDS = list(range(42, 42 + N_SEEDS))
EPS = 1e-15
LOGIT_CLIP = 30.0
epochs = 1000
C = 1e-1

TARGET = "class"
target_map = {"GALAXY": 0, "QSO": 1, "STAR": 2}
inv_map = {v: k for k, v in target_map.items()}
BOOST = 1.0

VER = 9

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_ROOT = next(
    (
        p
        for p in [SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd(), Path.cwd().parent]
        if (p / "input" / "train.csv").exists() or (p / "train.csv").exists()
    ),
    SCRIPT_DIR,
)
KAGGLE_COMP_DIR = Path("/kaggle/input/competitions/playground-series-s6e6")
KAGGLE_ARTIFACT_ROOT = Path(
    "/kaggle/input/datasets/abisheksrivastav/artifcats/"
    "kaggle_tabpfn_all_oof_artifacts/artifacts"
)

if (KAGGLE_COMP_DIR / "train.csv").exists():
    COMP_DIR = KAGGLE_COMP_DIR
else:
    local_comp_candidates = [
        PROJECT_ROOT / "input",
        Path.cwd() / "input",
        PROJECT_ROOT,
    ]
    COMP_DIR = next((p for p in local_comp_candidates if (p / "train.csv").exists()), None)
    if COMP_DIR is None:
        raise FileNotFoundError(
            "Could not find train.csv. Expected Kaggle input or local input/train.csv."
        )

if (KAGGLE_ARTIFACT_ROOT / "oof").exists() and (KAGGLE_ARTIFACT_ROOT / "test").exists():
    ARTIFACT_ROOT = KAGGLE_ARTIFACT_ROOT
else:
    local_artifact_candidates = [
        PROJECT_ROOT / "artifacts",
        Path.cwd() / "artifacts",
        PROJECT_ROOT / "kaggle_tabpfn_all_oof_artifacts" / "artifacts",
    ]
    ARTIFACT_ROOT = next(
        (p for p in local_artifact_candidates if (p / "oof").exists() and (p / "test").exists()),
        None,
    )
    if ARTIFACT_ROOT is None:
        raise FileNotFoundError(
            "Could not find artifacts/oof and artifacts/test. Expected Kaggle artifact dataset or local artifacts folder."
        )

OOF_ROOT = ARTIFACT_ROOT / "oof"
TEST_ROOT = ARTIFACT_ROOT / "test"
OUTPUT_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else PROJECT_ROOT
OUTPUT_ARTIFACT_ROOT = OUTPUT_ROOT / "artifacts"
OUTPUT_OOF_ROOT = OUTPUT_ARTIFACT_ROOT / "stackers" / "oof"
OUTPUT_TEST_ROOT = OUTPUT_ARTIFACT_ROOT / "stackers" / "test"
OUTPUT_REPORT_ROOT = OUTPUT_ARTIFACT_ROOT / "stackers" / "reports"
OUTPUT_SUB_ROOT = OUTPUT_ROOT / "submissions" / "stackers"

# Leave empty to use everything in STACKING_FILES.
# Example to remove ensemble-of-ensemble files:
# EXCLUDE_MODEL_NAMES = {"satck", "satck_latest", "torch_lr_all_v1", "torch_lr_all_v2"}
EXCLUDE_MODEL_NAMES = set()

def score_tag(cv: float, auc: float | None = None) -> str:
    auc_text = "na" if auc is None else f"{auc:.6f}"
    return f"auc_{auc_text}_cv_{cv:.6f}"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Seeds: {SEEDS}")
print(f"Artifact root: {ARTIFACT_ROOT}")
print(f"OOF dir exists: {OOF_ROOT.exists()}")
print(f"Test dir exists: {TEST_ROOT.exists()}")

# %%
class PyTorchMultiLogReg(nn.Module):
    def __init__(self, in_features, out_features=3):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)


# Format: ("MODEL_NAME", "oof_file.npy", "test_pred_file.npy")
STACKING_FILES = [
    ("autoglounn_82", str(OOF_ROOT / "oof_autoglounn_82.npy"), str(TEST_ROOT / "test_pred_autoglounn_82.npy")),
    ("autoglounn_83", str(OOF_ROOT / "oof_autoglounn_83.npy"), str(TEST_ROOT / "test_pred_autoglounn_83.npy")),
    ("autoglounn_84", str(OOF_ROOT / "oof_autoglounn_84.npy"), str(TEST_ROOT / "test_pred_autoglounn_84.npy")),
    ("autoglounn_85", str(OOF_ROOT / "oof_autoglounn_85.npy"), str(TEST_ROOT / "test_pred_autoglounn_85.npy")),
    ("autoglounn_86", str(OOF_ROOT / "oof_autoglounn_86.npy"), str(TEST_ROOT / "test_pred_autoglounn_86.npy")),
    ("cat_34", str(OOF_ROOT / "oof_cat_34.npy"), str(TEST_ROOT / "test_pred_cat_34.npy")),
    ("catboost_23", str(OOF_ROOT / "oof_catboost_23.npy"), str(TEST_ROOT / "test_pred_catboost_23.npy")),
    ("catboost_76", str(OOF_ROOT / "oof_catboost_76.npy"), str(TEST_ROOT / "test_pred_catboost_76.npy")),
    ("catboost_77", str(OOF_ROOT / "oof_catboost_77.npy"), str(TEST_ROOT / "test_pred_catboost_77.npy")),
    ("catboost_78", str(OOF_ROOT / "oof_catboost_78.npy"), str(TEST_ROOT / "test_pred_catboost_78.npy")),
    ("catboost_79", str(OOF_ROOT / "oof_catboost_79.npy"), str(TEST_ROOT / "test_pred_catboost_79.npy")),
    ("catboost_80", str(OOF_ROOT / "oof_catboost_80.npy"), str(TEST_ROOT / "test_pred_catboost_80.npy")),
    ("lgbm_26", str(OOF_ROOT / "oof_lgbm_26.npy"), str(TEST_ROOT / "test_pred_lgbm_26.npy")),
    ("lgbm_35", str(OOF_ROOT / "oof_lgbm_35.npy"), str(TEST_ROOT / "test_pred_lgbm_35.npy")),
    ("logreg_24", str(OOF_ROOT / "oof_logreg_24.npy"), str(TEST_ROOT / "test_pred_logreg_24.npy")),
    ("lr_stacker_v1", str(OOF_ROOT / "oof_lr_stacker_v1.npy"), str(TEST_ROOT / "test_pred_lr_stacker_v1.npy")),
    ("lr_stacker_v39", str(OOF_ROOT / "oof_lr_stacker_v39.npy"), str(TEST_ROOT / "test_pred_lr_stacker_v39.npy")),
    ("lr_stacker_v4", str(OOF_ROOT / "oof_lr_stacker_v4.npy"), str(TEST_ROOT / "test_pred_lr_stacker_v4.npy")),
    ("lr_stacker_v5", str(OOF_ROOT / "oof_lr_stacker_v5.npy"), str(TEST_ROOT / "test_pred_lr_stacker_v5.npy")),
    ("lr_stacker_v6", str(OOF_ROOT / "oof_lr_stacker_v6.npy"), str(TEST_ROOT / "test_pred_lr_stacker_v6.npy")),
    ("lr_stacker_v7", str(OOF_ROOT / "oof_lr_stacker_v7.npy"), str(TEST_ROOT / "test_pred_lr_stacker_v7.npy")),
    ("nn_27", str(OOF_ROOT / "oof_nn_27.npy"), str(TEST_ROOT / "test_pred_nn_27.npy")),
    ("nn_32", str(OOF_ROOT / "oof_nn_32.npy"), str(TEST_ROOT / "test_pred_nn_32.npy")),
    ("realmlp_16", str(OOF_ROOT / "oof_realmlp_16.npy"), str(TEST_ROOT / "test_pred_realmlp_16.npy")),
    ("realmlp_17", str(OOF_ROOT / "oof_realmlp_17.npy"), str(TEST_ROOT / "test_pred_realmlp_17.npy")),
    ("realmlp_18", str(OOF_ROOT / "oof_realmlp_18.npy"), str(TEST_ROOT / "test_pred_realmlp_18.npy")),
    ("realmlp_21", str(OOF_ROOT / "oof_realmlp_21.npy"), str(TEST_ROOT / "test_pred_realmlp_21.npy")),
    ("realmlp_33", str(OOF_ROOT / "oof_realmlp_33.npy"), str(TEST_ROOT / "test_pred_realmlp_33.npy")),
    ("realmlp_39", str(OOF_ROOT / "oof_realmlp_39.npy"), str(TEST_ROOT / "test_pred_realmlp_39.npy")),
    ("realmlp_40", str(OOF_ROOT / "oof_realmlp_40.npy"), str(TEST_ROOT / "test_pred_realmlp_40.npy")),
    ("realmlp_42", str(OOF_ROOT / "oof_realmlp_42.npy"), str(TEST_ROOT / "test_pred_realmlp_42.npy")),
    ("realmlp_46", str(OOF_ROOT / "oof_realmlp_46.npy"), str(TEST_ROOT / "test_pred_realmlp_46.npy")),
    ("realmlp_47", str(OOF_ROOT / "oof_realmlp_47.npy"), str(TEST_ROOT / "test_pred_realmlp_47.npy")),
    ("realmlp_48", str(OOF_ROOT / "oof_realmlp_48.npy"), str(TEST_ROOT / "test_pred_realmlp_48.npy")),
    ("realmlp_49", str(OOF_ROOT / "oof_realmlp_49.npy"), str(TEST_ROOT / "test_pred_realmlp_49.npy")),
    ("realmlp_50", str(OOF_ROOT / "oof_realmlp_50.npy"), str(TEST_ROOT / "test_pred_realmlp_50.npy")),
    ("realmlp_51", str(OOF_ROOT / "oof_realmlp_51.npy"), str(TEST_ROOT / "test_pred_realmlp_51.npy")),
    ("realmlp_52", str(OOF_ROOT / "oof_realmlp_52.npy"), str(TEST_ROOT / "test_pred_realmlp_52.npy")),
    ("realmlp_70", str(OOF_ROOT / "oof_realmlp_70.npy"), str(TEST_ROOT / "test_pred_realmlp_70.npy")),
    ("realmlp_71", str(OOF_ROOT / "oof_realmlp_71.npy"), str(TEST_ROOT / "test_pred_realmlp_71.npy")),
    ("realmlp_72", str(OOF_ROOT / "oof_realmlp_72.npy"), str(TEST_ROOT / "test_pred_realmlp_72.npy")),
    ("realmlp_73", str(OOF_ROOT / "oof_realmlp_73.npy"), str(TEST_ROOT / "test_pred_realmlp_73.npy")),
    ("realmlp_74", str(OOF_ROOT / "oof_realmlp_74.npy"), str(TEST_ROOT / "test_pred_realmlp_74.npy")),
    ("realmlp_87", str(OOF_ROOT / "oof_realmlp_87.npy"), str(TEST_ROOT / "test_pred_realmlp_87.npy")),
    ("realmlp_88", str(OOF_ROOT / "oof_realmlp_88.npy"), str(TEST_ROOT / "test_pred_realmlp_88.npy")),
    ("realmlp_89", str(OOF_ROOT / "oof_realmlp_89.npy"), str(TEST_ROOT / "test_pred_realmlp_89.npy")),
    ("realmlp_90", str(OOF_ROOT / "oof_realmlp_90.npy"), str(TEST_ROOT / "test_pred_realmlp_90.npy")),
    ("realmlp_91", str(OOF_ROOT / "oof_realmlp_91.npy"), str(TEST_ROOT / "test_pred_realmlp_91.npy")),
    ("realmlp_96", str(OOF_ROOT / "oof_realmlp_96.npy"), str(TEST_ROOT / "test_pred_realmlp_96.npy")),
    ("realmlp_pytorch_1", str(OOF_ROOT / "oof_realmlp_pytorch_1.npy"), str(TEST_ROOT / "test_pred_realmlp_pytorch_1.npy")),
    ("satck", str(OOF_ROOT / "oof_satck.npy"), str(TEST_ROOT / "test_pred_satck.npy")),
    ("satck_latest", str(OOF_ROOT / "oof_satck_latest.npy"), str(TEST_ROOT / "test_pred_satck_latest.npy")),
    ("tabcl_28", str(OOF_ROOT / "oof_tabcl_28.npy"), str(TEST_ROOT / "test_pred_tabcl_28.npy")),
    ("tabm_20", str(OOF_ROOT / "oof_tabm_20.npy"), str(TEST_ROOT / "test_pred_tabm_20.npy")),
    ("tabm_38", str(OOF_ROOT / "oof_tabm_38.npy"), str(TEST_ROOT / "test_pred_tabm_38.npy")),
    ("tabm_53", str(OOF_ROOT / "oof_tabm_53.npy"), str(TEST_ROOT / "test_pred_tabm_53.npy")),
    ("tabm_54", str(OOF_ROOT / "oof_tabm_54.npy"), str(TEST_ROOT / "test_pred_tabm_54.npy")),
    ("tabm_55", str(OOF_ROOT / "oof_tabm_55.npy"), str(TEST_ROOT / "test_pred_tabm_55.npy")),
    ("tabm_56", str(OOF_ROOT / "oof_tabm_56.npy"), str(TEST_ROOT / "test_pred_tabm_56.npy")),
    ("tabm_57", str(OOF_ROOT / "oof_tabm_57.npy"), str(TEST_ROOT / "test_pred_tabm_57.npy")),
    ("tabpfn_all_safe_v1", str(OOF_ROOT / "oof_tabpfn_all_safe_v1.npy"), str(TEST_ROOT / "test_pred_tabpfn_all_safe_v1.npy")),
    ("torch_lr_all_v1", str(OOF_ROOT / "oof_torch_lr_all_v1.npy"), str(TEST_ROOT / "test_pred_torch_lr_all_v1.npy")),
    ("torch_lr_all_v2", str(OOF_ROOT / "oof_torch_lr_all_v2.npy"), str(TEST_ROOT / "test_pred_torch_lr_all_v2.npy")),
    ("xgb_19", str(OOF_ROOT / "oof_xgb_19.npy"), str(TEST_ROOT / "test_pred_xgb_19.npy")),
    ("xgb_23", str(OOF_ROOT / "oof_xgb_23.npy"), str(TEST_ROOT / "test_pred_xgb_23.npy")),
    ("xgb_30", str(OOF_ROOT / "oof_xgb_30.npy"), str(TEST_ROOT / "test_pred_xgb_30.npy")),
    ("xgb_31", str(OOF_ROOT / "oof_xgb_31.npy"), str(TEST_ROOT / "test_pred_xgb_31.npy")),
    ("xgb_37", str(OOF_ROOT / "oof_xgb_37.npy"), str(TEST_ROOT / "test_pred_xgb_37.npy")),
    ("xgb_61", str(OOF_ROOT / "oof_xgb_61.npy"), str(TEST_ROOT / "test_pred_xgb_61.npy")),
    ("xgb_62", str(OOF_ROOT / "oof_xgb_62.npy"), str(TEST_ROOT / "test_pred_xgb_62.npy")),
    ("xgb_63", str(OOF_ROOT / "oof_xgb_63.npy"), str(TEST_ROOT / "test_pred_xgb_63.npy")),
    ("xgb_64", str(OOF_ROOT / "oof_xgb_64.npy"), str(TEST_ROOT / "test_pred_xgb_64.npy")),
    ("xgb_65", str(OOF_ROOT / "oof_xgb_65.npy"), str(TEST_ROOT / "test_pred_xgb_65.npy")),
    ("xgb_66", str(OOF_ROOT / "oof_xgb_66.npy"), str(TEST_ROOT / "test_pred_xgb_66.npy")),
    ("xgb_10", str(OOF_ROOT / "xgb_10.npy"), str(TEST_ROOT / "test_pred_10.npy")),
    ("xgb_12", str(OOF_ROOT / "xgb_12.npy"), str(TEST_ROOT / "test_pred_12.npy")),
    ("xgb_13", str(OOF_ROOT / "xgb_13.npy"), str(TEST_ROOT / "test_pred_13.npy")),
    ("xgb_14", str(OOF_ROOT / "xgb_14.npy"), str(TEST_ROOT / "test_pred_14.npy")),
    ("xgb_15", str(OOF_ROOT / "xgb_15.npy"), str(TEST_ROOT / "test_pred_15.npy")),
]

STACKING_FILES = [row for row in STACKING_FILES if row[0] not in EXCLUDE_MODEL_NAMES]
print(f"Total models in STACKING_FILES: {len(STACKING_FILES)}")

# %%
train = pd.read_csv(COMP_DIR / "train.csv", index_col="id")
test = pd.read_csv(COMP_DIR / "test.csv", index_col="id")

y = train[TARGET].map(target_map).astype(int).values
N = len(y)
M = len(test)
print(f"Train: {N:,} | Test: {M:,}")
print(f"Class dist: {dict(zip(*np.unique(y, return_counts=True)))}")


def prob_to_logit(p):
    p = np.clip(p, EPS, 1.0 - EPS).astype(np.float64)
    return np.clip(np.log(p / (1.0 - p)), -LOGIT_CLIP, LOGIT_CLIP).astype(np.float32)


def softmax_np(x):
    x = x.astype(np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def normalize_probs(arr, expected_rows, path):
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr.mean(axis=0)
    if arr.shape == (3, expected_rows):
        arr = arr.T
    assert arr.shape == (expected_rows, 3), f"{path}: shape {arr.shape}, expected {(expected_rows, 3)}"

    arr = arr.astype(np.float32)
    row_sum = arr.sum(axis=1)
    looks_like_prob = (
        np.nanmin(arr) >= -1e-6
        and np.nanmax(arr) <= 1.0001
        and np.nanmean(np.abs(row_sum - 1.0)) < 0.05
    )
    if looks_like_prob:
        arr = np.clip(arr, EPS, 1.0)
        arr = arr / arr.sum(axis=1, keepdims=True)
        return arr.astype(np.float32)
    return softmax_np(arr)


def load_preds(path, expected_rows=None):
    path = str(path)
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)

        if df.shape[1] == 1:
            vals = df.iloc[:, 0].values
            if expected_rows is not None:
                assert len(vals) == expected_rows * 3, (
                    f"{path}: one-column CSV has length {len(vals)}, "
                    f"expected {expected_rows * 3}"
                )
            assert len(vals) % 3 == 0, f"{path}: one-column CSV length {len(vals)} not divisible by 3"
            return normalize_probs(vals.reshape(-1, 3), expected_rows, path)

        return normalize_probs(df.iloc[:, -3:].values[:expected_rows], expected_rows, path)

    arr = np.load(path)
    return normalize_probs(arr, expected_rows, path)


loaded_oofs = []
loaded_tests = []
display_names = []
rows = []

print("\nLoading models:")
for name, oof_f, test_f in STACKING_FILES:
    try:
        o_prob = load_preds(oof_f, expected_rows=N)
        t_prob = load_preds(test_f, expected_rows=M)

        assert o_prob.shape == (N, 3), f"OOF shape {o_prob.shape} != {(N, 3)}"
        assert t_prob.shape == (M, 3), f"Test shape {t_prob.shape} != {(M, 3)}"

        cv = balanced_accuracy_score(y, np.argmax(o_prob, axis=1))
        rows.append({"name": name, "cv": cv, "oof": oof_f, "test": test_f})

        loaded_oofs.append(prob_to_logit(o_prob))
        loaded_tests.append(prob_to_logit(t_prob))
        display_names.append(name)

        print(f"  {name:24s} CV={cv:.6f} OOF={o_prob.shape} TEST={t_prob.shape}")

    except Exception as e:
        print(f"  SKIP {name} ({oof_f}, {test_f}): {e}")

n_models = len(loaded_oofs)
if n_models == 0:
    raise RuntimeError("No stacking files loaded. Update STACKING_FILES paths and rerun.")

model_summary = pd.DataFrame(rows).sort_values("cv", ascending=False)
OUTPUT_REPORT_ROOT.mkdir(parents=True, exist_ok=True)
model_summary_path = OUTPUT_REPORT_ROOT / f"lr_stacker_v{VER}_loaded_models.csv"
model_summary.to_csv(model_summary_path, index=False)
display(model_summary.head(50))

print(f"\nModels: {n_models} | LR input features: {n_models * 3}")

X_test = np.concatenate(loaded_tests, axis=1).astype(np.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)

# %%
oof_sum = np.zeros((N, 3), dtype=np.float64)
test_sum = np.zeros((M, 3), dtype=np.float64)
all_fold_accs = []
X_oof_matrix = np.zeros((N, n_models * 3), dtype=np.float32)

for si, seed in enumerate(SEEDS):
    set_seed(seed)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    oof_this = np.zeros((N, 3), dtype=np.float32)
    test_this = np.zeros((M, 3), dtype=np.float32)
    seed_accs = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(np.zeros(N), y), start=1):
        t0 = time.time()

        meta_tr, meta_va = [], []
        for o in loaded_oofs:
            meta_tr.append(o[tr_idx, :])
            meta_va.append(o[val_idx, :])

        X_tr = np.concatenate(meta_tr, axis=1).astype(np.float32)
        X_val = np.concatenate(meta_va, axis=1).astype(np.float32)

        if si == len(SEEDS) - 1:
            X_oof_matrix[val_idx, :] = X_val

        y_tr = y[tr_idx]
        y_val = y[val_idx]

        classes = np.unique(y_tr)
        cw = compute_class_weight("balanced", classes=classes, y=y_tr)
        class_weight = dict(zip(classes, cw))
        class_weight[2] = class_weight[2] * BOOST
        sample_weights = np.array([class_weight[c] for c in y_tr], dtype=np.float32)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
        sw_t = torch.tensor(sample_weights, dtype=torch.float32, device=device)
        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

        model = PyTorchMultiLogReg(in_features=X_tr.shape[1], out_features=3).to(device)
        criterion = nn.CrossEntropyLoss(reduction="none")
        weight_decay_mapped = 1.0 / (C * len(y_tr))
        optimizer = optim.Adam(
            [
                {"params": model.linear.weight, "weight_decay": weight_decay_mapped},
                {"params": model.linear.bias, "weight_decay": 0.0},
            ],
            lr=0.01,
        )

        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = model(X_tr_t)
            loss = (criterion(logits, y_tr_t) * sw_t).mean()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_prob = torch.softmax(model(X_val_t), dim=1).cpu().numpy()
            oof_this[val_idx] = val_prob
            test_this += torch.softmax(model(X_test_tensor), dim=1).cpu().numpy() / N_FOLDS

        fold_acc = balanced_accuracy_score(y_val, np.argmax(val_prob, axis=1))
        seed_accs.append(fold_acc)
        print(f"Seed {seed} fold {fold}: BAC={fold_acc:.6f} | {time.time() - t0:.1f}s")

        del model, X_tr_t, y_tr_t, sw_t, X_val_t, X_tr, X_val
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_sum += oof_this
    test_sum += test_this

    seed_bac = balanced_accuracy_score(y, np.argmax(oof_this, axis=1))
    all_fold_accs.extend(seed_accs)
    print(f"Seed {seed}: OOF BAC={seed_bac:.6f} | folds={[f'{a:.6f}' for a in seed_accs]}")

oof = (oof_sum / N_SEEDS).astype(np.float32)
test_preds = (test_sum / N_SEEDS).astype(np.float32)

oof_hard = np.argmax(oof, axis=1)
overall = balanced_accuracy_score(y, oof_hard)
print(f"\nMean fold ACC across all {N_SEEDS * N_FOLDS} folds: {np.mean(all_fold_accs):.6f} +/- {np.std(all_fold_accs):.6f}")
print(f"Overall OOF Balanced ACC ({N_SEEDS}-seed avg): {overall:.6f}")

# %%
OUTPUT_OOF_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT_TEST_ROOT.mkdir(parents=True, exist_ok=True)
oof_path = OUTPUT_OOF_ROOT / f"oof_lr_stacker_v{VER}.npy"
test_path = OUTPUT_TEST_ROOT / f"test_pred_lr_stacker_v{VER}.npy"
legacy_pred_path = OUTPUT_TEST_ROOT / f"pred_lr_stacker_v{VER}.npy"
np.save(oof_path, oof)
np.save(test_path, test_preds)
np.save(legacy_pred_path, test_preds)

print(f"Saved OOF: {oof_path} shape={oof.shape}")
print(f"Saved test_pred: {test_path} shape={test_preds.shape}")
print(f"Saved legacy pred: {legacy_pred_path} shape={test_preds.shape}")

sub = pd.read_csv(COMP_DIR / "sample_submission.csv")
sub[TARGET] = np.argmax(test_preds, axis=1)
sub[TARGET] = sub[TARGET].map(inv_map)
OUTPUT_SUB_ROOT.mkdir(parents=True, exist_ok=True)
sub_path = OUTPUT_SUB_ROOT / f"submission_lr_stacker_v{VER}.csv"
score_sub_path = OUTPUT_SUB_ROOT / f"submission_lr_stacker_v{VER}_{score_tag(overall)}.csv"
sub.to_csv(sub_path, index=False)
sub.to_csv(score_sub_path, index=False)
if OUTPUT_ROOT == Path("/kaggle/working"):
    sub.to_csv(OUTPUT_ROOT / "submission.csv", index=False)
    sub.to_csv(OUTPUT_ROOT / score_sub_path.name, index=False)

print(f"\nSubmission saved: {sub_path}")
print(f"Score submission saved: {score_sub_path}")
print(f"Loaded-model report saved: {model_summary_path}")
print(sub[TARGET].value_counts())
display(sub.head())
