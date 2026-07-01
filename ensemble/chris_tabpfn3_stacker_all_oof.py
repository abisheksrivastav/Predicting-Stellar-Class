# %% [markdown]
# # TabPFN3 Stacker - All OOF/Test Predictions
#
# This follows the Kaggle TabPFN stacking style:
# load OOF/test predictions, convert probabilities to logits, append original features,
# fit TabPFN3 on GPU, and write `submission.csv`.

# %%
import os as _os
_os.system("uv pip install tabpfn --system -q")

# %%
import os
import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")

# %%
PREFERRED_CONFIG = Path("/kaggle/input/models/prior-labsai/tabpfn-3/pytorch/default/1/config.json")
PREFERRED_CACHE = PREFERRED_CONFIG.parent

if PREFERRED_CONFIG.exists():
    MODEL_CACHE = PREFERRED_CONFIG.parent
elif PREFERRED_CACHE.exists():
    MODEL_CACHE = PREFERRED_CACHE
else:
    config_matches = []
    for root, _, files in os.walk("/kaggle/input"):
        root_path = Path(root)
        root_low = str(root_path).lower()
        if "artifcats" in root_low or "artifacts" in root_low or "/oof" in root_low or "/test" in root_low:
            continue
        if "config.json" in files and ("tabpfn" in root_low or "prior" in root_low):
            config_matches.append(root_path / "config.json")

    if config_matches:
        config_matches = sorted(config_matches, key=lambda p: (0 if "tabpfn-3" in str(p).lower() else 1, str(p)))
        print("Found TabPFN config candidates:")
        for p in config_matches[:20]:
            print(p)
        MODEL_CACHE = config_matches[0].parent
    else:
        print("Preferred config path not found:")
        print(PREFERRED_CONFIG)
        print("\nTop-level Kaggle inputs:")
        for p in sorted(Path("/kaggle/input").iterdir()):
            print(p)
        print("\nFirst 200 files under /kaggle/input:")
        shown = 0
        for root, _, files in os.walk("/kaggle/input"):
            for fname in files:
                print(Path(root) / fname)
                shown += 1
                if shown >= 200:
                    break
            if shown >= 200:
                break
        raise FileNotFoundError("Could not find TabPFN3 config.json under /kaggle/input.")

print("Using TabPFN3 model cache:")
print(MODEL_CACHE)
print("Config exists:", (MODEL_CACHE / "config.json").exists())
print("First files in model cache:")
shown = 0
for root, _, files in os.walk(MODEL_CACHE):
    for fname in files:
        print(Path(root) / fname)
        shown += 1
        if shown >= 30:
            break
    if shown >= 30:
        break

os.environ["TABPFN_MODEL_CACHE_DIR"] = str(MODEL_CACHE)
os.environ["TABPFN_NO_BROWSER"] = "1"

N_FOLDS = 5
N_SEEDS = 5
SEEDS = list(range(42, 42 + N_SEEDS))
EPS = 1e-15
LOGIT_CLIP = 30.0

TARGET = "class"
target_map = {"GALAXY": 0, "QSO": 1, "STAR": 2}
inv_map = {v: k for k, v in target_map.items()}

VER = 1
N_ESTIMATORS = 2

# Full data, same as the pasted Kaggle code.
# If Kaggle runs out of memory, change this to 50000.
MAX_TRAIN_ROWS = None

COMP_DIR = Path("/kaggle/input/competitions/playground-series-s6e6")
ARTIFACT_ROOT = Path(
    "/kaggle/input/datasets/abisheksrivastav/artifcats/"
    "kaggle_tabpfn_all_oof_artifacts/artifacts"
)
OOF_ROOT = ARTIFACT_ROOT / "oof"
TEST_ROOT = ARTIFACT_ROOT / "test"
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_ROOT = next(
    (
        p
        for p in [SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd(), Path.cwd().parent]
        if (p / "input" / "train.csv").exists() or (p / "artifacts").exists()
    ),
    SCRIPT_DIR,
)
OUTPUT_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else PROJECT_ROOT
OUTPUT_ARTIFACT_ROOT = OUTPUT_ROOT / "artifacts"
OUTPUT_TEST_ROOT = OUTPUT_ARTIFACT_ROOT / "stackers" / "test"
OUTPUT_REPORT_ROOT = OUTPUT_ARTIFACT_ROOT / "stackers" / "reports"
OUTPUT_SUB_ROOT = OUTPUT_ROOT / "submissions" / "stackers"

# Example:
# EXCLUDE_MODEL_NAMES = {"satck", "satck_latest", "torch_lr_all_v1", "torch_lr_all_v2"}
EXCLUDE_MODEL_NAMES = set()

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEEDS[0])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"CUDA GPUs: {torch.cuda.device_count()}")
print(f"Seeds: {SEEDS}")
print(f"Model cache: {os.environ['TABPFN_MODEL_CACHE_DIR']}")
print(f"Artifact root: {ARTIFACT_ROOT}")
print(f"OOF dir exists: {OOF_ROOT.exists()}")
print(f"Test dir exists: {TEST_ROOT.exists()}")

# %%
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
model_summary_path = OUTPUT_REPORT_ROOT / f"tabpfn3_stacker_v{VER}_loaded_models.csv"
model_summary.to_csv(model_summary_path, index=False)
display(model_summary.head(50))

print(f"\nModels: {n_models} | TabPFN stack input features: {n_models * 3}")

X_train = np.concatenate(loaded_oofs, axis=1).astype(np.float32)
X_test = np.concatenate(loaded_tests, axis=1).astype(np.float32)

del loaded_oofs, loaded_tests
gc.collect()

# %%
X_tr = train.copy()
del X_tr[TARGET]

for col in X_tr.columns:
    X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce")
    test[col] = pd.to_numeric(test[col], errors="coerce")

med = X_tr.median(numeric_only=True)
X_tr = X_tr.fillna(med).astype(np.float32)
test_features = test.fillna(med).astype(np.float32)

# append original competition features
X_train = np.concatenate([X_train, X_tr.values], axis=1).astype(np.float32)
X_test = np.concatenate([X_test, test_features.values], axis=1).astype(np.float32)

print("Final X_train:", X_train.shape)
print("Final X_test:", X_test.shape)

if MAX_TRAIN_ROWS is not None and MAX_TRAIN_ROWS < len(X_train):
    rng = np.random.default_rng(SEEDS[0])
    keep_idx = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        n_cls = max(1, int(MAX_TRAIN_ROWS * len(cls_idx) / len(y)))
        keep_idx.append(rng.choice(cls_idx, size=min(n_cls, len(cls_idx)), replace=False))
    keep_idx = np.concatenate(keep_idx)
    rng.shuffle(keep_idx)
    X_fit = X_train[keep_idx]
    y_fit = train[TARGET].values[keep_idx]
    print(f"Sampled train rows: {len(keep_idx):,}/{len(X_train):,}")
else:
    X_fit = X_train
    y_fit = train[TARGET].values
    print(f"Using full train rows: {len(X_fit):,}")

del X_tr, test_features
gc.collect()

# %%
from tabpfn import TabPFNClassifier

if torch.cuda.device_count() >= 2:
    tabpfn_device = ["cuda:0", "cuda:1"]
elif torch.cuda.is_available():
    tabpfn_device = "cuda"
else:
    tabpfn_device = "cpu"

print("Using TabPFN device:", tabpfn_device)

t0 = time.time()
clf = TabPFNClassifier(
    device=tabpfn_device,
    n_estimators=N_ESTIMATORS,
    balance_probabilities=True,
)

clf.fit(X_fit, y_fit)
print(f"Fit complete in {(time.time() - t0) / 60:.1f} min")

test_proba_raw = clf.predict_proba(X_test)
print("Model classes:", list(clf.classes_))

# %%
classes = list(clf.classes_)
test_preds = np.zeros((M, 3), dtype=np.float32)

for i, cls in enumerate(["GALAXY", "QSO", "STAR"]):
    test_preds[:, i] = test_proba_raw[:, classes.index(cls)]

test_preds = np.clip(test_preds, EPS, 1.0)
test_preds = test_preds / test_preds.sum(axis=1, keepdims=True)

OUTPUT_TEST_ROOT.mkdir(parents=True, exist_ok=True)
test_path = OUTPUT_TEST_ROOT / f"test_pred_tabpfn3_stacker_v{VER}.npy"
legacy_pred_path = OUTPUT_TEST_ROOT / f"pred_tabpfn3_stacker_v{VER}.npy"
np.save(test_path, test_preds)
np.save(legacy_pred_path, test_preds)
if OUTPUT_ROOT == Path("/kaggle/working"):
    np.save(OUTPUT_ROOT / test_path.name, test_preds)
    np.save(OUTPUT_ROOT / legacy_pred_path.name, test_preds)
print(f"Saved test_pred: {test_path} shape={test_preds.shape}")
print(f"Saved legacy pred: {legacy_pred_path} shape={test_preds.shape}")

sub = pd.read_csv(COMP_DIR / "sample_submission.csv")
sub[TARGET] = np.argmax(test_preds, axis=1)
sub[TARGET] = sub[TARGET].map(inv_map)
OUTPUT_SUB_ROOT.mkdir(parents=True, exist_ok=True)
sub_path = OUTPUT_SUB_ROOT / f"submission_tabpfn3_stacker_v{VER}.csv"
sub.to_csv(sub_path, index=False)
if OUTPUT_ROOT == Path("/kaggle/working"):
    sub.to_csv(OUTPUT_ROOT / "submission.csv", index=False)

print(f"\nSubmission saved: {sub_path}")
print(f"Loaded-model report saved: {model_summary_path}")
print(sub[TARGET].value_counts())
display(sub.head())
