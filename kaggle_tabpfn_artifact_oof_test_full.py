# Kaggle notebook code: TabPFN stacker from uploaded local artifacts.
# Paste this whole file into one Kaggle code cell, or upload/run as a notebook script.

import os
import sys
import gc
import time
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Kaggle TabPFN3 model input. Attach this Kaggle model to the notebook:
# /kaggle/input/models/prior-labsai/tabpfn-3/pytorch/default/1
#
# Set this before importing tabpfn, matching the public Kaggle notebook style.
KAGGLE_TABPFN3_CACHE = Path("/kaggle/input/models/prior-labsai/tabpfn-3/pytorch/default/1")
os.environ["TABPFN_MODEL_CACHE_DIR"] = str(KAGGLE_TABPFN3_CACHE)
os.environ["TABPFN_NO_BROWSER"] = "1"

def load_tabpfn_token_from_kaggle_secret():
    token = os.environ.get("TABPFN_TOKEN", "").strip()
    if token:
        return token

    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("TABPFN_TOKEN").strip()
    except Exception as exc:
        print("TABPFN_TOKEN not loaded from Kaggle Secrets yet:", exc)
        return ""

    if "…" in token or "..." in token:
        raise ValueError(
            "TABPFN_TOKEN looks shortened. Put the full token in Kaggle Secrets, "
            "not the displayed/truncated version."
        )

    os.environ["TABPFN_TOKEN"] = token
    print("Loaded TABPFN_TOKEN from Kaggle Secrets.")
    return token


load_tabpfn_token_from_kaggle_secret()

try:
    from IPython.display import display
except Exception:
    def display(obj):
        if hasattr(obj, "to_string"):
            print(obj.to_string())
        else:
            print(obj)

warnings.filterwarnings("ignore")


# =========================
# Install / Import TabPFN
# =========================
def ensure_tabpfn_installed():
    try:
        from tabpfn import TabPFNClassifier  # noqa: F401
        return
    except Exception:
        pass

    if shutil.which("uv") is not None:
        print("Installing tabpfn with uv...")
        subprocess.check_call(["uv", "pip", "install", "tabpfn", "--system", "-q"])
    else:
        print("Installing tabpfn with pip...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn"])


ensure_tabpfn_installed()

import torch
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from tabpfn import TabPFNClassifier


# =========================
# User Config
# =========================
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]
TARGET_MAP = {c: i for i, c in enumerate(CLASSES)}
INV_MAP = {i: c for c, i in TARGET_MAP.items()}

RUN_NAME = "tabpfn_artifact_v1"
N_FOLDS = 5
SEED = 42
N_ESTIMATORS = 2

# Keep this at 50k for Kaggle stability. Set to None only if you really want
# full-fold TabPFN training and have enough RAM/GPU time.
MAX_TRAIN_ROWS_PER_FOLD = 50_000

# Base artifacts are always read from artifacts/oof and artifacts/test.
INCLUDE_LOW_CV = False
INCLUDE_STACKERS = False

# If a flat older dataset contains stacker npy files in the base folder, these
# prefixes keep them out unless INCLUDE_STACKERS=True.
STACKER_PREFIXES = (
    "satck",
    "lr_stacker",
    "torch_lr",
    "torch_lr_all",
    "tabpfn_all",
    "ensemble_balacc",
    "blend_satck",
)

# Optional: restrict to top models by OOF CV after loading. None means all.
MAX_MODELS_BY_CV = None

EPS = 1e-15
LOGIT_CLIP = 30.0


# =========================
# Paths
# =========================
def first_existing(paths, what):
    for p in paths:
        p = Path(p)
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {what}. Tried:\n" + "\n".join(map(str, paths)))


COMP_DIR = first_existing(
    [
        "/kaggle/input/competitions/playground-series-s6e6",
        "/kaggle/input/playground-series-s6e6",
    ],
    "competition data",
)


def find_artifact_root():
    manual = [
        # Your older uploaded dataset path.
        "/kaggle/input/datasets/abisheksrivastav/artifcats/kaggle_tabpfn_all_oof_artifacts/artifacts",
        # Common Kaggle dataset layouts after upload.
        "/kaggle/input/artifcats/kaggle_tabpfn_all_oof_artifacts/artifacts",
        "/kaggle/input/kaggle-tabpfn-all-oof-artifacts/artifacts",
        "/kaggle/input/kaggle-satck-flat-base-tabpfn-no-torchlr-lowcv",
    ]
    for root in manual:
        root = Path(root)
        if (root / "oof").exists() and (root / "test").exists():
            return root
        if any(root.glob("oof_*.npy")) and any(root.glob("test_pred_*.npy")):
            return root

    roots = []
    input_root = Path("/kaggle/input")
    for oof_dir in input_root.rglob("oof"):
        root = oof_dir.parent
        test_dir = root / "test"
        if test_dir.exists() and any(oof_dir.glob("oof_*.npy")):
            roots.append(root)

    # Also support flat artifact folders with oof_*.npy and test_pred_*.npy
    for root in input_root.rglob("*"):
        if root.is_dir() and any(root.glob("oof_*.npy")) and any(root.glob("test_pred_*.npy")):
            roots.append(root)

    roots = sorted(set(roots), key=lambda p: len(str(p)))
    if roots:
        print("Auto artifact roots found:")
        for r in roots[:10]:
            print(" ", r)
        return roots[0]

    print("Top-level Kaggle inputs:")
    for p in sorted(input_root.iterdir()):
        print(" ", p)
    raise FileNotFoundError("Could not find uploaded artifact root with oof/test npy files.")


ARTIFACT_ROOT = find_artifact_root()

if (ARTIFACT_ROOT / "oof").exists() and (ARTIFACT_ROOT / "test").exists():
    OOF_DIR = ARTIFACT_ROOT / "oof"
    TEST_DIR = ARTIFACT_ROOT / "test"
else:
    # Flat folder layout.
    OOF_DIR = ARTIFACT_ROOT
    TEST_DIR = ARTIFACT_ROOT

LOW_CV_OOF_DIR = ARTIFACT_ROOT / "low_cv" / "oof"
LOW_CV_TEST_DIR = ARTIFACT_ROOT / "low_cv" / "test"
STACKER_OOF_DIR = ARTIFACT_ROOT / "stackers" / "oof"
STACKER_TEST_DIR = ARTIFACT_ROOT / "stackers" / "test"
STACKER_LOW_OOF_DIR = ARTIFACT_ROOT / "stackers" / "low_cv" / "oof"
STACKER_LOW_TEST_DIR = ARTIFACT_ROOT / "stackers" / "low_cv" / "test"


# =========================
# TabPFN3 model cache
# =========================
def find_readonly_tabpfn_cache():
    candidates = [
        # Exact path used by Kaggle model inputs.
        KAGGLE_TABPFN3_CACHE,
        # Sometimes Kaggle exposes model inputs under a shorter slug.
        Path("/kaggle/input/tabpfn-3/pytorch/default/1"),
        Path("/kaggle/input/prior-labsai-tabpfn-3/pytorch/default/1"),
        Path("/kaggle/input/tabpfn-3"),
    ]

    for path in candidates:
        if (path / "config.json").exists():
            return path

    hits = []
    for config in Path("/kaggle/input").rglob("config.json"):
        text = str(config).lower()
        if "tabpfn" in text or "prior" in text:
            hits.append(config.parent)

    if hits:
        print("TabPFN cache candidates:")
        for h in hits[:20]:
            print(" ", h)
        return hits[0]

    print("\nTabPFN3 model cache not found.")
    print("Expected exact path:")
    print(" ", KAGGLE_TABPFN3_CACHE / "config.json")
    print("\nTop-level /kaggle/input folders:")
    for p in sorted(Path("/kaggle/input").iterdir()):
        print(" ", p)
    raise FileNotFoundError(
        "Attach the Kaggle model input: prior-labsai/tabpfn-3/PyTorch/default/1. "
        "It must contain config.json."
    )


READONLY_MODEL_CACHE = find_readonly_tabpfn_cache()
WORK_MODEL_CACHE = Path("/kaggle/working/tabpfn3_model_cache")

if not (WORK_MODEL_CACHE / "config.json").exists():
    print("Copying TabPFN3 cache to writable /kaggle/working...")
    if WORK_MODEL_CACHE.exists():
        shutil.rmtree(WORK_MODEL_CACHE)
    shutil.copytree(READONLY_MODEL_CACHE, WORK_MODEL_CACHE)

os.environ["TABPFN_MODEL_CACHE_DIR"] = str(WORK_MODEL_CACHE)
os.environ["TABPFN_NO_BROWSER"] = "1"


def find_tabpfn_checkpoint(folder):
    folder = Path(folder)
    patterns = [
        "*.ckpt",
        "*.pt",
        "*.pth",
        "*.bin",
        "*.safetensors",
    ]
    hits = []
    for pattern in patterns:
        hits.extend(folder.rglob(pattern))

    hits = [p for p in hits if p.is_file()]
    ckpt_hits = [p for p in hits if p.suffix == ".ckpt"]
    if ckpt_hits:
        hits = ckpt_hits

    if not hits:
        if os.environ.get("TABPFN_TOKEN", "").strip():
            print(
                "\nNo local TabPFN checkpoint file found, but TABPFN_TOKEN is set. "
                "TabPFN will download weights into the writable cache."
            )
            return None

        print("\nNo TabPFN checkpoint file found in:")
        print(" ", folder)
        print("\nFirst files in this folder:")
        shown = 0
        for p in folder.rglob("*"):
            if p.is_file():
                print(" ", p)
                shown += 1
            if shown >= 80:
                break
        raise FileNotFoundError(
            "TabPFN config.json is present, but model weights were not found. "
            "Attach a Kaggle model input containing .ckpt weights, or set TABPFN_TOKEN "
            "in Kaggle Secrets so TabPFN can download the weights."
        )

    hits = sorted(hits, key=lambda p: (0 if "classifier" in p.name.lower() else 1, len(str(p))))
    return hits[0]


TABPFN_MODEL_PATH = find_tabpfn_checkpoint(WORK_MODEL_CACHE)

print("Competition dir:", COMP_DIR)
print("Artifact root:", ARTIFACT_ROOT)
print("OOF dir:", OOF_DIR)
print("Test dir:", TEST_DIR)
print("Readonly TabPFN cache:", READONLY_MODEL_CACHE)
print("Writable TabPFN cache:", WORK_MODEL_CACHE)
print("TabPFN model path:", TABPFN_MODEL_PATH)
print("TABPFN_TOKEN set:", bool(os.environ.get("TABPFN_TOKEN", "").strip()))
print("CUDA:", torch.cuda.is_available(), "GPUs:", torch.cuda.device_count())


# =========================
# Load competition data
# =========================
train = pd.read_csv(COMP_DIR / "train.csv", index_col="id")
test = pd.read_csv(COMP_DIR / "test.csv", index_col="id")
sample = pd.read_csv(COMP_DIR / "sample_submission.csv")

y = train[TARGET].map(TARGET_MAP).astype(int).values
N = len(train)
M = len(test)

print(f"Train: {N:,} Test: {M:,}")
print("Class dist:", dict(zip(*np.unique(y, return_counts=True))))


# =========================
# Prediction loading helpers
# =========================
def is_stacker_name(name):
    return name.startswith(STACKER_PREFIXES)


def base_name_from_oof(path):
    stem = Path(path).stem
    if stem.startswith("oof_"):
        return stem[4:]
    return stem


def test_candidates(test_dir, name):
    return [
        test_dir / f"test_pred_{name}.npy",
        test_dir / f"test_preds_{name}.npy",
        test_dir / f"test_{name}.npy",
        test_dir / f"pred_{name}.npy",
        test_dir / f"preds_{name}.npy",
    ]


def discover_pairs(oof_dir, test_dir, source):
    pairs = []
    if not oof_dir.exists() or not test_dir.exists():
        return pairs

    for oof_path in sorted(oof_dir.glob("oof_*.npy")):
        name = base_name_from_oof(oof_path)
        if (not INCLUDE_STACKERS) and is_stacker_name(name):
            continue

        test_path = next((p for p in test_candidates(test_dir, name) if p.exists()), None)
        if test_path is None:
            print(f"Skip missing test pair: {name}")
            continue

        pairs.append((name, oof_path, test_path, source))

    return pairs


def softmax(x):
    x = x.astype(np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def normalize_probs(arr, expected_rows, name):
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr.mean(axis=0)
    if arr.shape == (3, expected_rows):
        arr = arr.T

    if arr.shape != (expected_rows, 3):
        raise ValueError(f"{name}: expected {(expected_rows, 3)}, got {arr.shape}")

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

    return softmax(arr).astype(np.float32)


def prob_to_logit(p):
    p = np.clip(p, EPS, 1.0 - EPS).astype(np.float64)
    return np.clip(np.log(p / (1.0 - p)), -LOGIT_CLIP, LOGIT_CLIP).astype(np.float32)


def make_raw_features(train_df, test_df):
    tr = train_df.drop(columns=[TARGET]).copy()
    te = test_df.copy()
    both = pd.concat([tr, te], axis=0)

    for c in both.columns:
        if str(both[c].dtype) in ("object", "category", "bool"):
            codes, _ = pd.factorize(both[c].astype(str), sort=False)
            both[c] = codes.astype(np.float32)
        else:
            both[c] = pd.to_numeric(both[c], errors="coerce")
            med = both[c].median()
            both[c] = both[c].fillna(med).astype(np.float32)

    raw_train = both.iloc[: len(tr)].values.astype(np.float32)
    raw_test = both.iloc[len(tr) :].values.astype(np.float32)
    return raw_train, raw_test


# =========================
# Discover and load artifacts
# =========================
pairs = []
pairs += discover_pairs(OOF_DIR, TEST_DIR, "base")

if INCLUDE_LOW_CV:
    pairs += discover_pairs(LOW_CV_OOF_DIR, LOW_CV_TEST_DIR, "low_cv")

if INCLUDE_STACKERS:
    pairs += discover_pairs(STACKER_OOF_DIR, STACKER_TEST_DIR, "stacker")
    if INCLUDE_LOW_CV:
        pairs += discover_pairs(STACKER_LOW_OOF_DIR, STACKER_LOW_TEST_DIR, "stacker_low_cv")

print(f"Discovered pairs: {len(pairs)}")
if len(pairs) == 0:
    raise RuntimeError("No oof/test_pred npy pairs found.")

loaded = []
rows = []

print("\nLoading models:")
for name, oof_path, test_path, source in pairs:
    try:
        o = normalize_probs(np.load(oof_path), N, f"oof_{name}")
        t = normalize_probs(np.load(test_path), M, f"test_pred_{name}")
        cv = balanced_accuracy_score(y, np.argmax(o, axis=1))
        ll = log_loss(y, o, labels=[0, 1, 2])

        loaded.append((name, prob_to_logit(o), prob_to_logit(t), cv, ll, source))
        rows.append({"name": name, "source": source, "cv": cv, "logloss": ll})
        print(f"{name:30s} {source:12s} CV={cv:.6f} logloss={ll:.6f}")
    except Exception as e:
        print(f"SKIP {name}: {e}")

if len(loaded) == 0:
    raise RuntimeError("No valid models loaded.")

summary = pd.DataFrame(rows).sort_values("cv", ascending=False).reset_index(drop=True)
summary.to_csv(f"{RUN_NAME}_loaded_models.csv", index=False)
display(summary.head(50))

if MAX_MODELS_BY_CV is not None and len(loaded) > MAX_MODELS_BY_CV:
    keep_names = set(summary.head(MAX_MODELS_BY_CV)["name"])
    loaded = [x for x in loaded if x[0] in keep_names]
    print(f"Keeping top {MAX_MODELS_BY_CV} models by OOF CV.")

X_stack = np.concatenate([x[1] for x in loaded], axis=1).astype(np.float32)
X_stack_test = np.concatenate([x[2] for x in loaded], axis=1).astype(np.float32)

del loaded
gc.collect()

X_raw, X_raw_test = make_raw_features(train, test)
X_all = np.concatenate([X_stack, X_raw], axis=1).astype(np.float32)
X_test_all = np.concatenate([X_stack_test, X_raw_test], axis=1).astype(np.float32)

del X_stack, X_stack_test, X_raw, X_raw_test
gc.collect()

print("Final TabPFN features:", X_all.shape, X_test_all.shape)


# =========================
# Train CV TabPFN stacker
# =========================
def fit_sample_indices(train_idx, fold_seed):
    train_idx = np.asarray(train_idx)
    if MAX_TRAIN_ROWS_PER_FOLD is None or len(train_idx) <= MAX_TRAIN_ROWS_PER_FOLD:
        return train_idx

    fit_idx, _ = train_test_split(
        train_idx,
        train_size=MAX_TRAIN_ROWS_PER_FOLD,
        random_state=fold_seed,
        stratify=y[train_idx],
    )
    return np.sort(fit_idx)


def tabpfn_device():
    n_gpu = torch.cuda.device_count()
    if n_gpu >= 2:
        return ["cuda:0", "cuda:1"]
    if n_gpu == 1:
        return "cuda"
    return "cpu"


device = tabpfn_device()
print("TabPFN device:", device)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof = np.zeros((N, 3), dtype=np.float32)
test_pred = np.zeros((M, 3), dtype=np.float32)
fold_scores = []

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_all, y), 1):
    t0 = time.time()
    fit_idx = fit_sample_indices(tr_idx, SEED + fold)
    print(f"\nFold {fold}/{N_FOLDS}: fit rows {len(fit_idx):,}/{len(tr_idx):,}")

    clf_kwargs = dict(
        device=device,
        n_estimators=N_ESTIMATORS,
        balance_probabilities=True,
    )
    if TABPFN_MODEL_PATH is not None:
        clf_kwargs["model_path"] = str(TABPFN_MODEL_PATH)

    clf = TabPFNClassifier(**clf_kwargs)

    clf.fit(X_all[fit_idx], y[fit_idx])

    val_prob = clf.predict_proba(X_all[val_idx]).astype(np.float32)
    tst_prob = clf.predict_proba(X_test_all).astype(np.float32)

    val_prob = normalize_probs(val_prob, len(val_idx), f"fold{fold}_val")
    tst_prob = normalize_probs(tst_prob, M, f"fold{fold}_test")

    oof[val_idx] = val_prob
    test_pred += tst_prob / N_FOLDS

    score = balanced_accuracy_score(y[val_idx], np.argmax(val_prob, axis=1))
    fold_scores.append(score)
    print(f"Fold {fold} BAC={score:.6f} time={(time.time() - t0) / 60:.1f} min")

    del clf, val_prob, tst_prob
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

overall = balanced_accuracy_score(y, np.argmax(oof, axis=1))
overall_ll = log_loss(y, oof, labels=[0, 1, 2])

print("\n" + "=" * 60)
print(f"Overall OOF CV: {overall:.6f} logloss={overall_ll:.6f}")
print("Fold scores:", [round(x, 6) for x in fold_scores])
print("=" * 60)


# =========================
# Save outputs
# =========================
np.save(f"oof_{RUN_NAME}.npy", oof)
np.save(f"test_pred_{RUN_NAME}.npy", test_pred)

sub = sample.copy()
sub[TARGET] = np.argmax(test_pred, axis=1)
sub[TARGET] = sub[TARGET].map(INV_MAP)

score_name = f"submission_{RUN_NAME}_auc_na_cv_{overall:.6f}.csv"
sub.to_csv("submission.csv", index=False)
sub.to_csv(score_name, index=False)

pd.DataFrame(
    {
        "fold": np.arange(1, N_FOLDS + 1),
        "balanced_accuracy": fold_scores,
    }
).to_csv(f"{RUN_NAME}_fold_scores.csv", index=False)

print("\nSaved:")
print(f"  oof_{RUN_NAME}.npy")
print(f"  test_pred_{RUN_NAME}.npy")
print("  submission.csv")
print(f"  {score_name}")
print(f"  {RUN_NAME}_loaded_models.csv")
print(f"  {RUN_NAME}_fold_scores.csv")
print("\nSubmission class counts:")
print(sub[TARGET].value_counts())
