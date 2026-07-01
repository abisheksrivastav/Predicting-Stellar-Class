# Predicting Stellar Class

Code and Kaggle notebooks for the Playground Series S6E6 multiclass stellar classification competition. The competition metric is balanced accuracy across `GALAXY`, `QSO`, and `STAR`.

The selected competition submissions finished 13th. The strongest submitted model after the private leaderboard reveal was `satck_optimized_v3_all_models`, with:

- OOF balanced accuracy: `0.970424`
- Public leaderboard: `0.97115`
- Private leaderboard: `0.97050`

## Repository layout

- `code/`: base-model training scripts for RealMLP, XGBoost, CatBoost, LightGBM, TabM, AutoGluon, and linear models.
- `ensemble/`: OOF stackers and ensemble experiments. The strongest final implementation is `ensemble/satck_optimized_v3.py`.
- `kaggle_*` and `*_kernel/`: self-contained Kaggle scripts, notebooks, and kernel metadata.

Datasets, OOF arrays, test predictions, submissions, checkpoints, logs, archives, and rejected/low-CV outputs are intentionally excluded.

## Data

Place the competition files under `input/`:

```text
input/
  train.csv
  test.csv
  sample_submission.csv
```

Some model scripts also use the original SDSS17 dataset:

```text
input/star_classification.csv
```

On Kaggle, the original dataset path used by the notebooks is:

```text
/kaggle/input/datasets/fedesoriano/stellar-classification-dataset-sdss17/star_classification.csv
```

## Strongest stacker

The private-leaderboard-best submitted configuration used all available non-stacker OOF models, including low-CV models for diversity, while training folds sequentially to control memory:

```bash
python -u ensemble/satck_optimized_v3.py \
  --run-name satck_optimized_v3_all_models \
  --include-low-cv \
  --exclude-stackers \
  --min-base-cv 0 \
  --max-base-models 0 \
  --enable-catboost-gpu \
  --no-parallel-folds \
  --l2-c-values 0.01 \
  --l2-n-jobs 1 \
  --save-rejected-submission
```

The scripts expect matching `(n_train, 3)` OOF and `(n_test, 3)` test probability arrays under the ignored `artifacts/` hierarchy.

## Notes

- All ensemble validation uses out-of-fold predictions; test predictions never participate in model selection.
- Stackers are excluded by default in the safer ensemble scripts to avoid recursive meta-model leakage.
- API tokens are read from environment variables or Kaggle Secrets and are not stored in this repository.
