# NeuroSync — Independent-Within-Brain OAS Riemannian Ablation v0.2

## Why this exists

In v0.1, both intra-brain covariance blocks were extracted from **one joint 54-channel OAS covariance**. The amount of joint OAS shrinkage depends on signals from both people. That can make an "intra-only" view depend slightly on the other participant even when its cross-brain block is excluded. This v0.2 tests an explicitly separate covariance estimator for each 27-channel person. It does **not** change earlier files or assert that a small empirical gain is reliable.

## Prerequisites

Existing v0.1 code installed at `modeling/riemannian_v01.py`, all 30 pairs' cached v0.1 `trial_covariances.npz`, original clean FIF files and `window_metadata.csv`, and the existing `outputs/connectivity/trial_targets_all.csv`.

This patch adds **one script and its unit tests**, and reuses the existing NumPy/SciPy/scikit-learn/MNE installation. It leaves `modeling/riemannian_v01.py` unchanged.

## Install and run on macOS

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Riemannian_Independent_v02.zip -d .
python -m unittest discover -s modeling/tests -p 'test_riemannian_independent_v02.py' -v
python modeling/riemannian_independent_v02.py --pair 1
python modeling/riemannian_independent_v02.py --all
python modeling/riemannian_independent_v02.py --evaluate
```

The first `--pair` run should report 40 trials and all three bands; `--all` skips cached Pair 01. Pair 02 remains excluded because of EEG QC, and Pair 05 because raw EEG is absent. `--force` can rebuild caches if needed, but there is no need to rerun ICA or the old v0.1 covariance extraction.

## What is computed?

- For each pair, use the **same nonoverlapping accepted 4-second trial windows** and 0.5-second edge trim selected by v0.1. Validate the trial IDs, number of selected windows, channels, band order and sampling frequency against v0.1.
- Separately bandpass the **continuous clean FIF** for each person using exactly the v0.1 fourth-order zero-phase Butterworth filter, bands Theta (4–8), Alpha (8–13), Beta (13–30) Hz.
- Within each trial and each person, concatenate the trimmed nonoverlapping windows and estimate an **independent** 27x27 OAS shrinkage covariance (microvolt units) plus the same trace-proportional numerical ridge. This cannot vary due solely to another person's data.
- Compute symmetric matrix logarithms of each SPD block and vectorize their upper triangles, scaling non-diagonal values by sqrt(2). For three bands, the independent-intra view has 2 x 378 x 3 = **2,268** features.
- The v0.1 full joint covariance is *reused unchanged* for contemporaneous, same-split comparisons. The original v0.1 joint-OAS intra and inter views are also included.

## Main model evaluation

`python modeling/riemannian_independent_v02.py --evaluate` compares:

| Output model suffix | Description |
|---|---|
| `condition_baseline` | Training-pair means by experimental condition |
| `riem_intra_independent_oas` | **New** truly independent OAS covariance per participant |
| `riem_intra_joint_oas_v01` | Old intra blocks from one **joint** 54x54 OAS |
| `riem_full_joint_oas_v01` | Old full 54x54 OAS, including cross-brain terms |
| `riem_inter_joint_oas_v01` | Old inter block of Log(full SPD), as in v0.1 |

Reuses the exact v0.1 five outer / four inner `GroupKFold` split by **pair**, with training-only target/condition means, train-only reference/scaler and train-only Ridge alpha / residual gamma selection. Trial labels are never fit in the test set.

## Read the results

All outputs are new and stored in `outputs/modeling/riemannian_independent_v02/`:

- `summary.csv`: out-of-fold MAE, RMSE, R², paired-by-dyad bootstrap intervals vs Condition-only
- `paired_model_comparisons.csv`: **Full minus independent Intra** and **old joint-OAS Intra minus independent Intra**, with pair-bootstrap uncertainty (negative favors the first listed model)
- `oof_predictions.csv`: one row per held-out trial, all model predictions, true rating and fold
- `chosen_parameters.csv`: selected alpha and residual gamma per model/fold
- `evaluation_info.json`: assumptions and feature counts
- `sub-XX/independent_covariances.npz` and `complete.json`: trial SPD cache and provenance

The prior `outputs/modeling/riemannian_v01/` results are **never overwritten**.

## Interpretation caveats

1. The user has repeatedly explored the same **30 pairs**; treat results as **exploratory**, even with nested pair-held-out CV. A small positive difference cannot establish confirmatory superiority.
2. Intra vs Full differs both in which covariances are measured and the number of features; even a Full advantage would not, by itself, prove neural coupling. A common soundtrack can induce synchronized signals. A matching pseudo-dyad test would still be necessary for an interbrain claim.
3. OAS plus numerical ridge guarantees positive definiteness for these analyses, but cannot remove all ocular, muscular or electrode artifacts.
4. The v0.1 PLV, PSD, Transformer, source EEG and targets remain untouched. This script requires those previous v0.1 caches to have been validly generated.
5. Low accuracy is possible, and if the new independent intra underperforms, that is scientifically useful: it shows the earlier intra-feature gain was sensitive to the covariance estimator.

## Verification performed before delivery

Five unit/integration tests passed with synthetic data, including an exact-trial-alignment integration test reading synthetic FIFs, and an additional complete 30-synthetic-pair grouped evaluation produced all expected output files. **Neither tests nor expected metrics prove performance on the real NeuroSync EEG.**
