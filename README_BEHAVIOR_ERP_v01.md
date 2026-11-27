# NeuroSync: Behavioral Synchronization + Auditory N1/P2 ERP v0.1

**Goal:** Assess whether each trial's observed behavioral coordination and scalp auditory ERPs add out-of-dyad predictive information for **mean joint-agency rating**. This is an exploratory addition to the previously completed condition/PLV/PSD/Riemannian baselines, not a replication claim.

## Scientific provenance

- Dataset: Zhou et al., Joint Agency EEG Dataset, NEMAR on007471 / OpenNeuro ds007471. https://nemar.org/dataset/on007471
- Article: Zhou et al. (2026), *Attentional engagement strengthens joint agency*, *Acta Psychologica* 266:106849, DOI https://doi.org/10.1016/j.actpsy.2026.106849
- Article method (Section 2.6.3.1): identify beat onsets from the **melody/higher-pitch** part; baseline-correct each auditory epoch using **−100 to 0 ms**; average N1 amplitude **75–115 ms**, P2 amplitude **125–185 ms**, and derive P2−N1.
- Original principal analysis used **CORRMAP-selected auditory ICA components** and mastoid reference. The supplementary electrode analysis used **Fz for N1** and **FCz for P2**. **This package uses neither the original auditory ICA filters nor the paper's original preprocessing**. Instead it extracts scalp-electrode ERP proxies from the EXISTING NeuroSync clean FIFs with 0.5–45 Hz filtering, 250 Hz resampling, artifact ICA and per-participant average reference. **Do not call the ERP amplitudes a paper replication.**
- Observed `MeanSynchronizationPerformance` comes from the original per-trial behavioral file or already-validated preprocessing `trial_metadata.csv`. Larger values denote larger average normalized onset asynchrony and therefore **worse** behavioral synchronization, not better synchronization.

## Install

Copy `NeuroSync_Behavior_ERP_v01.zip` to your Mac's `~/Downloads/` and run:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Behavior_ERP_v01.zip -d .
python -m unittest discover -s modeling/tests -p 'test_behavior_erp_v01.py' -v
```

Requires NumPy, pandas, scipy, scikit-learn, MNE-Python already installed by the preprocessing/modeling pipeline. No additional dependencies are required.

## Extract and evaluate

```bash
cd ~/NeuroSync
python modeling/behavior_erp_v01.py --pair 1
python modeling/behavior_erp_v01.py --all
python modeling/behavior_erp_v01.py --evaluate
```

The extraction uses **only the 30 QC-accepted pairs** (02 omitted due to preprocessing quality, 05 absent), and all 40 behavioral trials per pair, even if some have too few clean ERP beats. The final feature/model join is restricted to the **1198 retained-trial targets** from the connectivity pipeline; `--evaluate` refuses any feature/target key mismatch. Trials with too few valid ERP beat epochs are retained with NaN ERP features (never silently dropped), imputed by fitting a median on training dyads **only**. If fewer than 70% of retained trials have valid ERP data, evaluation stops and asks for investigation.

The pair-level extraction and the CV evaluation don't overwrite previous data or output files. `--pair 1` and `--all` use source-fingerprint caching. To force recalc after changing preprocessing:

```bash
python modeling/behavior_erp_v01.py --pair 1 --force
python modeling/behavior_erp_v01.py --all --force
```

Optional root override for alternate directory: `--root /some/path/NeuroSync`.

## How exact event alignment is preserved

1. Read the existing validated `outputs/preprocessing/sub-XX/trial_metadata.csv`, including original per-trial `event_S105_s`, `performance_start_s`, `performance_end_s`, `part_A`, `part_B`.
2. Read the original `dataset/sub-XX/eeg/sub-XX_task-jointaction_events.tsv` (the actual stimulus markers, not guessed periodic beat timings).
3. In every trial, verify the fifth S128 metronome marker matches the validated performance start (within 12 ms).
4. **Which performer plays melody/high-pitch changes by trial.** If `part_A=0` use left performer S128 after the five metronome clicks. If `part_B=0` use right performer S4. Both participants' EEGs are epoched around the SAME selected audible note onsets. No sorting notes by rating or using the wrong stream for half the trials.
5. Restrict onsets to the validated current trial/performance interval. At least six valid selected markers are required; unreasonable event counts cause a clear error.
6. Read `A_clean_raw.fif` and `B_clean_raw.fif` with MNE; extract **Fz and FCz from both persons** around salient note onsets. Per beat: −100 to +200 ms, baseline −100..0, then 75–115 ms N1, 125–185 ms P2. Reject entire beat if either participant or sensor exceeds the fixed 120 μV absolute or 200 μV peak-to-peak limit. If fewer than six survive, mark ERP as missing, preserve trial ID and label.
7. Output 12 electrode ERP features (N1, P2, P2−N1 × Fz/FCz × A/B) plus observed behavioral mean asynchrony. These are exploratory electrode features, not independent 12 biological measurements: P2−N1 is algebraically dependent on N1 and P2.

`MeanSynchronizationPerformance` is post-performance observed behavior: **it must not be claimed as a predictor available before a performance occurs**. This distinguishes explanatory trial-wise modeling from advance/online forecasting.

## Models and testing

Exact same outer 5-fold `GroupKFold` **by pair** (24 train, 6 test pairs), with inner pair-group cross-validation for feature Ridge penalty `alpha` and residual multiplier `gamma`. Conditions are train-only fixed baselines; all imputers, scalers, coefficients and hyperparameters fit on training dyads only. Regression target remains **rating_mean**, not the individual `rating_A`/`rating_B` targets that belong to NeuroSync project section II.

| Model | Input on top of train-only condition mean |
|---|---|
| `condition_baseline` | No behavioral or EEG features |
| `condition_plus_behavior` | 1 observed mean synchronization/asynchrony feature |
| `condition_plus_erp` | 12 scalp auditory ERP features |
| `condition_plus_behavior_erp` | Both feature sets (13 features) |

This package selects on inner dyad-average MAE and evaluates on *outer held-out dyads*. It reports held-out MAE, RMSE, R², % within 0.5/1.0 units, and pair-bootstrap descriptive uncertainty intervals. In particular, `paired_model_comparisons.csv` directly tests the added value of ERP **over behavior** rather than just relative to condition baseline. Paired bootstrap intervals may include zero; don't treat them as confirmatory p-values. The 30 pairs have already been reused for multiple experimental model searches, so any improvements remain exploratory; an independent replication cohort would be needed to confirm.

## Output files

All outputs are isolated under `outputs/modeling/behavior_erp_v01/`:

- `sub-XX/features.csv`: behavior + scalp ERP features, key `(pair,trial)`; no ratings in this table.
- `sub-XX/complete.json`: provenance and event counts for caching.
- `summary.csv`: held-out metrics for the four specified regressors.
- `oof_predictions.csv`: one *held-out* prediction for every retained trial; no training-score masquerade.
- `chosen_parameters.csv`: selected `alpha` and `gamma` in each outer fold.
- `paired_model_comparisons.csv`: including `Condition+Behavior+ERP` versus `Condition+Behavior`.
- `pair_errors.csv`: MAE for each pair and model.
- `feature_coverage.csv`: count of selected/usable events and missing behavioral observations per trial.
- `evaluation_info.json`: model assumptions, split logic, features and provenance.

## Diagnostics if errors occur

- `missing ...events.tsv`: original BIDS `dataset/sub-XX/eeg` folder not at the expected path. Check spelling/structure; avoid inventing event onsets.
- `fifth S128 != validated performance start`: saved preprocessing trial alignment and original source events disagree (or an added offset was configured); inspect `trial_metadata.csv` rather than ignoring this.
- `expected exactly one high/melody performer`: inconsistent `part_A/part_B` labels; review BIDS behavioral table and preprocessing.
- `behavioral labels disagree`: raw BIDS TSV and preprocessed trial metadata are misaligned. Stop rather than silently merging.
- `EEG/behavior feature trial keys do not match`: rerun the correct existing preprocessing/connectivity extraction, do not drop missing trials to boost scores.
- `ERP coverage <70%`: QC indicates ERP measurement failed in too many trials. Examine artifact cleaning and event markers.

## What was tested before distribution

Eight Python unit/integration tests passed, including actual synthetic `FIF` + original-format `events.tsv` + preprocessed `trial_metadata.csv` processing for 40 synthetic trials; a separate 10 synthetic dyad complete GroupCV test saved all report files. **No model performance on the real dataset is claimed until you run it on your Mac.**
