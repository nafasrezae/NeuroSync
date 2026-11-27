# NeuroSync Behavior + ERP trial alignment — patch v0.1.1

## What happened

`--all` correctly extracts all **40 behavioral/ERP trials per pair** (1200 total across the 30 retained pairs). But the canonical `outputs/connectivity/trial_targets_all.csv` contains **1198** QC-approved trial keys: Pair 08 / Trial 11 and Pair 17 / Trial 31 have no eligible retained EEG connectivity windows. The original evaluation erroneously required the ERP feature key set to be *exactly equal* to the connectivity cohort, even when the ERP features correctly covered those two extra behavioral trials.

## Fix

- **Source ERP features remain unchanged**; original 40-trial files are preserved.
- Evaluation requires that **every canonical target** appears exactly once in ERP features.
- Exactly the two **known QC-excluded feature-only keys** `(8,11)` and `(17,31)` may be omitted from modeling. An unexpected extra or any missing canonical target causes a hard failure.
- A CSV audit `outputs/modeling/behavior_erp_v01/excluded_feature_only_trials.csv` records excluded keys.
- Outer/inner GroupKFold, label definitions, scaling, imputation, and models are unchanged.

## Install

Copy the ZIP into `~/Downloads`:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Behavior_ERP_Alignment_Fix_v011.zip -d .
python -m unittest discover -s modeling/tests -p 'test_behavior_erp_alignment_v011.py' -v
python modeling/behavior_erp_v01.py --evaluate
```

**Do not rerun `--all`:** per-pair extraction already completed correctly and no EEG or event recomputation is needed. Updating the script changes its source fingerprint, so another `--all` would unnecessarily refresh otherwise valid caches.

## Expected run

- Log: `Excluding feature-only trials absent from connectivity QC targets: [(8, 11), (17, 31)]`
- `Loaded 1198 trials, 30 independent pairs`
- Five full outer folds of held-out dyads and the final summary.
- Results saved in `outputs/modeling/behavior_erp_v01/`.

Smoke/integration tests use synthetic data; real-data performance cannot be known until evaluation on the Mac.
