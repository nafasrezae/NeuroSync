# NeuroSync — CBraMod Frozen, Direct Individual Prediction v0.2

## What changed and why

The previous `cbramod_frozen_v01.py` predicted a common **mean** and a signed **difference** before reconstructing the A and B ratings. In the genuine 30-dyad evaluation, inner CV selected `difference gamma = 0` in all five outer folds, so **A and B got the same predicted rating**.

This new version predicts **each individual's rating directly from that person's own externally-pretrained frozen CBraMod embedding**. Its primary comparison is against the previous Riemannian **individual** predictor and condition+behavior individual baseline, not just mean-rating MAE.

For each trial:

| Person-level row | Own EEG embedding (features) | Target |
| --- | --- | --- |
| 1 | `embedding_A` [200] | `rating_A` |
| 2 | `embedding_B` [200] | `rating_B` |

Both people are processed using the **same shared Ridge regression** (person-swap equivariant). The two targets remain **statistically dependent** and their complete dyad is always assigned to the same train or test fold.

`condition_only`, `condition_behavior`, `condition_self` and `behavior_self` are trained/evaluated as in `individual_riemannian_v01.py`, but for the two `self` models the input EEG representation is now **200-dimensional CBraMod**, not Riemannian SPD.

- `condition_only`: only the trial condition, train-fold condition means.
- `condition_behavior`: condition plus observed trial synchronization; repeated for both persons.
- `condition_self`: condition plus residual correction from **own CBraMod embedding**.
- **`behavior_self`**: condition+observed behavior plus residual correction from **own CBraMod embedding**. **Primary comparison.**
- `prior_riemannian_behavior_self`: **already-saved** previous OOF predictions for the Riemannian `behavior_self` model, only for comparison; **never retrained or used to fit the CBraMod model**.

Optional secondary view `self_partner`: own embedding concatenated with partner embedding, in the correct order for A and B. It is not necessary for the primary experiment.

## Files in ZIP

- `modeling/cbramod_individual_v02.py`: new evaluator; **does not replace original modules**.
- `modeling/tests/test_cbramod_individual_v02.py`: 11 synthetic tests.
- `README_CBRAMOD_INDIVIDUAL_v02.md`: this document.

## Required files that you already have

- `modeling/cbramod_frozen_v01.py`
- `modeling/individual_riemannian_v01.py` plus its existing imported modules
- `outputs/modeling/cbramod_frozen_v01/sub-XX/embeddings.npz` and `complete.json` for all 30 valid dyads (from your successful `--all`)
- `outputs/connectivity/trial_targets_all.csv`
- Behavioral source features from the previous successful individual model run
- `external/CBraMod/pretrained_weights/pretrained_weights.pth` (the same checkpoint used for the cached embeddings)
- `outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv` to audit exactly matching historical condition/behavior baseline and to compare the frozen prior individual Riemannian model

**No `--all`, no new encoder extraction, no new checkpoint download, no CBraMod fine-tuning, and no changes to earlier model files are needed.** CBraMod is already frozen during the old extraction and the new script only reads the caches.

## Install and run on Mac

Copy the downloaded ZIP to `~/Downloads` if necessary, then:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_CBraMod_Individual_v02.zip -d .

python -m unittest discover -s modeling/tests -p 'test_cbramod_individual_v02.py' -v

# One outer fold: engineering smoke test, not a reportable result
python modeling/cbramod_individual_v02.py --smoke

# All 5 outer pair-held-out folds; main result
python modeling/cbramod_individual_v02.py --evaluate
```

On Macs with heavy BLAS threading, you may run the evaluation with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python modeling/cbramod_individual_v02.py --evaluate
```

Optional exploratory own+partner embedding ablation **after** the primary analysis:

```bash
python modeling/cbramod_individual_v02.py --evaluate --views self self_partner
```

Avoid using the performance of this secondary view to redefine the final test after seeing the results.

## Main output files

All new files are written under `outputs/modeling/cbramod_individual_v02/`:

- `summary.csv`: personal A, personal B, pooled individual, mean and signed difference MAE/RMSE/R².
- `paired_model_comparisons.csv`: paired-dyad bootstrap differences with 95% exploratory intervals; focus on `behavior_self` vs `condition_behavior`, and `behavior_self` vs `prior_riemannian_behavior_self`, especially `target=pooled` and `target=difference_A_minus_B`.
- `oof_individual_predictions.csv`: OOF predictions for individual A and B, all trial keys/folds, and historical Riemannian personal predictions for comparison.
- `chosen_parameters.csv`: selected train-only alpha/gamma parameters per outer fold.
- `run_info.json`: analysis setup and limitations.

`--smoke` writes to the `smoke/` subfolder and **does not** perform the historical full-cohort audit; `--evaluate` **requires** the historical OOF file and stops if IDs, folds, ratings, condition-only or behavioral baselines do not match.

## Methodological safeguards

1. Exactly the 1198 canonical QC-approved trial keys from 30 accepted dyads; target alignment verified **before modeling**, no silent inner or outer join.
2. Train/test strictly split by **dyad** (5 outer GroupKFold; 4 inner GroupKFold). A and B from a dyad never land in different folds.
3. The externally pretrained **frozen** CBraMod encoder did not use the current Joint Agency labels when extracting embeddings. Target-dependent scaling and Ridge fitting occur exclusively within training folds. Any checkpoint mismatch in cached person embeddings raises an error.
4. Explicit **zero-EEG gamma** is included, so the selector can fall back to behavioral or condition baseline if CBraMod is unhelpful.
5. *Direct* person-level targets: `rating_A` and `rating_B`, **not** the average or difference as a fit target. Mean and difference metrics are derived afterward from held-out individual predictions.
6. Swapping A/B in both features and targets swaps predicted A/B. Identical own embeddings would yield identical ratings only when the input information is genuinely identical.
7. Same-trial behavior is **post-performance**, not a before-the-trial predictor.
8. The pairs have already been used repeatedly for exploratory model selection. Nested CV protects each fit from pair leakage **but does not provide a newly independent test set**. All comparisons remain exploratory until externally replicated.
9. Pair-bootstrap intervals assume the **30 pairs** as sampling units (not 2396 independent person-trial targets).
10. Frozen trial embeddings are averages over channels/patches/windows; they may omit meaningful spatial or temporal structure. No guarantee of improvement.

## Reading results

On the same cohort, the already-observed benchmarks were approximately:

| Previous model | Pooled individual MAE |
| --- | ---: |
| Condition-only | 1.2381 |
| Condition + Behavior | 1.1124 |
| **Riemannian Behavior + Self EEG** | **1.0829** |
| Frozen CBraMod with mean/difference heads | 1.1149 |

These **are not results of this new version**. The new `behavior_self` result appears only after your real `--evaluate` finishes. Primary scientific question: does direct CBraMod personal decoding add predictive value beyond observed behavior, and does it match or improve on the previously frozen Riemannian personal predictions on **the same held-out dyads**?

The other crucial test is whether `behavior_self` reduces **signed-difference MAE** below **1.1686** (always-zero difference baseline). Better individual MAE alone does not establish that the model learned A-versus-B disagreement.
