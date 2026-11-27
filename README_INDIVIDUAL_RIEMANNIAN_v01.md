# NeuroSync — Phase 2: Individual Joint Agency Regression (v1.0)

## Question
Can we predict **each** participant's 1–7 Joint Agency rating from their own EEG, their partner's EEG, and the cross-person covariance structure? This is **not** another prediction of the dyadic average. The two original targets are retained and each scored on unseen dyads.

## Inputs (already present from Phase 1)

This ZIP **adds only** `modeling/individual_riemannian_v01.py` and its tests. It **does not** overwrite earlier scripts, target labels, preprocessing or saved models.

Required files in `~/NeuroSync`:

- `modeling/riemannian_v01.py`, `modeling/riemannian_independent_v02.py`, `modeling/behavior_riemannian_v01.py`, `modeling/behavior_erp_v01.py` (from earlier installed versions)
- `outputs/connectivity/trial_targets_all.csv` with `rating_A`, `rating_B`, `rating_mean`, `condition`, `pair`, `trial`
- `outputs/modeling/riemannian_v01/sub-XX/trial_covariances.npz`
- `outputs/modeling/riemannian_independent_v02/sub-XX/independent_covariances.npz`
- `outputs/modeling/behavior_erp_v01/sub-XX/features.csv` with `mean_synchronization_performance`

Same QC cohort as Phase 1: **30 pairs; 1198 trials; 2396 dependent person–trial labels**. Pair 02 excluded for EEG QC, Pair 05 lacks EEG, and the two known missing-window trials (08/11 and 17/31) remain excluded. A/B are taken directly from the validated `rating_A` and `rating_B` columns. It checks `rating_mean == (rating_A + rating_B)/2`, but **does not train on `rating_mean`**.

## Install and test

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Individual_Riemannian_v01.zip -d .
python -m unittest discover -s modeling/tests -p 'test_individual_riemannian_v01.py' -v
```

## Run

Start with a short one-fold smoke test of the simplest model:

```bash
python modeling/individual_riemannian_v01.py --smoke --views self
```

Optional smoke test of all three EEG representations:

```bash
python modeling/individual_riemannian_v01.py --smoke
```

Then full **5-fold outer, 4-fold inner dyad-separated** assessment:

```bash
python modeling/individual_riemannian_v01.py --evaluate
```

The full run can take substantially longer than earlier small-feature Ridge baselines because 2,396 person-trial examples and up to 4,455 EEG features are fit across multiple nested folds. For a lower-compute first pass:

```bash
python modeling/individual_riemannian_v01.py --evaluate --views self
```

**Important:** An `--evaluate --views self` run writes to the same versioned output folder as the full view run. If you want to keep both result tables, copy or rename the first output folder before running a different view selection. The source EEG and prior model outputs are never overwritten.

## Exchange-equivariant design

A and B both use a **single shared person-level model**, with separate inputs and outputs:

| Prediction | Own feature | Partner feature | Optional cross feature | Label |
|---|---|---|---|---|
| A | Independent OAS `A` | Independent OAS `B` | Joint log-SPD block `AB` | `rating_A` |
| B | Independent OAS `B` | Independent OAS `A` | Joint log-SPD block `BA` | `rating_B` |

Changing A/B identities swaps the self/partner inputs and their predicted scores; it does not map both labels to one joint rating. Features use **theta/alpha/beta** covariances from the existing clean EEG cache. Cross-block from a log of joint OAS covariance is an *associational covariance feature*, not a proof of neural coupling; its comparison is an exploratory sensitivity analysis.

The three **views** are:

- `self`: 1134 own EEG log-SPD features/person (3 × 378).
- `self_partner`: 2268 own + partner features/person.
- `self_partner_inter`: 4455 own + partner + orientation-specific cross-block features/person.

For each view, two models are fit:

- `condition_<view>`: condition-only baseline + EEG residual correction.
- `behavior_<view>`: condition + same-trial synchronization baseline + EEG residual correction.

Two additional baselines are `condition_only` and `condition_behavior`. All models directly optimize **individual rating** errors, not the average rating. The same-trial behavior baseline is usable **only after observing performance**.

## Validation and what is and is not held out

- Outer `GroupKFold(5)` separates **pairs**, not trials or people. Each pair's ratings A/B are always in the same fold.
- Within each outer-training set, nested `GroupKFold(4)` chooses behavior alpha/gamma and EEG alpha/gamma based on pair-averaged personal MAE.
- The independent person covariance features are computed without labels. Log-Euclidean reference vectors and scalers, imputers, Ridge weights, condition means, and tuning choices are always fit **on training pairs only**.
- `gamma=0` is an available choice, so EEG is allowed to add nothing.
- Overlap is explicitly checked. Test labels never tune parameters.
- All 30 pairs have appeared in other exploratory experiments; these are not untouched external test pairs. Avoid claims of final validation or a statistically confirmed EEG effect.

## Output files

`outputs/modeling/individual_riemannian_v01/` (or `/smoke/` for smoke):

- **`summary.csv`** — held-out MAE, RMSE, R², % within ±0.5 and ±1, by model and by target `A`, `B`, `pooled`, `mean`, `difference_A_minus_B`. The `pooled` rows summarize both participants (2 × trial count), *not* independent samples.
- **`paired_model_comparisons.csv`** — dyad-bootstrap paired comparisons, separate for A, B, and pooled. Negative `pair_avg_MAE_1_minus_2` favors `model_1`.
- **`oof_individual_predictions.csv`** — `rating_A`, `rating_B`, `rating_mean`, condition, fold, predictions `..._A`, `..._B`, `..._mean`, `..._difference_A_minus_B` per held-out trial.
- **`chosen_parameters.csv`** — training-only alpha/gamma selection by outer fold and EEG view.
- **`pair_errors.csv`** — individual A and B MAE per dyad, plus descriptive mean rating/disagreement.
- **`run_info.json`** — data and validation metadata.

The first full run uses the same 1198 trials as Phase 1. New personal-rating MAEs **must not be directly compared** with Phase 1 MAE=0.9115, because the targets differ: 2396 individual ratings vs 1198 joint averages.

## Interpretation priorities

1. Does `behavior_self` beat `condition_behavior` for each person on unseen dyads?
2. Does adding the partner's EEG (`behavior_self_partner`) improve over `behavior_self`?
3. Does the oriented cross block improve further, or worsen generalization?
4. Do differences `pred_A - pred_B` track the true disagreement `rating_A - rating_B`, or do the predictions collapse to the same number?
5. Are gains consistent across held-out dyads, or driven by a few pairs?

This version deliberately starts with a low-variance interpretable model. Only if relevant EEG signal generalizes should we move to the original proposed **two temporal Transformers + gate**, with orientation-preserving inputs and two individual outputs.
