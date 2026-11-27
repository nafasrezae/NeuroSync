# NeuroSync — Individual Rating Agreement & Disagreement Audit v0.1

**Purpose:** determine whether the models trained in Phase 2 predict the *difference* between participants' self-reported Joint Agency ratings, or whether their apparently improved individual MAE mainly comes from predicting the *shared level* of agency. No model is retrained.

## Quick start (Mac)

Download the ZIP to `~/Downloads`, then run:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Individual_Disagreement_v01.zip -d .

python -m unittest discover \
  -s modeling/tests \
  -p 'test_individual_disagreement_v01.py' -v

python modeling/individual_disagreement_v01.py
```

The script reads **only**:

`outputs/modeling/individual_riemannian_v01/oof_individual_predictions.csv`

If it is missing, run the existing `python modeling/individual_riemannian_v01.py --evaluate` first. Do **not** point it at `.../smoke/` for a research evaluation; the tool rejects noncanonical data by default.

It checks all 30 expected pairs (01–32, excluding 02 and 05), all 1,198 approved pair-trials (Pair 08 Trial 11 and Pair 17 Trial 31 excluded), 5 held-out folds with 6 independent pairs each, individual target range [1,7], and equality of `rating_mean` to `(rating_A+rating_B)/2`. It validates each stored per-model A/B mean and signed difference, catches duplicate trial keys, and fails if source predictions are missing or malformed.

**No data modification:** neither EEG, behavioral files, previous OOF results, nor any model checkpoint is modified.

## Files created

`outputs/modeling/individual_disagreement_v01/` contains:

| File | Purpose |
|---|---|
| `REPORT.md` | concise result interpretation, model summaries |
| `agreement_overall.json` | fraction of exact A/B ties, differences <=1, differences >=2; pooled and within-pair-centered A/B Pearson correlations (descriptive) |
| `agreement_by_pair.csv` | each dyad's signed/absolute rating disagreement, Pearson r and single-measure absolute-agreement ICC(A,1) across that dyad's trials |
| `difference_summary.csv` | for each existing Phase-2 model, signed `A−B` MAE/RMSE/R², SD of predicted differences, correlation, within-pair-centered correlation, pair-bootstrap delta vs always predicting zero |
| `paired_difference_comparisons.csv` | pair-resampled comparisons: own EEG vs zero/behavior-only; partner EEG vs own EEG; inter EEG vs self+partner |
| `difference_by_fold.csv` | how each model predicts disagreement in every held-out fold |
| `difference_by_pair.csv` | signed bias, SD and errors for each pair and model |
| `individual_error_decomposition.csv` | exact decomposition of pooled individual-rating **MSE** into mean-rating MSE plus one quarter of squared-difference MSE |
| `trial_differences.csv` | trial keys, true/predicted A−B and errors; no new training |
| `difference_scatter.png`, `actual_disagreement_distribution.png`, `difference_mae_by_fold.png` | diagnostic visualizations |
| `run_info.json` | source path and methodological limitations |

## Critical baselines

1. **Zero difference:** always predict `rating_A−rating_B = 0`; even if A/B agreement is high, this may be hard to beat.
2. **Condition/Behavior-only:** as implemented in Phase 2, these symmetric models generally give equal A/B predictions. They may predict each individual's *average level* well while being entirely unable to predict disagreement.
3. **Behavior + Self EEG:** the current best individual-rating model; the main scientific question is whether its signed-difference MAE is *lower than the zero-difference baseline*.
4. **Behavior + Partner / + Inter:** specifically assess whether additional brain information improves the prediction of signed differences, not just each participant's score.

**Interpretation:** A model that improves MAE for A and B can still fail to predict their difference. Compare `difference_summary.csv` to `individual_error_decomposition.csv` rather than judging by individual MAE alone. The exact per-trial identity is:

\[
\frac{(\hat y_A-y_A)^2+(\hat y_B-y_B)^2}{2}
= \left(\frac{(\hat y_A+\hat y_B)-(y_A+y_B)}{2}\right)^2
+\frac{\left[(\hat y_A-\hat y_B)-(y_A-y_B)\right]^2}{4}.
\]

## Statistical precautions

- Predictions are **already held out by pair** from the earlier nested GroupKFold evaluation; no re-fitting or parameter selection occurs in this audit.
- The bootstrap resamples **30 independent pairs**; it does not treat 2,396 ratings as independent observations. CIs are exploratory and do not adjust for earlier model search using this same dataset.
- Pearson/ICC are descriptive. The ICC is calculated **within each actual dyad**, treating A and B as the two raters of its 39–40 trials; a single pooled ICC across 30 different dyads is not reported.
- The within-pair-centered correlation is **retrospective**; it uses true test-label means and is not deployable at prediction time.
- `direction_accuracy_among_called_pct` requires actual |A−B| ≥ 1 and model |predicted A−B| ≥ 0.5. Also inspect `direction_coverage_on_true_abs_ge_1_pct` to avoid treating tiny, arbitrary signs as informative.
- Results are post-hoc *diagnostic*, not validation of a new model trained to optimize disagreement.
- Pseudo-dyad stimulus control, generalization, and independent external testing remain separate research questions.

## Synthetic tests

Run the nine bundled tests using the command above. To inspect a synthetic/incomplete OOF file with the same column schema, use `--input /path/to/oof.csv --allow-noncanonical --out /tmp/audit` **only for testing the code**. Never treat such output as the canonical NeuroSync cohort.
