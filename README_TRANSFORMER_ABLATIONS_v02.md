# NeuroSync Transformer Ablations — v0.2

Exploratory (not confirmatory) model comparison after Gating v0.1 underperformed the condition-only baseline. It uses the **same saved graphs and targets**; it does not modify prior output.

## The scientific question

In v0.1, Gating put ~74% average weight on the Intra-brain Transformer although the standalone Inter-brain expert achieved lower out-of-fold MAE. The Inter-brain expert also produced near-constant predictions (SD ~0.126 vs target SD ~1.288). A lower absolute error by itself is *not* evidence the neural signal tracks the target. Check a train-only condition baseline and held-out independent dyads.

## What this patch does

One script `modeling/train_ablation_v02.py` compares seven models on the same outer 5-fold GroupKFold:

- **Condition-only baseline:** mean rating per experimental condition, estimated from the outer training dyads only.
- **Mean-only baseline:** mean over outer training dyads only.
- **Intra-only Transformer:** independently optimized, no coupled gate-loss.
- **Inter-only Transformer:** independently optimized, no coupled gate-loss.
- **50/50:** equal combination of independently trained Intra-only and Inter-only Transformers.
- **Inner-weighted:** constant mixing weight chosen only on held-out *inner* training dyads, then applied to refitted experts on each outer test fold.
- **Condition + Inter residual:** independently trained Inter-brain Transformer predicts the residual after the TRAIN-fitted condition mean. The scaling parameter gamma is chosen from {0, 0.25, 0.5, 1} using inner-validation dyads; gamma=0 reproduces Condition-only.

All label-informed preprocessing and choice of mixing weight/epoch/gamma are based exclusively on outer training dyads. Outer test dyads are never used for selection. Input to neural experts is EEG-only graph features. Experimental condition is available as the known external baseline and residual offset. Windows within a trial are treated as one regression example. No parameter sharing across outer folds.

**Important:** This is not a nested search over all possible model hyperparameters. Architecture, loss, optimizer and feature representation are fixed; epoch and mixing hyperparameters are selected on one inner group split. Given prior repeated looks at this dataset, all subsequent comparisons are exploratory. Pair-bootstrap intervals are descriptive and do not repair repeated-testing bias.

## Install

From `~/NeuroSync`, unzip the archive. It adds files but leaves the original `modeling/gated_transformer/` and `modeling/train_gated_transformer.py` intact.

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_Transformer_Ablations_v02.zip -d .
python -m unittest discover -s modeling/tests -p 'test_ablation_v02.py' -v
```

Dependencies are already installed if Gated v0.1 ran (`torch`, `numpy`, `pandas`, `scikit-learn`).

## Run

```bash
python modeling/train_ablation_v02.py --smoke
python modeling/train_ablation_v02.py --epochs 40 --patience 8 --device cpu
```

To use Apple Silicon accelerated torch, if supported:

```bash
python modeling/train_ablation_v02.py --epochs 40 --patience 8 --device mps
```

## Outputs

Saved under `outputs/modeling/transformer_ablations_v02/`:

- `summary.csv`: overall MAE, RMSE, paired per-dyad difference against Condition-only and its 95% pair-bootstrap interval.
- `oof_predictions.csv`: out-of-fold predictions for all seven models, with the original rating, trial ID, pair ID and condition.
- `fold_metrics.csv`: selected inner validation epochs, constant mixing weight, residual shrink coefficient, and outer fold model errors.
- `configuration.json`: run arguments for reproducibility.

The original gated v0.1 output remains under `outputs/modeling/gated_transformer_v01/`.

## Interpretation

The best *inner validation* mixture does not necessarily generalize to *outer test* dyads. Compare the models to the identical Condition-only baseline, not solely to each other. A near-zero residual coefficient indicates the training/validation process sees no robust value from Inter-brain PLV beyond condition. Out-of-fold scores remain uncertain with 30 independent pairs. A more final test needs external/held-out dyads or a strictly preregistered evaluation.

## Additional read-only gate diagnostic

```bash
python modeling/diagnose_v01_gate.py
```

Reports *within-fold* standard deviation of the old gate weights and the inter-vs-intra MAE difference. This helps distinguish trial-specific gating from fold-specific bias. These expert-error comparisons use held-out labels **for interpretation only**, not to choose the next model or its mixing coefficient.
