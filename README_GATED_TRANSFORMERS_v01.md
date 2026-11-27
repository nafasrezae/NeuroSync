# NeuroSync — First genuine gated two-transformer model (v0.1)

This is **actual working training code**, not just an architecture drawing. It
reads the previously exported `window_plv.npz` and `trial_targets.csv` files;
**no EEG or connectivity output is overwritten**.

## Scientific question

Can **within-brain** and **between-brain** temporal graph connectivity jointly
predict the *mean of two subjective Joint Agency ratings* for EEG trials from
**previously unseen dyads**? The primary reference is the strong
**condition-only** behavioral baseline (not an EEG model).

Current evidence: 30 dyads, 1,198 trials. Earlier regularized Ridge + EEG did
not clearly beat the condition-only baseline. Trial-shuffling alpha difference
was tiny and exploratory. Do not claim coupling or prediction unless held-out
pairs support it.

## Architecture

For each retained 4-second EEG window (2-s sliding stride), use **5 bands** of
54×54 PLV matrices, 27 EEG nodes per person. Target is *one mean rating per
trial*. Missing trial windows are **not** fabricated.

- **Intra Transformer**: input is the upper triangle of each A and B 27×27
  intra-PLV graph. To respect the symmetric mean-agency target, the features
  are `0.5*(A+B)` and `abs(A-B)` for each edge in each frequency band.
  Result: 3510 inputs/window -> linear projection -> 1-layer temporal
  self-attention -> masked-mean pooling -> individual expert prediction.
- **Inter Transformer**: the A↔B interbrain 27×27 block is symmetrized as
  `0.5*(AB+AB.T)`, retaining upper triangle including homologous diagonal
  (1890 inputs/window). This makes predictions invariant to swapping
  participants. Independent projection -> independent temporal Transformer ->
  an individual expert prediction.
- **Learned gate**: Concatenate branch pooled embeddings; 2-way softmax weights
  combine the two experts into **one trial-level prediction**. Weak auxiliary
  regression losses for both experts discourage the gate from suppressing
  one branch before it has learned anything useful.

Small default: model width 32, heads 4, layers 1, dropout 0.15. This is still a
high-dimensional model for 30 independent dyads; overfitting is possible.

## Grouped nested validation

- Outer: 5-fold `GroupKFold` by **pair**, 24 train / 6 held-out test pairs.
- Inner: pair-held-out split of the 24 training dyads selects **number of
  epochs only** via early stopping; then model **refits all outer train pairs**
  for the selected epoch count. Outer test is not used to tune settings.
- Fixed architecture / learning rate for an initial, non-optimized model.
  Any future hyperparameter search must be nested within outer training.
- Target normalization uses **training pairs only**. Predicted ratings clipped
  to the legitimate [1,7] scale at evaluation.
- Condition and pair IDs are **never inputs to either Transformer**. A
  condition baseline is trained from *outer train* ratings, separately.
- Mean-only baseline is also reported, and trial-level out-of-fold predictions
  (including the gate weights) are saved.
- A pair-bootstrap interval compares model vs condition baseline on the
  held-out dyad means. Trial windows and trials are **not independent pairs**.

## Install

Extract into the *project root* (`~/NeuroSync`), not inside `modeling/`:

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_TwoTransformer_Gated_v01.zip -d .
python -m pip install -r modeling/requirements_transformer.txt
python -m unittest discover -s modeling/tests -p 'test_gated_transformer.py' -v
```

The package contains only **new files** under `modeling/` and its own README.

## First verify quickly (ONE fold, 3 epochs; NOT a research result)

```bash
python modeling/train_gated_transformer.py --smoke
```

Then the real **five-fold grouped evaluation**:

```bash
python modeling/train_gated_transformer.py --epochs 40 --patience 8 --device cpu
```

This may be significantly slower than the Ridge scripts. First reduce
`--epochs` for pipeline debugging, but don't compare an undertrained smoke
result to the baseline. macOS M-series users may test `--device mps` if PyTorch
supports MPS on their installation, but start with CPU for reproducibility.

## Outputs

By default:

`outputs/modeling/gated_transformer_v01/`

- `oof_predictions.csv`: one row per held-out trial with actual target, gated
  prediction, both expert predictions, gate weights, and baseline predictions.
- `fold_metrics.csv`: per-outer-fold metrics and selected training epoch.
- `inner_validation_curves.csv`: inner training/validation loss and MAE.
- `fold_01_checkpoint.pt` ... `fold_05_checkpoint.pt`: separate fold models;
  **not a single model trained on all 30 pairs**. Each checkpoint includes
  training-only target normalization and the exact held-out pair list.
- `summary.json`: aggregate MAE, RMSE, R², and pair-bootstrap CI for model
  minus condition MAE (negative = improvement).
- smoke outputs are stored separately under `gated_transformer_smoke/`.

## Interpretation and limits

1. This is a **trial-level** model that attends to a short sequence of spatial
   graph embeddings. It does not claim to decode moment-to-moment agency.
2. Present `Condition-only`, `Mean-only`, `Intra expert`, `Inter expert`, and
   `Gated expert` for the same held-out outer folds; the two experts are
   jointly trained and should **not** be described as independently optimized
   ablation models.
3. Data QC: Pair 02 temporarily excluded because frontal-channel artifacts;
   Pair 05 lacks EEG. Others require final visual ICA/QC before publication.
4. PLV has common-input/volume-conduction caveats. The existing within-dyad
   same-ToneSequence surrogate had tiny alpha effect and **does not prove
   neural interaction**. Further cross-dyad pseudo-pair controls are needed.
5. Graphs are trial-window observations; high within-pair correlation means
   effective independent N is **30 pairs, not 1,198 trials**.
6. All output uses the 5-band PLV matrices. Missing exploratory wPLI is
   excluded, rather than replacing NaNs with zeros.
7. Model hyperparameters and random seed matter; if this first model appears
   promising, rerun with several seeds and compare by held-out pair, with no
   tuning on outer test results.

**Important:** The existing data are local to your Mac. Only synthetic tests
have been run during packaging, so the full 30-dyad training run still needs
verification on your machine.
