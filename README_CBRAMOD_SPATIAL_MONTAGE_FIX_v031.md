# NeuroSync CBraMod Spatial-ROI v0.3.1 — actual montage correction

## What was wrong

The v0.3.0 ROI table incorrectly assumed `Fp1`, `Fp2` and omitted `FCz`, `CPz`. The real sub-01 NeuroSync EEG channel list, as reported by `--pair 1`, instead contains `FCz` and `CPz` and has no `Fp1` or `Fp2`. The strict montage check **correctly stopped** the extraction rather than silently changing the meaning of ROI features.

The original external CBraMod checkpoint, frozen/global embeddings, QC EEG, ratings, and existing models are **unchanged**. This patch replaces only the spatial ROI script and its synthetic tests.

## Actual channels and corrected ROIs

The study contains **27 sensors** in the following observed order (the implementation handles any permutation of these same labels):

```
F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 CP5 CP1 CP2 CP6
P7 P3 Pz P4 P8 O1 FCz O2 CPz
```

| Sensor grouping | Actual channels | n |
|---|---|---:|
| frontal | F7, F3, Fz, F4, F8 | 5 |
| frontocentral | FC5, FC1, FCz, FC2, FC6, C3, Cz, C4 | 8 |
| centrotemporal | T7, T8, CP5, CP1, CPz, CP2, CP6 | 7 |
| posterior | P7, P3, Pz, P4, P8, O1, O2 | 7 |

These are coarse *sensor* regions, not cortical source localizations. The four groups exhaust exactly 27 channels without overlaps. The 800-dimensional ROI representation remains `[4 regions × 200]`. The code uses the actual `scalp_channel_names` field for channel-to-ROI indices, not implicit channel positions.

The weighted average of the four ROI embeddings is still required to reconstruct the earlier global embedding, with the original strict tolerance. If source signatures, person ordering, window counts, labels, checkpoint, or reconstruction fail, extraction stops.

## Install on the Mac

```bash
cd ~/NeuroSync
unzip -o ~/Downloads/NeuroSync_CBraMod_SpatialROI_MontageFix_v031.zip -d .
python -m unittest discover -s modeling/tests -p 'test_cbramod_spatial_v03.py' -v
python modeling/cbramod_spatial_v03.py --pair 1 --device mps --batch-size 2
```

After Pair 01 completes and reports `weighted-global max abs error`, proceed:

```bash
python modeling/cbramod_spatial_v03.py --all --device mps --batch-size 2
python modeling/cbramod_spatial_v03.py --smoke
python modeling/cbramod_spatial_v03.py --evaluate
```

No need to re-extract the original global CBraMod embeddings and no need to rerun preprocessing. A failure in the prior v0.3.0 `--pair 1` happened **before** the new ROI cache write; `--force` is not necessary. The saved source and model output folders remain intact.

## Verification

17 synthetic tests passed, including two new independent regressions: exact **real sub-01 channel order** and rejection of the old incorrect Fp1/Fp2 montage. Mock old-global extraction plus new spatial extraction now both run with the observed real-channel ordering. These checks do not replace the real MPS + pretrained checkpoint run on the Mac.

## Academic caveat

This was an input-schema bug fix, **not** a model improvement. This patch does not produce any new performance evidence. Any further test metrics remain exploratory due to repeated model experimentation on the same 30 dyads.
