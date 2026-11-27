NeuroSync Event Alignment Patch (v0.2.0)
======================================

What was wrong:
Original v0.1 assumed exactly 40 S105 starts after S1. In ds007471,
each of eight formal test blocks contains TWO SOLO performances followed by
FIVE RATED JOINT performances. Therefore test contains at least 56 S105
starts even when there are exactly 40 behavioral rows (per participant).
Pair 01 has 57 starts after S1; one extra start must be audited.

This patch:
- Divides the formal test at eight S107 block-end triggers.
- Records every S105 with S2/S3/S128/S106 details.
- Checks that the pre-joint phase has both solo signatures.
- Selects the five final joint starts only after validating structural
  signatures, without silently discarding any possible joint performance.
- Crosschecks S10/S11 with behavior ExperimentalCondition, and the eight
  event blocks with behavior BlockNumber.
- Bounds a trial at the next ANY S105 or S107, avoiding spillover.
- Saves an event audit CSV during inspect, even if a later mapping check fails.
- Leaves original EEG/behavior TSV unchanged.

Install after downloading the patch archive to macOS Downloads:
  cd ~/NeuroSync
  unzip -o ~/Downloads/NeuroSync_EventAlignment_Fix.zip -d .

Run tests:
  python -m unittest discover -s preprocessing/tests -v

Inspect Pair 01 again:
  python preprocessing/run.py inspect --pair 1

Audit file, when block boundaries are recognized:
  ~/NeuroSync/outputs/preprocessing/inspection/sub-01_event_audit.csv

If inspect is successful, check 40 formal trials / 8 blocks of five, then:
  python preprocessing/run.py preprocess --pair 1

DO NOT use --all until the Pair 01 QC and alignment are verified.
If inspect refuses an ambiguous extra event, please send the error and audit
CSV; the code intentionally does not force an unsafe label mapping.

Regression tested using synthetic event sequences with 56 and 57 S105 starts.
Not yet tested on local Mac's full EEG raw data.
