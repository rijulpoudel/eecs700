# eecs700

## Contributors

- Mariska - Worked on the presentation
- Samantha - Worked on the presentation + Part I Task 7
- Matthew - Part I Task 1 (binary templates via InsightFace buffalo_l)
- Rijul - Part I Tasks 2-6 (score matrix, distributions, d', CMC, ROC)

## Setup

### On Linux/Mac
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### On Windows
```
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
```

Put the unzipped `GallerySet/` and `ProbeSet/` next to the scripts.

## Baseline

```
python3 script.py          # Task 1: GallerySet_binary.csv, ProbeSet_binary.csv
python3 evaluate.py        # Tasks 2-6: artifacts/{score_matrix.npy,*.png,metrics.json}
python3 test_evaluate.py   # sanity checks, no dataset needed
```

`evaluate.py` prints and writes to `artifacts/metrics.json`: score-matrix shape,
genuine/impostor means and stds, `d_prime`, rank-1 accuracy, max accuracy and
the rank it is first reached at, and EER.

## Mirror

`mirror_templates.py` uses the same pretrained `buffalo_l` model. It extracts a
512-D embedding from the image and its horizontal flip, then averages them.[1]
The sign of each of 4,096 fixed Gaussian projections gives one bit.[2] Gallery
and probe use the same seed (`700`) and sign cutoff (`0`). Encoding uses no
subject labels. `evaluate.py` still counts ordinary Hamming mismatches.

From the repo root with the environment active:

```sh
python mirror_templates.py --out artifacts/dprime-mirror-repro
cd artifacts/dprime-mirror-repro
python ../../evaluate.py
```

Use a new output folder. This run needs two model passes per image and leaves
both baseline CSVs and the baseline plots alone. The two new CSVs are in the
output folder, with `artifacts/metrics.json` and the plots one level below them.
Run `python test_mirror_templates.py` from the repo root for the no-data check.

On the full class dataset (3,976 probes by 994 gallery entries), pooled d′
rose from 7.18 to 7.67. The 4,096-bit code crosses the Q6 cutoff of 7.6.
Rank-1 was 100% on the supplied probes. Profile remained the weakest condition:
its d′ reached 8.42 versus 7.56 in the baseline, short of the bonus gain.

[Mirror plots and metrics](artifacts/mirror/) go with the 4,096-bit CSVs.
The files at the top of `artifacts/` are from the 512-bit baseline.

The projection length was selected on the class dataset. Report the comparison
on that dataset only. If the group adopts this version, use `mirror_templates.py`
in place of `script.py` for the submission. Use the matching CSVs and plots
throughout the slides, and state the 4,096-bit template length in Q2.

Hermes helped write and test this variant. GLM-5.3 reviewed the experiment design.
The gallery-covariance variant was dropped after it scored below the baseline on
identities left out of calibration.

## Sources

[1] https://wyliu.com/papers/spherefacer_v3_TPAMI.pdf (Liu et al., *SphereFace Revived*, §6.1, testing procedure)
[2] https://courses.compute.dtu.dk/02289/2022/approxds/charikar.pdf (Charikar, *Similarity Estimation Techniques from Rounding Algorithms*, §3)
