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

## Run

```
python3 script.py          # Task 1: GallerySet_binary.csv, ProbeSet_binary.csv
python3 evaluate.py        # Tasks 2-6: artifacts/{score_matrix.npy,*.png,metrics.json}
python3 test_evaluate.py   # sanity checks, no dataset needed
```

`evaluate.py` prints and writes to `artifacts/metrics.json`: score-matrix shape,
genuine/impostor means and stds, `d_prime`, rank-1 accuracy, max accuracy and
the rank it is first reached at, and EER.
