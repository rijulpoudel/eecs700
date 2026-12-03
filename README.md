# EECS 700

This is the mirror-only submission workflow. It produces **4,096-bit templates** and scored **d′ = 7.67** on the full class dataset.

## Contributors

- Mariska - Worked on the presentation
- Samantha - Worked on the presentation + Part I Task 7
- Matthew - Part I Task 1 (binary templates via InsightFace buffalo_l)
- Rijul - Part I Tasks 2-6 (score matrix, distributions, d', CMC, ROC)

## Run

Use Python 3.11. Create a virtual environment with `python -m venv .venv`.
Activate it with `source .venv/bin/activate` on macOS or Linux, or
`.venv\Scripts\Activate.ps1` in Windows PowerShell.

Put the extracted `GallerySet/` and `ProbeSet/` next to `mirror_templates.py`.
Run these commands from the repo root:

```sh
python -m pip install -r requirements.txt
python mirror_templates.py --out artifacts/mirror-run
cd artifacts/mirror-run
python ../../evaluate.py
```

Use a new output folder each time. `--data-root` can point to a different folder
that contains both datasets. The first extraction may need to download the
pretrained `buffalo_l` weights.

The two generated CSVs are in `artifacts/mirror-run/`. The plots, score matrices
and metrics are in its `artifacts/` subfolder. From the repo root, run
`python test_mirror_templates.py` and `python test_evaluate.py` to test without the images.

## Submission

Use [`artifacts/mirror/`](artifacts/mirror/) for the slide plots and metrics.
The full set gave 100% rank-1 and an interpolated EER of 0.00020%. Profile was
the weakest condition, at d′ = 8.42. We did not claim the bonus.

Submit `mirror_templates.py`, `face_model.py`, `evaluate.py` and the two matching
4,096-bit CSVs. Add the final PPTX and its PDF export. The repo does not include
subject-level data or the template CSVs.

## Method

The same pretrained model extracts a 512-number embedding from the original
photo and its horizontal flip. The code averages the two embeddings.[1] The
sign of each of 4,096 fixed Gaussian projections gives one bit.[2] Gallery
and probe use the same seed (`700`) and sign cutoff (`0`). The code compares
templates with ordinary Hamming distance. We chose the bit count on the class
data, so the reported gains apply to that dataset.

Hermes helped write and test this method. GLM-5.3 reviewed the experiment design.
The gallery-covariance variant was dropped after it scored below the baseline on
identities left out of calibration.

## Sources

[1] https://wyliu.com/papers/spherefacer_v3_TPAMI.pdf (Liu et al., *SphereFace Revived*, §6.1, testing procedure)
[2] https://courses.compute.dtu.dk/02289/2022/approxds/charikar.pdf (Charikar, *Similarity Estimation Techniques from Rounding Algorithms*, §3)
