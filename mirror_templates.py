"""Generate 4,096-bit templates using original and horizontally flipped faces."""

import argparse
import csv
from pathlib import Path

import numpy as np

DIMENSIONS = 512
BITS = 4096
SEED = 700
PROBE_SAMPLES = ("img2", "img3", "img4", "img5")


def encode(original, mirrored):
    if (original.ndim != 2 or original.shape[1] != DIMENSIONS
            or original.shape != mirrored.shape or not len(original)
            or not np.isfinite(original).all() or not np.isfinite(mirrored).all()):
        raise ValueError("Expected paired, finite 512-D embeddings")
    # Each row of normals gives one bit. Both datasets use the same fixed seed.
    normals = np.random.default_rng(SEED).standard_normal((BITS, DIMENSIONS))
    mean = (original + mirrored) / 2
    return (mean @ normals.T >= 0).astype(np.uint8)


def collect_images(root):
    paths = sorted(root.glob("*/*.jpg"))
    labels = []
    for path in paths:
        subject, sample = path.stem.rsplit("_", 1)
        if subject != path.parent.name:
            raise ValueError(f"Subject folder and filename disagree: {path}")
        labels.append((subject, sample))
    return labels, paths


def validate_labels(gallery, probes):
    subjects = {subject for subject, _ in gallery}
    if len(gallery) != 994 or len(subjects) != 994 or any(s != "img1" for _, s in gallery):
        raise ValueError("Expected 994 subjects with one img1 gallery entry each")
    expected = {(subject, s) for subject in subjects for s in PROBE_SAMPLES}
    if len(probes) != len(expected) or set(probes) != expected:
        raise ValueError("Expected img2 through img5 exactly once for each gallery subject")


def extract_views(app, paths):
    import cv2

    original, mirrored = [], []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        # Run the same detection and recognition on each full image, before alignment.
        for name, frame, output in (("original", image, original),
                                    ("mirrored", cv2.flip(image, 1), mirrored)):
            faces = app.get(frame)
            if not faces:
                raise ValueError(f"No face in the {name} view: {path}")
            embedding = max(faces, key=lambda face: face.det_score).normed_embedding
            if embedding.shape != (DIMENSIONS,) or not np.isfinite(embedding).all():
                raise ValueError(f"Invalid embedding in the {name} view: {path}")
            output.append(embedding)
    return np.asarray(original), np.asarray(mirrored)


def write_templates(path, labels, original, mirrored):
    bits = encode(original, mirrored)
    if len(labels) != len(bits):
        raise ValueError("Labels and templates have different row counts")
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("id", "sample", "template"))
        for (subject, sample), row in zip(labels, bits, strict=True):
            writer.writerow((subject, sample, "".join("1" if bit else "0" for bit in row)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("artifacts/dprime-mirror"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory to protect existing templates")

    gallery, g_paths = collect_images(args.data_root / "GallerySet")
    probes, p_paths = collect_images(args.data_root / "ProbeSet")
    validate_labels(gallery, probes)

    from face_model import initialize_model

    app = initialize_model()
    g_views = extract_views(app, g_paths)
    print(f"Extracted two views for {len(gallery)} gallery images", flush=True)
    p_views = extract_views(app, p_paths)
    args.out.mkdir(parents=True)
    write_templates(args.out / "GallerySet_binary.csv", gallery, *g_views)
    write_templates(args.out / "ProbeSet_binary.csv", probes, *p_views)
    print(f"Wrote {len(gallery)} gallery and {len(probes)} probe templates to {args.out}")


if __name__ == "__main__":
    main()
