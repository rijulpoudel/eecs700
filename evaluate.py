"""EECS 700 - Part I, Tasks 2-4: score matrix, distributions, decidability.

Reads the binary-template CSVs produced by script.py:
    GallerySet_binary.csv   id,sample,template
    ProbeSet_binary.csv     id,sample,template

Writes to artifacts/:
    score_matrix.npy        A, 3976 x 994 Hamming distances
    distributions.png       genuine vs impostor density
    metrics.json            means, sigmas, d'
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed on the lab machine
import matplotlib.pyplot as plt
import numpy as np

GALLERY_CSV = "GallerySet_binary.csv"
PROBE_CSV = "ProbeSet_binary.csv"
OUT = Path("artifacts")


def load_templates(csv_path):
    """CSV -> (subject ids, sample labels, uint8 bit matrix of shape (n, bits))."""
    ids, samples, rows = [], [], []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            ids.append(row["id"])
            samples.append(row["sample"])
            rows.append([int(c) for c in row["template"].strip()])
    bits = np.array(rows, dtype=np.uint8)
    if bits.size and not np.isin(bits, (0, 1)).all():
        raise ValueError(f"{csv_path}: template column is not binary")
    return np.array(ids), np.array(samples), bits


def hamming_matrix(probes, gallery):
    """Every probe vs every gallery, Hamming distance.

    XOR-sum done as two matrix products so we never materialise the
    (n_probe, n_gallery, bits) tensor - that would be 2 GB for this dataset.
    """
    if probes.shape[1] != gallery.shape[1]:
        raise ValueError(
            f"template lengths differ: {probes.shape[1]} vs {gallery.shape[1]} bits"
        )
    p = probes.astype(np.float32)
    g = gallery.astype(np.float32)
    return p @ (1 - g).T + (1 - p) @ g.T


def split_scores(A, probe_ids, gallery_ids):
    """A is (n_probe, n_gallery); genuine = probe and gallery share a subject."""
    genuine_mask = probe_ids[:, None] == gallery_ids[None, :]
    return A[genuine_mask], A[~genuine_mask]


def decidability(genuine, impostor):
    """d' = |mu_g - mu_i| / sqrt((sigma_g^2 + sigma_i^2) / 2)."""
    return abs(genuine.mean() - impostor.mean()) / np.sqrt(
        (genuine.var() + impostor.var()) / 2
    )


def plot_distributions(genuine, impostor, path):
    """Densities, not counts: the two score sets differ in size by ~1000x."""
    plt.figure(figsize=(8, 5))
    bins = 60
    lo = min(genuine.min(), impostor.min())
    hi = max(genuine.max(), impostor.max())
    plt.hist(genuine, bins=bins, range=(lo, hi), density=True, alpha=0.6,
             label=f"genuine (n={len(genuine):,})")
    plt.hist(impostor, bins=bins, range=(lo, hi), density=True, alpha=0.6,
             label=f"impostor (n={len(impostor):,})")
    plt.xlabel("Hamming distance")
    plt.ylabel("probability density")
    plt.title("Genuine vs impostor score distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    OUT.mkdir(exist_ok=True)

    gallery_ids, _, gallery = load_templates(GALLERY_CSV)
    probe_ids, probe_samples, probes = load_templates(PROBE_CSV)
    print(f"gallery {gallery.shape}, probes {probes.shape} "
          f"({probes.shape[1]}-bit templates)")

    A = hamming_matrix(probes, gallery)
    np.save(OUT / "score_matrix.npy", A)
    print(f"score matrix {A.shape}")

    genuine, impostor = split_scores(A, probe_ids, gallery_ids)
    print(f"genuine pairs {len(genuine):,}, impostor pairs {len(impostor):,}")

    d_prime = decidability(genuine, impostor)
    plot_distributions(genuine, impostor, OUT / "distributions.png")

    metrics = {
        "n_probes": int(A.shape[0]),
        "n_gallery": int(A.shape[1]),
        "bits": int(probes.shape[1]),
        "genuine_mean": float(genuine.mean()),
        "genuine_std": float(genuine.std()),
        "impostor_mean": float(impostor.mean()),
        "impostor_std": float(impostor.std()),
        "d_prime": float(d_prime),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
