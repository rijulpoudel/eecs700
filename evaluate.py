"""EECS 700 - score and evaluate the 4,096-bit mirror templates.

Reads the binary-template CSVs produced by mirror_templates.py:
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

from mirror_templates import BITS, validate_labels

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

    XOR-sum uses two matrix products to avoid allocating the full
    (n_probe, n_gallery, bits) tensor.
    """
    if probes.shape[1] != gallery.shape[1]:
        raise ValueError(
            f"template lengths differ: {probes.shape[1]} vs {gallery.shape[1]} bits"
        )
    # float64: every partial sum is an integer <= bits, so results are exact
    p = probes.astype(np.float64)
    g = gallery.astype(np.float64)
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


def plot_distributions(genuine, impostor, path,
                       title="Genuine vs impostor score distributions"):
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
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def cmc_curve(A, probe_ids, gallery_ids):
    """Cumulative match characteristic: fraction of probes correct within rank r.

    Rank is 1 plus the number of gallery entries strictly closer than the
    genuine match. Equal distances share the best rank in the tie, independent
    of gallery file order.
    """
    own = gallery_ids[None, :] == probe_ids[:, None]
    if not own.any(axis=1).all():
        missing = np.unique(probe_ids[~own.any(axis=1)])[:5]
        raise ValueError(f"probe subjects missing from gallery: {missing}")
    own_d = A[np.arange(len(A)), own.argmax(axis=1)]
    ranks = np.sort(1 + (A < own_d[:, None]).sum(axis=1))
    n = len(ranks)
    curve = np.array(
        [np.searchsorted(ranks, r, side="right") / n
         for r in range(1, len(gallery_ids) + 1)]
    )
    return curve


def roc_curve(genuine, impostor):
    """FAR vs FRR over every observed distance threshold (accept if d <= t)."""
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    g, i = np.sort(genuine), np.sort(impostor)
    far = np.searchsorted(i, thresholds, side="right") / len(i)
    frr = 1 - np.searchsorted(g, thresholds, side="right") / len(g)
    return thresholds, far, frr


def equal_error_rate(far, frr):
    """EER by linear interpolation on the FAR/FRR crossing.

    far - frr is non-decreasing in threshold, so the crossing sits between the
    nearest point and its left neighbour when far >= frr there, otherwise
    between the nearest point and its right neighbour.
    """
    diff = far - frr
    idx = int(np.argmin(np.abs(diff)))
    j = idx if diff[idx] >= 0 else idx + 1
    if j == 0 or j >= len(far):
        return float((far[idx] + frr[idx]) / 2)
    x0, x1 = far[j - 1], far[j]
    y0, y1 = frr[j - 1], frr[j]
    denom = (x1 - x0) - (y1 - y0)
    if denom == 0:
        return float((y0 + y1) / 2)
    s = min(max((y0 - x0) / denom, 0.0), 1.0)
    return float(y0 + s * (y1 - y0))


def plot_cmc(curve, path):
    rank1 = curve[0]
    best = curve.max()
    first_max = int(np.argmax(curve == best))
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(curve) + 1), curve * 100, marker=".")
    plt.axhline(best * 100, ls="--", lw=0.8, color="gray")
    plt.scatter([1], [rank1 * 100], color="tab:red", zorder=3,
                label=f"rank-1 = {rank1 * 100:.2f}%")
    plt.xlim(1, len(curve))
    plt.ylim(0, 100)
    plt.xlabel("rank r")
    plt.ylabel("identification rate (%)")
    plt.title(f"CMC curve (max {best * 100:.2f}% at rank {first_max + 1})")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_roc(far, frr, eer, path):
    """Log FAR, linear FRR.

    A near-perfect system has FRR = 0 for almost the whole range; on log-log
    those points cannot be drawn at all and the curve disappears. Log x keeps
    the small-FAR region readable, linear y keeps the drop to zero visible.
    """
    plt.figure(figsize=(8, 5))
    plt.semilogx(far[far > 0], frr[far > 0], label="ROC")
    plt.scatter([eer], [eer], color="tab:red", zorder=3, s=40,
                label=f"EER = {eer:.2e} ({eer * 100:.5f}%)")
    plt.annotate(f"EER {eer:.1e}", (eer, eer), textcoords="offset points",
                 xytext=(12, 18), arrowprops=dict(arrowstyle="->", lw=0.8))
    plt.xlim(left=max(far[far > 0].min(), 1e-7), right=1)
    plt.ylim(-0.02, 1.02)
    plt.xlabel("false accept rate (FAR, log scale)")
    plt.ylabel("false reject rate (FRR)")
    plt.title("ROC: FAR vs FRR")
    plt.grid(alpha=0.3, which="both")
    plt.legend(loc="center right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


CONDITIONS = {"img2": "noisy", "img3": "profile", "img4": "blurry", "img5": "occluded"}


def per_condition(probe_ids, probe_samples, probes, gallery_ids, gallery):
    """Q7: split probes by sample label, repeat Tasks 2-4 for each condition.

    Returns {condition: d'}, writing a 994 x 994 score matrix and a
    distribution plot per condition into artifacts/.
    """
    results = {}
    for sample, name in CONDITIONS.items():
        mask = probe_samples == sample
        ids, bits = probe_ids[mask], probes[mask]
        A = hamming_matrix(bits, gallery)
        if A.shape != (len(gallery_ids), len(gallery_ids)):
            print(f"WARNING: {name} matrix is {A.shape}, expected square")
        np.save(OUT / f"score_matrix_{name}.npy", A)
        g, i = split_scores(A, ids, gallery_ids)
        plot_distributions(g, i, OUT / f"distributions_{name}.png",
                           title=f"{name} probes: genuine vs impostor")
        results[name] = {
            "n_probes": int(mask.sum()),
            "genuine_mean": float(g.mean()),
            "impostor_mean": float(i.mean()),
            "d_prime": float(decidability(g, i)),
        }
    return results


def main():
    gallery_ids, gallery_samples, gallery = load_templates(GALLERY_CSV)
    probe_ids, probe_samples, probes = load_templates(PROBE_CSV)
    if any(bits.ndim != 2 or bits.shape[1] != BITS for bits in (gallery, probes)):
        raise SystemExit(f"Expected {BITS}-bit mirror templates in both CSVs. Run mirror_templates.py first.")
    validate_labels(list(zip(gallery_ids, gallery_samples)), list(zip(probe_ids, probe_samples)))
    OUT.mkdir(exist_ok=True)
    print(f"gallery {gallery.shape}, probes {probes.shape} "
          f"({probes.shape[1]}-bit templates)")

    A = hamming_matrix(probes, gallery)
    np.save(OUT / "score_matrix.npy", A)
    print(f"score matrix {A.shape}")

    genuine, impostor = split_scores(A, probe_ids, gallery_ids)
    print(f"genuine pairs {len(genuine):,}, impostor pairs {len(impostor):,}")

    d_prime = decidability(genuine, impostor)
    plot_distributions(genuine, impostor, OUT / "distributions.png")

    cmc = cmc_curve(A, probe_ids, gallery_ids)
    plot_cmc(cmc, OUT / "cmc.png")

    thresholds, far, frr = roc_curve(genuine, impostor)
    eer = equal_error_rate(far, frr)
    plot_roc(far, frr, eer, OUT / "roc.png")

    metrics = {
        "n_probes": int(A.shape[0]),
        "n_gallery": int(A.shape[1]),
        "bits": int(probes.shape[1]),
        "genuine_mean": float(genuine.mean()),
        "genuine_std": float(genuine.std()),
        "impostor_mean": float(impostor.mean()),
        "impostor_std": float(impostor.std()),
        "d_prime": float(d_prime),
        "rank1_accuracy": float(cmc[0]),
        "max_accuracy": float(cmc.max()),
        "rank_at_max_accuracy": int(np.argmax(cmc == cmc.max())) + 1,
        "eer": eer,
        "per_condition": per_condition(probe_ids, probe_samples, probes,
                                       gallery_ids, gallery),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()