"""Sanity checks for evaluate.py. Run: python3 test_evaluate.py"""

import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluate


def brute_force_hamming(probes, gallery):
    return np.array(
        [[int((probes[i] != gallery[j]).sum()) for j in range(len(gallery))]
         for i in range(len(probes))]
    )


def write_csv(path, ids, samples, bits):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "sample", "template"])
        for i, s, row in zip(ids, samples, bits):
            w.writerow([i, s, "".join(str(b) for b in row)])


def main():
    rng = np.random.default_rng(0)
    n_subjects, bits = 6, 32

    # gallery = one random template per subject; probes = same subject, 2 bits flipped
    gallery = rng.integers(0, 2, (n_subjects, bits)).astype(np.uint8)
    probes = []
    for i in range(n_subjects):
        for _ in range(4):
            p = gallery[i].copy()
            p[rng.choice(bits, 2, replace=False)] ^= 1
            probes.append(p)
    probes = np.array(probes)

    # 1. fast Hamming matches brute force
    A = evaluate.hamming_matrix(probes, gallery)
    assert np.array_equal(A, brute_force_hamming(probes, gallery)), "hamming mismatch"
    assert A.shape == (len(probes), n_subjects)

    # 2. CSV round-trip preserves labels and bits
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        write_csv(d / "g.csv", [f"s{i}" for i in range(n_subjects)],
                  ["img1"] * n_subjects, gallery)
        write_csv(d / "p.csv", [f"s{i // 4}" for i in range(len(probes))],
                  ["img2"] * len(probes), probes)
        g_ids, _, g_bits = evaluate.load_templates(d / "g.csv")
        p_ids, _, p_bits = evaluate.load_templates(d / "p.csv")
        with patch.multiple(evaluate, GALLERY_CSV=d / "g.csv", PROBE_CSV=d / "p.csv",
                            OUT=d / "artifacts"):
            try:
                evaluate.main()
            except SystemExit as error:
                assert "4096-bit mirror templates" in str(error)
            else:
                raise AssertionError("submission CLI accepted non-mirror templates")
        assert not (d / "artifacts").exists()
    assert np.array_equal(g_bits, gallery) and np.array_equal(p_bits, probes)

    # 3. genuine/impostor split: one genuine gallery per probe, rest impostor
    genuine, impostor = evaluate.split_scores(A, p_ids, g_ids)
    assert len(genuine) == len(probes)
    assert len(impostor) == len(probes) * (n_subjects - 1)
    assert genuine.max() <= 4, "genuine distances should be tiny here"

    # 4. d' positive and larger for better separated data
    d_prime = evaluate.decidability(genuine, impostor)
    assert d_prime > 3, f"d' unexpectedly low: {d_prime}"

    # 5. CMC: near-copy probes must be found at rank 1, curve non-decreasing
    cmc = evaluate.cmc_curve(A, p_ids, g_ids)
    assert cmc[0] == 1.0, f"rank-1 should be perfect on this toy data: {cmc[0]}"
    assert len(cmc) == n_subjects
    assert np.all(np.diff(cmc) >= 0), "CMC must be non-decreasing"

    # 6. ROC/EER: clean separation means a very small EER
    _, far, frr = evaluate.roc_curve(genuine, impostor)
    assert np.all(np.diff(far) >= 0) and np.all(np.diff(frr) <= 0)
    eer = evaluate.equal_error_rate(far, frr)
    assert 0 <= eer < 0.01, f"EER too high on toy data: {eer}"

    # 7. EER interpolation on a known crossing -> 0.115 exactly
    eer_case = evaluate.equal_error_rate(np.array([0.10, 0.12]),
                                         np.array([0.13, 0.11]))
    assert abs(eer_case - 0.115) < 1e-9, f"EER interpolation wrong: {eer_case}"

    # 8. a probe whose subject is not in the gallery must fail loudly, not rank 1
    try:
        evaluate.cmc_curve(A, np.array(["nope"] + list(p_ids[1:])), g_ids)
    except ValueError:
        pass
    else:
        raise AssertionError("missing gallery subject was not rejected")

    print(f"ok: {len(probes)} probes x {n_subjects} gallery, "
          f"d'={d_prime:.2f}, rank-1={cmc[0]:.2f}, EER={eer:.4f}")


if __name__ == "__main__":
    main()
