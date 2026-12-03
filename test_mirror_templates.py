"""Run with python test_mirror_templates.py. No model or dataset needed."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate import load_templates
from mirror_templates import encode, validate_labels, write_templates


def main():
    original = np.zeros((2, 512), dtype=np.float32)
    mirrored = np.zeros_like(original)
    original[:, 0] = [1, -2]
    mirrored[:, 0] = [-2, 1]
    bits = encode(original, mirrored)
    assert bits.shape == (2, 4096)
    # The sum points down the negative first axis, unlike the first original.
    normals = np.random.default_rng(700).standard_normal((4096, 512))
    assert np.array_equal(bits[0], normals[:, 0] <= 0)
    assert np.array_equal(bits[0], bits[1])

    labels = [("subject001", "img1"), ("subject002", "img1")]
    with TemporaryDirectory() as work:
        path = Path(work) / "GallerySet_binary.csv"
        write_templates(path, labels, original, mirrored)
        ids, samples, loaded = load_templates(path)
    assert list(zip(ids, samples)) == labels
    assert np.array_equal(loaded, bits)

    gallery = [(f"subject{i:03}", "img1") for i in range(1, 995)]
    probes = [(subject, f"img{i}") for subject, _ in gallery for i in range(2, 6)]
    validate_labels(gallery, probes)
    try:
        validate_labels(gallery, [*probes[:-1], probes[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("a duplicate probe cannot replace a required sample")
    print("Mirror template checks passed: projection, label coverage and CSV round-trip")


if __name__ == "__main__":
    main()
