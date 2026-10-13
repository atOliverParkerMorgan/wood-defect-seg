"""Reducing nnU-Net probability files to uint8 maps."""
import numpy as np
import pytest

from wood_seg.annotation import volumes
from wood_seg.annotation.rot.probs import fold_jobs, probs_to_maps


def _case(tmp_path, reverse: bool):
    rng = np.random.default_rng(1)
    label = rng.integers(0, 7, size=(6, 5, 4)).astype(np.uint8)
    probs = np.full((7,) + label.shape, 0.05, np.float32)
    for c in range(7):
        probs[c][label == c] = 0.7
    if reverse:
        probs = probs.transpose(0, 3, 2, 1)
    np.savez_compressed(tmp_path / "c.npz", probabilities=probs)
    volumes.save_labels(tmp_path / "c.nii.gz", label, np.eye(4))
    return label


@pytest.mark.parametrize("reverse", [False, True])
def test_maps_follow_the_label_orientation(tmp_path, reverse):
    label = _case(tmp_path, reverse)
    paths = probs_to_maps(tmp_path / "c.npz", tmp_path / "c.nii.gz", tmp_path / "out", "c")
    rot = volumes.load(paths["rot"], np.uint8).data
    assert rot.shape == label.shape
    assert (rot[label == 3] == 178).all() and (rot[label != 3] == 13).all()
    assert (volumes.load(paths["raw"], np.uint8).data == label).all()


def test_mismatched_probabilities_raise(tmp_path):
    _case(tmp_path, False)
    volumes.save_labels(tmp_path / "c.nii.gz", np.zeros((6, 5, 4), np.uint8) + 3, np.eye(4))
    with pytest.raises(ValueError, match="agreement"):
        probs_to_maps(tmp_path / "c.npz", tmp_path / "c.nii.gz", tmp_path / "out", "c")


def test_fold_jobs_cover_both_models():
    assert fold_jobs(["d2:e02_baseline", "d11:e02_baseline"]) == (
        [("d2:e02_baseline", k) for k in range(5)] + [("d11:e02_baseline", k) for k in range(31, 36)])
