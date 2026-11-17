"""Where to look on the review page: the places where the two voters disagree most (round 5, 2026-11-14)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("render", Path(__file__).parents[1] / "scripts/review2/render.py")
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)

ZO = (0.8, 0.8, 0.5)


def test_disagreement_blobs_are_ranked_by_volume():
    agree = np.full((60, 60, 60), 100, np.uint8)
    labels = np.ones(agree.shape, np.uint8)
    agree[10:15, 10:15, 10:12] = 50                     # 50 voxels
    agree[30:40, 30:40, 40:45] = 50                     # 500 voxels ...
    labels[30:40, 30:35, 40:45] = 2                     # ... half of them Knot
    agree[50, 5:55, 5:55] = 50                          # a one-voxel boundary band: not a blob
    looks = render.disagreement_blobs(agree, labels, ZO, 2, n=8)
    assert [b["mm3"] for b in looks] == [round(500 * 0.32, 1), round(50 * 0.32, 1)]
    big = looks[0]
    assert big["z"] == 42 and 30 <= big["x"] < 40 and 30 <= big["y"] < 40
    assert set(big["classes"]) == {"Healthy wood", "Knot"}


def test_no_blobs_outside_the_log_or_in_ignore():
    agree = np.full((30, 30, 30), 50, np.uint8)
    labels = np.zeros(agree.shape, np.uint8)
    labels[:, :, 20:] = 7
    assert render.disagreement_blobs(agree, labels, ZO, 2) == []


def test_disagreement_on_the_bark_line_is_left_out():
    # the bark comes from the user-approved layer, not from the voters: their disagreement there is not worth a look
    agree = np.full((60, 60, 60), 100, np.uint8)
    labels = np.ones(agree.shape, np.uint8)
    labels[:, :8] = 4                                   # bark along one side
    agree[20:30, 4:12, 10:20] = 50                      # a blob across the bark line
    agree[40:46, 30:36, 30:36] = 50                     # one in the wood
    looks = render.disagreement_blobs(agree, labels, ZO, 2)
    assert len(looks) == 1 and looks[0]["classes"] == ["Healthy wood"]
