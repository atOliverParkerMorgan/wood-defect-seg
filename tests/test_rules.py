import numpy as np

from wood_seg.postprocessing.rules import (
    LABEL_BARK,
    LABEL_BACKGROUND,
    LABEL_CRACK,
    LABEL_ROT,
    LABEL_WOOD,
    postprocess,
)


def test_rot_adjacent_to_crack_becomes_crack():
    vol = np.full((20, 20, 20), LABEL_WOOD, np.uint8)
    vol[5:8, 5:8, 5:8] = LABEL_CRACK
    vol[8:10, 5:8, 5:8] = LABEL_ROT  # touching the crack component
    out, stats = postprocess(vol.copy())
    assert (out[8:10, 5:8, 5:8] == LABEL_CRACK).all()
    assert stats["rot_to_crack"] > 0


def test_crack_mostly_near_bark_becomes_background():
    vol = np.full((20, 20, 20), LABEL_WOOD, np.uint8)
    vol[:, :, 0] = LABEL_BARK          # a bark slab
    vol[:, :, 1] = LABEL_CRACK         # crack right next to bark
    out, _ = postprocess(vol.copy())
    assert (out[:, :, 1] == LABEL_BACKGROUND).any()


def test_output_shape_and_stats_keys():
    vol = np.zeros((8, 8, 8), np.uint8)
    out, stats = postprocess(vol.copy())
    assert out.shape == vol.shape
    assert set(stats) == {"rot_to_crack", "crack_to_bg", "bg_to_rot", "enclosed_to_defect"}
