import numpy as np

from wood_seg.postprocessing.rules import (
    LABEL_BARK,
    LABEL_BACKGROUND,
    LABEL_CRACK,
    LABEL_KNOT,
    LABEL_ROT,
    LABEL_WOOD,
    apply_largest_wood_component_rule,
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
    assert set(stats) == {
        "stray_wood_removed", "rot_to_crack", "crack_to_bg", "bg_to_rot", "enclosed_to_defect",
    }


def test_largest_wood_component_kept_others_removed():
    vol = np.full((20, 20, 20), LABEL_BACKGROUND, np.uint8)
    vol[2:10, 2:10, 2:10] = LABEL_WOOD          # large component: 8*8*8 = 512 voxels
    vol[15:17, 15:17, 15:17] = LABEL_WOOD       # small, disconnected: 2*2*2 = 8 voxels

    out = apply_largest_wood_component_rule(vol.copy())

    assert (out[2:10, 2:10, 2:10] == LABEL_WOOD).all()
    assert (out[15:17, 15:17, 15:17] == LABEL_BACKGROUND).all()


def test_largest_wood_component_relabels_to_given_label():
    vol = np.full((20, 20, 20), LABEL_KNOT, np.uint8)
    vol[2:10, 2:10, 2:10] = LABEL_WOOD
    vol[15:17, 15:17, 15:17] = LABEL_WOOD

    out = apply_largest_wood_component_rule(vol.copy(), to_label=LABEL_KNOT)

    assert (out[2:10, 2:10, 2:10] == LABEL_WOOD).all()
    assert (out[15:17, 15:17, 15:17] == LABEL_KNOT).all()


def test_single_wood_component_untouched():
    vol = np.full((10, 10, 10), LABEL_BACKGROUND, np.uint8)
    vol[2:8, 2:8, 2:8] = LABEL_WOOD
    out = apply_largest_wood_component_rule(vol.copy())
    assert (out == vol).all()


def test_no_wood_present_is_noop():
    vol = np.full((10, 10, 10), LABEL_BACKGROUND, np.uint8)
    out = apply_largest_wood_component_rule(vol.copy())
    assert (out == vol).all()


def test_postprocess_removes_stray_wood_end_to_end():
    vol = np.full((20, 20, 20), LABEL_BACKGROUND, np.uint8)
    vol[2:10, 2:10, 2:10] = LABEL_WOOD
    vol[15:17, 15:17, 15:17] = LABEL_WOOD
    out, stats = postprocess(vol.copy())
    assert (out[15:17, 15:17, 15:17] == LABEL_BACKGROUND).all()
    assert stats["stray_wood_removed"] == 8
