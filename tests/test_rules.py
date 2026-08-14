import numpy as np
from scipy import ndimage

from wood_seg.postprocessing.rules import (
    LABEL_BARK,
    LABEL_BACKGROUND,
    LABEL_CRACK,
    LABEL_KNOT,
    LABEL_ROT,
    LABEL_WOOD,
    apply_background_to_rot_rule,
    apply_crack_to_background_rule,
    apply_largest_wood_component_rule,
    apply_rot_to_crack_rule,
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


# ------------------------------------------------------------------------------------
# Regression tests for the vectorized per-component rules (previously a Python loop
# doing a full-volume boolean AND + any()/sum() per connected component -- these check
# that components are still resolved INDEPENDENTLY of each other after vectorizing).
# ------------------------------------------------------------------------------------
def test_largest_wood_component_relabels_all_smaller_islands():
    vol = np.full((20, 20, 20), LABEL_BACKGROUND, np.uint8)
    vol[2:10, 2:10, 2:10] = LABEL_WOOD      # large: 512 voxels
    vol[15:17, 15:17, 15:17] = LABEL_WOOD   # small island A: 8 voxels
    vol[0:2, 0:2, 0:2] = LABEL_WOOD         # small island B: 8 voxels, opposite corner

    out = apply_largest_wood_component_rule(vol.copy())

    assert (out[2:10, 2:10, 2:10] == LABEL_WOOD).all()
    assert (out[15:17, 15:17, 15:17] == LABEL_BACKGROUND).all()
    assert (out[0:2, 0:2, 0:2] == LABEL_BACKGROUND).all()


def test_bridged_blob_is_still_removed():
    vol = np.full((10, 10, 40), LABEL_BACKGROUND, np.uint8)
    vol[2:10, 2:10, 2:10] = LABEL_WOOD                 # trunk: 8x8x8 = 512 voxels
    vol[3:8, 3:8, 25:30] = LABEL_WOOD                  # blob: 5x5x5 = 125 voxels, far away
    vol[5, 5, 10:25] = LABEL_WOOD                      # 1-voxel-wide bridge trunk -> blob

    # sanity: raw connectivity really does merge these into one component
    _, raw_n = ndimage.label(vol == LABEL_WOOD)
    assert raw_n == 1

    out = apply_largest_wood_component_rule(vol.copy())

    assert (out[2:10, 2:10, 2:10] == LABEL_WOOD).all()       # trunk kept
    assert (out[3:8, 3:8, 25:30] == LABEL_BACKGROUND).all()  # blob removed
    assert (out[5, 5, 10:25] == LABEL_BACKGROUND).all()      # bridge removed


def test_thin_single_component_not_wiped_by_opening():
    vol = np.full((10, 10, 10), LABEL_BACKGROUND, np.uint8)
    vol[4, 4, 2:8] = LABEL_WOOD  # a single 1-voxel-wide rod, no other wood anywhere
    out = apply_largest_wood_component_rule(vol.copy())
    assert (out[4, 4, 2:8] == LABEL_WOOD).all()


def test_rot_to_crack_only_converts_components_actually_near_crack():
    vol = np.full((30, 10, 10), LABEL_WOOD, np.uint8)
    vol[2:4, 2:4, 2:4] = LABEL_CRACK
    vol[4:6, 2:4, 2:4] = LABEL_ROT      # touches the crack neighborhood -> converts
    vol[20:22, 2:4, 2:4] = LABEL_ROT    # far from crack -> stays rot

    out = apply_rot_to_crack_rule(vol.copy(), rot_crack_distance_vx=1.0)

    assert (out[4:6, 2:4, 2:4] == LABEL_CRACK).all()
    assert (out[20:22, 2:4, 2:4] == LABEL_ROT).all()


def test_background_to_rot_respects_size_cap_and_adjacency_independently():
    vol = np.full((30, 10, 10), LABEL_WOOD, np.uint8)
    vol[10:13, 3:6, 3:6] = LABEL_ROT

    vol[13, 3:6, 3:6] = LABEL_BACKGROUND  # small (9vx), touches rot -> converts
    vol[9, :, :] = LABEL_BACKGROUND       # large (100vx), also touches rot -> stays (cap)

    out = apply_background_to_rot_rule(vol.copy(), bg_max_size_vx=50)

    assert (out[13, 3:6, 3:6] == LABEL_ROT).all()
    assert (out[9, :, :] == LABEL_BACKGROUND).all()


def test_crack_to_background_evaluates_each_component_independently():
    vol = np.full((30, 10, 10), LABEL_WOOD, np.uint8)
    vol[:, :, 0] = LABEL_BARK

    vol[2:4, 2:4, 1] = LABEL_CRACK   # right next to the bark slab -> becomes background
    vol[20:22, 2:4, 8] = LABEL_CRACK  # far from bark -> stays crack

    out = apply_crack_to_background_rule(
        vol.copy(), crack_bark_distance_vx=2.0, crack_bark_fraction=0.8
    )

    assert (out[2:4, 2:4, 1] == LABEL_BACKGROUND).all()
    assert (out[20:22, 2:4, 8] == LABEL_CRACK).all()
