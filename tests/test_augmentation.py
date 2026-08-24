import numpy as np
import nibabel as nib

from wood_seg.training.augmentation import RareBlobBank


def _save(path, data):
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))


def test_build_blob_mask_excludes_other_components_with_overlapping_bbox(tmp_path):
    """Two disconnected instances of the same class -- an 'L' shape plus an isolated
    voxel that happens to fall inside the L's bounding box -- must be extracted as two
    SEPARATE blobs, each with a mask limited to its own voxels. A bounding-box mask of
    `labeled[sl] > 0` (instead of `== this component's id`) would leak the isolated
    voxel into the L's mask since their boxes overlap.
    """
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    shape = (5, 5, 1)
    lbl = np.zeros(shape, dtype=np.uint8)
    c = 3
    # L-shaped component: bbox spans rows0:3, cols0:3 (9 cells), only 5 of which
    # belong to the component itself.
    lbl[0, 0, 0] = c
    lbl[1, 0, 0] = c
    lbl[2, 0, 0] = c
    lbl[2, 1, 0] = c
    lbl[2, 2, 0] = c
    # isolated single-voxel component INSIDE the L's bounding box, not touching it.
    lbl[0, 2, 0] = c

    img = np.random.default_rng(0).normal(size=shape).astype(np.float32)

    _save(images_dir / "case1_0000.nii.gz", img)
    _save(labels_dir / "case1.nii.gz", lbl)

    bank = RareBlobBank.build(images_dir, labels_dir, classes=[c], max_per_class=10, min_voxels=1)

    assert len(bank) == 2
    sizes = sorted(int(b.mask.sum()) for b in bank.blobs)
    assert sizes == [1, 5]  # not [1, 6] -- the L must not absorb the isolated voxel
    for blob in bank.blobs:
        assert blob.mask.shape == blob.image.shape
        assert blob.cls == c


def test_build_skips_components_below_min_voxels(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    shape = (6, 6, 1)
    lbl = np.zeros(shape, dtype=np.uint8)
    c = 6
    lbl[0, 0, 0] = c  # single voxel, below min_voxels

    _save(images_dir / "case1_0000.nii.gz", np.zeros(shape, dtype=np.float32))
    _save(labels_dir / "case1.nii.gz", lbl)

    bank = RareBlobBank.build(images_dir, labels_dir, classes=[c], max_per_class=10, min_voxels=2)
    assert len(bank) == 0


def test_build_respects_case_ids(tmp_path):
    """The bank must harvest only the fold's TRAINING cases.

    Built over every case in labelsTr, it pastes real instances taken from the fold's
    validation logs into training patches. Under leave-one-log-out that is a direct
    train-on-test leak, and it is invisible in the logs beyond the instance count.
    """
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    shape = (6, 6, 1)
    for case in ("log_a_part0", "log_b_part0"):
        lbl = np.zeros(shape, dtype=np.uint8)
        lbl[1:4, 1:4, 0] = 3  # one 9-voxel component of class 3
        _save(labels_dir / f"{case}.nii.gz", lbl)
        _save(images_dir / f"{case}_0000.nii.gz", np.zeros(shape, dtype=np.int16))

    both = RareBlobBank.build(images_dir, labels_dir, [3], min_voxels=1)
    assert len(both) == 2

    train_only = RareBlobBank.build(
        images_dir, labels_dir, [3], min_voxels=1, case_ids=["log_a_part0"]
    )
    assert len(train_only) == 1


def test_copy_paste_preserves_the_attenuation_deficit():
    """A pasted defect must stay darker than the wood it is pasted into.

    The original transform z-scored the blob and rescaled it to the mean and standard
    deviation of healthy wood in the destination patch, which erases the attenuation
    deficit that defines rot and insect damage -- the model was shown defect-shaped
    regions of ordinary wood.
    """
    from wood_seg.training.augmentation import Blob, CopyPasteRareClass

    shape = (12, 12, 4)
    # Destination: all healthy wood at 100.
    img = np.full((1,) + shape, 100.0, dtype=np.float32)
    seg = np.ones((1,) + shape, dtype=np.int16)

    # Source blob: a dark core (0) inside surrounding wood at 50, so the defect sits
    # 50 below its own local wood level.
    b_img = np.full((4, 4, 2), 50.0, dtype=np.float32)
    b_mask = np.zeros((4, 4, 2), dtype=bool)
    b_mask[1:3, 1:3, :] = True
    b_img[b_mask] = 0.0
    bank = RareBlobBank([Blob(b_img, b_mask, 6)])

    rng = np.random.default_rng(0)
    t = CopyPasteRareClass(bank, max_paste=1, prob=1.0, rng=rng, preserve_intensity=True)
    out = t.apply({"image": img.copy(), "segmentation": seg.copy()})

    pasted = out["segmentation"][0] == 6
    assert pasted.any(), "nothing was pasted"
    # Defect voxels must be clearly below the surrounding healthy level, not equal to it.
    assert out["image"][0][pasted].max() < 90.0


def test_copy_paste_soft_carve_ramps_the_edge():
    """Soft carving must blend the edge instead of leaving one step in attenuation.

    A hard mask puts a step at the blob boundary, and that step is a stronger, more
    learnable cue than the defect texture itself, so the model can score well by finding
    seams that do not occur in real logs.
    """
    from wood_seg.training.augmentation import Blob, CopyPasteRareClass

    shape = (24, 24, 12)
    img = np.full((1,) + shape, 100.0, dtype=np.float32)
    seg = np.ones((1,) + shape, dtype=np.int16)

    # A dark core inside its own surrounding wood, so the paste has real contrast. The
    # mask needs to be several voxels thick or every voxel sits within one step of the
    # edge and the ramp collapses to a single level.
    b_img = np.full((12, 12, 10), 50.0, dtype=np.float32)
    b_mask = np.zeros((12, 12, 10), dtype=bool)
    b_mask[1:11, 1:11, 1:9] = True
    b_img[b_mask] = 0.0
    bank = RareBlobBank([Blob(b_img, b_mask, 6)])

    def run(**kw):
        return CopyPasteRareClass(
            bank, max_paste=1, prob=1.0, rng=np.random.default_rng(0),
            preserve_intensity=True, **kw
        ).apply({"image": img.copy(), "segmentation": seg.copy()})

    hard = run()
    soft = run(soft_carve=True, soft_margin=3.0)

    assert (hard["segmentation"][0] == 6).any(), "nothing was pasted"
    hard_vals = np.unique(hard["image"][0])
    soft_vals = np.unique(soft["image"][0])
    # Hard: destination level plus the pasted level. Soft: the same plus a ramp between.
    assert hard_vals.size < soft_vals.size, (
        f"soft carve produced no intermediate values (hard={hard_vals}, soft={soft_vals})"
    )
