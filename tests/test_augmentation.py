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
