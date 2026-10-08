import json

import numpy as np
import nibabel as nib

from wood_seg import config
from wood_seg.data.prepare import prepare_dataset
from wood_seg.env import nnunet_dirs


def _write_case(images, labels, case, shape=(8, 8, 8)):
    affine = np.eye(4)
    nib.save(nib.Nifti1Image(np.zeros(shape, np.int16), affine), str(images / f"{case}.nii.gz"))
    lab = np.zeros(shape, np.uint8)
    lab[0, 0, 0] = 6  # a rare-class voxel
    nib.save(nib.Nifti1Image(lab, affine), str(labels / f"{case}.nii.gz"))


def test_prepare_builds_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("WOODSEG_DATA_ROOT", str(tmp_path / "data"))
    images = tmp_path / "img"
    labels = tmp_path / "lbl"
    images.mkdir()
    labels.mkdir()
    _write_case(images, labels, "log1")
    _write_case(images, labels, "log2")

    prepared = prepare_dataset(images, labels)
    assert len(prepared) == 2

    ds_dir = nnunet_dirs(tmp_path / "data")["nnUNet_raw"] / config.DATASET_FOLDER
    assert (ds_dir / "imagesTr" / "log1_0000.nii.gz").exists()
    assert (ds_dir / "labelsTr" / "log1.nii.gz").exists()

    meta = json.loads((ds_dir / "dataset.json").read_text(encoding="utf-8"))
    assert meta["numTraining"] == 2
    assert meta["labels"]["background"] == 0
    assert meta["file_ending"] == ".nii.gz"
    assert meta["channel_names"]["0"] == "CT"


def _pair_with_ignore(tmp_path, ignore_slices, name="log9"):
    images = tmp_path / "img"
    labels = tmp_path / "lbl"
    images.mkdir(exist_ok=True)
    labels.mkdir(exist_ok=True)
    affine = np.diag([0.7, 0.7, 0.5, 1.0])
    img = np.arange(6 * 6 * 10, dtype=np.int16).reshape(6, 6, 10)
    lab = np.ones((6, 6, 10), np.uint8)
    lab[..., ignore_slices] = config.IGNORE_LABEL
    nib.save(nib.Nifti1Image(img, affine), str(images / f"{name}.nii.gz"))
    nib.save(nib.Nifti1Image(lab, affine), str(labels / f"{name}.nii.gz"))
    return images, labels


def test_crop_ignored_ends_crops_and_shifts_affine(tmp_path):
    from wood_seg.data.prepare import crop_ignored_ends

    images, labels = _pair_with_ignore(tmp_path, [0, 1, 8, 9])
    removed = crop_ignored_ends(images / "log9.nii.gz", labels / "log9.nii.gz")
    assert removed == 4
    img = nib.load(str(images / "log9.nii.gz"))
    lab = nib.load(str(labels / "log9.nii.gz"))
    assert img.shape == lab.shape == (6, 6, 6)
    assert not (np.asarray(lab.dataobj) == config.IGNORE_LABEL).any()
    assert np.asarray(img.dataobj)[0, 0, 0] == 2          # first kept slice was z=2
    assert np.isclose(img.affine[2, 3], 2 * 0.5) and np.allclose(lab.affine, img.affine)


def test_crop_ignored_ends_rejects_interior_ignore(tmp_path):
    import pytest

    from wood_seg.data.prepare import crop_ignored_ends

    images, labels = _pair_with_ignore(tmp_path, [5])
    with pytest.raises(ValueError):
        crop_ignored_ends(images / "log9.nii.gz", labels / "log9.nii.gz")


def test_prepare_crops_labels_with_ignore(tmp_path, monkeypatch):
    monkeypatch.setenv("WOODSEG_DATA_ROOT", str(tmp_path / "data"))
    images, labels = _pair_with_ignore(tmp_path, [0, 9])
    prepare_dataset(images, labels)
    ds_dir = nnunet_dirs(tmp_path / "data")["nnUNet_raw"] / config.DATASET_FOLDER
    lab = nib.load(str(ds_dir / "labelsTr" / "log9.nii.gz"))
    assert lab.shape == (6, 6, 8)
    assert nib.load(str(ds_dir / "imagesTr" / "log9_0000.nii.gz")).shape == (6, 6, 8)
    assert not (np.asarray(lab.dataobj) == config.IGNORE_LABEL).any()
