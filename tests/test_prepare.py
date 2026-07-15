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
