import numpy as np
import nibabel as nib

from wood_seg.inference.slicer import from_slicer, to_slicer


def test_seg_nrrd_roundtrip_preserves_labels(tmp_path):
    lbl = np.zeros((10, 12, 14), np.uint8)
    lbl[2:5, 3:6, 4:7] = 3  # rot
    lbl[6:8, 2:4, 5:9] = 5  # crack
    lbl[0, 0, 0] = 6        # insect speck
    affine = np.diag([0.406, 0.406, 0.766, 1.0])

    lbl_path = tmp_path / "case.nii.gz"
    nib.save(nib.Nifti1Image(lbl, affine), str(lbl_path))

    seg_path = to_slicer(lbl_path, tmp_path / "case.seg.nrrd")
    assert seg_path.exists()

    back, _ = from_slicer(seg_path)
    assert back.shape == lbl.shape
    assert set(np.unique(back)) == set(np.unique(lbl))
    assert np.array_equal(back, lbl)


def test_from_slicer_reads_nifti_labelmap(tmp_path):
    lbl = np.zeros((6, 6, 6), np.uint8)
    lbl[1:3, 1:3, 1:3] = 4
    p = tmp_path / "corr.nii.gz"
    nib.save(nib.Nifti1Image(lbl, np.eye(4)), str(p))
    back, _ = from_slicer(p)
    assert np.array_equal(back, lbl)


def test_seg_nrrd_writes_ignore_segment(tmp_path):
    import nrrd

    lbl = np.ones((6, 6, 10), np.uint8)
    lbl[..., :2] = 7
    lbl[2:4, 2:4, 4:6] = 2
    lbl_path = tmp_path / "case.nii.gz"
    nib.save(nib.Nifti1Image(lbl, np.eye(4)), str(lbl_path))
    seg_path = to_slicer(lbl_path, tmp_path / "case.seg.nrrd")
    _, header = nrrd.read(str(seg_path))
    names = {v for k, v in header.items() if k.endswith("_Name")}
    assert "Ignore (partial scan)" in names
    back, _ = from_slicer(seg_path)
    assert np.array_equal(back, lbl)


def test_color_table_includes_ignore(tmp_path):
    from wood_seg.inference.slicer import write_color_table

    text = write_color_table(tmp_path / "t.ctbl").read_text()
    assert any(line.startswith("7 ") for line in text.splitlines())
