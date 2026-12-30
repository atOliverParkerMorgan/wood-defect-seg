import pytest


@pytest.mark.slow
def test_end_to_end_smoke():
    """Full prepare -> plan -> train (1 epoch, GPU if there is one) -> predict -> Slicer export.

    Needs the full nnU-Net stack; run with:  pytest -m slow
    """
    pytest.importorskip("torch")
    pytest.importorskip("nnunetv2")
    pytest.importorskip("nrrd")

    from wood_seg.smoke import run_smoke

    res = run_smoke()
    assert res["slicer"] is not None
    assert res["labelmap"].exists()
