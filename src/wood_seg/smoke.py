"""Synthetic data + end-to-end smoke test (no real logs or GPU required).

``make_synthetic_dataset`` writes a handful of small anisotropic volumes containing all
seven classes. ``run_smoke`` drives the full pipeline on them —
prepare -> plan -> train (1 epoch) -> predict -> Slicer export — and asserts a valid
``.seg.nrrd`` is produced, proving the nnU-Net wiring end-to-end.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from wood_seg import config
from wood_seg.env import ensure_env, nnunet_dirs


def _sphere(label, img, center, radius, cls, intensity):
    D, H, W = label.shape
    cz = np.arange(D)[:, None, None]
    cy = np.arange(H)[None, :, None]
    cx = np.arange(W)[None, None, :]
    dist2 = (cz - center[0]) ** 2 + (cy - center[1]) ** 2 + (cx - center[2]) ** 2
    mask = dist2 <= radius ** 2
    label[mask] = cls
    img[mask] = intensity


def make_synthetic_case(shape=(96, 96, 96), seed=0):
    rng = np.random.default_rng(seed)
    D, H, W = shape
    label = np.zeros(shape, np.uint8)
    img = np.full(shape, -1000.0, np.float32)  # air

    yy, xx = np.mgrid[0:D, 0:H]
    cx, cy = D / 2.0, H / 2.0
    r = np.sqrt((yy - cx) ** 2 + (xx - cy) ** 2)
    wood_r = min(D, H) * 0.42
    bark_r = wood_r * 1.06
    wood_mask = r <= wood_r
    bark_mask = (r > wood_r) & (r <= bark_r)
    for z in range(W):
        label[wood_mask, z] = 1
        label[bark_mask, z] = 4
    img[label == 1] = 0.0
    img[label == 4] = 200.0

    _sphere(label, img, (D * 0.4, H * 0.5, W * 0.3), 6, 2, 300.0)   # knot
    _sphere(label, img, (D * 0.46, H * 0.56, W * 0.36), 4, 3, -200.0)  # rot near knot
    _sphere(label, img, (cx + wood_r * 0.85, cy, W * 0.6), 2, 6, -400.0)  # insect near bark

    for z in range(W):  # radial crack plane
        for rr in range(int(wood_r)):
            px, py = int(cx + rr), int(cy)
            if 0 <= px < D and label[px, py, z] == 1:
                label[px, py, z] = 5
                img[px, py, z] = -800.0

    img += rng.normal(0, 25, shape).astype(np.float32)
    return img.astype(np.int16), label


def make_synthetic_dataset(images_dir, labels_dir, n_cases=3, shape=(96, 96, 96)):
    import nibabel as nib

    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([*config.RAW_SPACING, 1.0])
    for i in range(n_cases):
        img, lbl = make_synthetic_case(shape=shape, seed=i)
        case = f"log{i + 1}"
        nib.save(nib.Nifti1Image(img, affine), str(images_dir / f"{case}.nii.gz"))
        nib.save(nib.Nifti1Image(lbl, affine), str(labels_dir / f"{case}.nii.gz"))
    print(f"[smoke] wrote {n_cases} synthetic case(s) to {images_dir.parent}")
    return images_dir, labels_dir


def _run(cmd):
    print("[smoke][cmd] " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, env=os.environ.copy())


def _device() -> str:
    """One device for training and prediction: WOODSEG_SMOKE_DEVICE, else a GPU when there is one (a minute; ~25 on a CPU)."""
    if os.environ.get("WOODSEG_SMOKE_DEVICE"):
        return os.environ["WOODSEG_SMOKE_DEVICE"]
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _write_smoke_configs(cfg_dir: Path) -> None:
    """A temp config dir that forces a 1-epoch run; class map falls back to defaults."""
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "training.yaml").write_text(
        "num_epochs: 1\n"
        "planner: nnUNetPlanner\n"
        "plans: nnUNetPlans\n"
        "imbalance:\n"
        "  oversample_foreground_percent: 0.5\n"
        "  case_oversample_factor: 2\n"
        "  rare_label_idx: 6\n",
        encoding="utf-8",
    )
    # keep skeleton recall on to exercise that path; leave boundary/blob off (defaults)
    (cfg_dir / "loss.yaml").write_text(
        "skeleton_recall:\n  enabled: true\n  weight: 0.5\n  every_n_steps: 2\n  downsample_factor: 2\n",
        encoding="utf-8",
    )


def run_smoke() -> dict:
    root = Path(tempfile.mkdtemp(prefix="woodseg_smoke_"))
    os.environ["WOODSEG_DATA_ROOT"] = str(root / "data")
    cfg_dir = root / "configs"
    _write_smoke_configs(cfg_dir)
    os.environ["WOODSEG_CONFIG_DIR"] = str(cfg_dir)
    ensure_env()

    raw_images, raw_labels = root / "raw" / "images", root / "raw" / "labels"
    make_synthetic_dataset(raw_images, raw_labels, n_cases=3)

    from wood_seg.data.prepare import prepare_dataset
    from wood_seg.data.splits import write_leave_one_log_out_splits
    from wood_seg.inference.predict import predict_log
    from wood_seg.training.register import register_trainer

    prepare_dataset(raw_images, raw_labels)

    _run(["nnUNetv2_plan_and_preprocess", "-d", config.DATASET_ID, "-c", "3d_fullres",
          "--verify_dataset_integrity"])

    pre_dir = sorted(nnunet_dirs()["nnUNet_preprocessed"].glob(f"Dataset{config.DATASET_ID:03d}_*"))[0]
    write_leave_one_log_out_splits(pre_dir)

    register_trainer()
    os.environ["nnUNet_compile"] = "0"
    device = _device()
    _run(["nnUNetv2_train", config.DATASET_ID, "3d_fullres", "0",
          "-tr", "nnUNetTrainerWoodDefect", "-p", "nnUNetPlans", "-device", device])

    test_ct = sorted(raw_images.glob("*.nii.gz"))[0]
    res = predict_log(test_ct, root / "pred", configuration="3d_fullres", fold="0",
                      plans="nnUNetPlans", do_postprocess=True, export_slicer=True,
                      device=device)

    slicer_out = res.get("slicer")
    assert slicer_out and Path(slicer_out).exists(), "Slicer export missing"
    print(f"[smoke] OK -> {res}")
    return res


if __name__ == "__main__":
    run_smoke()
