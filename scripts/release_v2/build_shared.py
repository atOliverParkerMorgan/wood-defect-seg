"""v2 (2026-12-18): a training dataset = Dataset<SRC> with the 31 logs' labels replaced by RELEASE's, without copying
the images (the home quota has ~54 GB free, a full build needs ~61 GB).
raw: gold parts and the CT images are symlinks to SRC's files; a log's label is cropped like wood_seg.data.prepare
     (crop_ignored_ends) and written. A log whose crop range changed gets its own cropped image.
preprocessed (the nnFoundationCNN/PrimusM data folder, plans of SRC): image .b2nd symlinked when the crop is the same
     (checked: same shape after preprocessing); the label is preprocessed by nnU-Net's own preprocessor and written with
     save_seg, properties .pkl rewritten. Otherwise the whole case is preprocessed. Afterwards run
     nnUNetv2_extract_sampling_locations.
python build_shared.py SRC_DID DID DNAME RELEASE OLD_RELEASE NP"""
import json, os, shutil, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, nibabel as nib
SRC, DID, DNAME, REL, OLD, NP = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), int(sys.argv[6])
RAW, PRE = Path(os.environ["nnUNet_raw"]), Path(os.environ["nnUNet_preprocessed"])
sname = next(p.name for p in PRE.glob(f"Dataset{SRC:03d}_*")); name = f"Dataset{DID:03d}_{DNAME}"
assert not (RAW / name).exists() and not (PRE / name).exists(), "target exists"
from wood_seg.annotation.volumes import infer_log_axis
from wood_seg.data.split_volumes import _shift_affine
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2, comp_blosc2_params
from batchgenerators.utilities.file_and_folder_operations import write_pickle
import blosc2


def crop(lab, zooms):
    ign = lab == 7
    if not ign.any():
        return None
    ax = infer_log_axis(lab.shape, zooms); oth = tuple(i for i in range(3) if i != ax)
    k = np.flatnonzero(~ign.any(axis=oth)); return ax, int(k[0]), int(k[-1]) + 1


sraw, draw = RAW / sname, RAW / name
spre = PRE / sname; plans_files = sorted(spre.glob("ptPlans__*.json"))
DF = json.loads(plans_files[0].read_text())["configurations"]["3d_fullres"]["data_identifier"]
dpre = PRE / name / DF


def setup():
    for d in ("imagesTr", "labelsTr"):
        (draw / d).mkdir(parents=True)
    dpre.mkdir(parents=True); (PRE / name / "gt_segmentations").mkdir()
    for f in ["dataset_fingerprint.json", "splits_final.json", "nnUNetResEncUNetLPlans.json"] + [p.name for p in plans_files]:
        j = json.loads((spre / f).read_text())
        if isinstance(j, dict) and "dataset_name" in j:
            j["dataset_name"] = name
        (PRE / name / f).write_text(json.dumps(j, indent=1))
    ds = json.loads((sraw / "dataset.json").read_text()); ds["dataset_name"] = DNAME
    for p in (draw / "dataset.json", PRE / name / "dataset.json"):
        p.write_text(json.dumps(ds, indent=1))


def job(c):
    img_s = sraw / "imagesTr" / f"{c}_0000.nii.gz"
    if not c.startswith("DUB_"):
        os.symlink(os.path.realpath(img_s), draw / "imagesTr" / img_s.name)
        os.symlink(os.path.realpath(sraw / "labelsTr" / f"{c}.nii.gz"), draw / "labelsTr" / f"{c}.nii.gz")
        for suf in (".b2nd", "_seg.b2nd", ".pkl"):
            os.symlink(os.path.realpath(spre / DF / f"{c}{suf}"), dpre / f"{c}{suf}")
        os.symlink(os.path.realpath(spre / "gt_segmentations" / f"{c}.nii.gz"), PRE / name / "gt_segmentations" / f"{c}.nii.gz")
        return c, "gold linked"
    li = nib.load(str(REL / "logs" / f"{c}.nii.gz")); lab = np.asarray(li.dataobj).astype(np.uint8)
    lo = nib.load(str(OLD / "logs" / f"{c}.nii.gz")); old = np.asarray(lo.dataobj).astype(np.uint8)
    cn, co = crop(lab, li.header.get_zooms()[:3]), crop(old, lo.header.get_zooms()[:3])
    same = cn == co
    simg = nib.load(str(img_s))
    sl = None
    if cn is not None:
        ax, s, e = cn; sl = [slice(None)] * 3; sl[ax] = slice(s, e); sl = tuple(sl)
        assert not (lab[sl] == 7).any(), f"{c}: ignore inside the log"
        aff = _shift_affine(li.affine, ax, s); lab_c = lab[sl]
    else:
        aff, lab_c = li.affine, lab
    out_lbl = draw / "labelsTr" / f"{c}.nii.gz"
    nib.save(nib.Nifti1Image(lab_c.astype(np.uint8), aff, li.header), str(out_lbl))
    out_img = draw / "imagesTr" / img_s.name
    if same:
        assert simg.shape == lab_c.shape, f"{c}: image {simg.shape} vs label {lab_c.shape}"
        os.symlink(os.path.realpath(img_s), out_img)
    else:  # a new crop: cut the original CT (the source image is already cropped with the old range)
        home = Path.home() / "wood-defect-seg"
        src = next(p for d in ("data/raw/images", "data/pseudo/images")
                   for p in (home / d / f"{c}_0000.nii.gz", home / d / f"{c}.nii.gz") if p.exists())
        im0 = nib.load(str(src)); a = np.asarray(im0.dataobj)
        assert a.shape == lab.shape, f"{c}: CT {a.shape} vs label {lab.shape}"
        if sl is not None:
            a = a[sl]
        nib.save(nib.Nifti1Image(a, aff, im0.header), str(out_img))
    shutil.copyfile(out_lbl, PRE / name / "gt_segmentations" / f"{c}.nii.gz")
    pm = PlansManager(str(PRE / name / plans_files[0].name)); cm = pm.get_configuration("3d_fullres")
    pp = cm.preprocessor_class(verbose=False)
    tr = str(dpre / c)
    if same:
        data, seg, props = pp.run_case([str(out_img)], str(out_lbl), pm, cm, str(PRE / name / "dataset.json"))
        old_shape = blosc2.open(str(spre / DF / f"{c}.b2nd"), mode="r").shape
        assert tuple(old_shape) == tuple(data.shape), f"{c}: preprocessed shape {data.shape} vs {old_shape}"
        os.symlink(os.path.realpath(spre / DF / f"{c}.b2nd"), tr + ".b2nd")
        seg = seg.astype(np.int16, copy=False)
        bs, cs = comp_blosc2_params(seg.shape, tuple(cm.patch_size), seg.itemsize)
        nnUNetDatasetBlosc2.save_seg(seg, tr + "_seg", chunks_seg=cs, blocks_seg=bs)
        write_pickle(props, tr + ".pkl")
        ch = int((lab_c != np.asarray(nib.load(str(sraw / "labelsTr" / f"{c}.nii.gz")).dataobj)).sum())
        return c, f"image shared, label voxels changed vs Dataset{SRC:03d}: {ch}"
    pp.run_case_save(tr, [str(out_img)], str(out_lbl), pm, cm, str(PRE / name / "dataset.json"))
    return c, f"NEW CROP {cn} (was {co}): case preprocessed in full"


if __name__ == "__main__":
    setup()
    cases = sorted(p.name[:-7] for p in (sraw / "labelsTr").glob("*.nii.gz"))
    print(name, "cases", len(cases), "logs", sum(c.startswith("DUB_") for c in cases), "data folder", DF, flush=True)
    with Pool(NP) as p:
        for c, msg in p.imap_unordered(job, cases):
            print(c, msg, flush=True)
    print("done", name)
