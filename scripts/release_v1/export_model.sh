#!/bin/bash
# Dataset v1.0: package the baseline model trained on the release's labels (Dataset016, the b05 recipe
# PretrainedTrainer_300ep, fold 5 = the official split) for download, with a model card and checksums, and prove the
# zip works: install it into an empty results folder and predict one test part with nnU-Net 2.9's streaming predictor
# (~/venvs/nnunet-29: GitHub master, 2.9.0 is not on PyPI; the model card names its commit).
#   CODE=~/v1/code_<sha> sbatch scripts/release_v1/export_model.sh        (after p1-score; OUT defaults to ~/v1/model)
# The weights are fine-tuned from nnFoundationCNN (CC BY-SA 4.0), so the model is CC BY-SA 4.0 (the labels stay CC BY:
# no model fine-tuned from it made labels).
# Nodes 021-026 (P100, V100) are excluded: nnunet-29's torch 2.14.1+cu130 has no kernels below compute capability 7.5
# (checked on node 024, 2026-12-12); 038 has a faulty GPU. On 2026-12-12 it ran with --partition=gpu2,gpu --time=00:15:00
# (the b05 trial took 4:48).
#SBATCH --job-name=v1-model
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --exclude=cf-prod-node-[021-026,038]
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --output=/home/morgaoli/v1/logs/%x_%j.log
set -euo pipefail
: "${CODE:?set CODE=~/v1/code_<sha>}"
D=/home/morgaoli/wood-defect-seg/data
export nnUNet_raw=$D/nnUNet_raw nnUNet_preprocessed=$D/nnUNet_preprocessed nnUNet_results=$D/nnUNet_results
DID=${DID:-16}; FOLD=${FOLD:-5}; TR=${TR:-PretrainedTrainer_300ep}
OUT=${OUT:-$HOME/v1/model}; NAME=${NAME:-oak-ct-defects-v1.0-baseline}
NAME_D=$(cd $nnUNet_preprocessed && ls -d $(printf "Dataset%03d_*" "$DID") | head -1)
PL=$(ls $nnUNet_preprocessed/$NAME_D/ | grep "^ptPlans__nnFoundationCNN" | sed "s/.json$//" | head -1)
RES=$nnUNet_results/$NAME_D/${TR}__${PL}__3d_fullres
[ -s "$RES/fold_$FOLD/validation/summary.json" ] || { echo "fold $FOLD of $NAME_D is not finished ($RES)"; exit 1; }
mkdir -p "$OUT"
echo "== export $RES fold $FOLD $(date)"
rm -f "$OUT/$NAME.zip"
~/venvs/nnunet-master/bin/nnUNetv2_export_model_to_zip -d "$DID" -o "$OUT/$NAME.zip" -c 3d_fullres -tr "$TR" -p "$PL" \
  -f "$FOLD"
cp "$nnUNet_preprocessed/$NAME_D/provenance.json" "$OUT/training_provenance.json"
cp "$RES/fold_$FOLD/progress.png" "$OUT/training_progress.png" 2>/dev/null || true

echo "== model card $(date)"
cd ~/wood-defect-seg
SCORES=results/bench/phase1/${NAME_D}_2026-12-02
# the nnU-Net the smoke test below predicts with: 2.9.0 was not on PyPI on 2026-12-12 (2.8.1 was), so the card names the
# GitHub commit of ~/venvs/nnunet-29
N29=$(~/venvs/nnunet-29/bin/python -c "import glob, json, os, nnunetv2
f = glob.glob(os.path.dirname(nnunetv2.__file__) + '/../nnunetv2-*.dist-info/direct_url.json')
print(json.load(open(f[0])).get('vcs_info', {}).get('commit_id', '') if f else '')")
python3 - "$OUT" "$NAME" "$SCORES" "$PL" "$TR" "$FOLD" "$NAME_D" "$N29" <<'EOF'
import json, sys
from pathlib import Path
out, name, scores, pl, tr, fold, ds, n29 = sys.argv[1:]
pip = (f'pip install "nnunetv2 @ git+https://github.com/MIC-DKFZ/nnUNet.git@{n29}"   # the version this zip was tested with'
       if n29 else 'pip install "nnunetv2>=2.9"')
def summ(ref):
    p = Path(scores) / f"official_{ref}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())["summary"]
rows = []
for ref, title in (("gold", "the test labels (`labels.nii.gz`)"), ("hand", "the hand labels (`labels_hand.nii.gz`)")):
    s = summ(ref)
    if s is None:
        rows.append(f"| {title} | (not scored yet) |")
        continue
    cls = ["Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage"]
    d = [f"{s['mean_present'][c]['dice']:.3f}" for c in cls]
    lo, hi = s["ci95_mean_dice_1_6"]
    rows.append(f"| {title} | " + " | ".join(d) + f" | {s['mean_dice_1_6_present']:.3f} | {lo:.3f}-{hi:.3f} |")
card = f"""# {name}: baseline segmentation model for the oak CT defect dataset v1.0

nnU-Net (residual-encoder U-Net) initialised from nnFoundationCNN and fine-tuned for 300 epochs on the 31 labelled logs
of dataset v1.0 with its benchmark labels (`labels_benchmark.nii.gz`, label release 2026-12-02): the official split's
training set. It was not trained on the corrected labels (`labels.nii.gz`) of the same dataset. Input: one CT channel
(scanner units, HU-like); output: 0 background, 1 healthy wood, 2 knot, 3 rot, 4 bark, 5 crack, 6 insect galleries.

- Dataset {ds}, trainer `{tr}`, plans `{pl}`, configuration `3d_fullres`, fold {fold} (the official split).
- Patch 192^3 at 0.65 x 0.40 x 0.65 mm (resampled from the CT), z-score input normalisation.
- `training_provenance.json`: the code, label release and nnU-Net version it was trained with. Its field `gold` names the test labels.

## Scores on the official test set (21 hand-labelled parts of 5 logs)

Dice per class (over the logs that have the class) and the mean over classes 1-6 with a bootstrap interval over the 5
test logs (`evaluate.py` of the dataset package).

| reference | Healthy wood | Knot | Rot | Bark | Crack | Insect | mean | 95 % CI |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + f"""

Against the test labels, bark, healthy wood and crack width partly follow the rules that made the training labels; against
the hand labels, knot, rot and the galleries in the wood are the nearest to an independent check. With 5 test logs,
differences under about 0.01 are inside the noise.

## Use

Needs nnU-Net 2.9 or later (the checkpoints are safetensors). It was tested with 2.9.0 from GitHub, which was not on
PyPI when this model was made (2.8.1 was the last release there). Whole logs fit in about 14 GB of host RAM with the
streaming predictor:

    {pip}
    export nnUNet_results=$PWD/results
    nnUNetv2_install_pretrained_model_from_zip {name}.zip
    nnUNetv2_predict_streaming -i CT_DIR -o OUT_DIR -d {ds} -c 3d_fullres -f {fold} -tr {tr} -p {pl}

CT_DIR holds `<case>_0000.nii.gz` files (the dataset's `ct.nii.gz`, renamed).

The PyTorch build it was tested with (2.14.1+cu130, the CUDA 13 wheels) has no kernels for GPUs below compute capability
7.5 (V100, P100); on those, install a CUDA 12.6 build of torch first
(`pip install torch --index-url https://download.pytorch.org/whl/cu126`).

## Limits

Trained on one species (oak), one medical CT (Siemens SOMATOM Scope, 130 kV, B60s) and log sections of 0.5-0.7 m;
not tested on industrial log scanners (about 1 x 1 x 10 mm), other species or wet logs. Sound and dead knots are one
class. Insect galleries depend on the dataset's conventions and are the weakest class. The per-log inner-bark and seam
conventions of the dataset cannot be learned from the CT.

## Licence

CC BY-SA 4.0, inherited from the nnFoundationCNN checkpoint it was fine-tuned from. Cite the dataset (CITATION.cff of
the package) and nnFoundation.
"""
Path(out, "MODEL_CARD.md").write_text(card)
print(card)
EOF
(cd "$OUT" && sha256sum "$NAME.zip" MODEL_CARD.md training_provenance.json > SHA256SUMS && cat SHA256SUMS)

echo "== smoke test: install the zip into an empty results folder and predict one test part $(date)"
T=$(mktemp -d -p "$HOME/v1")
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/results" "$T/in" "$T/out"
ln -s "$D/raw/images/dub_3_part0_0000.nii.gz" "$T/in/"
nnUNet_results=$T/results ~/venvs/nnunet-29/bin/nnUNetv2_install_pretrained_model_from_zip "$OUT/$NAME.zip"
nnUNet_results=$T/results ~/venvs/nnunet-29/bin/nnUNetv2_predict_streaming -i "$T/in" -o "$T/out" -d "$DID" \
  -c 3d_fullres -f "$FOLD" -tr "$TR" -p "$PL"
~/venvs/nnunet-29/bin/python - "$T/out/dub_3_part0.nii.gz" "$RES/fold_$FOLD/validation/dub_3_part0.nii.gz" <<'EOF'
import sys
import nibabel as nib
import numpy as np
a = np.asarray(nib.load(sys.argv[1]).dataobj)
b = np.asarray(nib.load(sys.argv[2]).dataobj)
agree = float((a == b).mean()) if a.shape == b.shape else float("nan")
print(f"zip prediction vs the fold's own validation output: shape {a.shape} vs {b.shape}, voxel agreement {agree:.5f}")
sys.exit(0 if agree > 0.999 else 1)
EOF
ls -la "$OUT"
echo "== done $(date)"
