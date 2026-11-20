"""CT | before | after crops of DUB_13 around pin #5 (372,377,1364), on a few slices; magenta = Crack before, Background now."""
import sys, numpy as np, nibabel as nib
from PIL import Image
sys.path.insert(0, "/home/morgaoli/rv6/code/src")

RGB = np.array([(0,0,0),(51,204,51),(242,153,25),(153,51,217),(153,102,51),(255,0,0),(0,128,255),(128,128,128)], np.uint8)
d = "/home/morgaoli/wood-defect-seg/data"
ct = nib.load(f"{d}/raw/images/DUB_13_0000.nii.gz").dataobj if False else None
import glob
ctp = ["/home/morgaoli/wood-defect-seg/predictions/round2_student/DUB_13/_input/DUB_13_0000.nii.gz"]
print(ctp)
ct = np.asarray(nib.load(ctp[0]).dataobj)
old = np.asarray(nib.load("/home/morgaoli/rv6/final_before/DUB_13.nii.gz").dataobj)
new = np.asarray(nib.load(f"{d}/annotation/cases/DUB_13/final/DUB_13.nii.gz").dataobj)
x0, x1, y0, y1 = 330, 400, 340, 410
rows = []
for z in (1346, 1354, 1370, 1378, 1384):
    c = ct[x0:x1, y0:y1, z].astype(np.float32)
    g = np.clip((c + 1000) / 1400 * 255, 0, 255).astype(np.uint8)
    g3 = np.stack([g] * 3, -1)
    o, n = old[x0:x1, y0:y1, z], new[x0:x1, y0:y1, z]
    a = (0.5 * g3 + 0.5 * RGB[o]).astype(np.uint8)
    b = (0.5 * g3 + 0.5 * RGB[n]).astype(np.uint8)
    lost = (o == 5) & (n == 0)
    b[lost] = (255, 0, 255)
    rows.append(np.concatenate([g3, np.full((x1 - x0, 2, 3), 255, np.uint8), a, np.full((x1 - x0, 2, 3), 255, np.uint8), b], 1))
    print(z, "lost", int(lost.sum()), "new crack", int(((o != 5) & (n == 5)).sum()))
im = np.concatenate([np.concatenate([r, np.full((2, r.shape[1], 3), 255, np.uint8)], 0) for r in rows], 0)
Image.fromarray(im).resize((im.shape[1] * 4, im.shape[0] * 4), Image.NEAREST).save("/home/morgaoli/rv6/sheets/DUB_13_p5.png")
