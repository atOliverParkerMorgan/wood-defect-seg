"""Points where a log's labels changed from class A to class B between two volumes, spread over the log (for crops).

python scripts/review2/diff_points.py BEFORE.nii.gz AFTER.nii.gz A B N    -> prints N points "x,y,z" joined by +
"""
import sys

import numpy as np
from scipy import ndimage as ndi

from wood_seg.annotation import volumes

a = volumes.load(sys.argv[1], np.uint8).data
b = volumes.load(sys.argv[2], np.uint8).data
m = (a == int(sys.argv[3])) & (b == int(sys.argv[4]))
lab, n = ndi.label(m, np.ones((3, 3, 3), bool))
sizes = np.bincount(lab.ravel())
sizes[0] = 0
pts = []
for i in np.argsort(sizes)[::-1][:int(sys.argv[5])]:
    if not sizes[i]:
        break
    w = np.argwhere(lab == i)
    pts.append(w[len(w) // 2])
print("+".join(",".join(str(int(v)) for v in p) for p in pts))
