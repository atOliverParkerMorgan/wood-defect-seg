"""Round 14: give back the pieces that rounds 12/13 took from the author's drawings, where the CT agrees with the author (each viewed).
python restore14.py PINS_DIR CROPS_DIR OUT_DIR   (undone.py finds the pieces; the ones NOT given back are in README.md)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).parent)); from undone import chain, pieces, ROOT  # noqa: E402
from hand14 import tissue  # noqa: E402
BACK = {"DUB_13": {(3, 4)}, "DUB_15": {(2, 1)}, "DUB_27": {(2, 1)}, "DUB_28": {(5, 6)}, "DUB_35": {(3, 2)}}    # (author's class, class now), pieces of >= 100 voxels
SKIP = {("DUB_27", 1326)}                                                                                      # the ball around one click
def corner(f, back):
    """DUB_13: the dark tissue the author drew as Rot, followed along the log to where it ends (it had been cut flat at z 464 and 506)."""
    d = np.load(f); ct, lab, o, sp = d["ct"].astype(np.float32), d["lab"], d["org"], d["sp"]; t = tissue(ct, (1.5, 1.5, 3)); seed = np.zeros(lab.shape, bool); seed[tuple((back - o).T)] = True
    X, Y, Z = np.ogrid[tuple(slice(a, a + n) for a, n in zip(o, lab.shape))]; box = (X >= 374) & (X < 402) & (Y >= 66) & (Y < 104) & ((Z < 464) | (Z > 506))
    q, _ = ndi.label(seed | (box & (t < -350) & (ct > -750) & np.isin(lab, (0, 1, 4))), ndi.generate_binary_structure(3, 1)); k = np.unique(q[seed]); m = np.isin(q, k[k > 0]) & ~seed
    m = ndi.binary_opening(m | seed, np.ones((3, 3, 1))) & ~seed & np.isin(lab, (0, 1, 4)); return np.argwhere(m) + o, lab[m]
def pocket(f, back):
    """DUB_35: the grey pocket in the knot, one body of decay at z 600-775 (the rule tapers off over the last 40 slices): Knot in it that is nearer to the restored Rot than to the knot is Rot too."""
    d = np.load(f); ct, lab, o = d["ct"].astype(np.float32), d["lab"], d["org"]; t = tissue(ct, (1.5, 1.5, 2)); seed = np.zeros(lab.shape, bool); seed[tuple((back - o).T)] = True
    far = ndi.distance_transform_edt(~(seed | (lab == 3))) > 12; cut = (np.median(t[seed]) + np.median(t[(lab == 2) & far])) / 2; Z = np.arange(lab.shape[2])[None, None] + o[2]
    m = ndi.binary_opening((t < cut - 3.0 * np.clip(Z - 735, 0, None)) & np.isin(lab, (2, 3)) & (Z >= 600) & (Z < 775), np.ones((4, 4, 3))) | seed | (lab == 3); q, _ = ndi.label(m); m = (q == np.bincount(q[seed]).argmax()) & (lab == 2) & ~seed
    for k in range(lab.shape[2]):                                                        # not beyond the pocket's sharp outer wall (small y): the halo of the crack that leads to it
        b = ndi.binary_opening(seed[:, :, k] | (lab[:, :, k] == 3), np.ones((7, 7))); row = np.nonzero(b.any(1))[0]
        if len(row): x = np.arange(b.shape[0]); w = b.argmax(1)[row[abs(x[:, None] - row[None]).argmin(1)]]; m[:, :, k] &= np.arange(b.shape[1])[None] >= w[:, None]
        else: m[:, :, k] = False
    print("  cut", round(float(cut)), "restored", round(float(np.median(t[seed]))), "knot", round(float(np.median(t[(lab == 2) & far])))); return np.argwhere(m) + o, lab[m]
if __name__ == "__main__":
    pins, crop, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); E = {}
    for e in json.loads((ROOT / "configs/edits.json").read_text())["edits"]:
        if e["id"].startswith(("c12-", "c13-")) and e["op"] == "voxels" and e["case"] in BACK: E.setdefault(e["case"], []).append(ROOT / "configs" / e["file"])
    for case, fs in E.items():
        p, was, to = chain(fs); r = []
        for k, i, n in pieces(p, was, to, np.unique(np.load(pins / f"{case}.npz")["p"], axis=0)):
            i = i[[(k, b) in BACK[case] for b in to[i]]]
            if len(i) >= 100 and (case, p[i, 2].min()) not in SKIP: r.append(i); print(case, k, "voxels", len(i), "points", n, "z", p[i, 2].min(), p[i, 2].max())
        if case == "DUB_28":                                                             # the same rule on the same cracks: all of its pieces, not only the ones with a point
            d = np.load(ROOT / "configs/edits/DUB_28_r12_pinholes.npz"); a = set(zip(*(d[c].tolist() for c in "xyz"))); r.append(np.array([j for j in np.nonzero((was == 5) & (to == 6))[0] if tuple(p[j]) in a], int))
        r = np.unique(np.concatenate(r)); v, a, b = p[r], was[r], to[r]
        if case in ("DUB_13", "DUB_35"):
            w, l = (corner if case == "DUB_13" else pocket)(crop / {"DUB_13": "d13.npz", "DUB_35": "d35.npz"}[case], v); v, a, b = np.concatenate([v, w]), np.concatenate([a, np.full(len(w), 3, np.uint8)]), np.concatenate([b, l]); print("  followed along the log:", len(w), "z", w[:, 2].min(), w[:, 2].max())
        np.savez_compressed(out / f"{case}.npz", x=v[:, 0].astype(np.uint16), y=v[:, 1].astype(np.uint16), z=v[:, 2].astype(np.uint16), to=a, was=b); print(case, "total", len(v))
