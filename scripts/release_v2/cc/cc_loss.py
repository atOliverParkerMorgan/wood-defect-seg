"""Instance-wise Dice + CE for one class (CC-DiceCE, Bouteille et al. 2025, arXiv 2511.17146), beside the global loss.

Each connected component of the class in the patch owns the voxels nearer to it than to any other component; Dice (no
smoothing) and binary CE are taken per region and averaged over the components, so a 20 mm3 gallery counts as much as a
2 cm3 one. Choices the paper leaves open: components under MIN_VOX voxels are left to the global loss; regions are found
on the patch, on a pooled grid; patches without the class add nothing; only the full-resolution output is used."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

MIN_VOX = 20                          # smallest component, in voxels
S26 = np.ones((3, 3, 3), bool)


def regions(mask):
    """mask (X, Y, Z) bool tensor -> region id 0..n-1 of every voxel (same device) and n; 0 when no component counts.
    Components are found on the 2x pooled mask (pieces one voxel apart are one), distances on the 4x pooled one."""
    m = mask[None, None].float(); half = F.max_pool3d(m, 2, ceil_mode=True)[0, 0]
    cl, n = ndi.label(half.cpu().numpy() > 0, S26)
    if n == 0:
        return None, 0
    up = lambda v, k: v.repeat_interleave(k, 0).repeat_interleave(k, 1).repeat_interleave(k, 2)
    lab = torch.from_numpy(cl.astype(np.int64)).to(mask.device); full = up(lab, 2)[:mask.shape[0], :mask.shape[1], :mask.shape[2]]
    size = torch.bincount(full[mask], minlength=n + 1); size[0] = 0; keep = size >= MIN_VOX; k = int(keep.sum())
    if k == 0:
        return None, 0
    lut = torch.where(keep, keep.long().cumsum(0), 0); full, lab = lut[full], lut[lab]
    if k == 1:
        return torch.zeros_like(full), 1
    q = F.max_pool3d(lab[None, None].float(), 2, ceil_mode=True)[0, 0].long().cpu().numpy()
    idx = ndi.distance_transform_edt(q == 0, return_distances=False, return_indices=True)
    near = up(torch.from_numpy(q[tuple(idx)]).to(mask.device), 4)[:mask.shape[0], :mask.shape[1], :mask.shape[2]]
    return torch.where(full > 0, full, near) - 1, k


def cc_dice_ce(logits, target, cls):
    """logits (B, C, X, Y, Z), target (B, 1, X, Y, Z). Mean over samples that hold the class; 0 when none does."""
    out = []
    lp = torch.log_softmax(logits.float(), 1)
    for b in range(logits.shape[0]):
        t = target[b, 0] == cls
        if not bool(t.any()):
            continue
        reg, n = regions(t)
        if n == 0:
            continue
        r = reg.flatten()
        lq = lp[b, cls].flatten(); p = lq.exp(); tf = t.flatten().float()
        s = lambda v: torch.zeros(n, device=v.device, dtype=torch.float32).index_add_(0, r, v)
        dice = 2 * s(p * tf) / (s(p) + s(tf))
        ce = s(-(tf * lq + (1 - tf) * torch.log1p(-p.clamp(max=1 - 1e-6)))) / s(torch.ones_like(p))
        out.append((ce - dice).mean())
    return torch.stack(out).mean() if out else torch.zeros((), device=logits.device)     # not logits.sum() * 0: float16 overflows
