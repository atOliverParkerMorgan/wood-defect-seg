"""python t_fill15.py"""
import numpy as np
from fill15 import fill
def log(bark=-300, wood=-450, air=-1000):
    lab = np.zeros((60, 40, 120), np.uint8); lab[10:, :, :] = 1; lab[10:20] = 4; ct = np.where(lab == 0, air, np.where(lab == 4, bark, wood)).astype(np.int16); return lab, ct + np.random.default_rng(0).integers(-30, 30, lab.shape).astype(np.int16)
P0 = np.zeros((0, 4), int); g = np.s_[10:20, 10:30, 50:65]
lab, ct = log(); a = lab.copy(); a[g] = 1; assert (fill(a, ct, P0)[0] == lab).all()                                       # hole closed
lab, ct = log(); a = lab.copy(); a[10:20, 10:30, 40:80] = 1; assert (fill(a, ct, P0)[0] == a).all()                        # 40 slices: left
lab, ct = log(); a = lab.copy(); a[g] = 1; c = ct.copy(); c[g] = -450; assert (fill(a, c, P0)[0] == a).all()               # the CT says wood: left
lab, ct = log(-300, -310); a = lab.copy(); a[g] = 1; assert (fill(a, ct, P0)[0] == lab).all()                              # no contrast: closed
b = a.copy(); b[22:30, 15:25, 45:70] = 2; assert (fill(b, ct, P0)[0] == b).all() or (fill(b, ct, P0)[0][g] == 1).all()     # knot under it: left
lab, ct = log(); a = lab.copy(); a[20:28, 10:30, 50:65] = 4; assert (fill(a, ct, P0)[0] == lab).all()                      # block of bark in wood, wood grey: removed
lab, ct = log(-300, -310); a = lab.copy(); a[20:28, 10:30, 50:65] = 4; assert (fill(a, ct, P0)[0] == a).all()              # no contrast: left
lab, ct = log(); a = lab.copy(); a[g] = 1; n = fill(a, ct, np.array([[15, 20, 57, 1]]))[0]; assert n[15, 20, 57] == 1 and n[15, 28, 51] == 4   # the author's point holds
lab, ct = log(); a = lab.copy(); a[20:28, 10:30, 50:65] = 4; a[24:26, 10:12, 90:94] = 4; a[20:28, 10:30, 65:66] = 1; a[24:26, 14:16, 66:69] = 4; n = fill(a, ct, P0)[0]; assert (n[20:28, 10:30, 50:65] == 1).all() and (n[24:26, 10:12, 90:94] == 4).all()   # a far crumb is not this rule's business
lab, ct = log(); a = lab.copy(); a[g] = 0; assert (fill(a, ct, P0)[0][10:20, 10:30, 50:65] == 4).mean() > .97; c = ct.copy(); c[g] = -900; assert (fill(a, c, P0)[0] == a).all()   # a flake labelled Background; a real hole in the bark stays air
print("ok")
