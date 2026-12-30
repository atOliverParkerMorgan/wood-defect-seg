"""PretrainedTrainer_300ep + the instance-wise term for Insect (class 6), weight 1. Same command line as
nnUNetv2_train_pretrained with -tr PretrainedTrainer_300ep_CCInsect; the installed nnU-Net is not changed."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
from torch import nn
from cc_loss import cc_dice_ce
from nnunetv2.training.nnUNetTrainer.pretraining import pretrainedTrainer as pt

INSECT = 6


class WithCC(nn.Module):
    def __init__(self, base):
        super().__init__(); self.base = base

    def forward(self, out, tgt):
        l = self.base(out, tgt)
        o, t = (out[0], tgt[0]) if isinstance(out, (list, tuple)) else (out, tgt)
        with torch.autocast(o.device.type, enabled=False):
            return l + cc_dice_ce(o, t, INSECT) if torch.is_grad_enabled() else l      # validation loss stays comparable


class PretrainedTrainer_300ep_CCInsect(pt.PretrainedTrainer_300ep):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):   # nnU-Net reads these names
        super().__init__(plans, configuration, fold, dataset_json, device)
        if os.environ.get("CC_SMOKE"):
            self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 2, 25, 4

    def _build_loss(self):
        return WithCC(super()._build_loss())


pt.PretrainedTrainer_300ep_CCInsect = PretrainedTrainer_300ep_CCInsect
PretrainedTrainer_300ep_CCInsect.__module__ = pt.__name__
if __name__ == "__main__":
    import importlib.metadata as im
    ep = next(e for e in im.entry_points(group="console_scripts") if e.name == "nnUNetv2_train_pretrained")
    main = ep.load(); mod = sys.modules[main.__module__]; print("entry", ep.value)
    for m in list(sys.modules.values()):                              # every module that looks trainers up by name
        f = getattr(m, "recursive_find_python_class", None)
        if f is not None and getattr(m, "__name__", "").startswith("nnunetv2") and not getattr(f, "_cc", False):
            def g(folder, name, *a, _f=f, **k):
                return PretrainedTrainer_300ep_CCInsect if name == "PretrainedTrainer_300ep_CCInsect" else _f(folder, name, *a, **k)
            g._cc = True; m.recursive_find_python_class = g
    sys.argv[0] = "nnUNetv2_train_pretrained"; main()
