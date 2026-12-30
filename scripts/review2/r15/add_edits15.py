"""Round 15: register one voxel edit a log in configs/edits.json. python add_edits15.py ALL_DIR   (ALL_DIR/<log>.npz from chain15.sh)
Entry c15-<log>-review, file edits/<log>_r15_review.npz; the same id is replaced. Uses the text handling of round 13's script."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r13")); import add_edits13 as A
ASKED = ('Author, 2026-12-24: "make a final large review ... of the data set ... make sure that the CT scans are consistent in short windows '
         'and long term also makes sense, and fix all issues really with it"')
WHY = ("Round 15, final review of all logs ({n} voxels: {by}). Steps, each by a rule with the author's points kept: beetle galleries across the grain that "
       "were still Crack -> Insect (gal15.py); gaps in the bark and blocks of bark in the wood that last a short way along the log, and crumbs of bark on bare "
       "wood (slab15.py); crack mouths of a few slices at the surface, air labelled Wood in the bark, flat ends of big knots (fix15.py); single places "
       "(hand15.py: DUB_21's bark at z 202-238; DUB_8's misregistered slices 695-722 -> Ignore; bare faces under false bark on DUB_13, DUB_16, DUB_23 and DUB_30; a gap in the bark of DUB_34; a beetle "
       "chamber on DUB_23); the author's bark line back where rounds 12-14 had lost it, fading over 45 slices (taper15.py); the bright stripe on DUB_2/29/35/39 that was "
       "still Bark -> Wood (stripe15.py); bark missing for up to 24 slices between bark at the same place, and flakes of bark that were Background for a few slices, and short blocks of bark in the wood that are as grey as the wood (fill15.py); the frame-to-frame smoothing of round 12 last. "
       "See scripts/review2/r15/README.md.")
src = Path(A.__file__).read_text().replace("_r13_", "_r15_").replace("c13-", "c15-"); assert "c15-{case}" in src and "_r15_{kind}" in src
ns = {"__name__": "add15", "__file__": A.__file__}; exec(compile(src, "add_edits15", "exec"), ns); ns["ASKED"] = ASKED
if __name__ == "__main__": ns["main"]("review", WHY, [Path(sys.argv[1])])
