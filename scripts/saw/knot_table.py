"""Knot table v2 (kinds from the spot check: edge, speck, trace + shoot, knot + steep; side-by-side fragments joined)
for the generic job runner: python knot_table.py OUT_DIR CASE... (the pith from PITH_DIR, default ~/val/pith2)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "value"))
from knot_instances import one  # noqa: E402

if __name__ == "__main__":
    out = Path(sys.argv[1])
    pdir = Path(os.environ.get("PITH_DIR", str(Path.home() / "val" / "pith2")))
    for c in sys.argv[2:]:
        one(c, out, pdir)
