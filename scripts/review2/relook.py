"""Round 5: recompute the "where to look" list (render.disagreement_blobs) of rendered log cases in place.
python scripts/review2/relook.py PAGE_DIR CASE   (cwd: the data repo)"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("render", Path(__file__).with_name("render.py"))
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)
page, case = Path(sys.argv[1]), sys.argv[2]
js = page / "cases" / f"{case}.js"
t = js.read_text()
head, doc = t[: t.index(",") + 1], json.loads(t[t.index(",") + 1: t.rindex(")")])
d = Path("data/annotation/cases") / case
agree, _ = render.load(d / "agreement.nii.gz", np.uint8)
new, zo = render.load(d / "final" / f"{case}.nii.gz", np.uint8)
doc["look"] = render.disagreement_blobs(agree, new, zo, 2)
js.write_text(f"{head} {json.dumps(doc)});\n")
print(case, [(b["mm3"], b["classes"]) for b in doc["look"][:3]], flush=True)
