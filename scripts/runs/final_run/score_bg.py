"""Gold check of the background/healthy-wood step on one annotated part (held-out zero-labour chain).

pred1 = consensus of the two held-out voters (postprocessed) -> component defaults -> gold bark layer
pred2 = background.apply(pred1)
G = gold v2 (data/raw/labels_bark_v2), G2 = background.apply(G)
Writes ~/final_run/score_bg/<part>.json with per-class [tp, fp, fn] for pred1/pred2 vs G and G2.
Run with PYTHONPATH=<final-labels worktree>/src from the data repo.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path.home() / "final_run" / "score_bg"


def main():
    from wood_seg import config
    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation import background, classifier, components, consensus, tasks, volumes
    from wood_seg.annotation.bark.layer import apply_layer
    from wood_seg.annotation.cli import PAIR, _held_out_prediction
    from wood_seg.postprocessing.rules import postprocess

    i = int(sys.argv[1])
    parts = sorted(p.name[:-len(".nii.gz")] for p in Path("data/raw/labels_bark_v2").glob("*.nii.gz"))
    case = parts[i]
    t0 = time.time()
    bundle = classifier.load(Path("data/annotation/filter/filter.joblib"))
    oof = json.loads(Path("data/annotation/filter/oof.json").read_text())
    records = [r for r in json.loads(Path("data/annotation/gold_benchmark/components.json").read_text())
               if r["case"] == case]
    voters = [postprocess(volumes.load(_held_out_prediction(s, case), np.uint8).data)[0] for s in PAIR]
    cons, _ = consensus.majority_vote(voters, config.NUM_CLASSES)
    probs = {r["id"]: oof[r["id"]] for r in records if r["id"] in oof}
    _, defaults, _ = tasks.select(records, probs, lo=bundle["lo"], hi=bundle["hi"], min_vol_mm3=bundle["min_vol_mm3"],
                                  policy=bundle.get("use_filter"), review_classes=None, max_per_class=80,
                                  audit_rate=0.0, audit_min=1)
    pred1, _ = apply_mod.build(voters, cons, records, defaults)
    del voters, cons
    layer = volumes.load(Path(f"data/annotation/gold_bark/{case}/bark/layer.nii.gz"), np.uint8).data
    pred0 = pred1
    pred1 = apply_layer(pred1, layer, case)
    ctv = volumes.load(f"data/raw/images/{case}_0000.nii.gz")
    axis = volumes.infer_log_axis(ctv.data.shape, ctv.zooms)
    thr = None
    pred2, st_pred = background.apply(pred1, ctv.data, axis, ctv.zooms, before=pred0, layer=layer)
    del pred0
    G = volumes.load(f"data/raw/labels_bark_v2/{case}.nii.gz", np.uint8).data
    cvat = volumes.load(f"data/raw/labels/{case}.nii.gz", np.uint8).data
    G2, st_gold = background.apply(G, ctv.data, axis, ctv.zooms, before=cvat, layer=layer)
    del cvat
    n = config.NUM_CLASSES
    doc = {"case": case, "zooms": list(ctv.zooms), "stats_pred": st_pred, "stats_gold": st_gold,
           "params": background.PARAMS,
           "pred1_G": components.per_class_counts(pred1, G, n), "pred2_G": components.per_class_counts(pred2, G, n),
           "pred1_G2": components.per_class_counts(pred1, G2, n), "pred2_G2": components.per_class_counts(pred2, G2, n),
           "gold_changed_by_class": {str(c): int(((G == c) & (G2 != c)).sum()) for c in range(8)},
           "seconds": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{case}.json").write_text(json.dumps(doc))
    print(case, doc["seconds"], st_pred, st_gold)


if __name__ == "__main__":
    main()
