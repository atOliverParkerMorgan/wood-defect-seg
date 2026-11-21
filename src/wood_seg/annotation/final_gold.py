"""The final gold labels of the 21 annotated parts, and the zero-labour score of the whole pipeline against them.

Final gold (`annotate final-gold`), per part, written to data/raw/labels_final/ (data/raw/labels and gold v2 stay as
they are):
  gold v2 (CVAT + bark layer + the rot Q5 fix on dub_37)
  -> CVAT's knot stubs through the bark back to Knot (`knot-gold`'s rule)
  -> the crack redraw (data/annotation/gold_crack/<part>/crack/codes.nii.gz, computed on gold v2)
  -> background and healthy wood (`annotation.background`; split-off pieces get CVAT's labels back)

Zero-labour score (`annotate final-score`): each part's held-out prediction run through the same steps as a log's
final labels, without any human decision, scored per class against the final gold, next to the plain
component-decision labels of 2026-10-01 scored against CVAT and against the final gold.
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from wood_seg.evaluation.metrics import dice_from_counts as _dice

LABELS = Path("data/raw/labels")
IMAGES = Path("data/raw/images")
GOLD_V2 = Path("data/raw/labels_bark_v2")
FINAL = Path("data/raw/labels_final")
GOLD_BARK = Path("data/annotation/gold_bark")
GOLD_CRACK = Path("data/annotation/gold_crack")
GOLD_ROT = Path("data/annotation/gold_rot")
OUT = Path("data/annotation/final_gold")


def parts(gold_v2: Path = GOLD_V2) -> List[str]:
    return sorted(p.name[: -len(".nii.gz")] for p in Path(gold_v2).glob("*.nii.gz"))


def _counts(labels: np.ndarray) -> Dict[str, int]:
    return {str(c): int(n) for c, n in enumerate(np.bincount(labels.ravel(), minlength=8)) if n}


def build_part(case: str, images: Path = IMAGES, labels: Path = LABELS, gold_v2: Path = GOLD_V2,
               gold_bark: Path = GOLD_BARK, gold_crack: Path = GOLD_CRACK, out: Path = FINAL,
               report: Path = OUT, spare_hand_insect: bool = False) -> dict:
    """One part's final gold label file, and what each step changed (voxels). *spare_hand_insect* (gold v10, the author's
    choice of 2026-11-21): the voxels the hand annotators labelled Insect keep that class in the insect/crack "one
    object" step (as the author's own insect keeps do on the logs); without it 70 % of dub_37's hand insect became
    Crack."""
    from wood_seg.annotation import background, knot, volumes
    from wood_seg.annotation.bark import refine
    from wood_seg.annotation.bark.layer import BARK
    from wood_seg.annotation.crack.rules import apply_codes

    v2 = volumes.load(Path(gold_v2) / f"{case}.nii.gz", np.uint8)
    raw = volumes.load(Path(labels) / f"{case}.nii.gz", np.uint8).data
    ctv = volumes.load(Path(images) / f"{case}_0000.nii.gz")
    layer = volumes.load(Path(gold_bark) / case / "bark" / "layer.nii.gz", np.uint8).data
    zooms = ctv.zooms
    axis = volumes.infer_log_axis(ctv.data.shape, zooms)
    if not (v2.data.shape == raw.shape == ctv.data.shape == layer.shape):
        raise ValueError(f"{case}: shapes differ: v2 {v2.data.shape}, CVAT {raw.shape}, CT {ctv.data.shape}, "
                         f"layer {layer.shape}")
    lab = v2.data.copy()
    doc = {"case": case, "v2": _counts(lab)}
    ref_p = refine.layer_path(Path(gold_bark) / case / "bark")
    if ref_p.name != "layer.nii.gz":
        # gold v2 has the approved layer applied: where the refined layer gives bark back to the wood, the voxels take
        # CVAT's label again (CVAT's bark there becomes Healthy wood); where it adds bark, wood and knot become Bark
        # (insect, crack and rot keep their labels in the layer, as in `apply_layer`)
        ref = volumes.load(ref_p, np.uint8).data
        back = (layer == BARK) & (ref != BARK) & (lab == volumes.LABEL_BARK)
        lab[back] = np.where(np.isin(raw[back], (0, volumes.LABEL_BARK)), volumes.LABEL_WOOD, raw[back])
        add = (layer != BARK) & (ref == BARK) & np.isin(lab, (volumes.LABEL_WOOD, knot.KNOT))
        lab[add] = volumes.LABEL_BARK
        doc["bark_refine_to_tissue"], doc["bark_refine_to_bark"] = int(back.sum()), int(add.sum())
        layer = ref
        del ref, back, add

    _, stub, _ = knot.near_bark(raw, layer, axis, zooms)
    patch = stub & (raw == knot.KNOT) & (layer == BARK) & (lab == volumes.LABEL_BARK)
    lab[patch] = knot.KNOT
    doc["knot_stubs_to_knot"] = int(patch.sum())

    code = volumes.load(Path(gold_crack) / case / "crack" / "codes.nii.gz", np.uint8).data
    if code.shape != lab.shape:
        raise ValueError(f"{case}: crack codes {code.shape} do not match {lab.shape}")
    before = lab
    lab = apply_codes(lab, code)
    doc["crack_changed"] = int((lab != before).sum())
    gap = code == 1                                    # the redrawn crack (rules.CODE_CRACK), for the reconcile step
    del before, code

    spare = (raw == 6) if spare_hand_insect else None
    lab, doc["background"] = background.apply(lab, ctv.data, axis, zooms, before=raw, layer=layer, gap=gap,
                                              spare_insect=spare)
    if spare is not None:
        doc["hand_insect_vox"] = int(spare.sum())
        doc["hand_insect_kept"] = int((spare & (lab == 6)).sum())
    del gap, spare
    doc["final"] = _counts(lab)
    doc["changed_vs_v2"] = int((lab != v2.data).sum())
    doc["insect_same_as_v2"] = bool(((lab == 6) == (v2.data == 6)).all())
    volumes.save_labels(Path(out) / f"{case}.nii.gz", lab, v2.affine)
    Path(report).mkdir(parents=True, exist_ok=True)
    (Path(report) / f"{case}.build.json").write_text(json.dumps(doc, indent=1))
    return doc


def _rot_copy(rot_dir: Path) -> Path:
    """A scratch copy of a part's rot folder: step 1b writes rot/status.json, which must not touch the shared one."""
    tmp = Path(tempfile.mkdtemp(prefix="final_score_"))
    shutil.copytree(rot_dir, tmp / "rot", ignore=shutil.ignore_patterns("img", "history"))
    return tmp


def zero_labour(case: str, images: Path = IMAGES, gold_bark: Path = GOLD_BARK, gold_rot: Path = GOLD_ROT,
                gold_dir: Path = Path("data/annotation/gold_benchmark"),
                filter_dir: Path = Path("data/annotation/filter")) -> dict:
    """The part's held-out prediction through every step of a log's final labels, no human decision:
    returns {"old": component decisions only (2026-10-01), "new": all steps}, plus the step counts."""
    from wood_seg import config
    from wood_seg.annotation import apply as apply_mod
    from wood_seg.annotation import background, classifier, consensus, knot, tasks, volumes
    from wood_seg.annotation.bark.layer import apply_layer
    from wood_seg.annotation.cli import PAIR, _held_out_prediction
    from wood_seg.annotation.crack.rules import apply_codes, crack_case
    from wood_seg.postprocessing.rules import postprocess

    bundle = classifier.load(Path(filter_dir) / "filter.joblib")
    oof = json.loads((Path(filter_dir) / "oof.json").read_text())
    records = [r for r in json.loads((Path(gold_dir) / "components.json").read_text()) if r["case"] == case]
    voters = [postprocess(volumes.load(_held_out_prediction(s, case), np.uint8).data)[0] for s in PAIR]
    cons, _ = consensus.majority_vote(voters, config.NUM_CLASSES)
    probs = {r["id"]: oof[r["id"]] for r in records if r["id"] in oof}
    _, defaults, _ = tasks.select(records, probs, lo=bundle["lo"], hi=bundle["hi"], min_vol_mm3=bundle["min_vol_mm3"],
                                  policy=bundle.get("use_filter"), audit_rate=0.0, audit_min=1)
    old, prov = apply_mod.build(voters, cons, records, defaults)
    del cons
    steps = {}
    lab = old
    rot_dir = Path(gold_rot) / case / "rot"
    if (rot_dir / "objects.json").exists():
        from wood_seg.annotation.rot.pipeline import apply_case_levels

        tmp = _rot_copy(rot_dir)
        try:
            lab, _ = apply_case_levels(tmp, case, lab, voters, {}, prov, docs=[])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        steps["rot_changed"] = int((lab != old).sum())
    del voters
    ctv = volumes.load(Path(images) / f"{case}_0000.nii.gz")
    zooms = ctv.zooms
    axis = volumes.infer_log_axis(ctv.data.shape, zooms)
    from wood_seg.annotation.bark.refine import layer_path

    layer = volumes.load(layer_path(Path(gold_bark) / case / "bark"), np.uint8).data
    # on the logs the crack redraw starts from the final labels, which already had the bark layer
    code, _ = crack_case(ctv.data, apply_layer(lab, layer, case), layer, zooms, axis)
    before = lab
    lab = apply_codes(lab, code)
    steps["crack_changed"] = int((lab != before).sum())
    gap = code == 1
    del code, before
    lab, keep, steps["knot"] = knot.near_bark(lab, layer, axis, zooms)
    before = lab
    lab = apply_layer(lab, layer, case, keep=keep)
    lab, steps["background"] = background.apply(lab, ctv.data, axis, zooms, before=before, layer=layer, gap=gap)
    return {"old": old, "new": lab, "steps": steps, "zooms": zooms, "axis": axis}


def score_part(case: str, final: Path = FINAL, labels: Path = LABELS, out: Path = OUT, **kw) -> dict:
    from wood_seg import config
    from wood_seg.annotation import components, volumes

    t0 = time.time()
    z = zero_labour(case, **kw)
    ref_final = volumes.load(Path(final) / f"{case}.nii.gz", np.uint8).data
    ref_cvat = volumes.load(Path(labels) / f"{case}.nii.gz", np.uint8).data
    n = config.NUM_CLASSES
    doc = {"case": case, "steps": z["steps"],
           "old_vs_cvat": components.per_class_counts(z["old"], ref_cvat, n),
           "old_vs_final": components.per_class_counts(z["old"], ref_final, n),
           "new_vs_final": components.per_class_counts(z["new"], ref_final, n),
           "new_vs_cvat": components.per_class_counts(z["new"], ref_cvat, n)}
    try:
        from wood_seg.annotation.crack import metrics

        doc["crack_new_vs_final"] = metrics.scores(z["new"] == 5, ref_final == 5, z["zooms"], z["axis"])
        doc["crack_old_vs_final"] = metrics.scores(z["old"] == 5, ref_final == 5, z["zooms"], z["axis"])
    except Exception as e:  # noqa: BLE001 - the extra crack metrics must not lose the Dice
        doc["crack_metrics_error"] = repr(e)
    doc["seconds"] = round(time.time() - t0, 1)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{case}.score.json").write_text(json.dumps(doc, indent=1))
    return doc


VARIANTS = ("old_vs_cvat", "old_vs_final", "new_vs_final", "new_vs_cvat")


def summary(out: Path = OUT) -> dict:
    """Per log (parts pooled) and mean over logs, per class and variant, like the gold benchmark."""
    from wood_seg import config
    from wood_seg.annotation.cli import _log_of

    docs = [json.loads(p.read_text()) for p in sorted(Path(out).glob("*.score.json"))]
    logs = sorted({_log_of(d["case"]) for d in docs})
    names = list(config.CLASS_NAMES)
    table: Dict[str, dict] = {}
    for v in VARIANTS:
        per_log, present, absent_fp = {}, {}, {}
        for lg in logs:
            tot = {c: [0, 0, 0] for c in range(len(names))}
            for d in docs:
                if _log_of(d["case"]) == lg:
                    for c, cnt in d[v].items():
                        if int(c) < len(names):
                            tot[int(c)] = [a + b for a, b in zip(tot[int(c)], cnt)]
            per_log[lg] = {names[c]: _dice(*tot[c]) for c in range(len(names))}
            present[lg] = {names[c]: tot[c][0] + tot[c][2] > 0 for c in range(len(names))}
            absent_fp[lg] = {names[c]: tot[c][1] for c in range(len(names)) if tot[c][0] + tot[c][2] == 0}
        mean, mean_present = {}, {}
        for nm in names:
            vals = [per_log[lg][nm] for lg in logs if math.isfinite(per_log[lg][nm])]
            mean[nm] = sum(vals) / len(vals) if vals else math.nan
            vals = [per_log[lg][nm] for lg in logs if math.isfinite(per_log[lg][nm]) and present[lg][nm]]
            mean_present[nm] = sum(vals) / len(vals) if vals else math.nan
        defects = [mean[nm] for nm in names[1:] if math.isfinite(mean[nm])]
        defects_p = [mean_present[nm] for nm in names[1:] if math.isfinite(mean_present[nm])]
        # mean_present: over the logs whose reference has the class (dub_11 and dub_5 were annotated without insect
        # damage, so any insect predicted there scores 0 in `mean`); absent_fp_vox: what was predicted there
        table[v] = {"per_log": per_log, "mean": mean,
                    "mean_of_classes_1_6": sum(defects) / len(defects) if defects else math.nan,
                    "present": present, "mean_present": mean_present,
                    "mean_of_classes_1_6_present": sum(defects_p) / len(defects_p) if defects_p else math.nan,
                    "absent_fp_vox": absent_fp}
    crack = {}
    for key in ("crack_old_vs_final", "crack_new_vs_final"):
        rows = [d[key] for d in docs if key in d]
        if rows:
            from wood_seg.annotation.crack import metrics

            crack[key] = {lg: metrics.summarize([d[key] for d in docs if key in d and _log_of(d["case"]) == lg])
                          for lg in logs}
            vals = {m: [v[m] for v in crack[key].values() if math.isfinite(v[m])] for m in ("dice", "nsd1", "cldice")}
            crack[key]["mean_over_logs"] = {m: sum(x) / len(x) if x else math.nan for m, x in vals.items()}
    return {"logs": logs, "parts": [d["case"] for d in docs], "table": table, "crack_metrics": crack}


def register(app) -> None:
    import typer

    @app.command("final-gold")
    def final_gold(
        index: Optional[int] = typer.Option(None, help="Only the part at this position, e.g. $SLURM_ARRAY_TASK_ID."),
        only: Optional[str] = typer.Option(None, help="Only this part."),
        out: Path = typer.Option(FINAL, help="Where the final gold labels go."),
        report: Path = typer.Option(OUT, help="Where the per-part step records go."),
        gold_crack: Path = typer.Option(GOLD_CRACK, help="The parts' crack codes (<part>/crack/codes.nii.gz)."),
        gold_bark: Path = typer.Option(GOLD_BARK, help="The parts' bark layers (<part>/bark/layer[_refined].nii.gz)."),
        spare_hand_insect: bool = typer.Option(False, help="Gold v10: the hand annotators' insect keeps its class in the "
                                                          "insect/crack one-object step."),
    ) -> None:
        """The final gold of the annotated parts: gold v2 + knot stubs + crack redraw + background/wood."""
        names = parts()
        names = [only] if only else ([names[index]] if index is not None else names)
        for case in names:
            doc = build_part(case, out=out, report=report, gold_crack=gold_crack, gold_bark=gold_bark,
                             spare_hand_insect=spare_hand_insect)
            typer.echo(f"[final-gold] {case}: {doc['changed_vs_v2']} voxels changed from gold v2 "
                       f"(knot stubs {doc['knot_stubs_to_knot']}, crack {doc['crack_changed']}, "
                       f"background/wood {doc['background']}); insect unchanged: {doc['insect_same_as_v2']}")

    @app.command("final-score")
    def final_score(
        index: Optional[int] = typer.Option(None, help="Only the part at this position."),
        only: Optional[str] = typer.Option(None, help="Only this part."),
        final: Path = typer.Option(FINAL, help="The final gold labels to score against."),
        out: Path = typer.Option(OUT, help="Where the per-part scores go."),
    ) -> None:
        """Zero-labour labels of the annotated parts (held-out folds, every step) against the final gold."""
        names = parts()
        names = [only] if only else ([names[index]] if index is not None else names)
        for case in names:
            doc = score_part(case, final=final, out=out)
            typer.echo(f"[final-score] {case}: {doc['seconds']} s, steps {doc['steps']}")

    @app.command("final-score-report")
    def final_score_report(out: Path = typer.Option(OUT)) -> None:
        """Mean over logs per class: the 2026-10-01 labels vs CVAT and vs the final gold, and the full pipeline."""
        from wood_seg import config

        s = summary(out)
        (Path(out) / "summary.json").write_text(json.dumps(s, indent=1, default=lambda x: None))
        names = list(config.CLASS_NAMES)[1:]
        typer.echo("variant".ljust(14) + "".join(nm[:9].rjust(11) for nm in names) + "   mean 1-6")
        for v in VARIANTS:
            m = s["table"][v]["mean"]
            typer.echo(v.ljust(14) + "".join(f"{m[nm]:11.3f}" for nm in names)
                       + f"   {s['table'][v]['mean_of_classes_1_6']:.3f}")
        for key, per in s["crack_metrics"].items():
            typer.echo(f"{key}: " + json.dumps({k: round(x, 3) for k, x in per["mean_over_logs"].items()}))
