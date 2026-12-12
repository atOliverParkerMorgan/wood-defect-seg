# Slicer edit mode: the author relabels bad labels by hand (2026-12-12)

## Intent

The author asked for "a command to open 3D Slicer in edit mode to easily relabel bad labelling", as intuitive and
effective as possible. Until now the labels were fixed through review-page pins that rules read approximately, or
Claude's exact edits in `configs/edits.json`; there was no way for the author to paint the fix directly on the CT and
have it last.

Goals: one command; fixing the usual errors in a few clicks (a piece of the wrong class, a boundary in the wrong
place, a missed crack or hole); nothing lost (undo, autosave, save on leaving); the fix survives every rebuild.
Non-goals: a general segmentation tool; editing the gold parts; 3D surfaces of the edited labels. Anti-goals:
writing into the release's files (checksummed, shared); edits that a later rule silently undoes; a session that
loses work when Slicer is closed or killed.

## Approaches considered

1. **Exact voxel overrides, applied last by the build (chosen).** Slicer's Segment Editor on the release labels;
   a save stores the voxels that differ from the release (x, y, z, class, previous class) per log; the build applies
   them after every rule and the pins. Exact, small (a few MB), reproducible, and it keeps through rebuilds.
2. Save the whole edited labelmap (the old `push-corrected` route). Simple, but a rebuild drops it, 0.4 GB per log,
   and the edit can no longer be told apart from the rules' output.
3. Turn Slicer strokes into pins for the rules to read. Consistent with the review page, but pins are read
   approximately and re-read by every new rule (rounds 4-10 show how often that changes them); a hand paint is meant
   exactly.

## Design (as built)

- `scripts/slicer_edit.sh <log>`: fetches the CT if missing, opens the release browser (`slicer_all.sh`, `EDIT=1`)
  on the log in edit mode; the panel's "✎ Edit labels" does the same for the selected log.
- Edit mode: three large slice views, no 3D (the surfaces are the release's); every class a segment with its class id
  as label value, plus "Background (air)" (label 8, stored as 0); overwrite-all, so painting a class replaces any
  other.
- Class palette with keys 0-6; tools Paint (P), Draw (D), Level tracing (L) and a new "Relabel piece" effect (C: the
  clicked connected piece takes the class, with a size limit); Esc for none. "Change only" (any, the log, the air,
  one class) and "Grey" (darker than the wood / like it / brighter, from the log's healthy-wood median and IQR, or a
  custom range) map to the Segment Editor's editable area and intensity mask.
- Undo/redo (4 steps, memory), Ctrl+S, autosave every 3 minutes, save on log switch, Done editing and window close;
  Space held hides the labels. Slicer's Ctrl+S/Z/Y/W are taken over while editing.
- Store: `data/annotation/slicer_edits/<log>.npz` + readable `.json` (`wood_seg.annotation.slicer_edits`): changed
  voxels only; a voxel painted back to its release class is dropped; the partial scan (label 7) is never changed.
  The editor opens the release with the store applied; the browser shows saved edits too.
- Build: `cli._background_step` applies the store last; `annotation_sync.sh push-slicer-edits` sends it.
- "Your edits on this log": regions of edited voxels (4 mm grouping), jump and revert.

## Left to whoever runs the next release

Push the edits, rebuild the edited logs, and check `background.json` "slicer_edits" and the release README (the
author's edits are a new input of the labels, worth a line in the README's provenance).
