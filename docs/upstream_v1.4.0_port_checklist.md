# Porting the fork onto upstream BehaveAI v1.4.0

The fork's history (135 commits, from v1.3.0+8 `7b69305`) was rebased onto
upstream `v1.4.0` (`df3095f`, "Orientation and OBB support" + "Kalman tracker and
Linux live update"). The pre-rebase state is tagged `herdwise-pre-v1.4.0`.

## How the rebase was resolved

- Rule: inside a conflict the fork's logic wins; upstream additions that do not
  overlap are kept as they are; an upstream block dropped inside a conflict is
  listed below and was re-ported afterwards in its own commit.
- `-X renormalize -X ignore-space-at-eol`: both sides had converted CRLF to LF
  on their own. `.gitattributes` now pins the endings.
- `3965370` (guard `__main__` for Windows) re-indents half of
  `BehaveAI_classify_track.py`; it was replayed by a script that reproduces the
  original commit byte for byte, rather than by line merging.
- The merge `79b2738` (herdwise/activity-budget) was linearised: its side-branch
  commit was replaced by the merge's net change on its first parent.
- Checks after the rebase: every fork-only file identical to the pre-rebase tag;
  every fork-added line either present or replaced by an equivalent (listed);
  no CR in any `.py`; test suite green.

## Upstream changes and where they ended up

| Upstream v1.4.0 change | Status |
|---|---|
| `box_geometry.py`, `kalman_tracker.py` (new modules) | Kept as is; `box_geometry` gains `merge_source_detections` hooks and `box_*` shape accessors |
| Shared Kalman tracker (ratios of body size) | Used by `tracker_type=kalman` in classify_track and live (the fork's inline copy, which read removed keys, is gone); BoT-SORT stays the default |
| Tracking thresholds as ratios (`match_distance_ratio`, `centroid_merge_ratio`, `[kalman] *_ratio`) | Adopted; legacy pixel keys converted by `behaveai_config.resolve_tracking_ratios` (median annotated body size); GUI shows/saves ratios |
| `merge_source_detections` (static/motion merge) | Used by classify_track (with `record_stream_verdict` as `on_match` hook), live, annotation auto-annotate, and mirrored by `BehaveAI_evaluate_detection` |
| OBB detection in classify_track / live | Kept; detection reads `static_label_classes`/`motion_label_classes` (cross-stream training); oriented tiled inference via `BehaveAI_tiling.obb_tiled_predict` (SAHI library kept for boxes) |
| OBB tracking | BoT-SORT/ByteTrack fed `xywhr` (rotated IoU) |
| OBB crops for secondary / species / age | Masked rotated crop everywhere (classify_track, annotation, inspector, Regenerate recrop) |
| Orientation (head/tail) classifiers, `ORNT_TRAIN_KWARGS` | Trained through the fork's training subprocess (`extra_train_kwargs` -> `train_overrides`), inside the `__main__` guard |
| OBB annotation (3-click head/tail/width) | Kept, on the fork's box-first workflow (pending + selected; Ctrl+click selects); drawn in screen space with the shared renderer's sizing |
| Upstream oriented save (annotation, inspector) | Replaced by one save routine for both shapes (whole-video holdout, pooled crops + `__none__`, species/age, cross-stream rules) |
| Secondary models per primary class | Not adopted: the fork's shared pool with two per-stream classifiers stays |
| `regenerate_crops_for_frame` | Limited to orientation crops (secondary crops are rebuilt by `--recrop` in the pooled layout) |
| Frame-window fix `(base_N - 1) * step + 1` | Applied to `behaveai_frame_cache.py` (the image shown for frame f was f - frame_skip when frame_skip > 0) |
| Settings GUI: box shape, OBB classifier options, ratio fields | Integrated in the fork's tabs (help lines, counters) |
| Two-colour label segments, outward-nudged secondary outline | Both shapes use the fork's shared renderer (`behaveai_render`) |
| Linux launcher / live update | Kept as is |

## Fork tools and oriented boxes

| Tool | Oriented support |
|---|---|
| `BehaveAI_tiling.py` / SAHI | Oriented: whole OBBs kept, cut ones greyed (E-a); inference drops interior-border boxes and merges with oriented NMS (I-b); 1280/0.2 default |
| `BehaveAI_augmentation.py` | Flips transform the 4 corners (convention kept); shear stays refused for both shapes |
| `BehaveAI_evaluate_detection.py` | Matched on polygon IoU; envelope IoU, angle and length errors reported alongside |
| `BehaveAI_evaluate_tracking.py` | `--oriented`: corner GT, rotated-IoU similarity in TrackEval |
| `BehaveAI_mine_frames.py`, `BehaveAI_bootstrap_species.py` | Oriented labels read as envelopes |
| `behaveai_drone/horizon_geometry.py` | Uses the true head-tail `length` column for the ground-plane fit |
| Stitching, drone correction, metric geometry, activity budget, complex features | Read the tracking CSV by column name; oriented columns (`angle_deg`, `width`, `length`) are appended after the existing ones |

## Fixes found on the way (pre-existing in the fork)

- Dataset inspector: saving a reloaded frame unpacked 12-field boxes into 8
  names; relabeling and crop re-attachment dropped species/age.
- Settings GUI: `centroid_merge` loaded from the pixel key but saved under the
  ratio key.
- `behaveai_frame_cache`: frame-skip offset (see above).

## Known limits

- Oriented tiled inference cannot recover an animal longer than the tile overlap
  unless `sahi_perform_standard_pred` adds the whole-frame pass.
- The oriented ground-truth annotation tool is not chosen yet (protocol in the
  features document, §7A.2b).
- Reannotating the horse dataset with oriented boxes is a separate task.
