# BehaveAI / HERDWISE — Evaluation Plan

A per-layer protocol for evaluating the pipeline to publication standard, a map
of the evaluation code that implements it, and the results obtained so far.
Written to be cited directly from a Materials & Methods section.

*Last updated 2026-10-20 — merges the results version (dated 2026-08-02, kept
outside git until now) with the repository version (crop-classifier evaluation,
commit `eb510f5`, 2026-08-19). Results in §B.1–B.2 come from the **5-epoch pilot
checkpoints** (`model_primary_*/saved_settings.ini`: `primary_epochs = 5`); the
project INI is now set to `primary_epochs = 300`, so every number in §B is a
floor that the production run supersedes. A later detection run
(`evaluation/evaluation_v2/`, 2026-08-19) is reported next to the pilot in
§B.1–B.2; §B.4 numbers are from the `classification_report.txt` of the same
day. All of these predate the port onto upstream v1.4.0 (oriented boxes, shared
Kalman tracker, ratio thresholds — see `docs/upstream_v1.4.0_port_checklist.md`). Re-run the checklist in
Appendix B after retraining.*

## Status at a glance

| Layer | Evaluable today | Ran | Blocker |
|---|---|---|---|
| 1. Detection (dual-stream) | yes | ✅ pilot (§B) | none — re-run after 300-epoch training |
| 1b. Secondary classifiers | yes | ✅ (§B.4) | species = 1 class (not scorable); Foal recall 0.125; motion secondary +0.018 over baseline |
| 2. Tracking | no | — | **no MOT ground truth** (the single largest unblocker) |
| 3. Behaviour (per-frame) | yes | ✅ pilot + v2 (§B) | Stand → Graze 31 %; motion stream: only Walk has support |
| 3b. Activity budget | n/a by design | ✅ produced | deterministic — not a separate target (see principle) |
| 4a. Interaction graph | no | — | `metric_enabled = false`; 6 retired INI keys hard-fail the layer (§E) |
| 4b. Complex behaviours (supervised) | no | — | **zero annotations** — no `annot_complex/`, no `model_complex/` |
| Geometry (estimator) | yes | ✅ (§F) | none |
| Geometry (metric scale) | no | — | no known-distance calibration clip; no flight-log-driven output |

## Guiding principle: evaluate the models, not the aggregates

The pipeline is a chain: **detection (dual-stream) → tracking → drone correction →
stitching → metric geometry → activity budget → interaction graph / complex
behaviours**. Evaluation targets the **learned models and the geometric
algorithms**, because those are where error is introduced. Three deliberate
exclusions:

- **The activity budget is not a separate evaluation target.** It is a
  deterministic aggregation — for each track, `time(behaviour) = frames(behaviour) / fps`
  — with no parameter and no inference. Its error is fully determined and bounded
  by (a) detection recall, (b) tracking identity consistency (IDF1 / fragmentation),
  and (c) per-frame behaviour-classification accuracy, each measured directly
  below. Re-scoring the budget against an independent human ethogram would conflate
  model error with protocol, temporal-resolution and behaviour-definition
  differences between two heterogeneous measurement systems, and adds no
  information beyond the component metrics.
  *Caveat added 2026-08-02:* `BehaveAI_activity_budget.py` now folds in
  complex-behaviour predictions and interaction metrics when those files exist.
  The complex-derived columns are model output (flagged `MODEL-DERIVED` in the
  code) and are **not** covered by the determinism argument; the graph-derived
  columns inherit the geometry error of §F.
- **The interaction graph is descriptive, not predictive.** Its edges are
  measured quantities (co-presence, ground distance, contact), so what needs
  validating is the *measurement space* (§F) and the *resolution floor* (§E),
  not a classification score.
- **Single annotator → no inter-annotator reliability (κ).** Where a metric is
  scored against human labels, an *intra*-annotator test–retest on a small subset
  is the only reliability check available, and is optional.

## 0. What each layer needs

| Layer | Tool | Ground truth | Headline metric |
|---|---|---|---|
| 1. Detection (dual-stream) | `BehaveAI_evaluate_detection.py` | held-out annotation frames | recall/F1 of **merged vs static-only vs motion-only** |
| 1b. Secondary classifiers | `BehaveAI_evaluate_classifiers.py` | held-out crops | per-class F1 vs majority-class baseline |
| 2. Tracking | `BehaveAI_evaluate_tracking.py` | hand-made MOT GT (external) | HOTA (DetA / AssA), IDF1, MOTA, IDSW, Frag |
| 3. Behaviour (per-frame) | `BehaveAI_evaluate_detection.py` | held-out annotation frames | per-class confusion / F1 per stream |
| 4a. Interaction graph | `BehaveAI_evaluate_geometry.py` + per-clip diagnostics | known distances, measured noise floors | distance error (m), speed noise floor (m/s) |
| 4b. Complex behaviours | `BehaveAI_complex_model.py` | hand-annotated complex segments | by-video (LOVO) macro-F1 vs chance |
| Geometry (feeds 4a/4b) | `BehaveAI_evaluate_geometry.py` | synthetic + known-distance refs | reprojection error, residual-flow std |

All generated outputs are written under `<project>/evaluation/` (git-ignored).

## A. Common experimental frame

1. **Video-level splits, never frame-level.** Two frames from one clip are
   near-duplicates; a frame-level split inflates every temporal metric. The
   frozen test set is the deterministic per-video holdout
   `behaveai_holdout.is_holdout_video(stem, val_frequency)` — the same partition
   the annotation tool and the complex model already use. It never needs a stored
   list (a video's status is a hash of its filename stem). Current project:
   `val_frequency = 0.2` → 109 scored frames, 837 annotated animals.
2. **Ground truth is independent of the pipeline output.** MOT tracking GT is
   hand-annotated, not derived from the tracker; behaviour GT is the human YOLO
   labels, evaluated on holdout videos the detectors never trained on.
3. **Report uncertainty, not just a point estimate.** Prefer per-video mean ± SD
   (or a bootstrap CI) over a single decimal. With 2 processed videos this is not
   yet possible — a caveat to state, or a reason to process more clips first.
4. **Every number is checkpoint-scoped.** Cite the checkpoint alongside the
   metric. The §B results are the 5-epoch pilot; they are reported here as a
   baseline and a sanity check on the tooling, not as the paper's result.
5. **Reproducibility.** Fix and cite the §11 settings, the model checkpoints
   (`saved_settings.ini`, `train_count.txt`, `*_backupN`), and the tool versions
   (ultralytics, TrackEval).

## B. Layer 1 — dual-stream detection (and layer 3, per-frame behaviour)

**Question.** Does the second (motion) stream improve animal detection over the
static stream alone?

**Tool.** `python BehaveAI_evaluate_detection.py <project> [--split holdout] [--conf C] [--iou 0.5]`

It runs each primary detector on its own **saved annotation images**
(`annot_static/images`, `annot_motion/images` — exactly what the detectors see),
replicates the pipeline's stream-merge (`box_geometry.merge_source_detections`,
the same routine `BehaveAI_classify_track.py` calls: containment overlap +
centroid distance + `dominant_source`) in normalized coordinates, applies it to
all three variants (single streams merged with themselves), and scores them against a class-agnostic **union of annotated animals**:

- `detection_stream_ablation.csv` — TP/FP/FN, precision, recall, F1, AP for
  **static-only / motion-only / merged**.
- `detection_by_class.csv` + confusion matrices — per-stream behaviour
  classification over matched detections (this **is** the per-frame behaviour
  metric, layer 3). Static and motion taxonomies are scored separately.

Oriented (OBB) ground truth and predictions are scored on their axis-aligned
envelopes.

### B.1 Pilot result — the dual-stream ablation

109 holdout frames, 837 GT animals, `primary_conf_thresh = 0.1`, GT match IoU 0.5,
merge at `centroid_merge_thresh = 50 px` / containment 0.5 / `dominant_source = confidence`:

| variant | TP | FP | FN | P | R | F1 | AP@IoU |
|---|---|---|---|---|---|---|---|
| static | 679 | 187 | 158 | 0.784 | 0.811 | 0.797 | 0.787 |
| motion | 65 | 58 | 772 | 0.528 | 0.078 | 0.135 | 0.060 |
| merged | **722** | **102** | **115** | **0.876** | **0.863** | **0.869** | **0.852** |

**Reading.** The merge is the intended headline and it holds: **merged > static ≫
motion**, +5.1 pts recall and +9.2 pts precision over static alone (FN 158 → 115,
FP 187 → 102). The precision gain is the notable part — the merge is not just
unioning boxes, it is arbitrating them. But the motion stream contributes from a
very weak base (R = 0.078 at 433 training images), so this ablation currently
measures *merge arbitration*, not *motion-stream contribution*. Re-run after the
300-epoch training before drawing the paper's conclusion.

**Later run (2026-08-19, `evaluation/evaluation_v2/detection_report.txt`).**
142 holdout frames, 1768 GT animals, `primary_conf_thresh = 0.1`, GT match IoU
0.5, merge at `centroid_merge_thresh = 30 px` / containment 0.7 /
`dominant_source = confidence`, applied to all three variants:

| variant | TP | FP | FN | P | R | F1 | AP@IoU |
|---|---|---|---|---|---|---|---|
| static | 1157 | 79 | 611 | 0.936 | 0.654 | 0.770 | 0.644 |
| motion | 157 | 38 | 1611 | 0.805 | 0.089 | 0.160 | 0.082 |
| merged | **1272** | 104 | **496** | 0.924 | **0.719** | **0.809** | **0.698** |

The ordering holds (merged > static ≫ motion), but the gain is now in **recall**
(+6.5 pts, FN 611 → 496) at a small precision cost, not in precision. The files
at the top level of `evaluation/` (static P = 0.855 / R = 0.665) are stale —
they predate the change that puts every variant through the same merge routine;
cite `evaluation_v2/` only.

### B.2 Pilot result — per-frame behaviour (layer 3)

**Static stream, macro-F1 = 0.568** over matched detections. The macro is dragged
down by empty and near-empty classes, not by the model:

| class | support | F1 | | class | support | F1 |
|---|---|---|---|---|---|---|
| Graze | 479 | 0.956 | | Browse | 2 | 0.667 |
| Recumbent | 42 | 0.938 | | ABC | 2 | 0.000 |
| Stand | 154 | 0.850 | | Excrete | 1 | 0.000 |
| Drink / Nurse / Head_threat | 0 | — | | | | |

The only substantive confusion is **Stand → Graze (32 / 154)**, which is the
expected one (head-down posture at 4K / 45 m). Report macro-F1 **over supported
classes only**, and state the support column — a macro over classes with zero
holdout instances is not interpretable.

**Motion stream, macro-F1 = 0.136.** The confusion matrix has a single non-empty
column: every matched detection is predicted `Walk`, including all 3 Trot, 9
Gallop, 6 Bite, 1 Groom and 1 Kick. Combined with R = 0.078, the motion
classifier is **not yet a functioning classifier** — a pilot-training artefact
(433 images, 15 classes, extreme imbalance), not a finding. It must not be
reported as a behaviour result in its current state.

**Later run (2026-08-19, `evaluation_v2/`).** Static macro-F1 = 0.401 over the 8
supported classes (Graze 0.909, n = 713; Recumbent 0.901, n = 73; Stand 0.730,
n = 286; every other class ≤ 12 instances). **Stand → Graze is now 89 / 286**
(31 %). Motion macro-F1 = 0.369 over 5 supported classes: Walk 0.956 (n = 136),
the rest ≤ 5 instances — the motion stream is no longer a single-column
classifier, but only Walk has the support to be read.

### B.3 Ablations for the paper

motion-only vs static-only vs merged; effect of `dominant_source`; SAHI on/off;
recall stratified by target size (px) and drone altitude. **Limits.** Immobile
animals are invisible to the motion stream (the merge depends on static there);
small/distant targets; class imbalance (see the support column above).

### B.4 Secondary classifiers — secondary behaviour, age and species

**Tool.** `python BehaveAI_evaluate_classifiers.py <project>` — scores every
trained crop classifier (`model_secondary_static`, `model_secondary_motion`,
`model_age`, `model_species`) on the `val` side of its `<pool>_split`, i.e. the
same frozen per-video holdout as the detectors, and writes
`classification_report.txt`, `classification_summary.csv`,
`classification_by_class.csv` and one `classification_confusion_<model>.csv` per
model. (`BehaveAI_evaluate_detection.py` scores the primary detectors only.)

**Why it exists.** Ultralytics reports one number for a classification run,
`metrics/accuracy_top1`, and on these pools that number is uninformative: the
held-out motion crops are 94 % `__none__`, so "94 % accurate" is exactly the score
of a model that answers `__none__` every time. The table therefore reports, per
class, support / P / R (Wilson 95 % CI) / F1, and per model the **majority-class
baseline next to top-1** so the two can be compared at a glance.

**Three reporting rules**, all pinned by `tests/test_classifier_metrics.py`:

1. A class with no held-out crop prints `—`, never 0.000 — "not measurable" and
   "measured, scored zero" are different claims. A class that was never predicted
   has an undefined *precision* but a real recall of 0.000.
2. macro-F1 and balanced accuracy average over the classes that actually have
   held-out crops; the count is printed (`8/9 classes`).
3. For the secondary models the pooled accuracy is split into the two questions
   it conflates: **(a) presence** (`__none__` vs the rest, a binary metric) and
   **(b) identity** among the crops that do have a secondary. On a 9:1 pool (a)
   alone can carry the pooled number, so quoting it undivided says nothing about
   whether the ethogram's sub-classes are separable.

**Scope.** These are component metrics on ground-truth crops — *oracle detection*.
They must be labelled as such: the detector's own misses are scored in §B, and the
deployed pipeline feeds the classifiers detector output, not GT boxes.

**Result (2026-08-19, `evaluation/classification_report.txt`).**

| model | crops | top-1 | majority baseline | gain | macro-F1 (classes) | balanced acc. | presence F1 | identity acc. |
|---|---|---|---|---|---|---|---|---|
| secondary static | 1322 | 0.809 | 0.637 (`__none__`) | +0.172 | 0.466 (8/9) | 0.462 | 0.786 | 0.521 (n = 480) |
| secondary motion | 392 | 0.959 | 0.941 (`__none__`) | +0.018 | 0.279 (6/7) | 0.306 | 0.744 | 0.478 (n = 23) |
| age | 432 | 0.866 | 0.852 (Adult) | +0.014 | 0.571 (2/2) | 0.560 | — | — |
| species | — | — | — | — | — | — | — | — |

**Reading.**

- *Secondary static* is the only crop classifier clearly above its baseline.
  `sternal` (F1 0.901) and `lateral` (0.842) are separable; `alert` (0.498) and
  `rest` (0.587) are confused with each other and with `__none__`; `water`,
  `recumbent` and `arched_neck` are never predicted (recall 0.000).
- *Secondary motion* is +1.8 pts over always answering `__none__`; only `itself`
  (F1 0.688, support 13) is learned. Not reportable as a behaviour result.
- *Age*: Foal recall **0.125** (8/64, CI 0.065–0.228) — 56 of 64 held-out foals
  are called Adult. The mother–foal analysis and the interaction layer's
  foal/adult feature therefore remain effectively inert.
- *Species* has one class (*Equus caballus*) and cannot be evaluated.

**To state in Methods.** Report every secondary against its majority-class
baseline, split presence from identity, and label the numbers as oracle-detection
component metrics. Secondary outputs that are not above baseline must not feed any
reported result.

## C. Layer 2 — tracking

**Tool.** `BehaveAI_evaluate_tracking.py` (wraps TrackEval; reports DetA and AssA
**separately** so detection and association gains are attributable).

- Explicit: `--seq NAME --gt gt.txt --pred output/NAME_tracking_stitched.csv` (repeatable).
- Auto-match: `--project <project> --gt-dir <dir-of-STEM.txt>` pairs each GT file
  to the most-processed `output/STEM_tracking*.csv`
  (metric > stitched > corrected > raw).

**Status: not run — no ground truth exists.** This is the single largest
unblocker in the plan and has not moved. Note also that the current project has
only `_tracking.csv` and `_tracking_corrected.csv` for its 2 processed videos:
no `_tracking_stitched.csv`, no `_tracking_metric.csv`, so auto-match would
resolve to the *corrected* CSV and the stitching ablation is not yet possible.
What *can* be established without GT — and now has been — is in §C.1; it is how
`stitch_max_gap_seconds` and `stitch_link_prior_log_odds` were set.

**Ground truth.** Per-sequence MOT-Challenge files (`frame,id,bb_left,bb_top,w,h,conf,class,vis`)
hand-annotated at 1–2 fps in CVAT/DarkLabel on a few representative clips (varied
herd size, altitude, occlusion). TrackEval scores only the annotated frames.

**Ablations.** `tracker_type` (botsort/bytetrack/kalman — currently `botsort`;
`kalman` is upstream v1.4.0's shared tracker, thresholds as body-size ratios);
stitching on/off (expect lower Frag/IDSW, higher AssA/IDF1); drone correction
on/off. **Limits.** Track crossings, long occlusions (appearance is deliberately
unused at 15–50 m), and K (herd size) is a reported diagnostic, never a constraint.

**Built-in sanity check for the stitching ablation.** Stitching only rewrites the
`id` column, so **DetA must be numerically identical** with it on and off. If it
moves at all, that is a conversion or matching bug, not a result — check it before
reading AssA.

### C.1 Stitching: what is already established without ground truth

`BehaveAI_stitch_oracle.py` (**run — results below**) cuts real trajectories at
controlled gap lengths, re-links them with the production code, and scores the
result against the known cuts. It isolates the *association* step: the input is
the tracker's own output, so its id swaps are inherited as truth and only
fragmentation is simulated. It is a calibration and an upper bound, **not** a
substitute for §C's ground truth.

Measured on the two processed HERDWISE clips, 10 s fragments, 3 trials per point,
at the shipped operating point (`prior_log_odds = -5`):

| clip | NN spacing | gap 0.5 s | gap 2 s | gap 5 s | gap 12 s |
| :--- | ---: | :--- | :--- | :--- | :--- |
| Mini3 / Langeland | 441 px | 0.83 rec / 0.3 % cont | 0.70 / 1.7 % | 0.57 / 1.5 % | 0.30 / 5.0 % |
| Mini4 / Szeepalma | 198 px | 0.41 rec / 18.5 % cont | 0.32 / 29 % | 0.26 / 36 % | 0.12 / 56 % |

Three things follow, all reportable now:

1. **The binding constraint is herd packing, not tuning.** Sweeping the link prior
   from 0 to −10 on the dense clip moved contamination between 28 % and 40 % with
   no setting escaping it, while the sparse clip stayed at 1–3 %. When the median
   nearest-neighbour spacing is small, the correct continuation and its neighbours
   are not distinguishable on kinematics, and no threshold repairs that. Each
   stitch report prints this spacing.
2. **The residual is heavy-tailed, and this is measurable.** The constant-velocity
   prediction error has a median of 3 px at 0.5 s against a 90th percentile of
   160 px. A Gaussian fitted to that core rejected 42 % of genuine re-links; the
   Student-t model fitted per clip raised recovery from 0.37 to 0.56 on the dense
   clip and from 0.73 to 0.94 on the sparse one, at *lower* contamination.
3. **The operating point is asymmetric on purpose.** `prior_log_odds = -5` trades
   recovery 0.90 → 0.70 for contamination 3.0 % → 1.7 % and chain purity
   0.84 → 0.97 on the sparse clip. A missed link costs statistical power; a
   contaminated chain invents an animal and corrupts two budgets. They are not
   interchangeable, and the setting reflects that.

**Caveat to state whenever these numbers are used:** they are calibration on
pseudo-truth from the same two clips, not a held-out evaluation. Once GT exists,
freeze the parameters on dev clips and report §C metrics on clips never used for
tuning — the whole-video holdout convention the project already applies to every
model (`behaveai_holdout.py`).

## D. Layer 3 — behaviour classification and the activity budget

Per-frame behaviour classification = the primary detectors' per-class metrics,
produced by `BehaveAI_evaluate_detection.py` (§B.2). The **activity budget** is
then a deterministic sum of those labels (see the guiding principle) — its
accuracy is inherited from §B + §C and is **not** scored against a separate human
budget.

Secondary behaviour, age and species are scored by the crop classifiers, not the
detectors — see §B.4.

Two things to keep straight now that the budget aggregates more than behaviours:
the `interaction_*` columns are only as good as the metric geometry (§F), and
`dominant_interaction_type` is a **model prediction** from the complex model
(§E.2) — currently never populated, since no complex model exists. The
determinism argument covers the behaviour-time columns and nothing else.

## E. Layer 4 — interaction graph and complex behaviours

### E.1 Interaction graph (the analysis deliverable)

`BehaveAI_complex_features.py` turns a metric tracking CSV into per-frame dyadic
and group features and aggregates them into a weighted association network, one
edges file and one nodes file per video, for R `igraph`. Defaults: `per_dyad`
granularity, **SRI** weighting (simple ratio index, bounded [0,1], comparable
across clips of different duration and herd size), `directed = false` on every
edge, 15 m interaction cut-off, 2.5 m contact.

**What is evaluated here is the measurement, not a score:**

1. **Ground distance error** — §F.3, still blocked on a calibration clip.
2. **Speed resolution floor** — `estimate_speed_noise_floor()` measures, *per
   clip and from that clip's own trajectories*, the speed below which motion is
   not resolvable; directional features are suppressed below it and the
   individual is treated as stationary. Report one floor per video (this is the
   support for the Discussion's "measurement envelope" claim).
3. **The three automatic quality controls** in `behaveai_drone/metric_geometry.py`
   — roll (`metric_roll_max_deg`), horizon/scale disagreement
   (`scale_disagreement()`), station drift (`telemetry_drift()`) — each with its
   sensitivity: the cross-check catches a gross altitude error (+12 m) but not a
   few metres (+5 m), and regular sloped terrain under a stable gimbal passes
   both guards. State this, do not imply the guards are sufficient.
4. **Sensitivity table** — displacement of every distance under ±2 px detection
   noise, ±2 m `rel_alt`, pitch error, and terrain slope (a 5° slope shifts
   distances ~15 %). Systematic, not random: this is a bias argument, not a
   variance argument.
5. **Inclusion criterion** — a video without a usable flight log yields no metric
   coordinates and is excluded from this analysis (the activity budget still
   covers the whole corpus). Report the included/excluded counts; the exclusion
   could bias the sample if those flights differ by site, period or aircraft.

**Two blockers before any of this can run on `Horses_HERDWISE`:**

- `metric_enabled = false` in the project INI, and no `*_tracking_metric.csv`
  exists in `output/`.
- The INI still carries **6 retired pre-metric keys** (`foal_size_ratio_thresh`,
  `body_len_ref_scope`, `complex_max_interaction_distance`,
  `complex_contact_dist_bodylen`, `complex_speed_low_bodylen`,
  `complex_speed_high_bodylen`). `reject_retired_keys()` raises on these by
  design — a leftover `= 800.0` would otherwise read as 800 px while the code
  gates at 15 m. They must be removed and the `_m` / `_ms` replacements set
  before the layer will start at all.

### E.2 Complex behaviours (supervised) — deferred, not failed

`BehaveAI_complex_model.py` already evaluates honestly by video: LeaveOneGroupOut
(≤10 videos) or GroupKFold(5), per-class F1, macro-F1, confusion matrix, merge
suggestions, a never-trained-on holdout score, and **chance baselines**
(most-frequent and stratified) under the same by-video splits
(`model_complex/metrics.txt`).

**Status: nothing to evaluate.** The project contains no `annot_complex/` and no
`model_complex/` — zero annotated complex segments. Describing a supervised model
that produces no result invites the obvious question in review; the current
editorial decision (see `MatMeth_Section12_Plan_condense.md`) is to move it to
**Perspectives, two sentences**, and keep the protocol above for when annotations
exist. If it is kept in Methods instead, Results must state that it was never
trained.

**When annotations do exist**, the gates are unchanged: validate the geometry
first (§F), then compare baseline (RF/HGB) vs LSTM/Transformer with the
small-corpus overfitting risk in mind. Graph-edge validation against expert
dyadic scoring, and external cross-site validation, remain perspectives.
**Limits.** Small corpus, class imbalance, subjectivity of group behaviours.

## F. Geometry validation (prerequisite for §E)

**Tool.** `python BehaveAI_evaluate_geometry.py <project> [--known-distances refs.csv]`

### F.1 Synthetic recovery — ✅ PASS

Warps a textured frame by known similarity transforms and recovers them with the
pipeline's own estimator (`drone_correction._estimate_step_transform`).
Tolerance 0.5 px; measured mean error 0.0016–0.0127 px, worst case 0.023 px:

| case | inliers | mean err (px) | max err (px) |
|---|---|---|---|
| translation | 488 | 0.0016 | 0.0029 |
| rotation 3° | 331 | 0.0127 | 0.0226 |
| zoom 1.05 | 320 | 0.0101 | 0.0153 |
| combined | 324 | 0.0104 | 0.0153 |

The estimator is validated at ~2 orders of magnitude below tolerance. This is a
clean, citable result.

### F.2 Correction quality on real footage — ✅

Over the 2 processed videos, 351 125 corrected rows: **8 `uncertain`, 0 `none`**
(> 99.99 % ok), from the ok/uncertain/none breakdown plus the continuous
residual-flow-std distribution (median / p95 / max) in the `*_correction_diag.csv`
sidecars. Caveat: 2 videos is not a sample — re-run once the corpus is processed,
and report per-video rather than pooled.

### F.3 Metric distance error — ⛔ still the open item

With a `known_distances.csv` (`video,frame,u1,v1,u2,v2,true_m`) and a flight log,
the tool reports ground-plane distance error. It currently **skips** (no
`--known-distances`, metric geometry not configured). Prior calibration work
found that neither of the two candidate real test videos is clean enough —
sloped terrain in one, pitch drift in the other. **A controlled flat-terrain
calibration clip with measured ground distances is required before any
metre-or-second claim is published.** Until then, distances are internally
consistent but not externally validated, and the paper must say so.

## G. Systematic limits (for the Discussion)

Do not list limits anecdotally — **measure them**. Stratify each layer's metric by
altitude/target-size, occlusion density / herd size, terrain slope, lighting, and
camera motion; build a failure-mode taxonomy (identity fragmentation at crossings,
false negatives on immobile animals, specific behaviour confusions from the
matrices — e.g. Stand→Graze, the motion stream's Walk collapse — metric bias on
sloped terrain); and report cross-site / cross-season generalisation.

Three limits are already measured and should be cited with their numbers rather
than asserted: the Stand/Graze confusion (§B.2), the guards' insensitivity to a
+5 m altitude error (§E.1.3), and the per-clip speed noise floor (§E.1.2).

## H. Work order and minimum viable evaluation

1. **Retrain at 300 epochs**, then re-run §B. Everything currently reported is a
   5-epoch pilot; the motion stream in particular cannot be interpreted before this.
2. **Ground truth for tracking** (§C): a few MOT clips — unchanged as the largest
   single unblocker, and untouched since this plan was written.
3. **Unblock the metric layer** (§E.1): remove the 6 retired INI keys, set
   `metric_enabled = true`, produce `*_tracking_metric.csv`, then re-run §F with
   a real calibration clip.
4. **Process more videos.** With 2 processed clips no metric can carry a
   mean ± SD, which §A.3 requires.
5. **Secondaries** (§B.4): now evaluated. Re-run after retraining, report each
   against its baseline, and either annotate more foals / a 2nd species or state
   that age and species outputs are unused for reported results.
6. **Complex model** (§E.2) last — and only if complex annotation happens.

**Minimum viable for a paper:** §B (motion/static/merged ablation, retrained) +
§C (HOTA on 3–5 MOT clips) + the descriptive interaction graph (§E.1) with its
measured noise floors and stated exclusion criterion. Metric distances and the
supervised complex model can be framed as perspectives if the corpus and
calibration do not yet support them — a defensible position, not a weakness.

## Appendix A — producing MOT ground truth

Annotate a few whole clips at 1–2 fps in CVAT or DarkLabel, export MOT-Challenge
format (`frame,id,bb_left,bb_top,w,h,conf,class,vis`), name each file `<video_stem>.txt`,
and point `BehaveAI_evaluate_tracking.py --project <p> --gt-dir <dir>` at them. For
~3 min × 10 horses at 1 fps that is ~1800 boxes, not 54 000. Oriented tracks are
matched to the MOT ground truth on their axis-aligned envelopes.

## Appendix B — re-run checklist after retraining

Everything in §B (including §B.4) and §F is cheap to reproduce and must be regenerated together,
so that a single checkpoint generation backs every reported number:

```bash
python BehaveAI_evaluate_detection.py   projects/Horses_HERDWISE --split holdout
python BehaveAI_evaluate_classifiers.py projects/Horses_HERDWISE
python BehaveAI_evaluate_geometry.py    projects/Horses_HERDWISE
```

Then archive `evaluation/` alongside the checkpoint's `saved_settings.ini` and
`train_count.txt`, and update the tables in §B.1, §B.2, §B.4 and §F of this document.
