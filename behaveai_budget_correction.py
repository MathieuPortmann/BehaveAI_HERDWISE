#!/usr/bin/env python3
"""
Confusion-matrix correction of activity budgets.

A budget built by counting per-frame predictions inherits the classifier's
per-class error: if 31 % of true Stand is read as Graze, Graze time is inflated
and Stand time deflated, whatever the overall F1. Resheff et al. (2022, Methods
Ecol. Evol., doi 10.1111/2041-210X.13862) correct this with the confusion matrix
measured on held-out annotations.

Model. Let R[i][j] = P(an animal truly in behaviour i is reported as j), read off
the holdout confusion. The reported seconds o and the true seconds t satisfy
    o = R^T t
and t is recovered by non-negative least squares (a plain inverse can return
negative seconds when R is noisy).

Two variants of R, chosen with include_missed:
  - True  : the row denominator counts the ground-truth animals the detector
            MISSED as well, so R's rows sum to < 1 and the correction also puts
            back the time lost to missed detections (unfolding). This is the
            computation behind Fig. 6 of the thesis.
  - False : classification only, over matched detections (Resheff's setting);
            rows sum to 1 and total time is preserved up to the NNLS residual.

Load-bearing assumptions, to state wherever a corrected budget is reported:
  1. the confusion measured on the holdout transfers to the processed videos
     (same protocol, flight height, season);
  2. within a class, errors do not depend on bout duration.

The confusion file is written by BehaveAI_evaluate_detection.py
(evaluation/behaviour_confusion.csv, long format: stream, gt_class, pred_class,
count; pred_class == MISSED for an unmatched ground-truth animal).
"""

import csv
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls


MISSED = '__missed__'


def load_confusion_counts(path, stream):
    """Read one stream of a long-format confusion CSV.

    Returns dict (gt_class, pred_class) -> count. pred_class may be MISSED.
    """
    counts = defaultdict(int)
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row.get('stream', '').strip() != stream:
                continue
            try:
                n = int(float(row['count']))
            except (KeyError, ValueError, TypeError):
                continue
            counts[(row['gt_class'].strip(), row['pred_class'].strip())] += n
    return dict(counts)


def response_matrix(counts, include_missed=True, min_support=30):
    """Build R from confusion counts.

    Only classes with at least min_support ground-truth animals become
    rows/columns; the others are passed through uncorrected by correct_budget.
    This is not cosmetic: a rare class the model almost never reads correctly
    (R[i][i] ~ 0) makes R near-singular, and NNLS then moves large amounts of
    time onto it (on the thesis holdout, Excrete with 16 examples received 28 %
    of the budget). Restricted to the well-supported classes, the reported time
    of the excluded ones simply counts as lost, as in Fig. 6.

    Returns (classes, R, support): classes sorted, R an (n, n) array with
    R[i][j] = P(true i -> reported j), support the per-class denominator.
    """
    support = defaultdict(int)
    for (g, p), n in counts.items():
        if p == MISSED and not include_missed:
            continue
        support[g] += n
    classes = sorted(c for c, n in support.items() if n >= max(min_support, 1))
    R = np.array([[counts.get((i, j), 0) / support[i] for j in classes]
                  for i in classes], dtype=float)
    return classes, R, {c: support[c] for c in classes}


def correct_budget(reported, classes, R):
    """Correct reported seconds per behaviour.

    reported : dict behaviour -> reported seconds.
    classes, R : from response_matrix.

    Returns (corrected, is_corrected, residual):
      corrected    : dict behaviour -> seconds (every key of `reported`);
      is_corrected : dict behaviour -> bool, False for a behaviour outside the
                     matrix (passed through unchanged);
      residual     : NNLS residual norm, in seconds (0 when o is exactly
                     reachable; large means R does not explain the budget).
    """
    corrected = dict(reported)
    is_corrected = {b: False for b in reported}
    if not classes:
        return corrected, is_corrected, 0.0
    o = np.array([float(reported.get(c, 0.0)) for c in classes])
    if o.sum() <= 0:
        return corrected, is_corrected, 0.0
    t, residual = nnls(R.T, o)
    for c, v in zip(classes, t):
        corrected[c] = float(v)
        is_corrected[c] = True
    return corrected, is_corrected, float(residual)


def weakest_classes(classes, R, threshold=0.5):
    """Classes whose correct-reading rate R[i][i] is below threshold: the
    correction leans hardest on them and amplifies their sampling noise."""
    return [c for k, c in enumerate(classes) if R[k][k] < threshold]
