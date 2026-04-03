"""Shared evaluation utilities for eval_*.py and fuse_*.py scripts."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def compute_metrics(preds, labels, num_classes: int = 4, confusion_matrix: bool = False):
    """Return per-class (f1s, macro_f1, precs, recs) for *num_classes* classes.

    If *confusion_matrix* is True, also returns a (num_classes, num_classes) int64
    array as a 5th element: cm[true][pred].
    """
    tp: dict[int, int] = defaultdict(int)
    fp: dict[int, int] = defaultdict(int)
    fn: dict[int, int] = defaultdict(int)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64) if confusion_matrix else None
    for pr, gt in zip(preds, labels):
        if cm is not None:
            cm[int(gt)][int(pr)] += 1
        if pr == gt:
            tp[gt] += 1
        else:
            fp[pr] += 1
            fn[gt] += 1
    f1s, precs, recs = [], [], []
    for c in range(num_classes):
        prec = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] > 0 else 0.0
        rec  = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        f1s.append(f1)
        precs.append(prec)
        recs.append(rec)
    result = (f1s, float(np.mean(f1s)), precs, recs)
    return result + (cm,) if confusion_matrix else result
