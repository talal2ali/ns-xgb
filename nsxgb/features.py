"""Summaries of the neighbour scores."""
from __future__ import annotations

import numpy as np


def summarise_scores(score, scored, target, n: int):
    """Maximum, mean and number of available neighbour scores for each of n rows.

    Rows without a scored neighbour get NaN for the maximum and the mean, and 0 for the count.
    Returns an (n, 3) float32 array.
    """
    value, row = np.asarray(score)[scored].astype(np.float64), np.asarray(target)[scored]
    count = np.bincount(row, minlength=n).astype(np.float64)
    has = count > 0
    maximum = np.full(n, -np.inf)
    np.maximum.at(maximum, row, value)
    maximum[~has] = np.nan
    mean = np.full(n, np.nan)
    mean[has] = np.bincount(row, value, minlength=n)[has] / count[has]
    return np.column_stack([maximum, mean, count]).astype(np.float32)
