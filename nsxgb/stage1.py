"""Stage 1: one scoring model per period, so that each neighbour is scored only with labels known at the time."""
from __future__ import annotations

import numpy as np
import xgboost as xgb


def fit_stage1(X, y, period, cutoffs, min_frauds: int = 50, params: dict | None = None):
    """Fit one model per cutoff c, on all rows of periods before c.

    A cutoff whose training rows hold fewer than min_frauds frauds gets no model. Returns {cutoff: model}.
    """
    models = {}
    for c in sorted({int(c) for c in cutoffs}):
        train = period < c
        if int((y[train] == 1).sum()) < max(1, min_frauds):
            continue
        models[c] = xgb.XGBClassifier(**(params or {})).fit(X[train], y[train])
    return models


def score_links(models, X, period, source, target, delay: int):
    """Score the source row of every link with the model available at the target row's period.

    At period p only labels of periods before p - delay are known, so the cutoff is p - delay.
    Returns (score, scored): log-odds scores, and a mask that is False where no model was available.
    """
    cutoff = period[target] - delay
    score = np.zeros(len(source), np.float32)
    scored = np.zeros(len(source), bool)
    for c, model in models.items():
        links = np.flatnonzero(cutoff == c)
        if len(links):
            score[links] = model.predict(X[source[links]], output_margin=True)
            scored[links] = True
    return score, scored
