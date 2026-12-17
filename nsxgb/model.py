"""NS-XGB: the two stages behind a fit / predict interface."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from .features import summarise_scores
from .graph import build_links
from .stage1 import fit_stage1, score_links

DEFAULT_PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist")


class NSXGB:
    """Two-stage XGBoost with neighbour fraud scores as features.

    delay            : label delay in periods. When period p is scored, only labels of periods before p - delay are used.
    k                : neighbours per entity.
    holdout          : share of the latest labelled rows left out of the stage-2 fit, e.g. for tuning or calibration.
                       Their positions are in `holdout_rows_`. Use 0 to train on every labelled row.
    min_frauds       : fewest frauds needed to fit a stage-1 model.
    drop_duplicates  : see `build_links`.
    params           : XGBoost parameters for both stages, updating DEFAULT_PARAMS.
    seed, n_jobs     : passed to XGBoost.

    Data arguments, shared by all methods:
    X         : (n, f) numeric features, NaN allowed. Each row may only use information known at its own time.
    time      : (n,) timestamps, non-decreasing.
    period    : (n,) integers that do not decrease with time, e.g. a month or week index.
    entities  : dict of name -> (n,) identifiers.
    y         : (n,) labels, 1 = fraud, 0 = not fraud. Labels that are not known yet can be NaN.
    """

    def __init__(self, delay: int = 1, k: int = 10, holdout: float = 0.15, min_frauds: int = 50,
                 drop_duplicates: bool = False, params: dict | None = None, seed: int = 0, n_jobs: int = -1):
        if delay < 0:
            raise ValueError("delay must be 0 or more")
        if not 0 <= holdout < 1:
            raise ValueError("holdout must be in [0, 1)")
        self.delay, self.k, self.holdout, self.min_frauds = delay, k, holdout, min_frauds
        self.drop_duplicates, self.seed, self.n_jobs = drop_duplicates, seed, n_jobs
        self.params = {**DEFAULT_PARAMS, **(params or {}), "random_state": seed, "n_jobs": n_jobs}

    def fit(self, X, y, time, period, entities, score_period: int):
        """Fit both stages for scoring `score_period`, using only labels of periods before score_period - delay."""
        X, time, period = self._check(X, time, period)
        y = self._known_labels(y, period, score_period)
        self.stage1_models_ = self._stage1(X, y, period, score_period)
        self._fit_stage2(self._augment(X, time, period, entities), y, period, score_period)
        return self

    def predict(self, X, time, period, entities, output: str = "margin"):
        """Scores of the rows in the fitted period, in row order.

        Pass the earlier transactions as well: they are the neighbours. output: "margin" (log-odds) or "probability".
        """
        X, time, period = self._check(X, time, period)
        return self._predict_stage2(self._augment(X, time, period, entities), period, output)

    def rolling(self, X, y, time, period, entities, score_periods, output: str = "margin"):
        """Refit and score each period in turn. Yields (period, row positions, scores).

        Same scores as fit + predict for each period, but every stage-1 model is fitted only once.
        """
        X, time, period = self._check(X, time, period)
        score_periods = sorted({int(p) for p in score_periods})
        y = self._known_labels(y, period, score_periods[-1])
        self.stage1_models_ = self._stage1(X, y, period, score_periods[-1])
        F = self._augment(X, time, period, entities)
        for p in score_periods:
            self._fit_stage2(F, y, period, p)
            yield p, np.flatnonzero(period == p), self._predict_stage2(F, period, output)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _check(X, time, period):
        X, time, period = np.asarray(X, np.float32), np.asarray(time), np.asarray(period)
        if X.ndim != 2 or not len(X) == len(time) == len(period):
            raise ValueError("X must be 2-dimensional, and X, time and period must have the same number of rows")
        if not np.issubdtype(period.dtype, np.integer):
            raise ValueError("period must hold integers")
        period = period.astype(np.int64)
        if len(time) > 1 and ((time[1:] < time[:-1]).any() or (np.diff(period) < 0).any()):
            raise ValueError("rows must be sorted by time, and period must not decrease with time")
        return X, time, period

    def _known_labels(self, y, period, score_period):
        """Labels known when score_period is scored; every later label is replaced by -1 and never used."""
        y = np.asarray(y, np.float64)
        if len(y) != len(period):
            raise ValueError("y and period must have the same number of rows")
        known = period < score_period - self.delay
        if not np.isin(y[known], (0, 1)).all():
            raise ValueError(f"labels of periods before {score_period - self.delay} must be 0 or 1")
        out = np.full(len(y), -1, np.int64)
        out[known] = y[known].astype(np.int64)
        return out

    def _stage1(self, X, y, period, last_period):
        present = np.unique(period[period <= last_period])
        return fit_stage1(X, y, period, present - self.delay, self.min_frauds, self.params)

    def _augment(self, X, time, period, entities):
        source, target = build_links(time, entities, self.k, self.drop_duplicates)
        score, scored = score_links(self.stage1_models_, X, period, source, target, self.delay)
        return np.column_stack([X, summarise_scores(score, scored, target, len(X))])

    def _fit_stage2(self, F, y, period, score_period):
        rows = np.flatnonzero(period < score_period - self.delay)
        n_holdout = max(1, int(len(rows) * self.holdout)) if self.holdout > 0 else 0
        train, self.holdout_rows_ = rows[:len(rows) - n_holdout], rows[len(rows) - n_holdout:]
        if len(np.unique(y[train])) < 2:
            raise ValueError(f"period {score_period}: the labelled rows must hold both frauds and non-frauds")
        self.model_ = xgb.XGBClassifier(**self.params).fit(F[train], y[train])
        self.score_period_ = int(score_period)

    def _predict_stage2(self, F, period, output):
        if output not in ("margin", "probability"):
            raise ValueError('output must be "margin" or "probability"')
        rows = F[period == self.score_period_]
        if len(rows) == 0:
            raise ValueError(f"no rows in period {self.score_period_}")
        if output == "margin":
            return self.model_.predict(rows, output_margin=True)
        return self.model_.predict_proba(rows)[:, 1]
