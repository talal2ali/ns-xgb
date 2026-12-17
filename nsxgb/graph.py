"""Links from each transaction to recent, strictly earlier transactions that share an entity (card, merchant, account)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _links_for_entity(entity: np.ndarray, time: np.ndarray, k: int):
    """The k latest strictly earlier rows of the same entity, for every row. Missing entities get no links."""
    rows = np.flatnonzero(~pd.isna(entity))
    if len(rows) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    group = pd.factorize(entity[rows])[0].astype(np.int64)
    step = np.unique(time[rows], return_inverse=True)[1].astype(np.int64)     # rank of each distinct timestamp
    order = np.argsort(group, kind="stable")                                  # by entity, then by time
    group, step, rows = group[order], step[order], rows[order]

    width = int(step.max()) + 1
    key = group * width + step
    first_same_time = np.searchsorted(key, key, side="left")                  # rows before this one are strictly earlier
    first_in_group = np.searchsorted(key, group * width, side="left")
    start = np.maximum(first_in_group, first_same_time - k)
    count = first_same_time - start

    target = np.repeat(np.arange(len(rows)), count)
    offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    source = np.repeat(start, count) + offset
    return rows[source], rows[target]


def build_links(time, entities, k: int = 10, drop_duplicates: bool = False):
    """Link every transaction to the k latest strictly earlier transactions of each of its entities.

    time             : (n,) timestamps, non-decreasing. Rows with equal timestamps are never linked to each other.
    entities         : dict of name -> (n,) identifiers, e.g. {"card": ..., "merchant": ...}. Missing values get no links.
    k                : neighbours per entity.
    drop_duplicates  : a pair of rows can share more than one entity. False keeps one link per shared entity,
                       True keeps a single link per pair.

    Returns (source, target): row positions, where source is the earlier transaction.
    """
    time = np.asarray(time)
    if len(time) > 1 and (time[1:] < time[:-1]).any():
        raise ValueError("rows must be sorted by time")
    if k < 1:
        raise ValueError("k must be at least 1")
    if not entities:
        raise ValueError("at least one entity is required")
    sources, targets, relations = [], [], []
    for r, (name, values) in enumerate(entities.items()):
        values = np.asarray(values)
        if len(values) != len(time):
            raise ValueError(f"entity '{name}' has {len(values)} rows, expected {len(time)}")
        s, t = _links_for_entity(values, time, k)
        sources.append(s); targets.append(t); relations.append(np.full(len(s), r))
    source, target, relation = np.concatenate(sources), np.concatenate(targets), np.concatenate(relations)
    order = np.lexsort((source, relation, target))
    source, target = source[order], target[order]
    if drop_duplicates and len(source):
        _, first = np.unique(target * len(time) + source, return_index=True)
        source, target = source[np.sort(first)], target[np.sort(first)]
    return source, target
