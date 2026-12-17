import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from make_data import make_data                                   # noqa: E402
from nsxgb import NSXGB, build_links, summarise_scores            # noqa: E402

FAST = dict(n_estimators=20, max_depth=3)


def as_inputs(df):
    return dict(X=df[["amount", "hour", "online"]].to_numpy(float), time=df["time"].to_numpy(),
                period=df["month"].to_numpy(), entities={"card": df["card"].to_numpy(), "merchant": df["merchant"].to_numpy()})


@pytest.fixture(scope="module")
def df():
    return make_data(n=6_000, n_cards=200, n_merchants=40)


def new_model(**kw):
    return NSXGB(**{**dict(delay=1, min_frauds=10, params=FAST, n_jobs=2), **kw})


# ---------------------------------------------------------------- links
@pytest.mark.parametrize("drop_duplicates", [False, True])
def test_links_match_a_direct_search(drop_duplicates):
    rng = np.random.default_rng(1); n, k = 400, 3
    time = np.sort(rng.integers(0, 120, n))                       # many tied timestamps
    card = rng.integers(0, 15, n).astype(float); card[rng.random(n) < 0.1] = np.nan
    shop = rng.integers(0, 8, n).astype(str)
    expected = []
    for i in range(n):
        pairs = []
        for e in (card, shop):
            if e[i] == e[i]:                                      # not missing
                pairs += [j for j in range(n) if time[j] < time[i] and e[j] == e[i]][-k:]
        expected += [(j, i) for j in (set(pairs) if drop_duplicates else pairs)]
    source, target = build_links(time, {"card": card, "shop": shop}, k, drop_duplicates)
    assert sorted(zip(source.tolist(), target.tolist())) == sorted(expected)


def test_links_are_strictly_earlier(df):
    d = as_inputs(df)
    source, target = build_links(d["time"], d["entities"])
    assert len(source) and (d["time"][source] < d["time"][target]).all()


def test_unsorted_rows_are_rejected():
    with pytest.raises(ValueError, match="sorted"):
        build_links([2, 1], {"card": [0, 0]})


# ---------------------------------------------------------------- summaries
def test_summaries():
    out = summarise_scores(np.array([1.0, 3.0, 9.0, -2.0]), np.array([True, True, False, True]), np.array([0, 0, 0, 2]), 3)
    np.testing.assert_array_equal(out, np.array([[3, 2, 2], [np.nan, np.nan, 0], [-2, -2, 1]], np.float32))


# ---------------------------------------------------------------- time order and label delay
@pytest.mark.parametrize("delay", [0, 1, 2])
def test_unknown_labels_are_never_used(df, delay):
    d, p = as_inputs(df), 5
    hidden, flipped = df["fraud"].to_numpy().copy(), df["fraud"].to_numpy().copy()
    unknown = d["period"] >= p - delay
    hidden[unknown] = np.nan; flipped[unknown] = 1 - flipped[unknown]
    a = new_model(delay=delay).fit(y=hidden, score_period=p, **d).predict(**d)
    b = new_model(delay=delay).fit(y=flipped, score_period=p, **d).predict(**d)
    np.testing.assert_array_equal(a, b)


def test_each_neighbour_score_respects_the_delay_of_its_own_period(df):
    """Labels of period 3 become usable at period 5 (delay 1), so features of rows in periods up to 4 must not move."""
    d, y = as_inputs(df), df["fraud"].to_numpy().copy()
    changed = y.copy(); changed[d["period"] == 3] = 1 - changed[d["period"] == 3]
    F = []
    for labels in (y, changed):
        m = new_model().fit(y=labels, score_period=5, **d)
        F.append(m._augment(np.asarray(d["X"], np.float32), d["time"], d["period"], d["entities"]))
    early = d["period"] <= 4
    np.testing.assert_array_equal(F[0][early], F[1][early])
    assert not np.array_equal(F[0][~early], F[1][~early], equal_nan=True)


def test_later_transactions_do_not_change_earlier_scores(df):
    d, y, p = as_inputs(df), df["fraud"].to_numpy(), 4
    keep = d["period"] <= p
    cut = dict(X=d["X"][keep], time=d["time"][keep], period=d["period"][keep], entities={k: v[keep] for k, v in d["entities"].items()})
    a = new_model().fit(y=y, score_period=p, **d).predict(**d)
    b = new_model().fit(y=y[keep], score_period=p, **cut).predict(**cut)
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- interface
def test_rolling_equals_fit_and_predict(df):
    d, y = as_inputs(df), df["fraud"].to_numpy()
    for p, rows, score in new_model().rolling(y=y, score_periods=[3, 4, 5], **d):
        assert (d["period"][rows] == p).all()
        np.testing.assert_array_equal(score, new_model().fit(y=y, score_period=p, **d).predict(**d))


def test_holdout_is_the_latest_labelled_rows(df):
    d, y = as_inputs(df), df["fraud"].to_numpy()
    labelled = np.flatnonzero(d["period"] < 4)
    m = new_model(holdout=0.15).fit(y=y, score_period=5, **d)
    np.testing.assert_array_equal(m.holdout_rows_, labelled[-int(0.15 * len(labelled)):])
    assert len(new_model(holdout=0).fit(y=y, score_period=5, **d).holdout_rows_) == 0


def test_missing_known_labels_are_rejected(df):
    d, y = as_inputs(df), df["fraud"].to_numpy().copy()
    y[0] = np.nan
    with pytest.raises(ValueError, match="must be 0 or 1"):
        new_model().fit(y=y, score_period=5, **d)
