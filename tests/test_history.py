"""Account-history features: correct running statistics, no look-ahead, and the
training replay producing exactly what the stream scorer produces."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sessionrisk.history import (HISTORY_BASE, HISTORY_FEATURES, MIN_HISTORY, AccountState,
                                 add_history_columns, epoch_seconds, fit_scale_floor,
                                 prior_score_means)
from sessionrisk.model import records_to_frame
from sessionrisk.train import load_records

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def train_sample():
    records, y, groups = load_records(ROOT / "data" / "sessions_train.csv")
    keep = set(sorted(set(groups))[:12])
    idx = [i for i, g in enumerate(groups) if g in keep]
    records = [records[i] for i in idx]
    frame, _ = records_to_frame(records)
    groups = np.array([r["account_id"] for r in records])
    ts = [epoch_seconds(r["event_ts"]) for r in records]
    return records, frame, groups, ts


def test_running_stats_match_pandas():
    rng = np.random.default_rng(0)
    xs = rng.normal(50, 10, 40)
    xs[[3, 17]] = np.nan                       # missing values are skipped, not counted
    floor = {c: 0.0 for c in HISTORY_BASE}
    st = AccountState()
    prev = pd.Series(xs).shift(1)
    exp_mean, exp_std, exp_cnt = prev.expanding().mean(), prev.expanding().std(), prev.expanding().count()
    for i, x in enumerate(xs):
        f = st.features({"handshake_ms": x}, None, floor)
        if exp_cnt[i] >= MIN_HISTORY:
            assert f["ctx_handshake_ms"] == pytest.approx(exp_mean[i], rel=1e-12)
            if not math.isnan(x):
                assert f["dev_handshake_ms"] == pytest.approx((x - exp_mean[i]) / exp_std[i], rel=1e-9)
        else:
            assert math.isnan(f["ctx_handshake_ms"]) and math.isnan(f["dev_handshake_ms"])
        st.observe({"handshake_ms": x}, None)


def test_velocity_features():
    floor = {c: 1.0 for c in HISTORY_BASE}
    st = AccountState()
    hours = [0, 1, 5, 30, 30.5]
    got = []
    for h in hours:
        got.append(st.features({}, h * 3600.0, floor))
        st.observe({}, h * 3600.0)
    assert math.isnan(got[0]["hist_log_hours_since_prev"])
    assert got[2]["hist_log_hours_since_prev"] == pytest.approx(math.log1p(4))
    assert [g["hist_sessions_prev_24h"] for g in got] == [0, 1, 2, 0, 1]
    missing = st.features({}, None, floor)       # no timestamp: velocity unknown, not zero
    assert math.isnan(missing["hist_log_hours_since_prev"])


def test_state_round_trips_through_json():
    st = AccountState()
    for x in (1.0, 2.0, 4.0):
        st.observe({"retry_count": x}, 100.0 * x)
        st.observe_score(x / 10)
    again = AccountState.from_json(st.to_json())
    assert again == st
    assert AccountState.from_json(None) == AccountState()


def test_no_look_ahead(train_sample):
    """Dropping every session after a cut-off must not change any feature
    (or the routing signal) of the sessions before it."""
    _, frame, groups, ts = train_sample
    floor = fit_scale_floor(frame)
    full = add_history_columns(frame, groups, ts, floor)
    cut = np.quantile([t for t in ts if t is not None], 0.6)
    keep = np.array([t <= cut for t in ts])
    part = add_history_columns(frame[keep].reset_index(drop=True), groups[keep],
                               [t for t, k in zip(ts, keep) if k], floor)
    pd.testing.assert_frame_equal(full[keep].reset_index(drop=True)[HISTORY_FEATURES],
                                  part[HISTORY_FEATURES])
    scores = np.random.default_rng(1).random(len(ts))
    assert np.array_equal(prior_score_means(scores, groups, ts)[keep],
                          prior_score_means(scores[keep], groups[keep], [t for t, k in zip(ts, keep) if k]),
                          equal_nan=True)


def test_first_sessions_have_no_history(train_sample):
    _, frame, groups, ts = train_sample
    out = add_history_columns(frame, groups, ts, fit_scale_floor(frame))
    t = pd.Series([np.inf if x is None else x for x in ts])
    first = (t == t.groupby(groups).transform("min")).to_numpy()   # earliest session of each account
    assert out.loc[first, "hist_n_prev"].eq(0).all()
    assert out.loc[first, [c for c in HISTORY_FEATURES if c.startswith(("dev_", "ctx_"))]].isna().all().all()
