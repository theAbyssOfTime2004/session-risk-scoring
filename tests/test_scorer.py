"""Stream scorer: same scores whatever the batching, training and serving agree,
bad records never stop it, and a failed batch leaves no trace in account state."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from sessionrisk.history import AccountState, add_history_columns, epoch_seconds
from sessionrisk.model import load_artifact, records_to_frame, score_frame
from sessionrisk.scorer import score_messages

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def artifact():
    return load_artifact(ROOT / "models" / "model.joblib")


def _stream(n=None):
    with open(ROOT / "data" / "stream_sessions.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows[:n] if n else rows


def _messages(records):
    return [(f"{i + 1}-0", {"payload": json.dumps(r)}) for i, r in enumerate(records)]


def _run(artifact, messages, batch_size):
    states, rows = {}, []
    for i in range(0, len(messages), batch_size):
        res = score_messages(artifact, messages[i:i + batch_size], states)
        states.update(res.states)
        rows.extend(res.scored)
    return {r["session_id"]: r for r in rows}, states


def test_batching_does_not_change_results(artifact):
    """One big batch, odd-sized batches and one-by-one give identical output:
    within a batch, later sessions of an account see the earlier ones."""
    msgs = _messages(_stream(600))
    one, s_one = _run(artifact, msgs, 600)
    seven, s_seven = _run(artifact, msgs, 7)
    single, _ = _run(artifact, msgs, 1)
    assert len(one) == 600
    for sid, row in one.items():
        for other in (seven[sid], single[sid]):
            assert other["risk_score"] == row["risk_score"]
            assert other["review_score"] == row["review_score"]
            assert other["decision"] == row["decision"]
    assert {a: s.to_json() for a, s in s_one.items()} == {a: s.to_json() for a, s in s_seven.items()}


def test_serving_matches_training_replay(artifact):
    """The scorer path (score_frame, session by session) and the training path
    (add_history_columns over the whole frame) give the same tier-1 scores."""
    rows = [r for r in _stream() if epoch_seconds(r["event_ts"]) is not None]
    rows.sort(key=lambda r: (r["account_id"], epoch_seconds(r["event_ts"])))
    rows = rows[:800]
    frame, _ = records_to_frame(rows)
    accounts = [r["account_id"] for r in rows]
    ts = [epoch_seconds(r["event_ts"]) for r in rows]
    served = score_frame(artifact, frame, accounts, ts, {})["risk_score"]
    trained = artifact["tier1"].predict_proba(
        add_history_columns(frame, np.array(accounts), ts, artifact["scale_floor"]))[:, 1]
    np.testing.assert_allclose(served, trained, rtol=0, atol=1e-12)


def test_score_frame_does_not_modify_input_states(artifact):
    rec = _stream(3)
    frame, _ = records_to_frame(rec)
    accounts = [r["account_id"] for r in rec]
    before = {a: AccountState(n=7, score_n=7, score_mean=0.1) for a in accounts}
    snapshot = {a: s.to_json() for a, s in before.items()}
    out = score_frame(artifact, frame, accounts, [None] * 3, before)
    assert {a: s.to_json() for a, s in before.items()} == snapshot
    assert all(out["states"][a].n > 7 for a in accounts)


def test_bad_records_are_isolated(artifact):
    good = _stream(2)
    broken = dict(good[0], session_id="broken", sensor_payload='{"accel": {"mean"',
                  handshake_ms="N/A", retry_count="-", event_ts="")
    msgs = _messages(good) + [("90-0", {"payload": "{not json"}),
                              ("91-0", {"payload": json.dumps({"account_id": "x"})}),
                              ("92-0", {"payload": json.dumps(broken)})]
    res = score_messages(artifact, msgs, {})
    by_id = {r["session_id"]: r for r in res.scored}
    assert set(by_id) == {good[0]["session_id"], good[1]["session_id"], "broken"}
    assert len(res.dead) == 2
    assert by_id["broken"]["decision"] in ("review", "alert")      # never a silent pass
    assert set(by_id["broken"]["issues"]) >= {"bad_event_ts"}


def test_cold_start_and_missing_account(artifact):
    rec = dict(_stream(1)[0], account_id="")
    res = score_messages(artifact, _messages([rec]), {})
    row = res.scored[0]
    assert row["account_prior_sessions"] == 0
    assert row["account_prior_mean_score"] is None
    assert row["reason"] != "unusual_for_account"     # a first session is never routed to tier 2
    assert res.states == {}                           # nothing to remember without an account


def test_contributions_add_up_to_the_score(artifact):
    """Explanations are exact: contributions + intercept + coef.center = log-odds."""
    from sessionrisk.model import contributions
    rec = _stream(300)
    frame, _ = records_to_frame(rec)
    res = score_frame(artifact, frame, [r["account_id"] for r in rec],
                      [epoch_seconds(r["event_ts"]) for r in rec], {})
    for tier in ("tier1", "tier2"):
        C, _, _ = contributions(artifact, tier, res["features"])
        clf = artifact[tier].named_steps["clf"]
        logit = C.sum(axis=1) + clf.intercept_[0] + clf.coef_[0] @ artifact["explain_center"][tier]
        np.testing.assert_allclose(logit, artifact[tier].decision_function(res["features"]), atol=1e-9)


def test_flagged_sessions_say_why(artifact):
    rows, _ = _run(artifact, _messages(_stream()), 64)
    for r in rows.values():
        if r["decision"] == "pass":
            assert r["top_reasons"] == []
        else:
            assert 1 <= len(r["top_reasons"]) <= 3 and all(isinstance(t, str) for t in r["top_reasons"])
    tier2 = [r for r in rows.values() if r["reason"] == "unusual_for_account"]
    assert tier2 and any("this account's usual" in t for r in tier2 for t in r["top_reasons"])
