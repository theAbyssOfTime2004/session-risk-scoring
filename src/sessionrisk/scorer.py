"""Consumer: read sessions from the Redis Stream, score them, emit the results.

    python -m sessionrisk.scorer

Delivery and failure semantics
------------------------------
- Consumer group (XREADGROUP + XACK): any number of scorer processes can share
  the stream; each message goes to one of them.
- At-least-once: a message is acknowledged only after its result (or its
  dead-letter entry) has been written and flushed. A scorer that dies
  mid-batch leaves those messages pending; it picks them up again on restart,
  and another scorer claims them (XAUTOCLAIM) if it never comes back. Output
  can therefore contain a session twice; it is keyed by session_id so the
  reader deduplicates (see report.py).
- A bad record never stops the loop. Three levels:
    * envelope unreadable (not JSON, not an object, no session_id): cannot be
      scored or even keyed -> dead-letter stream + file, then acked.
    * fields malformed (bad timestamp, truncated sensor JSON, text in a
      number column): still scored, the problems are listed in `issues`. If
      a feature the model relies on heavily is missing, the score is not
      trustworthy (the imputed value looks "normal"), so the decision is
      "review" instead of "pass".
    * anything unexpected while scoring a batch: the batch is retried one
      record at a time, and only the record that fails is dead-lettered.
- The model is loaded and checked before the scorer joins the group. If it
  cannot be loaded, the process exits non-zero without consuming anything, so
  no message is lost; they wait in the stream for a scorer that works.

Account state
-------------
The model compares each session with its account's earlier sessions
(history.py), so the scorer keeps one small state per account in a Redis hash.
For each batch: read the states of the accounts in it, score in arrival order,
write the results, then save the new states AND acknowledge the messages in a
single Redis transaction. A crash before that transaction leaves both the
state and the messages untouched, so the redelivered batch is scored exactly
as the first time; a crash after it has nothing left to redo. A session is
therefore never counted twice in its account's history.

History needs an account's sessions in order. One scorer reads the stream in
order. With several scorers, two sessions of the same account could be scored
at the same time against the same state; at larger scale the stream would be
partitioned by account_id (one partition per consumer), see README.
"""

from __future__ import annotations

import json
import logging
import signal
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import redis

from .config import Config
from .history import AccountState, epoch_seconds
from .model import load_artifact, records_to_frame, score_frame, top_reasons

log = logging.getLogger("scorer")

# If any of these is missing the score is unreliable: they carry most of the
# model's weight and, unlike sensor_consistency, never went missing in
# training, so there is no missing-indicator to tell the model a value was
# imputed. (notebooks/eda_and_feature_rationale.ipynb, section 7)
CRITICAL_FEATURES = ("handshake_ms", "retry_count", "payload_sensor_count")


@dataclass
class BatchResult:
    scored: list[dict] = field(default_factory=list)
    dead: list[dict] = field(default_factory=list)
    states: dict = field(default_factory=dict)   # account_id -> updated AccountState

# Sessions without an account_id get a throwaway state: scored without history,
# never saved (they cannot be linked to any other session).
_NO_ACCOUNT = "\x00no-account:"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _dead(stream_id: str, fields: dict, error: str) -> dict:
    return {"stream_id": stream_id, "error": error, "raw": fields.get("payload"),
            "dead_lettered_at": _now_iso()}


def decode(stream_id: str, fields: dict) -> tuple[dict | None, dict | None]:
    """Stream message -> (record, None) or (None, dead-letter entry)."""
    raw = fields.get("payload")
    if raw is None:
        return None, _dead(stream_id, fields, "message has no payload field")
    try:
        record = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return None, _dead(stream_id, fields, f"payload is not valid JSON: {exc}")
    if not isinstance(record, dict):
        return None, _dead(stream_id, fields, "payload is not a JSON object")
    if not str(record.get("session_id") or "").strip():
        return None, _dead(stream_id, fields, "record has no session_id")
    return record, None


def score_messages(artifact: dict, messages: list[tuple[str, dict]], states: dict) -> BatchResult:
    """Score a batch of (stream_id, fields) messages in order. Never raises.

    `states` holds the current AccountState of (at least) the accounts in the
    batch; it is not modified. The updated states are returned in the result.
    """
    out = BatchResult()
    good: list[tuple[str, dict, dict]] = []
    for stream_id, fields in messages:
        record, dead = decode(stream_id, fields)
        if dead:
            out.dead.append(dead)
        else:
            good.append((stream_id, fields, record))
    if not good:
        return out
    try:
        rows, new = _score(artifact, good, states)
        out.scored.extend(rows)
        out.states.update(new)
    except Exception:  # noqa: BLE001 - isolate the bad record, never stop the loop
        log.exception("batch of %d failed; retrying record by record", len(good))
        current = dict(states)
        for item in good:
            try:
                rows, new = _score(artifact, [item], current)
            except Exception as exc:  # noqa: BLE001
                out.dead.append(_dead(item[0], item[1], f"scoring failed: {exc!r}"))
                continue
            current.update(new)
            out.scored.extend(rows)
            out.states.update(new)
    return out


def account_key(stream_id: str, record: dict) -> str:
    acct = str(record.get("account_id") or "").strip()
    return acct or _NO_ACCOUNT + stream_id


def _score(artifact: dict, items: list[tuple[str, dict, dict]], states: dict) -> tuple[list[dict], dict]:
    frame, issues = records_to_frame([rec for _, _, rec in items])
    accounts = [account_key(sid, rec) for sid, _, rec in items]
    timestamps = [epoch_seconds(rec.get("event_ts")) for _, _, rec in items]
    res = score_frame(artifact, frame, accounts, timestamps, states)
    degraded = frame[list(CRITICAL_FEATURES)].isna().any(axis=1).to_numpy()
    decisions = []
    for i in range(len(items)):
        if res["tier1"][i]:
            decisions.append(("alert", "risk"))
        elif degraded[i]:
            decisions.append(("review", "unreliable_input"))
        elif res["tier2"][i]:
            decisions.append(("review", "unusual_for_account"))
        else:
            decisions.append(("pass", ""))
    # Why: the features that pushed up the score of the tier that decided.
    explained = {}
    for tier, reason in (("tier1", "risk"), ("tier2", "unusual_for_account")):
        rows = [i for i, (_, r) in enumerate(decisions) if r == reason]
        explained.update(zip(rows, top_reasons(artifact, tier, res["features"].iloc[rows])))
    now_ms = time.time() * 1000
    results = []
    for i, (stream_id, fields, rec) in enumerate(items):
        decision, reason = decisions[i]
        why = explained.get(i, [])
        if reason == "unreliable_input":
            why = [f"unreadable input: {issue}" for issue in issues[i]]
        sent = fields.get("sent_at_ms")
        try:
            latency = round(now_ms - float(sent), 1)
        except (TypeError, ValueError):
            latency = None
        prior = res["prior_mean"][i]
        results.append({
            "session_id": str(rec["session_id"]).strip(),
            "account_id": rec.get("account_id"),
            "event_ts": rec.get("event_ts") or None,
            "risk_score": round(float(res["risk_score"][i]), 6),
            "decision": decision,
            "reason": reason,
            "review_score": round(float(res["review_score"][i]), 6),
            "top_reasons": why,
            "account_prior_sessions": int(round(np.expm1(res["history_n"][i]))),
            "account_prior_mean_score": None if np.isnan(prior) else round(float(prior), 4),
            "issues": issues[i],
            "stream_id": stream_id,
            "scored_at": _now_iso(),
            "latency_ms": latency,
            "model_trained_at": artifact["trained_at"],
        })
    new_states = {a: st for a, st in res["states"].items() if not a.startswith(_NO_ACCOUNT)}
    return results, new_states


class JsonlSink:
    """Append-only JSON-lines file, flushed after every batch.

    One file per consumer, so several scorers never write the same file.
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = open(path, "a", encoding="utf-8")

    def write(self, rows: list[dict]) -> None:
        if rows:
            self._fh.write("".join(json.dumps(r) + "\n" for r in rows))
            self._fh.flush()

    def close(self) -> None:
        self._fh.close()


class Scorer:
    def __init__(self, cfg: Config, artifact: dict, r: redis.Redis):
        self.cfg, self.artifact, self.r = cfg, artifact, r
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in cfg.consumer)
        self.scored_sink = JsonlSink(cfg.output_dir / f"scored-{safe}.jsonl")
        self.dead_sink = JsonlSink(cfg.output_dir / f"dead_letter-{safe}.jsonl")
        self.running = True
        self.counts: Counter = Counter()
        self.latencies: deque = deque(maxlen=2000)
        self._last_log = time.monotonic()
        self._last_claim = 0.0
        self._claim_cursor = "0-0"

    # --- broker -----------------------------------------------------------
    def ensure_group(self) -> None:
        try:
            self.r.xgroup_create(self.cfg.stream_key, self.cfg.group, id="0", mkstream=True)
            log.info("created consumer group %r on %r", self.cfg.group, self.cfg.stream_key)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def read(self, start_id: str) -> list[tuple[str, dict]]:
        resp = self.r.xreadgroup(self.cfg.group, self.cfg.consumer, {self.cfg.stream_key: start_id},
                                 count=self.cfg.batch_size, block=self.cfg.block_ms)
        return resp[0][1] if resp else []

    def claim_abandoned(self) -> list[tuple[str, dict]]:
        """Take over messages another consumer read but never acknowledged.

        Scans the pending list in batch-sized steps. While the scan is in
        progress (cursor not back at 0-0) it continues on the next loop
        iteration; once complete it waits claim_idle before scanning again.
        """
        scanning = self._claim_cursor != "0-0"
        if not scanning and time.monotonic() - self._last_claim < self.cfg.claim_idle_ms / 1000:
            return []
        self._last_claim = time.monotonic()
        self._claim_cursor, claimed, deleted = self.r.xautoclaim(
            self.cfg.stream_key, self.cfg.group, self.cfg.consumer,
            min_idle_time=self.cfg.claim_idle_ms, start_id=self._claim_cursor,
            count=self.cfg.batch_size)
        if deleted:
            self.r.xack(self.cfg.stream_key, self.cfg.group, *deleted)
        claimed = [(i, f) for i, f in claimed if f]
        if claimed:
            log.warning("claimed %d messages abandoned by another consumer", len(claimed))
        return claimed

    # --- processing -------------------------------------------------------
    def load_states(self, messages: list[tuple[str, dict]]) -> dict:
        accounts = []
        for stream_id, fields in messages:
            record, _ = decode(stream_id, fields)
            if record is not None:
                accounts.append(account_key(stream_id, record))
        accounts = [a for a in dict.fromkeys(accounts) if not a.startswith(_NO_ACCOUNT)]
        if not accounts:
            return {}
        raw = self.r.hmget(self.cfg.state_key, accounts)
        return {a: AccountState.from_json(v) for a, v in zip(accounts, raw)}

    def handle(self, messages: list[tuple[str, dict]]) -> None:
        result = score_messages(self.artifact, messages, self.load_states(messages))
        self.scored_sink.write(result.scored)
        if result.dead:
            self.dead_sink.write(result.dead)
        # Results are on disk. Now, atomically: dead letters, new account
        # states, and the acknowledgement (at-least-once for output rows,
        # exactly-once for account history).
        pipe = self.r.pipeline(transaction=True)
        for d in result.dead:
            pipe.xadd(self.cfg.dead_letter_key, {k: json.dumps(v) for k, v in d.items()},
                      maxlen=self.cfg.stream_maxlen, approximate=True)
        if result.states:
            pipe.hset(self.cfg.state_key, mapping={a: st.to_json() for a, st in result.states.items()})
        pipe.xack(self.cfg.stream_key, self.cfg.group, *[i for i, _ in messages])
        pipe.execute()
        self.counts["messages"] += len(messages)
        self.counts["dead"] += len(result.dead)
        for row in result.scored:
            self.counts[row["decision"]] += 1
            if row["reason"] == "unusual_for_account":
                self.counts["unusual_for_account"] += 1
            if row["issues"]:
                self.counts["with_issues"] += 1
            if row["latency_ms"] is not None:
                self.latencies.append(row["latency_ms"])

    def log_progress(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_log < self.cfg.log_every_s:
            return
        self._last_log = now
        lag = None
        try:
            for g in self.r.xinfo_groups(self.cfg.stream_key):
                if g["name"] == self.cfg.group:
                    lag = g.get("lag")
        except redis.RedisError:
            pass
        lat = np.array(self.latencies) if self.latencies else None
        c = self.counts
        log.info("processed=%d pass=%d alert=%d review=%d (unusual_for_account=%d) dead=%d "
                 "with_issues=%d lag=%s latency_ms p50=%s p95=%s",
                 c["messages"], c["pass"], c["alert"], c["review"], c["unusual_for_account"], c["dead"],
                 c["with_issues"], lag,
                 None if lat is None else round(float(np.percentile(lat, 50)), 1),
                 None if lat is None else round(float(np.percentile(lat, 95)), 1))

    def run(self) -> None:
        self.ensure_group()
        # "0" first: re-deliver what this consumer read before a crash and
        # never acknowledged. Then ">" for new messages.
        start_id = "0"
        while self.running:
            try:
                messages = self.read(start_id)
                if start_id == "0" and not messages:
                    start_id = ">"
                    continue
                messages += self.claim_abandoned()
                if messages:
                    self.handle(messages)
                self.log_progress()
            except redis.ConnectionError as exc:
                # Broker blip: nothing was acknowledged, so nothing is lost.
                log.error("lost connection to redis (%s); retrying in 2s", exc)
                time.sleep(2)
        self.log_progress(force=True)
        self.scored_sink.close()
        self.dead_sink.close()
        log.info("stopped cleanly")

    def stop(self, *_):
        log.info("shutdown requested; finishing current batch")
        self.running = False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config()
    try:
        artifact = load_artifact(cfg.model_path)
    except Exception as exc:  # noqa: BLE001
        log.critical("cannot load model from %s: %s. Not consuming; messages stay queued.",
                     cfg.model_path, exc)
        return 2
    t = artifact["thresholds"]
    log.info("loaded model trained %s (tier1 %.3f, tier2 %.3f, route %.2f)",
             artifact["trained_at"], t["tier1"], t["tier2"], t["route"])

    from .replay import connect
    scorer = Scorer(cfg, artifact, connect(cfg.redis_url))
    signal.signal(signal.SIGTERM, scorer.stop)
    signal.signal(signal.SIGINT, scorer.stop)
    log.info("consumer %r in group %r reading %r", cfg.consumer, cfg.group, cfg.stream_key)
    scorer.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
