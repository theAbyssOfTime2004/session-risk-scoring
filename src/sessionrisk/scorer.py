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
from .model import load_artifact, records_to_frame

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


def score_messages(artifact: dict, messages: list[tuple[str, dict]]) -> BatchResult:
    """Score a batch of (stream_id, fields) messages. Never raises."""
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
        out.scored.extend(_score(artifact, good))
    except Exception:  # noqa: BLE001 - isolate the bad record, never stop the loop
        log.exception("batch of %d failed; retrying record by record", len(good))
        for item in good:
            try:
                out.scored.extend(_score(artifact, [item]))
            except Exception as exc:  # noqa: BLE001
                out.dead.append(_dead(item[0], item[1], f"scoring failed: {exc!r}"))
    return out


def _score(artifact: dict, items: list[tuple[str, dict, dict]]) -> list[dict]:
    frame, issues = records_to_frame([rec for _, _, rec in items])
    scores = artifact["pipeline"].predict_proba(frame)[:, 1]
    if not np.all(np.isfinite(scores)):
        raise ValueError("model returned a non-finite score")
    threshold = artifact["threshold"]
    degraded = frame[list(CRITICAL_FEATURES)].isna().any(axis=1).to_numpy()
    now_ms = time.time() * 1000
    results = []
    for (stream_id, fields, rec), score, rec_issues, is_degraded in zip(items, scores, issues, degraded):
        if score >= threshold:
            decision = "alert"
        elif is_degraded:
            decision = "review"
        else:
            decision = "pass"
        sent = fields.get("sent_at_ms")
        try:
            latency = round(now_ms - float(sent), 1)
        except (TypeError, ValueError):
            latency = None
        results.append({
            "session_id": str(rec["session_id"]).strip(),
            "account_id": rec.get("account_id"),
            "event_ts": rec.get("event_ts") or None,
            "risk_score": round(float(score), 6),
            "decision": decision,
            "issues": rec_issues,
            "stream_id": stream_id,
            "scored_at": _now_iso(),
            "latency_ms": latency,
            "model_trained_at": artifact["trained_at"],
        })
    return results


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
    def handle(self, messages: list[tuple[str, dict]]) -> None:
        result = score_messages(self.artifact, messages)
        self.scored_sink.write(result.scored)
        if result.dead:
            self.dead_sink.write(result.dead)
            pipe = self.r.pipeline(transaction=False)
            for d in result.dead:
                pipe.xadd(self.cfg.dead_letter_key, {k: json.dumps(v) for k, v in d.items()},
                          maxlen=self.cfg.stream_maxlen, approximate=True)
            pipe.execute()
        # Acknowledge only once results are durably written (at-least-once).
        self.r.xack(self.cfg.stream_key, self.cfg.group, *[i for i, _ in messages])
        self.counts["messages"] += len(messages)
        self.counts["dead"] += len(result.dead)
        for row in result.scored:
            self.counts[row["decision"]] += 1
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
        log.info("processed=%d pass=%d alert=%d review=%d dead=%d with_issues=%d lag=%s "
                 "latency_ms p50=%s p95=%s",
                 c["messages"], c["pass"], c["alert"], c["review"], c["dead"], c["with_issues"], lag,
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
    log.info("loaded model trained %s (threshold %.3f)", artifact["trained_at"], artifact["threshold"])

    from .replay import connect
    scorer = Scorer(cfg, artifact, connect(cfg.redis_url))
    signal.signal(signal.SIGTERM, scorer.stop)
    signal.signal(signal.SIGINT, scorer.stop)
    log.info("consumer %r in group %r reading %r", cfg.consumer, cfg.group, cfg.stream_key)
    scorer.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
