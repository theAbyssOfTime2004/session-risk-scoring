"""Producer: replay stream_sessions.csv into a Redis Stream, in file order.

    python -m sessionrisk.replay

This stands in for the clients that send sessions in production, so it does
NOT validate or clean anything: each CSV row is sent exactly as it is, as JSON
of column -> raw string, malformed rows included. Cleaning is the scorer's job.

The file is already ordered by event_ts. It is replayed at REPLAY_RATE records
per second (0 = as fast as possible) rather than at real event-time spacing,
which would take two months.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
import time

import redis

from .config import Config

log = logging.getLogger("replay")


def connect(url: str, attempts: int = 30) -> redis.Redis:
    """Connect, retrying while the broker is still starting."""
    for i in range(attempts):
        try:
            r = redis.Redis.from_url(url, decode_responses=True)
            r.ping()
            return r
        except redis.ConnectionError as exc:
            log.warning("redis not reachable (%s), retry %d/%d", exc, i + 1, attempts)
            time.sleep(1)
    raise SystemExit(f"could not connect to {url}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = Config()
    r = connect(cfg.redis_url)
    interval = 1.0 / cfg.replay_rate if cfg.replay_rate > 0 else 0.0
    log.info("replaying %s into stream %r at %s rec/s", cfg.input_path, cfg.stream_key,
             cfg.replay_rate or "max")

    sent = 0
    started = time.monotonic()
    pipe = r.pipeline(transaction=False)
    with open(cfg.input_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pipe.xadd(cfg.stream_key,
                      {"payload": json.dumps(row), "sent_at_ms": str(int(time.time() * 1000))},
                      maxlen=cfg.stream_maxlen, approximate=True)
            sent += 1
            if interval:
                pipe.execute()
                # Pace against the start time so per-record overhead does not accumulate.
                delay = started + sent * interval - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            elif sent % 500 == 0:
                pipe.execute()
            if sent % 1000 == 0:
                log.info("sent %d records", sent)
    pipe.execute()
    elapsed = time.monotonic() - started
    log.info("done: sent %d records in %.1fs (%.0f rec/s)", sent, elapsed, sent / max(elapsed, 1e-9))
    return 0


if __name__ == "__main__":
    sys.exit(main())
