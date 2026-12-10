"""Collect the scorer output into one inspectable file and summarise it.

    python -m sessionrisk.report [--wait] [--timeout 300]

Reads every output/scored-*.jsonl and output/dead_letter-*.jsonl (one per
scorer process), deduplicates by session_id (delivery is at-least-once, so a
session can appear twice after a crash), and writes output/scored.csv.

--wait polls until every row of the input file is accounted for (scored or
dead-lettered), which is how `make run` knows the replay has been consumed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .config import Config

CSV_COLUMNS = ["session_id", "account_id", "event_ts", "risk_score", "decision", "reason",
               "top_reasons", "review_score", "account_prior_sessions", "account_prior_mean_score", "issues",
               "latency_ms", "scored_at"]


def _read_jsonl(paths) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass  # a line cut short by a crash mid-write
    return rows


def collect(output_dir: Path) -> tuple[dict, dict, int]:
    raw_scored = _read_jsonl(sorted(output_dir.glob("scored-*.jsonl")))
    scored = {}
    for r in raw_scored:  # keep the latest result per session
        prev = scored.get(r["session_id"])
        if prev is None or r["scored_at"] >= prev["scored_at"]:
            scored[r["session_id"]] = r
    dead = {d["stream_id"]: d for d in _read_jsonl(sorted(output_dir.glob("dead_letter-*.jsonl")))}
    return scored, dead, len(raw_scored)


def count_input_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true", help="wait until the whole input is consumed")
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()
    cfg = Config()

    expected = count_input_rows(cfg.input_path)
    deadline = time.monotonic() + args.timeout
    while True:
        scored, dead, raw = collect(cfg.output_dir)
        done = len(scored) + len(dead)
        if not args.wait or done >= expected:
            break
        if time.monotonic() > deadline:
            print(f"timed out after {args.timeout:.0f}s with {done}/{expected} records processed; "
                  "check `make logs`", file=sys.stderr)
            return 1
        print(f"waiting: {done}/{expected} records processed", flush=True)
        time.sleep(2)

    out = cfg.output_dir / "scored.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(scored.values(), key=lambda r: (r.get("event_ts") or "", r["session_id"])):
            w.writerow({**r, "issues": ";".join(r.get("issues") or []),
                        "top_reasons": " | ".join(r.get("top_reasons") or [])})

    decisions = Counter(r["decision"] for r in scored.values())
    lat = np.array([r["latency_ms"] for r in scored.values() if r.get("latency_ms") is not None])
    print(f"\ninput rows:        {expected}")
    print(f"scored sessions:   {len(scored)}  (duplicates from redelivery dropped: {raw - len(scored)})")
    print(f"dead-lettered:     {len(dead)}")
    reasons = Counter(r.get("reason") for r in scored.values() if r["decision"] == "review")
    print("decisions:         " + ", ".join(f"{k}={decisions[k]}" for k in ("pass", "alert", "review")))
    print("review reasons:    " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())))
    alerted_accounts = {r["account_id"] for r in scored.values() if r["decision"] == "alert"}
    unusual = [r for r in scored.values() if r.get("reason") == "unusual_for_account"]
    print(f"accounts with alerts: {len(alerted_accounts)}; "
          f"accounts with an unusual_for_account review: {len({r['account_id'] for r in unusual})}")
    print(f"with field issues: {sum(1 for r in scored.values() if r.get('issues'))}")
    if lat.size:
        print(f"end-to-end latency ms: p50={np.percentile(lat, 50):.1f} "
              f"p95={np.percentile(lat, 95):.1f} p99={np.percentile(lat, 99):.1f}")
    print(f"\nwrote {out}")
    flagged = [r for r in scored.values() if r["decision"] != "pass"]
    if flagged:
        print("\nhighest-risk sessions:")
        for r in sorted(flagged, key=lambda r: -r["risk_score"])[:5]:
            print(f"  {r['session_id']}  score={r['risk_score']:.3f}  {r['decision']}")
            for why in r.get("top_reasons") or []:
                print(f"      - {why}")
        reviews = [r for r in flagged if r.get("reason") == "unreliable_input"]
        if reviews:
            print("\nsent to review (score unreliable, key field missing):")
            for r in reviews:
                print(f"  {r['session_id']}  score={r['risk_score']:.3f}  issues={','.join(r['issues'])}")
    if unusual:
        print("\nhighest unusual_for_account reviews (tier 2: normal account, session unlike its history):")
        for r in sorted(unusual, key=lambda r: -r["review_score"])[:5]:
            print(f"  {r['session_id']}  {r['account_id']}  review_score={r['review_score']:.3f}  "
                  f"risk_score={r['risk_score']:.3f}  prior_sessions={r['account_prior_sessions']}")
            for why in r.get("top_reasons") or []:
                print(f"      - {why}")
    for d in dead.values():
        print(f"\ndead-letter {d['stream_id']}: {d['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
