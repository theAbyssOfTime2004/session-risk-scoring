"""Per-account history: compare each session with the account's own PRIOR sessions.

The same code produces these features at training time and in the stream, so
the two cannot drift apart:

- training replays sessions_train.csv account by account in event_ts order
  through `AccountState` (`add_history_columns`);
- the stream scorer keeps one `AccountState` per account in Redis and feeds it
  each session as it arrives (scorer.py).

A session's features only ever use sessions that came before it, so nothing
from the future leaks in. Everything kept per account is a running count /
mean / variance (Welford), so the state is small and does not grow with the
number of sessions; only the timestamps of the last 24 hours are kept.

Why: notebooks/eda_and_feature_rationale.ipynb, sections 9 and 10.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .features import parse_timestamp

# Strongest per-session signals (plus two account-stable ones) whose deviation
# from the account's own past is informative.
HISTORY_BASE = (
    "handshake_ms", "sensor_consistency", "payload_var_mean", "ram_used_ratio",
    "step_ratio", "retry_count", "process_count", "storage_free_ratio",
)
MIN_HISTORY = 5          # fewer prior values than this: deviation/context are missing (cold start)
WINDOW_S = 24 * 3600     # velocity window
SCALE_FLOOR_FRACTION = 0.1

DEV_FEATURES = [f"dev_{c}" for c in HISTORY_BASE]   # (x - account mean) / account std
CTX_FEATURES = [f"ctx_{c}" for c in HISTORY_BASE]   # account mean so far
VELOCITY_FEATURES = ["hist_log_hours_since_prev", "hist_sessions_prev_24h"]
HISTORY_FEATURES = DEV_FEATURES + CTX_FEATURES + VELOCITY_FEATURES + ["hist_n_prev"]

NAN = float("nan")


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


@dataclass
class AccountState:
    """Everything remembered about one account. JSON-serialisable for Redis."""

    n: int = 0                                           # sessions seen
    count: dict = field(default_factory=dict)            # per feature: non-missing values seen
    mean: dict = field(default_factory=dict)
    m2: dict = field(default_factory=dict)               # Welford sum of squared deviations
    last_ts: float | None = None                         # epoch seconds of the latest timed session
    recent_ts: list = field(default_factory=list)        # epoch seconds within WINDOW_S of last_ts
    score_n: int = 0                                     # tier-1 scores seen
    score_mean: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw) -> "AccountState":
        return cls(**json.loads(raw)) if raw else cls()

    # --- reading (prior sessions only) -------------------------------------
    def features(self, numeric: dict, ts: float | None, scale_floor: dict) -> dict:
        """History features for a session, from the sessions seen BEFORE it."""
        out = {"hist_n_prev": math.log1p(self.n)}
        for c in HISTORY_BASE:
            k = self.count.get(c, 0)
            if k < MIN_HISTORY:
                out[f"dev_{c}"] = out[f"ctx_{c}"] = NAN
                continue
            mean = self.mean[c]
            std = max(math.sqrt(self.m2[c] / (k - 1)), scale_floor[c])
            x = numeric.get(c, NAN)
            out[f"dev_{c}"] = NAN if _nan(x) else (x - mean) / std
            out[f"ctx_{c}"] = mean
        if ts is None:
            out["hist_log_hours_since_prev"] = out["hist_sessions_prev_24h"] = NAN
        else:
            out["hist_log_hours_since_prev"] = (
                NAN if self.last_ts is None else math.log1p(max(ts - self.last_ts, 0.0) / 3600))
            out["hist_sessions_prev_24h"] = float(sum(1 for t in self.recent_ts if t >= ts - WINDOW_S))
        return out

    def prior_score_mean(self) -> float:
        return self.score_mean if self.score_n else NAN

    # --- updating ------------------------------------------------------------
    def observe(self, numeric: dict, ts: float | None) -> None:
        self.n += 1
        for c in HISTORY_BASE:
            x = numeric.get(c, NAN)
            if _nan(x):
                continue
            k = self.count.get(c, 0) + 1
            mean = self.mean.get(c, 0.0)
            delta = x - mean
            mean += delta / k
            self.count[c], self.mean[c] = k, mean
            self.m2[c] = self.m2.get(c, 0.0) + delta * (x - mean)
        if ts is not None:
            self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)
            self.recent_ts = [t for t in self.recent_ts if t >= self.last_ts - WINDOW_S] + [ts]

    def observe_score(self, score: float) -> None:
        self.score_n += 1
        self.score_mean += (score - self.score_mean) / self.score_n


def epoch_seconds(raw_ts) -> float | None:
    ts = parse_timestamp(raw_ts)
    return None if ts is None else ts.timestamp()


def fit_scale_floor(frame: pd.DataFrame) -> dict:
    """Minimum std used for deviations, so an account whose history is (nearly)
    constant does not turn a tiny change into a huge deviation. Learnt from the
    training data only."""
    return {c: float(SCALE_FLOOR_FRACTION * frame[c].astype(float).std()) for c in HISTORY_BASE}


def replay_order(accounts, timestamps) -> np.ndarray:
    """Training replay order: per account, by event_ts, ties and missing
    timestamps by file position (the stream is consumed in arrival order)."""
    ts = np.array([np.inf if t is None else t for t in timestamps], dtype=float)
    return np.lexsort((np.arange(len(ts)), ts, np.asarray(accounts)))


def add_history_columns(frame: pd.DataFrame, accounts, timestamps, scale_floor: dict) -> pd.DataFrame:
    """Return a copy of `frame` with HISTORY_FEATURES, computed by replaying the
    sessions through AccountState exactly as the stream scorer does."""
    states: dict[str, AccountState] = {}
    base = frame[list(HISTORY_BASE)].astype(float).to_numpy()
    rows = [None] * len(frame)
    for i in replay_order(accounts, timestamps):
        st = states.setdefault(accounts[i], AccountState())
        numeric = dict(zip(HISTORY_BASE, base[i]))
        rows[i] = st.features(numeric, timestamps[i], scale_floor)
        st.observe(numeric, timestamps[i])
    hist = pd.DataFrame(rows, index=frame.index, columns=HISTORY_FEATURES)
    return pd.concat([frame, hist], axis=1)


def prior_score_means(scores, accounts, timestamps) -> np.ndarray:
    """For each session, the mean tier-1 score of the account's earlier sessions
    (NaN for its first session): the routing signal for tier 2."""
    states: dict[str, AccountState] = {}
    out = np.full(len(scores), NAN)
    for i in replay_order(accounts, timestamps):
        st = states.setdefault(accounts[i], AccountState())
        out[i] = st.prior_score_mean()
        st.observe_score(float(scores[i]))
    return out
