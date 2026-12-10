"""Runtime configuration, read from environment variables.

Every value has a default that works inside docker-compose. Nothing here is
specific to one machine: hosts, paths and rates can all be overridden.
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Config:
    """Read at construction time, so a test or process can set env vars first."""

    # Broker
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    stream_key: str = field(default_factory=lambda: _env("STREAM_KEY", "sessions"))
    dead_letter_key: str = field(default_factory=lambda: _env("DEAD_LETTER_KEY", "sessions:dead"))
    state_key: str = field(default_factory=lambda: _env("STATE_KEY", "sessions:account_state"))
    group: str = field(default_factory=lambda: _env("CONSUMER_GROUP", "scorers"))
    consumer: str = field(default_factory=lambda: _env("CONSUMER_NAME", socket.gethostname()))
    stream_maxlen: int = field(default_factory=lambda: int(_env("STREAM_MAXLEN", "1000000")))

    # Producer
    input_path: Path = field(default_factory=lambda: Path(_env("INPUT_PATH", str(ROOT / "data" / "stream_sessions.csv"))))
    replay_rate: float = field(default_factory=lambda: float(_env("REPLAY_RATE", "200")))  # records/s, 0 = as fast as possible

    # Scorer
    model_path: Path = field(default_factory=lambda: Path(_env("MODEL_PATH", str(ROOT / "models" / "model.joblib"))))
    output_dir: Path = field(default_factory=lambda: Path(_env("OUTPUT_DIR", str(ROOT / "output"))))
    batch_size: int = field(default_factory=lambda: int(_env("BATCH_SIZE", "64")))
    block_ms: int = field(default_factory=lambda: int(_env("BLOCK_MS", "1000")))
    claim_idle_ms: int = field(default_factory=lambda: int(_env("CLAIM_IDLE_MS", "30000")))
    log_every_s: float = field(default_factory=lambda: float(_env("LOG_EVERY_S", "5")))
