"""Feature engineering shared by training and the streaming scorer.

Everything here works on ONE raw record at a time: a dict of column name ->
raw string, exactly what a CSV row or a stream message looks like. Training
calls the same `extract_features` on every row, so the features the model was
trained on and the features it is scored on come from the same code path.

`extract_features` never raises on bad input. A field that cannot be parsed
becomes NaN (imputed later by the model pipeline), and the problem is recorded
in the returned `issues` list so the caller can log it or flag the record.

The data analysis behind each choice below is in
notebooks/eda_and_feature_rationale.ipynb (section numbers given inline).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

# --- Vocabularies learnt from the training file -----------------------------

SENSORS = ("accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot")

PERMISSIONS = (
    "accounts", "camera", "contacts", "loc.coarse", "loc.fine",
    "net.state", "phone.state", "sms", "storage.read", "wifi.state",
)

# Raw numeric columns used as-is (after coercion to float).
# Deliberately excluded:
#   noise_a/b/c  - named as noise; noise_a looks predictive overall but only
#                  because its value tracks the account, and it carries no
#                  signal within accounts (notebook section 2)
#   hour_of_day  - disagrees with event_ts for 96% of rows, with 22-24 different
#                  offsets inside each account, so it is not a usable local-time
#                  hour. The hour is re-derived from event_ts instead (section 2).
NUMERIC_COLUMNS = (
    "handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
    "scan_duration_ms", "visible_network_count", "battery_level",
    "storage_free_ratio", "ram_used_ratio", "process_count", "step_ratio",
)

CATEGORICAL_COLUMNS = ("connection_type", "os_family", "app_build_channel")

# client_ua comes in three spellings of the same information:
#   GCApp/4.8.1 (os_a; build=stable)
#   gcapp-4.0.8-STABLE os_a
#   OS_A GCApp v4.8.1 [stable]
_UA_PATTERNS = (
    ("slash", re.compile(
        r"^GCApp/(?P<ver>\d+\.\d+\.\d+) \((?P<os>\w+); build=(?P<ch>\w+)\)$", re.I)),
    ("dash", re.compile(
        r"^gcapp-(?P<ver>\d+\.\d+\.\d+)-(?P<ch>\w+) (?P<os>\w+)$", re.I)),
    ("bracket", re.compile(
        r"^(?P<os>\w+) GCApp v(?P<ver>\d+\.\d+\.\d+) \[(?P<ch>\w+)\]$", re.I)),
)
UA_FORMATS = tuple(name for name, _ in _UA_PATTERNS) + ("unknown",)


@dataclass
class Features:
    numeric: dict[str, float] = field(default_factory=dict)
    categorical: dict[str, str] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


# --- Small helpers ----------------------------------------------------------

NAN = float("nan")


def _is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def to_float(value) -> float:
    """Coerce a raw value to float; anything unparseable becomes NaN."""
    if _is_blank(value):
        return NAN
    try:
        out = float(value)
    except (TypeError, ValueError):
        return NAN
    return out if math.isfinite(out) else NAN


# --- Per-column feature extractors ------------------------------------------

def parse_timestamp(raw_ts) -> datetime | None:
    """ISO-8601 string -> timezone-aware UTC datetime, or None if unusable."""
    if _is_blank(raw_ts):
        return None
    try:
        ts = datetime.fromisoformat(str(raw_ts).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def timestamp_features(raw_ts, out: Features) -> None:
    """UTC hour as a cyclic pair, a night flag and day of week.

    Suspicious sessions are about twice as common between 20:00 and 07:59
    UTC as during the day, so these looked promising. The hour is encoded as
    sin/cos so that 23h and 0h are neighbours for a linear model. model.py
    nevertheless leaves the hour features out; see EXCLUDED_FROM_MODEL there.
    """
    ts = parse_timestamp(raw_ts)
    if ts is None:
        out.issues.append("bad_event_ts")
        for name in ("ts_hour_sin", "ts_hour_cos", "ts_is_night",
                     "ts_dow_sin", "ts_dow_cos"):
            out.numeric[name] = NAN
        out.numeric["ts_missing"] = 1.0
        return
    hour = ts.hour + ts.minute / 60.0
    out.numeric["ts_hour_sin"] = math.sin(2 * math.pi * hour / 24)
    out.numeric["ts_hour_cos"] = math.cos(2 * math.pi * hour / 24)
    out.numeric["ts_is_night"] = float(ts.hour >= 20 or ts.hour < 8)
    dow = ts.weekday()
    out.numeric["ts_dow_sin"] = math.sin(2 * math.pi * dow / 7)
    out.numeric["ts_dow_cos"] = math.cos(2 * math.pi * dow / 7)
    out.numeric["ts_missing"] = 0.0


def sensor_features(raw_payload, out: Features) -> None:
    """Which sensors reported, how many samples, and how much they varied.

    Suspicious sessions report fewer sensors and markedly lower variance
    (a static or emulated device produces flat readings). Per-sensor means
    carry no signal and are summarised, not used one by one.
    """
    payload = None
    if not _is_blank(raw_payload):
        try:
            payload = json.loads(raw_payload)
        except (TypeError, ValueError):
            payload = None
    if not isinstance(payload, dict):
        out.issues.append("bad_sensor_payload")
        payload = None

    names = [f"payload_has_{s}" for s in SENSORS] + [f"payload_var_{s}" for s in SENSORS] + [
        "payload_sensor_count", "payload_unknown_sensor_count", "payload_n_total", "payload_n_min",
        "payload_var_mean", "payload_var_min", "payload_var_max",
        "payload_absmean_mean", "payload_missing",
    ]
    if payload is None:
        out.numeric.update({n: NAN for n in names})
        out.numeric["payload_missing"] = 1.0
        return

    variances, counts, absmeans = [], [], []
    unknown = 0
    for name, stats in payload.items():
        if name not in SENSORS:
            unknown += 1
        if not isinstance(stats, dict):
            out.issues.append("bad_sensor_entry")
            continue
        var, n, mean = to_float(stats.get("var")), to_float(stats.get("n")), to_float(stats.get("mean"))
        if not math.isnan(var):
            variances.append(var)
        if not math.isnan(n):
            counts.append(n)
        if not math.isnan(mean):
            absmeans.append(abs(mean))

    for s in SENSORS:
        stats = payload.get(s)
        out.numeric[f"payload_has_{s}"] = float(s in payload)
        out.numeric[f"payload_var_{s}"] = to_float(stats.get("var")) if isinstance(stats, dict) else NAN

    def _agg(fn, xs):
        return fn(xs) if xs else NAN

    out.numeric["payload_sensor_count"] = float(len(payload))
    out.numeric["payload_unknown_sensor_count"] = float(unknown)
    out.numeric["payload_n_total"] = float(sum(counts))
    out.numeric["payload_n_min"] = _agg(min, counts)
    out.numeric["payload_var_mean"] = _agg(lambda v: sum(v) / len(v), variances)
    out.numeric["payload_var_min"] = _agg(min, variances)
    out.numeric["payload_var_max"] = _agg(max, variances)
    out.numeric["payload_absmean_mean"] = _agg(lambda v: sum(v) / len(v), absmeans)
    out.numeric["payload_missing"] = 0.0


def permission_features(raw_perms, out: Features) -> None:
    """Multi-hot permissions plus counts.

    The number of permissions held is the strongest part of this column: the
    suspicious rate rises steadily from 0.8% (1 permission) to 23% (9).
    """
    perms = set()
    if not _is_blank(raw_perms):
        perms = {p.strip().lower() for p in str(raw_perms).split(";") if p.strip()}
    known = perms & set(PERMISSIONS)
    for p in PERMISSIONS:
        out.numeric[f"perm_{p.replace('.', '_')}"] = float(p in perms)
    out.numeric["perm_count"] = float(len(known))
    out.numeric["perm_unknown_count"] = float(len(perms - known))
    out.numeric["perm_has_location"] = float(bool(perms & {"loc.fine", "loc.coarse"}))


def client_ua_features(raw_ua, raw_os, raw_channel, out: Features) -> None:
    """Normalise the three client_ua spellings into (format, version, os, channel).

    The exact version is extracted (`ua_version`, major.minor) but model.py
    keeps it out of the model: every account uses exactly one version, so a
    model fed the version learns "which accounts were bad" rather than "what
    bad sessions look like". The os/channel spelled inside the UA are checked
    against the dedicated columns.
    """
    ua = "" if _is_blank(raw_ua) else str(raw_ua).strip()
    fmt, parsed = "unknown", None
    for name, pattern in _UA_PATTERNS:
        m = pattern.match(ua)
        if m:
            fmt, parsed = name, m
            break
    out.categorical["ua_format"] = fmt
    if parsed is None:
        out.issues.append("bad_client_ua")
        out.categorical["ua_version"] = "unknown"
        out.numeric["ua_major"] = NAN
        out.numeric["ua_os_mismatch"] = NAN
        out.numeric["ua_channel_mismatch"] = NAN
        return
    major, minor, _patch = (int(x) for x in parsed["ver"].split("."))
    out.categorical["ua_version"] = f"{major}.{minor}"
    out.numeric["ua_major"] = float(major)
    ua_os, ua_ch = parsed["os"].lower(), parsed["ch"].lower()
    os_col = "" if _is_blank(raw_os) else str(raw_os).strip().lower()
    ch_col = "" if _is_blank(raw_channel) else str(raw_channel).strip().lower()
    out.numeric["ua_os_mismatch"] = float(bool(os_col) and ua_os != os_col)
    out.numeric["ua_channel_mismatch"] = float(bool(ch_col) and ua_ch != ch_col)


# --- Entry point ------------------------------------------------------------

def extract_features(record: dict) -> Features:
    """Turn one raw session record into model features. Never raises."""
    out = Features()
    timestamp_features(record.get("event_ts"), out)
    sensor_features(record.get("sensor_payload"), out)
    permission_features(record.get("granted_permissions"), out)
    client_ua_features(record.get("client_ua"), record.get("os_family"),
                       record.get("app_build_channel"), out)

    for col in NUMERIC_COLUMNS:
        raw = record.get(col)
        val = to_float(raw)
        if math.isnan(val) and not _is_blank(raw):
            out.issues.append(f"non_numeric_{col}")
        out.numeric[col] = val

    for col in CATEGORICAL_COLUMNS:
        raw = record.get(col)
        out.categorical[col] = "missing" if _is_blank(raw) else str(raw).strip().lower()
    return out


def feature_names() -> tuple[list[str], list[str]]:
    """Stable order of every column extract_features produces."""
    f = extract_features({})
    return list(f.numeric), list(f.categorical)
