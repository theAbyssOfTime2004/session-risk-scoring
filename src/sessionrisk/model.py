"""Model definition, feature matrix construction, two-tier scoring and artifact I/O.

Two models, both logistic regression on the session features plus the
account-history features (history.py):

- tier 1, trained on every account: the risk score. A session at or above its
  threshold is an alert. It mostly recognises accounts that behave like the
  few persistently suspicious ones.
- tier 2, trained only on mostly-normal accounts: a specialist for the rare
  suspicious session inside an otherwise normal account. It is consulted only
  for sessions tier 1 did not alert on, in accounts whose earlier sessions
  looked normal to tier 1, and sends its top ~1% to review.

The artifact is a single joblib file holding both fitted pipelines plus
everything the scorer needs to use them correctly (feature lists, thresholds,
the history scale floor, library versions). Training writes it; the stream
scorer only reads. `score_frame` is the one scoring routine both use.
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import extract_features, feature_names
from .history import HISTORY_BASE, HISTORY_FEATURES, AccountState

ARTIFACT_VERSION = 2

# Tier 2 routing and budget (notebook section 10).
ROUTE_THRESHOLD = 0.2    # account's mean tier-1 score so far must be below this
REVIEW_BUDGET = 0.01     # tier 2 threshold is set to review about 1% of sessions

ALL_NUMERIC, ALL_CATEGORICAL = feature_names()

# Features that extract_features produces but the model does not use, and why.
# Each decision is backed by data analysis in
# notebooks/eda_and_feature_rationale.ipynb (sections 3.3, 3.4 and 5) and by an
# experiment in train.py, whose results are in reports/evaluation.md.
EXCLUDED_FROM_MODEL = {
    # Account identity proxies: they separate accounts, not sessions, so they
    # look predictive on a random split and do not transfer to new accounts.
    "ua_version": "one version per account; learns account identity",
    "ua_major": "one version per account; learns account identity",
    "ua_format": "UA spelling; no within-account signal, removing it does not hurt",
    "ts_hour_sin": "night effect is between accounts, not within them",
    "ts_hour_cos": "night effect is between accounts, not within them",
    "ts_is_night": "night effect is between accounts, not within them",
    "ts_dow_sin": "no signal",
    "ts_dow_cos": "no signal",
    "ts_missing": "only meaningful together with the timestamp features",
    # Constant in the training data: nothing to learn. Kept as data-quality
    # flags on the scored output instead.
    "ua_os_mismatch": "constant in training data; output diagnostic",
    "ua_channel_mismatch": "constant in training data; output diagnostic",
    "payload_unknown_sensor_count": "constant in training data; output diagnostic",
    "perm_unknown_count": "constant in training data; output diagnostic",
}

NUMERIC_FEATURES = [c for c in ALL_NUMERIC if c not in EXCLUDED_FROM_MODEL]
CATEGORICAL_FEATURES = [c for c in ALL_CATEGORICAL if c not in EXCLUDED_FROM_MODEL]
MODEL_NUMERIC = NUMERIC_FEATURES + HISTORY_FEATURES   # what both tiers are trained on


def mostly_normal_accounts(y, groups) -> np.ndarray:
    """Row mask: sessions of accounts where at most half the sessions are
    suspicious. The tier-2 specialist is trained on these rows only."""
    return pd.Series(np.asarray(y)).groupby(np.asarray(groups)).transform("mean").to_numpy() <= 0.5


def records_to_frame(records) -> tuple[pd.DataFrame, list[list[str]]]:
    """Raw records (dicts of strings) -> frame of ALL extracted features, per-record issues.

    The model pipeline selects its own columns, so extra columns are harmless.
    """
    rows, issues = [], []
    for rec in records:
        f = extract_features(rec)
        rows.append({**f.numeric, **f.categorical})
        issues.append(f.issues)
    frame = pd.DataFrame(rows, columns=ALL_NUMERIC + ALL_CATEGORICAL)
    return frame, issues


def build_pipeline(kind: str = "logreg", numeric=None, categorical=None) -> Pipeline:
    numeric = list(NUMERIC_FEATURES if numeric is None else numeric)
    categorical = list(CATEGORICAL_FEATURES if categorical is None else categorical)
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if kind == "logreg":
        num_steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer(
        [
            ("num", Pipeline(num_steps), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )
    if kind == "logreg":
        clf = LogisticRegression(C=0.5, max_iter=5000)
    elif kind == "hgb":
        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0, random_state=0,
        )
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    return Pipeline([("pre", pre), ("clf", clf)])


def score_frame(artifact: dict, frame: pd.DataFrame, accounts, timestamps, states: dict) -> dict:
    """Score sessions in arrival order with both tiers.

    `frame` holds the session features (records_to_frame), `timestamps` epoch
    seconds or None, `states` maps account_id -> AccountState for at least the
    accounts in this batch. States are copied, never modified in place: the
    updated ones are returned under "states", so a caller can discard them if
    anything later fails. Within a batch, sessions of the same account see
    each other in order, exactly as if they had arrived one by one.
    """
    floor = artifact["scale_floor"]
    work = {a: AccountState.from_json(states[a].to_json()) if a in states else AccountState()
            for a in dict.fromkeys(accounts)}
    base = frame[list(HISTORY_BASE)].astype(float).to_numpy()
    hist = []
    for i, acct in enumerate(accounts):
        numeric = dict(zip(HISTORY_BASE, base[i]))
        hist.append(work[acct].features(numeric, timestamps[i], floor))
        work[acct].observe(numeric, timestamps[i])
    X = pd.concat([frame.reset_index(drop=True),
                   pd.DataFrame(hist, columns=HISTORY_FEATURES)], axis=1)
    s1 = artifact["tier1"].predict_proba(X)[:, 1]
    s2 = artifact["tier2"].predict_proba(X)[:, 1]
    if not (np.all(np.isfinite(s1)) and np.all(np.isfinite(s2))):
        raise ValueError("model returned a non-finite score")
    t = artifact["thresholds"]
    prior = np.full(len(accounts), np.nan)
    for i, acct in enumerate(accounts):           # routing needs the scores of earlier sessions
        prior[i] = work[acct].prior_score_mean()
        work[acct].observe_score(float(s1[i]))
    tier1 = s1 >= t["tier1"]
    routed = ~tier1 & (prior < t["route"])         # NaN (first session) is never routed
    tier2 = routed & (s2 >= t["tier2"])
    return {"risk_score": s1, "review_score": s2, "prior_mean": prior, "tier1": tier1,
            "tier2": tier2, "history_n": X["hist_n_prev"].to_numpy(), "states": work}


def save_artifact(path: Path, tier1: Pipeline, tier2: Pipeline, thresholds: dict,
                  scale_floor: dict, metrics: dict) -> None:
    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "tier1": tier1,
        "tier2": tier2,
        "numeric_features": MODEL_NUMERIC,
        "categorical_features": CATEGORICAL_FEATURES,
        "thresholds": thresholds,
        "scale_floor": scale_floor,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_artifact(path: Path) -> dict:
    """Load and sanity-check a model artifact. Raises on anything unusable."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError(f"{path} is not a v{ARTIFACT_VERSION} model artifact")
    if artifact["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(
            f"model was trained with scikit-learn {artifact['sklearn_version']} but "
            f"{sklearn.__version__} is installed; install requirements.txt"
        )
    if artifact["numeric_features"] != MODEL_NUMERIC or \
            artifact["categorical_features"] != CATEGORICAL_FEATURES:
        raise ValueError("model feature list does not match this code version; retrain")
    if set(artifact["scale_floor"]) != set(HISTORY_BASE):
        raise ValueError("model history configuration does not match this code version; retrain")
    return artifact
