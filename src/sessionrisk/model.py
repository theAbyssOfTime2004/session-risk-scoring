"""Model definition, feature matrix construction and artifact I/O.

The artifact is a single joblib file holding the fitted sklearn pipeline plus
everything the scorer needs to use it correctly (column order, decision
threshold, library versions). Training writes it; the stream scorer only reads.
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import extract_features, feature_names

ARTIFACT_VERSION = 1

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


def save_artifact(path: Path, pipeline: Pipeline, threshold: float, metrics: dict) -> None:
    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "pipeline": pipeline,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "threshold": threshold,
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
    if artifact["numeric_features"] != NUMERIC_FEATURES or \
            artifact["categorical_features"] != CATEGORICAL_FEATURES:
        raise ValueError("model feature list does not match this code version; retrain")
    return artifact
