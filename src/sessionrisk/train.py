"""Train the session risk model and evaluate it the way it will be used.

    python -m sessionrisk.train [--data data/sessions_train.csv] [--out models/model.joblib]

Evaluation design
-----------------
The stream is scored on accounts the model has never seen, so every split here
is grouped by account_id (GroupKFold): no account contributes
sessions to both train and validation. Labels are heavily concentrated in a
handful of accounts, so a random row split would let the model recognise the
account instead of the behaviour and report an optimistic number; that number
is computed too, only to show the gap.

Folds are repeated with different seeds because with so few "bad" accounts the
score depends a lot on which account lands in which fold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .features import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, to_float
from .model import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_pipeline,
                    records_to_frame, save_artifact)

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (0, 1, 2, 3, 4)
N_SPLITS = 5


def load_records(path: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    # Read everything as text: features are parsed by the same code that
    # parses stream records, which also arrive as text.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    y = df.pop("label").astype(int).to_numpy()
    groups = df["account_id"].to_numpy()
    return df.to_dict("records"), y, groups


def _cv(kind: str, seed: int):
    # GroupKFold with shuffling rather than StratifiedGroupKFold: the latter
    # is nearly deterministic here (its seed only breaks ties), so repeats
    # would not show how much the score depends on the account assignment.
    if kind == "group":
        return GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)


def cross_validate(X, y, groups, *, model="logreg", numeric=None, categorical=None,
                   split="group", make=None) -> dict:
    """`make`, if given, is a zero-argument factory returning any estimator with
    fit/predict_proba; it replaces build_pipeline so the notebook can compare
    other models and preprocessing on exactly the same folds."""
    fold_ap, pooled_ap, pooled_auc, oofs = [], [], [], []
    for seed in SEEDS:
        oof = np.zeros(len(y))
        for tr, va in _cv(split, seed).split(X, y, groups):
            est = make() if make is not None else build_pipeline(model, numeric, categorical)
            pipe = est.fit(X.iloc[tr], y[tr])
            oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
            if y[va].sum() > 0:
                fold_ap.append(average_precision_score(y[va], oof[va]))
        pooled_ap.append(average_precision_score(y, oof))
        pooled_auc.append(roc_auc_score(y, oof))
        oofs.append(oof)
    return {
        "pr_auc": float(np.mean(pooled_ap)),
        "pr_auc_std": float(np.std(pooled_ap)),
        "pr_auc_per_seed": np.array(pooled_ap),
        "roc_auc": float(np.mean(pooled_auc)),
        "fold_pr_auc_min": float(np.min(fold_ap)),
        "fold_pr_auc_max": float(np.max(fold_ap)),
        "oof": np.mean(oofs, axis=0),
    }


def operating_point(y, scores) -> dict:
    """Pick the F1-maximising threshold on out-of-fold scores and describe it."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1]))
    thr = float(thresholds[best])
    alert = scores >= thr
    top5 = scores >= np.quantile(scores, 0.95)
    return {
        "threshold": thr,
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "f1": float(f1[best]),
        "alert_rate": float(alert.mean()),
        "recall_at_top5pct": float(y[top5].sum() / y.sum()),
        "precision_at_top5pct": float(y[top5].mean()),
    }


def per_account_breakdown(y, scores, groups, thr) -> pd.DataFrame:
    df = pd.DataFrame({"account": groups, "y": y, "alert": scores >= thr})
    g = df.groupby("account").agg(sessions=("y", "size"), positives=("y", "sum"),
                                  caught=("alert", lambda a: int((a & df.loc[a.index, "y"].astype(bool)).sum())),
                                  alerts=("alert", "sum"))
    return g[g.positives > 0].sort_values("positives", ascending=False)


# Raw columns that features.py deliberately does not use. They are attached
# to the frame only so an experiment can measure what including them would do.
NOISE_COLUMNS = ("noise_a", "noise_b", "noise_c")

CHOSEN = "CHOSEN: logreg, engineered features"
CHOSEN_HGB = "hist gradient boosting, same features"


def add_raw_columns(X: pd.DataFrame, records, columns) -> pd.DataFrame:
    out = X.copy()
    for col in columns:
        out[col] = [to_float(r.get(col)) for r in records]
    return out


def build_experiments() -> dict[str, dict]:
    """Every experiment behind a feature or model decision, as cross_validate kwargs.

    Shared by main() and notebooks/eda_and_feature_rationale.ipynb so the two
    can never disagree about what was run.
    """
    used = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    groups_of = {
        "sensor_payload": [c for c in used if c.startswith("payload_")],
        "granted_permissions": [c for c in used if c.startswith("perm_")],
    }

    def without(group):
        drop = set(groups_of[group])
        return dict(numeric=[c for c in NUMERIC_FEATURES if c not in drop],
                    categorical=[c for c in CATEGORICAL_FEATURES if c not in drop])

    with_hour = dict(numeric=NUMERIC_FEATURES + ["ts_hour_sin", "ts_hour_cos", "ts_is_night"])
    with_version = dict(numeric=NUMERIC_FEATURES + ["ua_major"],
                        categorical=CATEGORICAL_FEATURES + ["ua_version", "ua_format"])
    with_noise = dict(numeric=NUMERIC_FEATURES + list(NOISE_COLUMNS))
    return {
        "baseline: raw numeric + categorical only (4 raw columns dropped)":
            dict(numeric=list(NUMERIC_COLUMNS), categorical=list(CATEGORICAL_COLUMNS)),
        CHOSEN: dict(),
        **{f"chosen, without {g} features": without(g) for g in groups_of},
        "chosen + noise_a/b/c": with_noise,
        "chosen + UTC hour features": with_hour,
        "chosen + client_ua features (version, major, format)": with_version,
        CHOSEN_HGB: dict(model="hgb"),
        "RANDOM split: chosen": dict(split="random"),
        "RANDOM split: chosen + UTC hour features": dict(split="random", **with_hour),
        "RANDOM split: chosen + client_ua features": dict(split="random", **with_version),
    }


def run_experiments(X, y, groups, experiments, reference=CHOSEN, verbose=True) -> dict:
    """Run each experiment and compare it with `reference` seed by seed.

    Every experiment uses the same seeds, so seed s of experiment A and seed s
    of the reference share their fold assignment (for the grouped split). The
    per-seed difference removes the "which accounts landed in which fold"
    variance that dominates the raw std, and the sign count says whether a
    change is consistent or just noise.
    """
    results = {}
    for name, kw in experiments.items():
        results[name] = cross_validate(X, y, groups, **kw)
    ref = results[reference]["pr_auc_per_seed"]
    for name, r in results.items():
        d = r["pr_auc_per_seed"] - ref
        r["delta"] = float(d.mean())
        r["delta_std"] = float(d.std())
        r["seeds_better"] = int((d > 0).sum())
        r["seeds_worse"] = int((d < 0).sum())
        if verbose:
            print(f"  {r['pr_auc']:.3f} ±{r['pr_auc_std']:.3f}  Δ {r['delta']:+.3f} "
                  f"±{r['delta_std']:.3f} (worse in {r['seeds_worse']}/{len(d)})  {name}")
    return results


def results_table(results) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        rows.append({
            "experiment": name,
            "pr_auc": f"{r['pr_auc']:.3f} ± {r['pr_auc_std']:.3f}",
            "delta_vs_chosen": "—" if name == CHOSEN else f"{r['delta']:+.3f} ± {r['delta_std']:.3f}",
            "seeds_worse": "—" if name == CHOSEN else f"{r['seeds_worse']}/{len(SEEDS)}",
            "roc_auc": f"{r['roc_auc']:.3f}",
            "fold_pr_auc_min_max": f"{r['fold_pr_auc_min']:.2f} / {r['fold_pr_auc_max']:.2f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "sessions_train.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "model.joblib")
    ap.add_argument("--model", choices=["logreg", "hgb"], default="logreg")
    ap.add_argument("--report", type=Path, default=ROOT / "reports" / "evaluation.md")
    args = ap.parse_args()

    records, y, groups = load_records(args.data)
    X, issues = records_to_frame(records)
    n_bad = sum(bool(i) for i in issues)
    print(f"loaded {len(y)} sessions, {y.sum()} positive ({y.mean():.1%}), "
          f"{len(set(groups))} accounts, {n_bad} records with parse issues")

    results = run_experiments(add_raw_columns(X, records, NOISE_COLUMNS), y, groups,
                              build_experiments())
    chosen_name = CHOSEN if args.model == "logreg" else CHOSEN_HGB
    chosen = results[chosen_name]
    op = operating_point(y, chosen["oof"])
    print(f"chosen: {chosen_name}\noperating point: {json.dumps(op, indent=2)}")
    accounts = per_account_breakdown(y, chosen["oof"], groups, op["threshold"])

    final = build_pipeline(args.model).fit(X, y)
    metrics = {
        "model": chosen_name,
        "evaluation": f"GroupKFold(k={N_SPLITS}, shuffled) by account_id, seeds {list(SEEDS)}",
        "pr_auc": chosen["pr_auc"], "roc_auc": chosen["roc_auc"],
        "base_rate": float(y.mean()), **op,
    }
    save_artifact(args.out, final, op["threshold"], metrics)
    (args.out.with_suffix(".metrics.json")).write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"saved model to {args.out.relative_to(ROOT)}")

    if args.model == "logreg":
        names = final.named_steps["pre"].get_feature_names_out()
        coefs = pd.Series(final.named_steps["clf"].coef_[0], index=names)
        top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(15)
    else:
        top = None
    write_report(args.report, results, chosen_name, op, accounts, top, y, groups)
    print(f"wrote {args.report.relative_to(ROOT)}")


def write_report(path: Path, results, chosen_name, op, accounts, top, y, groups) -> None:
    lines = [
        "# Model evaluation",
        "",
        "Generated by `python -m sessionrisk.train`. Do not edit by hand.",
        "",
        f"- {len(y)} sessions, {int(y.sum())} positive ({y.mean():.1%}), "
        f"{len(set(groups))} accounts",
        f"- Validation: GroupKFold (shuffled), k={N_SPLITS}, grouped by `account_id`, "
        f"repeated with seeds {list(SEEDS)}. Rows marked RANDOM split ignore accounts "
        "and are shown only to measure how optimistic that would be.",
        f"- PR-AUC of a random scorer = base rate = {y.mean():.3f}",
        "",
        "## Experiments",
        "",
        "Δ is the PR-AUC difference from the chosen model computed seed by seed",
        "(same fold assignment), then averaged. A change that is worse in only",
        "some seeds, or whose Δ is within its ± range, is noise rather than evidence.",
        "",
        "| experiment | PR-AUC (mean ± std over seeds) | Δ vs chosen | worse in seeds "
        "| ROC-AUC | worst / best fold PR-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for row in results_table(results).itertuples(index=False):
        lines.append(f"| {row.experiment} | {row.pr_auc} | {row.delta_vs_chosen} | "
                     f"{row.seeds_worse} | {row.roc_auc} | {row.fold_pr_auc_min_max} |")
    lines += [
        "",
        f"## Chosen model: {chosen_name}",
        "",
        "Operating point (F1-maximising threshold on out-of-fold scores):",
        "",
        f"- threshold: {op['threshold']:.3f}",
        f"- precision {op['precision']:.3f}, recall {op['recall']:.3f}, "
        f"F1 {op['f1']:.3f}, alerting on {op['alert_rate']:.1%} of sessions",
        f"- reviewing the top 5% riskiest sessions catches {op['recall_at_top5pct']:.1%} "
        f"of positives at {op['precision_at_top5pct']:.1%} precision",
        "",
        "### Where the positives are, and which ones the model catches",
        "",
        "Out-of-fold, at the threshold above. Accounts where most sessions are",
        "suspicious hold almost all positives; the rest are isolated positives",
        "inside otherwise normal accounts.",
        "",
        "```\n" + _account_summary(accounts) + "\n```",
        "",
        "Accounts with the most positives:",
        "",
        "```\n" + accounts.head(8).to_string() + "\n```",
    ]
    if top is not None:
        lines += ["", "### Largest logistic-regression coefficients (standardised features)", "",
                  "```", top.round(3).to_string(), "```"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _account_summary(accounts: pd.DataFrame) -> str:
    kind = np.where(accounts.positives / accounts.sessions > 0.5,
                    "mostly-suspicious accounts", "isolated positives")
    s = accounts.groupby(kind).agg(accounts=("sessions", "size"),
                                   positives=("positives", "sum"),
                                   caught=("caught", "sum"))
    s["recall"] = (s.caught / s.positives).round(3)
    return s.to_string()


if __name__ == "__main__":
    main()
