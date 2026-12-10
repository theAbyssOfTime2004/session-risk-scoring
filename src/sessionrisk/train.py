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

Two stages:
1. Session features (`build_experiments`): every feature decision, compared
   with the BASE model seed by seed.
2. Account history and the two-tier decision (`two_tier_cv`): history
   features are recomputed inside every fold (the scale floor is learnt from
   the training fold only), both tiers are fitted on the training fold, and
   the result is compared with the BASE model at the same number of alerts.
The saved artifact is the two-tier model (model.py).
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
from .history import add_history_columns, epoch_seconds, fit_scale_floor, prior_score_means
from .model import (CATEGORICAL_FEATURES, MODEL_NUMERIC, NUMERIC_FEATURES, REVIEW_BUDGET,
                    ROUTE_THRESHOLD, build_pipeline, explain_center, mostly_normal_accounts,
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

CHOSEN = "BASE: logreg, engineered session features"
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


def two_tier_cv(X, y, groups, timestamps) -> list[dict]:
    """Out-of-fold scores per seed: BASE (s0), tier 1 (s1) and tier 2 (s2).

    Same folds as cross_validate. Inside each fold the history scale floor is
    fitted on the training fold, and tier 2 is fitted on the training fold's
    mostly-normal accounts only. History features of a validation session use
    only earlier sessions of its own (validation) account, as in the stream.
    """
    runs = []
    for seed in SEEDS:
        s0, s1, s2 = (np.zeros(len(y)) for _ in range(3))
        for tr, va in _cv("group", seed).split(X, y, groups):
            Xh = add_history_columns(X, groups, timestamps, fit_scale_floor(X.iloc[tr]))
            normal = tr[mostly_normal_accounts(y[tr], groups[tr])]
            s0[va] = build_pipeline("logreg").fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
            s1[va] = build_pipeline("logreg", MODEL_NUMERIC).fit(
                Xh.iloc[tr], y[tr]).predict_proba(Xh.iloc[va])[:, 1]
            s2[va] = build_pipeline("logreg", MODEL_NUMERIC).fit(
                Xh.iloc[normal], y[normal]).predict_proba(Xh.iloc[va])[:, 1]
        runs.append({"s0": s0, "s1": s1, "s2": s2,
                     "prior": prior_score_means(s1, groups, timestamps)})
    return runs


def two_tier_thresholds(runs, y) -> dict:
    """Tier 1: F1-maximising threshold on the seed-averaged out-of-fold score.
    Tier 2: the score at which the routed pool yields REVIEW_BUDGET of all
    sessions, per seed, then the median over seeds."""
    thr1 = operating_point(y, np.mean([r["s1"] for r in runs], axis=0))["threshold"]
    k = max(1, round(REVIEW_BUDGET * len(y)))
    thr2 = []
    for r in runs:
        pool = (r["s1"] < thr1) & (r["prior"] < ROUTE_THRESHOLD)
        thr2.append(float(np.sort(r["s2"][pool])[::-1][min(k, pool.sum()) - 1]))
    return {"tier1": thr1, "tier2": float(np.median(thr2)), "route": ROUTE_THRESHOLD}


def evaluate_two_tier(runs, y, groups, thresholds, base_threshold) -> dict:
    """Per seed, at fixed thresholds: what each system flags and catches.
    The BASE model is also shown at the SAME number of flagged sessions as the
    two-tier system, which is the fair comparison (more alerts always catch more)."""
    isolated = mostly_normal_accounts(y, groups) & (y == 1)
    persistent = ~mostly_normal_accounts(y, groups) & (y == 1)
    rows = []
    for seed, r in zip(SEEDS, runs):
        t1 = r["s1"] >= thresholds["tier1"]
        t2 = ~t1 & (r["prior"] < thresholds["route"]) & (r["s2"] >= thresholds["tier2"])
        flagged = t1 | t2
        n = int(flagged.sum())
        same_n = np.zeros(len(y), bool)
        same_n[np.argsort(-r["s0"])[:n]] = True
        base = r["s0"] >= base_threshold
        rows.append({
            "seed": seed,
            "pr_auc_base": average_precision_score(y, r["s0"]),
            "pr_auc_tier1": average_precision_score(y, r["s1"]),
            "tier1_alerts": int(t1.sum()), "tier2_reviews": int(t2.sum()), "flagged": n,
            "two_tier_tp": int((flagged & (y == 1)).sum()),
            "two_tier_isolated": int((flagged & isolated).sum()),
            "two_tier_persistent": int((flagged & persistent).sum()),
            "tier2_tp": int((t2 & (y == 1)).sum()),
            "base_same_n_tp": int((same_n & (y == 1)).sum()),
            "base_same_n_isolated": int((same_n & isolated).sum()),
            "base_same_n_persistent": int((same_n & persistent).sum()),
            "base_alerts": int(base.sum()),
            "base_isolated": int((base & isolated).sum()),
            "base_persistent": int((base & persistent).sum()),
        })
    df = pd.DataFrame(rows).set_index("seed")
    return {"per_seed": df, "mean": df.mean(), "isolated_total": int(isolated.sum()),
            "persistent_total": int(persistent.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "sessions_train.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "model.joblib")
    ap.add_argument("--report", type=Path, default=ROOT / "reports" / "evaluation.md")
    args = ap.parse_args()

    records, y, groups = load_records(args.data)
    X, issues = records_to_frame(records)
    timestamps = [epoch_seconds(r.get("event_ts")) for r in records]
    n_bad = sum(bool(i) for i in issues)
    print(f"loaded {len(y)} sessions, {y.sum()} positive ({y.mean():.1%}), "
          f"{len(set(groups))} accounts, {n_bad} records with parse issues")

    print("\n1. session-feature experiments (PR-AUC, grouped CV)")
    results = run_experiments(add_raw_columns(X, records, NOISE_COLUMNS), y, groups,
                              build_experiments())
    base_op = operating_point(y, results[CHOSEN]["oof"])

    print("\n2. account history + two-tier decision")
    runs = two_tier_cv(X, y, groups, timestamps)
    thresholds = two_tier_thresholds(runs, y)
    tier1_oof = np.mean([r["s1"] for r in runs], axis=0)
    tier1_op = operating_point(y, tier1_oof)
    ev = evaluate_two_tier(runs, y, groups, thresholds, base_op["threshold"])
    m = ev["mean"]
    print(f"thresholds: {json.dumps({k: round(v, 4) for k, v in thresholds.items()})}")
    print(ev["per_seed"].round(3).to_string())

    floor = fit_scale_floor(X)
    Xh = add_history_columns(X, groups, timestamps, floor)
    normal = mostly_normal_accounts(y, groups)
    tier1 = build_pipeline("logreg", MODEL_NUMERIC).fit(Xh, y)
    tier2 = build_pipeline("logreg", MODEL_NUMERIC).fit(Xh[normal], y[normal])
    metrics = {
        "model": "two-tier logistic regression with account history",
        "evaluation": f"GroupKFold(k={N_SPLITS}, shuffled) by account_id, seeds {list(SEEDS)}",
        "base_rate": float(y.mean()),
        "tier1_pr_auc": float(m["pr_auc_tier1"]),
        "base_pr_auc": float(m["pr_auc_base"]),
        "tier1_operating_point": tier1_op,
        "thresholds": thresholds,
        "review_budget": REVIEW_BUDGET,
        "two_tier_mean_per_seed": {k: float(v) for k, v in m.items()},
        "isolated_positives": ev["isolated_total"],
    }
    centers = {"tier1": explain_center(tier1, Xh), "tier2": explain_center(tier2, Xh[normal])}
    save_artifact(args.out, tier1, tier2, thresholds, floor, centers, metrics)
    (args.out.with_suffix(".metrics.json")).write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"saved model to {args.out.relative_to(ROOT)}")

    names = tier1.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(tier1.named_steps["clf"].coef_[0], index=names)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(15)
    write_report(args.report, results, base_op, tier1_op, thresholds, ev, top, y, groups)
    print(f"wrote {args.report.relative_to(ROOT)}")


def write_report(path: Path, results, base_op, tier1_op, thresholds, ev, top, y, groups) -> None:
    m, n_iso, n_per = ev["mean"], ev["isolated_total"], ev["persistent_total"]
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
        f"- Positives: {n_per} in mostly-suspicious accounts (>50% of their sessions), "
        f"{n_iso} isolated ones inside otherwise normal accounts.",
        "",
        "## 1. Session features",
        "",
        "Every feature decision, against the BASE model (session features only).",
        "Δ is the PR-AUC difference computed seed by seed (same fold assignment),",
        "then averaged. A change that is worse in only some seeds, or whose Δ is",
        "within its ± range, is noise rather than evidence.",
        "",
        "| experiment | PR-AUC (mean ± std over seeds) | Δ vs BASE | worse in seeds "
        "| ROC-AUC | worst / best fold PR-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for row in results_table(results).itertuples(index=False):
        lines.append(f"| {row.experiment} | {row.pr_auc} | {row.delta_vs_chosen} | "
                     f"{row.seeds_worse} | {row.roc_auc} | {row.fold_pr_auc_min_max} |")
    ps = ev["per_seed"]
    d = ps.pr_auc_tier1 - ps.pr_auc_base
    lines += [
        "",
        f"BASE operating point (F1-maximising): threshold {base_op['threshold']:.3f}, "
        f"precision {base_op['precision']:.3f}, recall {base_op['recall']:.3f}.",
        "",
        "## 2. Deployed model: account history + two tiers",
        "",
        "Tier 1 adds account-history features (deviation from the account's own",
        "earlier sessions, the account's running means, velocity). Tier 2 is a",
        "specialist trained on mostly-normal accounts only; it looks at sessions",
        f"tier 1 did not alert on, in accounts whose earlier sessions scored below "
        f"{thresholds['route']} on average, and sends about {REVIEW_BUDGET:.0%} of all "
        "sessions to review.",
        "",
        f"- Tier 1 PR-AUC {m['pr_auc_tier1']:.3f} vs BASE {m['pr_auc_base']:.3f} "
        f"(Δ {d.mean():+.3f}, worse in {(d < 0).sum()}/{len(d)} seeds)",
        f"- Tier 1 threshold {thresholds['tier1']:.3f} (F1-maximising: precision "
        f"{tier1_op['precision']:.3f}, recall {tier1_op['recall']:.3f}); "
        f"tier 2 threshold {thresholds['tier2']:.3f}",
        "",
        "Mean over seeds, thresholds fixed as above. \"BASE, same count\" is the BASE",
        "model flagging exactly as many sessions as the two-tier system, so the",
        "comparison is not won by simply raising more alerts.",
        "",
        "| | flagged | caught | precision | isolated caught | persistent caught |",
        "|---|---|---|---|---|---|",
        f"| BASE at its threshold | {m['base_alerts']:.0f} | — | — | "
        f"{m['base_isolated']:.1f} / {n_iso} | {m['base_persistent']:.0f} / {n_per} |",
        f"| BASE, same count | {m['flagged']:.0f} | {m['base_same_n_tp']:.0f} | "
        f"{m['base_same_n_tp'] / m['flagged']:.3f} | {m['base_same_n_isolated']:.1f} / {n_iso} | "
        f"{m['base_same_n_persistent']:.0f} / {n_per} |",
        f"| **two-tier** ({m['tier1_alerts']:.0f} alerts + {m['tier2_reviews']:.0f} reviews) | "
        f"{m['flagged']:.0f} | {m['two_tier_tp']:.0f} | {m['two_tier_tp'] / m['flagged']:.3f} | "
        f"**{m['two_tier_isolated']:.1f} / {n_iso}** | {m['two_tier_persistent']:.0f} / {n_per} |",
        "",
        "Per seed:",
        "",
        "```",
        ps[["tier1_alerts", "tier2_reviews", "flagged", "two_tier_isolated",
            "base_same_n_isolated", "two_tier_tp", "base_same_n_tp", "tier2_tp"]].to_string(),
        "```",
        "",
        "### Largest tier-1 coefficients (standardised features)",
        "",
        "```", top.round(3).to_string(), "```",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
