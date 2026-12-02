"""Walk-forward backtest: for each month M, train on everything labelled before M,
score month M as if it were live, and measure it the way the desk would use it
(top 40 claims a month). Run: python -m kestrel.backtest
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from kestrel.features import FEATURES, build_features, load_raw
from kestrel.models import (MONTHLY_CAPACITY, accuracy_at, capacity_metrics,
                            expected_net_saving, make_model, ranking_metrics)

RECENT_W = 10.0
MONTHS = pd.period_range("2025-10", "2026-06", freq="M")


HALF_MONTHS = [("2026-05-01", "2026-05-16"), ("2026-05-16", "2026-06-01"),
               ("2026-06-01", "2026-06-16"), ("2026-06-16", "2026-07-01")]


def periods(kind):
    if kind == "half":
        return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in HALF_MONTHS]
    return [(m.start_time, (m + 1).start_time) for m in MONTHS]


def run(data_dir="data", variants=None, kind="month", seeds=(0,)):
    claims, partners, products = load_raw(data_dir)
    cap = MONTHLY_CAPACITY // 2 if kind == "half" else MONTHLY_CAPACITY
    rows = []
    for start, end in periods(kind):
        cutoff = start
        m = start.strftime("%Y-%m-%d")
        X = build_features(claims, partners, products, label_cutoff=cutoff)
        lab = claims["is_fraud"].notna()
        tr = lab & (claims["ts"] < cutoff)
        ev = lab & (claims["ts"] >= start) & (claims["ts"] < end)
        y_tr = claims.loc[tr, "is_fraud"].astype(int).values
        y_ev = claims.loc[ev, "is_fraud"].astype(int).values
        amt = claims.loc[ev, "claim_amount_inr"].values
        Xe = X.loc[ev]
        scores = {
            "flag_nothing": np.zeros(ev.sum()),
            "rule_new_partner": Xe["partner_new"].values + 1e-6 * amt,   # Ritu's hypothesis
            "rule_biggest_claims": amt.astype(float),
            # transparent rule: auto-approved claim from a partner with recent proven fraud
            "rule_partner_history": Xe["auto_approved"].values * (Xe["p_fraud_recent_120d"].values + 0.5 * Xe["near_threshold"].values)
                                    + 0.1 * Xe["p_fraud_recent_120d"].values + 1e-3 * Xe["amount_to_list"].values,
        }
        for v in variants:
            if v.startswith("hybrid"):
                from kestrel.scorer import Scorer
                use = v != "hybrid:gbm_only"
                sc_ = Scorer(use_partner_part=use).fit(X.loc[tr], y_tr, claims.loc[tr, "ts"])
                scores[v] = sc_.predict(Xe)
                continue
            kind, data_rule = v.split(":")
            keep = tr.copy()
            w = np.ones(tr.sum())
            if data_rule == "crm_only":
                keep = tr & (claims["source"] == "crm")
                if keep.sum() < 2000 or claims.loc[keep, "is_fraud"].sum() < 10:
                    keep = tr.copy()   # not enough CRM history yet: fall back
            Xt = X.loc[keep, FEATURES]
            yt = claims.loc[keep, "is_fraud"].astype(int).values
            if data_rule == "recent_weight":
                # claims after the policy change look like the future: weight them up
                w = np.where(claims.loc[keep, "ts"] >= pd.Timestamp("2026-05-01"), RECENT_W, 1.0)
            else:
                w = np.ones(len(yt))
            ps = []
            for s in seeds:
                mdl = make_model(kind, seed=s)
                if kind == "logreg":
                    mdl.fit(Xt, yt, logisticregression__sample_weight=w)
                else:
                    mdl.fit(Xt, yt, sample_weight=w)
                ps.append(mdl.predict_proba(Xe[FEATURES])[:, 1])
            scores[v] = np.mean(ps, axis=0)
        for name, sc in scores.items():
            r = {"month": m, "model": name, "n": int(ev.sum()), "fraud": int(y_ev.sum())}
            r.update(ranking_metrics(y_ev, sc))
            r["accuracy@0.5"] = accuracy_at(y_ev, sc if name not in ("rule_new_partner", "rule_biggest_claims", "rule_partner_history") else (sc >= 1).astype(float))
            r.update({f"p_{k}": v for k, v in capacity_metrics(y_ev, amt, sc, cap).items()})
            if name not in ("flag_nothing", "rule_new_partner", "rule_biggest_claims", "rule_partner_history"):
                ev_rank = expected_net_saving(sc, amt)
                r.update({f"ev_{k}": v for k, v in capacity_metrics(y_ev, amt, ev_rank, cap).items()})
                # review only claims whose expected saving is positive (may use < 40 slots)
                kpos = int(min(cap, (ev_rank > 0).sum()))
                r.update({f"evpos_{k}": v for k, v in capacity_metrics(y_ev, amt, ev_rank, kpos).items()})
            rows.append(r)
        print(m, "done", file=sys.stderr)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    variants = sys.argv[1].split(",") if len(sys.argv) > 1 else ["logreg:all", "gbm:all"]
    kind = sys.argv[2] if len(sys.argv) > 2 else "month"
    df = run(variants=variants, kind=kind)
    df.to_csv(f"reports/backtest_{kind}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["model", "auc", "ap", "accuracy@0.5", "p_fraud_caught", "p_rupees_stopped",
            "p_genuine_held", "p_net_rupees", "ev_fraud_caught", "ev_rupees_stopped", "ev_net_rupees",
            "evpos_reviewed", "evpos_fraud_caught", "evpos_rupees_stopped", "evpos_net_rupees"]
    for label, sel in [("ALL PERIODS", df), ("POST-POLICY May-Jun26", df[df.month >= "2026-05"])]:
        agg = sel.groupby("model").agg({c: ("mean" if c in ("auc", "ap", "accuracy@0.5") else "sum") for c in cols if c != "model"})
        agg["fraud_total"] = sel.groupby("model")["fraud"].sum()
        print("\n==", label); print(agg.round(3).to_string())
