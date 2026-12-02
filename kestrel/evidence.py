"""Evidence pack: how well it works and how often it does not.

Run after the backtests:  python -m kestrel.evidence
Writes reports/evidence.json and two charts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import re

from kestrel.features import LAG_DAYS, build_features, load_raw
from kestrel.models import MONTHLY_CAPACITY, capacity_metrics, ranking_metrics
from kestrel.scorer import Scorer

# Published outputs name partners by letter, never by ID (policy §10). Same letters as MEMO.md / EVIDENCE.md.
# The ID -> letter key is client data, so it lives in data/partner_labels.json (git-ignored), not in the code.
PARTNER_LABELS_FILE = Path("data/partner_labels.json")


def load_partner_labels(path: Path = PARTNER_LABELS_FILE) -> dict[str, str]:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        print(f"warning: {path} not found; every partner will be labelled 'Partner (other)'", file=sys.stderr)
        return {}


def anonymise(text: str) -> str:
    labels = load_partner_labels()
    return re.sub(r"SP\d{4}", lambda m: labels.get(m.group(0), "Partner (other)"), text)


BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def walk_forward_scores(claims, partners, products, periods, lag=LAG_DAYS, **kw):
    out = []
    for start, end in periods:
        X = build_features(claims, partners, products, label_cutoff=start, lag_days=lag)
        lab = claims["is_fraud"].notna()
        tr = lab & (claims["ts"] < start)
        ev = lab & (claims["ts"] >= start) & (claims["ts"] < end)
        sc = Scorer(**kw).fit(X.loc[tr], claims.loc[tr, "is_fraud"].astype(int).values, claims.loc[tr, "ts"])
        o = claims.loc[ev, ["claim_id", "ts", "partner_id", "claim_amount_inr", "is_fraud"]].copy()
        o["score"] = sc.predict(X.loc[ev])
        o["p_lab_n"] = X.loc[ev, "p_lab_n"].values
        o["period"] = start
        out.append(o)
    return pd.concat(out)


def per_period_capture(df, cap):
    rows = []
    for p, g in df.groupby("period"):
        y = g["is_fraud"].astype(int).values
        rows.append(capacity_metrics(y, g["claim_amount_inr"].values, g["score"].values, cap))
    return pd.DataFrame(rows).sum()


def main():
    claims, partners, products = load_raw()
    lab = claims[claims["is_fraud"].notna()].copy()
    P = partners.assign(on=pd.to_datetime(partners["onboarded_date"]))
    lab = lab.merge(P[["partner_id", "on", "partner_type"]], on="partner_id").merge(products, on="sku")
    lab["new_partner"] = lab["on"] >= "2025-07-01"
    lab["post"] = lab["ts"] >= "2026-05-01"
    lab["ratio"] = lab["claim_amount_inr"] / lab["list_price_inr"]
    ev = {}

    # --- 1. the accuracy trap ---
    ev["accuracy_if_model_flags_nothing"] = {
        "all_labelled": round(1 - lab["is_fraud"].mean(), 4),
        "post_policy_may_jun_2026": round(1 - lab.loc[lab.post, "is_fraud"].mean(), 4)}

    # --- 2. data facts ---
    raw = pd.read_csv("data/train.csv")
    ev["data"] = {
        "train_rows_raw": len(raw), "duplicate_resubmissions_removed": int(raw["claim_id"].duplicated().sum()),
        "undecided_blank_crm": int(raw.drop_duplicates("claim_id")["is_fraud"].isna().sum()),
        "legacy_zoho_rows_where_undecided_shows_as_0": int((raw.drop_duplicates("claim_id")["source"] == "legacy_zoho").sum()),
        "labelled_rows_used": len(lab), "frauds": int(lab["is_fraud"].sum()),
        "rows_with_embedded_instructions": int((raw["claim_description"].str.len() > 40).sum()),
    }

    # --- 3. Ritu's hypothesis: new partners ---
    newp = P[P["on"] >= "2025-07-01"]
    fr_by_p = lab[lab.new_partner].groupby("partner_id")["is_fraud"].sum()
    ev["new_partner_hypothesis"] = {
        "new_partners_onboarded_since_jul_2025": len(newp),
        "new_partners_with_any_confirmed_fraud": int((fr_by_p > 0).sum()),
        "new_partners_with_2plus_frauds": int((fr_by_p >= 2).sum()),
        "post_policy_frauds_total": int(lab.loc[lab.post, "is_fraud"].sum()),
        "post_policy_frauds_at_new_partners": int(lab.loc[lab.post & lab.new_partner, "is_fraud"].sum()),
        "pre_policy_frauds_total": int(lab.loc[~lab.post, "is_fraud"].sum()),
        "pre_policy_frauds_at_new_partners": int(lab.loc[~lab.post & lab.new_partner, "is_fraud"].sum()),
        "fraud_rate_post_policy_new_partners_auto_approved": round(lab.loc[lab.post & lab.new_partner & (lab.claim_amount_inr < 2000), "is_fraud"].mean(), 4),
        "fraud_rate_post_policy_established_partners": round(lab.loc[lab.post & ~lab.new_partner, "is_fraud"].mean(), 4),
    }

    # --- 4. rupees ---
    lab["month"] = lab["ts"].dt.to_period("M").astype(str)
    fr = lab[lab.is_fraud == 1]
    monthly = fr.groupby("month")["claim_amount_inr"].agg(["count", "sum"])
    ev["fraud_rupees"] = {
        "total_confirmed_fraud_inr_15_months": float(fr["claim_amount_inr"].sum()),
        "avg_fraud_claim_pre_policy": round(fr.loc[~fr.post, "claim_amount_inr"].mean()),
        "avg_fraud_claim_post_policy": round(fr.loc[fr.post, "claim_amount_inr"].mean()),
        "monthly": {m: {"frauds": int(r["count"]), "inr": float(r["sum"])} for m, r in monthly.iterrows()},
    }

    # --- 5. walk-forward on half months after the policy change, with bootstrap ---
    halves = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in
              [("2026-05-01", "2026-05-16"), ("2026-05-16", "2026-06-01"),
               ("2026-06-01", "2026-06-16"), ("2026-06-16", "2026-07-01")]]
    wf = walk_forward_scores(claims, partners, products, halves)
    wf.to_csv("reports/walkforward_post_policy_scores.csv", index=False)
    y = wf["is_fraud"].astype(int).values
    ev["post_policy_walk_forward"] = {"ranking": {k: round(v, 3) for k, v in ranking_metrics(y, wf["score"].values).items()},
                                      "at_capacity_20_per_half_month": per_period_capture(wf, MONTHLY_CAPACITY // 2).to_dict()}
    rng = np.random.default_rng(7)
    boots = {"caught_share": [], "ap": [], "precision": []}
    for _ in range(1000):
        parts = []
        for p, g in wf.groupby("period"):
            parts.append(g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))))
        b = pd.concat(parts)
        cm = per_period_capture(b, MONTHLY_CAPACITY // 2)
        if cm["fraud_total"] == 0:
            continue
        boots["caught_share"].append(cm["fraud_caught"] / cm["fraud_total"])
        boots["precision"].append(cm["fraud_caught"] / cm["reviewed"])
        boots["ap"].append(ranking_metrics(b["is_fraud"].astype(int).values, b["score"].values)["ap"])
    ev["post_policy_bootstrap_90pct"] = {k: [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 50)), 3),
                                            round(float(np.percentile(v, 95)), 3)] for k, v in boots.items()}

    # --- 6. failure analysis ---
    cold = wf[wf["p_lab_n"] == 0]
    warm = wf[wf["p_lab_n"] > 0]
    ev["failure_modes"] = {
        "first_two_weeks_after_policy_change": ranking_metrics(
            wf.loc[wf.period == halves[0][0], "is_fraud"].astype(int).values,
            wf.loc[wf.period == halves[0][0], "score"].values),
        "claims_from_partners_with_no_investigated_history": {
            "claims": len(cold), "frauds": int(cold["is_fraud"].sum()),
            **ranking_metrics(cold["is_fraud"].astype(int).values, cold["score"].values)},
        "claims_from_partners_with_history": {
            "claims": len(warm), "frauds": int(warm["is_fraud"].sum()),
            **ranking_metrics(warm["is_fraud"].astype(int).values, warm["score"].values)},
    }
    # misses: frauds outside the top-20 of their half month
    wf["rank"] = wf.groupby("period")["score"].rank(ascending=False, method="first")
    missed = wf[(wf.is_fraud == 1) & (wf["rank"] > MONTHLY_CAPACITY // 2)]
    ev["failure_modes"]["missed_frauds"] = {
        "count": len(missed), "inr": float(missed["claim_amount_inr"].sum()),
        "with_no_partner_history": int((missed["p_lab_n"] == 0).sum()),
        "by_partner": missed["partner_id"].value_counts().to_dict()}
    false_alarms = wf[(wf.is_fraud == 0) & (wf["rank"] <= MONTHLY_CAPACITY // 2)]
    ev["failure_modes"]["genuine_claims_in_review_list"] = {
        "count": len(false_alarms), "by_partner_top": false_alarms["partner_id"].value_counts().head(8).to_dict()}

    # --- 7. sensitivity: label lag, legacy rows, seeds ---
    sens = {}
    for name, kw, lag in [("lag_14_days", {}, 14), ("no_partner_part", {"use_partner_part": False}, LAG_DAYS),
                          ("no_recent_weighting", {"recent_weight": 1.0}, LAG_DAYS),
                          ("seeds_3_4_5", {"seeds": (3, 4, 5)}, LAG_DAYS)]:
        w = walk_forward_scores(claims, partners, products, halves, lag=lag, **kw)
        cm = per_period_capture(w, MONTHLY_CAPACITY // 2)
        sens[name] = {**{k: round(v, 3) for k, v in ranking_metrics(w["is_fraud"].astype(int).values, w["score"].values).items()},
                      "caught": int(cm["fraud_caught"]), "of": int(cm["fraud_total"])}
    sens["shipped_config"] = {**ev["post_policy_walk_forward"]["ranking"],
                              "caught": int(ev["post_policy_walk_forward"]["at_capacity_20_per_half_month"]["fraud_caught"]),
                              "of": int(ev["post_policy_walk_forward"]["at_capacity_20_per_half_month"]["fraud_total"])}
    ev["sensitivity_post_policy"] = sens

    # --- 8. monthly backtest summary (from python -m kestrel.backtest ... month) ---
    try:
        bt = pd.read_csv("reports/backtest_month.csv")
        keep = ["month", "model", "fraud", "auc", "ap", "accuracy@0.5", "p_fraud_caught", "p_rupees_stopped",
                "p_genuine_held", "p_net_rupees", "evpos_reviewed", "evpos_fraud_caught", "evpos_net_rupees"]
        ev["monthly_backtest"] = bt[keep].round(3).to_dict(orient="records")
    except FileNotFoundError:
        pass

    # --- 9. contrast: what a random split with whole-file partner rates would have reported ---
    from sklearn.model_selection import StratifiedKFold
    from kestrel.models import accuracy_at
    Xn = build_features(claims, partners, products, label_cutoff=pd.Timestamp("2026-07-01"), lag_days=0)
    m = claims["is_fraud"].notna().values
    Xl, yl, tl = Xn[m], claims.loc[m, "is_fraud"].astype(int).values, claims.loc[m, "ts"]
    oof = np.zeros(len(yl))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xl, yl):
        oof[b] = Scorer(seeds=(0,)).fit(Xl.iloc[a], yl[a], tl.iloc[a]).predict(Xl.iloc[b])
    ev["random_split_for_contrast"] = {
        "note": "lag 0 lets each claim's partner features include its own outcome - this is leakage, shown only for contrast",
        **{k: round(v, 3) for k, v in ranking_metrics(yl, oof).items()}, "accuracy_at_0.5": round(accuracy_at(yl, oof), 4)}

    # NaN (e.g. the rules' blank evpos_* columns) is not valid JSON: write null instead.
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            o = o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o

    text = json.dumps(clean(ev), indent=2, allow_nan=False, default=str)
    with open("reports/evidence.json", "w") as f:
        f.write(anonymise(text))
    charts(lab)
    print(json.dumps({k: v for k, v in ev.items() if k != "monthly_backtest" and k != "fraud_rupees"}, indent=2, default=str))


def charts(lab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fr = lab[lab.is_fraud == 1].copy()
    fr["kind"] = np.select([fr.new_partner & (fr.claim_amount_inr < 2000) & fr.post,
                            fr.ratio > 0.55], ["Small auto-approved claim, new partner",
                                               "Claim over 55% of list price"], "Other")
    t = pd.crosstab(fr["month"], fr["kind"]).reindex(sorted(lab["month"].unique()), fill_value=0)
    order = [("Claim over 55% of list price", BLUE), ("Small auto-approved claim, new partner", ORANGE), ("Other", GREY)]
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    bottom = np.zeros(len(t))
    x = np.arange(len(t))
    for name, col in order:
        v = t.get(name, pd.Series(0, index=t.index)).values
        ax.bar(x, v, bottom=bottom, color=col, width=0.7, label=name, edgecolor="white", linewidth=1.5)
        bottom += v
    ax.axvline(x=list(t.index).index("2026-05") - 0.5, color=INK2, lw=1, ls="--")
    ax.text(list(t.index).index("2026-05") - 0.6, bottom.max() * 0.97, "1 May 2026: claims under\nRs 2,000 auto-approved",
            fontsize=8.5, color=INK2, va="top", ha="right")
    ax.set_xticks(x, [m[2:] for m in t.index], rotation=0, fontsize=8.5)
    ax.set_ylabel("Confirmed frauds")
    ax.set_title("Confirmed fraud by month: the pattern changed when inspection stopped", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("reports/fraud_by_month.png")
    plt.close(fig)

    bt = pd.read_csv("reports/backtest_month.csv")
    h = bt[bt.model == "hybrid"]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    x = np.arange(len(h))
    ax.bar(x - 0.18, h["fraud"], width=0.34, color=GREY, label="Confirmed frauds that month", edgecolor="white")
    ax.bar(x + 0.18, h["p_fraud_caught"], width=0.34, color=BLUE, label="Caught in the model's top 40", edgecolor="white")
    for i, (a, b) in enumerate(zip(h["fraud"], h["p_fraud_caught"])):
        ax.text(i + 0.18, b + 0.3, f"{int(b)}/{int(a)}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [m[2:7] for m in h["month"]], fontsize=8.5)
    ax.set_title("Walk-forward test: each month scored by a model trained only on earlier months", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("reports/backtest_capture.png")


if __name__ == "__main__":
    main()


def charts_only():
    claims, partners, products = load_raw()
    lab = claims[claims["is_fraud"].notna()].copy()
    P = partners.assign(on=pd.to_datetime(partners["onboarded_date"]))
    lab = lab.merge(P[["partner_id", "on"]], on="partner_id").merge(products, on="sku")
    lab["new_partner"] = lab["on"] >= "2025-07-01"
    lab["post"] = lab["ts"] >= "2026-05-01"
    lab["ratio"] = lab["claim_amount_inr"] / lab["list_price_inr"]
    lab["month"] = lab["ts"].dt.to_period("M").astype(str)
    charts(lab)
