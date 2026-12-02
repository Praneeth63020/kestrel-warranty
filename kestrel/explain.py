"""Plain-language reasons for a single claim's score.

Method (occlusion): for each group of related inputs, replace them with the
value a typical genuine claim would have, re-score, and measure how much the
score drops. The groups that move the score most become the reasons, written
as sentences a claims officer can check against the claim itself.
No language model is involved, so a claim description cannot steer the output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kestrel.features import PRIOR_RATE
from kestrel.models import COST_PER_REVIEW, GOODWILL_PER_HELD_GENUINE

GROUPS = {
    "partner_history": ["p_lab_n", "p_fraud_n", "p_rate", "p_fraud_recent_120d",
                        "auto_x_prate", "auto_x_recentfraud", "p_auto_lab_n", "p_auto_fraud_n"],
    "auto_approval": ["auto_approved", "inspected", "has_note"],
    "near_threshold": ["near_threshold", "auto_x_near"],
    "amount": ["amount", "log_amount", "amount_to_list"],
    "customer": ["customer_prior_claims"],
    "partner_age": ["partner_age_days", "partner_new", "auto_x_new"],
    "serial": ["serial_prior", "serial_prior_other_partner"],
    "photo": ["photo"],
    "timing": ["days_since_purchase", "warranty_used"],
    "partner_activity": ["p_claims_30d", "p_auto_share_60d", "p_near_thr_share_90d"],
}


def neutral_values(row: pd.Series, ref: dict) -> dict:
    """Values a typical genuine claim would have, per group."""
    lab_n = row["p_lab_n"]
    return {
        "partner_history": {"p_fraud_n": 0, "p_rate": PRIOR_RATE * 20 / (lab_n + 20),
                            "p_fraud_recent_120d": 0, "auto_x_prate": 0, "auto_x_recentfraud": 0,
                            "p_auto_fraud_n": 0},
        "auto_approval": {"auto_approved": 0, "inspected": 1, "has_note": 1,
                          "auto_x_prate": 0, "auto_x_recentfraud": 0, "auto_x_new": 0, "auto_x_near": 0},
        "near_threshold": {"near_threshold": 0, "auto_x_near": 0},
        "amount": {"amount_to_list": ref["amount_to_list"],
                   "amount": ref["amount_to_list"] * row["amount"] / max(row["amount_to_list"], 1e-9),
                   "log_amount": np.log1p(ref["amount_to_list"] * row["amount"] / max(row["amount_to_list"], 1e-9))},
        "customer": {"customer_prior_claims": 0},
        "partner_age": {"partner_age_days": ref["partner_age_days"], "partner_new": 0, "auto_x_new": 0},
        "serial": {"serial_prior": 0, "serial_prior_other_partner": 0},
        "photo": {"photo": 1},
        "timing": {"days_since_purchase": ref["days_since_purchase"], "warranty_used": ref["warranty_used"]},
        "partner_activity": {"p_claims_30d": ref["p_claims_30d"], "p_auto_share_60d": ref["p_auto_share_60d"],
                             "p_near_thr_share_90d": ref["p_near_thr_share_90d"]},
    }


def sentence(group: str, row: pd.Series, rec: dict, raises: bool = True) -> str:
    pid = rec.get("partner_id", "this partner")
    amt = row["amount"]
    if group == "partner_history":
        if row["p_auto_lab_n"] > 0 and row["auto_approved"]:
            return (f"{pid}: {int(row['p_auto_fraud_n'])} of its {int(row['p_auto_lab_n'])} investigated "
                    f"auto-approved claims were confirmed fraud.")
        return (f"{pid}: {int(row['p_fraud_n'])} confirmed fraud(s) out of {int(row['p_lab_n'])} investigated claims "
                f"({int(row['p_fraud_recent_120d'])} in the last 120 days).")
    if group == "auto_approval":
        if row["auto_approved"]:
            return "Under Rs 2,000, so it was auto-approved with no partner inspection."
        if not row["inspected"]:
            return "No partner inspection sign-off on this claim."
        return "Inspection sign-off is present."
    if group == "near_threshold":
        return f"Amount Rs {amt:,.0f} sits just below the Rs 2,000 auto-approval limit."
    if group == "amount":
        return f"Claim is {row['amount_to_list']:.0%} of the product's list price (typical genuine claim: about 28%)."
    if group == "customer":
        n = int(row["customer_prior_claims"])
        return f"Customer has {n} earlier warranty claim{'s' if n != 1 else ''}."
    if group == "partner_age":
        days = row["partner_age_days"]
        if pd.isna(days):
            return "Partner is not in the partner master (no onboarding date)."
        return (f"Partner is new: onboarded {int(days)} days before this claim." if row["partner_new"]
                else f"Partner onboarded {int(days)} days before this claim.")
    if group == "serial":
        return (f"This serial was claimed {int(row['serial_prior'])} time(s) before, "
                f"{int(row['serial_prior_other_partner'])} of them through a different partner.")
    if group == "photo":
        return "No photo attached." if not row["photo"] else "Photo attached."
    if group == "timing":
        return f"Claimed {int(row['days_since_purchase'])} days after purchase ({row['warranty_used']:.0%} of the warranty used)."
    if group == "partner_activity":
        if not raises:
            return f"Partner's recent volume is low: {int(row['p_claims_30d'])} claims in the previous 30 days."
        return (f"Partner filed {int(row['p_claims_30d'])} claims in the previous 30 days; "
                f"{row['p_auto_share_60d']:.0%} of its last 60 days' claims were auto-approved.")
    return group


def explain(scorer, X1: pd.DataFrame, rec: dict, ref: dict, top: int = 3) -> dict:
    """X1: one-row feature frame. Returns score, contributions and sentences."""
    base = float(scorer.predict(X1)[0])
    row = X1.iloc[0]
    contribs = []
    for g, vals in neutral_values(row, ref).items():
        Xn = X1.copy()
        for k, v in vals.items():
            Xn[k] = v
        delta = base - float(scorer.predict(Xn)[0])
        contribs.append((g, delta))
    contribs.sort(key=lambda t: -t[1])
    up = [{"factor": g, "raises_score_by": round(d, 4), "reason": sentence(g, row, rec)}
          for g, d in contribs if d >= max(0.005, 0.1 * base)][:top]
    down = [{"factor": g, "lowers_score_by": round(-d, 4), "reason": sentence(g, row, rec, raises=False)}
            for g, d in sorted(contribs, key=lambda t: t[1]) if d <= -0.005][:2]
    amt = float(row["amount"])
    ev = base * amt - (1 - base) * GOODWILL_PER_HELD_GENUINE - COST_PER_REVIEW
    return {"score": round(base, 4), "expected_net_saving_if_reviewed_inr": round(ev),
            "reasons": up, "counter_reasons": down}
