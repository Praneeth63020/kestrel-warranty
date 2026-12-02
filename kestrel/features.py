"""Feature engineering for Kestrel warranty claims.

Every feature for a claim submitted at time t uses only information that
existed before t:
  * partner/serial activity counts use claims submitted strictly before t;
  * investigation outcomes of earlier claims become visible LAG_DAYS after
    submission, or at the label cutoff (the export date), whichever is first.
The same code path is used for training, the walk-forward backtest, the batch
predictions and the live service, so what we measure is what we ship.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_DAYS = 30                       # assumed time for an investigation outcome to land
POLICY_CHANGE = pd.Timestamp("2026-05-01")   # auto-approval of claims < Rs 2,000
AUTO_APPROVE_LIMIT = 2000
NEW_PARTNER_DAYS = 365
PRIOR_RATE = 0.012                  # base fraud rate used to smooth partner history
PRIOR_WEIGHT = 20

KNOWN_DESCRIPTIONS = [
    "water leaking", "display not working", "unit not heating", "blade jammed",
    "loud noise while running", "burning smell", "filter indicator stuck",
    "power button not working", "tripping mcb", "remote not working",
    "motor not running", "not charging",
]
KNOWN_NOTES = [
    "Minor fault, part swapped", "PCB replaced under warranty",
    "Customer has bill, serial verified", "Unit inspected, fault confirmed",
    "Motor winding failure confirmed", "Photos match fault, approved",
    "Heating element open circuit",
]
FAMILIES = ["Air Fryer", "Ceiling Fan", "Induction Cooktop", "Mixer Grinder",
            "Robot Vacuum", "Room Heater", "Water Purifier"]
PARTNER_TYPES = ["authorised_service_centre", "franchise", "freelance_technician"]

FEATURES = [
    "amount", "log_amount", "amount_to_list", "near_threshold", "under_limit",
    "days_since_purchase", "warranty_used", "warranty_months",
    "photo", "inspected", "has_note", "post_policy", "auto_approved",
    "customer_prior_claims", "partner_age_days", "partner_new",
    "p_lab_n", "p_fraud_n", "p_rate", "p_claims_30d", "p_auto_share_60d",
    "p_near_thr_share_90d", "serial_prior", "serial_prior_other_partner",
    "p_fraud_recent_120d", "auto_x_prate", "auto_x_new", "auto_x_near",
    "auto_x_recentfraud",
] + [f"fam_{f}" for f in FAMILIES] + [f"ptype_{p}" for p in PARTNER_TYPES] \
  + [f"note_{i}" for i in range(len(KNOWN_NOTES))]


# Not model inputs: used by the partner-level estimate and by the reasons.
# desc_injected is deliberately NOT a model input: free text must never move the score.
EXTRA = ["p_auto_lab_n", "p_auto_fraud_n", "desc_injected"]


def norm_serial(s: pd.Series) -> pd.Series:
    """'kh-123', ' KH123', 'KH123' -> 'KH123' (partners type serials by hand)."""
    return s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def clean_description(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (canonical fault phrase, flag for extra free text).

    Four training rows carry instruction-like text aimed at automated
    reviewers. We keep only the leading fault phrase and flag the rest; the
    extra text is never used as an instruction.
    """
    low = s.fillna("").str.lower().str.strip()
    lead = low.str.split(r"[.;]", n=1, regex=True).str[0].str.strip()
    canon = lead.where(lead.isin(KNOWN_DESCRIPTIONS), "other")
    injected = (low.str.len() > 40).astype(int)
    return canon, injected


def load_raw(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr = pd.read_csv(f"{data_dir}/train.csv")
    te = pd.read_csv(f"{data_dir}/test.csv")
    tr["split"] = "train"
    te["split"] = "test"
    te["is_fraud"] = np.nan
    claims = pd.concat([tr, te], ignore_index=True)
    # Re-submissions after a bounce repeat the claim id with identical content:
    # keep the first submission only.
    claims["ts"] = pd.to_datetime(claims["submitted_at"])
    claims = claims.sort_values("ts", kind="stable").drop_duplicates("claim_id", keep="first")
    claims = claims.reset_index(drop=True)
    partners = pd.read_csv(f"{data_dir}/partners.csv")
    products = pd.read_csv(f"{data_dir}/products.csv")
    return claims, partners, products


def _past_count(times: np.ndarray, query: np.ndarray, window_days: float | None) -> np.ndarray:
    """For sorted event times, count events in [q - window, q) for each query q."""
    hi = np.searchsorted(times, query, side="left")
    if window_days is None:
        return hi
    lo = np.searchsorted(times, query - np.timedelta64(int(window_days * 24 * 3600), "s"), side="left")
    return hi - lo


def build_features(claims: pd.DataFrame, partners: pd.DataFrame, products: pd.DataFrame,
                   label_cutoff: pd.Timestamp, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    """Return a feature frame aligned with `claims` (same index).

    `label_cutoff`: only outcomes of claims submitted before this date exist
    (the export date). Outcomes are visible min(submitted + lag, cutoff).
    """
    d = claims.copy()
    d["ts"] = pd.to_datetime(d["submitted_at"])
    d = d.merge(partners, on="partner_id", how="left").merge(products, on="sku", how="left")
    d.index = claims.index
    f = pd.DataFrame(index=d.index)

    amt = d["claim_amount_inr"].astype(float)
    f["amount"] = amt
    f["log_amount"] = np.log1p(amt)
    f["amount_to_list"] = amt / d["list_price_inr"]
    f["near_threshold"] = ((amt >= 1900) & (amt < AUTO_APPROVE_LIMIT)).astype(int)
    f["under_limit"] = (amt < AUTO_APPROVE_LIMIT).astype(int)
    f["days_since_purchase"] = d["days_since_purchase"]
    f["warranty_months"] = d["warranty_months"]
    f["warranty_used"] = d["days_since_purchase"] / (d["warranty_months"] * 30.4)
    f["photo"] = (d["photo_attached"] == "Y").astype(int)
    f["inspected"] = (d["partner_inspected"] == "Y").astype(int)
    f["has_note"] = d["inspector_note"].notna().astype(int)
    f["post_policy"] = (d["ts"] >= POLICY_CHANGE).astype(int)
    f["auto_approved"] = (f["post_policy"].astype(bool) & (amt < AUTO_APPROVE_LIMIT)).astype(int)
    f["customer_prior_claims"] = d["customer_prior_claims"]
    onb = pd.to_datetime(d["onboarded_date"])
    f["partner_age_days"] = (d["ts"] - onb).dt.days
    f["partner_new"] = (f["partner_age_days"] < NEW_PARTNER_DAYS).astype(int)
    for fam in FAMILIES:
        f[f"fam_{fam}"] = (d["family"] == fam).astype(int)
    for p in PARTNER_TYPES:
        f[f"ptype_{p}"] = (d["partner_type"] == p).astype(int)
    for i, n in enumerate(KNOWN_NOTES):
        f[f"note_{i}"] = (d["inspector_note"] == n).astype(int)
    _, f["desc_injected"] = clean_description(d["claim_description"])

    # ---- partner history (time-respecting) ----
    ts = d["ts"].values.astype("datetime64[s]")
    labelled = d["is_fraud"].notna() & (d["ts"] < label_cutoff)
    visible = np.minimum(d["ts"] + pd.Timedelta(days=lag_days), label_cutoff).values.astype("datetime64[s]")
    auto_flag = f["auto_approved"].values
    near_flag = f["near_threshold"].values
    cols = {k: np.zeros(len(d)) for k in
            ["p_lab_n", "p_fraud_n", "p_fraud_recent", "p_auto_lab_n", "p_auto_fraud_n", "p_claims_30d", "p_auto_60", "p_n_60", "p_near_90", "p_n_90"]}
    pos = {idx: i for i, idx in enumerate(d.index)}
    for pid, g in d.groupby("partner_id", sort=False):
        rows = np.array([pos[i] for i in g.index])
        q = ts[rows]
        lab_rows = rows[labelled.values[rows]]
        order = np.argsort(visible[lab_rows])
        vt = visible[lab_rows][order]
        fr = d["is_fraud"].values[lab_rows][order].astype(float)
        cum_fr = np.concatenate([[0.0], np.cumsum(fr)])
        k = np.searchsorted(vt, q, side="right")
        # a claim never sees its own label (its visible time is after its submission)
        cols["p_lab_n"][rows] = k
        cols["p_fraud_n"][rows] = cum_fr[k]
        au = auto_flag[lab_rows][order].astype(float)
        cum_au = np.concatenate([[0.0], np.cumsum(au)])
        cum_aufr = np.concatenate([[0.0], np.cumsum(au * fr)])
        cols["p_auto_lab_n"][rows] = cum_au[k]
        cols["p_auto_fraud_n"][rows] = cum_aufr[k]
        # frauds among this partner's claims submitted in the 120 days before t
        # (only those whose outcome is already visible)
        sub = ts[lab_rows][order]
        for j, (qq, kk) in enumerate(zip(q, k)):
            if kk:
                m = sub[:kk] >= qq - np.timedelta64(120 * 86400, "s")
                cols["p_fraud_recent"][rows[j]] = fr[:kk][m].sum()
        o = np.argsort(q)
        qs = q[o]
        cols["p_claims_30d"][rows] = _past_count(qs, q, 30)
        cols["p_n_60"][rows] = _past_count(qs, q, 60)
        cols["p_n_90"][rows] = _past_count(qs, q, 90)
        a_cum = np.concatenate([[0], np.cumsum(auto_flag[rows][o])])
        n_cum = np.concatenate([[0], np.cumsum(near_flag[rows][o])])
        hi = np.searchsorted(qs, q, side="left")
        lo60 = np.searchsorted(qs, q - np.timedelta64(60 * 86400, "s"), side="left")
        lo90 = np.searchsorted(qs, q - np.timedelta64(90 * 86400, "s"), side="left")
        cols["p_auto_60"][rows] = a_cum[hi] - a_cum[lo60]
        cols["p_near_90"][rows] = n_cum[hi] - n_cum[lo90]
    f["p_lab_n"] = cols["p_lab_n"]
    f["p_fraud_n"] = cols["p_fraud_n"]
    f["p_rate"] = (cols["p_fraud_n"] + PRIOR_RATE * PRIOR_WEIGHT) / (cols["p_lab_n"] + PRIOR_WEIGHT)
    f["p_fraud_recent_120d"] = cols["p_fraud_recent"]
    f["p_auto_lab_n"] = cols["p_auto_lab_n"]
    f["p_auto_fraud_n"] = cols["p_auto_fraud_n"]
    f["p_claims_30d"] = cols["p_claims_30d"]
    f["p_auto_share_60d"] = np.where(cols["p_n_60"] > 0, cols["p_auto_60"] / np.maximum(cols["p_n_60"], 1), 0)
    f["p_near_thr_share_90d"] = np.where(cols["p_n_90"] > 0, cols["p_near_90"] / np.maximum(cols["p_n_90"], 1), 0)

    # ---- serial history ----
    ser = norm_serial(d["product_serial"])
    tmp = pd.DataFrame({"ser": ser.values, "ts": d["ts"].values, "pid": d["partner_id"].values}, index=d.index)
    tmp = tmp.sort_values("ts", kind="stable")
    tmp["serial_prior"] = tmp.groupby("ser").cumcount()
    tmp["same_partner_prior"] = tmp.groupby(["ser", "pid"]).cumcount()
    f["serial_prior"] = tmp["serial_prior"].reindex(d.index)
    f["serial_prior_other_partner"] = (tmp["serial_prior"] - tmp["same_partner_prior"]).reindex(d.index)

    a = f["auto_approved"]
    f["auto_x_prate"] = a * f["p_rate"]
    f["auto_x_new"] = a * f["partner_new"]
    f["auto_x_near"] = a * f["near_threshold"]
    f["auto_x_recentfraud"] = a * np.minimum(f["p_fraud_recent_120d"], 5)
    return f[FEATURES + EXTRA]
