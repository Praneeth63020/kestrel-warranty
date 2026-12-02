"""Scoring service: one claim in, score + recommendation + reasons out.

Uses the same feature code as training. Partner and serial history comes from
the data pack in data/ (kept out of git per policy §10). If the model file is
missing it is trained on startup; if the data is missing the server still
starts and answers with a clear error instead of a wrong score.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from kestrel.explain import explain
from kestrel.features import build_features, load_raw, norm_serial
from kestrel.models import COST_PER_REVIEW, GOODWILL_PER_HELD_GENUINE

EXPORT_DATE = pd.Timestamp("2026-07-01")
WATCHLIST_MIN_FRAUDS = 2     # confirmed frauds on auto-approved claims

REQUIRED = {
    "claim_id": str, "submitted_at": str, "partner_id": str, "sku": str, "product_serial": str,
    "days_since_purchase": int, "claim_amount_inr": float, "photo_attached": str,
    "partner_inspected": str, "claim_description": str, "customer_prior_claims": int,
}
OPTIONAL = {"inspector_note": str, "source": str}


class ValidationError(Exception):
    pass


class Service:
    def __init__(self, data_dir="data", model_dir="model"):
        self.ready = False
        self.problem = None
        self.data_dir, self.model_dir = data_dir, model_dir
        try:
            self.claims, self.partners, self.products = load_raw(data_dir)
        except FileNotFoundError as e:
            self.problem = (f"Claims data not found ({e.filename}). Copy the data pack CSVs into "
                            f"'{data_dir}/' as described in the README, then restart.")
            return
        mp = Path(model_dir) / "scorer.joblib"
        if not mp.exists():
            from kestrel import train
            train.main(data_dir=data_dir, out_dir=model_dir)   # never overwrite the committed predictions.csv
        self.scorer = joblib.load(mp)
        self.meta = json.loads((Path(model_dir) / "meta.json").read_text())
        self.claims["ser"] = norm_serial(self.claims["product_serial"])
        self.known_skus = set(self.products["sku"])
        self.ready = True

    # ---------- input ----------
    def validate(self, rec: dict) -> tuple[dict, list[str]]:
        if not isinstance(rec, dict):
            raise ValidationError("Send one claim as a JSON object.")
        missing = [k for k in REQUIRED if rec.get(k) in (None, "")]
        if missing:
            raise ValidationError(f"Missing field(s): {', '.join(missing)}")
        out, warnings = {}, []
        for k, t in {**REQUIRED, **OPTIONAL}.items():
            v = rec.get(k)
            if v in (None, ""):
                out[k] = None
                continue
            try:
                out[k] = t(v)
            except (TypeError, ValueError):
                raise ValidationError(f"Field '{k}' should be {t.__name__}, got {v!r}")
        try:
            pd.Timestamp(out["submitted_at"])
        except (ValueError, TypeError):
            raise ValidationError("submitted_at should look like 2026-07-14 10:30")
        for k in ("photo_attached", "partner_inspected"):
            out[k] = out[k].strip().upper()[:1]
            if out[k] not in ("Y", "N"):
                raise ValidationError(f"{k} should be Y or N")
        if out["claim_amount_inr"] <= 0:
            raise ValidationError("claim_amount_inr must be positive")
        if out["sku"] not in self.known_skus:
            raise ValidationError(f"Unknown sku '{out['sku']}'")
        if out["partner_id"] not in set(self.partners["partner_id"]):
            warnings.append("Partner not in the partner master: no onboarding date or history, score is less reliable.")
        if len(str(rec.get("claim_description", ""))) > 40:
            warnings.append("Claim description contains extra free text; only the fault phrase is used.")
        if pd.Timestamp(out["submitted_at"]) > EXPORT_DATE + pd.Timedelta(days=120):
            warnings.append("Claim is more than 4 months after the last investigation outcomes the model has seen; "
                            "retrain with fresh outcomes.")
        out["source"] = out["source"] or "crm"
        return out, warnings

    # ---------- scoring ----------
    def score(self, rec: dict) -> dict:
        if not self.ready:
            return {"error": self.problem, "status": 503}
        r, warnings = self.validate(rec)
        ser = norm_serial(pd.Series([r["product_serial"]]))[0]
        hist = self.claims[((self.claims["partner_id"] == r["partner_id"]) | (self.claims["ser"] == ser))
                           & (self.claims["claim_id"] != r["claim_id"])]
        hist = hist.drop(columns=["ser"])
        new = pd.DataFrame([{**r, "is_fraud": np.nan, "split": "live"}])
        new["ts"] = pd.to_datetime(new["submitted_at"])
        frame = pd.concat([hist, new], ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
        X = build_features(frame, self.partners, self.products, label_cutoff=EXPORT_DATE)
        X1 = X.loc[frame.index[frame["claim_id"] == r["claim_id"]][-1:]]
        res = explain(self.scorer, X1, r, self.meta["reference_genuine"])
        row = X1.iloc[0]

        thr = self.meta["desk_threshold_score"]
        on_watchlist = row["p_auto_fraud_n"] >= WATCHLIST_MIN_FRAUDS
        s, ev = res["score"], res["expected_net_saving_if_reviewed_inr"]
        if s >= thr and ev > 0:
            action = "HOLD - send to investigation desk before paying"
        elif on_watchlist and row["auto_approved"]:
            action = "DO NOT AUTO-APPROVE - require partner inspection (partner is on the fraud watchlist)"
        elif s >= thr:
            action = "PAY - but add to this month's partner audit list (too small to justify holding the customer)"
        else:
            action = "PAY"
        band = "high" if s >= thr else ("medium" if s >= thr / 3 else "low")
        return {
            "claim_id": r["claim_id"],
            "score": s,
            "risk_band": band,
            "recommendation": action,
            "expected_net_saving_if_reviewed_inr": ev,
            "partner_on_watchlist": bool(on_watchlist),
            "reasons": res["reasons"],
            "counter_reasons": res["counter_reasons"],
            "warnings": warnings,
            "how_to_read": (f"Score is the estimated chance this claim is fraud. About 40 claims a month score above "
                            f"{thr:.2f}; those are the desk's review list. Expected saving = score x amount "
                            f"- (1 - score) x Rs {GOODWILL_PER_HELD_GENUINE} goodwill - Rs {COST_PER_REVIEW} review cost."),
            "model": {"trained_on_outcomes_up_to": self.meta["label_cutoff"],
                      "desk_threshold_score": round(thr, 4)},
        }

    def example(self, claim_id: str | None = None) -> dict:
        if not self.ready:
            return {"error": self.problem}
        test = self.claims[self.claims["split"] == "test"]
        row = test[test["claim_id"] == claim_id] if claim_id else test.sample(1, random_state=None)
        if row.empty:
            return {"error": f"claim {claim_id} not found in the unlabelled set"}
        cols = list(REQUIRED) + list(OPTIONAL)
        d = row.iloc[0][cols].to_dict()
        return {k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v))
                for k, v in d.items()}
