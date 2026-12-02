"""Train the shipped model on every labelled claim and score the unlabelled ones.

Run:  python -m kestrel.train
Writes: predictions.csv (repo root), model/scorer.joblib, model/meta.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from kestrel.features import build_features, load_raw
from kestrel.models import MONTHLY_CAPACITY, expected_net_saving
from kestrel.scorer import Scorer

EXPORT_DATE = pd.Timestamp("2026-07-01")   # all labelled claims are before this


def main(data_dir="data", out_dir="."):
    claims, partners, products = load_raw(data_dir)
    X = build_features(claims, partners, products, label_cutoff=EXPORT_DATE)
    lab = claims["is_fraud"].notna() & (claims["split"] == "train")
    y = claims.loc[lab, "is_fraud"].astype(int).values
    scorer = Scorer().fit(X.loc[lab], y, claims.loc[lab, "ts"])

    test = claims["split"] == "test"
    p = scorer.predict(X.loc[test])
    sub = pd.read_csv(f"{data_dir}/sample_submission.csv")[["claim_id"]]
    pred = pd.DataFrame({"claim_id": claims.loc[test, "claim_id"].values, "score": np.round(p, 6)})
    pred = sub.merge(pred, on="claim_id", how="left")
    assert pred["score"].notna().all() and len(pred) == len(sub)
    Path(out_dir).mkdir(exist_ok=True)
    pred.to_csv(Path(out_dir) / "predictions.csv", index=False)

    # Threshold that sends about 40 claims a month to the desk on recent volume.
    amt = claims.loc[test, "claim_amount_inr"].values
    months = claims.loc[test, "ts"].dt.to_period("M").nunique()
    k = MONTHLY_CAPACITY * months
    desk_threshold = float(np.sort(p)[::-1][k - 1])

    genuine = X.loc[lab][y == 0]
    ref = {c: float(genuine[c].median()) for c in
           ["amount_to_list", "partner_age_days", "days_since_purchase", "warranty_used",
            "p_claims_30d", "p_auto_share_60d", "p_near_thr_share_90d"]}
    meta = {
        "trained_on_rows": int(lab.sum()), "trained_frauds": int(y.sum()),
        "label_cutoff": str(EXPORT_DATE.date()), "auto_base_rate": scorer.auto_base_rate,
        "desk_threshold_score": desk_threshold, "reference_genuine": ref,
        "test_rows": int(test.sum()),
        "test_claims_over_threshold_per_month": float((p >= desk_threshold).sum() / months),
        "test_positive_ev_per_month": float((expected_net_saving(p, amt) > 0).sum() / months),
    }
    Path("model").mkdir(exist_ok=True)
    joblib.dump(scorer, "model/scorer.joblib")
    Path("model/meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return scorer, X, claims


if __name__ == "__main__":
    main()
