"""The shipped model: gradient boosting for general claim risk, combined with a
partner-level estimate for auto-approved claims.

Why two parts: on 1 May 2026 claims under Rs 2,000 stopped being inspected and
the fraud pattern changed overnight (from inflated large claims at a few
established franchises to small auto-approved claims at a few new partners).
A model trained mostly on the old pattern ranks the new one poorly until it
has seen enough of it. The partner-level part answers a simpler question - "of
this partner's auto-approved claims we have investigated, how many were
fraud?" - shrunk towards the base rate so one bad claim does not condemn a
partner.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kestrel.features import FEATURES, POLICY_CHANGE, build_features
from kestrel.models import make_model

AUTO_PRIOR_WEIGHT = 5.0   # pseudo-claims of base-rate evidence per partner
RECENT_WEIGHT = 10.0      # weight on post-policy training rows


class Scorer:
    def __init__(self, seeds=(0, 1, 2), use_partner_part=True, recent_weight=RECENT_WEIGHT):
        self.seeds = seeds
        self.use_partner_part = use_partner_part
        self.recent_weight = recent_weight
        self.models = []
        self.auto_base_rate = 0.02

    def fit(self, X: pd.DataFrame, y: np.ndarray, ts: pd.Series):
        w = np.where(ts.values >= np.datetime64(POLICY_CHANGE), self.recent_weight, 1.0)
        self.models = []
        for s in self.seeds:
            m = make_model("gbm", seed=s)
            m.fit(X[FEATURES], y, sample_weight=w)
            self.models.append(m)
        auto = X["auto_approved"].values == 1
        if auto.sum() >= 50:
            self.auto_base_rate = float(y[auto].mean())
        return self

    def gbm_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict_proba(X[FEATURES])[:, 1] for m in self.models], axis=0)

    def partner_proba(self, X: pd.DataFrame) -> np.ndarray:
        a = AUTO_PRIOR_WEIGHT
        p = (X["p_auto_fraud_n"].values + a * self.auto_base_rate) / (X["p_auto_lab_n"].values + a)
        return np.where(X["auto_approved"].values == 1, p, 0.0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        g = self.gbm_proba(X)
        if not self.use_partner_part:
            return g
        return np.maximum(g, self.partner_proba(X))


def fit_scorer(claims, partners, products, cutoff, **kw):
    X = build_features(claims, partners, products, label_cutoff=cutoff)
    lab = claims["is_fraud"].notna() & (claims["ts"] < cutoff)
    sc = Scorer(**kw).fit(X.loc[lab], claims.loc[lab, "is_fraud"].astype(int).values, claims.loc[lab, "ts"])
    return sc, X
