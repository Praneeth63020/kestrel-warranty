"""Candidate models and the business metrics used to compare them."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GOODWILL_PER_HELD_GENUINE = 380   # policy §4
COST_PER_REVIEW = 260             # policy §4 "blended cost of a service contact" (assumed = one review)
MONTHLY_CAPACITY = 40             # policy §5


def make_model(kind: str, seed: int = 0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed)
    raise ValueError(kind)


def expected_net_saving(p: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Rupees gained by sending this claim to the desk instead of paying it."""
    return p * amount - (1 - p) * GOODWILL_PER_HELD_GENUINE - COST_PER_REVIEW


def capacity_metrics(y: np.ndarray, amount: np.ndarray, rank_score: np.ndarray, k: int) -> dict:
    """Review the top-k claims by rank_score; count what that stops and costs."""
    order = np.argsort(-rank_score, kind="stable")[:k]
    caught = y[order] == 1
    stopped = float(amount[order][caught].sum())
    held = int((~caught).sum())
    return {
        "reviewed": len(order),
        "fraud_caught": int(caught.sum()),
        "fraud_total": int(y.sum()),
        "rupees_stopped": stopped,
        "rupees_fraud_total": float(amount[y == 1].sum()),
        "genuine_held": held,
        "net_rupees": stopped - held * GOODWILL_PER_HELD_GENUINE - len(order) * COST_PER_REVIEW,
    }


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    if y.sum() == 0 or y.sum() == len(y):
        return {"auc": np.nan, "ap": np.nan}
    return {"auc": roc_auc_score(y, score), "ap": average_precision_score(y, score)}


def accuracy_at(y: np.ndarray, score: np.ndarray, thr: float = 0.5) -> float:
    return float(((score >= thr).astype(int) == y).mean())
