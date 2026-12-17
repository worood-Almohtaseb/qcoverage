"""Agreement between LLM labels and human labels (revised Table 4).

The original Table 4 reported support-weighted averages, where recall equals
accuracy by construction and the majority 'unrelated' class dominates. Here we
report metrics for the positive class ('related'), macro averages and Cohen's
kappa, with the weighted values kept only to show they reproduce the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_recall_fscore_support


def _prf(y, p, average):
    return precision_recall_fscore_support(y, p, average=average, zero_division=0)[:3]


def item_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    pos = _prf(y_true, y_pred, "binary")
    mac = _prf(y_true, y_pred, "macro")
    wgt = _prf(y_true, y_pred, "weighted")
    kappa = cohen_kappa_score(y_true, y_pred) if len(set(y_true) | set(y_pred)) > 1 else np.nan
    return {
        "n": len(y_true), "human_related": int(y_true.sum()), "llm_related": int(y_pred.sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_related": pos[0], "recall_related": pos[1], "f1_related": pos[2],
        "f1_macro": mac[2], "kappa": kappa,
        "precision_weighted": wgt[0], "recall_weighted": wgt[1], "f1_weighted": wgt[2],
    }


def f1_ci_by_user(y_true, y_pred, users, B: int, seed: int) -> tuple[float, float]:
    """95% CI for related-class F1, resampling users (posts of one user stay together)."""
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(users))).groupby(np.asarray(users)).apply(list).tolist()
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        vals.append(_prf(y_true[idx], y_pred[idx], "binary")[2])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar_exact(y_true, pred_a, pred_b) -> dict[str, float]:
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    only_a, only_b = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = 1.0 if only_a + only_b == 0 else binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": float(p)}


POSITIVE_CLASS_COLS = ["precision_related", "recall_related", "f1_related", "kappa", "f1_macro"]


def evaluate(human: pd.DataFrame, matrices: dict[str, pd.DataFrame], users: pd.Series,
             B: int, seed: int, min_positives: int = 5) -> dict[str, pd.DataFrame]:
    """Per item and configuration. Items with fewer than `min_positives` human 'related'
    posts get positive-class metrics reported as not estimable (NaN), and are left out
    of the configuration ranking."""
    rows, tests = [], []
    confs = list(matrices)
    for item in human.columns:
        h = human[item].dropna().astype(int)
        y = h.to_numpy()
        u = users.reindex(h.index).to_numpy()
        preds = {c: matrices[c].loc[h.index, item].to_numpy() for c in confs}
        estimable = int(y.sum()) >= min_positives
        for c in confs:
            m = item_metrics(y, preds[c])
            lo, hi = f1_ci_by_user(y, preds[c], u, B, seed) if estimable else (np.nan, np.nan)
            if not estimable:
                m.update({k: np.nan for k in POSITIVE_CLASS_COLS})
            rows.append({"item": item, "config": c, **m, "f1_related_ci_low": lo,
                         "f1_related_ci_high": hi, "n_users": len(set(u)),
                         "estimable": estimable})
        for a in range(len(confs)):
            for b in range(a + 1, len(confs)):
                tests.append({"item": item, "first": confs[a], "second": confs[b],
                              "identical_predictions": bool((preds[confs[a]] == preds[confs[b]]).all()),
                              **mcnemar_exact(y, preds[confs[a]], preds[confs[b]])})
    table = pd.DataFrame(rows)
    ranking = (table[table["estimable"]]
               .groupby("config")[["f1_related", "f1_macro", "kappa", "f1_weighted"]]
               .mean().sort_values("f1_related", ascending=False))
    ranking["n_items"] = table[table["estimable"]].groupby("config").size()
    return {"table4": table, "mcnemar": pd.DataFrame(tests), "ranking": ranking}


def choose_primary(ranking: pd.DataFrame) -> str:
    """Pre-registered rule: highest mean related-class F1 across items."""
    return str(ranking.index[0])
