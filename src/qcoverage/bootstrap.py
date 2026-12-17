"""Task 4: user-level (cluster) bootstrap.

Users, not posts, are resampled with replacement, so dependence between posts of
the same user is kept. For bootstrap sample b with user multiplicities w_u:

    C_j^(b) = sum_u w_u r_uj / sum_u w_u n_u

The SAME resampled users are used for every prompt configuration, so differences
between configurations get valid paired confidence intervals.
This accounts for within-user dependence; it does not correct LLM labelling
errors or the selection of the dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .coverage import user_counts
from .entropy import entropy_or_nan


def resample_weights(n_users: int, B: int, seed: int) -> np.ndarray:
    """(B x U) matrix of how many times each user is drawn in each sample."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_users, size=(B, n_users))
    W = np.zeros((B, n_users), dtype=np.int32)
    np.add.at(W, (np.arange(B)[:, None], idx), 1)
    return W


def bootstrap_stats(n_u: np.ndarray, r_uj: np.ndarray, W: np.ndarray) -> dict[str, np.ndarray]:
    """Item coverage, global coverage, minimum coverage and entropy for every sample."""
    C = (W @ r_uj) / (W @ n_u)[:, None]                  # (B x m)
    H = np.array([entropy_or_nan(c) for c in C])
    return {"C": C, "C_G": C.mean(axis=1), "C_min": C.min(axis=1), "H": H}


def percentile_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    if np.all(np.isnan(x)):
        return float("nan"), float("nan")
    return float(np.nanpercentile(x, 100 * a)), float(np.nanpercentile(x, 100 * (1 - a)))


def run(matrices: dict[str, pd.DataFrame], users: pd.Series, B: int, seed: int) -> dict:
    """Bootstrap every configuration on one shared set of resampled users."""
    first = next(iter(matrices.values()))
    n_u, _ = user_counts(first, users)
    W = resample_weights(len(n_u), B, seed)
    items = list(first.columns)

    samples, item_rows, summ_rows = {}, [], []
    for conf, A in matrices.items():
        n_c, r_c = user_counts(A, users)
        assert n_c.index.equals(n_u.index), "user order must match across configurations"
        s = bootstrap_stats(n_c.to_numpy(float), r_c.to_numpy(float), W)
        samples[conf] = s
        point = A.mean(axis=0).to_numpy()
        for j, it in enumerate(items):
            lo, hi = percentile_ci(s["C"][:, j])
            item_rows.append({"config": conf, "item": it, "coverage": point[j],
                              "ci_low": lo, "ci_high": hi})
        for stat, pt in [("C_G", point.mean()), ("C_min", point.min()),
                         ("H", entropy_or_nan(point))]:
            lo, hi = percentile_ci(s[stat])
            summ_rows.append({"config": conf, "statistic": stat, "estimate": pt,
                              "ci_low": lo, "ci_high": hi})

    diff_rows = []
    confs = list(matrices)
    for a in range(len(confs)):
        for b in range(a + 1, len(confs)):
            ca, cb = confs[a], confs[b]
            for stat in ["C_G", "C_min", "H"]:
                d = samples[cb][stat] - samples[ca][stat]
                lo, hi = percentile_ci(d)
                pt = next(r["estimate"] for r in summ_rows if r["config"] == cb and r["statistic"] == stat) \
                    - next(r["estimate"] for r in summ_rows if r["config"] == ca and r["statistic"] == stat)
                diff_rows.append({"comparison": f"{cb} - {ca}", "statistic": stat,
                                  "difference": pt, "ci_low": lo, "ci_high": hi,
                                  "ci_excludes_0": bool(lo > 0 or hi < 0)})
            for j, it in enumerate(items):
                d = samples[cb]["C"][:, j] - samples[ca]["C"][:, j]
                lo, hi = percentile_ci(d)
                pt = matrices[cb][it].mean() - matrices[ca][it].mean()
                diff_rows.append({"comparison": f"{cb} - {ca}", "statistic": f"C_{it}",
                                  "difference": pt, "ci_low": lo, "ci_high": hi,
                                  "ci_excludes_0": bool(lo > 0 or hi < 0)})

    return {"items": pd.DataFrame(item_rows), "summary": pd.DataFrame(summ_rows),
            "differences": pd.DataFrame(diff_rows), "n_users": len(n_u), "B": B}
