"""Task 1: coverage metrics on the binary coverage matrix A (n posts x m items).

    C_j   = (1/n)  sum_i a_ij                 item-level coverage
    R_i   = (1/m)  sum_j a_ij                 post-level coverage
    C_G   = (1/nm) sum_i sum_j a_ij           global coverage  (= mean_j C_j = mean_i R_i)
    C_min = min_j C_j                         least represented item
    C_u   = (1/m)  sum_j max_{i in P_u} a_ij  user-level coverage
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check_binary(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError("coverage matrix must be 2-D (posts x items)")
    if A.size and not np.isin(A, (0, 1)).all():
        raise ValueError("coverage matrix must contain only 0 and 1")
    return A.astype(np.int64)


def item_coverage(A) -> np.ndarray:
    return _check_binary(A).mean(axis=0)


def post_coverage(A) -> np.ndarray:
    return _check_binary(A).mean(axis=1)


def global_coverage(A) -> float:
    return float(_check_binary(A).mean())


def min_coverage(A) -> float:
    return float(item_coverage(A).min())


def user_counts(A: pd.DataFrame, users: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """n_u (posts per user) and r_uj (posts of user u covering item j)."""
    users = users.reindex(A.index)
    n_u = users.groupby(users).size()
    r_uj = A.groupby(users.values).sum().reindex(n_u.index)
    return n_u, r_uj


def user_coverage(A: pd.DataFrame, users: pd.Series) -> pd.Series:
    """C_u: share of items answered by at least one of the user's posts."""
    users = users.reindex(A.index)
    return (A.groupby(users.values).max() > 0).mean(axis=1)


def summary(A: pd.DataFrame, users: pd.Series) -> dict[str, float]:
    cu = user_coverage(A, users)
    return {
        "n_posts": int(A.shape[0]),
        "m_items": int(A.shape[1]),
        "global_coverage": global_coverage(A),
        "min_coverage": min_coverage(A),
        "min_item": str(A.columns[int(np.argmin(item_coverage(A)))]),
        "max_coverage": float(item_coverage(A).max()),
        "mean_items_per_post": float(A.sum(axis=1).mean()),
        "share_posts_zero_items": float((A.sum(axis=1) == 0).mean()),
        "n_users": len(cu),
        "mean_user_coverage": float(cu.mean()),
        "median_user_coverage": float(cu.median()),
    }
