"""Task 3: cumulative coverage models for one user's post history.

Notation: user u has n posts; r_j of them cover item j; k posts are analysed.

With-replacement (independent / binomial) model
    P_ind_j(k) = 1 - (1 - r_j/n)^k
    F_ind(k)   = (1/m) sum_j P_ind_j(k)

Without-replacement (exact combinatorial / hypergeometric) model
    P_comb_j(k) = 1 - C(n - r_j, k) / C(n, k)          (Hurlbert 1971 rarefaction)
    F_comb(k)   = (1/m) sum_j P_comb_j(k)

Empirical chronological coverage (posts in time order)
    F_emp(k) = (1/m) sum_j max_{1<=i<=k} a_ij

Properties proved in the manuscript and checked numerically in tests/:
    P1  0 <= F_comb(k) <= 1
    P2  F_comb(0) = 0 and F_comb(n) = C_u
    P3  F_comb(k+1) >= F_comb(k)                         (0 <= k <= n-1)
    P4  F_comb(k+2) - F_comb(k+1) <= F_comb(k+1) - F_comb(k)  (0 <= k <= n-2)
        via  Delta_j(k) = C(n-k-1, r_j-1) / C(n, r_j)  for r_j >= 1, else 0
    P5  F_ind(k) <= F_comb(k), equality at k = 0, 1
    P6  F_comb(k) = average of F_emp(k) over all n! orderings of the posts
    P7  E[position of the first covering post] = (n + 1) / (r_j + 1)  for r_j >= 1
"""

from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd


def _validate(n: int, r: int, k: int) -> None:
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0 <= r <= n:
        raise ValueError(f"r must satisfy 0 <= r <= n (r={r}, n={n})")
    if not 0 <= k <= n:
        raise ValueError(f"k must satisfy 0 <= k <= n (k={k}, n={n})")


# ---------- single item -------------------------------------------------------

def p_cover_comb(n: int, r: int, k: int) -> float:
    """P(at least one of k posts drawn without replacement covers the item)."""
    _validate(n, r, k)
    return 1.0 - comb(n - r, k) / comb(n, k)   # comb(a, b) = 0 when b > a


def p_cover_ind(n: int, r: int, k: int) -> float:
    """P(at least one of k independent draws with replacement covers the item)."""
    _validate(n, r, k)
    return 1.0 - (1.0 - r / n) ** k


def marginal_gain_closed(n: int, r: int, k: int) -> float:
    """Delta(k) = P_comb(k+1) - P_comb(k) in closed form (0 <= k <= n-1)."""
    _validate(n, r, k)
    if k > n - 1:
        raise ValueError("marginal gain is defined for 0 <= k <= n-1")
    if r == 0:
        return 0.0
    return comb(n - k - 1, r - 1) / comb(n, r)


def expected_posts_to_first_cover(n: int, r: int) -> float:
    """Expected number of posts read (random order) until item j is first covered.

    For r >= 1 the position T of the first covering post satisfies
    P(T > k) = C(n - r, k) / C(n, k), so E[T] = sum_k P(T > k) = (n + 1) / (r + 1).
    Undefined (inf) when the user's history never covers the item (r = 0).
    """
    _validate(n, r, 0)
    return float("inf") if r == 0 else (n + 1) / (r + 1)


# ---------- whole questionnaire ----------------------------------------------

def f_comb(n: int, r: np.ndarray, k: int) -> float:
    return float(np.mean([p_cover_comb(n, int(rj), k) for rj in r]))


def f_ind(n: int, r: np.ndarray, k: int) -> float:
    return float(np.mean([p_cover_ind(n, int(rj), k) for rj in r]))


def curve_comb(n: int, r: np.ndarray, k_max: int | None = None) -> np.ndarray:
    k_max = n if k_max is None else k_max
    return np.array([f_comb(n, r, k) for k in range(k_max + 1)])


def curve_ind(n: int, r: np.ndarray, k_max: int | None = None) -> np.ndarray:
    k_max = n if k_max is None else k_max
    return np.array([f_ind(n, r, k) for k in range(k_max + 1)])


def curve_emp(A_ordered: np.ndarray, k_max: int | None = None) -> np.ndarray:
    """F_emp(k) for k = 0..k_max from a (posts x items) matrix already in time order."""
    A_ordered = np.asarray(A_ordered)
    n = A_ordered.shape[0]
    k_max = n if k_max is None else k_max
    cum = np.maximum.accumulate(A_ordered[:k_max], axis=0).mean(axis=1)
    return np.concatenate([[0.0], cum])


# ---------- cohort analysis ---------------------------------------------------

def user_histories(A: pd.DataFrame, meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each user's coverage rows in chronological order (ties broken by Post_ID)."""
    m = meta.reindex(A.index).assign(_pid=A.index)
    m = m.sort_values(["User_ID", "created_at", "_pid"], kind="stable")
    return {u: A.loc[g["_pid"]].to_numpy() for u, g in m.groupby("User_ID", sort=True)}


def cohort_curves(A: pd.DataFrame, meta: pd.DataFrame, k_max: int) -> dict:
    """Average F_ind, F_comb and F_emp over the fixed cohort of users with n_u >= k_max."""
    hist = {u: h for u, h in user_histories(A, meta).items() if len(h) >= k_max}
    if not hist:
        raise ValueError(f"no user has at least {k_max} posts")
    ind, cmb, emp, items = [], [], [], []
    for h in hist.values():
        n, r = h.shape[0], h.sum(axis=0)
        ind.append(curve_ind(n, r, k_max))
        cmb.append(curve_comb(n, r, k_max))
        emp.append(curve_emp(h, k_max))
        items.append([[p_cover_comb(n, int(rj), k) for rj in r] for k in range(k_max + 1)])
    k = np.arange(k_max + 1)
    curves = pd.DataFrame({
        "k": k,
        "F_ind": np.mean(ind, axis=0),
        "F_comb": np.mean(cmb, axis=0),
        "F_emp": np.mean(emp, axis=0),
    })
    curves["marginal_gain_comb"] = curves["F_comb"].diff()
    per_item = pd.DataFrame(np.mean(items, axis=0), columns=A.columns).assign(k=k)
    return {"cohort_size": len(hist), "curves": curves, "per_item": per_item,
            "users": sorted(hist)}


def full_history_curves(A: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Saturation view: F_comb(k)/C_u for every user over their whole history."""
    rows = []
    for u, h in user_histories(A, meta).items():
        n, r = h.shape[0], h.sum(axis=0)
        c_u = float((r > 0).mean())
        for k, f in enumerate(curve_comb(n, r)):
            rows.append({"user": u, "n_u": n, "k": k, "F_comb": f, "C_u": c_u,
                         "saturation": f / c_u if c_u > 0 else np.nan})
    return pd.DataFrame(rows)


def posts_needed(A: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Which items need more posts? Per item, over all users:

    share_users_covering   share of users whose whole history covers the item
    mean/median_posts_to_first_cover  E[T] = (n_u+1)/(r_uj+1) among those users
    """
    rows = []
    hist = user_histories(A, meta)
    for j, item in enumerate(A.columns):
        e = [expected_posts_to_first_cover(len(h), int(h[:, j].sum())) for h in hist.values()]
        finite = np.array([x for x in e if np.isfinite(x)])
        rows.append({"item": item, "n_users": len(e),
                     "share_users_covering": len(finite) / len(e),
                     "mean_posts_to_first_cover": float(finite.mean()) if len(finite) else np.nan,
                     "median_posts_to_first_cover": float(np.median(finite)) if len(finite) else np.nan})
    return pd.DataFrame(rows)


def saturation_summary(full: pd.DataFrame, k_max: int) -> pd.DataFrame:
    """Mean share of each user's attainable coverage C_u reached after k posts
    (cohort: users with n_u >= k_max and C_u > 0)."""
    ok = full[(full["n_u"] >= k_max) & (full["C_u"] > 0) & (full["k"].between(1, k_max))]
    out = ok.groupby("k")["saturation"].agg(["mean", "median"]).reset_index()
    out["cohort_size"] = ok["user"].nunique()
    return out


def permutation_test(A: pd.DataFrame, meta: pd.DataFrame, k_max: int,
                     n_perm: int, seed: int) -> dict:
    """Is chronological order more (or less) informative than a random order?

    Statistic T = mean over cohort users and k = 1..k_max of (F_emp(k) - F_comb(k)).
    By P6, E[T] = 0 when the order is random. The null distribution is built by
    shuffling every user's posts independently. Two-sided Monte Carlo p-value.
    """
    rng = np.random.default_rng(seed)
    hist = [h for h in user_histories(A, meta).values() if len(h) >= k_max]
    t_obs = 0.0
    t_null = np.zeros(n_perm)
    for h in hist:
        n, r = h.shape[0], h.sum(axis=0)
        base = curve_comb(n, r, k_max)[1:]
        t_obs += (curve_emp(h, k_max)[1:] - base).mean()
        perms = np.argsort(rng.random((n_perm, n)), axis=1)[:, :k_max]   # (P, k_max)
        cum = np.maximum.accumulate(h[perms], axis=1).mean(axis=2)       # (P, k_max)
        t_null += (cum - base).mean(axis=1)
    t_obs /= len(hist)
    t_null /= len(hist)
    p = (1 + np.sum(np.abs(t_null) >= abs(t_obs))) / (1 + n_perm)
    return {"cohort_size": len(hist), "T_observed": float(t_obs),
            "null_mean": float(t_null.mean()), "null_sd": float(t_null.std(ddof=1)),
            "p_value": float(p), "n_permutations": n_perm}
