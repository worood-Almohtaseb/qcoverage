"""Verification of the mathematical properties of the coverage models (Task 3).

Each test is the numerical counterpart of a proposition in Section 2.5.5:
property-based tests over thousands of random cases, exhaustive enumeration
for small histories, and Monte Carlo agreement with the closed form.
"""

from itertools import combinations, permutations
from math import comb

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qcoverage import models as M

TOL = 1e-12


@st.composite
def history(draw, max_n=40, max_m=11):
    """A user history: n posts, and r_j <= n covering posts for each of m items."""
    n = draw(st.integers(1, max_n))
    m = draw(st.integers(1, max_m))
    r = np.array(draw(st.lists(st.integers(0, n), min_size=m, max_size=m)))
    return n, r


# ---- P1 boundedness ------------------------------------------------------------
@settings(max_examples=500, deadline=None)
@given(history())
def test_P1_bounded(h):
    n, r = h
    c = M.curve_comb(n, r)
    assert np.all(c >= -TOL) and np.all(c <= 1 + TOL)


# ---- P2 boundary conditions ----------------------------------------------------
@settings(max_examples=500, deadline=None)
@given(history())
def test_P2_boundaries(h):
    n, r = h
    assert M.f_comb(n, r, 0) == pytest.approx(0.0, abs=TOL)
    assert M.f_comb(n, r, n) == pytest.approx(float((r > 0).mean()), abs=TOL)   # = C_u


# ---- P3 monotonicity -------------------------------------------------------------
@settings(max_examples=500, deadline=None)
@given(history())
def test_P3_monotone(h):
    n, r = h
    assert np.all(np.diff(M.curve_comb(n, r)) >= -TOL)


# ---- P4 discrete concavity -------------------------------------------------------
@settings(max_examples=500, deadline=None)
@given(history())
def test_P4_concave(h):
    n, r = h
    assert np.all(np.diff(M.curve_comb(n, r), n=2) <= TOL)


# ---- marginal-gain identity used in the proofs of P3 and P4 ---------------------
@settings(max_examples=500, deadline=None)
@given(st.integers(1, 60).flatmap(lambda n: st.tuples(st.just(n), st.integers(0, n),
                                                      st.integers(0, n - 1))))
def test_marginal_gain_closed_form(t):
    n, r, k = t
    direct = M.p_cover_comb(n, r, k + 1) - M.p_cover_comb(n, r, k)
    assert M.marginal_gain_closed(n, r, k) == pytest.approx(direct, abs=1e-12)


# ---- P5 independent model is a lower bound ------------------------------------
@settings(max_examples=500, deadline=None)
@given(history())
def test_P5_independent_below_exact(h):
    n, r = h
    ind, cmb = M.curve_ind(n, r), M.curve_comb(n, r)
    assert np.all(ind <= cmb + TOL)
    assert ind[0] == pytest.approx(cmb[0]) and ind[1] == pytest.approx(cmb[1])


def test_P5_independent_never_saturates():
    n, r = 6, np.array([3])          # 0 < c < 1
    assert M.f_ind(n, r, n) < M.f_comb(n, r, n) == 1.0


# ---- exactness: closed form equals enumeration of every subset ------------------
@pytest.mark.parametrize("seed", range(25))
def test_closed_form_equals_subset_enumeration(seed):
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(1, 9)), int(rng.integers(1, 6))
    A = rng.integers(0, 2, size=(n, m))
    r = A.sum(axis=0)
    for k in range(n + 1):
        subsets = list(combinations(range(n), k))
        exact = np.mean([A[list(s)].max(axis=0).mean() if k else 0.0 for s in subsets])
        assert M.f_comb(n, r, k) == pytest.approx(exact, abs=1e-12)


# ---- P6: random-order average of the chronological curve equals F_comb ----------
@pytest.mark.parametrize("seed", range(10))
def test_P6_average_over_orderings(seed):
    rng = np.random.default_rng(100 + seed)
    n, m = int(rng.integers(1, 7)), int(rng.integers(1, 5))
    A = rng.integers(0, 2, size=(n, m))
    avg = np.mean([M.curve_emp(A[list(p)]) for p in permutations(range(n))], axis=0)
    assert np.allclose(avg, M.curve_comb(n, A.sum(axis=0)), atol=1e-12)


# ---- Monte Carlo agreement ------------------------------------------------------
def test_monte_carlo_agrees_with_closed_form():
    rng = np.random.default_rng(7)
    n, r, k, sims = 30, 4, 6, 200_000
    hits = np.zeros(n, dtype=bool)
    hits[:r] = True
    draws = np.argsort(rng.random((sims, n)), axis=1)[:, :k]
    est = hits[draws].any(axis=1).mean()
    se = np.sqrt(est * (1 - est) / sims)
    assert abs(est - M.p_cover_comb(n, r, k)) < 4 * se


# ---- input validation -----------------------------------------------------------
@pytest.mark.parametrize("n,r,k", [(0, 0, 0), (5, 6, 1), (5, -1, 1), (5, 2, 6), (5, 2, -1)])
def test_invalid_inputs_rejected(n, r, k):
    with pytest.raises(ValueError):
        M.p_cover_comb(n, r, k)


def test_hypergeometric_identity_with_scipy():
    from scipy.stats import hypergeom
    for n in range(1, 25):
        for r in range(n + 1):
            for k in range(n + 1):
                assert M.p_cover_comb(n, r, k) == pytest.approx(
                    1 - hypergeom.pmf(0, n, r, k), abs=1e-10)
    assert comb(3, 5) == 0   # convention C(a, b) = 0 for b > a relied on above


# ---- P7: expected position of the first covering post -----------------------------
@pytest.mark.parametrize("seed", range(10))
def test_P7_expected_first_cover_by_enumeration(seed):
    rng = np.random.default_rng(300 + seed)
    n = int(rng.integers(1, 8))
    r = int(rng.integers(1, n + 1))
    hits = np.zeros(n, dtype=bool)
    hits[:r] = True
    first = [1 + int(np.argmax(hits[list(p)])) for p in permutations(range(n))]
    assert np.mean(first) == pytest.approx(M.expected_posts_to_first_cover(n, r), abs=1e-12)


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 60).flatmap(lambda n: st.tuples(st.just(n), st.integers(1, n))))
def test_P7_equals_sum_of_survival(t):
    n, r = t
    surv = sum(1 - M.p_cover_comb(n, r, k) for k in range(n + 1))
    assert M.expected_posts_to_first_cover(n, r) == pytest.approx(surv, abs=1e-9)


def test_P7_never_covered_is_infinite():
    assert M.expected_posts_to_first_cover(5, 0) == float("inf")
