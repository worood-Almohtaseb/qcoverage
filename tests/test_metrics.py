"""Tests for Task 1 (coverage), Task 2 (entropy), Task 4 (bootstrap) and evaluation."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from qcoverage import bootstrap as B
from qcoverage import coverage as C
from qcoverage import entropy as E
from qcoverage import evaluation as V

binary = arrays(np.int8, st.tuples(st.integers(1, 60), st.integers(2, 11)), elements=st.integers(0, 1))


# ---- Task 1 ----------------------------------------------------------------------
def test_toy_matrix_values():
    A = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]])
    assert np.allclose(C.item_coverage(A), [0.75, 0.25, 0.25])
    assert np.allclose(C.post_coverage(A), [1 / 3, 2 / 3, 0, 2 / 3])
    assert C.global_coverage(A) == pytest.approx(5 / 12)
    assert C.min_coverage(A) == pytest.approx(0.25)


@settings(max_examples=300, deadline=None)
@given(binary)
def test_global_equals_mean_of_items_and_posts(A):
    g = C.global_coverage(A)
    assert g == pytest.approx(C.item_coverage(A).mean())
    assert g == pytest.approx(C.post_coverage(A).mean())


def test_user_coverage():
    A = pd.DataFrame([[1, 0, 0], [0, 1, 0], [0, 0, 0]], index=["a", "b", "c"],
                     columns=["Q1", "Q2", "Q3"])
    users = pd.Series(["u1", "u1", "u2"], index=A.index)
    cu = C.user_coverage(A, users)
    assert cu["u1"] == pytest.approx(2 / 3) and cu["u2"] == 0


def test_non_binary_rejected():
    with pytest.raises(ValueError):
        C.item_coverage(np.array([[0, 2]]))


# ---- Task 2 ----------------------------------------------------------------------
def test_entropy_extremes():
    assert E.normalized_entropy([0.2] * 11) == pytest.approx(1.0)
    assert E.normalized_entropy([0.5] + [0] * 10) == pytest.approx(0.0)
    assert E.effective_items([0.3] * 11) == pytest.approx(11.0)
    with pytest.raises(ValueError):
        E.normalized_entropy([0] * 11)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.floats(0, 1), min_size=2, max_size=20).filter(lambda x: sum(x) > 1e-9))
def test_entropy_bounds_and_scale_invariance(c):
    h = E.normalized_entropy(c)
    assert -1e-12 <= h <= 1 + 1e-12
    assert E.normalized_entropy(np.array(c) * 3.7) == pytest.approx(h, abs=1e-9)
    assert 1 - 1e-9 <= E.effective_items(c) <= len(c) + 1e-9


# ---- Task 4 ----------------------------------------------------------------------
def test_bootstrap_weights_sum_to_number_of_users():
    W = B.resample_weights(50, 200, seed=1)
    assert (W.sum(axis=1) == 50).all()


def test_bootstrap_is_deterministic_given_seed():
    assert (B.resample_weights(30, 100, 5) == B.resample_weights(30, 100, 5)).all()


def test_identity_weights_give_point_estimate():
    n_u = np.array([3.0, 5.0, 2.0])
    r = np.array([[1, 0], [2, 5], [0, 1]], dtype=float)
    s = B.bootstrap_stats(n_u, r, np.ones((1, 3)))
    assert np.allclose(s["C"][0], r.sum(0) / n_u.sum())


def test_bootstrap_run_end_to_end():
    rng = np.random.default_rng(0)
    idx = [f"p{i}" for i in range(300)]
    users = pd.Series([f"u{i % 40}" for i in range(300)], index=idx)
    mats = {c: pd.DataFrame(rng.integers(0, 2, (300, 4)), index=idx,
                            columns=["Q1", "Q2", "Q3", "Q4"]) for c in ["a", "b"]}
    res = B.run(mats, users, B=300, seed=1)
    it = res["items"]
    assert ((it["ci_low"] <= it["coverage"]) & (it["coverage"] <= it["ci_high"])).all()
    assert set(res["differences"]["comparison"]) == {"b - a"}


# ---- evaluation ------------------------------------------------------------------
def test_weighted_recall_equals_accuracy():
    """Why the original Table 4 showed recall == accuracy in every row."""
    rng = np.random.default_rng(3)
    y, p = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    m = V.item_metrics(y, p)
    assert m["recall_weighted"] == pytest.approx(m["accuracy"])


def test_mcnemar_identical_predictions():
    y = np.array([1, 0, 1, 0])
    assert V.mcnemar_exact(y, y, y)["p_value"] == 1.0


def test_items_with_too_few_positives_not_estimable():
    idx = [f"p{i}" for i in range(40)]
    human = pd.DataFrame({"Q1": [1] * 10 + [0] * 30, "Q2": [1] + [0] * 39}, index=idx)
    users = pd.Series([f"u{i % 8}" for i in range(40)], index=idx)
    mats = {"a": human.copy(), "b": human.copy()}
    res = V.evaluate(human, mats, users, B=50, seed=0, min_positives=5)
    t = res["table4"].set_index(["item", "config"])
    assert t.loc[("Q1", "a"), "estimable"] and t.loc[("Q1", "a"), "f1_related"] == 1.0
    assert not t.loc[("Q2", "a"), "estimable"] and np.isnan(t.loc[("Q2", "a"), "f1_related"])
    assert (res["ranking"]["n_items"] == 1).all()
