import numpy as np
import pytest
from experimental.ood25 import check_split
from experimental.ood_report25 import draws_for, margin, signed_change


def test_class_direction():
    x = np.array([3, -2, 0, 1])
    y = np.array([2, 0, 1, 0])
    cat = np.array([True, False, True, False])
    assert signed_change(x, y, cat).tolist() == [1, 2, -1, -1]


def test_bootstrap_preserves_counts():
    cat = np.array([True, False, True, False, False])
    draws = draws_for(cat, 100)
    assert draws.shape == (100, 5)
    assert np.all(cat[draws].sum(1) == 2)
    assert np.array_equal(draws, draws_for(cat, 100))


def test_two_reads_before_decision():
    rows = [dict(far_orig_natural="1", far_rev_natural="-1")]
    assert margin(rows, "far", "mean", "natural")[0] == 0
    rows[0]["far_rev_natural"] = "nan"
    with pytest.raises(ValueError):
        margin(rows, "far", "mean", "natural")


def test_breed_disjoint():
    rows = [{k: f"{k}_{i % 2}_{i}"} for k in ("cat", "dog") for i in range(100)]
    check_split(rows, [])
    with pytest.raises(ValueError):
        check_split(rows, [{"cat": "cat_0_999"}])
    with pytest.raises(ValueError):
        check_split(rows[:-1], [])
