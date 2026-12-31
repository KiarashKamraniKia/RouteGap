import numpy as np
import pytest
from experimental.paired24 import compare, paired


def test_transitions_and_ties():
    ok, fixed, broken = compare(np.array([[0, 1], [1, -1]]), np.array([[1, 0], [0, 2]]))
    assert ok.tolist() == fixed.tolist() == [[True, True], [False, False]]
    assert broken.tolist() == [[False, False], [True, True]]


def test_pairing():
    row = dict(id="a", cat="one", dog="two", indices="1 2")
    paired([row], [row])
    for key in row:
        with pytest.raises(ValueError):
            paired([row], [{**row, key: "changed"}])
    with pytest.raises(ValueError):
        paired([row], [])
