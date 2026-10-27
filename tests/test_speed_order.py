"""Known answers for the speed-order test's pair measure."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from speed_order import pairs_in_order  # noqa: E402


def test_pairs_in_order_known_answers():
    y = np.array([50.0, 60.0, 70.0, 80.0])
    assert pairs_in_order(y * 0.4, y) == 1.0  # any increasing map keeps every pair
    assert pairs_in_order(-y, y) == 0.0  # reversed order: none
    # One swap (60 <-> 70) breaks 1 of the 6 pairs.
    assert np.isclose(pairs_in_order(np.array([1.0, 3.0, 2.0, 4.0]), y), 5 / 6)


def test_pairs_with_equal_reference_are_skipped():
    # The two 58s cannot be ordered, so only the 2 pairs against 54 count.
    y = np.array([58.0, 58.0, 54.0])
    assert pairs_in_order(np.array([2.0, 1.0, 0.0]), y) == 1.0
    assert pairs_in_order(np.array([2.0, 1.0, 1.5]), y) == 0.5
