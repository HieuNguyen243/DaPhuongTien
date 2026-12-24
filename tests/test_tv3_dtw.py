import numpy as np
import pytest

from tv3 import dtw, dtw_distance, frame_distance_matrix


def test_hand_calculated_alignment_for_different_lengths():
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([[0.0], [0.5], [1.5], [2.0]])
    result = dtw(x, y)
    # Có nhiều đường tối ưu cùng chi phí; quy tắc phá hòa của implementation
    # cho đường đi qua (0, 1).
    assert result.path == ((0, 0), (0, 1), (1, 2), (2, 3))
    assert result.total_cost == pytest.approx(1.0)
    assert result.distance == pytest.approx(0.25)
    assert result.cost_matrix.shape == (3, 4)


def test_identical_multidimensional_sequences_have_zero_distance():
    x = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    result = dtw(x, x.copy())
    assert result.distance == 0.0
    assert result.path == ((0, 0), (1, 1), (2, 2))
    assert dtw_distance(x, x) == 0.0


def test_frame_distances_and_invalid_inputs():
    d = frame_distance_matrix([[0, 0]], [[3, 4], [0, 2]])
    assert np.allclose(d, [[5, 2]])
    with pytest.raises(ValueError):
        dtw([[1, 2]], [[1]])
    with pytest.raises(ValueError):
        dtw(np.empty((0, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError):
        dtw([[np.nan]], [[0]])
