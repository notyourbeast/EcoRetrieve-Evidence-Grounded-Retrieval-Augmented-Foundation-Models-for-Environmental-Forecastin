import numpy as np
import pytest

from src.fusion import relevance
from src.retrieval import HistoricalIndex
from src.windowing import Windows


def test_exact_nearest_neighbor_and_temporal_guard():
    dates = np.array(["2020-01-02", "2020-01-03"], dtype="datetime64[h]")
    context = np.array([[[0.], [1.]], [[8.], [9.]]])
    historical = Windows(context, np.array([[2., 3.], [10., 11.]]), dates)
    index = HistoricalIndex(historical, context.reshape(-1, 1), [0])
    query = Windows(context[:1], historical.target[:1], dates[1:] + np.timedelta64(2, "h"))
    match = index.query(query.context, query.origin, 1)
    assert match.indices.tolist() == [[0]]
    assert match.prediction.tolist() == [[2., 3.]]
    assert relevance(match.distances, 1).item() == pytest.approx(1)
    with pytest.raises(ValueError, match="precede"):
        index.query(historical.context, historical.origin, 1)


def test_random_indices_are_reproducible_and_weights_sum_to_one():
    context = np.arange(8).reshape(4, 2, 1)
    dates = np.datetime64("2016-01-01T00") + np.arange(4).astype("timedelta64[h]")
    train = Windows(context, np.arange(8).reshape(4, 2), dates)
    index = HistoricalIndex(train, context.reshape(-1, 1), [0])
    query = Windows(context[:1], train.target[:1], dates[-1:] + np.timedelta64(2, "h"))
    first = index.query(query.context, query.origin, 3, random_seed=42)
    second = index.query(query.context, query.origin, 3, random_seed=42)
    assert np.array_equal(first.indices, second.indices)
    assert np.allclose(first.weights.sum(axis=1), 1)
