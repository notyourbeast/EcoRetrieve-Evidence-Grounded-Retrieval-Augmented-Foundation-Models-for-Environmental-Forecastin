import numpy as np
import pandas as pd

from src.windowing import make_windows


def test_outcomes_stay_inside_split_and_missing_targets_are_excluded():
    raw = np.arange(20, dtype=float).reshape(-1, 1)
    raw[12, 0] = np.nan
    filled = pd.DataFrame(raw).ffill().to_numpy()
    timestamps = np.datetime64("2016-01-01T00") + np.arange(20).astype("timedelta64[h]")
    windows = make_windows(raw, filled, timestamps, 10, 17, 3, 2)
    assert np.array_equal(windows.origin, timestamps[[10, 13, 14, 15]])
    assert np.array_equal(windows.context[1, :, 0], [10, 11, 11])
    assert np.all(windows.origin + np.timedelta64(1, "h") < timestamps[17])
