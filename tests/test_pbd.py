from types import SimpleNamespace

import numpy as np

from indicators import compute_atr
from pbd import PbdParams, count_alternating_touches, find_box, find_pbd_signal, precompute_pbd_signals
import pandas as pd


def arrays(close, seed=1):
    close = np.asarray(close, dtype=float)
    rng = np.random.default_rng(seed)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 0.05, len(close))
    low = np.minimum(open_, close) - rng.uniform(0, 0.05, len(close))
    df = pd.DataFrame({"high": high, "low": low, "close": close})
    return SimpleNamespace(open=open_, high=high, low=low, close=close, volume=np.full(len(close), 10.0),
                           atr=compute_atr(df).to_numpy())


def p_structure(sign=1):
    flat = 100 + 0.1 * np.sin(np.arange(250))
    push = np.linspace(100, 100 + sign * 6, 25)
    box = 100 + sign * 6 - sign * 0.9 + 0.9 * np.sin(np.arange(60) / 3)
    return np.r_[flat, push, box]


def test_detects_p_and_b():
    for sign, shape in ((1, "P"), (-1, "b")):
        close = p_structure(sign)
        box = find_box(arrays(close), len(close) - 1, 48, PbdParams())
        assert box is not None and box.shape == shape


def test_no_box_without_impulse():
    close = 100 + 0.5 * np.sin(np.arange(400) / 3)
    assert find_box(arrays(close), 399, 48, PbdParams()) is None


def test_alternating_touches():
    high = np.array([10, 5, 10, 10, 5, 10.0])
    low = np.array([9, 0, 9, 9, 0, 9.0])
    assert count_alternating_touches(high, low, 10, 0, 0.2) == 5


def random_market(seed):
    rng = np.random.default_rng(seed)
    scale = np.repeat(rng.choice([0.02, 0.5], p=[0.8, 0.2], size=200), 30)
    return arrays(200 + np.cumsum(rng.normal(0, 1, 6000) * scale), seed)


def test_fast_scan_equals_bar_by_bar_and_levels_are_sane():
    p = PbdParams(require_shape=False)
    total = 0
    for seed in range(3):
        a = random_market(seed)
        slow = {i: s for i in range(len(a.close)) if (s := find_pbd_signal(a, i, p))}
        assert precompute_pbd_signals(a, p) == slow
        total += len(slow)
        for s in slow.values():
            sign = 1 if s["side"] == "LONG" else -1
            assert sign * (s["entry_price"] - s["sl_price"]) > 0
            assert sign * (s["tp2_price"] - s["tp1_price"]) > 0 and sign * (s["tp1_price"] - s["entry_price"]) > 0
            assert s["reward_r"] >= p.min_target_r
    assert total > 0
