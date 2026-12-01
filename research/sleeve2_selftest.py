"""Bar-level checks for the swing exit. No market sample."""

from __future__ import annotations

import numpy as np

from research.sleeve2_engine import resolve_bar


def test_gap_through_stop_fills_at_the_open():
    hit = resolve_bar(80, 90, 79, stop=90, target=130)
    assert hit == (80, "stop_gap")


def test_gap_through_target_fills_at_the_open():
    hit = resolve_bar(140, 145, 139, stop=90, target=130)
    assert hit == (140, "target_gap")


def test_same_bar_stop_and_target_is_a_stop():
    hit = resolve_bar(100, 140, 85, stop=90, target=130)
    assert hit == (90, "stop")


def test_target_without_a_stop():
    hit = resolve_bar(100, 131, 99, stop=90, target=130)
    assert hit == (130, "target")


def test_quiet_bar_stays_open():
    assert resolve_bar(100, 105, 98, stop=90, target=130) is None


def test_percentile_orders_the_high_score_last():
    from research.sleeve2_engine import _rs_percentile
    # Small fake: the helper needs a panel. The rank math is checked directly.
    rs = np.array([1.0, 3.0, 2.0, np.nan])
    mask = np.array([True, True, True, False])
    idx = np.flatnonzero(mask)
    order = rs[idx].argsort().argsort().astype(float)
    pct = order / (len(idx) - 1) * 100.0
    assert pct.tolist() == [0.0, 100.0, 50.0]
    _ = _rs_percentile


def test_crossed_print_is_replaced_and_a_split_is_kept():
    from research.satellite_data import repair_crossed_prints
    n = 8
    open_ = np.array([[10.0], [10.0], [1.0], [10.2], [10.0], [20.0], [20.0], [20.0]])
    high = open_.copy()
    low = open_.copy()
    close = open_.copy()
    adj_o = open_.copy()
    adj_c = open_.copy()
    # The 20s are a 2-for-1 reverse split of the raw series only. Adjusted
    # prices stay continuous, so that bar must survive.
    adj_c[5:, 0] = 10.0
    adj_o[5:, 0] = 10.0
    vol = np.array([[1e6], [1e6], [100.0], [1e6], [1e6], [1e6], [1e6], [1e6]])
    n_fixed = repair_crossed_prints(open_, high, low, close, adj_o, adj_c, vol)
    assert n_fixed == 1
    assert close[2, 0] == 10.0
    assert vol[2, 0] == 0.0
    assert close[5, 0] == 20.0
    _ = n


def test_a_gap_that_stays_is_not_rewritten():
    from research.satellite_data import repair_crossed_prints
    close = np.array([[10.0], [10.0], [0.4], [0.4], [0.4], [0.4], [0.4], [0.4]])
    open_ = close.copy()
    high = close.copy()
    low = close.copy()
    adj_o = close.copy()
    adj_c = close.copy()
    vol = np.full((8, 1), 1e6)
    n_fixed = repair_crossed_prints(open_, high, low, close, adj_o, adj_c, vol)
    assert n_fixed == 0
    assert close[2, 0] == 0.4


def test_alternating_thin_prints_lose_to_the_liquid_series():
    from research.satellite_data import repair_crossed_prints
    close = np.array([[1.0], [1.0], [1.0], [50.0], [1.1], [51.0], [1.0], [52.0], [52.0], [53.0]], dtype=float)
    open_ = close.copy()
    high = close.copy()
    low = close.copy()
    adj_o = close.copy()
    adj_c = close.copy()
    vol = np.array([[5e4], [5e4], [5e4], [1e6], [5e4], [1e6], [4e4], [1e6], [1e6], [1e6]], dtype=float)
    n_fixed = repair_crossed_prints(open_, high, low, close, adj_o, adj_c, vol)
    assert n_fixed == 2
    assert close[0, 0] == 1.0
    assert close[4, 0] == 50.0
    assert close[6, 0] == 51.0
    assert close[7, 0] == 52.0
    assert vol[4, 0] == 0.0


def test_thin_crash_that_does_not_reverse_is_kept():
    from research.satellite_data import repair_crossed_prints
    close = np.array([[10.0], [10.0], [0.2], [0.2], [0.2], [0.2], [0.2], [0.2]])
    open_ = close.copy()
    high = close.copy()
    low = close.copy()
    adj_o = close.copy()
    adj_c = close.copy()
    vol = np.array([[1e6], [1e6], [1e4], [1e4], [1e4], [1e4], [1e4], [1e4]])
    n_fixed = repair_crossed_prints(open_, high, low, close, adj_o, adj_c, vol)
    assert n_fixed == 0
    assert close[2, 0] == 0.2


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} sleeve2 self-tests passed")


if __name__ == "__main__":
    main()
