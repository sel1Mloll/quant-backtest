"""缠论引擎与 ChanStrategy 单元测试（不依赖网络）"""

import unittest
import pandas as pd
import numpy as np

from backtest.chan_engine import chan_from_bars
from backtest.strategies import ChanStrategy


def _synth(n=200, seed=7):
    """构造带趋势的 OHLCV 面板，保证能成笔成段"""
    rng = np.random.default_rng(seed)
    trend = np.linspace(10, 14, n) + 2 * np.sin(np.linspace(0, 12, n))
    close = trend + rng.normal(0, 0.15, n)
    op = close + rng.normal(0, 0.08, n)
    high = np.maximum(op, close) + np.abs(rng.normal(0, 0.2, n))
    low = np.minimum(op, close) - np.abs(rng.normal(0, 0.2, n))
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "open": op, "high": high, "low": low, "close": close,
        "volume": rng.integers(1e5, 5e5, n).astype(float),
    })


class TestChanEngine(unittest.TestCase):
    def test_basic_structure(self):
        d = _synth()
        r = chan_from_bars(
            [str(x)[:10] for x in d["date"]], d["open"].tolist(),
            d["high"].tolist(), d["low"].tolist(), d["close"].tolist(),
            d["volume"].tolist())
        self.assertTrue(r["ok"])
        self.assertEqual(r["bars"], len(d))
        self.assertIn("ma", r)
        self.assertIn("buypoints", r)

    def test_short_data(self):
        r = chan_from_bars([], [], [], [], [], [])
        self.assertEqual(r["bars"], 0)
        self.assertEqual(r["buypoints"], [])


class TestChanStrategy(unittest.TestCase):
    def test_signals_paired_and_no_lookahead(self):
        d = _synth()
        s = ChanStrategy(holding=15, warmup=60)
        sig = s.generate_signals(d)
        self.assertEqual(len(sig), len(d))
        self.assertTrue(s.last_diag["ok"])
        # 买卖配对，任意时点不空头
        bal = 0
        for v in sig:
            bal += 1 if v == 1 else (-1 if v == -1 else 0)
            self.assertGreaterEqual(bal, 0)
        self.assertEqual(bal, 0)
        # warmup 之前无信号
        self.assertEqual(int(sig.iloc[:60].abs().sum()), 0)

    def test_insufficient_data(self):
        d = _synth(n=30)
        s = ChanStrategy()
        sig = s.generate_signals(d)
        self.assertEqual(int(sig.abs().sum()), 0)
        self.assertFalse(s.last_diag["ok"])

    def test_holding_gap(self):
        d = _synth(n=300)
        s = ChanStrategy(holding=25, warmup=60)
        sig = s.generate_signals(d)
        buys = list(sig[sig == 1].index)
        for b in buys:
            nxt = [i for i in sig.index if i > b and sig.iloc[i] != 0]
            if nxt:
                self.assertGreaterEqual(nxt[0] - b, 25)


if __name__ == "__main__":
    unittest.main()
