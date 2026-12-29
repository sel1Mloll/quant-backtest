"""P3 组合/策略升级测试：HRP / 双动量 / 波动率管理 / GP 平滑 / VolTarget / 多标的引擎"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from backtest.portfolio import compute_hrp_weights
from backtest.etf_strategies import (
    DualMomentumWeights, VolManagedCoreWeights, HRPWeights,
    DualMomentumParams, VolManagedParams, composite_momentum,
)
from backtest.rebalancer import (
    compute_gp_trading_rate, compute_aim_decay_discount, smooth_weights_series,
    estimate_ar1_decay, build_gp_schedule_params, step_gp_weights,
)
from backtest.risk_manager import VolTargetSizer, GPSmoothSizer
from backtest.engine import BacktestEngine
from backtest.engine_multi import MultiAssetBacktestEngine
from backtest.cost_model import CostModel
from backtest.strategies import BaseStrategy


def make_price_series(n, daily_ret=0.001, vol=0.01, start=1.0, seed=0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(daily_ret, vol, n)
    return start * np.cumprod(1 + rets)


def make_frame(closes, opens=None, volume=None):
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    if opens is None:
        opens = closes.copy()
    if volume is None:
        volume = np.full(n, 1e6)
    return pd.DataFrame({
        "date": pd.bdate_range("2021-01-04", periods=n),
        "open": np.asarray(opens, dtype=float), "high": np.maximum(opens, closes) * 1.005,
        "low": np.minimum(opens, closes) * 0.995, "close": closes,
        "volume": np.asarray(volume, dtype=float),
    })


# ---- HRP ----
class TestHRP:
    def test_weights_sum_to_one_and_bounded(self):
        rng = np.random.default_rng(0)
        rets = rng.normal(0, 0.01, (180, 4))
        res = compute_hrp_weights(rets)
        w = res["weights"]
        assert len(w) == 4
        assert np.isclose(w.sum(), 1.0, atol=1e-6)
        assert (w >= -1e-9).all()
        assert res["effective_n"] > 1.0
        assert res["max_cluster_concentration"] <= 1.0 + 1e-9

    def test_low_vol_asset_gets_more_weight(self):
        rng = np.random.default_rng(1)
        t = 300
        low = rng.normal(0.0005, 0.004, t)
        high = rng.normal(0.0005, 0.03, t)
        res = compute_hrp_weights(np.column_stack([low, high]))
        w = res["weights"]
        assert w[0] > w[1]

    def test_single_asset(self):
        res = compute_hrp_weights(np.random.randn(50, 1))
        assert res["weights"][0] == 1.0

    def test_invalid_dim(self):
        with pytest.raises(ValueError):
            compute_hrp_weights(np.random.randn(50))


# ---- 双动量 ----
class TestDualMomentum:
    def test_warmup_goes_defensive(self):
        hist = {s: np.full(10, 1.0) for s in ("A", "B", "D")}
        fn = DualMomentumWeights(DualMomentumParams(risk_universe=("A", "B"), defensive_symbol="D",
                                                    windows=(5, 10)))
        w = fn.target_weights(hist, t=5)
        assert w == {"D": 1.0}

    def test_selects_strong_asset_and_defensive(self):
        n = 300
        a = np.linspace(1.0, 2.0, n)       # 强上涨
        b = np.linspace(2.0, 1.0, n)       # 下跌
        d = np.linspace(1.0, 1.05, n)      # 防守微涨
        hist = {"A": a, "B": b, "D": d}
        fn = DualMomentumWeights(DualMomentumParams(risk_universe=("A", "B"), defensive_symbol="D",
                                                    top_k=2, keep_rank=3, windows=(63, 126, 252)))
        w = fn.target_weights(hist, t=n - 1)
        assert "A" in w
        assert "B" not in w
        assert abs(sum(w.values()) - 1.0) < 1e-6
        # 只有 1 个风险资产通过绝对动量 → 0.5 配 A，0.5 配 D
        assert w["A"] == pytest.approx(0.5)
        assert w["D"] == pytest.approx(0.5)

    def test_all_falling_goes_defensive(self):
        n = 300
        a = np.linspace(2.0, 1.0, n)
        b = np.linspace(3.0, 1.0, n)
        d = np.linspace(1.0, 1.1, n)
        fn = DualMomentumWeights(DualMomentumParams(risk_universe=("A", "B"), defensive_symbol="D",
                                                    top_k=2, windows=(63, 126, 252)))
        w = fn.target_weights({"A": a, "B": b, "D": d}, t=n - 1)
        assert w == {"D": pytest.approx(1.0)}

    def test_keep_rank_buffer(self):
        n = 300
        # C 近期爆发排名第 1；B 较弱；A 长期向上排名第 2~3（缓冲内）
        a = np.linspace(1.0, 3.0, n)
        b = np.ones(n)
        c = np.concatenate([np.linspace(1.0, 1.2, n - 30), np.linspace(1.2, 2.5, 30)])
        d = np.linspace(1.0, 1.05, n)
        hist = {"A": a, "B": b, "C": c, "D": d}
        fn = DualMomentumWeights(DualMomentumParams(risk_universe=("A", "B", "C"),
                                                    defensive_symbol="D", top_k=1, keep_rank=3,
                                                    windows=(63, 252)))
        # 之前持有 A，排名在 keep_rank 内且通过绝对动量 → 保留
        w = fn.target_weights(hist, t=n - 1, prev_weights={"A": 1.0})
        assert "A" in w
        # 不持有 A 时选动量最强（B 或 C），不应硬选 A
        w2 = fn.target_weights(hist, t=n - 1, prev_weights={})
        assert "A" not in w2


# ---- 波动率管理核心 ----
class TestVolManaged:
    def _hist(self, n=300):
        low_vol_up = np.linspace(1.0, 1.6, n)      # 低波动上涨
        high_vol = 1.0 * np.cumprod(1 + np.random.default_rng(0).normal(0.001, 0.03, n))
        cash = np.linspace(1.0, 1.08, n)
        return {"510300": low_vol_up, "159915": high_vol, "518880": cash, "511010": cash}

    def test_low_vol_full_position(self):
        hist = self._hist()
        fn = VolManagedCoreWeights(VolManagedParams(
            equity_universe=("510300",), defensive_universe=("511010",), cash_proxy="511010",
            target_vol=0.20, vol_window=21))
        w = fn.target_weights(hist, t=299)
        assert w.get("510300", 0.0) == pytest.approx(1.0)

    def test_high_vol_scales_down(self):
        rng = np.random.default_rng(5)
        n = 300
        # 上升但高波动
        high = 1.0 * np.cumprod(1 + rng.normal(0.004, 0.03, n))
        cash = np.linspace(1.0, 1.05, n)
        hist = {"510300": high, "511010": cash, "518880": cash}
        fn = VolManagedCoreWeights(VolManagedParams(
            equity_universe=("510300",), defensive_universe=("511010", "518880"),
            cash_proxy="511010", target_vol=0.20, vol_window=21))
        w = fn.target_weights(hist, t=n - 1)
        assert 0 < w.get("510300", 0.0) < 1.0
        assert abs(sum(w.values()) - 1.0) < 1e-6

    def test_negative_excess_goes_defensive(self):
        n = 300
        falling = np.linspace(1.5, 1.0, n)
        cash = np.linspace(1.0, 1.05, n)
        hist = {"510300": falling, "511010": cash, "518880": cash}
        fn = VolManagedCoreWeights(VolManagedParams(
            equity_universe=("510300",), defensive_universe=("511010", "518880"),
            cash_proxy="511010", target_vol=0.20, vol_window=21))
        w = fn.target_weights(hist, t=n - 1)
        assert "510300" not in w
        assert abs(sum(w.values()) - 1.0) < 1e-6


# ---- GP 平滑 ----
class TestGPRebalancer:
    def test_trading_rate_properties(self):
        a0, c0 = compute_gp_trading_rate(0.0)
        assert a0 == 1.0 and c0 == 0.0
        a1, _ = compute_gp_trading_rate(0.35)
        a2, _ = compute_gp_trading_rate(2.0)
        assert 0 < a2 < a1 < 1

    def test_aim_discount(self):
        assert compute_aim_decay_discount(0.5, 0.0) == 1.0
        assert compute_aim_decay_discount(0.5, 1.0) == pytest.approx(1 / 1.5)

    def test_step_weights_converges_to_target(self):
        prev = np.array([0.0])
        for _ in range(50):
            prev = step_gp_weights(prev, np.array([1.0]), alpha=0.3)
        assert prev[0] == pytest.approx(1.0, abs=1e-3)

    def test_smooth_series_gradual(self):
        tgt = pd.Series([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        s = smooth_weights_series(tgt, fee_bps_one_way=5.0, phi=0.5)
        assert (s >= -1e-9).all() and (s <= 1.0 + 1e-9).all()
        # 目标变 1 的那个点应该只走了一部分（不能立刻满仓）
        assert 0 < s.iloc[2] < 1.0
        assert s.iloc[4] > s.iloc[2]
        # 清仓后衰减但不立刻归零
        assert 0 < s.iloc[5] < s.iloc[4]
        assert s.iloc[-1] < s.iloc[5]

    def test_schedule_params(self):
        mat = np.random.default_rng(0).normal(0, 1, (200, 1)).cumsum(axis=0)
        p = build_gp_schedule_params(mat, 200, fee_bps_one_way=5.0)
        for k in ("kappa", "alpha", "a_coeff", "aim_discount", "is_rho_1", "is_phi"):
            assert k in p
        assert 0 < p["alpha"] <= 1


# ---- VolTargetSizer / GPSmoothSizer ----
class TestNewSizers:
    def test_vol_target_sizer_no_lookahead(self):
        n = 120
        rets = np.random.default_rng(0).normal(0, 0.02, n)
        close = 10 * np.cumprod(1 + rets)
        df = make_frame(close)
        s = VolTargetSizer(target_vol=0.20, vol_window=21).get_position_size(df, pd.Series(0, index=df.index))
        assert (s >= 0).all() and (s <= 1).all()
        # 改未来数据不应改变过去权重
        df2 = df.copy()
        df2.loc[80:, "close"] = df2.loc[80:, "close"] * 3
        s2 = VolTargetSizer(target_vol=0.20, vol_window=21).get_position_size(df2, pd.Series(0, index=df2.index))
        pd.testing.assert_series_equal(s.iloc[:80], s2.iloc[:80])

    def test_vol_target_reduces_weight_in_high_vol(self):
        n = 100
        rng = np.random.default_rng(0)
        low = 10 * np.cumprod(1 + rng.normal(0, 0.005, n))
        high = 10 * np.cumprod(1 + rng.normal(0, 0.04, n))
        s_low = VolTargetSizer(0.20, 21).get_position_size(make_frame(low), pd.Series(0, index=range(n)))
        s_high = VolTargetSizer(0.20, 21).get_position_size(make_frame(high), pd.Series(0, index=range(n)))
        assert s_high.iloc[-1] < s_low.iloc[-1]

    def test_gp_sizer_absolute_and_gradual(self):
        n = 40
        df = make_frame(np.full(n, 10.0))
        sig = pd.Series(0, index=df.index)
        sig.iloc[5] = 1
        sig.iloc[20] = -1
        s = GPSmoothSizer(fee_bps_one_way=5.0).get_position_size(df, sig)
        assert GPSmoothSizer.is_absolute_weight is True
        assert s.iloc[5] < 1.0
        assert s.iloc[15] > s.iloc[5]
        assert s.iloc[25] < s.iloc[15]


# ---- 多标的引擎 ----
class TestMultiAssetEngine:
    def test_basic_rebalance_and_history_no_lookahead(self):
        n = 30
        a = make_frame(np.linspace(10, 12, n), opens=np.linspace(10, 12, n))
        b = make_frame(np.linspace(20, 22, n), opens=np.linspace(20, 22, n))
        calls = []

        class W:
            def target_weights(self, history, t, prev_weights):
                calls.append((t, len(history["A"])))
                return {"A": 0.5, "B": 0.5}

        eng = MultiAssetBacktestEngine({"A": a, "B": b}, W(),
                                       cost_model=CostModel(commission_rate=0.0003, slippage=0),
                                       a_share_rules=True, rebalance_every=1)
        metrics, bench = eng.run(100000)
        # 调用时 t_last = t-1，history 长度 = t，不含未来
        assert all(tl == ln - 1 for tl, ln in calls)
        assert all(ln <= n - 1 for _, ln in calls)
        trades = eng.get_trade_log()
        assert len(trades) > 0
        # 第一天（t=0）不交易
        assert trades["日期"].min() > a["date"].iloc[0]
        # 买入整手 + 费用
        buys = trades[trades["操作"] == "买入"]
        assert (buys["股数"] % 100 == 0).all()
        assert (buys["费用"] > 0).all()
        assert "总收益率" in metrics and "夏普比率" in metrics
        assert len(bench) == len(eng.equity_curve)

    def test_all_cash_target_liquidates(self):
        n = 20
        a = make_frame(np.linspace(10, 11, n), opens=np.linspace(10, 11, n))
        state = {"w": {"A": 1.0}}

        class W:
            def target_weights(self, history, t, prev_weights):
                if t < 10:
                    return {"A": 1.0}
                return {}

        eng = MultiAssetBacktestEngine({"A": a}, W(),
                                       cost_model=CostModel(commission_rate=0.0003, stamp_duty=0.0005, slippage=0),
                                       a_share_rules=True)
        eng.run(100000)
        trades = eng.get_trade_log()
        assert (trades["操作"] == "买入").any()
        assert (trades["操作"] == "卖出").any()
        # 清仓后当日收盘持仓数=0
        assert eng.positions_count.iloc[-1] == 0

    def test_etf_strategies_integration(self):
        n = 320
        rng = np.random.default_rng(3)
        dates = pd.bdate_range("2021-01-04", periods=n)
        data = {}
        drifts = {"510300": 0.0004, "510500": 0.0002, "159915": -0.0003, "511010": 0.0001}
        for sym, dr in drifts.items():
            rets = rng.normal(dr, 0.012, n)
            close = 1.0 * np.cumprod(1 + rets)
            data[sym] = pd.DataFrame({"date": dates, "open": close, "close": close,
                                      "volume": np.full(n, 1e6)})
        common = dict(cost_model=CostModel(), a_share_rules=True)
        for wfn in (VolManagedCoreWeights(
                        VolManagedParams(equity_universe=("510300", "510500", "159915"),
                                         defensive_universe=("511010",), cash_proxy="511010")),
                    DualMomentumWeights(DualMomentumParams(risk_universe=("510300", "510500", "159915"),
                                                           defensive_symbol="511010", top_k=1,
                                                           keep_rank=2, windows=(63, 126, 252))),
                    HRPWeights(universe=("510300", "510500", "159915", "511010"), lookback=60)):
            eng = MultiAssetBacktestEngine(data, wfn, rebalance_every=5, **common)
            m, b = eng.run(100000)
            assert "总收益率" in m and "最大回撤" in m
            assert len(eng.equity_curve) == n
            assert m["成交笔数"] >= 0

    def test_no_same_day_buy_sell_same_symbol(self):
        n = 40
        rng = np.random.default_rng(1)
        close = 10 * np.cumprod(1 + rng.normal(0, 0.01, n))
        a = make_frame(close, opens=close * 1.001)
        flips = {"w": 1.0}

        class W:
            def target_weights(self, history, t, prev_weights):
                flips["w"] = 0.0 if flips["w"] else 1.0
                return {"A": flips["w"]}

        eng = MultiAssetBacktestEngine({"A": a}, W(), cost_model=CostModel(), a_share_rules=True)
        eng.run(100000)
        tr = eng.get_trade_log()
        if len(tr):
            same = tr.groupby(["日期", "代码"])["操作"].nunique()
            assert (same == 1).all()
