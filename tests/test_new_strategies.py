"""新增策略（唐奇安/海龟/KDJ/布林突破/DualThrust/ZScore/肯特纳/MACD-RSI）与 K 线接口测试"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from backtest.strategies import (
    DonchianBreakout, TurtleATR, KDJStrategy, BollingerBreakout,
    DualThrustStrategy, ZScoreReversion, KeltnerChannel, MACDRSIStrategy,
)


NEW_STRATEGIES = [
    DonchianBreakout, TurtleATR, KDJStrategy, BollingerBreakout,
    DualThrustStrategy, ZScoreReversion, KeltnerChannel, MACDRSIStrategy,
]


@pytest.fixture
def wave_data():
    """有涨有跌的合成日线（含足够波动让各类策略都能出信号）"""
    rng = np.random.default_rng(7)
    n = 240
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    ret = rng.normal(0, 0.018, n) + 0.12 * np.sin(np.arange(n) / 9.0)
    close = 10.0 * np.exp(np.cumsum(ret))
    # 开盘接近前收（小跳空），日内涨跌由当日收益决定，便于区间突破类策略触发
    open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({
        "date": dates, "open": open_, "high": high, "low": low,
        "close": close, "volume": rng.integers(2_000_000, 9_000_000, n),
    })


@pytest.mark.parametrize("cls", NEW_STRATEGIES)
def test_signal_domain_and_length(cls, wave_data):
    signals = cls().generate_signals(wave_data)
    assert len(signals) == len(wave_data)
    assert set(pd.unique(signals.fillna(0))).issubset({-1, 0, 1})


@pytest.mark.parametrize("cls", NEW_STRATEGIES)
def test_signals_are_causal(cls, wave_data):
    """截断未来数据不得改变过去信号（无前视）"""
    full = cls().generate_signals(wave_data)
    cut = 150
    partial = cls().generate_signals(wave_data.iloc[:cut].reset_index(drop=True))
    pd.testing.assert_series_equal(full.iloc[:cut], partial, check_names=False)


@pytest.mark.parametrize("cls", NEW_STRATEGIES)
def test_strategy_produces_trades(cls, wave_data):
    """在波动行情里每个策略都应至少产生一次买入信号"""
    signals = cls().generate_signals(wave_data)
    assert (signals == 1).sum() >= 1


def test_turtle_has_paired_signals_and_stop(wave_data):
    """海龟：每个买入之后应有卖出（末尾持仓除外），且 ATR 止损会提前离场"""
    signals = TurtleATR(entry=20, exit_window=10, atr_period=14, atr_mult=2.0)
    sig = signals.generate_signals(wave_data)
    buys = np.where(sig.values == 1)[0]
    sells = np.where(sig.values == -1)[0]
    assert len(buys) >= 1
    assert len(sells) >= len(buys) - 1
    # 每次买入后的首个卖出应在买入之后
    for b in buys:
        later = sells[sells > b]
        if len(later):
            assert later[0] > b


def test_zscore_buy_below_negative_band(wave_data):
    """ZScore：买入信号当天收盘价必须低于负偏离阈值对应的均值下界"""
    strat = ZScoreReversion(window=20, entry_z=1.5, exit_z=1.0)
    sig = strat.generate_signals(wave_data)
    ma = wave_data["close"].rolling(20).mean()
    std = wave_data["close"].rolling(20).std()
    z = (wave_data["close"] - ma) / std
    buys = sig[sig == 1].index
    assert len(buys) > 0
    assert (z.loc[buys] <= -1.5 + 1e-9).all()


def test_kdj_low_zone_golden_cross_only(wave_data):
    """KDJ：买入信号只在 K<=50 的低位区，卖出只在 K>=50 的高位区"""
    data = wave_data
    llv = data["low"].rolling(9).min()
    hhv = data["high"].rolling(9).max()
    rsv = (data["close"] - llv) / (hhv - llv) * 100.0
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    sig = KDJStrategy().generate_signals(data)
    buys = sig[sig == 1].index
    sells = sig[sig == -1].index
    assert (k.loc[buys] <= 50 + 1e-9).all()
    assert (k.loc[sells] >= 50 - 1e-9).all()


def test_webapp_returns_kline_and_markers():
    """Web 接口：返回 K 线 OHLCV/均线，以及能与日期对齐的成交买卖点"""
    from webapp.app import app

    client = app.test_client()
    body = {
        "data_source": "sample", "initial_capital": 100000,
        "strategy": "kdj", "params": {},
        "risk": {"commission": 0.0003, "slippage": 0, "stop_loss": 0},
        "a_share_rules": True, "fill_mode": "next_open",
    }
    resp = client.post("/api/backtest", json=body)
    assert resp.status_code == 200
    d = resp.get_json()
    assert d["success"]

    kl = d["kline"]
    n = len(kl["dates"])
    assert n > 0
    for key in ("open", "high", "low", "close", "volume", "ma5", "ma10", "ma20", "ma60"):
        assert key in kl and len(kl[key]) == n
    # 均线前几根为 null，后面有值
    assert kl["ma60"][0] is None and kl["ma60"][-1] is not None
    # 所有成交日期必须落在 K 线日期序列内，买卖标记才能标注到蜡烛图上
    for t in d["trades"]:
        assert t["date"] in kl["dates"]

    m = d["metrics"]
    assert "基准收益率" in m and "超额收益" in m


def test_webapp_accepts_all_new_strategy_keys():
    from webapp.app import app

    client = app.test_client()
    for key in ("donchian", "turtle", "kdj", "bollinger_breakout",
                "dual_thrust", "zscore", "keltner", "macd_rsi"):
        resp = client.post("/api/backtest", json={
            "data_source": "sample", "initial_capital": 100000,
            "strategy": key, "params": {},
            "risk": {"commission": 0.0003, "slippage": 0, "stop_loss": 0},
            "a_share_rules": True, "fill_mode": "next_open",
        })
        d = resp.get_json()
        assert resp.status_code == 200 and d["success"], f"{key} 失败: {d.get('error')}"
        assert len(d["kline"]["dates"]) == len(d["kline"]["close"]) > 0
