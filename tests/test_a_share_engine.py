"""A股成本模型 / 交易规则 / 记账式引擎单元测试"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from backtest.a_share import (
    board_of, price_limit_pct, limit_up_price, limit_down_price, round_price,
    can_buy_at_open, can_sell_at_open, normalize_code, lot_round_down,
    MAIN_BOARD, GEM_BOARD, STAR_BOARD, BSE_BOARD,
)
from backtest.cost_model import CostModel
from backtest.engine import BacktestEngine
from backtest.metrics import calculate_metrics
from backtest.strategies import BaseStrategy


class FixedSignals(BaseStrategy):
    def __init__(self, buys=(), sells=(), name="Fixed"):
        super().__init__(name)
        self.buys = list(buys)
        self.sells = list(sells)

    def generate_signals(self, data):
        s = pd.Series(0, index=data.index)
        for i in self.buys:
            if i < len(s):
                s.iloc[i] = 1
        for i in self.sells:
            if i < len(s):
                s.iloc[i] = -1
        return s


def make_data(closes, opens=None, volume=None):
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    if opens is None:
        opens = closes.copy()
    opens = np.asarray(opens, dtype=float)
    if volume is None:
        volume = np.full(n, 1_000_000.0)
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": opens,
        "high": np.maximum(opens, closes) * 1.01,
        "low": np.minimum(opens, closes) * 0.99,
        "close": closes,
        "volume": volume,
    })


# ---- 成本模型 ----
class TestCostModel:
    def test_min_commission_five_yuan(self):
        cm = CostModel(commission_rate=0.0003, min_commission=5.0)
        # 小额成交按最低 5 元
        assert cm.commission(1000) == 5.0
        assert cm.commission(100000) == pytest.approx(30.0)

    def test_stamp_duty_only_on_sell(self):
        cm = CostModel(commission_rate=0.0003, min_commission=0, stamp_duty=0.0005, transfer_fee=0.00001)
        amount = 100000.0
        assert cm.buy_fee(amount) == pytest.approx(30 + 1)
        assert cm.sell_fee(amount) == pytest.approx(30 + 50 + 1)

    def test_max_affordable_shares_never_overdraws(self):
        cm = CostModel()
        cash = 10000.0
        price = 9.99
        shares = cm.max_affordable_shares(cash, price, lot_size=100)
        assert shares % 100 == 0
        assert shares * price + cm.buy_fee(shares * price) <= cash + 1e-9
        assert (shares + 100) * price + cm.buy_fee((shares + 100) * price) > cash

    def test_slippage_direction(self):
        cm = CostModel(slippage=0.001)
        assert cm.buy_price(10.0) == pytest.approx(10.01)
        assert cm.sell_price(10.0) == pytest.approx(9.99)


# ---- A股规则 ----
class TestAShareRules:
    def test_board_detection(self):
        assert board_of("600519") == MAIN_BOARD
        assert board_of("000001") == MAIN_BOARD
        assert board_of("300750") == GEM_BOARD
        assert board_of("688981") == STAR_BOARD
        assert board_of("830799") == BSE_BOARD

    def test_limit_pct_by_board(self):
        assert price_limit_pct("600519") == 0.10
        assert price_limit_pct("300750") == 0.20
        assert price_limit_pct("688981") == 0.20
        assert price_limit_pct("830799") == 0.30
        assert price_limit_pct("600519", is_st=True) == 0.05

    def test_limit_price_rounding(self):
        # 10.85 * 1.1 = 11.935 → 四舍五入 11.94
        assert limit_up_price(10.85, 0.10) == 11.94
        assert limit_down_price(10.85, 0.10) == 9.77
        assert round_price(10.005) == 10.01

    def test_limit_up_open_cannot_buy(self):
        # 前收 10.00 → 涨停 11.00
        assert not can_buy_at_open(11.00, 10.00, "600519")
        assert can_buy_at_open(10.99, 10.00, "600519")
        # 创业板 20%：11.00 不是涨停，能买
        assert can_buy_at_open(11.00, 10.00, "300750")

    def test_limit_down_open_cannot_sell(self):
        assert not can_sell_at_open(9.00, 10.00, "600519")
        assert can_sell_at_open(9.01, 10.00, "600519")
        # 创业板 20%：9.00 不是跌停，能卖
        assert can_sell_at_open(9.00, 10.00, "300750")

    def test_suspension(self):
        # open_price <= 0 视为停牌，买卖都不行
        assert can_buy_at_open(0.0, 10.0) is False
        assert can_sell_at_open(0.0, 10.0) is False
        # 正常价格、未涨跌停时允许交易
        assert can_buy_at_open(10.0, 10.0, "600519") is True
        assert can_sell_at_open(10.0, 10.0, "600519") is True

    def test_lot_rounding(self):
        assert lot_round_down(1234, 100) == 1200
        assert lot_round_down(99, 100) == 0


# ---- 记账式引擎 ----
class TestAccountingEngine:
    def test_buy_fills_at_next_open_not_signal_close(self):
        # 第 2 天收盘出买入信号 → 第 3 天开盘价成交
        data = make_data(closes=[10, 10, 10, 11, 12], opens=[10, 10, 10.5, 11.5, 12])
        e = BacktestEngine(data, FixedSignals(buys=[1]), a_share_rules=True, code="600519",
                           cost_model=CostModel(min_commission=0, commission_rate=0, stamp_duty=0, transfer_fee=0, slippage=0))
        e.run(100000)
        trades = e.get_trade_log()
        assert len(trades) == 1
        assert trades.iloc[0]["操作"] == "买入"
        assert trades.iloc[0]["日期"] == data["date"].iloc[2]
        assert trades.iloc[0]["价格"] == pytest.approx(10.5)

    def test_no_lookahead_signal_day_equity_flat(self):
        data = make_data(closes=[10, 10, 12, 12], opens=[10, 10, 10.2, 12])
        e = BacktestEngine(data, FixedSignals(buys=[1]), a_share_rules=True)
        e.run(100000)
        eq = e.equity_curve
        # 信号日（下标 1）当天不动；次日（下标 2）开盘 10.2 买入、收盘 12 享受涨幅
        assert eq.iloc[1] == pytest.approx(100000)
        assert eq.iloc[2] > 100000

    def test_lot_size_100(self):
        data = make_data(closes=[10, 10, 10, 10, 10], opens=[10] * 5)
        e = BacktestEngine(data, FixedSignals(buys=[1]), a_share_rules=True,
                           cost_model=CostModel(min_commission=0), lot_size=100)
        e.run(100000)
        t = e.get_trade_log()
        assert (t["股数"] % 100 == 0).all()
        assert t.iloc[0]["股数"] == 9900  # 100000 / (10*1.0003) 向下整手

    def test_limit_up_open_blocks_buy_retries_next_day(self):
        # 第 1 天收 10.00 出信号；第 2 天开盘 11.00 涨停 → 买不进；第 3 天开盘 11.20 可买
        closes = [10.0, 11.0, 11.4, 11.5]
        opens = [10.0, 11.0, 11.2, 11.4]
        data = make_data(closes=closes, opens=opens)
        e = BacktestEngine(data, FixedSignals(buys=[0]), a_share_rules=True, code="600519",
                           cost_model=CostModel(commission_rate=0.0003, slippage=0))
        e.run(100000)
        t = e.get_trade_log()
        assert len(t) == 1
        assert t.iloc[0]["日期"] == data["date"].iloc[2]

    def test_limit_down_open_blocks_sell_retries_next_day(self):
        # 第 2 天收盘出卖出信号；第 3 天开盘跌停卖不出；第 4 天开盘可卖
        closes = [10.0, 10.0, 10.0, 9.0, 9.2]
        opens = [10.0, 10.0, 10.0, 9.0, 9.2]
        data = make_data(closes=closes, opens=opens)
        e = BacktestEngine(data, FixedSignals(buys=[0], sells=[2]), a_share_rules=True, code="600519",
                           cost_model=CostModel(min_commission=0, commission_rate=0))
        e.run(100000)
        t = e.get_trade_log()
        sells = t[t["操作"] == "卖出"]
        assert len(sells) == 1
        assert sells.iloc[0]["日期"] == data["date"].iloc[4]

    def test_suspension_day_no_trade(self):
        data = make_data(closes=[10, 10, 10, 10], opens=[10, 10, 10, 10], volume=[1000, 1000, 0, 1000])
        e = BacktestEngine(data, FixedSignals(buys=[1]), a_share_rules=True)
        e.run(100000)
        t = e.get_trade_log()
        # 第 3 天停牌 → 推迟到第 4 天（下标 3）
        assert t.iloc[0]["日期"] == data["date"].iloc[3]

    def test_t_plus_one_no_same_day_round_trip(self):
        data = make_data(closes=[10, 10, 10, 10, 9, 9], opens=[10] * 6)
        # 买入信号在 1，卖出信号紧接在 2
        e = BacktestEngine(data, FixedSignals(buys=[1], sells=[2]), a_share_rules=True,
                           cost_model=CostModel())
        e.run(100000)
        t = e.get_trade_log()
        assert len(t) == 2
        assert t.iloc[0]["日期"] < t.iloc[1]["日期"]
        assert t.iloc[0]["操作"] == "买入" and t.iloc[1]["操作"] == "卖出"

    def test_fees_reduce_final_equity_and_trade_log_has_pnl(self):
        closes = [10, 10, 10, 11, 12, 12]
        opens = [10, 10, 10.1, 11.1, 12.1, 12]
        data = make_data(closes=closes, opens=opens)
        e0 = BacktestEngine(data, FixedSignals(buys=[1], sells=[4]),
                            cost_model=CostModel(commission_rate=0, min_commission=0, stamp_duty=0, transfer_fee=0, slippage=0))
        m0, _ = e0.run(100000)
        e1 = BacktestEngine(data, FixedSignals(buys=[1], sells=[4]),
                            cost_model=CostModel(commission_rate=0.0003, min_commission=5, stamp_duty=0.0005, transfer_fee=0.00001, slippage=0.001))
        m1, _ = e1.run(100000)
        assert float(m1["最终资金"]) < float(m0["最终资金"])
        t = e1.get_trade_log()
        assert {"股数", "金额", "费用", "盈亏", "原因"}.issubset(t.columns)
        sell = t[t["操作"] == "卖出"].iloc[0]
        assert "盈亏" in t.columns and not np.isnan(sell["盈亏"])
        assert m1["总交易费用"] == f"{t['费用'].sum():.2f}"
        assert m1["平仓笔数"] == 1

    def test_stop_loss_triggers_next_open_and_waits(self):
        closes = [10, 10, 10, 10, 8.5, 8.4, 8.3, 8.2]
        opens = [10, 10, 10, 10, 8.6, 8.4, 8.3, 8.2]
        data = make_data(closes=closes, opens=opens)
        e = BacktestEngine(data, FixedSignals(buys=[0]), a_share_rules=True, stop_loss=0.05,
                           cost_model=CostModel(commission_rate=0, min_commission=0, stamp_duty=0, transfer_fee=0, slippage=0))
        e.run(100000)
        t = e.get_trade_log()
        # 买入在索引 1（信号 0），第 4 天收盘 8.5 跌破 10*0.95 → 第 5 天开盘 8.4 卖出（原因=止损）
        assert t.iloc[0]["操作"] == "买入"
        assert t.iloc[1]["操作"] == "卖出"
        assert t.iloc[1]["原因"] == "止损"
        assert t.iloc[1]["日期"] == data["date"].iloc[5]
        # 之后没有新的买入信号 → 不再买回
        assert len(t) == 2

    def test_reverse_weight_sizer(self):
        from backtest.risk_manager import FixedRatioSizer
        data = make_data(closes=[10, 10, 10, 11, 12], opens=[10, 10, 10, 10.5, 11.5])
        e = BacktestEngine(data, FixedSignals(buys=[1]), a_share_rules=True,
                           risk_manager=FixedRatioSizer(0.5),
                           cost_model=CostModel(commission_rate=0, min_commission=0, stamp_duty=0, transfer_fee=0, slippage=0))
        e.run(100000)
        t = e.get_trade_log()
        assert t.iloc[0]["金额"] <= 50000 + 1e-6
        assert t.iloc[0]["股数"] < 6000


# ---- 指标口径 ----
class TestMetricsStandard:
    def test_sharpe_uses_daily_mean_over_std(self):
        dates = pd.date_range("2024-01-01", periods=101)
        rets = np.array([0.01, -0.005] * 50)
        prices = np.concatenate([[100000.0], 100000.0 * (1 + rets).cumprod()])
        curve = pd.Series(prices, index=dates)
        m = calculate_metrics(curve, periods_per_year=252, risk_free_rate=0.0)
        expected = rets.mean() / rets.std(ddof=1) * np.sqrt(252)
        assert float(m["夏普比率"]) == pytest.approx(expected, abs=0.05)

    def test_win_rate_only_counts_holding_days(self):
        dates = pd.date_range("2024-01-01", periods=5)
        # 收益：第2天 +10%，第3天 -5%，第4天 +10%，第5天空仓 -1%
        curve = pd.Series([100, 110, 104.5, 114.95, 113.8], index=dates)
        pos = pd.Series([0, 1, 1, 1, 0], index=dates)
        m_all = calculate_metrics(curve)
        m_hold = calculate_metrics(curve, positions=pos)
        # 持仓日：2(+),3(-),4(+) → 2/3
        assert float(m_hold["日胜率"].rstrip("%")) == pytest.approx(66.67, abs=0.1)
        assert float(m_hold["日胜率"].rstrip("%")) != float(m_all["日胜率"].rstrip("%"))

    def test_costs_note_dynamic(self):
        # summarize_trades 对亏损/连亏统计正确
        from backtest.metrics import summarize_trades
        trades = pd.DataFrame({
            "操作": ["买入", "卖出", "买入", "卖出", "买入", "卖出", "买入", "卖出"],
            "盈亏": [np.nan, 100.0, np.nan, -50.0, np.nan, -30.0, np.nan, 200.0],
        })
        st = summarize_trades(trades)
        assert st["平仓笔数"] == 4
        assert st["单笔胜率"] == "50.00%"
        assert float(st["盈亏比"]) == pytest.approx(3.75, abs=0.01)
        assert st["最大连亏"] == 2


# ---- 零成交诊断（真实高价股 + 小额资金）----
class TestZeroTradeDiagnostics:
    def test_insufficient_cash_for_one_lot(self):
        # 股价 1400 元，一手 100 股需 14 万；10 万买不起 → 零成交但要给出原因
        data = make_data(closes=[1400, 1400, 1400, 1400, 1400, 1400],
                         opens=[1400, 1400, 1400, 1400, 1400, 1400])
        e = BacktestEngine(data, FixedSignals(buys=[1]), cost_model=CostModel(),
                           a_share_rules=True, code="600519")
        m, _ = e.run(100000)
        assert m["成交笔数"] == 0
        assert m["总收益率"] == "0.00%"
        assert "资金不足一手" in m["未成交提示"]
        assert "143" in m["未成交提示"] or "140" in m["未成交提示"]
        assert e.skipped["资金不足一手"] > 0

    def test_sufficient_cash_trades(self):
        data = make_data(closes=[1400, 1400, 1420, 1430, 1430, 1430],
                         opens=[1400, 1400, 1400, 1420, 1430, 1430])
        e = BacktestEngine(data, FixedSignals(buys=[1]), cost_model=CostModel(),
                           a_share_rules=True, code="600519")
        m, _ = e.run(200000)
        assert m["成交笔数"] >= 1
        assert "未成交提示" not in m
        assert e.skipped["资金不足一手"] == 0 or m["成交笔数"] >= 1
