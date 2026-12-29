"""订单簿撮合引擎（orders / execution / broker / event_engine）单元测试。

覆盖：撮合时点、限价 / 止损 / 止损限价 / 追踪止损、OCO 悲观路径、
成交量限制与部分成交、平方根冲击成本、涨跌停（一字板与开板）、停牌、
T+1 双账本、限价越界废单、分红送转、拒单统计、事件策略回调、信号适配器。
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from backtest.a_share import round_price
from backtest.broker import Broker
from backtest.cost_model import CostModel
from backtest.event_engine import (
    EventStrategy, OrderBacktestEngine, SignalStrategyAdapter, StrategyContext,
)
from backtest.execution import BarContext, MatchConfig, MatchingEngine
from backtest.metrics import (
    bootstrap_sharpe_ci, drawdown_details, monthly_returns_table, rolling_sharpe,
    turnover_stats,
)
from backtest.orders import (
    Order, OrderSide, OrderStatus, OrderType, Position, RejectReason,
)
from backtest.strategies import MovingAverageCross

ZERO_COST = CostModel(commission_rate=0, min_commission=0, stamp_duty=0,
                      transfer_fee=0, slippage=0)


def make_bars(rows, start="2024-01-01"):
    """rows: [(open, high, low, close, volume), ...]"""
    n = len(rows)
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n),
        "open": [r[0] for r in rows],
        "high": [r[1] for r in rows],
        "low": [r[2] for r in rows],
        "close": [r[3] for r in rows],
        "volume": [r[4] if len(r) > 4 else 10_000_000 for r in rows],
    })


def bar_from(data, i, prev_close, code="600519", enable_limit=True):
    return BarContext.from_row(data.iloc[i], date=data["date"].iloc[i],
                               prev_close=prev_close, code=code,
                               enable_price_limit=enable_limit)


def pos_with(qty, avg_cost=10.0):
    p = Position(qty=qty, avg_cost=avg_cost)
    p.settle()  # 解锁为可卖
    return p


class Scripted(EventStrategy):
    """在指定 bar 的 on_bar 里执行回调"""

    def __init__(self, hooks, name="脚本策略"):
        super().__init__(name)
        self.hooks = dict(hooks)
        self.fills_seen = []

    def on_bar(self, ctx):
        fn = self.hooks.get(ctx.index)
        if fn is not None:
            fn(ctx)

    def on_fill(self, fill, ctx):
        self.fills_seen.append(fill)
        fn = self.hooks.get(("fill", fill.side))
        if fn is not None:
            fn(ctx, fill)


# ===========================================================================
# 订单 / 持仓对象
# ===========================================================================
class TestOrderAndPosition:
    def test_order_remaining_and_status(self):
        o = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.MARKET)
        assert o.remaining == 1000
        o.apply_fill(400, 10.0, 5.0)
        assert o.status == OrderStatus.PARTIAL
        assert o.remaining == 600
        assert o.avg_fill_price == pytest.approx(10.0)
        o.apply_fill(600, 11.0, 6.0)
        assert o.status == OrderStatus.FILLED
        assert o.avg_fill_price == pytest.approx(10.6)
        assert o.fee_paid == pytest.approx(11.0)

    def test_position_t_plus_one_ledger(self):
        pos = Position(code="600519")
        pos.on_buy(1000, 10.0, 5.0, date="2024-01-02")
        assert pos.qty == 1000
        assert pos.sellable == 0  # 当日买入不可卖
        assert pos.avg_cost == pytest.approx(10.005)
        pos.settle()
        assert pos.sellable == 1000
        pnl = pos.on_sell(1000, 11.0, 17.0, date="2024-01-03")
        assert pnl == pytest.approx((11.0 - 10.005) * 1000 - 17.0)
        assert pos.qty == 0 and pos.avg_cost == 0.0


# ===========================================================================
# 撮合器
# ===========================================================================
class TestMatchingEngine:
    def setup_method(self):
        self.cm = ZERO_COST

    def test_market_fills_next_open_with_price_tick_rounding(self):
        data = make_bars([
            (10.00, 10.10, 9.90, 10.05, 10_000_000),
            (10.13, 10.30, 10.05, 10.20, 10_000_000),
        ])
        b = bar_from(data, 1, prev_close=10.05)
        eng = MatchingEngine(self.cm, MatchConfig(enable_price_limit=False))
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 1000
        assert res.price == pytest.approx(round_price(10.13))  # 按 0.01 取整

    def test_limit_buy_fills_at_limit_when_low_touches(self):
        data = make_bars([(10.8, 10.9, 9.4, 10.2, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.5)
        eng = MatchingEngine(ZERO_COST, MatchConfig(enable_price_limit=False))
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.LIMIT, limit_price=9.5)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 1000
        assert res.price == pytest.approx(9.5)

    def test_limit_buy_gap_down_fills_at_open(self):
        data = make_bars([(9.2, 9.4, 9.1, 9.3, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(ZERO_COST, MatchConfig(enable_price_limit=False))
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.LIMIT, limit_price=9.5)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 1000
        assert res.price == pytest.approx(9.2)  # 开盘价优于限价，按开盘价成交

    def test_limit_not_touched_stays_pending_or_expires(self):
        data = make_bars([(10.0, 10.3, 9.8, 10.1, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(ZERO_COST, MatchConfig(enable_price_limit=False))
        day = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.LIMIT,
                    limit_price=9.5, tif="DAY")
        res = eng.match(day, b, Position(), cash=100000)
        assert res.filled_qty == 0 and res.expired and not res.fatal
        gtc = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.LIMIT,
                    limit_price=9.5, tif="GTC")
        res2 = eng.match(gtc, b, Position(), cash=100000)
        assert res2.filled_qty == 0 and res2.pending and not res2.expired

    def test_stop_sell_triggers_at_stop_price(self):
        data = make_bars([(9.8, 9.9, 9.3, 9.4, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(ZERO_COST, MatchConfig(enable_price_limit=False))
        pos = pos_with(1000, avg_cost=10.0)
        order = Order(side=OrderSide.SELL, qty=1000, order_type=OrderType.STOP, stop_price=9.5)
        res = eng.match(order, b, pos, cash=0)
        assert res.filled_qty == 1000
        assert res.price == pytest.approx(9.5)

    def test_stop_sell_gap_down_fills_at_open(self):
        data = make_bars([(9.2, 9.4, 9.1, 9.3, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(ZERO_COST, MatchConfig(enable_price_limit=False))
        pos = pos_with(1000)
        order = Order(side=OrderSide.SELL, qty=1000, order_type=OrderType.STOP, stop_price=9.5)
        res = eng.match(order, b, pos, cash=0)
        assert res.price == pytest.approx(9.2)  # 跳空跌破止损 → 按开盘价（更差）成交

    def test_trailing_stop_tracks_peak(self):
        eng = MatchingEngine(ZERO_COST, MatchConfig(enable_price_limit=False))
        pos = pos_with(1000)
        order = Order(side=OrderSide.SELL, qty=1000, order_type=OrderType.TRAILING_STOP,
                      trail_pct=0.10, tif="GTC")
        # bar1：最高 12，回撤止损线 10.8，最低 11.5 未触发
        d1 = make_bars([(11.0, 12.0, 11.5, 11.8, 10_000_000)], start="2024-01-02")
        r1 = eng.match(order, bar_from(d1, 0, 11.0), pos, cash=0)
        assert r1.filled_qty == 0 and r1.pending
        assert order.trail_ref == pytest.approx(12.0)
        # bar2：最低 10.7 跌破 10.8 → 以 10.8 成交
        d2 = make_bars([(11.7, 11.9, 10.7, 10.9, 10_000_000)], start="2024-01-03")
        r2 = eng.match(order, bar_from(d2, 0, 11.8), pos, cash=0)
        assert r2.filled_qty == 1000
        assert r2.price == pytest.approx(10.8)

    def test_volume_limit_partial_fill(self):
        # 成交量 10,000 股，参与率 25% → 最多 2,500 股
        data = make_bars([(10.0, 10.1, 9.9, 10.0, 10_000)])
        b = bar_from(data, 0, prev_close=10.0)
        cfg = MatchConfig(enable_price_limit=False, volume_limit_ratio=0.25, lot_size=100)
        eng = MatchingEngine(ZERO_COST, cfg)
        pos = pos_with(5000)
        order = Order(side=OrderSide.BUY, qty=5000, order_type=OrderType.MARKET)
        res = eng.match(order, b, pos, cash=1_000_000)
        assert res.filled_qty == 2500
        assert res.reject_reason == RejectReason.VOLUME_LIMIT.value
        assert res.expired  # DAY 单剩余作废
        assert res.pending is False

    def test_volume_limit_reject_when_partial_disabled(self):
        data = make_bars([(10.0, 10.1, 9.9, 10.0, 1_000)])
        b = bar_from(data, 0, prev_close=10.0)
        cfg = MatchConfig(enable_price_limit=False, volume_limit_ratio=0.25,
                          allow_partial=False, lot_size=100)
        eng = MatchingEngine(ZERO_COST, cfg)
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=1_000_000)
        assert res.filled_qty == 0 and res.fatal
        assert res.reject_reason == RejectReason.VOLUME_LIMIT.value

    def test_sqrt_impact_cost(self):
        # impact = 0.1 * sqrt(4000 / 1_000_000) = 0.00632
        data = make_bars([(10.0, 10.1, 9.9, 10.0, 1_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        cfg = MatchConfig(enable_price_limit=False, impact_coeff=0.1,
                          volume_limit_ratio=0.25)
        eng = MatchingEngine(ZERO_COST, cfg)
        order = Order(side=OrderSide.BUY, qty=4000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=1_000_000)
        expected = round_price(10.0 * (1 + 0.1 * np.sqrt(4000 / 1_000_000)))
        assert res.filled_qty == 4000
        assert res.price == pytest.approx(expected)
        assert res.impact_cost > 0

    def test_limit_up_open_blocks_buy(self):
        # 前收 10 → 涨停 11.00；开 11、最高 11、最低 11 一字板
        data = make_bars([(11.0, 11.0, 11.0, 11.0, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig())
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 0 and res.fatal
        assert res.reject_reason == RejectReason.LIMIT_UP.value

    def test_limit_up_open_but_board_broken_allows_buy(self):
        # 涨停开盘 11，盘中回落最低 10.8（开板）→ 能以涨停价买入
        data = make_bars([(11.0, 11.0, 10.8, 10.9, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig())
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 1000
        assert res.price == pytest.approx(11.0)

    def test_limit_down_blocks_sell(self):
        data = make_bars([(9.0, 9.0, 9.0, 9.0, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig())
        pos = pos_with(1000)
        order = Order(side=OrderSide.SELL, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, pos, cash=0)
        assert res.filled_qty == 0 and res.fatal
        assert res.reject_reason == RejectReason.LIMIT_DOWN.value

    def test_suspended_bar(self):
        data = make_bars([(0.0, 0.0, 0.0, 0.0, 0)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig())
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 0
        assert res.reject_reason == RejectReason.SUSPENDED.value
        assert res.expired

    def test_limit_price_out_of_band_is_invalid(self):
        data = make_bars([(10.0, 10.2, 9.8, 10.1, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig())
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.LIMIT, limit_price=12.0)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.fatal and res.reject_reason == RejectReason.PRICE_OUT_OF_BAND.value

    def test_insufficient_cash_partial(self):
        data = make_bars([(10.0, 10.1, 9.9, 10.0, 100_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig(enable_price_limit=False, lot_size=100))
        order = Order(side=OrderSide.BUY, qty=10000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=5000)
        assert res.filled_qty == 500  # 5000 / 10 = 500 股
        assert res.reject_reason == RejectReason.INSUFFICIENT_CASH.value

    def test_t_plus_one_blocks_sell(self):
        data = make_bars([(10.0, 10.1, 9.9, 10.0, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig(enable_price_limit=False))
        pos = Position(qty=1000, today_bought=1000)
        order = Order(side=OrderSide.SELL, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, pos, cash=0)
        assert res.filled_qty == 0 and res.fatal
        assert res.reject_reason == RejectReason.T1_LOCKED.value

    def test_buy_qty_not_lot_size_rejected(self):
        data = make_bars([(10.0, 10.1, 9.9, 10.0, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig(enable_price_limit=False, lot_size=100))
        order = Order(side=OrderSide.BUY, qty=50, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 0 and res.fatal
        assert res.reject_reason == RejectReason.LOT_TOO_SMALL.value

    def test_gtc_limit_above_band_clipped_to_limit_up(self):
        # 前收 10 → 涨停 11；GTC 止盈限价 12（越界）夹到 11，涨停日成交于 11
        data = make_bars([(10.9, 11.0, 10.8, 11.0, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(self.cm, MatchConfig())
        pos = pos_with(1000)
        order = Order(side=OrderSide.SELL, qty=1000, order_type=OrderType.LIMIT,
                      limit_price=12.0, tif="GTC", tag="止盈")
        res = eng.match(order, b, pos, cash=0)
        assert res.filled_qty == 1000
        assert res.price == pytest.approx(11.0)
        # 同价 DAY 单则是废单
        day = Order(side=OrderSide.SELL, qty=1000, order_type=OrderType.LIMIT,
                    limit_price=12.0, tif="DAY")
        res2 = eng.match(day, b, pos, cash=0)
        assert res2.fatal and res2.reject_reason == RejectReason.PRICE_OUT_OF_BAND.value

    def test_slippage_clipped_to_limit_up(self):
        cm = CostModel(commission_rate=0, min_commission=0, stamp_duty=0,
                       transfer_fee=0, slippage=0.10)
        data = make_bars([(10.95, 11.0, 10.9, 11.0, 10_000_000)])
        b = bar_from(data, 0, prev_close=10.0)
        eng = MatchingEngine(cm, MatchConfig())
        order = Order(side=OrderSide.BUY, qty=1000, order_type=OrderType.MARKET)
        res = eng.match(order, b, Position(), cash=100000)
        assert res.filled_qty == 1000
        assert res.price == pytest.approx(11.0)  # 不得以高于涨停价成交


# ===========================================================================
# 事件引擎端到端
# ===========================================================================
class TestEventEngineEndToEnd:
    def test_market_order_next_open_no_lookahead(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000_000),
            (10.0, 10.2, 9.9, 10.1, 10_000_000),
            (10.5, 10.8, 10.4, 10.6, 10_000_000),
        ])
        strat = Scripted({1: lambda ctx: ctx.buy(qty=None, tag="信号买入")})
        eng = OrderBacktestEngine(data, strategy=strat, cost_model=ZERO_COST,
                                  code="600519", initial_capital=100000)
        m, eq = eng.run()
        t = eng.get_trade_log()
        assert len(t) == 1
        assert t.iloc[0]["日期"] == data["date"].iloc[2]
        assert t.iloc[0]["价格"] == pytest.approx(10.5)
        # 信号日（下标1）吃不到上涨；成交日（下标2）才吃到 10.5→10.6
        assert eq.iloc[1] == pytest.approx(100000)
        assert eq.iloc[2] > 100000

    def test_bracket_stop_loss_takes_priority_over_take_profit(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t0
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t1 下单
            (10.0, 10.2, 9.9, 10.0, 10_000_000),   # t2 开盘买入成交 @10，挂 OCO 止损/止盈
            (10.2, 11.5, 9.2, 9.5, 10_000_000),    # t3 同时触及止盈 11 与止损 9.5
        ])
        strat = Scripted({1: lambda ctx: ctx.buy(qty=1000, tag="买入")})
        eng = OrderBacktestEngine(data, strategy=strat, cost_model=ZERO_COST,
                                  code="600519", stop_loss=0.05, take_profit=0.10,
                                  initial_capital=20000)
        m, eq = eng.run()
        t = eng.get_trade_log()
        sells = t[t["操作"] == "卖出"]
        assert len(sells) == 1
        assert sells.iloc[0]["原因"] == "止损"
        assert sells.iloc[0]["价格"] == pytest.approx(9.5)  # 跌到 9.5 触发止损
        # 订单日志里止盈单被 OCO 撤销
        orders = eng.get_order_log()
        tp = orders[orders["标签"] == "止盈"]
        assert len(tp) == 1 and tp.iloc[0]["状态"] == OrderStatus.CANCELED.value

    def test_trailing_stop_end_to_end(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t0
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t1 下单
            (10.0, 10.2, 9.9, 10.0, 10_000_000),   # t2 开盘买入成交 @10，挂追踪止损 10%
            (10.9, 12.0, 10.9, 11.8, 10_000_000),  # t3 最高 12 → 止损线 10.8，最低 10.9 未触发
            (11.7, 11.9, 10.6, 10.9, 10_000_000),  # t4 跌破 10.8
        ])
        strat = Scripted({1: lambda ctx: ctx.buy(qty=1000, tag="买入")})
        eng = OrderBacktestEngine(data, strategy=strat, cost_model=ZERO_COST,
                                  code="600519", trail_stop=0.10, initial_capital=20000)
        eng.run()
        t = eng.get_trade_log()
        sells = t[t["操作"] == "卖出"]
        assert len(sells) == 1
        assert sells.iloc[0]["原因"] == "追踪止损"
        assert sells.iloc[0]["日期"] == data["date"].iloc[4]
        assert sells.iloc[0]["价格"] == pytest.approx(10.8)

    def test_limit_order_end_to_end(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000_000),
            (10.0, 10.1, 9.4, 9.6, 10_000_000),
            (9.6, 9.8, 9.5, 9.7, 10_000_000),
        ])
        strat = Scripted({0: lambda ctx: ctx.buy(qty=1000, order_type="LIMIT",
                                                 limit_price=9.5, tag="低吸限价")})
        eng = OrderBacktestEngine(data, strategy=strat, cost_model=ZERO_COST,
                                  code="600519", initial_capital=20000)
        eng.run()
        t = eng.get_trade_log()
        assert len(t) == 1
        assert t.iloc[0]["日期"] == data["date"].iloc[1]
        assert t.iloc[0]["价格"] == pytest.approx(9.5)

    def test_reject_stats_limit_up_recorded(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t0 信号（收 10.00）
            (11.0, 11.0, 11.0, 11.0, 10_000_000),  # t1 一字涨停
            (11.2, 11.5, 11.1, 11.4, 10_000_000),  # t2 可买
        ])
        strat = Scripted({0: lambda ctx: ctx.buy(qty=1000, tag="追")})
        eng = OrderBacktestEngine(data, strategy=strat, cost_model=ZERO_COST,
                                  code="600519", initial_capital=20000)
        m, eq = eng.run()
        assert eng.reject_stats.get("涨停买不进") == 1
        orders = eng.get_order_log()
        assert orders.iloc[0]["状态"] == OrderStatus.REJECTED.value
        assert len(eng.get_trade_log()) == 0  # 拒单后不再自动重下

    def test_signal_adapter_retries_after_reject_and_matches_old_engine(self):
        # 用 sample_data 比较新旧引擎在信号模式下的结果（应基本一致）
        path = os.path.join(os.path.dirname(__file__), "..", "backtest", "sample_data.csv")
        data = pd.read_csv(path)
        data["date"] = pd.to_datetime(data["date"])
        strat = MovingAverageCross(short_window=5, long_window=20)
        signals = strat.generate_signals(data)

        from backtest.engine import BacktestEngine
        old = BacktestEngine(data, strat, cost_model=CostModel(), a_share_rules=False,
                             fill_mode="next_open", code="600519")
        m_old, _ = old.run(100000)

        new_engine = OrderBacktestEngine(data, signals=signals, cost_model=CostModel(),
                                         code="600519", initial_capital=100000)
        m_new, eq_new = new_engine.run()

        assert float(m_new["最终资金"]) == pytest.approx(float(m_old["最终资金"]), rel=0.01)
        assert len(new_engine.get_trade_log()) == len(old.get_trade_log())

    def test_suspended_order_expires_and_retries_via_adapter(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t0
            (10.0, 10.1, 9.9, 10.0, 0),            # t1 停牌
            (10.0, 10.2, 9.9, 10.1, 10_000_000),   # t2 复牌
        ])
        sig = pd.Series([1, 0, 0])
        adapter = SignalStrategyAdapter(sig)
        eng = OrderBacktestEngine(data, strategy=adapter, cost_model=ZERO_COST,
                                  code="600519", initial_capital=20000)
        eng.run()
        t = eng.get_trade_log()
        assert len(t) == 1
        assert t.iloc[0]["日期"] == data["date"].iloc[2]  # 停牌日 t1 无法成交，t2 才买到
        assert eng.reject_stats.get("停牌", 0) >= 1

    def test_volume_limit_partial_across_days_only_once(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000),        # t0
            (10.0, 10.1, 9.9, 10.0, 4_000),         # t1 成交量 4000 → 25% = 1000 股
            (10.0, 10.1, 9.9, 10.0, 10_000_000),    # t2
        ])
        strat = Scripted({0: lambda ctx: ctx.buy(qty=2000, tag="大单")})
        cfg = MatchConfig(volume_limit_ratio=0.25, lot_size=100)
        eng = OrderBacktestEngine(data, strategy=strat, cost_model=ZERO_COST,
                                  code="600519", match_config=cfg,
                                  initial_capital=50000)
        eng.run()
        t = eng.get_trade_log()
        assert len(t) == 1
        assert t.iloc[0]["股数"] == 1000
        assert eng.reject_stats.get("成交量限制") == 1

    def test_corporate_action_dividend_and_bonus(self):
        bro = Broker(initial_cash=0, cost_model=ZERO_COST, code="600519")
        bro.position("600519").on_buy(1000, 10.0, 0.0, "2024-01-02")
        bro.position("600519").settle()
        cash0 = bro.cash
        bro.apply_corporate_action("2024-06-01", cash_per_share=0.5, bonus_ratio=0.1)
        pos = bro.position("600519")
        assert bro.cash == pytest.approx(cash0 + 500.0)
        assert pos.qty == 1100
        assert pos.avg_cost == pytest.approx(10.0 / 1.1)

    def test_gtc_stop_survives_day_expiry_and_triggers_later(self):
        data = make_bars([
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t0
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t1 下单
            (10.0, 10.1, 9.9, 10.0, 10_000_000),   # t2 开盘成交 @10，收盘挂 GTC 止损 9.5
            (10.0, 10.1, 9.8, 9.9, 10_000_000),    # t3 未触发（最低 9.8）
            (9.8, 9.9, 9.0, 9.2, 10_000_000),      # t4 最低 9.0 → 触发，按 9.5 成交
        ])
        hooks = {
            1: lambda ctx: ctx.buy(qty=1000, tag="买入"),
            2: lambda ctx: ctx.sell(qty=1000, order_type="STOP", stop_price=9.5,
                                    tif="GTC", tag="止损"),
        }
        eng = OrderBacktestEngine(data, strategy=Scripted(hooks), cost_model=ZERO_COST,
                                  code="600519", initial_capital=20000)
        eng.run()
        orders = eng.get_order_log()
        sell_order = orders[orders["标签"] == "止损"].iloc[0]
        assert sell_order["状态"] == OrderStatus.FILLED.value
        t = eng.get_trade_log()
        sells = t[t["操作"] == "卖出"]
        assert len(sells) == 1
        assert sells.iloc[0]["日期"] == data["date"].iloc[4]
        assert sells.iloc[0]["价格"] == pytest.approx(9.5)

    def test_sell_without_position_is_rejected(self):
        data = make_bars([(10.0, 10.1, 9.9, 10.0, 10_000_000),
                          (10.0, 10.1, 9.9, 10.0, 10_000_000)])
        strat = Scripted({0: lambda ctx: ctx.sell(qty=500, tag="空卖")})
        eng = OrderBacktestEngine(data, strategy=strat, cost_model=ZERO_COST,
                                  code="600519", initial_capital=20000)
        eng.run()
        orders = eng.get_order_log()
        assert orders.iloc[0]["状态"] == OrderStatus.REJECTED.value
        assert orders.iloc[0]["拒单原因"] == RejectReason.INSUFFICIENT_SHARES.value

    def test_strategy_context_history_has_no_future(self):
        data = make_bars([(10 + i, 10.1 + i, 9.9 + i, 10 + i, 10_000_000) for i in range(5)])
        seen = {}

        class Probe(EventStrategy):
            def on_bar(self, ctx):
                seen[ctx.index] = ctx.history(10)["close"].tolist()

        eng = OrderBacktestEngine(data, strategy=Probe(), cost_model=ZERO_COST,
                                  code="600519", initial_capital=20000)
        eng.run()
        assert seen[2] == [10.0, 11.0, 12.0]
        assert max(seen[0]) == 10.0


# ===========================================================================
# 扩展绩效分析
# ===========================================================================
class TestExtendedMetrics:
    def test_monthly_returns_table_shape(self):
        dates = pd.bdate_range("2024-01-02", "2024-03-29")
        eq = pd.Series(np.linspace(100, 110, len(dates)), index=dates)
        table = monthly_returns_table(eq)
        assert list(table.columns) == [f"{m}月" for m in range(1, 13)] + ["全年"]
        assert 2024 in table.index
        assert np.isfinite(table.loc[2024, "1月"])

    def test_drawdown_details(self):
        dates = pd.bdate_range("2024-01-02", periods=6)
        eq = pd.Series([100, 120, 90, 95, 110, 125], index=dates)
        dd = drawdown_details(eq)
        assert dd["最大回撤"] == pytest.approx(-0.25)
        assert dd["峰值日"] == dates[1]
        assert dd["谷底日"] == dates[2]
        assert dd["回撤次数"] == 1

    def test_rolling_sharpe_bootstrap_turnover(self):
        dates = pd.bdate_range("2024-01-02", periods=200)
        rng = np.random.default_rng(7)
        rets = rng.normal(0.0005, 0.01, size=200)
        eq = pd.Series(100000 * (1 + rets).cumprod(), index=dates)
        rs = rolling_sharpe(eq, window=60)
        assert len(rs) > 0 and np.isfinite(rs.iloc[-1])
        ci = bootstrap_sharpe_ci(pd.Series(rets), n_boot=200, seed=1)
        assert ci["low"] <= ci["sharpe"] <= ci["high"]
        trades = pd.DataFrame({"操作": ["买入", "卖出"], "金额": [50000.0, 51000.0],
                               "费用": [15.0, 65.0]})
        ts = turnover_stats(trades, avg_equity=100000)
        assert ts["双边换手倍数"] == pytest.approx(1.01)
        assert ts["总费用"] == pytest.approx(80.0)
