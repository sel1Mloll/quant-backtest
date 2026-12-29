"""事件驱动回测引擎（订单簿撮合）。

与旧 ``BacktestEngine`` 的区别：

| 维度 | 旧 BacktestEngine（信号记账） | 本引擎（OrderBacktestEngine） |
|------|-------------------------------|--------------------------------|
| 决策接口 | 生成整段信号序列 | ``on_bar(ctx)`` 逐根 K 线回调，可选高级订单 |
| 订单 | 只有市价意图 | MARKET / LIMIT / STOP / STOP_LIMIT / TRAILING_STOP，DAY / GTC，OCO |
| 撮合 | 次日开盘、固定规则 | MatchingEngine：涨跌停 / 一字板 / 停牌 / 成交量限制 / 冲击成本 / K 线内路径 |
| 账户 | 单一现金 + 股数变量 | Broker + Position 双账本（总量 / 可卖量 T+1） |
| 回报 | 事后生成交易记录 | 逐笔 Fill 回报，``on_fill`` 钩子可直接挂止盈止损 |
| 拒单 | 事后统计 skipped | 订单状态机 + 拒单原因逐项统计 |

时间顺序严格为「T 日收盘产生订单 → T+1 日开盘撮合」，策略回调只拿到
``<= 当前 bar`` 的数据，结构上杜绝未来函数。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .a_share import round_price
from .broker import Broker
from .cost_model import CostModel
from .execution import BarContext, MatchConfig
from .metrics import calculate_metrics, summarize_trades
from .orders import Fill, Order, OrderSide

A_SHARE_TRADING_DAYS = 243


# ---------------------------------------------------------------------------
# 策略上下文
# ---------------------------------------------------------------------------
class StrategyContext:
    """策略在 ``on_bar`` 中能看到的全部信息 + 下单 API"""

    def __init__(self, engine: "OrderBacktestEngine", broker: Broker,
                 data: pd.DataFrame, code: str = ""):
        self.engine = engine
        self.broker = broker
        self.data = data
        self.code = code
        self.index = 0
        self._bar: Optional[BarContext] = None

    # --- 只读视图 ---
    @property
    def date(self):
        return self._bar.date if self._bar is not None else None

    @property
    def bar(self) -> Optional[BarContext]:
        return self._bar

    @property
    def cash(self) -> float:
        return float(self.broker.cash)

    @property
    def equity(self) -> float:
        return float(self.broker.equity)

    @property
    def position(self):
        return self.broker.position(self.code)

    def history(self, n: Optional[int] = 60) -> pd.DataFrame:
        """返回截止当前 bar（含）的最近 n 根 K 线，不含未来数据"""
        end = self.index + 1
        start = 0 if not n or n <= 0 else max(0, end - int(n))
        return self.data.iloc[start:end]

    def price(self) -> float:
        return float(self._bar.close) if self._bar is not None else float("nan")

    # --- 下单 ---
    def order(self, side, qty: Optional[int] = None, order_type="MARKET",
              limit_price: Optional[float] = None, stop_price: Optional[float] = None,
              trail_pct: Optional[float] = None, tif: str = "DAY", tag: str = "",
              oco_group: Optional[str] = None) -> Order:
        """提交委托。``qty=None`` 表示全仓意图（买单按可用资金最大整手，卖单按可卖持仓）"""
        return self.broker.submit(
            side=side, qty=int(qty) if qty is not None else 0,
            order_type=order_type, limit_price=limit_price, stop_price=stop_price,
            trail_pct=trail_pct, tif=tif, tag=tag, oco_group=oco_group,
            code=self.code, created_bar=self.index,
            created_date=self.date,
        )

    def buy(self, qty: Optional[int] = None, **kwargs) -> Order:
        kwargs.setdefault("tag", "买入")
        return self.order(OrderSide.BUY, qty=qty, **kwargs)

    def sell(self, qty: Optional[int] = None, **kwargs) -> Order:
        kwargs.setdefault("tag", "卖出")
        return self.order(OrderSide.SELL, qty=qty, **kwargs)

    def cancel(self, order_id: int, reason: str = "策略撤单") -> bool:
        return self.broker.cancel(order_id, reason)

    def cancel_all(self, reason: str = "策略撤单"):
        self.broker.cancel_all(reason)


# ---------------------------------------------------------------------------
# 策略基类
# ---------------------------------------------------------------------------
class EventStrategy:
    """事件驱动策略基类，重写 ``on_bar`` 即可；``on_fill`` 可用于挂止盈止损"""

    name = "事件策略"

    def __init__(self, name: Optional[str] = None):
        if name:
            self.name = name

    def on_start(self, ctx: StrategyContext):
        pass

    def on_bar(self, ctx: StrategyContext):
        pass

    def on_fill(self, fill: Fill, ctx: StrategyContext):
        pass

    def on_stop(self, ctx: StrategyContext):
        pass


# ---------------------------------------------------------------------------
# 信号适配：把旧版「1 买 / -1 卖 / 0 保持」信号序列接到事件引擎上
# ---------------------------------------------------------------------------
class SignalStrategyAdapter(EventStrategy):
    """把 ``BaseStrategy.generate_signals`` 的信号接到订单引擎。

    信号语义与旧引擎一致：1 转持有、-1 转空仓、0 保持。信号为「动作」序列，
    持有状态做前向填充；若涨停买不进导致当日未成交，下一交易日会继续尝试买入。
    止损 / 止盈 / 追踪止损由引擎层的保护单机制统一挂出（见
    ``OrderBacktestEngine(stop_loss=..., take_profit=..., trail_stop=...)``）。
    """

    def __init__(self, signals: pd.Series, name: str = "信号策略"):
        super().__init__(name)
        self.signals = pd.Series(signals).reset_index(drop=True)
        state = self.signals.replace(0, np.nan).ffill().fillna(0)
        self.target_state = (state > 0).astype(int)

    def on_bar(self, ctx: StrategyContext):
        t = ctx.index
        if t >= len(self.target_state):
            return
        target = int(self.target_state.iloc[t])
        pos = ctx.position
        if target == 1 and pos.qty == 0:
            ctx.buy(qty=None, tag="信号买入")
        elif target == 0 and pos.qty > 0:
            # 清仓前撤掉未成交的保护单，避免重复卖出
            ctx.cancel_all("信号卖出撤单")
            ctx.sell(qty=None, tag="信号卖出")


# ---------------------------------------------------------------------------
# 引擎
# ---------------------------------------------------------------------------
class OrderBacktestEngine:
    """订单驱动的 A 股日线回测引擎。

    Parameters
    ----------
    data : DataFrame
        日线数据，列：date / open / high / low / close / volume（volume 单位为股）
    strategy : EventStrategy, optional
        事件策略；与 ``signals`` 二选一
    signals : Series, optional
        旧版 1/-1/0 信号序列，会被包装成 SignalStrategyAdapter
    initial_capital : float
    cost_model : CostModel, optional
        默认 CostModel()（佣金万三最低 5 元 + 印花税卖 0.05% + 过户费 0.001%）
    a_share_rules : bool, default True
        是否启用 A 股涨跌停 / T+1 / 整手约束（False 时不限制涨跌停与 T+1，用于对比）
    """

    def __init__(self, data: pd.DataFrame, strategy: Optional[EventStrategy] = None,
                 signals: Optional[pd.Series] = None, initial_capital: float = 100000.0,
                 cost_model: Optional[CostModel] = None, lot_size: int = 100,
                 code: Optional[str] = None, is_st: bool = False, name: str = "",
                 match_config: Optional[MatchConfig] = None,
                 a_share_rules: bool = True, stop_loss: float = 0.0,
                 take_profit: float = 0.0, trail_stop: float = 0.0,
                 corporate_actions: Optional[dict] = None):
        self.data = data.sort_values("date").reset_index(drop=True)
        self.initial_capital = float(initial_capital)
        self.code = code or ""
        self.is_st = bool(is_st)
        self.name = name or ""
        self.lot_size = int(lot_size) if lot_size else 100
        self.cost_model = cost_model or CostModel()
        self.a_share_rules = bool(a_share_rules)
        cfg = match_config or MatchConfig(lot_size=self.lot_size)
        cfg.lot_size = self.lot_size
        cfg.enable_price_limit = bool(a_share_rules)
        cfg.enable_t_plus_one = bool(a_share_rules)
        self.match_config = cfg.normalized()
        self.corporate_actions = dict(corporate_actions or {})
        # 止损/止盈参数默认注入给信号适配器
        self.stop_loss = float(stop_loss or 0.0)
        self.take_profit = float(take_profit or 0.0)
        self.trail_stop = float(trail_stop or 0.0)

        if strategy is not None:
            self.strategy = strategy
        elif signals is not None:
            self.strategy = SignalStrategyAdapter(
                signals, name=f"{getattr(signals, 'name', '') or '信号'}策略")
        else:
            raise ValueError("必须提供 strategy 或 signals 之一")

        self.broker: Optional[Broker] = None
        self.equity_curve: Optional[pd.Series] = None
        self.positions: Optional[pd.Series] = None
        self.trades: Optional[pd.DataFrame] = None
        self.orders: Optional[pd.DataFrame] = None
        self.fills: List[Fill] = []
        self.reject_stats: Dict[str, int] = {}
        self.metrics: Dict[str, object] = {}

    def run(self, initial_capital: Optional[float] = None):
        cap = float(initial_capital) if initial_capital is not None else self.initial_capital
        data = self.data
        n = len(data)
        dates = pd.to_datetime(data["date"])
        broker = Broker(
            initial_cash=cap, cost_model=self.cost_model, match_config=self.match_config,
            lot_size=self.lot_size, code=self.code, is_st=self.is_st, name=self.name,
            enable_price_limit=self.match_config.enable_price_limit,
            t_plus_one=self.match_config.enable_t_plus_one,
        )
        self.broker = broker
        ctx = StrategyContext(self, broker, data, code=self.code)

        self.strategy.on_start(ctx)

        equity = np.full(n, np.nan)
        held = np.zeros(n, dtype=int)
        prev_close = None

        for t in range(n):
            row = data.iloc[t]
            date_t = dates.iloc[t]
            bar = BarContext.from_row(
                row, date=date_t, prev_close=prev_close, code=self.code,
                is_st=self.is_st, name=self.name,
                enable_price_limit=self.match_config.enable_price_limit,
            )
            ctx.index = t
            ctx._bar = bar

            # 1) 开盘撮合（订单来自 t-1 日收盘决策）
            fills = broker.process_bar(bar, t)
            self.fills.extend(fills)
            for f in fills:
                self.strategy.on_fill(f, ctx)
                self._submit_protection(f, ctx)
            self._cancel_protection_if_flat(fills, ctx)

            # 2) 收盘估值（策略在收盘决策时看到当日收盘后的权益）
            broker.mark(bar, record=True)
            equity[t] = broker.equity
            held[t] = 1 if broker.position(self.code).qty > 0 else 0

            # 3) 收盘策略回调：产生的订单在 t+1 日开盘撮合
            self.strategy.on_bar(ctx)

            # 4) 日终：DAY 单过期、T+1 解锁
            broker.end_of_bar(bar, t)

            prev_close = bar.close

        self.strategy.on_stop(ctx)

        eq_s = pd.Series(equity, index=dates)
        self.equity_curve = eq_s
        self.positions = pd.Series(held, index=dates)
        self.trades = pd.DataFrame(broker.trade_rows)
        self.orders = broker.get_order_log()
        self.reject_stats = broker.reject_summary()

        held_prev = pd.Series(np.concatenate([[0], held[:-1]]), index=dates)
        metrics = calculate_metrics(eq_s, positions=held_prev,
                                    periods_per_year=A_SHARE_TRADING_DAYS)
        metrics["初始资金"] = f"{cap:.2f}"
        metrics["最终资金"] = f"{float(eq_s.iloc[-1]):.2f}"
        metrics["成交模式"] = "订单簿撮合（T日收盘下单 → T+1开盘成交）"

        trades = self.trades
        if trades is not None and len(trades) > 0:
            total_fee = float(trades["费用"].sum())
            metrics["总交易费用"] = f"{total_fee:.2f}"
            metrics["交易成本占比"] = f"{total_fee / cap:.4%}" if cap > 0 else "0.0000%"
            metrics["成交笔数"] = int(len(trades))
            metrics["滑点成本"] = f"{float(trades['滑点成本'].sum()):.2f}" if "滑点成本" in trades else "0.00"
            metrics["冲击成本"] = f"{float(trades['冲击成本'].sum()):.2f}" if "冲击成本" in trades else "0.00"
        else:
            metrics["总交易费用"] = "0.00"
            metrics["交易成本占比"] = "0.0000%"
            metrics["成交笔数"] = 0
        metrics.update(summarize_trades(trades))
        if self.reject_stats:
            metrics["拒单统计"] = "；".join(f"{k} {v}" for k, v in self.reject_stats.items())
        if trades is None or len(trades) == 0:
            parts = []
            rs = self.reject_stats or {}
            if rs.get("资金不足一手"):
                parts.append("资金不足一手")
            if rs.get("涨停买不进"):
                parts.append(f"涨停买不进 {rs['涨停买不进']} 次")
            if rs.get("停牌"):
                parts.append(f"停牌跳过 {rs['停牌']} 次")
            if parts:
                metrics["未成交提示"] = "未成交原因：" + "；".join(parts)
        self.metrics = metrics
        return metrics, eq_s

    # ------------------------------------------------------------------
    # 保护单：买入成交后按引擎配置自动挂 OCO（止损 / 止盈 / 追踪止损）
    # ------------------------------------------------------------------
    PROTECT_TAGS = ("止损", "止盈", "追踪止损")

    def _submit_protection(self, fill: Fill, ctx: StrategyContext):
        if fill.side != OrderSide.BUY or fill.qty <= 0:
            return
        if not (self.stop_loss > 0 or self.take_profit > 0 or self.trail_stop > 0):
            return
        ref = float(fill.price)
        group = f"bracket-{fill.order_id}"
        if self.stop_loss > 0:
            ctx.sell(qty=fill.qty, order_type="STOP",
                     stop_price=round_price(ref * (1.0 - self.stop_loss)),
                     tif="GTC", tag="止损", oco_group=group)
        if self.trail_stop > 0:
            ctx.sell(qty=fill.qty, order_type="TRAILING_STOP",
                     trail_pct=self.trail_stop, tif="GTC", tag="追踪止损",
                     oco_group=group)
        if self.take_profit > 0:
            ctx.sell(qty=fill.qty, order_type="LIMIT",
                     limit_price=round_price(ref * (1.0 + self.take_profit)),
                     tif="GTC", tag="止盈", oco_group=group)

    def _cancel_protection_if_flat(self, fills: List[Fill], ctx: StrategyContext):
        if not fills:
            return
        if not any(f.side == OrderSide.SELL for f in fills):
            return
        if ctx.position.qty > 0:
            return
        for order in list(self.broker.pending_orders):
            if order.is_sell and order.tag in self.PROTECT_TAGS:
                self.broker.cancel(order.order_id, "已清仓撤保护单")

    # ------------------------------------------------------------------
    def get_trade_log(self) -> pd.DataFrame:
        if self.trades is None:
            return pd.DataFrame()
        return self.trades.copy()

    def get_order_log(self) -> pd.DataFrame:
        if self.orders is None:
            return pd.DataFrame()
        return self.orders.copy()


__all__ = [
    "StrategyContext", "EventStrategy", "SignalStrategyAdapter",
    "OrderBacktestEngine",
]
