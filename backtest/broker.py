"""Broker：订单簿 + 双账本（现金 / 持仓）+ 撮合调度 + 成交回报。

对标 backtrader 的 Broker、Qlib 的 ``Exchange + Account + Position``、
zipline 的 blotter：所有委托先进入订单簿，按当日 K 线由 ``MatchingEngine``
逐单撮合，成交回报同步更新现金和持仓。

关键行为：
- 撮合优先级：追踪止损 / 止损 > 止损限价 > 限价 > 市价。同一根 K 线同时
  触及止损与止盈时，止损先成交（悲观口径），OCO 组内其余订单随即撤销。
- 资金不足 / 成交量受限：默认部分成交（剩余 DAY 单作废，GTC 继续挂）。
- T+1：持仓分「总量 / 可卖量」两本账，日终结算解锁今日买入部分。
- 现金分红 / 送转：``apply_corporate_action`` 按除权日调整现金与股数。
- 拒单原因统计：``reject_stats`` 逐项记录停牌 / 涨停买不进 / 跌停卖不出 /
  成交量限制 / 资金不足一手 / T+1不可卖 等，供报告与诊断使用。
"""

from __future__ import annotations

import math
from collections import Counter, OrderedDict
from typing import Dict, List, Optional

from .cost_model import CostModel
from .execution import BarContext, MatchConfig, MatchingEngine, MatchResult
from .orders import (
    Fill, Order, OrderSide, OrderStatus, OrderType, Position, RejectReason,
)

# 撮合优先级（数值越小越先撮合；止损类优先保证悲观口径）
_PRIORITY = {
    OrderType.TRAILING_STOP: 0,
    OrderType.STOP: 0,
    OrderType.STOP_LIMIT: 1,
    OrderType.LIMIT: 2,
    OrderType.MARKET: 3,
}


class Broker:
    def __init__(self, initial_cash: float = 100000.0,
                 cost_model: Optional[CostModel] = None,
                 match_config: Optional[MatchConfig] = None,
                 lot_size: int = 100, code: str = "", is_st: bool = False,
                 name: str = "", enable_price_limit: bool = True,
                 t_plus_one: bool = True):
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.code = code or ""
        cfg = match_config or MatchConfig()
        cfg.lot_size = int(lot_size) if lot_size else 100
        cfg.enable_price_limit = bool(enable_price_limit)
        cfg.enable_t_plus_one = bool(t_plus_one)
        self.match_config = cfg.normalized()
        self.cost_model = cost_model or CostModel()
        self.engine = MatchingEngine(
            self.cost_model, self.match_config, code=code, is_st=is_st, name=name,
        )

        self.positions: "OrderedDict[str, Position]" = OrderedDict()
        self.orders: List[Order] = []
        self.pending_orders: List[Order] = []
        self.fills: List[Fill] = []
        self.trade_rows: List[dict] = []
        self.reject_stats: Counter = Counter()
        self.equity_history: "OrderedDict[object, float]" = OrderedDict()
        self._next_order_id = 1
        self._held: Dict[object, int] = {}
        self.corporate_actions: Dict[object, list] = {}
        self.last_equity = self.initial_cash

    # ------------------------------------------------------------------
    # 持仓 / 权益
    # ------------------------------------------------------------------
    def position(self, code: Optional[str] = None) -> Position:
        code = code if code is not None else self.code
        code = code or ""
        if code not in self.positions:
            self.positions[code] = Position(code=code)
        return self.positions[code]

    @property
    def equity(self) -> float:
        return float(self.cash) + sum(p.market_value for p in self.positions.values())

    @property
    def total_fees(self) -> float:
        return float(sum(f.fee for f in self.fills))

    # ------------------------------------------------------------------
    # 委托
    # ------------------------------------------------------------------
    def submit(self, side, qty: Optional[int] = 0, order_type="MARKET",
               limit_price: Optional[float] = None, stop_price: Optional[float] = None,
               trail_pct: Optional[float] = None, tif: str = "DAY", tag: str = "",
               oco_group: Optional[str] = None, code: Optional[str] = None,
               created_bar: int = -1, created_date=None) -> Order:
        side_e = side if isinstance(side, OrderSide) else OrderSide(str(side).upper())
        type_e = order_type if isinstance(order_type, OrderType) else OrderType(str(order_type).upper())
        order = Order(
            side=side_e,
            qty=int(qty) if qty is not None else 0,
            order_type=type_e,
            limit_price=limit_price,
            stop_price=stop_price,
            trail_pct=trail_pct,
            tif=str(tif).upper(),
            tag=tag,
            oco_group=oco_group,
            code=code if code is not None else self.code,
            order_id=self._next_order_id,
            created_date=created_date,
            created_bar=int(created_bar),
            status=OrderStatus.SUBMITTED,
        )
        self._next_order_id += 1
        # DAY 单在「下一个交易日」收盘后过期（订单在收盘提交，最早次日开盘撮合）
        order.expires_bar = (int(created_bar) + 1) if order.tif == "DAY" else None
        self.orders.append(order)
        self.pending_orders.append(order)
        return order

    def cancel(self, order_id: int, reason: str = "手动撤单") -> bool:
        for order in self.pending_orders:
            if order.order_id == order_id and order.active:
                order.mark_canceled(reason)
                self.pending_orders = [o for o in self.pending_orders if o.active]
                return True
        return False

    def cancel_all(self, reason: str = "撤单"):
        for order in self.pending_orders:
            if order.active:
                order.mark_canceled(reason)
        self.pending_orders = []

    # ------------------------------------------------------------------
    # 全仓意图单：qty == 0 时在撮合前解析成具体股数
    # ------------------------------------------------------------------
    def _resolve_all_in(self, order: Order, bar: BarContext, pos: Position):
        if order.qty > 0:
            return
        cfg = self.match_config
        if order.is_buy:
            if bar.suspended or not math.isfinite(bar.open) or bar.open <= 0:
                # 停牌日无法估算可买数量，交给撮合器按停牌拒单/等待
                order.qty = 0
                return
            est_px = bar.open * (1.0 + float(self.cost_model.slippage))
            shares = self.cost_model.max_affordable_shares(self.cash, est_px, cfg.lot_size)
            order.qty = shares if shares > 0 else int(cfg.lot_size)
        else:
            # 卖出按可卖数量解析（受 T+1 约束）；无持仓时置 1 手单位让撮合器报「持仓不足」
            order.qty = pos.sellable if pos.sellable > 0 else int(cfg.lot_size)

    # ------------------------------------------------------------------
    # 撮合与记账
    # ------------------------------------------------------------------
    def process_bar(self, bar: BarContext, bar_index: Optional[int] = None) -> List[Fill]:
        """用当前 K 线撮合订单簿里所有活跃订单，返回本次成交回报列表"""
        pos = self.position(bar.code)
        if math.isfinite(bar.open) and bar.open > 0:
            pos.mark(bar.open)

        fills: List[Fill] = []
        if not self.pending_orders:
            return fills

        pending = sorted(
            list(self.pending_orders),
            key=lambda o: (_PRIORITY.get(o.order_type, 9), o.order_id),
        )
        executed_groups = set()

        for order in pending:
            if not order.active:
                continue
            if order.oco_group and order.oco_group in executed_groups:
                continue

            self._resolve_all_in(order, bar, pos)
            if order.qty <= 0:
                # 全仓意图在停牌日未能解析数量：按停牌处理
                order.mark_expired(RejectReason.SUSPENDED.value)
                self.reject_stats[RejectReason.SUSPENDED.value] += 1
                continue

            result = self.engine.match(order, bar, pos, self.cash)

            if result.fatal:
                reason = result.reject_reason or "拒单"
                order.mark_rejected(reason)
                self.reject_stats[reason] += 1
                continue

            if result.filled > 0:
                fill = self._execute(order, result, bar)
                fills.append(fill)
                if order.oco_group:
                    executed_groups.add(order.oco_group)
                    for other in self.pending_orders:
                        if other is not order and other.oco_group == order.oco_group and other.active:
                            other.mark_canceled("OCO成交撤单")
                if result.expired and order.remaining > 0:
                    order.mark_expired(result.reject_reason or "")
                    if result.reject_reason:
                        self.reject_stats[result.reject_reason] += 1
                elif result.reject_reason:
                    self.reject_stats[result.reject_reason] += 1
            elif result.expired:
                order.mark_expired(result.reject_reason or "")
                if result.reject_reason:
                    self.reject_stats[result.reject_reason] += 1
            elif result.reject_reason:
                self.reject_stats[result.reject_reason] += 1

        self.pending_orders = [o for o in self.pending_orders if o.active]
        return fills

    def _execute(self, order: Order, result: MatchResult, bar: BarContext) -> Fill:
        qty = int(result.filled_qty)
        price = float(result.price)
        amount = price * qty
        fee = float(result.fee)
        pos = self.position(bar.code)

        realized = None
        if order.is_buy:
            self.cash -= amount + fee
            pos.on_buy(qty, price, fee, bar.date)
        else:
            self.cash += amount - fee
            realized = pos.on_sell(qty, price, fee, bar.date)

        order.apply_fill(qty, price, fee)
        fill = Fill(
            date=bar.date, order_id=order.order_id, side=order.side, qty=qty,
            price=price, amount=amount, fee=fee,
            reason=result.reason or order.tag or order.order_type.value,
            tag=order.tag, slippage_cost=result.slippage_cost,
            impact_cost=result.impact_cost, realized_pnl=realized,
            order_type=order.order_type.value, code=bar.code,
        )
        self.fills.append(fill)
        self.trade_rows.append(fill.to_row())
        return fill

    # ------------------------------------------------------------------
    # 日终：DAY 单过期 + T+1 解锁 + 估值
    # ------------------------------------------------------------------
    def mark(self, bar: BarContext, record: bool = True):
        pos = self.position(bar.code)
        if math.isfinite(bar.close) and bar.close > 0:
            pos.mark(bar.close)
        self.last_equity = self.equity
        if record:
            self.equity_history[bar.date] = self.last_equity
            self._held[bar.date] = 1 if pos.qty > 0 else 0
        return self.last_equity

    def end_of_bar(self, bar: BarContext, bar_index: Optional[int] = None):
        # 1) DAY 单过期：走到它第一个可撮合日收盘仍未完全成交 → 剩余作废
        for order in self.pending_orders:
            if not order.active:
                continue
            if order.tif == "DAY" and order.expires_bar is not None \
                    and bar_index is not None and int(bar_index) >= int(order.expires_bar):
                order.mark_expired(order.reject_reason or "")
        self.pending_orders = [o for o in self.pending_orders if o.active]

        # 2) T+1 解锁：今日买入部分次日可卖
        for pos in self.positions.values():
            pos.settle()

    # ------------------------------------------------------------------
    # 公司行为：现金分红 / 送转
    # ------------------------------------------------------------------
    def apply_corporate_action(self, date, cash_per_share: float = 0.0,
                               bonus_ratio: float = 0.0, code: Optional[str] = None):
        """按除权除息日调整现金与股数：每股派现 cash_per_share 元，每股送转 bonus_ratio 股"""
        target = code if code is not None else None
        for c, pos in self.positions.items():
            if pos.qty <= 0:
                continue
            if target is not None and c != target:
                continue
            if cash_per_share:
                self.cash += pos.qty * float(cash_per_share)
            if bonus_ratio and bonus_ratio > 0:
                extra = int(round(pos.qty * float(bonus_ratio)))
                pos.qty += extra
                # 送转成本摊薄：总成本不变，股数变多
                if pos.qty > 0 and pos.avg_cost > 0:
                    pos.avg_cost = pos.avg_cost * (1.0 / (1.0 + float(bonus_ratio)))

    # ------------------------------------------------------------------
    # 报表
    # ------------------------------------------------------------------
    def get_trade_log(self):
        import pandas as pd
        return pd.DataFrame(self.trade_rows)

    def get_order_log(self):
        import pandas as pd
        rows = []
        for o in self.orders:
            rows.append({
                "日期": o.created_date,
                "订单号": o.order_id,
                "操作": "买入" if o.is_buy else "卖出",
                "类型": o.order_type.value,
                "状态": o.status.value,
                "委托数量": int(o.qty),
                "成交数量": int(o.filled_qty),
                "成交均价": round(float(o.avg_fill_price), 4) if o.filled_qty else None,
                "拒单原因": o.reject_reason or "",
                "标签": o.tag,
            })
        return pd.DataFrame(rows)

    def reject_summary(self) -> dict:
        return {str(k): int(v) for k, v in self.reject_stats.items() if v}


__all__ = ["Broker"]
