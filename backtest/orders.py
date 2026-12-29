"""订单 / 成交 / 持仓的状态机与账本对象。

设计参考 backtrader 的 Order/Position 生命周期，以及 RQAlpha、Qlib 的
「订单 → 撮合 → 成交回报 → 记账」四段式结构：

- ``Order``：一次委托。带类型（市价 / 限价 / 止损 / 止损限价 / 追踪止损）、
  有效期 DAY 或 GTC、OCO 组、标签；状态从 NEW → SUBMITTED → PARTIAL →
  FILLED / CANCELED / REJECTED / EXPIRED 单向前进。
- ``Fill``：一笔成交回报，带成交价、数量、佣金、滑点与冲击成本拆分量。
- ``Position``：持仓账本。维护总量、可卖量（T+1 锁定今日买入）与含费成本价。

所有价格单位均为元、数量为股、时间为交易日 Timestamp。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# 枚举
# ---------------------------------------------------------------------------
class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"            # 市价单：按次日开盘价撮合
    LIMIT = "LIMIT"              # 限价单
    STOP = "STOP"                # 止损单（条件触发后转市价）
    STOP_LIMIT = "STOP_LIMIT"    # 止损限价单
    TRAILING_STOP = "TRAILING_STOP"  # 追踪止损单（回撤百分比触发）


class OrderStatus(str, Enum):
    NEW = "NEW"
    SUBMITTED = "SUBMITTED"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"

    @property
    def active(self) -> bool:
        return self in (OrderStatus.NEW, OrderStatus.SUBMITTED, OrderStatus.PARTIAL)


class RejectReason(str, Enum):
    """拒单原因。枚举值即中文说明，直接写进日志/统计。"""

    SUSPENDED = "停牌"
    LIMIT_UP = "涨停买不进"
    LIMIT_DOWN = "跌停卖不出"
    VOLUME_LIMIT = "成交量限制"
    INSUFFICIENT_CASH = "资金不足一手"
    INSUFFICIENT_SHARES = "可卖持仓不足"
    T1_LOCKED = "T+1不可卖"
    LOT_TOO_SMALL = "不足一手"
    INVALID_PRICE = "价格无效"
    PRICE_OUT_OF_BAND = "超涨跌停价无效委托"


# ---------------------------------------------------------------------------
# 订单
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class Order:
    """一笔委托。

    Attributes
    ----------
    side, qty, order_type : 委托方向、数量、类型。``qty == 0`` 表示「全仓意图」：
        买单按当时可用现金的最大整手数、卖单按可卖持仓全部，由 Broker 在撮合前解析
    limit_price : 限价（LIMIT / STOP_LIMIT）
    stop_price : 触发价（STOP / STOP_LIMIT / TRAILING_STOP 的初始值）
    trail_pct : 追踪止损回撤比例（如 0.08 = 从最高价回撤 8% 触发）
    tif : DAY（只在下一次撮合有效）/ GTC（一直有效直到成交或手动撤单）
    tag : 业务标签（如 "止损"、"止盈"），写进交易日志的「原因」列
    oco_group : 同组订单互相取消（一张成交后其余撤销）
    """

    side: OrderSide
    qty: int
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    trail_pct: Optional[float] = None
    tif: str = "DAY"
    tag: str = ""
    oco_group: Optional[str] = None
    code: str = ""
    order_id: int = 0
    created_date: object = None
    created_bar: int = -1
    status: OrderStatus = OrderStatus.NEW
    filled_qty: int = 0
    avg_fill_price: float = 0.0
    fee_paid: float = 0.0
    reject_reason: Optional[str] = None
    trail_ref: Optional[float] = None   # 追踪止损参考价（历史最高/最低价）
    triggered: bool = False             # STOP/STOP_LIMIT 是否已触发
    expires_bar: Optional[int] = None   # 显式过期 bar（DAY 单在创建后的第一个撮合日结束时过期）

    # --- 便捷属性 ---
    @property
    def remaining(self) -> int:
        rem = int(self.qty) - int(self.filled_qty)
        return rem if rem > 0 else 0

    @property
    def is_buy(self) -> bool:
        return self.side == OrderSide.BUY

    @property
    def is_sell(self) -> bool:
        return self.side == OrderSide.SELL

    @property
    def active(self) -> bool:
        if not self.status.active:
            return False
        if self.qty <= 0:
            # 全仓意图单（qty == 0）在解析出具体数量前仍视为活跃
            return True
        return self.remaining > 0

    def mark_submitted(self):
        if self.status == OrderStatus.NEW:
            self.status = OrderStatus.SUBMITTED

    def mark_rejected(self, reason: str):
        self.status = OrderStatus.REJECTED
        self.reject_reason = str(reason)

    def mark_canceled(self, reason: str = ""):
        self.status = OrderStatus.CANCELED
        if reason:
            self.reject_reason = str(reason)

    def mark_expired(self, reason: str = ""):
        self.status = OrderStatus.EXPIRED
        if reason and not self.reject_reason:
            self.reject_reason = str(reason)

    def apply_fill(self, qty: int, price: float, fee: float):
        """登记一笔成交，更新均价与状态"""
        qty = int(qty)
        if qty <= 0:
            return
        prev_amount = self.avg_fill_price * self.filled_qty
        self.filled_qty += qty
        self.avg_fill_price = (prev_amount + price * qty) / self.filled_qty
        self.fee_paid += float(fee)
        self.status = OrderStatus.FILLED if self.filled_qty >= self.qty else OrderStatus.PARTIAL

    def to_row(self, date, action: str) -> dict:
        """订单快照（用于挂单/成交报表）"""
        return {
            "日期": date,
            "订单号": self.order_id,
            "操作": action,
            "类型": self.order_type.value,
            "状态": self.status.value,
            "委托数量": int(self.qty),
            "成交数量": int(self.filled_qty),
            "成交均价": round(float(self.avg_fill_price), 4) if self.filled_qty else None,
            "拒单原因": self.reject_reason or "",
            "标签": self.tag,
        }


# ---------------------------------------------------------------------------
# 成交
# ---------------------------------------------------------------------------
@dataclass
class Fill:
    """一笔成交回报"""

    date: object
    order_id: int
    side: OrderSide
    qty: int
    price: float
    amount: float
    fee: float
    reason: str = ""
    tag: str = ""
    slippage_cost: float = 0.0
    impact_cost: float = 0.0
    realized_pnl: Optional[float] = None
    order_type: str = "MARKET"
    code: str = ""

    def to_row(self) -> dict:
        return {
            "日期": self.date,
            "订单号": self.order_id,
            "操作": "买入" if self.side == OrderSide.BUY else "卖出",
            "价格": round(float(self.price), 4),
            "股数": int(self.qty),
            "金额": round(float(self.amount), 2),
            "费用": round(float(self.fee), 2),
            "盈亏": round(float(self.realized_pnl), 2) if self.realized_pnl is not None else float("nan"),
            "原因": self.reason or self.tag,
            "订单类型": self.order_type,
            "滑点成本": round(float(self.slippage_cost), 2),
            "冲击成本": round(float(self.impact_cost), 2),
        }


# ---------------------------------------------------------------------------
# 持仓账本
# ---------------------------------------------------------------------------
@dataclass
class Position:
    """单标的持仓账本。

    同时维护「总持仓 qty」与「今日买入 today_bought」，可卖量 = qty - today_bought，
    实现 A 股 T+1 的双本账。``avg_cost`` 为含买入费用的摊薄成本价。
    """

    code: str = ""
    qty: int = 0
    today_bought: int = 0
    avg_cost: float = 0.0
    market_price: float = 0.0
    realized_pnl: float = 0.0
    last_trade_date: object = None
    entry_date: object = None
    entry_price: float = 0.0

    # --- 派生量 ---
    @property
    def sellable(self) -> int:
        return max(0, int(self.qty) - int(self.today_bought))

    @property
    def market_value(self) -> float:
        return float(self.qty) * float(self.market_price)

    @property
    def cost_value(self) -> float:
        return float(self.qty) * float(self.avg_cost)

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_value

    @property
    def is_empty(self) -> bool:
        return self.qty <= 0

    # --- 记账 ---
    def on_buy(self, qty: int, price: float, fee: float, date=None):
        qty = int(qty)
        if qty <= 0:
            return
        if self.qty == 0:
            self.entry_date = date
            self.entry_price = float(price)
        elif self.entry_price <= 0:
            self.entry_price = float(price)
        total_cost = self.avg_cost * self.qty + float(price) * qty + float(fee)
        self.qty += qty
        self.today_bought += qty
        self.avg_cost = total_cost / self.qty if self.qty > 0 else 0.0
        self.last_trade_date = date

    def on_sell(self, qty: int, price: float, fee: float, date=None) -> float:
        """减仓并返回已实现盈亏 = (卖价 - 含费成本价) × 股数 - 卖出费用"""
        qty = int(qty)
        if qty <= 0 or self.qty <= 0:
            return 0.0
        qty = min(qty, self.qty)
        pnl = (float(price) - self.avg_cost) * qty - float(fee)
        self.qty -= qty
        # T+1 下可卖量本就 ≤ sellable，这里按比例泄掉锁定量（防御性）
        self.today_bought = min(self.today_bought, self.qty)
        self.realized_pnl += pnl
        self.last_trade_date = date
        if self.qty == 0:
            self.avg_cost = 0.0
            self.today_bought = 0
            self.entry_date = None
            self.entry_price = 0.0
        return pnl

    def settle(self):
        """日终结算：今日买入的部分次日变为可卖"""
        self.today_bought = 0

    def mark(self, price: float):
        if price is not None and float(price) > 0:
            self.market_price = float(price)


__all__ = [
    "OrderSide", "OrderType", "OrderStatus", "RejectReason",
    "Order", "Fill", "Position",
]
