"""撮合器：把一张委托在一根 K 线上撮合成交。

对标成熟引擎的撮合口径：

- **成交时点**（backtrader / zipline / Qlib 口径）：策略在 T 日收盘后产生的订单，
  最早在 T+1 日开盘撮合，杜绝「信号 bar 收盘价成交」的同 bar 前视。``deal_price``
  支持 ``"open"``（次日开盘，默认）与 ``"close"``（仅供对比，属于偏乐观口径）。
- **涨跌停**（RQAlpha / Qlib 口径）：涨停开盘买不进、跌停开盘卖不出；一字板
  （low >= 涨停价）绝对买不进，若盘中开板（low < 涨停价）则按涨停价成交但须排队；
  限价单报价超出涨跌停区间按废单处理。
- **成交量限制**（RQAlpha 默认 25%、Qlib ``volume_threshold``、zipline 2.5%）：
  单根 K 线最多吃掉成交量的一定比例，超出部分部分成交或拒单，避免回测把
  「想买多少买多少」当事实。强流动性限制类策略的容量问题就靠它暴露。
- **市场冲击**（Qlib ``impact_cost``、Almgren 平方根模型）：
  ``impact = coeff * sqrt(成交股数 / 当根成交量)``，按比例恶化成交价。
- **K 线内路径**（backtesting.py / vectorbt 的悲观口径）：同一根 K 线同时触发
  止损和止盈时，优先认定止损先成交（由 Broker 的撮合顺序保证：STOP / TRAILING_STOP
  先于 LIMIT 处理）。
- **T+1**（RQAlpha ``market_tplus``）：卖单只能动用 Position.sellable。

撮合器本身不记账，只做纯判定并返回 ``MatchResult``，便于单元测试。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .a_share import (
    is_suspended, limit_up_price, limit_down_price, price_limit_pct,
    round_price, normalize_code, lot_round_down,
)
from .cost_model import CostModel
from .orders import (
    Order, OrderSide, OrderType, OrderStatus, RejectReason, Position,
)


# ---------------------------------------------------------------------------
# 行情快照
# ---------------------------------------------------------------------------
@dataclass
class BarContext:
    """一根 K 线的撮合所需上下文（已含交易所口径的涨跌停价）"""

    date: object
    open: float
    high: float
    low: float
    close: float
    volume: float = float("nan")
    prev_close: Optional[float] = None
    code: str = ""
    is_st: bool = False
    name: str = ""
    suspended: bool = False
    limit_up: Optional[float] = None
    limit_down: Optional[float] = None

    @classmethod
    def from_row(cls, row, date=None, prev_close: Optional[float] = None,
                 code: str = "", is_st: bool = False, name: str = "",
                 enable_price_limit: bool = True) -> "BarContext":
        def _get(key, default=None):
            val = row.get(key, default) if hasattr(row, "get") else getattr(row, key, default)
            return val

        def _f(val, default=float("nan")):
            try:
                if val is None:
                    return default
                v = float(val)
                return v
            except (TypeError, ValueError):
                return default

        o = _f(_get("open"), default=float("nan"))
        c = _f(_get("close"), default=float("nan"))
        h = _f(_get("high"), default=float("nan"))
        lo = _f(_get("low"), default=float("nan"))
        v = _f(_get("volume"), default=float("nan"))
        d = date if date is not None else _get("date")

        if not math.isfinite(o) or o <= 0:
            # 开盘价缺失的 bar 视为停牌（不参与撮合）
            h = h if math.isfinite(h) else o
            lo = lo if math.isfinite(lo) else o
            return cls(date=d, open=o, high=h, low=lo, close=c, volume=v,
                       prev_close=prev_close, code=code, is_st=is_st, name=name,
                       suspended=True)

        if not math.isfinite(h) or h <= 0:
            h = max(o, c) if math.isfinite(c) else o
        if not math.isfinite(lo) or lo <= 0:
            lo = min(o, c) if math.isfinite(c) else o
        if not math.isfinite(c) or c <= 0:
            c = o

        lu = ld = None
        if enable_price_limit and prev_close is not None and float(prev_close) > 0:
            pct = price_limit_pct(code, is_st, name)
            lu = limit_up_price(float(prev_close), pct)
            ld = limit_down_price(float(prev_close), pct)

        return cls(
            date=d, open=o, high=max(h, o), low=min(lo, o), close=c, volume=v,
            prev_close=float(prev_close) if prev_close is not None else None,
            code=code, is_st=is_st, name=name,
            suspended=bool(is_suspended(o, v if math.isfinite(v) else None)),
            limit_up=lu, limit_down=ld,
        )


# ---------------------------------------------------------------------------
# 撮合配置
# ---------------------------------------------------------------------------
@dataclass
class MatchConfig:
    """撮合假设。默认值对齐 RQAlpha / Qlib 的常用口径。"""

    deal_price: str = "open"             # 市价单基准价：open（次日开盘）/ close（仅对比用）
    volume_limit_ratio: float = 0.25     # 单根 K 线最多吃掉成交量的比例；<=0 表示不限制
    impact_coeff: float = 0.0            # 平方根冲击成本系数：impact = coeff * sqrt(qty / volume)；经验值 0.01~0.05
    allow_partial: bool = True           # 成交量 / 资金不足时是否允许部分成交
    lot_size: int = 100
    enable_volume_limit: bool = True
    enable_price_limit: bool = True      # 涨跌停、一字板
    enable_t_plus_one: bool = True
    price_tick: float = 0.01

    def normalized(self) -> "MatchConfig":
        cfg = MatchConfig(**self.__dict__)
        if cfg.deal_price not in ("open", "close"):
            raise ValueError(f"deal_price 必须是 'open' 或 'close'，收到 {cfg.deal_price!r}")
        if not cfg.allow_partial:
            cfg.allow_partial = False
        return cfg


# ---------------------------------------------------------------------------
# 撮合结果
# ---------------------------------------------------------------------------
@dataclass
class MatchResult:
    filled_qty: int = 0
    price: float = 0.0
    fee: float = 0.0
    reject_reason: Optional[str] = None   # 没成交的原因（统计用），不一定代表订单被废
    fatal: bool = False                   # True 表示订单直接作废（REJECTED），False 表示挂单或部分成交
    expired: bool = False                 # True 表示 DAY 单到期作废
    reason: str = ""                      # 成交原因 / 标签
    slippage_cost: float = 0.0
    impact_cost: float = 0.0
    pending: bool = False                 # 订单继续挂单等待（价格未触及 / GTC 等）

    @property
    def filled(self) -> bool:
        return self.filled_qty > 0


# ---------------------------------------------------------------------------
# 撮合器
# ---------------------------------------------------------------------------
class MatchingEngine:
    """单根 K 线上的订单撮合器"""

    def __init__(self, cost_model: Optional[CostModel] = None,
                 config: Optional[MatchConfig] = None,
                 code: str = "", is_st: bool = False, name: str = ""):
        self.cost_model = cost_model or CostModel()
        self.config = (config or MatchConfig()).normalized()
        self.code = normalize_code(code) if code else ""
        self.is_st = bool(is_st)
        self.name = name or ""

    # ------------------------------------------------------------------
    # 价格与成本
    # ------------------------------------------------------------------
    def _impact_ratio(self, qty: int, bar: BarContext) -> float:
        c = self.config
        if c.impact_coeff <= 0 or qty <= 0:
            return 0.0
        vol = bar.volume if bar.volume is not None else float("nan")
        if not math.isfinite(vol) or vol <= 0:
            return 0.0
        return float(c.impact_coeff) * math.sqrt(float(qty) / float(vol))

    def _apply_costs(self, raw_price: float, qty: int, side: OrderSide,
                     bar: BarContext) -> tuple:
        """把滑点与冲击成本加到原始成交价上，返回 (成交价, 滑点成本, 冲击成本)。

        成交价按 A 股最小变动价位四舍五入，并夹在当日涨跌停价之间（不得超价成交）。
        """
        cm = self.cost_model
        c = self.config
        slip = float(cm.slippage)
        impact = self._impact_ratio(qty, bar)
        total = slip + impact

        if side == OrderSide.BUY:
            px = float(raw_price) * (1.0 + total)
        else:
            px = float(raw_price) * (1.0 - total)

        if c.enable_price_limit:
            if bar.limit_up is not None:
                px = min(px, float(bar.limit_up))
            if bar.limit_down is not None:
                px = max(px, float(bar.limit_down))
        px = round_price(max(px, 0.0), c.price_tick)

        slip_cost = abs(px - float(raw_price)) * qty * (slip / total) if total > 0 else 0.0
        impact_cost = abs(px - float(raw_price)) * qty * (impact / total) if total > 0 else 0.0
        return px, slip_cost, impact_cost

    # ------------------------------------------------------------------
    # 触发与成交价
    # ------------------------------------------------------------------
    def _limit_price_band_ok(self, order: Order, bar: BarContext) -> bool:
        """限价单报价是否落在当日涨跌停区间内（超区间为废单）"""
        if not self.config.enable_price_limit or order.limit_price is None:
            return True
        lp = float(order.limit_price)
        if bar.limit_up is not None and lp > float(bar.limit_up) + 1e-6:
            return False
        if bar.limit_down is not None and lp < float(bar.limit_down) - 1e-6:
            return False
        return True

    def _effective_limit(self, order: Order, bar: BarContext) -> float:
        """GTC 条件单的有效限价：报价超出当日涨跌停区间时按区间边界撮合。

        A 股没有真正的 GTC 委托；引擎把 GTC 当作「券商条件单」。条件单的止盈价
        是按买入价固定算的，后续某日涨停价可能低于该价格——若按普通委托废单，
        止盈保护就断了。因此 GTC 单把有效限价夹到当日涨跌停价：涨停日即按涨停
        价成交（涨停完全可以卖出）。
        """
        lp = float(order.limit_price)
        if self.config.enable_price_limit:
            if bar.limit_up is not None:
                lp = min(lp, float(bar.limit_up))
            if bar.limit_down is not None:
                lp = max(lp, float(bar.limit_down))
        return lp

    def _determine_raw_price(self, order: Order, bar: BarContext):
        """判断订单在本 bar 是否成交，成交则返回原始成交价（未加滑点/冲击），
        否则返回 None 表示继续挂单。

        同时更新 STOP / STOP_LIMIT / TRAILING_STOP 的触发与追踪状态。
        """
        o, h, l, c = bar.open, bar.high, bar.low, bar.close
        buy = order.is_buy
        otype = order.order_type

        if otype == OrderType.MARKET:
            return o if self.config.deal_price == "open" else c

        if otype == OrderType.LIMIT:
            lp = self._effective_limit(order, bar)
            if buy:
                if o <= lp:
                    return o
                if l <= lp:
                    return lp
            else:
                if o >= lp:
                    return o
                if h >= lp:
                    return lp
            return None

        if otype == OrderType.STOP:
            sp = float(order.stop_price)
            if buy:
                if h >= sp:
                    return max(o, sp)
            else:
                if l <= sp:
                    return min(o, sp)
            return None

        if otype == OrderType.STOP_LIMIT:
            if not order.triggered:
                sp = float(order.stop_price)
                hit = (h >= sp) if buy else (l <= sp)
                if not hit:
                    return None
                order.triggered = True
            # 触发后按限价单规则撮合
            lp = self._effective_limit(order, bar)
            if buy:
                if o <= lp:
                    return o
                if l <= lp:
                    return lp
            else:
                if o >= lp:
                    return o
                if h >= lp:
                    return lp
            return None

        if otype == OrderType.TRAILING_STOP:
            tp = float(order.trail_pct or 0.0)
            if buy:
                ref = order.trail_ref if order.trail_ref is not None else l
                ref = min(ref, l)
                order.trail_ref = ref
                stop = ref * (1.0 + tp)
                if h >= stop:
                    return max(o, stop)
                return None
            else:
                ref = order.trail_ref if order.trail_ref is not None else h
                ref = max(ref, h)
                order.trail_ref = ref
                stop = ref * (1.0 - tp)
                if l <= stop:
                    return min(o, stop)
                return None

        return None

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def match(self, order: Order, bar: BarContext, position: Optional[Position],
              cash: float) -> MatchResult:
        c = self.config
        is_day = order.tif.upper() == "DAY"
        res = MatchResult(reason=order.tag)

        # 1) 停牌：当日不能成交
        if bar.suspended:
            res.reject_reason = RejectReason.SUSPENDED.value
            res.pending = not is_day
            res.expired = is_day
            return res

        # 2) 涨跌停开盘：涨停开盘买不进（除非盘中开板）、跌停开盘卖不出（除非盘中开板）
        wants_buy = order.is_buy
        if c.enable_price_limit:
            if wants_buy and bar.limit_up is not None and bar.open >= float(bar.limit_up) - 1e-6:
                if not (bar.low < float(bar.limit_up) - 1e-6):
                    res.reject_reason = RejectReason.LIMIT_UP.value
                    res.fatal = True
                    return res
            if (not wants_buy) and bar.limit_down is not None and bar.open <= float(bar.limit_down) + 1e-6:
                if not (bar.high > float(bar.limit_down) + 1e-6):
                    res.reject_reason = RejectReason.LIMIT_DOWN.value
                    res.fatal = True
                    return res

        # 3) 限价单报价越界：DAY 单按废单处理；GTC 条件单夹到当日涨跌停区间撮合
        if order.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT) and order.limit_price is not None:
            if not self._limit_price_band_ok(order, bar) and order.tif.upper() == "DAY":
                res.reject_reason = RejectReason.PRICE_OUT_OF_BAND.value
                res.fatal = True
                return res
        if order.order_type == OrderType.LIMIT and order.limit_price is None:
            res.reject_reason = RejectReason.INVALID_PRICE.value
            res.fatal = True
            return res

        # 4) 价格触发
        raw_price = self._determine_raw_price(order, bar)
        if raw_price is None or raw_price <= 0:
            # 没触及：挂单等待；对于带触发价的订单不是拒单
            res.pending = not is_day
            res.expired = is_day
            if is_day and order.order_type in (OrderType.MARKET, OrderType.LIMIT):
                res.reject_reason = None
            return res

        qty = order.remaining
        if qty <= 0:
            res.pending = False
            return res

        # 5) 卖出：受可卖持仓约束（T+1）
        if not wants_buy:
            sellable = position.sellable if position is not None else 0
            if c.enable_t_plus_one:
                if sellable <= 0:
                    reason = (RejectReason.T1_LOCKED.value if (position is not None and position.qty > 0)
                              else RejectReason.INSUFFICIENT_SHARES.value)
                    res.reject_reason = reason
                    res.fatal = True
                    return res
            else:
                sellable = position.qty if position is not None else 0
                if sellable <= 0:
                    res.reject_reason = RejectReason.INSUFFICIENT_SHARES.value
                    res.fatal = True
                    return res
            if qty > sellable:
                # 清仓卖出允许零股（整手买入后剩余零股只在清仓时能卖）
                qty = sellable
            elif qty < sellable and qty % c.lot_size != 0:
                qty = lot_round_down(qty, c.lot_size)
                if qty <= 0:
                    res.reject_reason = RejectReason.LOT_TOO_SMALL.value
                    res.fatal = True
                    return res
        else:
            # 买入必须是整手
            if qty % c.lot_size != 0:
                qty = lot_round_down(qty, c.lot_size)
                if qty <= 0:
                    res.reject_reason = RejectReason.LOT_TOO_SMALL.value
                    res.fatal = True
                    return res

        # 6) 成交量限制（参与率上限）
        vol_limited = False
        if c.enable_volume_limit and c.volume_limit_ratio > 0:
            vol = bar.volume if bar.volume is not None else float("nan")
            if math.isfinite(vol) and vol > 0:
                cap = int(float(vol) * float(c.volume_limit_ratio) // c.lot_size) * c.lot_size
                if cap <= 0:
                    res.reject_reason = RejectReason.VOLUME_LIMIT.value
                    res.fatal = True
                    return res
                if qty > cap:
                    if not c.allow_partial:
                        res.reject_reason = RejectReason.VOLUME_LIMIT.value
                        res.fatal = True
                        return res
                    qty = cap
                    vol_limited = True

        # 7) 买方资金约束：按「不含冲击成本的估算价」计算最多能买的整手数
        #    （含冲击成本的精确校验放在第 8 步成交价算出之后）
        if wants_buy:
            est_px = round_price(raw_price * (1.0 + float(self.cost_model.slippage)), c.price_tick)
            affordable = self.cost_model.max_affordable_shares(cash, est_px, c.lot_size) \
                if est_px > 0 else 0
            if affordable <= 0:
                res.reject_reason = RejectReason.INSUFFICIENT_CASH.value
                res.fatal = True
                return res
            if qty > affordable:
                if not c.allow_partial:
                    res.reject_reason = RejectReason.INSUFFICIENT_CASH.value
                    res.fatal = True
                    return res
                qty = affordable

        # 8) 计算最终成交价与费用，并做现金兜底校验（最低 5 元佣金可能让最后一手超支）
        px, slip_cost, impact_cost = self._apply_costs(raw_price, qty, order.side, bar)
        amount = px * qty
        fee = self.cost_model.buy_fee(amount) if wants_buy else self.cost_model.sell_fee(amount)

        if wants_buy:
            guard = 0
            while qty > 0 and amount + fee > cash + 1e-6 and guard < 10:
                qty -= c.lot_size
                guard += 1
                if qty <= 0:
                    break
                px, slip_cost, impact_cost = self._apply_costs(raw_price, qty, order.side, bar)
                amount = px * qty
                fee = self.cost_model.buy_fee(amount)
            if qty <= 0:
                res.reject_reason = RejectReason.INSUFFICIENT_CASH.value
                res.fatal = True
                return res

        res.filled_qty = int(qty)
        res.price = float(px)
        res.fee = float(fee)
        res.slippage_cost = float(slip_cost)
        res.impact_cost = float(impact_cost)
        if vol_limited or qty < order.remaining:
            res.pending = (not is_day) and (qty < order.remaining)
            res.expired = is_day and (qty < order.remaining)
            res.reject_reason = RejectReason.VOLUME_LIMIT.value if vol_limited else RejectReason.INSUFFICIENT_CASH.value
        return res


__all__ = ["BarContext", "MatchConfig", "MatchResult", "MatchingEngine"]
