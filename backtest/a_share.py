"""A股交易规则：涨跌停价、停牌、整手、T+1。

规则口径（2023 年后）：
- 主板（60/00）：±10%；ST/*ST：±5%
- 创业板（300/301）、科创板（688/689）：±20%
- 北交所（4/8/920 开头）：±30%
- 涨跌停价 = 前收盘价 × (1 ± 幅度)，四舍五入到分
- 涨停开盘/涨停价：买不进；跌停开盘/跌停价：卖不出
- 停牌：成交量 <= 0 或 开盘价无效 → 当日不能成交
- 整手：买入必须是 100 股整数倍；卖出可卖零股（一次性清仓）
- T+1：当日买入的股票当日不能卖出
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

MAIN_BOARD = "main"
STAR_BOARD = "star"        # 科创板
GEM_BOARD = "gem"          # 创业板
BSE_BOARD = "bse"          # 北交所


def normalize_code(code) -> str:
    """把 600519.SH / sh600519 / 600519 统一成 6 位数字代码"""
    if code is None:
        return ""
    s = str(code).strip().lower()
    for token in (".sh", ".sz", ".bj", "sh", "sz", "bj"):
        s = s.replace(token, "")
    s = "".join(ch for ch in s if ch.isdigit())
    return s.zfill(6) if s else ""


def board_of(code) -> str:
    """判断股票所属板块"""
    c = normalize_code(code)
    if c.startswith(("688", "689", "588")):
        # 科创板股票（688/689）与科创板 ETF（588）均 20%
        return STAR_BOARD
    if c.startswith(("300", "301", "302")):
        return GEM_BOARD
    if c.startswith(("4", "8", "92")) and len(c) == 6:
        # 北交所：430/83x/87x/92x 等
        if c.startswith(("43", "83", "87", "92", "82", "88", "89")):
            return BSE_BOARD
    return MAIN_BOARD


def price_limit_pct(code=None, is_st: bool = False, name: str = "") -> float:
    """返回该标的的涨跌停幅度（如 0.10 / 0.20 / 0.30 / 0.05）"""
    if is_st or ("ST" in str(name).upper() if name else False):
        # 创业板/科创板 ST 规则与主板不同，实际仍为 20%；北交所 30%
        board = board_of(code)
        if board in (STAR_BOARD, GEM_BOARD, BSE_BOARD):
            return 0.20 if board != BSE_BOARD else 0.30
        return 0.05
    board = board_of(code)
    if board == STAR_BOARD or board == GEM_BOARD:
        return 0.20
    if board == BSE_BOARD:
        return 0.30
    return 0.10


def round_price(price: float, tick: float = 0.01) -> float:
    """按 A 股最小价位（0.01 元）四舍五入"""
    if price is None:
        return 0.0
    d = Decimal(str(float(price))).quantize(Decimal(str(tick)), rounding=ROUND_HALF_UP)
    return float(d)


def limit_up_price(prev_close: float, pct: float) -> float:
    """涨停价"""
    return round_price(prev_close * (1.0 + pct))


def limit_down_price(prev_close: float, pct: float) -> float:
    """跌停价"""
    return round_price(prev_close * (1.0 - pct))


def is_suspended(open_price: float, volume: float = None) -> bool:
    """是否停牌/无成交（开盘价无效或成交量为 0）"""
    try:
        if open_price is None or not (float(open_price) > 0):
            return True
        if volume is not None and float(volume) <= 0:
            return True
    except (TypeError, ValueError):
        return True
    return False


def can_buy_at_open(open_price: float, prev_close: float, code=None,
                    is_st: bool = False, name: str = "") -> bool:
    """开盘价是否还能买入：停牌、涨停开盘都买不进"""
    if is_suspended(open_price):
        return False
    if prev_close is None or float(prev_close) <= 0:
        return True
    lu = limit_up_price(float(prev_close), price_limit_pct(code, is_st, name))
    # 开盘价到达涨停价（或更高，如数据误差）→ 按涨停买不进处理
    return float(open_price) < lu - 1e-6


def can_sell_at_open(open_price: float, prev_close: float, code=None,
                     is_st: bool = False, name: str = "") -> bool:
    """开盘价是否还能卖出：停牌、跌停开盘都卖不出"""
    if is_suspended(open_price):
        return False
    if prev_close is None or float(prev_close) <= 0:
        return True
    ld = limit_down_price(float(prev_close), price_limit_pct(code, is_st, name))
    return float(open_price) > ld + 1e-6


def lot_round_down(shares: float, lot_size: int = 100) -> int:
    """按整手向下取整"""
    if lot_size <= 0:
        return int(max(0, shares))
    return int(max(0.0, shares) // lot_size) * int(lot_size)
