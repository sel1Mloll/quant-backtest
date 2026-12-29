"""回测引擎模块

两种成交模式：
- ``fill_mode="close"``：旧版向量化模型，T 日收盘出信号、按 T 日收盘价成交（偏乐观，仅用于
  版本对比 / 老单测兼容）。
- ``fill_mode="next_open"``：A 股记账式模拟。T 日收盘出信号 → T+1 开盘价成交，逐日现金 / 持仓
  记账，支持佣金（最低 5 元）、印花税（卖出单边）、过户费（双边）、滑点、涨跌停、停牌、整手、
  T+1。设置 ``cost_model`` 或 ``a_share_rules=True`` 时自动启用该模式。
"""

import numpy as np
import pandas as pd

from .strategies import BaseStrategy
from .metrics import calculate_metrics, plot_results, summarize_trades
from .risk_manager import BasePositionSizer
from .cost_model import CostModel
from .a_share import (
    can_buy_at_open, can_sell_at_open, is_suspended, limit_up_price, limit_down_price,
    price_limit_pct, normalize_code,
)

A_SHARE_TRADING_DAYS = 243


class BacktestEngine:
    """
    量化回测引擎，接收股票数据和策略，运行回测并输出绩效指标。

    Parameters
    ----------
    data : pd.DataFrame
        行情数据，至少包含 date / open / close / volume
    strategy : BaseStrategy
        交易策略实例
    commission_rate : float, default 0.0
        旧版向量化模式的佣金费率；在 next_open 模式下若未传 cost_model 也用它作为佣金率
    slippage : float, default 0.0
        滑点比例，如 0.001 表示千一
    stop_loss : float, default 0.0
        止损比例，如 0.05 表示收盘价较成本回撤 5% 触发，次日开盘卖出；0 表示不使用
    risk_manager : BasePositionSizer, optional
        仓位管理器，控制每次开仓的资金比例
    cost_model : CostModel, optional
        A股实盘成本模型；传入后自动启用 next_open 记账模式
    a_share_rules : bool, default False
        True 时启用 A 股交易规则（涨跌停买不进卖不出、停牌不成交、整手、T+1）
    fill_mode : {"close", "next_open"}, optional
        成交模式；None 时按是否传入 cost_model / a_share_rules 自动判断
    lot_size : int, default 100
        一手股数（买入按整手取整）
    code : str, optional
        股票代码，用于判断涨跌停幅度（创业板 / 科创板 20%，北交所 30%）
    is_st : bool, default False
        是否 ST 股（主板块涨跌停 5%）
    name : str, default ""
        股票简称，含 ST 时同样按 ST 处理
    rebalance_tol : float, default 0.05
        记账模式下调仓容忍带（目标权重与当前权重差超过该值才调仓）
    """

    def __init__(self, data: pd.DataFrame, strategy: BaseStrategy,
                 commission_rate: float = 0.0, slippage: float = 0.0,
                 stop_loss: float = 0.0, risk_manager: BasePositionSizer = None,
                 cost_model: CostModel = None, a_share_rules: bool = False,
                 fill_mode: str = None, lot_size: int = 100, code: str = None,
                 is_st: bool = False, name: str = "", rebalance_tol: float = 0.05):
        self.data = data.sort_values("date").reset_index(drop=True)
        self.strategy = strategy
        self.commission_rate = commission_rate
        self.slippage = slippage
        self.stop_loss = stop_loss
        self.risk_manager = risk_manager
        self.a_share_rules = bool(a_share_rules)
        self.lot_size = int(lot_size) if lot_size else 100
        self.code = normalize_code(code) if code is not None else None
        self.is_st = bool(is_st)
        self.name = name or ""
        self.rebalance_tol = float(rebalance_tol)

        if fill_mode is None:
            fill_mode = "next_open" if (self.a_share_rules or cost_model is not None) else "close"
        if fill_mode not in ("close", "next_open"):
            raise ValueError(f"fill_mode 必须是 'close' 或 'next_open'，收到 {fill_mode!r}")
        self.fill_mode = fill_mode
        self.realistic = self.fill_mode == "next_open"

        if cost_model is None and self.realistic:
            cost_model = CostModel(
                commission_rate=commission_rate if commission_rate > 0 else 0.0003,
                slippage=slippage,
            )
        self.cost_model = cost_model

        self.signals = None
        self.positions = None          # close 模式为信号状态；next_open 模式为实际持仓状态
        self.target_state = None
        self.equity_curve = None
        self.trades = None
        self.holdings_shares = None
        self.trade_log_source = "legacy"

    # ------------------------------------------------------------------
    # 信号 → 目标持仓
    # ------------------------------------------------------------------
    def _build_positions(self):
        """根据信号构建基础持仓状态序列 (0 或 1)

        1 = 买入（转为持有），-1 = 卖出（转为空仓），0 = 保持上一状态。
        """
        state = self.signals.replace(0, np.nan).ffill().fillna(0)
        self.positions = (state > 0).astype(int)

    def _apply_stop_loss(self):
        """旧版 close 模式用的止损（次日自动买回问题已修正：止损后等新买点）"""
        if self.stop_loss <= 0 or self.positions is None:
            return

        close = self.data["close"].values
        pos = self.positions.values.copy()
        signals_arr = self.signals.values.copy()

        in_position = False
        entry_price = 0.0
        stopped = False

        for i in range(len(pos)):
            if stopped:
                if signals_arr[i] == 1:
                    stopped = False
                    in_position = True
                    entry_price = close[i]
                    pos[i] = 1
                else:
                    pos[i] = 0
                    in_position = False
                continue

            if pos[i] == 1:
                if not in_position:
                    in_position = True
                    entry_price = close[i]
                elif close[i] < entry_price * (1.0 - self.stop_loss):
                    pos[i] = 0
                    signals_arr[i] = -1
                    in_position = False
                    stopped = True
            else:
                in_position = False

        self.positions = pd.Series(pos, index=self.positions.index)
        self.signals = pd.Series(signals_arr, index=self.signals.index)

    # ------------------------------------------------------------------
    # 旧版向量化收益计算
    # ------------------------------------------------------------------
    def _risk_weight_series(self) -> pd.Series:
        """仓位管理器给出的逐日权重序列（已按 t-1 可用信息），无管理器时恒为 1"""
        if self.risk_manager is None:
            return pd.Series(1.0, index=self.data.index)
        size = self.risk_manager.get_position_size(self.data, self.signals)
        if isinstance(size, pd.Series):
            s = size.reindex(self.data.index).astype(float)
        else:
            s = pd.Series(size, index=self.data.index, dtype=float)
        return s.fillna(0.0)

    def _calculate_returns(self, initial_capital: float):
        """旧版 close 模式：按收盘价计算策略日收益"""
        daily_returns = self.data["close"].pct_change().fillna(0)
        size = self._risk_weight_series()
        absolute = bool(getattr(self.risk_manager, "is_absolute_weight", False))

        if self.risk_manager is not None:
            if absolute:
                effective_position = size.shift(1).fillna(0.0)
            else:
                in_market = self.positions.shift(1).fillna(0).astype(float)
                effective_position = in_market * size.shift(1).fillna(0.0)
        else:
            effective_position = self.positions.shift(1).fillna(0).astype(float)

        strategy_returns = daily_returns * effective_position

        position_changed = (self.positions != self.positions.shift(1).fillna(0)).astype(int)
        trade_cost = position_changed * (self.commission_rate + self.slippage)
        strategy_returns = strategy_returns - trade_cost
        self._legacy_effective = effective_position
        return strategy_returns, daily_returns

    # ------------------------------------------------------------------
    # next_open 记账式模拟
    # ------------------------------------------------------------------
    def _limit_pct(self):
        return price_limit_pct(self.code, self.is_st, self.name)

    def _run_accounting(self, initial_capital: float):
        cm = self.cost_model
        data = self.data
        n = len(data)
        dates = pd.to_datetime(data["date"])
        opens = data["open"].astype(float).values if "open" in data.columns else data["close"].astype(float).values
        closes = data["close"].astype(float).values
        volumes = data["volume"].values if "volume" in data.columns else np.full(n, np.nan)
        prev_closes = np.concatenate([[np.nan], closes[:-1]])
        signals = self.signals.values
        base_state = self.positions.values  # 信号 → 目标状态 (0/1)
        size = self._risk_weight_series().values
        absolute = bool(getattr(self.risk_manager, "is_absolute_weight", False))
        pct = self._limit_pct()

        cash = float(initial_capital)
        shares = 0
        avg_cost = 0.0           # 含费成本价
        entry_price = 0.0        # 止损参考价
        stopped = False
        stop_pending = False
        # 零成交诊断：记录想过买但没买成的原因
        skipped = {"资金不足一手": 0, "涨停买不进": 0, "停牌": 0}
        skip_price = None

        equity = np.zeros(n)
        held = np.zeros(n, dtype=int)
        shares_hist = np.zeros(n, dtype=int)
        trade_rows = []

        def _record(day_idx, action, price, qty, amount, fee, pnl, reason):
            trade_rows.append({
                "日期": dates.iloc[day_idx],
                "操作": action,
                "价格": round(float(price), 4),
                "股数": int(qty),
                "金额": round(float(amount), 2),
                "费用": round(float(fee), 2),
                "盈亏": round(float(pnl), 2) if pnl is not None else np.nan,
                "原因": reason,
            })

        def _sell(day_idx, price, qty, reason):
            nonlocal cash, shares, avg_cost, entry_price, stop_pending
            amount = qty * price
            fee = cm.sell_fee(amount)
            pnl = (price - avg_cost) * qty - fee
            cash += amount - fee
            shares -= qty
            if shares == 0:
                avg_cost = 0.0
                entry_price = 0.0
                stop_pending = False
            _record(day_idx, "卖出", price, qty, amount, fee, pnl, reason)

        def _buy(day_idx, price, qty, reason):
            nonlocal cash, shares, avg_cost, entry_price
            amount = qty * price
            fee = cm.buy_fee(amount)
            new_shares = shares + qty
            avg_cost = (avg_cost * shares + amount + fee) / new_shares if new_shares > 0 else 0.0
            cash -= amount + fee
            shares = new_shares
            entry_price = price
            _record(day_idx, "买入", price, qty, amount, fee, None, reason)

        for t in range(n):
            o = float(opens[t])
            suspended = bool(is_suspended(o, volumes[t]))
            prev_close = prev_closes[t] if np.isfinite(prev_closes[t]) else None
            lu = limit_up_price(prev_close, pct) if prev_close else None
            ld = limit_down_price(prev_close, pct) if prev_close else None

            # ---- 开盘：根据 t-1 的信号决定目标权重 ----
            if t > 0:
                if absolute:
                    w = float(size[t - 1])
                else:
                    st = base_state[t - 1]
                    w = float(st) * float(size[t - 1]) if st == 1 else 0.0
                # 止损状态：上一次收盘触发止损 → 本次开盘强制清仓；之后等新的买入信号才解除
                if stopped and not stop_pending:
                    if signals[t - 1] == 1:
                        stopped = False
                    else:
                        w = 0.0
                if stop_pending:
                    w = 0.0
            else:
                w = 0.0
            w = max(0.0, min(1.0, w))

            if suspended:
                if w > 1e-9 and shares == 0:
                    skipped["停牌"] += 1
            if not suspended:
                if w <= 1e-9:
                    # 清仓
                    if shares > 0:
                        allowed = True
                        if self.a_share_rules and ld is not None:
                            allowed = can_sell_at_open(o, prev_close, self.code, self.is_st, self.name)
                        if allowed:
                            price = cm.sell_price(o)
                            if self.a_share_rules and ld is not None:
                                price = max(price, ld)
                            reason = "止损" if stop_pending else "信号卖出"
                            _sell(t, price, shares, reason)
                else:
                    equity_open = cash + shares * o
                    target_value = w * equity_open
                    cur_value = shares * o
                    diff_value = target_value - cur_value
                    big_diff = abs(diff_value) > self.rebalance_tol * max(equity_open, 1e-9)

                    if shares == 0 or (big_diff and diff_value > 0):
                        allowed = True
                        if self.a_share_rules:
                            allowed = can_buy_at_open(o, prev_close, self.code, self.is_st, self.name)
                        if not allowed:
                            skipped["涨停买不进"] += 1
                        if allowed:
                            price = cm.buy_price(o)
                            if self.a_share_rules and lu is not None:
                                price = min(price, lu)
                            if shares == 0:
                                budget = min(cash, target_value)
                                reason = "信号买入"
                            else:
                                budget = min(cash, diff_value)
                                reason = "加仓"
                            qty = cm.max_affordable_shares(budget, price, self.lot_size)
                            if qty > 0:
                                _buy(t, price, qty, reason)
                            else:
                                skipped["资金不足一手"] += 1
                                if skip_price is None:
                                    skip_price = price
                    elif shares > 0 and big_diff and diff_value < 0:
                        # 权重下降：部分减仓（按整手卖，零股只在清仓时卖）
                        allowed = True
                        if self.a_share_rules and ld is not None:
                            allowed = can_sell_at_open(o, prev_close, self.code, self.is_st, self.name)
                        if allowed:
                            price = cm.sell_price(o)
                            if self.a_share_rules and ld is not None:
                                price = max(price, ld)
                            qty = int(min(shares, (-diff_value) / max(price, 1e-9)) // self.lot_size * self.lot_size)
                            if qty > 0:
                                _sell(t, price, qty, "减仓")

            # ---- 收盘：市值与止损检查 ----
            equity[t] = cash + shares * closes[t]
            held[t] = 1 if shares > 0 else 0
            shares_hist[t] = shares

            if shares > 0 and self.stop_loss > 0 and entry_price > 0:
                if closes[t] < entry_price * (1.0 - self.stop_loss):
                    stop_pending = True
                    stopped = True

        equity_s = pd.Series(equity, index=dates)
        daily_returns = pd.Series(closes, index=dates).pct_change().fillna(0)
        benchmark = (1 + daily_returns).cumprod() * initial_capital

        self.equity_curve = equity_s
        self.target_state = pd.Series(base_state, index=self.data.index)
        self.positions = pd.Series(held, index=self.data.index)
        self.holdings_shares = pd.Series(shares_hist, index=self.data.index)
        self.trades = pd.DataFrame(trade_rows)
        self._held = held
        self._daily_returns = daily_returns
        self._benchmark = benchmark
        self._last_closes = closes
        self.skipped = skipped
        self.skip_price = skip_price
        self.trade_log_source = "accounting"
        return equity_s, benchmark

    # ------------------------------------------------------------------
    # 对外入口
    # ------------------------------------------------------------------
    def run(self, initial_capital: float = 100000.0):
        """运行回测，返回绩效指标和基准净值"""
        self.signals = self.strategy.generate_signals(self.data)
        self._build_positions()

        if self.realistic:
            equity, benchmark = self._run_accounting(initial_capital)
            held_prev = pd.Series(
                np.concatenate([[0], self._held[:-1]]), index=equity.index
            )
            metrics = calculate_metrics(
                equity,
                positions=held_prev,
                periods_per_year=A_SHARE_TRADING_DAYS,
            )
            metrics["初始资金"] = f"{initial_capital:.2f}"
            metrics["最终资金"] = f"{equity.iloc[-1]:.2f}"
            metrics["成交模式"] = "T日信号 → T+1开盘成交"

            trades = self.trades
            if trades is not None and len(trades) > 0:
                total_fee = float(trades["费用"].sum())
                metrics["总交易费用"] = f"{total_fee:.2f}"
                metrics["交易成本占比"] = f"{total_fee / initial_capital:.4%}"
                metrics["成交笔数"] = int(len(trades))
            else:
                metrics["总交易费用"] = "0.00"
                metrics["交易成本占比"] = "0.0000%"
                metrics["成交笔数"] = 0
            metrics.update(summarize_trades(trades))
            # 诊断：一次都没成交时，把原因写清楚，避免用户看到"收益 0.00%"不知道为什么
            if trades is None or len(trades) == 0:
                parts = []
                skipped = getattr(self, "skipped", {}) or {}
                skip_price = getattr(self, "skip_price", None)
                if skipped.get("资金不足一手"):
                    if skip_price is not None:
                        need = float(skip_price) * self.lot_size
                        parts.append(
                            f"资金不足一手（股价约 {float(skip_price):.2f} 元，一手 {self.lot_size} 股需约 "
                            f"{need:,.0f} 元，初始资金 {float(initial_capital):,.0f} 元）"
                        )
                    else:
                        parts.append("资金不足一手")
                if skipped.get("涨停买不进"):
                    parts.append(f"涨停开盘买不进 {skipped['涨停买不进']} 次")
                if skipped.get("停牌"):
                    parts.append(f"停牌跳过 {skipped['停牌']} 次")
                if parts:
                    metrics["未成交提示"] = "未成交原因：" + "；".join(parts)
        else:
            self._apply_stop_loss()
            strategy_returns, daily_returns = self._calculate_returns(initial_capital)
            self.equity_curve = (1 + strategy_returns).cumprod() * initial_capital
            self.equity_curve.index = self.data["date"]
            benchmark = (1 + daily_returns).cumprod() * initial_capital
            benchmark.index = self.data["date"]
            self._benchmark = benchmark
            self.trades = None

            held_prev = pd.Series(self._legacy_effective.values, index=self.equity_curve.index)
            metrics = calculate_metrics(self.equity_curve, positions=held_prev)
            metrics["初始资金"] = f"{initial_capital:.2f}"
            metrics["最终资金"] = f"{self.equity_curve.iloc[-1]:.2f}"

            total_cost_pct = strategy_returns.sum() - (daily_returns * self.positions.shift(1).fillna(0)).sum()
            if abs(total_cost_pct) > 1e-8:
                metrics["交易成本占比"] = f"{abs(total_cost_pct):.4%}"

        return metrics, benchmark

    def get_trade_log(self):
        """生成交易记录。

        - 记账模式：返回逐笔成交明细（日期 / 操作 / 价格 / 股数 / 金额 / 费用 / 盈亏 / 原因）
        - 旧版模式：返回日期 / 操作 / 价格
        """
        if self.trade_log_source == "accounting" and self.trades is not None:
            return self.trades.copy()
        if self.signals is None:
            return pd.DataFrame()
        trades = []
        for i in range(len(self.signals)):
            if self.signals.iloc[i] != 0:
                action = "买入" if self.signals.iloc[i] == 1 else "卖出"
                trade = {"日期": self.data.iloc[i]["date"], "操作": action, "价格": self.data.iloc[i]["close"]}
                trades.append(trade)
        return pd.DataFrame(trades)

    def plot_result(self, benchmark_curve=None, save_path=None, strategy_params=None):
        """绘制回测结果图表"""
        if benchmark_curve is None:
            benchmark_curve = getattr(self, "_benchmark", None)
        cost_note = None
        if self.realistic and self.trades is not None and len(self.trades) > 0:
            total_fee = float(self.trades["费用"].sum())
            cost_note = (
                f"说明：T日信号→次日开盘成交，已扣佣金(最低5元)/印花税(卖0.05%)/过户费/滑点，"
                f"总费用 {total_fee:.2f} 元。"
            )
        plot_results(
            equity_curve=self.equity_curve,
            benchmark=benchmark_curve,
            strategy_name=self.strategy.name,
            save_path=save_path,
            trades=self.get_trade_log(),
            strategy_params=strategy_params,
            positions=self.positions,
            cost_note=cost_note,
        )
