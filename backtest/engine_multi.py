"""多标的组合回测引擎（A股 ETF / 股票通用）

- T 日收盘生成目标权重 → T+1 开盘调仓（先卖后买）
- 逐日现金 / 持仓记账，佣金（最低 5 元）、印花税、过户费、滑点
- A股规则：涨跌停买不进卖不出、停牌不成交、整手、T+1（同标的当日不买卖双向）
- 权重函数只需读取「已发生的收盘价」，引擎在 t 日只传 ``[:t]``（截至 t-1 日收盘）

用法::

    from backtest.engine_multi import MultiAssetBacktestEngine
    from backtest.etf_strategies import VolManagedCoreWeights
    from backtest.cost_model import CostModel

    eng = MultiAssetBacktestEngine(
        {"510300": df300, "510500": df500, ...},
        VolManagedCoreWeights(),
        cost_model=CostModel(),
        rebalance_every=5,
    )
    metrics, benchmark = eng.run(100000)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cost_model import CostModel
from .a_share import (
    can_buy_at_open, can_sell_at_open, is_suspended, limit_up_price, limit_down_price,
    price_limit_pct, lot_round_down,
)
from .metrics import calculate_metrics, summarize_trades

A_SHARE_TRADING_DAYS = 243


class MultiAssetBacktestEngine:
    """多标的组合记账引擎

    Parameters
    ----------
    data : dict[str, pd.DataFrame]
        代码 -> 日线 DataFrame（含 date / open / close，可选 volume）
    weight_fn : callable 或带 target_weights(history, t, prev_weights) 的对象
        输入 history: {代码: close 数组（长度 t，截至 t-1 日收盘）}, t: 最后一个已知下标 t-1，
        返回 {代码: 目标权重}（剩余为现金，权重和 <= 1）。
    cost_model : CostModel, optional
        默认 CostModel()（万三佣金最低 5 元 + 印花税 0.05% + 过户费 + 无滑点）
    a_share_rules : bool
        是否启用涨跌停 / 停牌 / 整手 / T+1
    initial_capital : float
    lot_size : int
        一手股数，默认 100
    rebalance_every : int
        每隔几个交易日重新计算一次目标权重（1=每天，5=每周，21≈每月）
    rebalance_tol : float
        调仓容忍带：目标与当前权重差不超过该值不动手
    limit_pct_map : dict, optional
        个股/ETF 涨跌停幅度覆盖（如创业板 ETF 159915 为 0.20）
    """

    def __init__(self, data: dict, weight_fn, *, cost_model: CostModel = None,
                 a_share_rules: bool = True, initial_capital: float = 100000.0,
                 lot_size: int = 100, rebalance_every: int = 1,
                 rebalance_tol: float = 0.02, limit_pct_map: dict = None,
                 is_st_map: dict = None):
        if not data:
            raise ValueError("data 不能为空")
        self.raw_data = data
        self.weight_fn = weight_fn
        self.cost_model = cost_model or CostModel()
        self.a_share_rules = bool(a_share_rules)
        self.initial_capital = float(initial_capital)
        self.lot_size = int(lot_size)
        self.rebalance_every = max(1, int(rebalance_every))
        self.rebalance_tol = float(rebalance_tol)
        self.limit_pct_map = dict(limit_pct_map or {})
        self.is_st_map = dict(is_st_map or {})
        self.symbols = list(data.keys())

        # 统一日期轴
        all_dates = sorted(set().union(*[set(pd.to_datetime(df["date"])) for df in data.values()]))
        self.dates = pd.DatetimeIndex(all_dates)
        n = len(self.dates)
        self.n = n
        self.open_vals, self.close_vals, self.volume_vals = {}, {}, {}
        for sym, df in data.items():
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"])
            d = d.sort_values("date").drop_duplicates("date").set_index("date")
            op = d["open"].reindex(self.dates).astype(float)
            cl = d["close"].reindex(self.dates).astype(float).ffill()
            vo = (d["volume"].reindex(self.dates).astype(float).fillna(0.0)
                  if "volume" in d.columns else pd.Series(np.nan, index=self.dates))
            self.open_vals[sym] = op.values
            self.close_vals[sym] = cl.values
            self.volume_vals[sym] = vo.values
        self._prev_close = {
            s: np.concatenate([[np.nan], np.asarray(self.close_vals[s], dtype=float)[:-1]])
            for s in self.symbols
        }

        self.equity_curve = None
        self.trades = None
        self.weights_history = None
        self.positions_count = None

    # ------------------------------------------------------------------
    def _limit_pct(self, sym: str) -> float:
        if sym in self.limit_pct_map:
            return float(self.limit_pct_map[sym])
        return price_limit_pct(sym, bool(self.is_st_map.get(sym, False)))

    def _call_weights(self, hist: dict, t_last: int, prev_weights: dict) -> dict:
        fn = self.weight_fn
        if hasattr(fn, "target_weights"):
            tw = fn.target_weights(hist, t_last, prev_weights)
        else:
            tw = fn(hist, t_last)
        if not tw:
            return {}
        clean = {}
        for sym, v in tw.items():
            if sym in self.open_vals and np.isfinite(v) and v > 1e-9:
                clean[sym] = float(v)
        total = sum(clean.values())
        if total > 1.0 + 1e-9:
            clean = {k: v / total for k, v in clean.items()}
        return clean

    # ------------------------------------------------------------------
    def run(self, initial_capital: float = None):
        cap = float(initial_capital if initial_capital is not None else self.initial_capital)
        cm = self.cost_model
        n = self.n
        cash = cap
        shares = {s: 0 for s in self.symbols}
        avg_cost = {s: 0.0 for s in self.symbols}
        target_w = {}
        rebalance_days = []
        trades = []
        equity = np.zeros(n)
        n_held = np.zeros(n, dtype=int)
        weights_rows = []

        def record(day_idx, sym, action, price, qty, amount, fee, pnl, reason):
            trades.append({
                "日期": self.dates[day_idx], "代码": sym, "操作": action,
                "价格": round(float(price), 4), "股数": int(qty),
                "金额": round(float(amount), 2), "费用": round(float(fee), 2),
                "盈亏": round(float(pnl), 2) if pnl is not None else np.nan,
                "原因": reason,
            })

        for t in range(n):
            # ---- 计算目标权重（仅使用截至 t-1 收盘的数据）----
            if t > 0 and (t - 1) % self.rebalance_every == 0:
                hist = {s: self.close_vals[s][:t] for s in self.symbols}
                try:
                    tw = self._call_weights(hist, t - 1, dict(target_w))
                except Exception:
                    tw = None
                if tw is not None:
                    target_w = tw
                    rebalance_days.append(t)

                    # 开盘价格与估值基准价
                    o = {}
                    val_price = {}
                    for s in self.symbols:
                        op = float(self.open_vals[s][t])
                        o[s] = op if (np.isfinite(op) and op > 0) else np.nan
                        pc = float(self._prev_close[s][t])
                        val_price[s] = o[s] if np.isfinite(o[s]) else (pc if np.isfinite(pc) else 0.0)

                    equity_open = cash + sum(shares[s] * val_price[s] for s in self.symbols)

                    # ---- 先卖 ----
                    for s in self.symbols:
                        if shares[s] <= 0:
                            continue
                        op = o[s]
                        if not np.isfinite(op):
                            continue  # 停牌卖不出
                        prev_close = float(self._prev_close[s][t])
                        if self.a_share_rules:
                            if is_suspended(op, self.volume_vals[s][t] if np.isfinite(self.volume_vals[s][t]) else None):
                                continue
                            if not can_sell_at_open(op, prev_close, s, bool(self.is_st_map.get(s, False))):
                                continue
                            ld = limit_down_price(prev_close, self._limit_pct(s)) if np.isfinite(prev_close) and prev_close > 0 else None
                        else:
                            ld = None
                        w_t = target_w.get(s, 0.0)
                        cur_val = shares[s] * op
                        desired = w_t * equity_open
                        excess = cur_val - desired
                        if excess <= self.rebalance_tol * max(equity_open, 1e-9):
                            continue
                        price = cm.sell_price(op)
                        if ld is not None:
                            price = max(price, ld)
                        if w_t <= 1e-9:
                            qty = shares[s]          # 清仓可包含零股
                            reason = "清仓"
                        else:
                            qty = lot_round_down(excess / max(price, 1e-9), self.lot_size)
                            qty = min(qty, shares[s])
                            reason = "调仓减"
                        if qty <= 0:
                            continue
                        amount = qty * price
                        fee = cm.sell_fee(amount)
                        pnl = (price - avg_cost[s]) * qty - fee
                        cash += amount - fee
                        shares[s] -= qty
                        if shares[s] == 0:
                            avg_cost[s] = 0.0
                        record(t, s, "卖出", price, qty, amount, fee, pnl, reason)

                    # ---- 后买 ----
                    equity_open = cash + sum(shares[s] * val_price[s] for s in self.symbols)
                    for s, w_t in target_w.items():
                        if w_t <= 1e-9:
                            continue
                        op = o.get(s, np.nan)
                        if not np.isfinite(op):
                            continue
                        prev_close = float(self._prev_close[s][t])
                        if self.a_share_rules:
                            if is_suspended(op, self.volume_vals[s][t] if np.isfinite(self.volume_vals[s][t]) else None):
                                continue
                            if not can_buy_at_open(op, prev_close, s, bool(self.is_st_map.get(s, False))):
                                continue
                            lu = limit_up_price(prev_close, self._limit_pct(s)) if np.isfinite(prev_close) and prev_close > 0 else None
                        else:
                            lu = None
                        cur_val = shares[s] * op
                        desired = w_t * equity_open
                        diff = desired - cur_val
                        if diff <= self.rebalance_tol * max(equity_open, 1e-9):
                            continue
                        price = cm.buy_price(op)
                        if lu is not None:
                            price = min(price, lu)
                        budget = min(cash, diff)
                        qty = cm.max_affordable_shares(budget, price, self.lot_size)
                        if qty <= 0:
                            continue
                        amount = qty * price
                        fee = cm.buy_fee(amount)
                        new_shares = shares[s] + qty
                        avg_cost[s] = (avg_cost[s] * shares[s] + amount + fee) / new_shares
                        cash -= amount + fee
                        shares[s] = new_shares
                        record(t, s, "买入", price, qty, amount, fee, None,
                               "建仓" if avg_cost[s] > 0 and cur_val == 0 else "调仓加")

                    weights_rows.append({"日期": self.dates[t], **{s: target_w.get(s, 0.0) for s in self.symbols}})

            # ---- 收盘市值 ----
            val = cash
            held = 0
            for s in self.symbols:
                c = float(self.close_vals[s][t])
                if np.isfinite(c) and shares[s] > 0:
                    val += shares[s] * c
                    held += 1
            equity[t] = val
            n_held[t] = held

        self.equity_curve = pd.Series(equity, index=self.dates)
        self.trades = pd.DataFrame(trades) if trades else pd.DataFrame(
            columns=["日期", "代码", "操作", "价格", "股数", "金额", "费用", "盈亏", "原因"])
        self.weights_history = pd.DataFrame(weights_rows) if weights_rows else pd.DataFrame()
        self.positions_count = pd.Series(n_held, index=self.dates)

        # 基准：等权持有全部标的（每日再平衡近似）
        rets = []
        for s in self.symbols:
            cl = pd.Series(self.close_vals[s], index=self.dates, dtype=float).pct_change().fillna(0.0)
            rets.append(cl.values)
        bench_ret = np.mean(np.column_stack(rets), axis=1) if rets else np.zeros(n)
        benchmark = (1 + pd.Series(bench_ret, index=self.dates)).cumprod() * cap

        held_prev = pd.Series(np.concatenate([[0], n_held[:-1]]), index=self.dates)
        metrics = calculate_metrics(self.equity_curve, positions=held_prev,
                                    periods_per_year=A_SHARE_TRADING_DAYS)
        metrics["初始资金"] = f"{cap:.2f}"
        metrics["最终资金"] = f"{self.equity_curve.iloc[-1]:.2f}"
        metrics["成交模式"] = "T日收盘目标权重 → T+1开盘调仓"
        metrics["调仓次数"] = int(len(rebalance_days))
        if len(self.trades) > 0:
            total_fee = float(self.trades["费用"].sum())
            metrics["总交易费用"] = f"{total_fee:.2f}"
            metrics["交易成本占比"] = f"{total_fee / cap:.4%}"
            metrics["成交笔数"] = int(len(self.trades))
        metrics.update(summarize_trades(self.trades))
        self.benchmark = benchmark
        return metrics, benchmark

    def get_trade_log(self):
        return self.trades.copy() if self.trades is not None else pd.DataFrame()
