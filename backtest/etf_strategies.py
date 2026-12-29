"""A股 ETF 组合策略：双动量轮动、波动率管理核心、HRP 配置

所有 ``target_weights(history, t)`` 只会读取 ``history[sym][:t+1]``，即 t 日收盘
及之前的数据——引擎在 t+1 开盘调仓，零前视。

A股 ETF 池（示例，代码可在参数里替换）：
- 权益：510300 沪深300ETF、510500 中证500ETF、159915 创业板ETF、588000 科创50ETF
- 防守：518880 黄金ETF、511010 国债ETF、511260 十年国债ETF
- 现金代理：511010 国债ETF
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .portfolio import compute_hrp_weights

A_SHARE_EQUITY_ETFS = ("510300", "510500", "159915", "588000")
A_SHARE_DEFENSIVE_ETFS = ("518880", "511010", "511260")
A_SHARE_ETF_UNIVERSE = A_SHARE_EQUITY_ETFS + A_SHARE_DEFENSIVE_ETFS
CASH_PROXY_ETF = "511010"
A_SHARE_ETF_LIMITS = {
    "510300": 0.10, "510500": 0.10, "159915": 0.20, "588000": 0.20,
    "518880": 0.10, "511010": 0.10, "511260": 0.10,
}


def _px(history, sym, t) -> float:
    arr = np.asarray(history.get(sym, []), dtype=float)
    if t < 0 or t >= len(arr):
        return float("nan")
    return float(arr[t])


def _ret(history, sym, t, window) -> float:
    p0 = _px(history, sym, t)
    p1 = _px(history, sym, t - window)
    if not (np.isfinite(p0) and np.isfinite(p1)) or p1 <= 0 or p0 <= 0:
        return float("nan")
    return p0 / p1 - 1.0


def composite_momentum(history, sym, t, windows=(63, 126, 252), skip: int = 0) -> float:
    """多窗口平均动量；任一窗口缺价返回 NaN"""
    end = _px(history, sym, t - skip)
    if not np.isfinite(end) or end <= 0:
        return float("nan")
    total = 0.0
    for w in windows:
        start = _px(history, sym, t - skip - w)
        if not np.isfinite(start) or start <= 0:
            return float("nan")
        total += end / start - 1.0
    return total / len(windows)


# ----------------------------------------------------------------------
# 1) 双动量轮动（Antonacci 2014 / Faber 2007）
# ----------------------------------------------------------------------
@dataclass
class DualMomentumParams:
    risk_universe: tuple = A_SHARE_EQUITY_ETFS
    defensive_symbol: str = CASH_PROXY_ETF
    top_k: int = 2
    keep_rank: int = 3          # 持有缓冲：当前持仓排名 <= keep_rank 可继续保留
    windows: tuple = (63, 126, 252)
    skip: int = 0


class DualMomentumWeights:
    """ETF 双动量：绝对动量（对比防守资产） + 相对动量（风险资产间排名） + 持有缓冲"""

    def __init__(self, params: DualMomentumParams = None, **overrides):
        p = params or DualMomentumParams()
        for k, v in overrides.items():
            setattr(p, k, v)
        self.p = p

    def target_weights(self, history: dict, t: int, prev_weights: dict = None) -> dict:
        p = self.p
        need = max(p.windows) + max(0, p.skip)
        if t < need:
            return {p.defensive_symbol: 1.0} if p.defensive_symbol in history else {}

        cash = composite_momentum(history, p.defensive_symbol, t, p.windows, p.skip)
        if not np.isfinite(cash):
            return {}

        scores = {}
        for sym in p.risk_universe:
            if sym not in history:
                continue
            sc = composite_momentum(history, sym, t, p.windows, p.skip)
            if np.isfinite(sc):
                scores[sym] = sc
        if not scores:
            return {p.defensive_symbol: 1.0}

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        rank_of = {sym: i + 1 for i, (sym, _) in enumerate(ranked)}

        prev_held = set()
        if prev_weights:
            prev_held = {k for k, v in prev_weights.items() if v > 0.05 and k in scores}

        # 绝对动量：得分必须高于防守资产
        passed = {sym for sym, sc in scores.items() if sc > cash}
        selected = []
        # 缓冲：之前持有且排名不离谱的，优先保留（最多 top_k 个）
        for sym in sorted(prev_held & passed, key=lambda s: rank_of[s]):
            if rank_of[sym] <= p.keep_rank and len(selected) < p.top_k:
                selected.append(sym)
        for sym, _ in ranked:
            if len(selected) >= p.top_k:
                break
            if sym in passed and sym not in selected:
                selected.append(sym)

        if not selected:
            return {p.defensive_symbol: 1.0}
        w_each = 1.0 / p.top_k
        out = {sym: w_each for sym in selected}
        w_def = max(0.0, 1.0 - w_each * len(selected))
        if w_def > 1e-9:
            out[p.defensive_symbol] = out.get(p.defensive_symbol, 0.0) + w_def
        return {k: v for k, v in out.items() if v > 1e-9}


# ----------------------------------------------------------------------
# 2) 波动率管理核心（Moreira & Muir 2017 的 A股 ETF 版）
# ----------------------------------------------------------------------
@dataclass
class VolManagedParams:
    equity_universe: tuple = A_SHARE_EQUITY_ETFS
    defensive_universe: tuple = A_SHARE_DEFENSIVE_ETFS
    cash_proxy: str = CASH_PROXY_ETF
    target_vol: float = 0.20
    vol_floor: float = 0.05
    vol_window: int = 21
    use_vol_scaling: bool = True
    top_equity: int = 1
    short_window: int = 126
    long_window: int = 252
    annualization: float = 243.0


class VolManagedCoreWeights:
    """选动量最强的权益 ETF；超过现金收益才配权益，仓位按目标波动缩放；其余配防守 ETF"""

    def __init__(self, params: VolManagedParams = None, **overrides):
        p = params or VolManagedParams()
        for k, v in overrides.items():
            setattr(p, k, v)
        self.p = p

    def target_weights(self, history: dict, t: int, prev_weights: dict = None) -> dict:
        p = self.p
        if t < p.long_window:
            return {}
        cash_r = _ret(history, p.cash_proxy, t, p.long_window)
        if not np.isfinite(cash_r):
            return {}

        scores = []
        for sym in p.equity_universe:
            r_s = _ret(history, sym, t, p.short_window)
            r_l = _ret(history, sym, t, p.long_window)
            if not (np.isfinite(r_s) and np.isfinite(r_l)):
                continue
            scores.append((sym, 0.5 * r_s + 0.5 * r_l))
        if not scores:
            return {}
        scores.sort(key=lambda kv: (-kv[1], kv[0]))
        leader, leader_score = scores[0]
        excess = leader_score - cash_r

        col = np.asarray(history[leader], dtype=float)[t - p.vol_window: t + 1]
        if len(col) < p.vol_window + 1 or not np.all(np.isfinite(col)) or not np.all(col > 0):
            return {}
        rets = col[1:] / col[:-1] - 1.0
        vol = float(np.std(rets, ddof=1) * np.sqrt(p.annualization))

        if excess > 0:
            w_eq = min(1.0, p.target_vol / max(vol, p.vol_floor)) if p.use_vol_scaling else 1.0
        else:
            w_eq = 0.0

        out = {}
        if w_eq > 0:
            top = scores[:p.top_equity]
            for sym, _ in top:
                out[sym] = out.get(sym, 0.0) + w_eq / len(top)

        w_def = 1.0 - w_eq
        if w_def > 1e-9:
            cands = []
            for sym in p.defensive_universe:
                r = _ret(history, sym, t, p.short_window)
                if np.isfinite(r):
                    cands.append((sym, r))
            if not cands:
                out[p.cash_proxy] = out.get(p.cash_proxy, 0.0) + w_def
            else:
                cands.sort(key=lambda kv: (-kv[1], kv[0]))
                pick = cands[0][0]
                out[pick] = out.get(pick, 0.0) + w_def
        return {k: v for k, v in out.items() if v > 1e-9}


# ----------------------------------------------------------------------
# 3) HRP 权重分配
# ----------------------------------------------------------------------
@dataclass
class HRPParams:
    universe: tuple = A_SHARE_ETF_UNIVERSE
    lookback: int = 126
    min_weight: float = 0.0
    max_weight: float = None
    linkage_method: str = "ward"


class HRPWeights:
    """按过去 lookback 日收益做 HRP 风险平价配置（每期重新算权重，引擎控制调仓频率）"""

    def __init__(self, params: HRPParams = None, **overrides):
        p = params or HRPParams()
        for k, v in overrides.items():
            setattr(p, k, v)
        self.p = p

    def target_weights(self, history: dict, t: int, prev_weights: dict = None) -> dict:
        p = self.p
        if t < p.lookback + 1:
            return {}
        syms = [s for s in p.universe if s in history and len(history[s]) > t]
        if len(syms) < 2:
            return {syms[0]: 1.0} if syms else {}
        closes = np.column_stack([
            np.asarray(history[s], dtype=float)[t - p.lookback: t + 1] for s in syms
        ])
        if not np.all(np.isfinite(closes)) or np.any(closes <= 0):
            return {}
        rets = closes[1:] / closes[:-1] - 1.0
        res = compute_hrp_weights(
            rets, linkage_method=p.linkage_method,
            min_weight=p.min_weight, max_weight=p.max_weight,
        )
        w = res["weights"]
        return {s: float(wi) for s, wi in zip(syms, w) if wi > 1e-9}


# ----------------------------------------------------------------------
# 工厂 / 便捷
# ----------------------------------------------------------------------
def make_weight_fn(kind: str, **kwargs):
    """按名称构造权重函数对象：'dual_momentum' / 'vol_managed' / 'hrp'"""
    if kind == "dual_momentum":
        return DualMomentumWeights(**kwargs)
    if kind == "vol_managed":
        return VolManagedCoreWeights(**kwargs)
    if kind == "hrp":
        return HRPWeights(**kwargs)
    raise ValueError(f"未知组合策略: {kind}")
