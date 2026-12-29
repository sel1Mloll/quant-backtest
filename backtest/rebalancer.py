"""Gârleanu & Pedersen (2013) 动态交易成本最优调仓内核（A股适配版）

Reference:
    Gârleanu, N., & Pedersen, L. H. (2013).
    Dynamic Trading with Predictable Returns and Transaction Costs.
    The Journal of Finance, 68(6), 2309-2340.

核心闭式解（无量纲风险厌恶归一化 γ = 1，成本/风险比 κ = λ / γ）：
    1) 最优交易速率（Riccati 方程 a^2 + a = κ）:
        a = 2κ / (sqrt(1 + 4κ) + 1)   (0 <= κ < 1)
        a = sqrt(κ + 0.25) - 0.5      (κ >= 1)
        α = 1 / (1 + a) ∈ (0, 1]      每期向目标仓位靠拢的比例
    2) 多期瞄准点衰减折扣（Eq. 22）:
        w_aim(φ) = 1 / (1 + φ * a)
    3) 最优持仓更新:
        x_t = (1 - α) * x_{t-1} + α * (w_aim * Markowitz_t)

对单票 0/1 二值策略，这套公式的作用是把「全买 / 全卖」的开关动作变成渐进加减仓，
从而减少来回打脸与高频换手带来的佣金 + 印花税损耗。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def estimate_ar1_decay(factor_matrix, is_end_idx: int, step: int = 1, min_obs: int = 12) -> dict:
    """严格仅在样本内 [0, is_end_idx) 按 step 估计因子一阶自回归衰减率 φ = 1 - ρ_1。"""
    arr = np.asarray(factor_matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    t_total = int(arr.shape[0])
    is_cut = max(0, min(t_total, int(is_end_idx)))
    st = max(1, int(step))
    default = {
        "rho_1": 0.5, "phi": 0.5, "half_life_steps": 1.0,
        "half_life_bars": float(st), "valid_series": 0.0,
    }
    if is_cut < st * 4 or arr.shape[1] == 0:
        return default
    is_slice = arr[:is_cut:st]
    if is_slice.shape[0] < 4:
        return default

    rhos = []
    for j in range(is_slice.shape[1]):
        col = is_slice[:, j]
        x0, x1 = col[:-1], col[1:]
        mask = np.isfinite(x0) & np.isfinite(x1)
        if int(np.sum(mask)) < max(4, min(min_obs, is_slice.shape[0] // 2)):
            continue
        a, b = x0[mask], x1[mask]
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa <= 1e-12 or sb <= 1e-12:
            continue
        corr = float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))
        if math.isfinite(corr):
            rhos.append(max(-0.95, min(0.99, corr)))

    rho_med = float(np.median(rhos)) if rhos else 0.5
    phi = float(min(0.99, max(0.01, 1.0 - max(0.0, rho_med))))
    one_minus_phi = max(1e-6, min(0.9999, 1.0 - phi))
    half_life_steps = float(math.log(2.0) / max(1e-6, -math.log(one_minus_phi)))
    return {
        "rho_1": round(rho_med, 4),
        "phi": round(phi, 4),
        "half_life_steps": round(half_life_steps, 2),
        "half_life_bars": round(half_life_steps * float(st), 2),
        "valid_series": float(len(rhos)),
    }


def derive_kappa_from_fee_bps(fee_bps_one_way: float, base_kappa: float = 0.35,
                              fee_sensitivity: float = 0.45) -> float:
    """将单边交易成本（bps）单调映射为无量纲成本/风险厌恶比 κ。"""
    bps = max(0.0, float(fee_bps_one_way))
    return float(max(0.0, base_kappa + fee_sensitivity * bps))


def compute_gp_trading_rate(cost_risk_ratio: float):
    """返回 (alpha, a_coeff)：α = 1/(1+a) 为每期向目标仓位靠拢的比例。"""
    kappa = max(0.0, float(cost_risk_ratio))
    if not math.isfinite(kappa):
        return 0.0, math.inf
    if kappa == 0.0:
        return 1.0, 0.0
    if kappa < 1.0:
        a_coeff = (2.0 * kappa) / (math.sqrt(1.0 + 4.0 * kappa) + 1.0)
    else:
        a_coeff = math.sqrt(kappa + 0.25) - 0.5
    alpha = 1.0 / (1.0 + a_coeff)
    return float(alpha), float(a_coeff)


def compute_aim_decay_discount(phi: float, a_coeff: float) -> float:
    """Eq.(22) 多期瞄准点权重折扣 w_aim = 1 / (1 + φ * a)"""
    phi_pos = max(0.0, float(phi))
    a_pos = max(0.0, float(a_coeff))
    if phi_pos == 0.0 or a_pos == 0.0:
        return 1.0
    prod = phi_pos * a_pos
    if not math.isfinite(prod):
        return 0.0
    return float(1.0 / (1.0 + prod))


def step_gp_weights(prev_w, target_w, *, alpha: float, aim_discount: float = 1.0,
                    max_gross: float = 1.0, max_single_weight: float = None) -> np.ndarray:
    """单步 GP 调仓：x_t = (1 - α) x_{t-1} + α * (aim_discount * target_w)"""
    pw = np.asarray(prev_w, dtype=np.float64)
    tw = np.asarray(target_w, dtype=np.float64)
    if tw.size == 0:
        return np.zeros(0, dtype=np.float64)
    if pw.size != tw.size:
        pw = np.zeros_like(tw)
    a = max(0.0, min(1.0, float(alpha)))
    disc = max(0.0, min(1.0, float(aim_discount)))
    w = (1.0 - a) * pw + a * (tw * disc)
    if max_single_weight is not None and max_single_weight > 0.0:
        lim = float(max_single_weight)
        w = np.clip(w, -lim, lim)
    gross = float(np.sum(np.abs(w)))
    if max_gross > 0.0 and gross > max_gross:
        w = w * (float(max_gross) / gross)
    return w


def smooth_weights_series(target_weights, fee_bps_one_way: float = 5.0,
                          kappa: float = None, phi: float = None,
                          use_aim_discount: bool = True) -> pd.Series:
    """把 0/1（或任意）目标权重序列按 GP 闭式解平滑成渐进调仓权重序列。

    参数
    ----
    target_weights : pd.Series
        每日目标权重（例如信号状态 0/1）
    fee_bps_one_way : float
        单边成本 bps，用于映射 κ（若未显式给 kappa）
    kappa : float, optional
        直接指定成本/风险比
    phi : float, optional
        因子衰减率；None 时用 1 - 目标权重序列的一阶自回归（样本内估计）
    use_aim_discount : bool
        是否启用瞄准点折扣
    """
    tgt = pd.Series(target_weights).astype(float).fillna(0.0)
    if len(tgt) == 0:
        return tgt
    kap = float(kappa) if kappa is not None else derive_kappa_from_fee_bps(fee_bps_one_way)
    alpha, a_coeff = compute_gp_trading_rate(kap)
    if phi is None:
        phi = estimate_ar1_decay(tgt.values, len(tgt))["phi"]
    aim = compute_aim_decay_discount(phi, a_coeff) if use_aim_discount else 1.0

    out = np.zeros(len(tgt), dtype=float)
    prev = np.array([0.0])
    vals = tgt.values
    for i in range(len(vals)):
        prev = step_gp_weights(prev, np.array([vals[i]]), alpha=alpha, aim_discount=aim, max_gross=1.0)
        out[i] = prev[0]
    return pd.Series(out, index=tgt.index)


def build_gp_schedule_params(factor_matrix, is_end_idx: int, fee_bps_one_way: float = 4.0,
                             step: int = 1, kappa_override: float = None) -> dict[str, Any]:
    """一步汇总样本内 AR(1) 衰减估计与 GP 调仓超参。"""
    decay = estimate_ar1_decay(factor_matrix, is_end_idx, step=step)
    kappa = (max(0.0, float(kappa_override)) if kappa_override is not None
             else derive_kappa_from_fee_bps(fee_bps_one_way))
    alpha, a_coeff = compute_gp_trading_rate(kappa)
    aim_discount = compute_aim_decay_discount(decay["phi"], a_coeff)

    def _fmt(val: float) -> float:
        if val == 0.0 or not math.isfinite(val):
            return float(val)
        return round(val, 6) if abs(val) >= 1e-5 else float(val)

    return {
        "kappa": _fmt(kappa),
        "alpha": _fmt(alpha),
        "a_coeff": _fmt(a_coeff),
        "aim_discount": _fmt(aim_discount),
        "is_rho_1": decay["rho_1"],
        "is_phi": decay["phi"],
        "half_life_steps": decay["half_life_steps"],
        "half_life_bars": decay["half_life_bars"],
    }
