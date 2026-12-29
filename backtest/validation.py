"""防过拟合验证工具箱（PrismQuant research_os 思路，A 股日线适配）

包含：
- ``deflated_sharpe_ratio``  Bailey & López de Prado (2014) 缩水夏普（DSR），
  统计上问「在试了 N 次参数后，这个夏普还有多少概率是真的」
- ``score_parameter_plateau``  参数高原稳健度（邻域夏普越平越好，尖峰即过拟合）
- ``scan_parameter_plateau``  参数网格扫描 + 高原打分
- ``cscv_pbo``  Bailey, Borwein, López de Prado & Zhu (2017) CSCV / PBO
- ``purged_walk_forward``  训练段选参 → 锁死后测试段验证（带 purge / embargo），
  同时报告「训练/测试排名相关性」与「训练前几名在测试段有几个为正」
- ``causality_audit``  因果性审计：对截断数据重跑，信号前缀必须与全量一致
"""

from __future__ import annotations

import itertools
import math
import statistics
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .engine import BacktestEngine

A_SHARE_PERIODS = 243.0
DEFAULT_CUMULATIVE_TRIALS = 36


# ----------------------------------------------------------------------
# DSR
# ----------------------------------------------------------------------
def deflated_sharpe_ratio(
    observed_sharpe: float,
    *,
    n_obs: int,
    n_trials: int = DEFAULT_CUMULATIVE_TRIALS,
    trials_sharpe_std: float = 0.45,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: float = A_SHARE_PERIODS,
    is_annualized: bool = True,
    trials_sharpe_std_is_per_obs: bool = False,
) -> dict[str, Any]:
    """Bailey & López de Prado (2014) 缩水夏普 DSR。

    Parameters
    ----------
    observed_sharpe : float
        观测夏普；``is_annualized=True`` 时为年化值
    n_obs : int
        日收益观测数（≥2）
    n_trials : int
        累计试验次数（参数组合数 / 策略数）
    trials_sharpe_std : float
        试验间夏普的标准差（年化口径）；默认 0.45
    skewness, kurtosis : float
        收益偏度与原始峰度（正态=3.0）
    periods_per_year : float
        A 股日线默认 243
    """
    sr_in = float(observed_sharpe)
    if not math.isfinite(sr_in):
        raise ValueError(f"observed_sharpe 必须为有限数值，收到: {observed_sharpe!r}")
    t_len = int(n_obs)
    if t_len < 2:
        raise ValueError(f"n_obs 必须 >= 2，收到: {n_obs!r}")
    n_tr = max(1, int(n_trials))
    sr_std_raw = float(trials_sharpe_std)
    if not math.isfinite(sr_std_raw) or sr_std_raw <= 0.0:
        raise ValueError(f"trials_sharpe_std 必须为正有限数值，收到: {trials_sharpe_std!r}")
    ppy = float(periods_per_year)
    if not math.isfinite(ppy) or ppy <= 0.0:
        raise ValueError(f"periods_per_year 必须为正有限数值，收到: {periods_per_year!r}")

    if is_annualized:
        sr_d = sr_in / math.sqrt(ppy)
        sr_ann = sr_in
    else:
        sr_d = sr_in
        sr_ann = sr_in * math.sqrt(ppy)

    if trials_sharpe_std_is_per_obs:
        sigma_sr_d = max(1e-4, sr_std_raw)
        sr_std_ann = sigma_sr_d * math.sqrt(ppy)
    else:
        sr_std_ann = max(0.05, sr_std_raw)
        sigma_sr_d = sr_std_ann / math.sqrt(ppy)

    std_norm = statistics.NormalDist(0.0, 1.0)
    euler_gamma = 0.5772156649015329
    if n_tr >= 2:
        p1 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / n_tr))
        p2 = min(1.0 - 1e-12, max(1e-12, 1.0 - 1.0 / (n_tr * math.e)))
        sr0_d = sigma_sr_d * (
            (1.0 - euler_gamma) * std_norm.inv_cdf(p1)
            + euler_gamma * std_norm.inv_cdf(p2)
        )
    else:
        sr0_d = 0.0

    sk = float(skewness)
    ku = float(kurtosis)
    if not math.isfinite(sk):
        raise ValueError(f"skewness 必须为有限数值，收到: {skewness!r}")
    if not math.isfinite(ku) or ku < 1.0:
        raise ValueError(f"kurtosis 必须为 >= 1.0 的原始峰度（正态 3.0），收到: {kurtosis!r}")
    var_adj = max(1e-8, 1.0 - sk * sr_d + ((ku - 1.0) / 4.0) * (sr_d ** 2))

    z_score = ((sr_d - sr0_d) * math.sqrt(t_len - 1)) / math.sqrt(var_adj)
    dsr_prob = float(std_norm.cdf(z_score))

    if dsr_prob >= 0.95:
        verdict = "SIGNIFICANT_95"
    elif dsr_prob >= 0.80:
        verdict = "MODERATE_80"
    elif dsr_prob >= 0.60:
        verdict = "MARGINAL_60"
    else:
        verdict = "UNRELIABLE_OVERFIT"

    return {
        "dsr_prob": round(dsr_prob, 4),
        "dsr_pct": round(dsr_prob * 100.0, 2),
        "z_score": round(z_score, 3),
        "observed_sharpe": round(sr_ann, 3),
        "observed_per_obs_sharpe": round(sr_d, 5),
        "expected_max_null_sharpe": round(sr0_d * math.sqrt(ppy), 3) if is_annualized else round(sr0_d, 4),
        "periods_per_year": round(ppy, 2),
        "n_trials": n_tr,
        "trials_sharpe_std": round(sr_std_ann, 3),
        "n_obs": t_len,
        "skewness": round(sk, 3),
        "kurtosis": round(ku, 3),
        "verdict": verdict,
    }


# ----------------------------------------------------------------------
# 参数高原
# ----------------------------------------------------------------------
def score_parameter_plateau(sharpes: Sequence[float], *, center_index: int = 2) -> dict[str, Any]:
    """根据 [-20%, -10%, 0%, +10%, +20%] 邻域夏普波动计算参数高原稳健度 [0, 100]。"""
    vals = []
    for x in sharpes:
        try:
            xv = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(xv):
            vals.append(xv)
    if not vals:
        return {"plateau_score": 0.0, "status": "FRAGILE_CLIFF", "min_sharpe": 0.0,
                "max_sharpe": 0.0, "retention_pct": 0.0}
    idx0 = max(0, min(len(vals) - 1, int(center_index)))
    base = vals[idx0]
    min_s, max_s = min(vals), max(vals)
    mean_s = float(np.mean(vals))
    std_s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    if base <= 0.0 or mean_s <= 0.0:
        retention, score = 0.0, 0.0
    else:
        denom = max(base, 0.20)
        retention = max(0.0, min(1.05, min_s / denom))
        cv = std_s / max(mean_s, 0.20)
        cv_penalty = max(0.0, 1.0 - min(1.0, cv * 2.5))
        raw_score = 100.0 * (0.65 * min(1.0, retention) + 0.35 * cv_penalty)
        strength_scale = min(1.0, min(base, mean_s) / 0.20)
        score = max(0.0, min(100.0, raw_score * strength_scale))

    if score >= 80.0:
        status = "ROBUST_PLATEAU"
    elif score >= 60.0:
        status = "MODERATE_SLOPE"
    else:
        status = "FRAGILE_CLIFF"
    return {
        "plateau_score": round(score, 1),
        "status": status,
        "min_sharpe": round(min_s, 3),
        "max_sharpe": round(max_s, 3),
        "retention_pct": round(retention * 100.0, 1),
    }


# ----------------------------------------------------------------------
# 通用工具
# ----------------------------------------------------------------------
def _parse_pct(value, default=0.0) -> float:
    """把 '12.34%' 这类字符串指标转成 float"""
    if isinstance(value, (int, float, np.floating)):
        return float(value)
    s = str(value).strip().replace("%", "").replace("−", "-").replace(",", "")
    try:
        return float(s)
    except ValueError:
        return default


def _metric_float(metrics: dict, metric: str) -> float:
    v = metrics.get(metric)
    if v is None:
        return float("nan")
    if isinstance(v, (int, float, np.floating)):
        return float(v)
    return _parse_pct(v)


def _run_one(data: pd.DataFrame, strategy_factory: Callable, combo: dict,
             engine_kwargs: dict) -> tuple[dict, dict, pd.Series]:
    strategy = strategy_factory(**combo) if strategy_factory else None
    kwargs = dict(engine_kwargs or {})
    capital = float(kwargs.pop("initial_capital", 100000.0))
    engine = BacktestEngine(data, strategy, **kwargs)
    metrics, benchmark = engine.run(capital)
    return metrics, benchmark, engine.equity_curve


def _combos_from_grid(param_grid: dict) -> list[dict]:
    if not param_grid:
        return [{}]
    keys = list(param_grid.keys())
    value_lists = [list(param_grid[k]) for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


# ----------------------------------------------------------------------
# 参数网格扫描 + 高原
# ----------------------------------------------------------------------
def scan_parameter_plateau(
    data: pd.DataFrame,
    strategy_factory: Callable,
    param_grid: dict,
    *,
    metric: str = "夏普比率",
    engine_kwargs: dict = None,
) -> dict[str, Any]:
    """在参数网格上逐个回测，返回每档指标与「最优档邻域」参数高原得分。

    注意：这个函数只看样本内结果，用于诊断参数是否「尖峰」，不能当作选参结论；
    真正的外推验证要用 ``purged_walk_forward``。
    """
    combos = _combos_from_grid(param_grid)
    records = []
    for combo in combos:
        try:
            metrics, _, _ = _run_one(data, strategy_factory, combo, engine_kwargs or {})
        except Exception as exc:  # 单档失败不拖垮扫描
            records.append({**combo, "_error": str(exc), "metric": float("nan")})
            continue
        records.append({
            **combo,
            "metric": _metric_float(metrics, metric),
            "总收益率": metrics.get("总收益率"),
            "最大回撤": metrics.get("最大回撤"),
            "成交笔数": metrics.get("成交笔数"),
        })

    valid = [r for r in records if math.isfinite(r.get("metric", float("nan")))]
    if not valid:
        return {"records": records, "best": None, "plateau": None}

    best = max(valid, key=lambda r: r["metric"])
    best_idx = records.index(best)

    # 取最优档 + 相邻档（每维 ±1 步）作为邻域
    keys = list(param_grid.keys())
    if keys:
        grids = {k: list(param_grid[k]) for k in keys}
        coord = {k: grids[k].index(best[k]) for k in keys}
        neighbor_indices = []
        for j, rec in enumerate(records):
            if not math.isfinite(rec.get("metric", float("nan"))):
                continue
            ok = True
            for k in keys:
                diff = abs(grids[k].index(rec[k]) - coord[k])
                if diff > 1:
                    ok = False
                    break
            if ok:
                neighbor_indices.append(j)
        neigh_vals = [records[j]["metric"] for j in neighbor_indices]
        center_pos = neighbor_indices.index(best_idx) if best_idx in neighbor_indices else 0
        plateau = score_parameter_plateau(neigh_vals, center_index=center_pos)
    else:
        plateau = score_parameter_plateau([best["metric"]], center_index=0)

    sharpes = [r["metric"] for r in valid]
    median_s = float(np.median(sharpes))
    return {
        "records": records,
        "best": best,
        "best_metric": best["metric"],
        "median_metric": round(median_s, 3),
        "positive_ratio": round(sum(1 for x in sharpes if x > 0) / len(sharpes), 3),
        "n_valid": len(valid),
        "plateau": plateau,
    }


# ----------------------------------------------------------------------
# CSCV / PBO
# ----------------------------------------------------------------------
def _column_annualized_sharpes(mat: np.ndarray, sqrt_ppy: float) -> np.ndarray:
    """按列计算夏普（忽略 NaN; 标准差为 0 的列返回 0）"""
    out = np.zeros(mat.shape[1], dtype=float)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        col = col[np.isfinite(col)]
        if col.size < 2:
            out[j] = 0.0
            continue
        sd = float(np.std(col, ddof=1))
        out[j] = float(np.mean(col) / sd * sqrt_ppy) if sd > 1e-12 else 0.0
    return out


def cscv_pbo(
    strategy_returns_matrix,
    *,
    n_blocks: int = 8,
    purge_bars: int = 0,
    embargo_bars: int = 0,
    periods_per_year: float = A_SHARE_PERIODS,
) -> dict[str, Any]:
    """CSCV 组合对称交叉验证：估计「样本内选出的最优策略在样本外排到后半段」的概率 PBO。"""
    try:
        arr = np.asarray(strategy_returns_matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"收益矩阵无法转为浮点二维矩阵: {exc}"}
    if arr.ndim != 2:
        return {"ok": False, "error": f"必须为二维矩阵 (T, M)，收到 ndim={arr.ndim}"}
    t_len, n_strats = arr.shape
    if n_strats < 2:
        return {"ok": False, "error": f"至少需要 M >= 2 条候选策略，收到 M={n_strats}"}
    ppy = float(periods_per_year)
    if not math.isfinite(ppy) or ppy <= 0:
        return {"ok": False, "error": f"periods_per_year 必须为正，收到 {periods_per_year!r}"}
    purge = max(0, int(purge_bars))
    embargo = max(0, int(embargo_bars))
    req_blocks = int(n_blocks)
    if req_blocks < 4:
        return {"ok": False, "error": f"n_blocks 必须 >= 4 且为偶数，收到 {n_blocks!r}"}
    if req_blocks % 2 != 0:
        req_blocks -= 1

    min_block_len = max(10, purge + embargo + 4)
    candidate_blocks = []
    for cand in (req_blocks, 8, 6, 4):
        if 4 <= cand <= req_blocks and cand % 2 == 0 and cand not in candidate_blocks:
            candidate_blocks.append(cand)
    eff_blocks = None
    for cand in candidate_blocks:
        if t_len // cand >= min_block_len:
            eff_blocks = cand
            break
    if eff_blocks is None:
        return {"ok": False, "error": f"样本长度 T={t_len} 不足，无法切分为 >=4 块且单块 >= {min_block_len}"}

    clean = np.where(np.isfinite(arr), arr, np.nan)
    sqrt_ppy = math.sqrt(ppy)
    split_indices = np.array_split(np.arange(t_len, dtype=np.int64), eff_blocks)
    block_bounds = [(int(idx[0]), int(idx[-1]) + 1) for idx in split_indices]

    logits, is_best, oos_sel = [], [], []
    half = eff_blocks // 2
    for train_comb in itertools.combinations(range(eff_blocks), half):
        train_set = set(train_comb)
        train_parts = []
        for b in train_comb:
            s_b, e_b = block_bounds[b]
            adj_s = s_b + (embargo if (b - 1) >= 0 and (b - 1) not in train_set else 0)
            adj_e = e_b - (purge if (b + 1) < eff_blocks and (b + 1) not in train_set else 0)
            if adj_e > adj_s:
                train_parts.append(clean[adj_s:adj_e])
        test_parts = [clean[block_bounds[b][0]:block_bounds[b][1]]
                      for b in range(eff_blocks) if b not in train_set]
        train_mat = np.concatenate(train_parts, axis=0)
        test_mat = np.concatenate(test_parts, axis=0)

        is_sharpes = _column_annualized_sharpes(train_mat, sqrt_ppy)
        oos_sharpes = _column_annualized_sharpes(test_mat, sqrt_ppy)
        n_star = int(np.argmax(is_sharpes))
        is_best.append(float(is_sharpes[n_star]))
        oos_sel.append(float(oos_sharpes[n_star]))

        # 平局用平均秩：omega ∈ (0, 1)
        order = np.argsort(oos_sharpes, kind="mergesort")
        ranks = np.empty(n_strats, dtype=float)
        # average rank for ties
        groups = {}
        for idx in order:
            groups.setdefault(round(float(oos_sharpes[idx]), 12), []).append(idx)
        for _, idxs in groups.items():
            # 平局取顺序位置中点作为平均秩
            positions = [int(np.where(order == i)[0][0]) for i in idxs]
            r = (min(positions) + max(positions)) / 2.0
            for i in idxs:
                ranks[i] = r
        omega = (ranks[n_star] + 0.5) / float(n_strats)
        omega = min(1.0 - 1e-9, max(1e-9, omega))
        logits.append(math.log(omega / (1.0 - omega)))

    logits_arr = np.asarray(logits, dtype=float)
    pbo = float(np.mean(logits_arr <= 0.0))
    is_arr = np.asarray(is_best, dtype=float)
    oos_arr = np.asarray(oos_sel, dtype=float)
    return {
        "ok": True,
        "pbo": round(pbo, 4),
        "pbo_pct": round(pbo * 100.0, 1),
        "n_splits": int(len(logits)),
        "n_blocks": int(eff_blocks),
        "n_strategies": int(n_strats),
        "t_len": int(t_len),
        "median_is_best_sharpe": round(float(np.median(is_arr)), 3),
        "median_oos_selected_sharpe": round(float(np.median(oos_arr)), 3),
        "median_logit": round(float(np.median(logits_arr)), 3),
        "logits": [round(float(x), 4) for x in logits_arr],
        "verdict": "OVERFIT_LIKELY" if pbo >= 0.5 else ("BORDERLINE" if pbo >= 0.25 else "ROBUST"),
    }


# ----------------------------------------------------------------------
# Purged Walk-Forward
# ----------------------------------------------------------------------
def purged_walk_forward(
    data: pd.DataFrame,
    strategy_factory: Callable,
    param_grid: dict,
    *,
    n_splits: int = 4,
    purge_bars: int = 5,
    embargo_bars: int = 5,
    metric: str = "夏普比率",
    engine_kwargs: dict = None,
    min_train_bars: int = 40,
    initial_capital: float = 100000.0,
) -> dict[str, Any]:
    """扩展窗口 Walk-Forward（带 purge / embargo）。

    流程：把数据切成 ``n_splits + 1`` 个连续块；第 k 折用前 k 块做训练
    （末尾丢弃 purge_bars 根防止标签跨界），在块 k 上测试（开头跳过 embargo_bars
    根避免自相关边界效应）。每折只在训练段挑一次最优参数并锁死用于测试段。

    返回每一折的选参、训练/测试夏普、全参数在测试段的排名相关性，以及拼接后的
    OOS 净值与指标。**不报告「全样本最优参数」的测试结果**（那是数据窥探）。
    """
    df = data.sort_values("date").reset_index(drop=True)
    n = len(df)
    combos = _combos_from_grid(param_grid)
    if n < (n_splits + 1) * 2:
        raise ValueError(f"数据长度 {n} 不足以切分 {n_splits + 1} 块")
    blocks = np.array_split(np.arange(n), n_splits + 1)

    folds = []
    oos_returns = []
    oos_dates = []
    rank_corrs = []
    topN_positive = []
    total_trials = 0
    kwargs = dict(engine_kwargs or {})

    for k in range(1, n_splits + 1):
        train_idx = np.concatenate(blocks[:k])
        test_idx = blocks[k]
        if purge_bars > 0:
            train_idx = train_idx[:-purge_bars] if len(train_idx) > purge_bars else train_idx[:0]
        if embargo_bars > 0 and len(test_idx) > embargo_bars:
            test_idx = test_idx[embargo_bars:]
        if len(train_idx) < min_train_bars or len(test_idx) < 2:
            continue

        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        train_scores = []
        for combo in combos:
            try:
                m, _, _ = _run_one(train_df, strategy_factory, combo, kwargs)
                train_scores.append(_metric_float(m, metric))
            except Exception:
                train_scores.append(float("nan"))
        if all(not math.isfinite(x) for x in train_scores):
            continue
        best_i = int(np.nanargmax(train_scores)) if any(math.isfinite(x) for x in train_scores) else 0
        best_combo = combos[best_i]

        # 所有参数在测试段的表现（用于判断排名稳定性）
        test_scores = []
        for combo in combos:
            try:
                mt, _, _ = _run_one(test_df, strategy_factory, combo, kwargs)
                test_scores.append(_metric_float(mt, metric))
            except Exception:
                test_scores.append(float("nan"))
        total_trials += len(combos)

        # 最优参数测试段
        best_metrics, _, eq_test = _run_one(test_df, strategy_factory, best_combo, kwargs)
        best_oos = _metric_float(best_metrics, metric)
        test_ret = eq_test.pct_change().fillna(0.0)
        oos_returns.append(test_ret.values)
        oos_dates.append(pd.Series(pd.to_datetime(test_df["date"]).values, index=test_ret.index))

        # 排名相关性（只用有限值）
        ts_arr = np.asarray(train_scores, dtype=float)
        te_arr = np.asarray(test_scores, dtype=float)
        mask = np.isfinite(ts_arr) & np.isfinite(te_arr)
        rho = float("nan")
        if mask.sum() >= 3 and np.std(ts_arr[mask]) > 1e-12 and np.std(te_arr[mask]) > 1e-12:
            rho = float(spearmanr(ts_arr[mask], te_arr[mask]).correlation)
        if not math.isnan(rho):
            rank_corrs.append(rho)

        # 训练前 N（N=min(3, len)）在测试段有几个为正
        k_top = min(3, int(mask.sum())) if mask.sum() > 0 else 0
        if k_top > 0:
            order = np.argsort(-np.where(mask, ts_arr, -np.inf))[:k_top]
            cnt_pos = int(sum(1 for i in order if te_arr[i] > 0))
        else:
            cnt_pos = 0
        topN_positive.append({"n_top": k_top, "n_positive": cnt_pos})

        folds.append({
            "fold": k,
            "train_start": str(train_df["date"].iloc[0])[:10],
            "train_end": str(train_df["date"].iloc[-1])[:10],
            "test_start": str(test_df["date"].iloc[0])[:10],
            "test_end": str(test_df["date"].iloc[-1])[:10],
            "n_train": len(train_df),
            "n_test": len(test_df),
            "best_params": best_combo,
            "train_metric": round(float(train_scores[best_i]), 3) if math.isfinite(train_scores[best_i]) else None,
            "test_metric": round(float(best_oos), 3) if math.isfinite(best_oos) else None,
            "test_total_return": best_metrics.get("总收益率"),
            "test_max_drawdown": best_metrics.get("最大回撤"),
            "rank_corr": round(rho, 3) if not math.isnan(rho) else None,
            "top_positive": cnt_pos,
            "n_combos": len(combos),
            "n_trials": len(combos),
        })

    if not folds:
        return {"ok": False, "error": "walk-forward 没有有效折（数据太短或参数全失败）"}

    # 拼接 OOS 收益
    stitched_returns = np.concatenate(oos_returns)
    n_days = len(stitched_returns)
    oos_curve = pd.Series((1 + stitched_returns).cumprod() * initial_capital,
                          index=pd.RangeIndex(n_days))
    from .metrics import calculate_metrics
    oos_metrics = calculate_metrics(oos_curve, periods_per_year=A_SHARE_PERIODS)
    oos_sharpe = _metric_float(oos_metrics, "夏普比率")
    rets_nz = stitched_returns[stitched_returns != 0]
    skew = float(pd.Series(rets_nz).skew()) if len(rets_nz) > 2 else 0.0
    kurt = float(pd.Series(rets_nz).kurtosis() + 3.0) if len(rets_nz) > 2 else 3.0
    dsr = deflated_sharpe_ratio(
        oos_sharpe, n_obs=max(2, n_days), n_trials=max(2, total_trials),
        skewness=skew if math.isfinite(skew) else 0.0,
        kurtosis=kurt if math.isfinite(kurt) and kurt >= 1 else 3.0,
    )

    mean_rho = float(np.mean(rank_corrs)) if rank_corrs else float("nan")
    pos_ratio = (sum(x["n_positive"] for x in topN_positive) /
                 max(1, sum(x["n_top"] for x in topN_positive)))
    return {
        "ok": True,
        "n_folds": len(folds),
        "folds": folds,
        "oos_metrics": oos_metrics,
        "oos_sharpe": round(oos_sharpe, 3),
        "oos_total_return": oos_metrics.get("总收益率"),
        "oos_max_drawdown": oos_metrics.get("最大回撤"),
        "is_oos_rank_corr_mean": round(mean_rho, 3) if not math.isnan(mean_rho) else None,
        "top3_positive_rate": round(pos_ratio, 3),
        "total_trials": int(total_trials),
        "dsr": dsr,
        "verdict": (
            "NO_STABLE_ALPHA" if (not math.isnan(mean_rho) and mean_rho <= 0) or pos_ratio < 0.34
            else ("WEAK" if dsr["dsr_prob"] < 0.8 else "PROMISING")
        ),
        "warning": (
            "若训练/测试排名相关性为负或训练前几名的测试全负，说明选参没有稳定 alpha；"
            "事后挑出来「训练/测试都稳」的那一档属于数据窥探，不能当作可预期收益。"
        ),
    }


# ----------------------------------------------------------------------
# 因果性审计
# ----------------------------------------------------------------------
def causality_audit(strategy, data: pd.DataFrame, n_checks: int = 8,
                    strategy_factory: Callable = None) -> dict[str, Any]:
    """验证策略无前视：对 data[:t+1] 重跑，t 及之前的信号必须与全量运行一致。

    如果某个策略用了未来函数（例如全样本归一化、未来 shift），截断重跑就会
    在 t 之前出现和全量不一致的信号。返回 mismatch 数。
    """
    df = data.sort_values("date").reset_index(drop=True)
    n = len(df)
    if n < 10:
        return {"ok": False, "error": "数据太短"}
    full_sig = pd.Series(strategy.generate_signals(df)).reset_index(drop=True)
    invalid = int((~full_sig.isin([-1, 0, 1])).sum())
    nan_count = int(full_sig.isna().sum())

    # 检查点：从 40% 到 100% 等距
    start = max(10, int(n * 0.4))
    points = sorted(set(int(round(x)) for x in np.linspace(start, n - 1, max(2, n_checks))))
    mismatches = []
    for t in points:
        sub = df.iloc[:t + 1].copy()
        try:
            sig = strategy_factory() if strategy_factory else strategy
            s_sub = pd.Series(sig.generate_signals(sub)).reset_index(drop=True)
        except Exception as exc:
            mismatches.append({"t": t, "error": str(exc)})
            continue
        if len(s_sub) != t + 1:
            mismatches.append({"t": t, "error": f"length {len(s_sub)} != {t+1}"})
            continue
        prefix_full = full_sig.iloc[:t + 1].fillna(0).values
        prefix_sub = s_sub.fillna(0).values
        diff = int((prefix_full != prefix_sub).sum())
        if diff > 0:
            idx = np.where(prefix_full != prefix_sub)[0]
            mismatches.append({"t": t, "diff": diff, "first_index": int(idx[0])})

    ok = (len(mismatches) == 0 and invalid == 0 and nan_count == 0)
    return {
        "ok": bool(ok),
        "strategy": getattr(strategy, "name", type(strategy).__name__),
        "n_checks": len(points),
        "invalid_signals": invalid,
        "nan_signals": nan_count,
        "mismatches": mismatches,
        "verdict": "CAUSAL_OK" if ok else "LOOKAHEAD_SUSPECT",
    }


def rank_correlation(train_vals: Sequence[float], test_vals: Sequence[float]) -> float:
    """两列指标的 Spearman 秩相关（有限值）"""
    a = np.asarray(train_vals, dtype=float)
    b = np.asarray(test_vals, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.std(a[mask]) <= 1e-12 or np.std(b[mask]) <= 1e-12:
        return float("nan")
    return float(spearmanr(a[mask], b[mask]).correlation)
