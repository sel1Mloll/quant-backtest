"""组合层权重工具：HRP 层次风险平价（López de Prado 2016）

参考 PrismQuant ``research_os/institutional_math.py`` 的 HRP 实现，删去与本项目
无关的截面正交化 / Meta-Labeling 部分，保留：
- 协方差收缩（小样本防奇异）
- 相关性距离 d_ij = sqrt(0.5 * (1 - rho_ij))
- Ward 层次聚类 + 准对角化叶序
- 递归二分逆方差分配（不需要协方差矩阵求逆）
- 权重盒约束投影（单资产上下限）
"""

from __future__ import annotations

import math

import numpy as np
from scipy.cluster import hierarchy as sch
from scipy.spatial import distance as ssd


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    n = len(items)
    if n == 1:
        return float(sub[0, 0])
    total = float(np.sum(sub))
    return float(total / (n * n))


def _project_box_simplex(w: np.ndarray, min_w: float, max_w: float) -> np.ndarray:
    """把权重向 [min_w, max_w] 盒子 + 和为 1 的单纯形投影（简单迭代）"""
    w = np.asarray(w, dtype=float).copy()
    n = len(w)
    if n == 0:
        return w
    if min_w * n > 1.0:
        min_w = 1.0 / n
    if max_w * n < 1.0:
        max_w = 1.0 / n
    if min_w > max_w:
        min_w = max_w = 1.0 / n
    for _ in range(200):
        # 先归一到和为 1，再 clip，再把多出来的部分按剩余空间重分配
        s = float(np.sum(w))
        if s <= 0:
            w = np.full(n, 1.0 / n)
            break
        w = w / s
        clipped = np.clip(w, min_w, max_w)
        if np.allclose(clipped, w, atol=1e-12):
            w = clipped
            break
        w = clipped
        residual = 1.0 - float(np.sum(w))
        if abs(residual) < 1e-12:
            break
        room = (min_w - w) if residual > 0 else (w - max_w)
        if residual > 0:
            room = np.maximum(0.0, min_w - w)
            if room.sum() <= 1e-15:
                break
            w = w + residual * room / room.sum()
        else:
            room = np.maximum(0.0, w - max_w)
            if room.sum() <= 1e-15:
                break
            w = w - (-residual) * room / room.sum()
    w = np.clip(w, min_w, max_w)
    s = float(np.sum(w))
    if abs(s - 1.0) > 1e-10 and s > 0:
        w = w / s
    return w


def compute_hrp_weights(returns_window, *, linkage_method: str = "ward",
                        min_weight: float = 0.0, max_weight: float = None) -> dict:
    """López de Prado (2016) 层次风险平价权重。

    Parameters
    ----------
    returns_window : ndarray (T, N)
        历史日收益窗口，调用方保证只含已被 t 时刻知道的数据（<= t-1）
    linkage_method : str
        层次聚类方式，默认 ward
    min_weight, max_weight : float
        单资产权重上下限；max_weight=None 时按资产数自适应（单资产最多 1/N * 1.5，至少 1/N）
    """
    arr = np.asarray(returns_window, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"returns_window 必须为二维矩阵 (T, N)，收到 ndim={arr.ndim}")
    t_len, n_assets = arr.shape
    if n_assets == 0:
        raise ValueError("returns_window 至少需要 1 个资产 (N >= 1)")

    if max_weight is None:
        # 默认上限：分散化要求，但小组合不能低于 1/N
        max_weight = max(1.0 / n_assets, 0.35)
    min_w = max(0.0, float(min_weight))
    max_w = float(max_weight)
    if min_w * n_assets > 1.0:
        min_w = 1.0 / n_assets
    if max_w * n_assets < 1.0:
        max_w = 1.0 / n_assets
    if min_w > max_w:
        min_w = max_w = 1.0 / n_assets

    if n_assets == 1:
        return {"weights": np.array([1.0]), "effective_n": 1.0,
                "max_weight_actual": 1.0, "cluster_order": [0],
                "max_cluster_concentration": 1.0}
    if t_len < 2:
        w_eq = np.full(n_assets, 1.0 / n_assets)
        return {"weights": w_eq, "effective_n": float(n_assets),
                "max_weight_actual": float(max(w_eq)),
                "cluster_order": list(range(n_assets)),
                "max_cluster_concentration": float(max(w_eq))}

    # NaN/Inf 清洗：按列有限均值中心化，缺失填 0
    finite_mask = np.isfinite(arr)
    counts = finite_mask.sum(axis=0)
    safe = np.where(finite_mask, arr, 0.0)
    col_means = np.divide(safe.sum(axis=0), np.maximum(counts, 1),
                          out=np.zeros(n_assets), where=counts > 0)
    centered = np.where(finite_mask, arr - col_means[None, :], 0.0)
    insufficient = counts < 2
    if np.any(insufficient):
        centered[:, insufficient] = 0.0

    cov = (centered.T @ centered) / float(max(t_len - 1, 1))
    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov).copy()
    non_degen = diag > 1e-12
    if not np.any(non_degen):
        w_eq = np.full(n_assets, 1.0 / n_assets)
        return {"weights": w_eq, "effective_n": float(n_assets),
                "max_weight_actual": float(max(w_eq)),
                "cluster_order": list(range(n_assets)),
                "max_cluster_concentration": float(max(w_eq))}

    med_var = float(np.median(diag[non_degen]))
    for idx in np.where(~non_degen)[0]:
        cov[idx, :] = 0.0
        cov[:, idx] = 0.0
        cov[idx, idx] = med_var

    # 轻微对角收缩保证正定
    shrink = min(0.50, max(0.01, 0.5 * n_assets / (n_assets + t_len)))
    cov_s = (1.0 - shrink) * cov + shrink * np.diag(np.diag(cov))
    cov_s = 0.5 * (cov_s + cov_s.T)
    jitter = 1e-12 * max(med_var, 1.0)
    cov_s[np.arange(n_assets), np.arange(n_assets)] += jitter

    std_vec = np.sqrt(np.maximum(np.diag(cov_s), 1e-18))
    corr = cov_s / np.outer(std_vec, std_vec)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)

    condensed = ssd.squareform(dist, checks=False)
    link = sch.linkage(condensed, method=linkage_method)
    order = [int(i) for i in sch.leaves_list(link)]

    # 递归二分逆方差分配
    w = np.ones(n_assets, dtype=float)
    clusters = [order]
    while clusters:
        nxt = []
        for items in clusters:
            if len(items) <= 1:
                continue
            mid = len(items) // 2
            left, right = items[:mid], items[mid:]
            v_l = _cluster_variance(cov_s, left)
            v_r = _cluster_variance(cov_s, right)
            denom = v_l + v_r
            alpha = 0.5 if (denom <= 1e-18 or not math.isfinite(denom)) else 1.0 - v_l / denom
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            if len(left) > 1:
                nxt.append(left)
            if len(right) > 1:
                nxt.append(right)
        clusters = nxt

    w = _project_box_simplex(w, min_w, max_w)
    effective_n = float(1.0 / max(float(np.sum(w * w)), 1e-16))
    max_weight_actual = float(np.max(w))

    n_clusters = max(2, min(n_assets, int(round(math.sqrt(n_assets)))))
    labels = sch.fcluster(link, t=n_clusters, criterion="maxclust")
    max_conc = max(float(np.sum(w[labels == cid])) for cid in np.unique(labels))

    return {
        "weights": w,
        "effective_n": effective_n,
        "max_weight_actual": max_weight_actual,
        "cluster_order": order,
        "max_cluster_concentration": max_conc,
    }
