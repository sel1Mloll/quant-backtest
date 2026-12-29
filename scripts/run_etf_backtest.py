"""A股 ETF 组合策略回测示例：双动量 / 波动率管理核心 / HRP

用法：
    python scripts/run_etf_backtest.py                # 合成 ETF 数据（离线演示）
    python scripts/run_etf_backtest.py --real         # 拉真实 ETF 数据（腾讯接口）

输出：
    outputs/etf_backtest_report.md / etf_backtest_report.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backtest.cost_model import CostModel
from backtest.data_fetcher import DataFetcher
from backtest.engine_multi import MultiAssetBacktestEngine
from backtest.etf_strategies import (
    A_SHARE_EQUITY_ETFS, A_SHARE_DEFENSIVE_ETFS, A_SHARE_ETF_UNIVERSE,
    A_SHARE_ETF_LIMITS, DualMomentumWeights, VolManagedCoreWeights, HRPWeights,
)


def synthetic_etf_data(symbols, n=820, seed=2024) -> dict:
    """生成有相关性的多资产日线（带牛熊切换），仅用于离线演示"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n)
    # 市场因子：前 250 天涨、后 300 天震荡下跌、再 270 天回升
    mkt = np.zeros(n)
    mkt[:250] = rng.normal(0.0007, 0.011, 250)
    mkt[250:550] = rng.normal(-0.0006, 0.015, 300)
    mkt[550:] = rng.normal(0.0006, 0.012, 270)
    betas = {"510300": 1.0, "510500": 1.15, "159915": 1.35, "588000": 1.5,
             "518880": -0.15, "511010": 0.02, "511260": 0.06}
    drifts = {"510300": 0.00015, "510500": 0.0002, "159915": 0.00025, "588000": 0.0003,
              "518880": 0.0002, "511010": 0.00008, "511260": 0.0001}
    vols = {"510300": 0.009, "510500": 0.011, "159915": 0.014, "588000": 0.017,
            "518880": 0.008, "511010": 0.0015, "511260": 0.0035}
    base = {"510300": 4.0, "510500": 6.0, "159915": 2.5, "588000": 1.2,
            "518880": 3.8, "511010": 100.0, "511260": 100.0}
    out = {}
    for s in symbols:
        b = betas.get(s, 1.0)
        rets = b * mkt + drifts.get(s, 0.0) + rng.normal(0, vols.get(s, 0.01), n)
        closes = base.get(s, 10.0) * np.cumprod(1 + rets)
        opens = closes * (1 + rng.normal(0, 0.0015, n))
        out[s] = pd.DataFrame({
            "date": dates, "open": opens,
            "high": np.maximum(opens, closes) * 1.005,
            "low": np.minimum(opens, closes) * 0.995,
            "close": closes,
            "volume": rng.integers(5e7, 2e8, n).astype(float),
        })
    return out


def real_etf_data(symbols, start_date="20200101"):
    fetcher = DataFetcher()
    out = {}
    for s in symbols:
        with redirect_stdout(io.StringIO()):
            df = fetcher.get_stock_daily_tx(s, start_date=start_date)
        if "volume" not in df.columns and "amount" in df.columns:
            df["volume"] = df["amount"]
        out[s] = df
    return out


def run(args):
    symbols = list(A_SHARE_ETF_UNIVERSE)
    if args.real:
        data = real_etf_data(symbols, args.start_date)
        source = "腾讯接口真实 ETF 日线"
    else:
        data = synthetic_etf_data(symbols)
        source = "合成 ETF 数据（离线演示）"

    n_rows = min(len(df) for df in data.values())

    cm = CostModel(commission_rate=0.0003, min_commission=5.0, stamp_duty=0.0005,
                   transfer_fee=0.00001, slippage=args.slippage)
    common = dict(cost_model=cm, a_share_rules=True, initial_capital=100000.0,
                  limit_pct_map=A_SHARE_ETF_LIMITS, lot_size=100)

    cases = [
        ("双动量轮动", DualMomentumWeights(top_k=2, keep_rank=3), 5),
        ("波动率管理核心", VolManagedCoreWeights(target_vol=0.20, vol_window=21), 5),
        ("HRP 风险平价", HRPWeights(universe=tuple(symbols), lookback=126), 21),
    ]

    results = {}
    lines = ["# A股 ETF 组合回测报告\n"]
    lines.append(f"- 数据来源：{source}，{n_rows} 根日线（约 {n_rows/243:.1f} 年）")
    lines.append(f"- 标的：{', '.join(symbols)}")
    lines.append(f"- 成本：佣金 {cm.commission_rate:.4%}（最低 {cm.min_commission} 元）、印花税 {cm.stamp_duty:.3%}（卖）、过户费 {cm.transfer_fee:.5%}（双边）、滑点 {cm.slippage:.2%}")
    lines.append("- 成交：T 日收盘算目标权重 → T+1 开盘调仓；A股规则（涨跌停/停牌/整手/T+1）")
    lines.append("- 提醒：合成数据只用于验证引擎与流程，不代表任何真实收益；真实数据请加 `--real`\n")
    lines.append("| 策略 | 调仓频率 | 总收益 | 年化 | 夏普 | 最大回撤 | 日胜率 | 成交笔数 | 总费用 | 单笔胜率 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")

    for label, wfn, every in cases:
        eng = MultiAssetBacktestEngine(data, wfn, rebalance_every=every, **common)
        metrics, bench = eng.run(100000.0)
        results[label] = {
            "metrics": metrics,
            "rebalance_every": every,
            "trades": int(len(eng.get_trade_log())),
            "benchmark_total_return": f"{(bench.iloc[-1]/bench.iloc[0]-1):.2%}",
        }
        print(f"\n== {label}（每 {every} 日调仓）==")
        for k in ("总收益率", "年化收益率", "夏普比率", "最大回撤", "日胜率",
                  "成交笔数", "总交易费用", "单笔胜率", "盈亏比", "调仓次数"):
            if k in metrics:
                print(f"  {k}: {metrics[k]}")
        lines.append(
            f"| {label} | 每 {every} 日 | {metrics.get('总收益率', '—')} | {metrics.get('年化收益率', '—')} | "
            f"{metrics.get('夏普比率', '—')} | {metrics.get('最大回撤', '—')} | {metrics.get('日胜率', '—')} | "
            f"{metrics.get('成交笔数', 0)} | {metrics.get('总交易费用', '—')} | {metrics.get('单笔胜率', '—')} |"
        )

    eq_bench = None
    lines.append("\n## 说明\n")
    lines.append("- **双动量**：风险 ETF 按 63/126/252 日综合动量排名，只买绝对动量高于防守资产的前 top_k 名，其余配国债 ETF；持有排名在 keep_rank 内可继续保留（缓冲，降低换手）。")
    lines.append("- **波动率管理核心**：选动量最强的权益 ETF，若 12 个月超额收益为正，仓位 = min(1, 20% / 近 21 日年化波动)，否则切到防守 ETF。")
    lines.append("- **HRP**：用过去 126 日收益做层次风险平价，不依赖协方差矩阵求逆；每 21 日重算一次权重。")
    lines.append("- 合成数据包含牛熊切换但不存在「真实可赚的 alpha」，本报告用于检查引擎是否按规则成交、扣费与风控，不构成投资建议。\n")

    out_md = args.out or os.path.join(ROOT, "outputs", "etf_backtest_report.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    out_json = os.path.splitext(out_md)[0] + ".json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"source": source, "symbols": symbols, "results": results}, fh,
                  ensure_ascii=False, indent=2, default=str)
    print(f"\n报告已写入：{out_md}")
    return results


def main():
    ap = argparse.ArgumentParser(description="A股 ETF 组合策略回测")
    ap.add_argument("--real", action="store_true", help="拉真实 ETF 数据（腾讯接口）")
    ap.add_argument("--start-date", default="20200101")
    ap.add_argument("--slippage", type=float, default=0.0005)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
