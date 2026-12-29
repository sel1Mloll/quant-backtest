"""防过拟合验证脚本：参数高原 / CSCV-PBO / Purged Walk-Forward / DSR / 因果审计

用法：
    python scripts/run_validation.py                      # 用内置样本数据
    python scripts/run_validation.py --symbol 600519       # 拉真实数据（腾讯接口）
    python scripts/run_validation.py --with-chan           # 把缠论也纳入（较慢）
    python scripts/run_validation.py --out outputs/validation_report.md

产出：
    outputs/validation_report.md / validation_report.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from contextlib import redirect_stdout
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backtest.cost_model import CostModel
from backtest.data_fetcher import DataFetcher
from backtest.engine import BacktestEngine
from backtest.strategies import (
    MovingAverageCross, MACDStrategy, RSIStrategy, BollingerBands,
    MomentumStrategy, VolumeBreakout, BuyAndHold, ChanStrategy,
)
from backtest.validation import (
    cscv_pbo, purged_walk_forward, scan_parameter_plateau, causality_audit, deflated_sharpe_ratio,
)

FAMILIES = [
    {
        "key": "ma_cross",
        "label": "双均线交叉",
        "factory": lambda short_window, long_window: MovingAverageCross(short_window, long_window),
        "grid": {"short_window": [3, 5, 8], "long_window": [15, 20, 30]},
        "base": lambda: MovingAverageCross(5, 20),
    },
    {
        "key": "macd",
        "label": "MACD",
        "factory": lambda fast, slow, signal: MACDStrategy(fast, slow, signal),
        "grid": {"fast": [8, 12], "slow": [20, 26], "signal": [6, 9]},
        "base": lambda: MACDStrategy(),
    },
    {
        "key": "rsi",
        "label": "RSI",
        "factory": lambda period, oversold, overbought: RSIStrategy(period, oversold, overbought),
        "grid": {"period": [6, 14], "oversold": [25, 30], "overbought": [70, 75]},
        "base": lambda: RSIStrategy(),
    },
    {
        "key": "bollinger",
        "label": "布林带",
        "factory": lambda window, num_std: BollingerBands(window, num_std),
        "grid": {"window": [15, 20, 26], "num_std": [1.5, 2.0, 2.5]},
        "base": lambda: BollingerBands(),
    },
    {
        "key": "momentum",
        "label": "动量",
        "factory": lambda lookback, threshold: MomentumStrategy(lookback, threshold),
        "grid": {"lookback": [10, 20, 30], "threshold": [0.03, 0.05, 0.08]},
        "base": lambda: MomentumStrategy(),
    },
    {
        "key": "volume_breakout",
        "label": "成交量突破",
        "factory": lambda lookback, volume_ratio: VolumeBreakout(lookback, volume_ratio),
        "grid": {"lookback": [10, 20], "volume_ratio": [1.2, 1.5, 2.0]},
        "base": lambda: VolumeBreakout(),
    },
]


def load_data(args):
    fetcher = DataFetcher()
    if args.symbol:
        buf = io.StringIO()
        with redirect_stdout(buf):
            df = fetcher.get_stock_daily_tx(args.symbol, start_date=args.start_date)
        return df, f"{args.symbol}（腾讯接口）"
    with redirect_stdout(io.StringIO()):
        df = fetcher.load_sample_data()
    if "volume" not in df.columns and "amount" in df.columns:
        df["volume"] = df["amount"]
    return df, "内置样本数据"


def fmt(v, digits=2, pct=False):
    if v is None:
        return "—"
    if isinstance(v, float) and (np.isnan(v)):
        return "—"
    if isinstance(v, str):
        return v
    if pct:
        return f"{v * 100:.{digits}f}%"
    return f"{v:.{digits}f}"


def run(args):
    df, data_label = load_data(args)
    if len(df) < 120:
        raise SystemExit(f"数据太少（{len(df)} 行），至少需要 120 行")
    if "volume" not in df.columns and "amount" in df.columns:
        df["volume"] = df["amount"]

    cm = CostModel(commission_rate=0.0003, min_commission=5.0, stamp_duty=0.0005,
                   transfer_fee=0.00001, slippage=args.slippage)
    kw = dict(cost_model=cm, a_share_rules=True, code=args.symbol or "600519")

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data": data_label,
        "rows": int(len(df)),
        "start": str(df["date"].iloc[0])[:10],
        "end": str(df["date"].iloc[-1])[:10],
        "cost": {
            "commission_rate": cm.commission_rate, "min_commission": cm.min_commission,
            "stamp_duty": cm.stamp_duty, "transfer_fee": cm.transfer_fee, "slippage": cm.slippage,
        },
        "causality": [],
        "pbo": None,
        "families": {},
    }

    # 1) 因果性审计
    strategies_for_audit = [f["base"]() for f in FAMILIES] + [BuyAndHold()]
    if args.with_chan:
        strategies_for_audit.append(ChanStrategy(holding=20, warmup=60))
    print("== 1. 因果性审计（截断重跑，信号前缀必须一致） ==")
    for s in strategies_for_audit:
        res = causality_audit(s, df, n_checks=6)
        report["causality"].append(res)
        print(f"  {res['strategy']:22s} {res['verdict']}")
    if args.with_chan:
        chan_res = causality_audit(ChanStrategy(holding=20, warmup=60), df, n_checks=3,
                                   strategy_factory=lambda: ChanStrategy(holding=20, warmup=60))
        report["causality"].append(chan_res)
        print(f"  {chan_res['strategy']:22s} {chan_res['verdict']}")

    # 2) CSCV / PBO：候选策略集（同一数据上的多个默认策略）
    print("\n== 2. CSCV / PBO（多策略收益矩阵） ==")
    rets_cols = []
    names = []
    for s in [f["base"]() for f in FAMILIES]:
        engine = BacktestEngine(df, s, **kw)
        engine.run(100000.0)
        rets_cols.append(engine.equity_curve.pct_change().fillna(0.0).values)
        names.append(s.name)
    matrix = np.column_stack(rets_cols)
    pbo = cscv_pbo(matrix, n_blocks=8, purge_bars=1, embargo_bars=1)
    pbo["strategies"] = names
    report["pbo"] = pbo
    if pbo.get("ok"):
        print(f"  PBO={pbo['pbo']:.3f} ({pbo['verdict']})  IS最优中位夏普={pbo['median_is_best_sharpe']}  OOS中位夏普={pbo['median_oos_selected_sharpe']}  切分={pbo['n_splits']}")
    else:
        print(f"  失败: {pbo.get('error')}")

    # 3) 各策略族：参数高原 + purged walk-forward
    print("\n== 3. 参数高原 + Purged Walk-Forward ==")
    for fam in FAMILIES:
        print(f"\n-- {fam['label']} --")
        plateau = scan_parameter_plateau(df, fam["factory"], fam["grid"], engine_kwargs=kw)
        wf = purged_walk_forward(
            df, fam["factory"], fam["grid"], n_splits=args.splits,
            purge_bars=args.purge, embargo_bars=args.embargo, engine_kwargs=kw,
            min_train_bars=60,
        )
        fam_out = {
            "label": fam["label"],
            "grid": fam["grid"],
            "plateau": plateau.get("plateau"),
            "best_in_sample": plateau.get("best"),
            "median_in_sample_sharpe": plateau.get("median_metric"),
            "positive_param_ratio": plateau.get("positive_ratio"),
            "walk_forward": wf,
        }
        report["families"][fam["key"]] = fam_out

        p = plateau.get("plateau") or {}
        print(f"  参数高原: {p.get('status')} score={p.get('plateau_score')} "
              f"最优样本内夏普={fmt(plateau.get('best_metric'), 3)} "
              f"中位={fmt(plateau.get('median_metric'), 3)} 正夏普参数占比={fmt(plateau.get('positive_ratio'), 3, pct=True)}")
        if wf.get("ok"):
            print(f"  Walk-Forward: {wf['n_folds']} 折 | OOS 夏普={wf['oos_sharpe']} 收益={wf['oos_total_return']} "
                  f"回撤={wf['oos_max_drawdown']} | 训练/测试排名相关性={fmt(wf['is_oos_rank_corr_mean'], 3)} "
                  f"| 训练前3测试为正比例={fmt(wf['top3_positive_rate'], 3, pct=True)} | DSR={fmt(wf['dsr']['dsr_prob'], 3)} | {wf['verdict']}")
        else:
            print(f"  Walk-Forward 失败: {wf.get('error')}")

    # 4) 汇总结论
    n_ok_causal = sum(1 for c in report["causality"] if c["ok"])
    pbo_val = pbo.get("pbo") if pbo.get("ok") else None
    lines = []
    lines.append(f"# 防过拟合验证报告\n")
    lines.append(f"- 生成时间：{report['generated_at']}")
    lines.append(f"- 数据：{data_label}，{report['start']} ~ {report['end']}，共 {report['rows']} 行")
    lines.append(f"- 成交模型：T日收盘信号 → T+1开盘成交；A股规则（涨跌停/停牌/整手/T+1）")
    lines.append(f"- 成本：佣金 {cm.commission_rate:.4%}（最低 {cm.min_commission} 元）、印花税 {cm.stamp_duty:.3%}（卖）、过户费 {cm.transfer_fee:.5%}（双边）、滑点 {cm.slippage:.2%}\n")

    lines.append("## 1. 因果性审计（截断重跑前缀一致）\n")
    lines.append("| 策略 | 结论 | 不一致点 |")
    lines.append("|---|---|---|")
    for c in report["causality"]:
        lines.append(f"| {c['strategy']} | {c['verdict']} | {len(c.get('mismatches', []))} |")
    lines.append(f"\n通过 {n_ok_causal}/{len(report['causality'])}。\n")

    lines.append("## 2. CSCV / PBO\n")
    if pbo.get("ok"):
        lines.append(f"- PBO = **{pbo['pbo']:.3f}**（{pbo['verdict']}，PBO 是「样本内最优在样本外跌到后半段」的概率，越高越像过拟合）")
        lines.append(f"- 切分次数 {pbo['n_splits']}，候选策略 {pbo['n_strategies']} 个，样本内最优中位夏普 {pbo['median_is_best_sharpe']}，样本外中位夏普 {pbo['median_oos_selected_sharpe']}")
        lines.append(f"- 候选：{', '.join(pbo['strategies'])}\n")
    else:
        lines.append(f"失败：{pbo.get('error')}\n")

    lines.append("## 3. 各策略族：参数高原 + Purged Walk-Forward\n")
    lines.append("| 策略 | 参数高原 | 高原分 | 样本内最优夏普 | 样本内中位夏普 | 正夏普参数占比 | OOS 夏普 | OOS 收益 | OOS 回撤 | 训练/测试排名相关性 | 训练前3测试为正 | DSR 概率 | 结论 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, fo in report["families"].items():
        p = fo.get("plateau") or {}
        wf = fo.get("walk_forward") or {}
        if wf.get("ok"):
            lines.append(
                f"| {fo['label']} | {p.get('status', '—')} | {p.get('plateau_score', '—')} | "
                f"{fmt(plateau_best(fo), 3)} | {fmt(fo.get('median_in_sample_sharpe'), 3)} | "
                f"{fmt(fo.get('positive_param_ratio'), 3, pct=True)} | {wf.get('oos_sharpe')} | "
                f"{wf.get('oos_total_return')} | {wf.get('oos_max_drawdown')} | "
                f"{fmt(wf.get('is_oos_rank_corr_mean'), 3)} | {fmt(wf.get('top3_positive_rate'), 3, pct=True)} | "
                f"{fmt(wf.get('dsr', {}).get('dsr_prob'), 3)} | {wf.get('verdict')} |"
            )
        else:
            lines.append(f"| {fo['label']} | {p.get('status', '—')} | {p.get('plateau_score', '—')} | 失败 | — | — | — | — | — | — | — | — | — |")
    lines.append("")

    lines.append("## 4. 各策略族逐折明细\n")
    for key, fo in report["families"].items():
        wf = fo.get("walk_forward") or {}
        if not wf.get("ok"):
            continue
        lines.append(f"### {fo['label']}\n")
        lines.append("| 折 | 训练区间 | 测试区间 | 选参 | 训练夏普 | 测试夏普 | 测试收益 | 排名相关性 | 训练前3测试为正 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for f in wf["folds"]:
            params = ", ".join(f"{k}={v}" for k, v in f["best_params"].items())
            lines.append(
                f"| {f['fold']} | {f['train_start']}~{f['train_end']} | {f['test_start']}~{f['test_end']} | "
                f"{params} | {f.get('train_metric')} | {f.get('test_metric')} | {f.get('test_total_return')} | "
                f"{f.get('rank_corr', '—')} | {f.get('top_positive')}/{f.get('n_combos')} 中的前 3 |"
            )
        lines.append("")

    lines.append("## 5. 怎么读这份报告\n")
    lines.append("- **参数高原**：80 分以上说明最优档附近一片都好（稳健）；低于 60 分说明只有尖峰最优，多半是调出来的。")
    lines.append("- **排名相关性**：若为负或接近 0，说明「训练段选出来的好参数」在测试段并不好，选参没有稳定 alpha。")
    lines.append("- **训练前 3 测试为正比例**：训练前几名到了测试段还有几个赚钱；接近 50% 就是随机。")
    lines.append("- **DSR**：已按总试验次数（参数数 × 折数）缩水；`UNRELIABLE_OVERFIT` 表示考虑多次试验后不显著。")
    lines.append("- 报告只描述「这段数据上有没有稳定 alpha」，不是买入建议；单票样本数据只有几百根 K 线，统计力本来就有限。\n")

    report["summary"] = {
        "n_families": len(report["families"]),
        "n_causal_ok": n_ok_causal,
        "pbo": pbo_val,
        "walk_forward_verdicts": {
            k: (v.get("walk_forward") or {}).get("verdict") for k, v in report["families"].items()
        },
    }

    out_md = args.out or os.path.join(ROOT, "outputs", "validation_report.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    out_json = os.path.splitext(out_md)[0] + ".json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    print(f"\n报告已写入：{out_md}\nJSON：{out_json}")
    return report


def plateau_best(fo):
    b = fo.get("best_in_sample") or {}
    return b.get("metric")


def main():
    ap = argparse.ArgumentParser(description="A股量化回测防过拟合验证")
    ap.add_argument("--symbol", default=None, help="股票代码（如 600519），不传用内置样本")
    ap.add_argument("--start-date", default=None, help="起始日期 YYYYMMDD（真实数据用）")
    ap.add_argument("--splits", type=int, default=4)
    ap.add_argument("--purge", type=int, default=5)
    ap.add_argument("--embargo", type=int, default=5)
    ap.add_argument("--slippage", type=float, default=0.0005)
    ap.add_argument("--with-chan", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
