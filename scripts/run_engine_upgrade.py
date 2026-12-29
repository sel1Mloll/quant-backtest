"""引擎升级对照：旧记账引擎 vs 新订单簿撮合引擎。

用同一份样例行情 + 同一信号，跑多档撮合假设，量化「撮合真实度」对结果的影响：
  1. 旧 BacktestEngine（next_open 记账，次日开盘固定价成交）
  2. 新 OrderBacktestEngine（默认：成交量参与率 25%，无冲击成本）
  3. 新引擎 + 严格容量（参与率 5%）
  4. 新引擎 + 平方根冲击成本（coeff=0.1）
  5. 新引擎 + OCO 止损 5% / 止盈 10%
输出：outputs/engine_upgrade_report.md（表格 + 月度收益 + 回撤区间 + 夏普置信区间）

用法: python scripts/run_engine_upgrade.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from backtest.cost_model import CostModel
from backtest.engine import BacktestEngine
from backtest.event_engine import OrderBacktestEngine
from backtest.execution import MatchConfig
from backtest.metrics import (
    bootstrap_sharpe_ci, drawdown_details, monthly_returns_table, turnover_stats,
)
from backtest.strategies import MovingAverageCross

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(ROOT, "outputs")
KEYS = ["总收益率", "年化收益率", "最大回撤", "夏普比率", "Calmar比率",
        "成交笔数", "总交易费用", "最终资金"]


def _row(name, m):
    return {"方案": name, **{k: m.get(k, "—") for k in KEYS}}


def main():
    data = pd.read_csv(os.path.join(ROOT, "backtest", "sample_data.csv"))
    data["date"] = pd.to_datetime(data["date"])
    strategy = MovingAverageCross(short_window=5, long_window=20)
    signals = strategy.generate_signals(data)
    cap = 100000.0
    cm = CostModel()

    rows = []
    curves = {}

    # 1) 旧记账引擎
    old = BacktestEngine(data, strategy, cost_model=CostModel(),
                         a_share_rules=True, code="601318", fill_mode="next_open")
    m_old, _ = old.run(cap)
    rows.append(_row("旧记账引擎（next_open）", m_old))
    curves["旧记账引擎"] = old.equity_curve

    # 2) 新订单引擎（默认）
    e2 = OrderBacktestEngine(data, signals=signals, cost_model=cm,
                             code="601318", initial_capital=cap)
    m2, eq2 = e2.run()
    rows.append(_row("新订单引擎（默认 25% 参与率）", m2))
    curves["新订单引擎"] = eq2

    # 3) 新引擎 + 严格容量
    cfg3 = MatchConfig(volume_limit_ratio=0.05, lot_size=100)
    e3 = OrderBacktestEngine(data, signals=signals, cost_model=cm,
                             code="601318", initial_capital=cap, match_config=cfg3)
    m3, eq3 = e3.run()
    rows.append(_row("新引擎 + 容量限制 5%", m3))
    curves["容量5%"] = eq3

    # 4) 新引擎 + 平方根冲击成本
    cfg4 = MatchConfig(volume_limit_ratio=0.25, impact_coeff=0.05, lot_size=100)
    e4 = OrderBacktestEngine(data, signals=signals, cost_model=cm,
                             code="601318", initial_capital=cap, match_config=cfg4)
    m4, eq4 = e4.run()
    rows.append(_row("新引擎 + 平方根冲击 0.05", m4))
    curves["冲击0.05"] = eq4

    # 5) 新引擎 + OCO 止损 5% / 止盈 10%
    e5 = OrderBacktestEngine(data, signals=signals, cost_model=cm,
                             code="601318", initial_capital=cap,
                             stop_loss=0.05, take_profit=0.10)
    m5, eq5 = e5.run()
    rows.append(_row("新引擎 + 止损5%/止盈10%", m5))
    curves["止损止盈"] = eq5

    table = pd.DataFrame(rows)

    lines = []
    lines.append("# 引擎升级对照报告\n")
    lines.append("数据：`backtest/sample_data.csv`（2024-01-01 → 2025-05-14，500 根日线）  ")
    lines.append("策略：`MovingAverageCross(5, 20)`，初始资金 ¥100,000，成本 = 佣金万三(最低5元) + 印花税卖0.05% + 过户费0.001%\n")
    lines.append("## 1. 各撮合方案绩效对照\n")
    lines.append(table.to_string(index=False))
    lines.append("\n### 方案说明\n")
    lines.append("- **旧记账引擎**：T 日信号 → T+1 开盘固定价成交；只有收盘价止损；无成交量/冲击约束。")
    lines.append("- **新订单引擎**：事件驱动 + 订单簿；涨跌停开盘封锁、一字板、停牌、整手、T+1 双账本，默认单根 K 线最多吃掉 25% 成交量。")
    lines.append("- **容量限制 5%**：模拟小盘股/大资金，单根 K 线最多成交 5% 成交量，超出部分 DAY 单作废。")
    lines.append("- **平方根冲击 0.05**：`impact = 0.05 × sqrt(成交股数 / 当根成交量)`，按比例恶化成交价（经验值 0.01~0.05，对应日波动 2%、Almgren 常数 k=0.5~1）。")
    lines.append("- **止损5%/止盈10%**：买入成交后自动挂 OCO 保护单（STOP 止损 / LIMIT 止盈，GTC）；同一根 K 线同时触及时按悲观口径先成交止损。\n")

    # 细节：新引擎订单/拒单
    lines.append("## 2. 新订单引擎订单与拒单统计\n")
    orders = e2.get_order_log()
    lines.append(f"- 委托总数：{len(orders)}，成交：{int((orders['状态'] == 'FILLED').sum()) if len(orders) else 0}，拒单：{int((orders['状态'] == 'REJECTED').sum()) if len(orders) else 0}")
    lines.append(f"- 拒单原因统计：{e2.reject_stats if e2.reject_stats else '无'}")
    ts = turnover_stats(e2.get_trade_log(), avg_equity=float(eq2.mean()))
    if ts:
        lines.append(f"- 换手与成本：总成交额 ¥{ts['总成交额']:,.0f}，双边换手 {ts.get('双边换手倍数', 0):.2f} 倍，总费用 ¥{ts['总费用']:,.2f}\n")

    # 回撤与夏普置信区间
    dd = drawdown_details(eq2)
    ci = bootstrap_sharpe_ci(eq2.pct_change().dropna(), n_boot=500, seed=42)
    lines.append("## 3. 新订单引擎风险画像\n")
    lines.append("| 指标 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 最大回撤 | {dd['最大回撤']:.2%} |")
    lines.append(f"| 峰值日 | {str(dd['峰值日'])[:10]} |")
    lines.append(f"| 谷底日 | {str(dd['谷底日'])[:10]} |")
    lines.append(f"| 修复日 | {str(dd['修复日'])[:10] if dd['修复日'] is not None else '尚未修复'} |")
    lines.append(f"| 最长水下天数 | {dd['最长水下天数']} |")
    lines.append(f"| 回撤次数 | {dd['回撤次数']} |")
    lines.append(f"| 夏普 95% bootstrap 区间 | [{ci['low']:.2f}, {ci['high']:.2f}]（点估计 {ci['sharpe']:.2f}，P(正)={ci['p_positive']:.1%}） |\n")

    lines.append("## 4. 新订单引擎月度收益表\n")
    monthly = monthly_returns_table(eq2)
    if len(monthly) > 0:
        lines.append(monthly.map(lambda v: f"{v:.2%}" if pd.notna(v) else "").to_string())
    lines.append("")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_md = os.path.join(OUT_DIR, "engine_upgrade_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("=" * 96)
    print(table.to_string(index=False))
    print("-" * 96)
    print("新引擎拒单统计:", e2.reject_stats or "无")
    print("旧引擎 skipped:", getattr(old, "skipped", None))
    print(f"报告已写入: {out_md}")
    return table


if __name__ == "__main__":
    main()
