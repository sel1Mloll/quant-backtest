# A股量化回测系统

一个基于 Python 的 A 股量化回测系统，支持多种策略的回测与绩效评估。提供命令行和 Web 两种使用方式。

## 功能

- 通过 AkShare / 腾讯接口获取 A 股历史行情数据
- 内置 17 种交易策略：双均线交叉、布林带、RSI、MACD、成交量突破、动量、多因子、**缠论买点**，以及唐奇安通道突破、海龟（唐奇安+ATR）、KDJ、布林带突破、Dual Thrust、Z-Score 均值回归、肯特纳通道、MACD+RSI 共振
- **A股真实成交模拟**：T 日收盘信号 → T+1 开盘成交；佣金（万三，最低 5 元）、印花税（卖出 0.05%）、过户费（双边）、滑点；涨跌停买不进/卖不出、停牌、整手 100 股、T+1
- 支持仓位管理：固定比例、凯利公式、**波动率目标**、**Gârleanu-Pedersen 平滑调仓**
- **防过拟合验证**：DSR 缩水夏普、参数高原、CSCV/PBO、Purged Walk-Forward、因果性审计、PIT 日期护栏
- **组合层**：多标的记账引擎、A股 ETF 双动量轮动、波动率管理核心、HRP 风险平价
- 计算标准夏普 / 索提诺、最大回撤、Calmar 比率、单笔胜率 / 盈亏比 / 最大连亏
- 交互式 Web 仪表盘：K 线蜡烛图（MA5/10/20/60 + 成交量 + 买卖点标注）、净值曲线、回撤、滚动夏普、月度热力图、收益分布（红涨绿跌）

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 命令行模式
python main.py

# 3. Web 模式（推荐）
pip install flask
python webapp/app.py
# 浏览器自动打开 http://localhost:5000
```

Windows 用户也可以双击 `webapp/run.bat` 一键启动 Web 界面。

```bash
# 4. 防过拟合验证报告（参数高原 / Walk-Forward / PBO / DSR / 因果审计）
python scripts/run_validation.py                # 内置样本数据
python scripts/run_validation.py --symbol 600519  # 真实数据

# 5. ETF 组合回测（双动量 / 波动率管理核心 / HRP）
python scripts/run_etf_backtest.py              # 合成 ETF 数据离线演示
python scripts/run_etf_backtest.py --real       # 腾讯接口真实 ETF 数据
```

## 缠论买点统计回测

缠论买点是线段级背驰确认，信号稀疏（单只股票几年仅个位数）。用多股票
walk-forward 统计其后续收益，避免单票样本不足：

```bash
python -m backtest.chan_backtest --years 6                 # 默认 12 只大盘股
python -m backtest.chan_backtest --codes 600519,000001     # 指定股票
python -m backtest.chan_backtest --out outputs/chan.json   # 保存逐笔明细
```

逐根只用当日及之前数据重算缠论，买点「首次可见」时计入，统计其后
5/10/20 日收益与同期全样本基准对照，严格无前视。

## 项目结构

```
quant-backtest/
├── backtest/
│   ├── engine.py          # 旧回测引擎（close 向量化 / next_open A股记账两模式）
│   ├── orders.py          # 订单/成交/持仓对象（状态机、T+1 双账本）
│   ├── execution.py       # 撮合器：涨跌停/一字板/成交量限制/平方根冲击/K线内路径
│   ├── broker.py          # Broker：订单簿+现金/持仓账本+成交回报+拒单统计+分红送转
│   ├── event_engine.py    # 事件驱动订单引擎（on_bar 回调 / 信号适配 / OCO 保护单）
│   ├── cost_model.py      # A股成本模型：佣金(最低5元)+印花税(卖)+过户费+滑点
│   ├── a_share.py         # A股规则：涨跌停价/停牌/整手/T+1
│   ├── strategies.py      # 交易策略
│   ├── chan_engine.py     # 缠论108课核心（包含处理→分型→笔→线段→中枢→背驰→买卖点）
│   ├── chan_backtest.py   # 缠论买点 walk-forward 统计回测
│   ├── factors.py         # 多因子打分
│   ├── risk_manager.py    # 仓位管理（固定/凯利/波动率目标/GP平滑）
│   ├── rebalancer.py      # Gârleanu-Pedersen (2013) 平滑调仓闭式解
│   ├── portfolio.py       # HRP 层次风险平价权重
│   ├── etf_strategies.py  # A股 ETF：双动量 / 波动率管理核心 / HRP
│   ├── engine_multi.py    # 多标的组合记账引擎
│   ├── validation.py      # DSR / 参数高原 / CSCV-PBO / Purged WF / 因果审计
│   ├── pit_guard.py       # PIT 日期上限护栏 + 文件指纹
│   ├── data_fetcher.py    # 数据获取
│   ├── metrics.py         # 绩效评估与绘图
│   └── sample_data.csv    # 内置样本数据
├── scripts/
│   ├── run_validation.py  # 防过拟合验证报告生成器
│   ├── run_engine_upgrade.py # 旧引擎 vs 订单簿引擎对照报告
│   └── run_etf_backtest.py# ETF 组合回测
├── webapp/
│   ├── app.py             # Flask 后端 API
│   ├── templates/
│   │   └── index.html     # 前端仪表盘
│   └── run.bat            # Windows 一键启动
├── tests/                 # 单元测试（158 项）
├── outputs/               # 输出图表与交易记录
├── main.py                # 命令行入口
└── requirements.txt       # 依赖清单
```

## A股成交模型与成本（P1）

`BacktestEngine` 有两种成交模式：

| 模式 | 说明 | 何时启用 |
|---|---|---|
| `close` | 旧版向量化：T 日收盘出信号、按 T 日收盘价成交（偏乐观，仅版本对比 / 老单测兼容） | 默认 |
| `next_open` | 记账式：T 日收盘信号 → **T+1 开盘成交**，逐日现金/持仓记账 | 传入 `cost_model` 或 `a_share_rules=True` |

记账模式下的 A 股规则与费用：
- **涨跌停**：主板 10%、创业板/科创板 20%（含科创板 ETF 588xxx）、北交所 30%、ST 5%；涨停开盘买不进、跌停开盘卖不出，顺延次日重试
- **停牌**：开盘价无效或成交量为 0 当日不成交
- **整手**：买入向下取整 100 股；清仓可含零股
- **T+1**：当日买入当日不能卖
- **费用**：佣金万三、单笔最低 5 元；印花税 0.05% 仅卖出；过户费 0.001% 双边；滑点按比例作用于成交价；均按实际成交金额计算（半仓不再按全仓扣费）
- **止损**：收盘价较含费成本回撤超过阈值 → 次日开盘卖出；止损后保持空仓，直到出现新买入信号
- 交易明细含：日期 / 操作 / 价格 / 股数 / 金额 / 费用 / 盈亏 / 原因（信号买入、信号卖出、止损…），并汇总单笔胜率、盈亏比、最大连亏

## 订单簿撮合引擎（v0.5.0）

对标 backtrader / zipline-reloaded / RQAlpha / Qlib 的「订单 → 撮合 → 成交回报 → 记账」结构，
在旧记账引擎之外新增一套事件驱动、带订单生命周期的引擎：

| 维度 | 旧 `BacktestEngine` | 新 `OrderBacktestEngine` |
|------|--------------------|--------------------------|
| 决策接口 | 整段信号序列 | `on_bar(ctx)` 逐根回调，可下高级订单 |
| 订单类型 | 仅市价 | MARKET / LIMIT / STOP / STOP_LIMIT / TRAILING_STOP，DAY / GTC，OCO |
| 撮合时点 | T 日信号 → T+1 开盘固定价 | T 日收盘下单 → T+1 开盘由撮合器判定 |
| 涨跌停 | 涨停开盘买不进 / 跌停开盘卖不出 | 一字板硬封锁；开板可按涨停价成交；限价越界 DAY 单废单、GTC 条件单夹到区间边界 |
| 停牌 | 顺延 | 当日不成交，DAY 单作废 |
| 成交量限制 | 无 | `volume_limit_ratio`（默认 25%，RQAlpha 口径），超出部分部分成交或拒单 |
| 冲击成本 | 无 | `impact_coeff * sqrt(成交股数 / 当根成交量)`（Almgren 平方根模型） |
| K 线内路径 | 仅收盘止损 | STOP / TRAILING_STOP 优先于 LIMIT，同 bar 触及止盈止损按悲观口径先止损 |
| 账户 | 现金 + 股数标量 | Broker + Position 双账本（总量 / 可卖量 T+1 锁定） |
| 交易日志 | 事后生成 | 逐笔 Fill：滑点成本、冲击成本、订单类型、订单号；另有订单日志（状态 / 拒单原因） |
| 公司行为 | 无 | `apply_corporate_action` 支持现金分红与送转 |

```python
from backtest.event_engine import OrderBacktestEngine
from backtest.execution import MatchConfig

m, eq = OrderBacktestEngine(
    df,
    signals=strategy.generate_signals(df),   # 或传 strategy=EventStrategy 子类
    initial_capital=100000,
    code="601318",
    match_config=MatchConfig(volume_limit_ratio=0.25, impact_coeff=0.02),
    stop_loss=0.05, take_profit=0.10,        # 买入成交后自动挂 OCO（止损 STOP + 止盈 LIMIT，GTC）
).run()
```

事件策略写法：

```python
from backtest.event_engine import EventStrategy

class MyStrategy(EventStrategy):
    def on_bar(self, ctx):
        hist = ctx.history(20)                # 只包含 <= 当前 bar 的数据
        if ctx.position.qty == 0 and hist["close"].iloc[-1] > hist["close"].mean():
            ctx.buy()                         # qty=None 表示全仓意图
        elif ctx.position.qty > 0:
            ctx.sell()
```

对照报告：`python scripts/run_engine_upgrade.py` → `outputs/engine_upgrade_report.md`
（旧引擎 vs 默认撮合 vs 严格容量 5% vs 平方根冲击 0.05 vs OCO 止损5%/止盈10%，
附月度收益表、回撤区间修复、夏普 bootstrap 置信区间）。

扩展绩效指标（`backtest.metrics`）：`monthly_returns_table`、`drawdown_details`、
`rolling_sharpe`、`bootstrap_sharpe_ci`、`turnover_stats`。
Web 界面「撮合引擎」下拉选择 `账号记账撮合` 或 `订单簿撮合`，订单簿模式下支持止盈比例。

## Web 界面

左侧配置面板选择数据源、策略、参数和风控设置，点击「运行回测」即可看到：

- **KPI 卡片**：总收益率、年化收益率、基准收益率、超额收益、夏普比率、最大回撤、成交笔数等 19 项
- **K线与买卖点**：蜡烛图（红涨绿跌）+ MA5/MA10/MA20/MA60 + 成交量副图 + 买入（红上三角）/ 卖出（绿下三角）标记，滚轮缩放与滑块联动，悬浮显示当日 OHLC、涨跌幅、成交量与成交明细
- **净值曲线**：策略净值 vs 基准，支持缩放
- **回撤曲线**：实时最大回撤可视化
- **滚动夏普**：60 日滚动夏普比率趋势
- **月度热力图**：按年月展示收益率
- **收益分布**：直方图 + 正态拟合
- **交易记录**：完整买卖明细表

## 策略说明

| 策略 | 说明 |
|------|------|
| 双均线交叉 | 短期均线上穿长期均线买入，下穿卖出 |
| 布林带 | 价格触及下轨买入，触及上轨卖出 |
| RSI | RSI 低于超卖线买入，高于超买线卖出 |
| MACD | DIF 上穿 DEA 买入，下穿卖出 |
| 成交量突破 | 价格创新高 + 放量时买入 |
| 动量 | N 日收益率超过阈值时买入 |
| 多因子 | 基于动量、波动率、量价等因子综合打分 |
| 缠论买点 | 按《教你炒股票108课》逐根计算：包含处理→分型→笔→线段→中枢→背驰→一/二/三类买点，买点首次可见时买入，持有 N 日后卖出（`holding`/`warmup` 可调，严格无前视） |
| 唐奇安通道突破 | 最高价突破前 N 日最高价买入，收盘跌破前 M 日最低价卖出（`entry_window`/`exit_window`） |
| 海龟交易 | 唐奇安通道入场 + 10 日低点离场 + 最高收盘价回撤 2×ATR 跟踪止损（`entry`/`exit_window`/`atr_period`/`atr_mult`） |
| KDJ | K 在低位（≤50）上穿 D 买入，K 在高位（≥50）下穿 D 卖出（`n`/`k_smooth`/`d_smooth`） |
| 布林带突破 | 收盘上穿上轨买入，跌破中轨卖出（趋势版，与布林带均值回归相反） |
| Dual Thrust | 前 N 日震荡幅度构造上下轨：突破开盘价+k1×区间买入，跌破开盘价−k2×区间卖出（日线跳空多时默认 k1=k2=0.25） |
| Z-Score 均值回归 | (close−MA)/STD 低于 −entry 买入，高于 +exit 卖出 |
| 肯特纳通道 | EMA 中轨 ± mult×ATR，收盘上穿上轨买入，跌破中轨卖出 |
| MACD + RSI 共振 | MACD 金叉且 RSI 未超买时买入；MACD 死叉或 RSI 进入超卖区卖出 |
| 买入持有 | 基准策略，第一天买入后持有不动 |

## 回测指标

| 指标 | 说明 |
|------|------|
| 总收益率 | 回测期间总收益 |
| 年化收益率 | 几何年化；A股按 243 个交易日折算（`calculate_metrics` 默认 252，引擎传 243） |
| 年化波动率 | 日收益标准差 × sqrt(243) |
| 夏普比率 | 标准口径：(日收益均值 − 日无风险利率) / 日收益标准差 × sqrt(243)，无风险利率默认 2%/年 |
| 索提诺比率 | 分子同夏普；分母改为下行偏差（负收益平方均值的开方） |
| 最大回撤 | 净值从高点到低点的最大跌幅 |
| Calmar比率 | 年化收益率 / 最大回撤 |
| 日胜率 | 传入持仓序列时只统计**持仓日**（空仓日不计入）；否则统计全部交易日 |
| 单笔胜率 / 盈亏比 / 最大连亏 | 由卖出平仓记录的已实现盈亏汇总（记账模式） |
| 总交易费用 / 交易成本占比 | 实际费用合计 / 初始资金（记账模式） |

## 防过拟合验证（P2）

```python
from backtest.validation import (
    deflated_sharpe_ratio, score_parameter_plateau, scan_parameter_plateau,
    cscv_pbo, purged_walk_forward, causality_audit,
)
from backtest.pit_guard import check_dataframe_ceiling, OutOfRangeError

# 1) 缩水夏普：试了 12 次参数、400 个交易日，观测年化夏普 1.2 还有多少可信度
deflated_sharpe_ratio(1.2, n_obs=400, n_trials=12)   # A股默认 periods_per_year=243

# 2) 参数高原：最优档附近的夏普是否平坦（尖峰=过拟合）
scan_parameter_plateau(df, factory, {"short_window": [3, 5, 8], "long_window": [15, 20, 30]})

# 3) CSCV / PBO：多个候选策略收益矩阵，PBO 越高越像过拟合
cscv_pbo(returns_matrix, n_blocks=8, purge_bars=1, embargo_bars=1)

# 4) 训练选参 → 锁死 → 测试验证（带 purge / embargo）
wf = purged_walk_forward(df, factory, grid, n_splits=4, purge_bars=5, embargo_bars=5)

# 5) 因果性审计：对截断数据重跑，信号前缀必须与全量一致
causality_audit(MovingAverageCross(5, 20), df)

# 6) PIT 日期护栏：超过上限直接抛异常，不允许当作警告继续
check_dataframe_ceiling(df, "2024-12-31")
```

**怎么读结论（重要）**：
- `walk_forward` 里若 **训练/测试排名相关性为负** 或 **训练前 3 名在测试段全部为负**，说明没有稳定 alpha；事后挑出来「训练测试都稳」的那一档是数据窥探，只能算运气。
- `DSR` 的 `verdict` 为 `UNRELIABLE_OVERFIT` 时，考虑多次试验后结果不显著。
- `PBO >= 0.5` 时，样本内选出来的最好策略在样本外有超过一半概率掉到后半段。

## 组合层与 ETF 策略（P3）

| 组件 | 类 / 函数 | 说明 |
|---|---|---|
| 波动率目标仓位 | `VolTargetSizer(target_vol=0.20, vol_window=21)` | 权重 = min(1, 目标波动 / 过去 21 日年化波动)，滚动窗口无前视 |
| GP 平滑调仓 | `GPSmoothSizer(fee_bps_one_way=5)` / `smooth_weights_series` | Gârleanu-Pedersen 闭式解，把 0/1 开关改成渐进加减仓，降低换手成本 |
| HRP 风险平价 | `compute_hrp_weights(returns_window)` | 层次聚类 + 递归二分逆方差分配，不需要协方差求逆 |
| ETF 双动量 | `DualMomentumWeights` | 63/126/252 日综合动量排名 + 防守资产绝对动量 + 持有缓冲（keep_rank） |
| 波动率管理核心 | `VolManagedCoreWeights` | 选最强权益 ETF；超额收益为正才配权益，仓位按波动率缩放，其余配防守 ETF |
| 多标的引擎 | `MultiAssetBacktestEngine(data_dict, weight_fn, rebalance_every=5)` | T 日收盘目标权重 → T+1 开盘先卖后买；同一套成本与 A 股规则 |

```python
from backtest.engine_multi import MultiAssetBacktestEngine
from backtest.etf_strategies import VolManagedCoreWeights, A_SHARE_ETF_LIMITS
from backtest.cost_model import CostModel

eng = MultiAssetBacktestEngine(
    {"510300": df300, "510500": df500, "159915": df915, "511010": df_bond},
    VolManagedCoreWeights(equity_universe=("510300", "510500", "159915"),
                          defensive_universe=("511010",), cash_proxy="511010"),
    cost_model=CostModel(), a_share_rules=True,
    limit_pct_map=A_SHARE_ETF_LIMITS, rebalance_every=5,
)
metrics, benchmark = eng.run(100000)
```

注意：ETF 的 T+0 品种（跨境 / 债券 / 黄金 ETF）在本引擎里统一按 T+1 保守处理；ETF 池代码只是示例，可在参数里替换。

## 扩展

在 `backtest/strategies.py` 中添加自定义策略，继承 `BaseStrategy` 类并实现 `generate_signals` 方法即可：

```python
from backtest.strategies import BaseStrategy

class MyStrategy(BaseStrategy):
    def __init__(self):
        super().__init__(name="MyStrategy")

    def generate_signals(self, data):
        # data 包含 date, open, high, low, close, volume 列
        # 返回 pd.Series: 1=买入, -1=卖出, 0=持有
        signals = pd.Series(0, index=data.index)
        # ... 你的策略逻辑
        return signals
```
