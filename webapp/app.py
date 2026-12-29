"""A股量化回测系统 - Web应用后端"""

import sys
import os
import io
from contextlib import redirect_stdout

# 将项目根目录加入 Python 路径，以便导入 backtest 包
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np

from backtest.data_fetcher import DataFetcher
from backtest.strategies import (
    MovingAverageCross, MomentumStrategy, BuyAndHold,
    BollingerBands, RSIStrategy, MACDStrategy, VolumeBreakout, ChanStrategy,
    DonchianBreakout, KDJStrategy, BollingerBreakout, DualThrustStrategy,
    ZScoreReversion, KeltnerChannel, MACDRSIStrategy, TurtleATR,
)
from backtest.engine import BacktestEngine
from backtest.factors import FactorStrategy
from backtest.risk_manager import FixedRatioSizer, KellySizer, VolTargetSizer, GPSmoothSizer
from backtest.cost_model import CostModel

app = Flask(__name__)


# ── 路由 ──────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/backtest', methods=['POST'])
def api_backtest():
    """运行回测并返回 JSON 结果"""
    try:
        config = request.json
        df = _fetch_data(config)
        strategy = _create_strategy(config.get('strategy', 'ma_cross'), config.get('params', {}))
        risk_cfg = config.get('risk', {})
        risk_manager = _create_risk_manager(risk_cfg)

        initial_capital = config.get('initial_capital', 100000)
        cost_model = CostModel(
            commission_rate=float(risk_cfg.get('commission', 0) or 0) or 0.0003,
            slippage=float(risk_cfg.get('slippage', 0) or 0),
        )
        engine_mode = config.get('engine_mode', 'accounting')
        if engine_mode == 'order':
            # 订单簿撮合引擎：涨跌停 / 一字板 / 停牌 / 成交量限制 / T+1 双账本；
            # 止损止盈为买入成交后挂出的 OCO 保护单（STOP + LIMIT，GTC）
            from backtest.event_engine import OrderBacktestEngine
            signals = strategy.generate_signals(df)
            engine = OrderBacktestEngine(
                df, signals=signals, initial_capital=float(initial_capital),
                cost_model=cost_model, code=config.get('symbol'),
                a_share_rules=bool(config.get('a_share_rules', True)),
                stop_loss=float(risk_cfg.get('stop_loss', 0) or 0),
                take_profit=float(risk_cfg.get('take_profit', 0) or 0),
            )
            metrics, _eq = engine.run()
            closes = df['close'].astype(float).values
            bench_idx = pd.to_datetime(df['date'])
            benchmark = pd.Series(closes / closes[0] * float(initial_capital), index=bench_idx)
        else:
            engine = BacktestEngine(
                df, strategy,
                commission_rate=risk_cfg.get('commission', 0),
                slippage=risk_cfg.get('slippage', 0),
                stop_loss=risk_cfg.get('stop_loss', 0),
                risk_manager=risk_manager,
                cost_model=cost_model,
                a_share_rules=bool(config.get('a_share_rules', True)),
                code=config.get('symbol'),
                fill_mode=config.get('fill_mode', 'next_open'),
            )
            metrics, benchmark = engine.run(initial_capital=initial_capital)

        equity = engine.equity_curve
        trades_df = engine.get_trade_log()

        daily_ret = equity.pct_change().dropna()
        cum_max = equity.cummax()
        drawdown = (equity - cum_max) / cum_max

        rolling_sr = daily_ret.rolling(60).mean() / daily_ret.rolling(60).std() * np.sqrt(252)

        monthly_ret = daily_ret.resample('ME').apply(lambda x: (1 + x).prod() - 1)
        years = sorted(set(monthly_ret.index.year))
        monthly_data = []
        for year in years:
            for month in range(1, 13):
                mask = (monthly_ret.index.year == year) & (monthly_ret.index.month == month)
                vals = monthly_ret[mask]
                if len(vals) > 0 and not np.isnan(vals.iloc[0]):
                    monthly_data.append([month - 1, years.index(year), round(float(vals.iloc[0]), 4)])

        hist_counts, hist_bins = np.histogram(daily_ret, bins=50, density=True)

        trades = []
        if len(trades_df) > 0:
            for _, row in trades_df.iterrows():
                d = row['日期'] if '日期' in trades_df.columns else row.iloc[0]
                item = {
                    'date': d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d),
                    'action': str(row['操作']) if '操作' in trades_df.columns else str(row.iloc[1]),
                    'price': round(float(row['价格'] if '价格' in trades_df.columns else row.iloc[2]), 2),
                }
                for col, key in (('股数', 'shares'), ('金额', 'amount'), ('费用', 'fee'),
                                 ('盈亏', 'pnl'), ('原因', 'reason')):
                    if col in trades_df.columns:
                        v = row[col]
                        item[key] = None if (isinstance(v, float) and np.isnan(v)) else (
                            round(float(v), 2) if isinstance(v, (int, float, np.floating)) else str(v))
                trades.append(item)

        dates = [d.strftime('%Y-%m-%d') for d in equity.index]

        # 基准与超额收益（买入持有对比）
        try:
            strat_total = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
            bench_total = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1.0)
            metrics['基准收益率'] = f'{bench_total:.2%}'
            metrics['超额收益'] = f'{strat_total - bench_total:.2%}'
        except Exception:
            pass

        kline = _build_kline(df)
        result = {
            'success': True,
            'strategy_name': strategy.name,
            'metrics': metrics,
            'equity_curve': {
                'dates': dates,
                'values': [round(float(v), 2) for v in equity.values],
                'benchmark': [round(float(v), 2) for v in benchmark.values],
            },
            'drawdown': {
                'dates': dates,
                'values': [round(float(v), 4) for v in drawdown.values],
            },
            'daily_returns': {
                'dates': dates[1:],
                'values': [round(float(v), 4) for v in daily_ret.values],
            },
            'rolling_sharpe': {
                'dates': [d.strftime('%Y-%m-%d') for d in rolling_sr.dropna().index],
                'values': [round(float(v), 2) for v in rolling_sr.dropna().values],
            },
            'monthly_returns': {
                'years': years,
                'data': monthly_data,
            },
            'distribution': {
                'bins': [round(float(b), 4) for b in hist_bins[:-1]],
                'counts': [round(float(c), 4) for c in hist_counts],
                'mean': round(float(daily_ret.mean()), 4),
                'std': round(float(daily_ret.std()), 4),
                'skew': round(float(daily_ret.skew()), 2),
                'kurtosis': round(float(daily_ret.kurtosis()), 2),
            },
            'trades': trades,
            'kline': kline,
            'diagnostics': getattr(engine, 'skipped', None) or getattr(engine, 'reject_stats', {}) or {},
            'data_info': {
                'total_rows': len(df),
                'start_date': str(df['date'].iloc[0].date()),
                'end_date': str(df['date'].iloc[-1].date()),
            },
        }
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 400


def _build_kline(df):
    """K 线 + 成交量 + 均线序列（供前端蜡烛图与买卖点标注使用）"""
    dates = [str(d)[:10] for d in pd.to_datetime(df['date'])]
    close = df['close'].astype(float)

    def col(name):
        return [round(float(x), 2) for x in df[name].astype(float)]

    vol = pd.to_numeric(df['volume'], errors='coerce').fillna(0.0)
    out = {
        'dates': dates,
        'open': col('open'),
        'high': col('high'),
        'low': col('low'),
        'close': col('close'),
        'volume': [int(x) if abs(x) >= 1 else round(float(x), 2) for x in vol],
    }
    for w in (5, 10, 20, 60):
        ma = close.rolling(w).mean()
        out[f'ma{w}'] = [None if pd.isna(x) else round(float(x), 2) for x in ma]
    return out


def _fetch_data(config):
    source = config.get('data_source', 'sample')
    buf = io.StringIO()
    with redirect_stdout(buf):
        if source == 'real':
            symbol = config.get('symbol', '600519')
            try:
                fetcher = DataFetcher()
                df = fetcher.get_stock_daily_tx(symbol)
            except Exception:
                df = DataFetcher().load_sample_data()
        else:
            df = DataFetcher().load_sample_data()
    if 'volume' not in df.columns and 'amount' in df.columns:
        df['volume'] = df['amount']
    return df


def _create_strategy(key, params):
    mapping = {
        'ma_cross': lambda: MovingAverageCross(
            short_window=params.get('short_window', 5),
            long_window=params.get('long_window', 20)),
        'bollinger': lambda: BollingerBands(
            window=params.get('window', 20),
            num_std=params.get('num_std', 2.0)),
        'rsi': lambda: RSIStrategy(
            period=params.get('period', 14),
            oversold=params.get('oversold', 30),
            overbought=params.get('overbought', 70)),
        'macd': lambda: MACDStrategy(
            fast=params.get('fast', 12),
            slow=params.get('slow', 26),
            signal=params.get('signal', 9)),
        'volume_breakout': lambda: VolumeBreakout(
            lookback=params.get('lookback', 20),
            volume_ratio=params.get('volume_ratio', 1.5)),
        'momentum': lambda: MomentumStrategy(
            lookback=params.get('lookback', 20),
            threshold=params.get('threshold', 0.05)),
        'factor': lambda: FactorStrategy(
            top_pct=params.get('top_pct', 0.2),
            bottom_pct=params.get('bottom_pct', 0.2)),
        'chan': lambda: ChanStrategy(holding=int(params.get('holding', 20)),
                                     warmup=int(params.get('warmup', 60))),
        'donchian': lambda: DonchianBreakout(
            entry_window=int(params.get('entry_window', 20)),
            exit_window=int(params.get('exit_window', 10))),
        'kdj': lambda: KDJStrategy(
            n=int(params.get('n', 9)),
            k_smooth=int(params.get('k_smooth', 3)),
            d_smooth=int(params.get('d_smooth', 3))),
        'bollinger_breakout': lambda: BollingerBreakout(
            window=int(params.get('window', 20)),
            num_std=float(params.get('num_std', 2.0))),
        'dual_thrust': lambda: DualThrustStrategy(
            lookback=int(params.get('lookback', 4)),
            k1=float(params.get('k1', 0.25)),
            k2=float(params.get('k2', 0.25))),
        'zscore': lambda: ZScoreReversion(
            window=int(params.get('window', 20)),
            entry_z=float(params.get('entry_z', 1.5)),
            exit_z=float(params.get('exit_z', 1.0))),
        'keltner': lambda: KeltnerChannel(
            ema_window=int(params.get('ema_window', 20)),
            atr_window=int(params.get('atr_window', 10)),
            mult=float(params.get('mult', 2.0))),
        'macd_rsi': lambda: MACDRSIStrategy(
            fast=int(params.get('fast', 12)),
            slow=int(params.get('slow', 26)),
            signal=int(params.get('signal', 9)),
            rsi_period=int(params.get('rsi_period', 14)),
            rsi_buy_cap=float(params.get('rsi_buy_cap', 60)),
            rsi_sell=float(params.get('rsi_sell', 80))),
        'turtle': lambda: TurtleATR(
            entry=int(params.get('entry', 20)),
            exit_window=int(params.get('exit_window', 10)),
            atr_period=int(params.get('atr_period', 14)),
            atr_mult=float(params.get('atr_mult', 2.0))),
        'buy_hold': lambda: BuyAndHold(),
    }
    return mapping.get(key, mapping['buy_hold'])()


def _create_risk_manager(cfg):
    sizing = cfg.get('sizing', 'none')
    if sizing == 'fixed':
        return FixedRatioSizer(fraction=cfg.get('fraction', 0.5))
    elif sizing == 'kelly':
        return KellySizer(
            win_rate=cfg.get('win_rate', 0.5),
            avg_win=cfg.get('avg_win', 0.03),
            avg_loss=cfg.get('avg_loss', 0.02),
            half_kelly=cfg.get('half_kelly', True))
    elif sizing == 'vol_target':
        return VolTargetSizer(target_vol=cfg.get('target_vol', 0.20),
                              vol_window=int(cfg.get('vol_window', 21)))
    elif sizing == 'gp_smooth':
        return GPSmoothSizer(fee_bps_one_way=cfg.get('fee_bps', 5.0))
    return None


if __name__ == '__main__':
    import webbrowser
    import threading

    def open_browser():
        webbrowser.open('http://localhost:5000')

    print('=' * 50)
    print('  A股量化回测系统')
    print('  访问地址: http://localhost:5000')
    print('=' * 50)
    threading.Timer(1.5, open_browser).start()
    app.run(debug=False, port=5000)
