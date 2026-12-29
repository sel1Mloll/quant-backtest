"""交易策略模块 - 包含经典和实战策略"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod

from .chan_engine import chan_from_bars


class BaseStrategy(ABC):
    """策略基类"""

    def __init__(self, name: str = "BaseStrategy"):
        self.name = name

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        生成交易信号

        Returns
        -------
        pd.Series
            信号序列: 1=买入, -1=卖出, 0=持有
        """
        pass


class MovingAverageCross(BaseStrategy):
    """
    双均线交叉策略

    短期均线上穿长期均线时买入 (金叉)
    短期均线下穿长期均线时卖出 (死叉)
    """

    def __init__(self, short_window: int = 5, long_window: int = 20):
        super().__init__(name=f"MA_Cross({short_window},{long_window})")
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        short_ma = close.rolling(window=self.short_window).mean()
        long_ma = close.rolling(window=self.long_window).mean()

        signals = pd.Series(0, index=data.index)
        cross_over = (short_ma > long_ma) & (short_ma.shift(1) <= long_ma.shift(1))
        signals[cross_over] = 1
        cross_under = (short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))
        signals[cross_under] = -1
        return signals


class MomentumStrategy(BaseStrategy):
    """
    动量策略

    N 日收益率超过阈值时买入，低于负阈值时卖出
    """

    def __init__(self, lookback: int = 20, threshold: float = 0.05):
        super().__init__(name=f"Momentum({lookback},{threshold:.0%})")
        self.lookback = lookback
        self.threshold = threshold

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        returns = close.pct_change(periods=self.lookback)
        signals = pd.Series(0, index=data.index)
        signals[returns > self.threshold] = 1
        signals[returns < -self.threshold] = -1
        return signals


class BuyAndHold(BaseStrategy):
    """买入持有策略（基准）"""

    def __init__(self):
        super().__init__(name="Buy & Hold")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        signals = pd.Series(0, index=data.index)
        signals.iloc[0] = 1
        return signals


class BollingerBands(BaseStrategy):
    """
    布林带均值回归策略

    价格触及下轨时买入，触及上轨时卖出
    适用于震荡行情
    """

    def __init__(self, window: int = 20, num_std: float = 2.0):
        super().__init__(name=f"Bollinger({window},{num_std})")
        self.window = window
        self.num_std = num_std

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        ma = close.rolling(window=self.window).mean()
        std = close.rolling(window=self.window).std()

        upper_band = ma + self.num_std * std
        lower_band = ma - self.num_std * std

        signals = pd.Series(0, index=data.index)

        # 价格从下轨下方回升触碰下轨 -> 买入
        signals[(close <= lower_band) & (close.shift(1) > lower_band.shift(1))] = 1
        # 价格从上轨上方回落触碰上轨 -> 卖出
        signals[(close >= upper_band) & (close.shift(1) < upper_band.shift(1))] = -1

        return signals


class RSIStrategy(BaseStrategy):
    """
    RSI 超买超卖策略

    RSI 低于超卖线时买入，高于超买线时卖出
    """

    def __init__(self, period: int = 14, oversold: float = 30, overbought: float = 70):
        super().__init__(name=f"RSI({period},{oversold},{overbought})")
        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    def _calc_rsi(self, prices: pd.Series) -> pd.Series:
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(window=self.period).mean()
        avg_loss = loss.rolling(window=self.period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        rsi = self._calc_rsi(close)

        signals = pd.Series(0, index=data.index)

        # RSI 从超卖区回升 -> 买入
        signals[(rsi > self.oversold) & (rsi.shift(1) <= self.oversold)] = 1
        # RSI 从超买区回落 -> 卖出
        signals[(rsi < self.overbought) & (rsi.shift(1) >= self.overbought)] = -1

        return signals


class MACDStrategy(BaseStrategy):
    """
    MACD 趋势跟踪策略

    DIF 上穿 DEA 时买入（金叉），下穿时卖出（死叉）
    """

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        super().__init__(name=f"MACD({fast},{slow},{signal})")
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]

        # 计算 EMA
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()

        # DIF = 快线 - 慢线
        dif = ema_fast - ema_slow
        # DEA = DIF 的信号线
        dea = dif.ewm(span=self.signal, adjust=False).mean()

        signals = pd.Series(0, index=data.index)

        # DIF 上穿 DEA -> 买入
        cross_over = (dif > dea) & (dif.shift(1) <= dea.shift(1))
        signals[cross_over] = 1

        # DIF 下穿 DEA -> 卖出
        cross_under = (dif < dea) & (dif.shift(1) >= dea.shift(1))
        signals[cross_under] = -1

        return signals


class VolumeBreakout(BaseStrategy):
    """
    成交量突破策略

    价格突破近期高点 + 成交量放大时买入
    价格跌破近期低点时卖出
    """

    def __init__(self, lookback: int = 20, volume_ratio: float = 1.5):
        super().__init__(name=f"VolBreakout({lookback},{volume_ratio})")
        self.lookback = lookback
        self.volume_ratio = volume_ratio

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        volume = data["volume"]

        recent_high = close.rolling(window=self.lookback).max()
        recent_low = close.rolling(window=self.lookback).min()
        avg_volume = volume.rolling(window=self.lookback).mean()

        signals = pd.Series(0, index=data.index)

        # 价格创近期新高 + 成交量放大 -> 买入
        buy_signal = (close == recent_high) & (volume > avg_volume * self.volume_ratio)
        signals[buy_signal] = 1

        # 价格创近期新低 -> 卖出
        sell_signal = close == recent_low
        signals[sell_signal] = -1

        return signals


class ChanStrategy(BaseStrategy):
    """
    缠论买点策略（缠中说禅 108 课，日线级）

    在每个交易日 t，只用 data[:t+1] 重算缠论结构（包含处理→分型→笔→线段→
    中枢→背驰→一/二/三类买点），一旦出现「此前未见」的新买点即买入，
    持有 holding 根后卖出。严格无前视：t 时刻只消费 t 及之前的数据。

    Parameters
    ----------
    holding : int, default 20
        持有交易日数（到点强制平仓，与 walk-forward 统计口径一致）
    warmup : int, default 60
        前 warmup 根仅用于结构计算，不产生信号（缠论需足够 K 线成笔成段）
    buy_types : tuple, optional
        允许买入的缠论买点类型，默认一类/二类/三类全开
    """

    BUY_TYPES = ("一类买点", "二类买点", "三类买点")

    def __init__(self, holding: int = 20, warmup: int = 60, buy_types=None):
        super().__init__(name=f"Chan({holding}d)")
        self.holding = int(holding)
        self.warmup = int(warmup)
        self.buy_types = tuple(buy_types) if buy_types else self.BUY_TYPES
        self.last_diag = None

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        signals = pd.Series(0, index=data.index)
        if len(data) < self.warmup + 1:
            self.last_diag = {"ok": False, "reason": "数据不足 warmup"}
            return signals

        dates = [str(d)[:10] for d in data["date"]]
        opens = data["open"].tolist()
        highs = data["high"].tolist()
        lows = data["low"].tolist()
        closes = data["close"].tolist()
        vols = (data["volume"].tolist() if "volume" in data.columns
                else data["amount"].tolist() if "amount" in data.columns
                else [0.0] * len(data))

        seen = set()          # 已触发过的买点 (type,date,price)
        entry_i = None        # 当前持仓的买入下标
        n_buy = n_sell = 0
        for t in range(self.warmup, len(data)):
            try:
                r = chan_from_bars(dates[:t + 1], opens[:t + 1], highs[:t + 1],
                                   lows[:t + 1], closes[:t + 1], vols[:t + 1])
            except Exception:
                continue
            for bp in (r.get("buypoints") or []):
                if bp.get("type") not in self.buy_types:
                    continue
                key = (bp.get("type"), bp.get("date"), bp.get("price"))
                if key in seen:
                    continue
                seen.add(key)
                # 首次可见 -> 次日以收盘价买入（engin.shift(1) 避免当日前视）
                if entry_i is None:
                    signals.iloc[t] = 1
                    entry_i = t
                    n_buy += 1
                    break
            if entry_i is not None and t >= entry_i + self.holding:
                signals.iloc[t] = -1
                entry_i = None
                n_sell += 1
        # 尾部未到持有期的头寸，最后一根平仓，保证信号配对
        if entry_i is not None:
            signals.iloc[-1] = -1
            n_sell += 1
        self.last_diag = {"ok": True, "buys": n_buy, "sells": n_sell,
                          "seen_points": len(seen)}
        return signals




# ---------------------------------------------------------------------------
# 扩展策略集：趋势突破 / 通道 / 摆动指标 / 均值回归 / 量价共振
# 信号语义统一为 1=转持有、-1=转空仓、0=保持（与引擎 state ffill 一致）
# ---------------------------------------------------------------------------

def _atr(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """平均真实波幅 ATR（简单移动平均口径）"""
    high, low, close = data["high"], data["low"], data["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def _edge(raw: pd.Series) -> pd.Series:
    """把持续状态序列（1/-1/0）压缩成只保留变化点的信号序列"""
    raw = raw.fillna(0).astype(int)
    changed = raw != raw.shift(1).fillna(0)
    return raw.where(changed, 0)


class DonchianBreakout(BaseStrategy):
    """唐奇安通道突破（海龟趋势，日线近似）

    盘中最高价突破前 N 日最高价买入；收盘跌破前 M 日最低价卖出。
    """

    def __init__(self, entry_window: int = 20, exit_window: int = 10):
        super().__init__(name=f"Donchian({entry_window},{exit_window})")
        self.entry_window = int(entry_window)
        self.exit_window = int(exit_window)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        high, low, close = data["high"], data["low"], data["close"]
        upper = high.rolling(self.entry_window).max().shift(1)
        lower = low.rolling(self.exit_window).min().shift(1)
        raw = pd.Series(0, index=data.index)
        raw[(high > upper) & upper.notna()] = 1
        raw[(close < lower) & lower.notna()] = -1
        return _edge(raw)


class KDJStrategy(BaseStrategy):
    """KDJ 摆动指标策略

    K 在低位上穿 D（低位金叉）买入；K 在高位下穿 D（高位死叉）卖出。
    """

    def __init__(self, n: int = 9, k_smooth: int = 3, d_smooth: int = 3,
                 low_zone: float = 50.0, high_zone: float = 50.0):
        super().__init__(name=f"KDJ({n},{k_smooth},{d_smooth})")
        self.n = int(n)
        self.k_smooth = int(k_smooth)
        self.d_smooth = int(d_smooth)
        self.low_zone = float(low_zone)
        self.high_zone = float(high_zone)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        high, low, close = data["high"], data["low"], data["close"]
        llv = low.rolling(self.n).min()
        hhv = high.rolling(self.n).max()
        rsv = (close - llv) / (hhv - llv).replace(0, np.nan) * 100.0
        k = rsv.ewm(alpha=1.0 / self.k_smooth, adjust=False).mean()
        d = k.ewm(alpha=1.0 / self.d_smooth, adjust=False).mean()
        signals = pd.Series(0, index=data.index)
        golden = (k > d) & (k.shift(1) <= d.shift(1))
        dead = (k < d) & (k.shift(1) >= d.shift(1))
        signals[golden & (k <= self.low_zone)] = 1
        signals[dead & (k >= self.high_zone)] = -1
        return signals


class BollingerBreakout(BaseStrategy):
    """布林带突破（趋势版）

    收盘上穿上轨买入；收盘跌破中轨卖出。与布林带均值回归相反，
    适用于单边趋势行情。
    """

    def __init__(self, window: int = 20, num_std: float = 2.0):
        super().__init__(name=f"BBBreakout({window},{num_std})")
        self.window = int(window)
        self.num_std = float(num_std)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        ma = close.rolling(self.window).mean()
        std = close.rolling(self.window).std()
        upper = ma + self.num_std * std
        raw = pd.Series(0, index=data.index)
        raw[(close > upper) & (close.shift(1) <= upper.shift(1))] = 1
        raw[(close < ma) & (close.shift(1) >= ma.shift(1))] = -1
        return _edge(raw)


class DualThrustStrategy(BaseStrategy):
    """Dual Thrust 区间突破策略

    以前 N 根 K 线构造波幅区间：震荡幅度 = max(HHV(H,n)-LC, HC-LLV(L,n))，
    当日开盘价上下各加减 k1/k2 倍区间得到上下轨：突破上轨买入、跌破下轨卖出。
    经典阈值为 0.5；日线常有跳空时 0.5 会长时间不触发，默认取 0.25。
    """

    def __init__(self, lookback: int = 4, k1: float = 0.25, k2: float = 0.25):
        super().__init__(name=f"DualThrust({lookback},{k1},{k2})")
        self.lookback = int(lookback)
        self.k1 = float(k1)
        self.k2 = float(k2)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        high, low, close, open_ = data["high"], data["low"], data["close"], data["open"]
        hh = high.rolling(self.lookback).max().shift(1)
        lc = low.rolling(self.lookback).min().shift(1)
        hc = close.rolling(self.lookback).max().shift(1)
        ll = low.rolling(self.lookback).min().shift(1)
        rng = pd.concat([hh - lc, hc - ll], axis=1).max(axis=1)
        upper = open_ + self.k1 * rng
        lower = open_ - self.k2 * rng
        raw = pd.Series(0, index=data.index)
        raw[(close > upper) & rng.notna()] = 1
        raw[(close < lower) & rng.notna()] = -1
        return _edge(raw)


class ZScoreReversion(BaseStrategy):
    """Z-Score 均值回归

    z = (close - MA) / STD，z 低于 -entry 买入，回到 +exit 上方卖出。
    """

    def __init__(self, window: int = 20, entry_z: float = 2.0, exit_z: float = 1.5):
        super().__init__(name=f"ZScore({window},{entry_z},{exit_z})")
        self.window = int(window)
        self.entry_z = float(entry_z)
        self.exit_z = float(exit_z)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        ma = close.rolling(self.window).mean()
        std = close.rolling(self.window).std().replace(0, np.nan)
        z = (close - ma) / std
        raw = pd.Series(0, index=data.index)
        raw[(z <= -abs(self.entry_z))] = 1
        raw[(z >= abs(self.exit_z))] = -1
        return _edge(raw)


class KeltnerChannel(BaseStrategy):
    """肯特纳通道突破

    中轨为 EMA，上下轨为中轨 ± mult × ATR；收盘上穿上轨买入，
    跌破中轨卖出（趋势跟随）。
    """

    def __init__(self, ema_window: int = 20, atr_window: int = 10, mult: float = 2.0):
        super().__init__(name=f"Keltner({ema_window},{atr_window},{mult})")
        self.ema_window = int(ema_window)
        self.atr_window = int(atr_window)
        self.mult = float(mult)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        mid = close.ewm(span=self.ema_window, adjust=False).mean()
        atr = _atr(data, self.atr_window)
        upper = mid + self.mult * atr
        raw = pd.Series(0, index=data.index)
        raw[(close > upper) & (close.shift(1) <= upper.shift(1))] = 1
        raw[(close < mid) & (close.shift(1) >= mid.shift(1))] = -1
        return _edge(raw)


class MACDRSIStrategy(BaseStrategy):
    """MACD + RSI 共振

    买入：DIF 上穿 DEA 且 RSI 未超买（< rsi_buy_cap），避免追高；
    卖出：DIF 下穿 DEA，或 RSI 进入超买区（>= rsi_sell）。
    """

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9,
                 rsi_period: int = 14, rsi_buy_cap: float = 60.0,
                 rsi_sell: float = 80.0):
        super().__init__(name=f"MACD-RSI({fast},{slow},{signal})")
        self.fast = int(fast)
        self.slow = int(slow)
        self.signal = int(signal)
        self.rsi_period = int(rsi_period)
        self.rsi_buy_cap = float(rsi_buy_cap)
        self.rsi_sell = float(rsi_sell)

    def _rsi(self, close: pd.Series) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.rolling(self.rsi_period).mean()
        avg_loss = loss.rolling(self.rsi_period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - 100 / (1 + rs)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=self.signal, adjust=False).mean()
        rsi = self._rsi(close)
        signals = pd.Series(0, index=data.index)
        golden = (dif > dea) & (dif.shift(1) <= dea.shift(1))
        dead = (dif < dea) & (dif.shift(1) >= dea.shift(1))
        signals[golden & (rsi < self.rsi_buy_cap)] = 1
        signals[dead] = -1
        signals[(rsi >= self.rsi_sell) & (rsi.shift(1) < self.rsi_sell)] = -1
        return signals


class TurtleATR(BaseStrategy):
    """海龟交易法（唐奇安通道 + ATR 跟踪止损）

    入场：最高价突破前 entry 日高点；
    离场：收盘跌破前 exit 日低点，或自买入后的最高收盘价回撤 2×ATR。
    """

    def __init__(self, entry: int = 20, exit_window: int = 10,
                 atr_period: int = 14, atr_mult: float = 2.0):
        super().__init__(name=f"Turtle({entry},{exit_window},{atr_mult}ATR)")
        self.entry = int(entry)
        self.exit_window = int(exit_window)
        self.atr_period = int(atr_period)
        self.atr_mult = float(atr_mult)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        high, low, close = data["high"], data["low"], data["close"]
        upper = high.rolling(self.entry).max().shift(1)
        lower = low.rolling(self.exit_window).min().shift(1)
        atr = _atr(data, self.atr_period)
        signals = pd.Series(0, index=data.index)
        in_pos = False
        peak = 0.0
        for i in range(len(data)):
            h = high.iloc[i]
            c = close.iloc[i]
            a = atr.iloc[i]
            u = upper.iloc[i]
            l = lower.iloc[i]
            if not in_pos:
                if pd.notna(u) and h > u:
                    signals.iloc[i] = 1
                    in_pos = True
                    peak = c
            else:
                peak = max(peak, c)
                hit_channel = pd.notna(l) and c < l
                hit_atr = pd.notna(a) and c < peak - self.atr_mult * a
                if hit_channel or hit_atr:
                    signals.iloc[i] = -1
                    in_pos = False
                    peak = 0.0
        return signals
