"""风险管理模块 - 仓位管理与止损"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class BasePositionSizer(ABC):
    """仓位管理器基类"""

    @abstractmethod
    def get_position_size(self, data: pd.DataFrame, signals: pd.Series) -> pd.Series:
        """
        返回每日仓位比例 [0, 1]

        Parameters
        ----------
        data : pd.DataFrame
            行情数据
        signals : pd.Series
            交易信号 (1=买入, -1=卖出, 0=持有)

        Returns
        -------
        pd.Series
            每日仓位比例
        """
        pass


class FixedRatioSizer(BasePositionSizer):
    """
    固定比例仓位管理

    每次开仓使用固定比例的资金，剩余资金留作现金缓冲。
    """

    def __init__(self, fraction: float = 0.5):
        """
        Parameters
        ----------
        fraction : float
            每次开仓使用的资金比例 (0, 1]
        """
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        self.fraction = fraction

    def get_position_size(self, data: pd.DataFrame, signals: pd.Series) -> pd.Series:
        return pd.Series(self.fraction, index=signals.index)


class KellySizer(BasePositionSizer):
    """
    凯利公式仓位管理

    f* = (p * b - q) / b
    其中 p = 胜率, q = 1-p, b = 盈亏比（平均盈利 / 平均亏损）

    默认使用半凯利（half-Kelly），降低波动和破产风险。
    """

    def __init__(self, win_rate: float = None, avg_win: float = None,
                 avg_loss: float = None, half_kelly: bool = True):
        """
        Parameters
        ----------
        win_rate : float, optional
            胜率 [0, 1]，None 时保守默认 0.25
        avg_win : float, optional
            平均盈利率，None 时保守默认 0.05
        avg_loss : float, optional
            平均亏损率，None 时保守默认 0.03
        half_kelly : bool, default True
            是否使用半凯利
        """
        self.win_rate = win_rate
        self.avg_win = avg_win
        self.avg_loss = avg_loss
        self.half_kelly = half_kelly

    def get_position_size(self, data: pd.DataFrame, signals: pd.Series) -> pd.Series:
        if self.win_rate is None or self.avg_win is None or self.avg_loss is None:
            # 参数不足时保守地固定比例 25%
            return pd.Series(0.25, index=signals.index)

        b = self.avg_win / abs(self.avg_loss) if self.avg_loss != 0 else 1.0
        p = self.win_rate
        q = 1.0 - p

        kelly = (p * b - q) / b if b > 0 else 0.0
        kelly = max(0.0, min(kelly, 1.0))

        if self.half_kelly:
            kelly *= 0.5

        return pd.Series(kelly, index=signals.index)


class VolTargetSizer(BasePositionSizer):
    """
    波动率目标仓位管理（Moreira & Muir 2017）

    权重 = min(1, 目标波动 / 过去 N 日年化已实现波动)。波动越高仓位越低，
    上限为 1（不加杠杆），高波动行情自动减仓、低波动行情满仓位。

    注意：``get_position_size`` 返回的第 t 个值只使用 data 截至 t 的信息，
    引擎统一再 shift(1)，因此实盘口径没有前视。

    Parameters
    ----------
    target_vol : float
        目标年化波动率，默认 0.20
    vol_window : int
        已实现波动窗口（交易日），默认 21
    vol_floor : float
        波动率下限，避免除零 / 极高权重，默认 0.05
    annualization : float
        年化周期数，A股使用 243
    min_weight : float
        最小权重，默认 0.0
    """

    def __init__(self, target_vol: float = 0.20, vol_window: int = 21,
                 vol_floor: float = 0.05, annualization: float = 243.0,
                 min_weight: float = 0.0):
        if target_vol <= 0:
            raise ValueError("target_vol must be positive")
        self.target_vol = float(target_vol)
        self.vol_window = int(vol_window)
        self.vol_floor = float(vol_floor)
        self.annualization = float(annualization)
        self.min_weight = float(min_weight)

    def get_position_size(self, data: pd.DataFrame, signals: pd.Series) -> pd.Series:
        close = pd.to_numeric(data["close"], errors="coerce").astype(float)
        ret = close.pct_change()
        roll = ret.rolling(window=self.vol_window, min_periods=max(2, self.vol_window // 2)).std()
        vol = (roll * np.sqrt(self.annualization)).clip(lower=self.vol_floor)
        w = (self.target_vol / vol).clip(lower=self.min_weight, upper=1.0)
        w = w.fillna(self.min_weight)
        return pd.Series(w.values, index=signals.index, dtype=float)


class GPSmoothSizer(BasePositionSizer):
    """
    Gârleanu & Pedersen (2013) 平滑调仓仓位管理

    把信号状态（0/1）按闭式最优交易速率 α = 1/(1+a) 平滑成渐进权重：
    每期只向目标仓位靠拢 α 比例，换手和交易成本显著下降，适合 A 股
    印花税 + 佣金环境下波动较大的开关型策略。

    ``is_absolute_weight = True`` 表示引擎直接采用本序列作为目标权重，
    不再额外乘以 0/1 信号状态（这样卖出后还能保留渐退的残余仓位）。
    """

    is_absolute_weight = True

    def __init__(self, fee_bps_one_way: float = 5.0, kappa: float = None,
                 phi: float = 0.5, use_aim_discount: bool = True):
        self.fee_bps_one_way = float(fee_bps_one_way)
        self.kappa = kappa
        self.phi = float(phi)
        self.use_aim_discount = bool(use_aim_discount)

    def get_position_size(self, data: pd.DataFrame, signals: pd.Series) -> pd.Series:
        from .rebalancer import smooth_weights_series
        state = signals.replace(0, np.nan).ffill().fillna(0)
        target = (state > 0).astype(float)
        return smooth_weights_series(
            target,
            fee_bps_one_way=self.fee_bps_one_way,
            kappa=self.kappa,
            phi=self.phi,
            use_aim_discount=self.use_aim_discount,
        )
