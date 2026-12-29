"""A股量化回测系统"""

from .engine import BacktestEngine
from .strategies import MovingAverageCross, MomentumStrategy
from .metrics import calculate_metrics
from .data_fetcher import DataFetcher

__version__ = "0.1.0"
"""A股量化回测系统"""

from .engine import BacktestEngine
from .strategies import (
    MovingAverageCross,
    MomentumStrategy,
    BuyAndHold,
    BollingerBands,
    RSIStrategy,
    MACDStrategy,
    VolumeBreakout,
    ChanStrategy,
)
from .metrics import calculate_metrics
from .data_fetcher import DataFetcher
from .factors import FactorEngine, FactorStrategy
from .risk_manager import BasePositionSizer, FixedRatioSizer, KellySizer, VolTargetSizer, GPSmoothSizer
from .cost_model import CostModel
from .a_share import price_limit_pct, board_of
from .validation import deflated_sharpe_ratio, cscv_pbo, purged_walk_forward, causality_audit
from .engine_multi import MultiAssetBacktestEngine
from .pit_guard import OutOfRangeError, check_dataframe_ceiling

__version__ = "0.4.0"
