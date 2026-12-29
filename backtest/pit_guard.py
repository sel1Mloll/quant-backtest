"""PIT 数据日期护栏（Point-in-Time guard）

借鉴 PrismQuant ``data/pit_guard.py`` 的做法：回测数据有硬性日期上限，超过就抛
``OutOfRangeError``，调用方不得捕获后继续跑。用途：

- 防止回测无意中用到未来数据（例如数据文件被更新到更晚日期）
- A 股前复权（qfq）价格在每次除权后会整体回退历史：配合 ``file_fingerprint``
  可在缓存时发现底层数据变化，从而令缓存失效，避免「同一文件旧价格被当成新价格」
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from pathlib import Path

import pandas as pd


class OutOfRangeError(Exception):
    """数据包含超过日期上限的记录。调用方必须终止，不能忽略后继续。"""


def normalize_date(value) -> date:
    """把 datetime / pd.Timestamp / date / 带 .date() 的对象统一成 datetime.date"""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if hasattr(value, "date") and callable(value.date):
        return value.date()
    return pd.Timestamp(value).date()


def require_on_or_before(observed, max_date, label: str = "input"):
    """单点日期检查：超过上限 -> 抛 OutOfRangeError"""
    if observed is None or max_date is None:
        return
    obs = normalize_date(observed)
    limit = normalize_date(max_date)
    if obs > limit:
        raise OutOfRangeError(f"{label} contains {obs.isoformat()} after {limit.isoformat()}")


def check_dataframe_ceiling(df: pd.DataFrame, max_date, date_col: str = "date",
                            label: str = "data") -> pd.DataFrame:
    """检查整张行情表的最大日期不得超过 ``max_date``，返回原表（便于链式调用）。"""
    if df is None or len(df) == 0 or date_col not in df.columns:
        return df
    if max_date is None:
        return df
    series = pd.to_datetime(df[date_col], errors="coerce")
    if series.isna().any():
        raise ValueError(f"{label} 的 {date_col} 列存在无法解析的日期")
    max_obs = series.max()
    limit = pd.Timestamp(normalize_date(max_date))
    if max_obs > limit:
        raise OutOfRangeError(
            f"{label} contains {max_obs.date().isoformat()} after {limit.date().isoformat()}"
        )
    return df


def file_fingerprint(path) -> dict:
    """文件指纹：mtime_ns + size + 前 24 位 SHA-256，用于缓存失效判断。

    前复权价格会随新的除权事件整体变化，若文件 fingerprint 变了，任何
    基于该文件历史算出的缓存都不能继续复用。
    """
    p = Path(path)
    st = p.stat()
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return {
        "path": str(p),
        "mtime_ns": int(st.st_mtime_ns),
        "size": int(st.st_size),
        "sha256_24": h.hexdigest()[:24],
    }


def ceil_today_buffer(buffer_days: int = 0) -> date:
    """今天的日期（可减 buffer_days），作为演示数据的默认上限"""
    from datetime import timedelta
    return date.today() - timedelta(days=int(buffer_days))
