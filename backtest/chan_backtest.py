# -*- coding: utf-8 -*-
"""缠论买点 walk-forward 统计回测。

缠论买点本身稀疏（线段级背驰确认），单只股票样本不足以判断有效性。
本模块在多只股票上逐根重算缠论，记录每个买点「首次可见」的位置，
统计其后 5/10/20 个交易日的收益与胜率，并给出同期全样本基准对照。

严格无前视：t 时刻只用 data[:t+1] 计算；买点按 (type, date, price) 去重，
只在首次可见日计入。收益 = 首次可见日收盘 -> +k 根收盘（前复权）。

用法：
    python -m backtest.chan_backtest                       # 默认股票池
    python -m backtest.chan_backtest --codes 600519,000001 --years 6
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from .chan_engine import chan_from_bars
from .data_fetcher import DataFetcher

DEFAULT_CODES = [
    "600519", "000001", "601318", "600036", "000858", "002594",
    "600030", "601899", "000333", "600887", "002415", "601012",
]
HORIZONS = (5, 10, 20)


def _bars(df):
    dates = [str(x)[:10] for x in df["date"]]
    return dict(
        dates=dates,
        o=df["open"].tolist(), h=df["high"].tolist(),
        l=df["low"].tolist(), c=df["close"].tolist(),
        v=(df["volume"].tolist() if "volume" in df.columns
           else df["amount"].tolist() if "amount" in df.columns
           else [0.0] * len(df)),
    )


def run(codes=None, years=6, warmup=60, verbose=True):
    """返回 walk-forward 统计结果 dict。"""
    codes = codes or DEFAULT_CODES
    fetcher = DataFetcher()
    end = pd.Timestamp.today()
    start = end - pd.DateOffset(years=int(years))
    s, e = start.strftime("%Y%m%d"), end.strftime("%Y%m%d")

    by_type = {}          # type -> {k: [ret,...]}
    all_returns = {k: [] for k in HORIZONS}       # 信号后收益
    base_returns = {k: [] for k in HORIZONS}      # 同期全样本基准
    point_rows = []
    t0 = time.time()
    ok_codes = 0

    for code in codes:
        try:
            df = fetcher.get_stock_daily_tx(code, s, e)
        except Exception as ex:
            if verbose:
                print("[skip] %s: %s" % (code, str(ex)[:70]))
            continue
        if len(df) < warmup + 30:
            continue
        ok_codes += 1
        b = _bars(df)
        dates, c = b["dates"], b["c"]
        n = len(c)
        # 基准：全样本每个位置到 +k 的收益
        for i in range(warmup, n):
            for k in HORIZONS:
                if i + k < n:
                    base_returns[k].append(c[i + k] / c[i] - 1.0)

        seen = set()
        for t in range(warmup, n):
            try:
                r = chan_from_bars(dates[:t + 1], b["o"][:t + 1], b["h"][:t + 1],
                                   b["l"][:t + 1], c[:t + 1], b["v"][:t + 1])
            except Exception:
                continue
            for bp in (r.get("buypoints") or []):
                key = (bp.get("type"), bp.get("date"), bp.get("price"))
                if key in seen:
                    continue
                seen.add(key)
                row = dict(code=code, visible=dates[t], type=bp.get("type"),
                           point_date=bp.get("date"), point_price=bp.get("price"))
                for k in HORIZONS:
                    if t + k < n:
                        ret = c[t + k] / c[t] - 1.0
                        by_type.setdefault(bp.get("type"), {kk: [] for kk in HORIZONS})[k].append(ret)
                        all_returns[k].append(ret)
                        row["r%d" % k] = round(ret, 4)
                point_rows.append(row)

    def agg(vals):
        if not vals:
            return dict(n=0)
        a = np.asarray(vals)
        return dict(n=len(a), mean=round(float(a.mean()), 4),
                    median=round(float(np.median(a)), 4),
                    win=round(float((a > 0).mean()), 4),
                    std=round(float(a.std()), 4))

    result = dict(
        ok=True, codes=ok_codes, bars_per_code="%d~%d" % (warmup + 30, 1600),
        elapsed_sec=round(time.time() - t0, 1),
        signals=len(point_rows),
        note="缠论买点首次可见日收盘买入；收益为前复权收盘价 k 日后；未计交易成本。",
        by_type={t: {str(k): agg(d[k]) for k in HORIZONS} for t, d in by_type.items()},
        signal={str(k): agg(all_returns[k]) for k in HORIZONS},
        baseline={str(k): agg(base_returns[k]) for k in HORIZONS},
        points=point_rows,
    )
    return result


def main():
    ap = argparse.ArgumentParser(description="Chan theory walk-forward buy-point backtest")
    ap.add_argument("--codes", default="")
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    codes = [x for x in a.codes.split(",") if x.strip()] or None
    r = run(codes=codes, years=a.years, warmup=a.warmup)
    txt = json.dumps(r, ensure_ascii=False, indent=1)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt)
        print("saved", a.out)
    print("codes=%s signals=%s elapsed=%.1fs" % (r["codes"], r["signals"], r["elapsed_sec"]))
    for k in HORIZONS:
        sk = r["signal"][str(k)]
        bk = r["baseline"][str(k)]
        if sk.get("n"):
            print("+%2dd  signal n=%-4d mean=%+.2f%% win=%.1f%% | baseline mean=%+.2f%% win=%.1f%%"
                  % (k, sk["n"], sk["mean"] * 100, sk["win"] * 100,
                     bk["mean"] * 100, bk["win"] * 100))
    for typ, d in r["by_type"].items():
        print(" ", typ, {k: d[k] for k in map(str, HORIZONS)})


if __name__ == "__main__":
    main()
