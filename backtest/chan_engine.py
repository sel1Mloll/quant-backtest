# -*- coding: utf-8 -*-
"""
缠论（缠中说禅）日线级引擎 —— 按《教你炒股票108课》逐条对照实现
================================================================
实现链路：包含处理 → 分型 → 笔 → 线段(特征序列) → 中枢 → 背驰 → 一/二/三类买卖点 + 防狼术。

参考课目（均为原文定义，非通用常识近似）：
  · 第62/65/67课  分型、笔与线段；包含关系与特征序列划分线段
  · 第15课        没有趋势，没有背驰（趋势力度 = 均线相交面积）
  · 第17课        走势终完美（中枢 = ≥3 连续次级别走势重叠）
  · 第20/21/53课  走势中枢区间公式、买卖点完备性、三类买卖点再分辨
  · 第24/25课      MACD 对背驰的辅助判断（A-B-C 结构，C 柱面积 < A，B 中枢拉黄白线回 0 轴）
  · 第83课        最小中枢由线段构成（非笔）
  · 第103课       防狼术 = MACD 黄白线在 0 轴下必须远离（非 MA 系统）
  · 第107课       短线反弹操作（底分型 + 小级别背驰）

说明：线段划分采用特征序列(标准)分型法（第67课），为工程化实现；日线图上"次级别"取线段。
所有结论用于短线筛选辅助，不替代人工看图。

数据获取与扫描已拆到独立模块（akshare_source.py / chan_scan.py）。
本模块只依赖 Python 标准库，不做任何网络请求或本地路径读取。
"""
# ---------------- 基础指标 ----------------
def _ema(arr, n):
    if not arr:
        return []
    k = 2.0 / (n + 1)
    out, prev = [], arr[0]
    for i, x in enumerate(arr):
        prev = x if i == 0 else x * k + prev * (1 - k)
        out.append(prev)
    return out


def _macd(closes):
    e12 = _ema(closes, 12)
    e26 = _ema(closes, 26)
    diff = [a - b for a, b in zip(e12, e26)]
    dea = _ema(diff, 9)
    hist = [2 * (d - s) for d, s in zip(diff, dea)]
    return diff, dea, hist


def _sma(vals, n):
    if len(vals) < n or n <= 0:
        return None
    return sum(vals[-n:]) / n


# ---------------- K线合并（包含处理，第62/65课）----------------
def _merge_klines(klines):
    """klines: list of (h, l)。返回合并后的 [(h, l), ...]。
    方向按"最后一根非包含K线确立的趋势"确定；向上合并 [max高, max低]，向下合并 [min高, min低]。
    """
    out = []
    direction = 0
    for (h, l) in klines:
        if not out:
            out.append([h, l])
            continue
        ph, pl = out[-1]
        contained = (h <= ph and l >= pl)
        contains = (h >= ph and l <= pl)
        not_inc = (h > ph or l < pl)
        if not_inc:
            if contained:
                if direction >= 0:
                    out[-1] = [max(ph, h), max(pl, l)]
                else:
                    out[-1] = [min(ph, h), min(pl, l)]
            elif contains:
                if direction >= 0:
                    out[-1] = [max(ph, h), max(pl, l)]
                else:
                    out[-1] = [min(ph, h), min(pl, l)]
            else:
                out.append([h, l])
                if h > ph:
                    direction = 1
                elif l < pl:
                    direction = -1
        else:  # cur 被 last 包含
            if direction >= 0:
                out[-1] = [max(ph, h), max(pl, l)]
            else:
                out[-1] = [min(ph, h), min(pl, l)]
    return out


def _merge_klines_src(klines):
    """同 _merge_klines，但返回 [(h, l, src)]，src = 合并区间最后一根原始索引（用于线段定位）。"""
    out = []
    direction = 0
    for idx, (h, l) in enumerate(klines):
        if not out:
            out.append([h, l, idx])
            continue
        ph, pl, ps = out[-1]
        contained = (h <= ph and l >= pl)
        contains = (h >= ph and l <= pl)
        not_inc = (h > ph or l < pl)
        if not_inc:
            if contained or contains:
                if direction >= 0:
                    out[-1] = [max(ph, h), max(pl, l), idx]
                else:
                    out[-1] = [min(ph, h), min(pl, l), idx]
            else:
                out.append([h, l, idx])
                if h > ph:
                    direction = 1
                elif l < pl:
                    direction = -1
        else:
            if direction >= 0:
                out[-1] = [max(ph, h), max(pl, l), idx]
            else:
                out[-1] = [min(ph, h), min(pl, l), idx]
    return out


def _inclusion(highs, lows):
    """原始日线高低序列 → 合并后 K 线列表 [{'h','l','i'}]，i 为原始索引。"""
    n = len(highs)
    if n == 0:
        return []
    merged = _merge_klines(list(zip(highs, lows)))
    # 记录每根合并K线对应的原始索引（首根出现位置）
    # 重新扫描以得到 i：用与 _merge_klines 同步的索引追踪
    out, direction = [], 0
    for i in range(n):
        h, l = highs[i], lows[i]
        if not out:
            out.append({"h": h, "l": l, "i": i})
            continue
        ph, pl = out[-1]["h"], out[-1]["l"]
        contained = (h <= ph and l >= pl)
        contains = (h >= ph and l <= pl)
        not_inc = (h > ph or l < pl)
        if not_inc:
            if contained:
                if direction >= 0:
                    out[-1] = {"h": max(ph, h), "l": max(pl, l), "i": out[-1]["i"]}
                else:
                    out[-1] = {"h": min(ph, h), "l": min(pl, l), "i": out[-1]["i"]}
            elif contains:
                if direction >= 0:
                    out[-1] = {"h": max(ph, h), "l": max(pl, l), "i": i}
                else:
                    out[-1] = {"h": min(ph, h), "l": min(pl, l), "i": i}
            else:
                out.append({"h": h, "l": l, "i": i})
                if h > ph:
                    direction = 1
                elif l < pl:
                    direction = -1
        else:
            if direction >= 0:
                out[-1] = {"h": max(ph, h), "l": max(pl, l), "i": out[-1]["i"]}
            else:
                out[-1] = {"h": min(ph, h), "l": min(pl, l), "i": out[-1]["i"]}
    return out


# ---------------- 分型（第62课，双侧判定）----------------
def _fenxing(mbars):
    m = len(mbars)
    tops, bottoms = [], []
    for j in range(1, m - 1):
        hj, lj = mbars[j]["h"], mbars[j]["l"]
        hp, lp = mbars[j - 1]["h"], mbars[j - 1]["l"]
        hn, ln = mbars[j + 1]["h"], mbars[j + 1]["l"]
        # 顶分型：中间K线高且低都是三K线最高/最低
        if hj > hp and hj > hn and lj > lp and lj > ln:
            tops.append(j)
        # 底分型：中间K线低且高都是三K线最低/最高
        if lj < lp and lj < ln and hj < hp and hj < hn:
            bottoms.append(j)
    allf = sorted([(j, "top") for j in tops] + [(j, "bottom") for j in bottoms])
    clean = []
    for j, t in allf:
        if clean and clean[-1][1] == t:
            if t == "top" and mbars[j]["h"] > mbars[clean[-1][0]]["h"]:
                clean[-1] = (j, t)
            elif t == "bottom" and mbars[j]["l"] < mbars[clean[-1][0]]["l"]:
                clean[-1] = (j, t)
        else:
            clean.append((j, t))
    return clean  # 已处理"第二种情况"（相邻同型保留极值，首型被忽略）


# ---------------- 笔（第62/65课：至少一K线 + 第二种情况）----------------
def _bi(mbars, fxs):
    """fxs: [(mbar_idx, type), ...] 已交替。贪心连笔，始终维持顶↔底交替。
    间距<2根原始K线时不构成笔（第二种情况）：若 cur 已是某笔端点则忽略新分型、保留端点；
    若 cur 仍为待定起点则采用更极值的分型。"""
    bis = []
    if len(fxs) < 2:
        return bis
    cur = fxs[0]
    established = False
    for k in range(1, len(fxs)):
        nxt = fxs[k]
        if nxt[1] == cur[1]:
            continue  # 防御：fxs 应已交替
        gap = mbars[nxt[0]]["i"] - mbars[cur[0]]["i"]
        if gap >= 2:  # 顶底间至少一根原始K线 → 成笔
            dirv = 1 if (cur[1] == "bottom" and nxt[1] == "top") else -1
            bis.append((cur[0], nxt[0], dirv))
            cur = nxt
            established = True
        else:
            if established:
                pass  # 端点已确立：忽略太近的新分型，等待下一个
            else:
                if nxt[1] == "top" and mbars[nxt[0]]["h"] > mbars[cur[0]]["h"]:
                    cur = nxt
                elif nxt[1] == "bottom" and mbars[nxt[0]]["l"] < mbars[cur[0]]["l"]:
                    cur = nxt
    return bis


def _bi_high(mbars, b):
    return mbars[b[1]]["h"] if b[2] == 1 else mbars[b[0]]["h"]


def _bi_low(mbars, b):
    return mbars[b[1]]["l"] if b[2] == -1 else mbars[b[0]]["l"]


# ---------------- 线段（第65/67课：特征序列分型）----------------
def _three_bi_overlap(mbars, b0, b1, b2):
    r = []
    for b in (b0, b1, b2):
        if b[2] == 1:  # 上升笔：低点=起始底，高点=终止顶
            r.append((mbars[b[0]]["l"], mbars[b[1]]["h"]))
        else:           # 下降笔：高点=起始顶，低点=终止底
            r.append((mbars[b[1]]["l"], mbars[b[0]]["h"]))
    lo = max(x[0] for x in r)
    hi = min(x[1] for x in r)
    return lo < hi


def _case2_ok(mbars, bis, top_bis_idx):
    """第67课情况二：特征序列有缺口时，需反向序列出现分型。
    代理判定：自顶分型对应顶笔之后，存在一根下降笔其低点跌破顶笔之前上升笔的低点（确认反转）。"""
    if top_bis_idx < 1:
        return False
    prev_up = bis[top_bis_idx - 1]
    prev_low = _bi_low(mbars, prev_up)
    for k in range(top_bis_idx, len(bis)):
        b = bis[k]
        if b[2] == -1 and _bi_low(mbars, b) < prev_low:
            return True
    return False


def _seg_end(mbars, bis, start, seg_dir):
    """从 start 起、方向 seg_dir 的线段，返回其结束处的 bis 索引（含）。无则 None。"""
    ch, ch_biidx = [], []
    for k in range(start, len(bis)):
        b = bis[k]
        if seg_dir == 1 and b[2] == -1:        # 上升线段的特征序列 = 下降笔
            ch.append((mbars[b[0]]["h"], mbars[b[1]]["l"]))
            ch_biidx.append(k)
        elif seg_dir == -1 and b[2] == 1:      # 下降线段的特征序列 = 上升笔
            ch.append((mbars[b[1]]["h"], mbars[b[0]]["l"]))
            ch_biidx.append(k)
    if len(ch) < 3:
        return None
    std = _merge_klines_src(ch)  # [h, l, src]
    for p in range(1, len(std) - 1):
        hp, lp = std[p][0], std[p][1]
        if seg_dir == 1:
            is_top = (hp > std[p - 1][0] and hp > std[p + 1][0]
                      and lp > std[p - 1][1] and lp > std[p + 1][1])
            if not is_top:
                continue
            # 情况一：第一二元素无缺口（价区重叠）
            gap = std[p - 1][1] > std[p][0]
            if not gap:
                return ch_biidx[std[p][2]]
            elif _case2_ok(mbars, bis, ch_biidx[std[p][2]]):
                return ch_biidx[std[p][2]]
        else:
            is_bot = (lp < std[p - 1][1] and lp < std[p + 1][1]
                      and hp < std[p - 1][0] and hp < std[p + 1][0])
            if not is_bot:
                continue
            gap = std[p][0] > std[p - 1][1]
            if not gap:
                return ch_biidx[std[p][2]]
            elif _case2_ok(mbars, bis, ch_biidx[std[p][2]]):
                return ch_biidx[std[p][2]]
    return None


def _segments(mbars, bis):
    if len(bis) < 3:
        return []
    segs, i, prev_dir = [], 0, None
    n = len(bis)
    while i + 2 < n:
        seg_dir = bis[i][2]
        # 线段方向必须与前一段相反（第65课：线段必然上下交替）
        if prev_dir is not None and seg_dir == prev_dir:
            i += 1
            continue
        if not _three_bi_overlap(mbars, bis[i], bis[i + 1], bis[i + 2]):
            i += 1
            continue
        end = _seg_end(mbars, bis, i, seg_dir)
        if end is None or end <= i + 1:
            i += 1
            continue
        seg_bis = bis[i:end + 1]
        hi = max(_bi_high(mbars, b) for b in seg_bis)
        lo = min(_bi_low(mbars, b) for b in seg_bis)
        segs.append({"start": i, "end": end, "dir": seg_dir, "high": hi, "low": lo})
        prev_dir = seg_dir
        i = end  # 下一线段自该处重叠延伸（端点 bi 方向相反，自然交替）
    return segs


# ---------------- 中枢（第17/20/83课：≥3 连续线段重叠）----------------
def _zhongshu(mbars, segs):
    zs_list = []
    for i in range(len(segs) - 2):
        s0, s1, s2 = segs[i], segs[i + 1], segs[i + 2]
        lo = max(s0["low"], s1["low"], s2["low"])
        hi = min(s0["high"], s1["high"], s2["high"])
        if lo < hi:
            zs_list.append({"high": round(hi, 3), "low": round(lo, 3), "seg_start": i})
    if not zs_list:
        return None
    return zs_list[-1]  # 取最近的中枢


# ---------------- 背驰（第15/24课：A-B-C + 黄白线回0轴）----------------
def _seg_span(mbars, bis, seg):
    i0 = mbars[bis[seg["start"]][0]]["i"]
    i1 = mbars[bis[seg["end"]][1]]["i"]
    return i0, i1


def _hist_area(hist, i0, i1):
    return sum(abs(x) for x in hist[i0:i1 + 1])


def _beichi(mbars, bis, segs, diff, dea, hist, zs=None):
    """返回 (是否背驰, 详情)。基于 MACD 柱面积：C 段 < A 段，且中间 B 把黄白线拉回 0 轴附近。
    第15课铁律：没有中枢就没有趋势、没有背驰 —— 无中枢(zs=None)时不判背驰。"""
    if zs is None:
        return False, None
    down_segs = [s for s in segs if s["dir"] == -1]
    if len(down_segs) < 2:
        return False, None
    C = down_segs[-1]
    A = down_segs[-2]
    ci0, ci1 = _seg_span(mbars, bis, C)
    ai0, ai1 = _seg_span(mbars, bis, A)
    area_c = _hist_area(hist, ci0, ci1)
    area_a = _hist_area(hist, ai0, ai1)
    if area_a <= 0:
        return False, None
    # B 中枢在 A、C 之间：黄白线须被拉回 0 轴附近（min|dea| 接近 0）
    mid0, mid1 = ai1, ci0
    if mid1 <= mid0:
        between_min_abs = min(abs(x) for x in dea[ai0:ci1 + 1])
    else:
        between_min_abs = min(abs(x) for x in dea[mid0:mid1 + 1])
    pulled = between_min_abs < max(0.3, 0.15 * abs(dea[-1]) + 1e-9)
    if area_c < area_a * 0.9 and pulled:
        return True, {"area_a": round(area_a, 3), "area_c": round(area_c, 3),
                      "ratio": round(area_c / area_a, 3),
                      "between_min_abs_dea": round(between_min_abs, 4)}
    return False, None


# ---------------- 买卖点（第20/21/53课）----------------
def _buypoints(mbars, bis, segs, zs, beichi, dates=None):
    def low_date(seg):
        """返回 seg 最低点对应的交易日（用于前端 marker 定位）。"""
        if dates is None:
            return None
        seg_bis = bis[seg["start"]:seg["end"] + 1]
        best, bd = None, None
        for b in seg_bis:
            lo = _bi_low(mbars, b)
            if best is None or lo < best - 1e-9:
                best = lo
                idx = b[1] if b[2] == -1 else b[0]
                bd = dates[mbars[idx]["i"]]
        return bd

    bps = []
    if not segs:
        return bps
    last_seg = segs[-1]
    # 一类买点：末段为下降段且背驰（趋势/盘整背驰末端）
    if last_seg["dir"] == -1 and beichi:
        bp_price = last_seg["low"]
        bps.append({"type": "一类买点", "price": round(bp_price, 3),
                    "date": low_date(last_seg),
                    "note": "末段背驰转折点（第21课）：背驰段面积小于前段，黄白线回0轴"})
        # 二类买点：一买后回升再回踩不破一买低
        # 找一买之后出现的下降段，其 low > 一买 low
        for s in segs[last_seg["start"] + 1:]:
            if s["dir"] == -1 and s["low"] > bp_price:
                bps.append({"type": "二类买点", "price": round(s["low"], 3),
                            "date": low_date(s),
                            "note": "一买后回抽不破前低，次级别确认（第21课）"})
                break
    # 三类买点：离开中枢后回踩不进中枢（低点 >= ZG=中枢上沿）
    if zs:
        # 找中枢之后是否有上升段离开（high > zs.high）再下降段回踩 low >= zs.high
        zs_end_seg = zs.get("seg_start", 0) + 2
        if zs_end_seg >= len(segs):
            zs_end_seg = len(segs) - 1
        broke = False
        for s in segs[zs_end_seg:]:
            if s["dir"] == 1 and s["high"] > zs["high"]:
                broke = True
            if broke and s["dir"] == -1 and s["low"] >= zs["high"]:
                bps.append({"type": "三类买点", "price": round(s["low"], 3),
                            "date": low_date(s),
                            "note": "突破中枢后回踩不进中枢（低点≥ZG），第20课"})
                break
    # 去重（同一价格只留一条）
    seen = set()
    uniq = []
    for b in bps:
        key = (b["type"], b["price"])
        if key not in seen:
            seen.add(key)
            uniq.append(b)
    return uniq


# ---------------- 防狼术（第103课：MACD 黄白线 0 轴）----------------
def _fanglang(diff, dea):
    d0, e0 = diff[-1], dea[-1]
    if d0 > 0 and e0 > 0:
        status = "online"      # 黄白线在0轴上方，多头主导，安全
    elif d0 < 0 and e0 < 0:
        status = "risk"        # 0轴下，空头主导，必须远离
    else:
        status = "watch"
    return {"diff": round(d0, 4), "dea": round(e0, 4), "status": status}


# ---------------- 主入口 ----------------
def chan_from_bars(dates, opens, highs, lows, closes, vols):
    n = len(closes)
    res = dict(ok=True, bars=n, fenxing=[], zhongshu=None, buypoints=[],
               beichi=False, ma={"status": "na", "diff": None, "dea": None},
               summary="数据不足", score=50, label="—")
    if n < 30:
        res["summary"] = "不足 30 根日线，无法判定"
        return res

    diff, dea, hist = _macd(closes)
    mbars = _inclusion(highs, lows)
    m = len(mbars)
    if m < 5:
        res["summary"] = "包含处理后 K 线过少，无法分型"
        return res

    # 分型
    fxs = _fenxing(mbars)
    fx_marks = []
    for j, t in fxs[-40:]:
        oi = mbars[j]["i"]
        fx_marks.append({"date": dates[oi], "type": t,
                         "price": round(mbars[j]["h"] if t == "top" else mbars[j]["l"], 3)})
    res["fenxing"] = fx_marks

    # 笔
    bis = _bi(mbars, fxs)
    if len(bis) < 2:
        # 仅能判底分型反弹暗示（第107课）
        last_bottom = None
        for j, t in fxs:
            if t == "bottom":
                last_bottom = j
        if last_bottom is not None and last_bottom == fxs[-1][0]:
            res["label"] = "底分型初成"
            res["summary"] = "最新出现底分型，可观察短线反弹（第107课），但笔/线段未确认"
            res["score"] = 58
        return res

    # 线段
    segs = _segments(mbars, bis)

    # 中枢
    zs = _zhongshu(mbars, segs)
    res["zhongshu"] = zs

    # 背驰
    beichi, bdetail = _beichi(mbars, bis, segs, diff, dea, hist, zs)
    res["beichi"] = beichi
    if bdetail:
        res["beichi_detail"] = bdetail

    # 买卖点
    bps = _buypoints(mbars, bis, segs, zs, beichi, dates)
    res["buypoints"] = bps

    # 防狼术（第103课：MACD 黄白线 0 轴）
    fl = _fanglang(diff, dea)
    ma5 = _sma(closes, 5)
    ma10 = _sma(closes, 10)
    res["ma"] = {"status": fl["status"], "diff": fl["diff"], "dea": fl["dea"],
                 "ma5": round(ma5, 3) if ma5 else None,
                 "ma10": round(ma10, 3) if ma10 else None}

    # 结论 / 评分
    label, score, summ = _conclude(res, segs[-1] if segs else None, closes)
    res["label"] = label
    res["score"] = score
    res["summary"] = summ
    res["segments"] = len(segs)
    res["bi_count"] = len(bis)
    return res


def _conclude(res, last_seg, closes):
    bps = res["buypoints"]
    zs = res["zhongshu"]
    fl = res["ma"]
    score = 50
    if any(b["type"] == "一类买点" for b in bps):
        score += 32
    elif any(b["type"] == "二类买点" for b in bps):
        score += 24
    elif any(b["type"] == "三类买点" for b in bps):
        score += 26
    elif res.get("label") == "底分型初成":
        score += 12
    if res["beichi"] and not bps:
        score += 8
    # 防狼术（第103课）：MACD 黄白线 0 轴
    if fl["status"] == "online":
        score += 12
    elif fl["status"] == "watch":
        score += 2
    elif fl["status"] == "risk":
        score -= 22
    # 高位远离中枢且无背驰 → 追高风险
    if zs and closes[-1] > zs["high"] * 1.15 and not res["beichi"] and last_seg and last_seg["dir"] == 1:
        score -= 12
    score = max(0, min(100, score))

    parts = []
    if bps:
        parts.append("、".join(b["type"] for b in bps) + "信号出现")
    elif res["beichi"]:
        parts.append("末端背驰（未落成买点）")
    if zs:
        parts.append("中枢[%s,%s]" % (zs["low"], zs["high"]))
    fl_txt = {"online": "MACD黄白线在0轴上方（防狼术安全，第103课）",
              "watch": "MACD黄白线在0轴附近（警惕）",
              "risk": "MACD黄白线在0轴下（防狼术预警，远离，第103课）",
              "na": ""}.get(fl["status"], "")
    if fl_txt:
        parts.append(fl_txt)
    label = (bps[0]["type"] if bps else
             ("日线背驰" if res["beichi"] else
              ("底分型反弹" if res.get("label") == "底分型初成" else
               ("上升未背驰·慎追" if (zs and closes[-1] > zs["high"]) else "震荡"))))
    summ = "；".join(parts) if parts else "无明确买卖点，处于震荡"
    return label, score, summ


