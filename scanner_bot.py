import os, sys, time, json, base64, requests
from concurrent.futures import ThreadPoolExecutor
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone, time as dtime


def _env(*names):
    return "".join(str(next((os.environ.get(n) for n in names if os.environ.get(n)), "")).split())


FINMIND_TOKEN = _env("FINMIND_TOKEN")
LINE_TOKEN = _env("LINE_CHANNEL_ACCESS_TOKEN", "LINE_TOKEN", "LINE_ACCESS_TOKEN")
LINE_USER_ID = _env("LINE_USER_ID", "USER_ID")
APP_URL = os.environ.get("STREAMLIT_APP_URL", "https://james-stockapp." + "streamlit.app")
GH_TOKEN = _env("GITHUB_TOKEN", "GH_TOKEN")
GH_REPO = _env("GITHUB_REPO", "GH_REPO")
GH_API_BASE = "https://api.github." + "com/repos/"

# 網址刻意拆開相加（避免貼上時被自動轉成超連結而損壞）
FINMIND_URL = "https://api.finmindtrade." + "com/api/v4/data"
TWSE_OPENAPI_URL = "https://openapi.twse." + "com.tw/v1/opendata/t187ap03_L"
TPEX_OPENAPI_URL = "https://www.tpex." + "org.tw/openapi/v1/mopsfin_t187ap03_O"
LINE_PUSH_URL = "https://api.line." + "me/v2/bot/message/push"

TW_TZ = timezone(timedelta(hours=8))
TECH_IND = {"半導體業", "電腦及週邊設備業", "電子零組件業", "光電業", "通信網路業", "電子通路業", "資訊服務業", "其他電子業"}
TECH_CODES = {"24", "25", "26", "27", "28", "29", "30", "31"}
HDR = {"User-Agent": "Mozilla/5.0"}


# ================= 共用規則（rules.json）=================
RULE_DEFAULTS = {
    "be_trigger": 0.065, "be_lock": 0.025, "take_profit": 0.12, "close_stop": 0.065,
    "max_hold": 18, "a_shadow_live": 0.40,
    "c_rsi": 30, "c_rsi_bear": 28, "c_bias": 0.10, "min_vol": 1000, "min_price": 20,
    "cand_top": 12, "top_n": 5, "alert_min_elapsed": 30,
    "wave_short_days": 140, "wave_short_scale": 0.65,
    "wave_long_days": 480, "wave_long_scale": 1.15
}

def load_rules(section):
    """讀取同資料夾的 rules.json：common 為三支共用值、section 為本檔專屬覆寫；缺檔或欄位錯誤時用內建預設"""
    rules = dict(RULE_DEFAULTS)
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules.json"), encoding="utf-8") as f:
            raw = json.load(f)
        for k, v in {**raw.get("common", {}), **raw.get(section, {})}.items():
            if k in rules:
                try:
                    rules[k] = type(rules[k])(v)
                except (TypeError, ValueError):
                    print(f"rules.json 欄位 {k} 格式錯誤，沿用預設 {rules[k]}")
    except Exception as e:
        print(f"rules.json 讀取略過，使用內建預設：{e}")
    return rules


R = load_rules("scanner")
_m = lambda p: round(1 + p, 6)  # 百分比 → 倍率（0.065 → 1.065；負數為下跌倍率）
STOP_M, LOCK_M = _m(-R["close_stop"]), _m(R["be_lock"])
STOP_TXT, LOCK_TXT = f"-{R['close_stop'] * 100:.1f}%", f"漲{R['be_trigger'] * 100:.1f}%鎖利"

def fmt_tick(p, is_etf=False):
    """依台股真實升降單位對齊並格式化價格（千金股 5 元整數、500~1000 元整數、50~500 元 1 位小數、50 元以下 2 位小數）"""
    if p is None or pd.isna(p) or p <= 0:
        return "—"
    if is_etf:
        step = 0.01 if p < 50 else 0.05
        return f"{round(round(p / step) * step, 2):.2f}"
    if p >= 1000:
        return f"{int(round(p / 5.0) * 5)}"
    if p >= 500:
        return f"{int(round(p))}"
    if p >= 100:
        return f"{round(p * 2) / 2:.1f}"
    if p >= 50:
        return f"{round(p, 1):.1f}"
    step = 0.01 if p < 10 else 0.05
    return f"{round(round(p / step) * step, 2):.2f}"


# ================= 技術指標 =================
def calc_rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    return 100 - (100 / (1 + g / l))


def _true_range(df):
    pc = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)


def calc_atr(df, p=14):
    return _true_range(df).rolling(p).mean()

def calc_dynamic_target(df, cc, m20, m60, is_etf=False):
    """依據波浪轉折、黃金分割與 ATR 波動率，動態計算(目標停利價, 目標說明, 動態觸發%, 動態鎖利%, 鎖利文字)"""
    ft = lambda v: fmt_tick(v, is_etf)
    hi, lo = df["High"], df["Low"]
    h60, l60 = float(hi.iloc[-60:].max()), float(lo.iloc[-60:].min())
    sw = max(h60 - l60, 1e-6)

    # 1. 依 ATR 波動率動態調整保本鎖利門檻（限制在 6.5% ~ 15.0%，鎖利隨之放大為觸發幅度的 40%）
    atr_v = float(calc_atr(df, 14).iloc[-1]) if len(df) >= 15 else cc * 0.025
    atr_pct = (atr_v / max(cc, 1e-6)) if not pd.isna(atr_v) else 0.025
    dyn_trig = min(max(atr_pct * 2.8, R["be_trigger"]), 0.15)
    dyn_lock = max(dyn_trig * 0.4, R["be_lock"])
    lock_txt = f"漲{dyn_trig * 100:.1f}%鎖利{ft(cc * (1 + dyn_lock))}"

    # 2. 抓取 ZigZag 波浪主升滿足點（第 1 浪幅度的 1.618 倍）
    zz = min(max(atr_pct * 3.2, 0.04), 0.14)
    pivots, _, _, _ = _zigzag(df.iloc[-min(len(df), R["wave_short_days"]):], zz)
    wave_tgt = None
    if len(pivots) >= 3 and pivots[-3][0] == "L" and pivots[-2][0] == "H" and pivots[-1][0] == "L":
        w1 = pivots[-2][2] - pivots[-3][2]
        if w1 > 0 and pivots[-1][2] > pivots[-3][2]:
            wave_tgt = pivots[-1][2] + w1 * 1.618

    # 3. 依位階決定主要停利目標（確保目標價高於現價 4% 以上，修正月線低於現價的矛盾）
    min_tgt = cc * 1.04
    if cc < m60:
        cands = [
            (m20, "月線"), (m60, "季線"),
            (l60 + sw * 0.382, "Fib0.382"), (l60 + sw * 0.500, "Fib0.5"), (l60 + sw * 0.618, "Fib0.618")
        ]
        valid = [(p, nm) for p, nm in cands if p >= min_tgt]
        tgt_p, tgt_nm = min(valid, key=lambda x: x[0]) if valid else (cc * (1 + dyn_trig), "波幅測距")
        return tgt_p, f"反彈{tgt_nm}({ft(tgt_p)})落袋", dyn_trig, dyn_lock, lock_txt
    else:
        fib_ext = h60 + sw * 0.272
        atr_tgt = cc + atr_v * 4.5
        tgt_p = wave_tgt if (wave_tgt and wave_tgt >= min_tgt) else max(fib_ext, atr_tgt, min_tgt)
        tgt_nm = "波浪1.618x" if (wave_tgt and wave_tgt >= min_tgt) else "波段測距"
        return tgt_p, f"{tgt_nm}({ft(tgt_p)})", dyn_trig, dyn_lock, lock_txt

def detect_market_wave(twii_df):
    """利用 ZigZag 轉折與季線位階，判讀加權指數當下波浪位階"""
    if twii_df is None or len(twii_df) < 60:
        return "波浪資料計算中"
    cl = twii_df["Close"]
    cc, m60 = float(cl.iloc[-1]), float(cl.rolling(60).mean().iloc[-1])
    pivots, _, _, _ = _zigzag(twii_df.iloc[-120:], 0.035)
    if len(pivots) < 3:
        return "多頭趨勢延伸" if cc >= m60 else "空頭修正波段"

    last_type, _, last_p = pivots[-1]
    prev_type, _, prev_p = pivots[-2]
    p3_type, _, p3_p = pivots[-3]

    if cc >= m60:  # 多頭位階：判讀 1~5 浪
        if last_type == "L":
            if len(pivots) >= 5 and last_p > p3_p and p3_p > pivots[-5][2]:
                return "多頭第 5 浪末升段（留意高檔背離）"
            return "多頭第 3 浪主升段（順勢偏多）" if last_p > p3_p else "多頭第 1 浪起漲測底"
        else:
            return "多頭第 4 浪回檔整理" if (len(pivots) >= 4 and prev_p > pivots[-4][2]) else "多頭第 2 浪回測支撐"
    else:  # 空頭位階（季線之下）：判讀 A-B-C 修正浪
        if last_type == "L":
            return "空頭 B 浪反彈（反彈遇壓宜減碼）"
        else:
            return "空頭 C 浪主跌段（嚴控持股水位）" if last_p < p3_p else "空頭 A 浪初跌段"



def calc_supertrend(df, period=10, multiplier=3.0):
    """SuperTrend：回傳 (指標線, 方向)；方向 1=多頭（線在下方）、-1=空頭"""
    high, low, close, n = df["High"].values, df["Low"].values, df["Close"].values, len(df)
    atr = _true_range(df).ewm(alpha=1 / period, min_periods=period, adjust=False).mean().values
    hl2 = (high + low) / 2.0
    basic_ub, basic_lb = hl2 + multiplier * atr, hl2 - multiplier * atr
    fub, flb = np.copy(basic_ub), np.copy(basic_lb)
    st_dir, st_line = np.ones(n, dtype=int), np.full(n, np.nan)
    for i in range(1, n):
        if np.isnan(atr[i]):
            continue
        if np.isnan(fub[i - 1]):
            st_dir[i] = 1 if close[i] > fub[i] else -1
        else:
            fub[i] = basic_ub[i] if (basic_ub[i] < fub[i - 1] or close[i - 1] > fub[i - 1]) else fub[i - 1]
            flb[i] = basic_lb[i] if (basic_lb[i] > flb[i - 1] or close[i - 1] < flb[i - 1]) else flb[i - 1]
            if st_dir[i - 1] == -1 and close[i] > fub[i - 1]:
                st_dir[i] = 1
            elif st_dir[i - 1] == 1 and close[i] < flb[i - 1]:
                st_dir[i] = -1
            else:
                st_dir[i] = st_dir[i - 1]
        st_line[i] = flb[i] if st_dir[i] == 1 else fub[i]
    return pd.Series(st_line, index=df.index), pd.Series(st_dir, index=df.index)


def _swings(df, kind):
    """近 34 根分左右兩半，取兩個低點(W)或高點(M)與其間區間"""
    win = df.iloc[-35:-1]
    col = "Low" if kind == "W" else "High"
    a, b = win.iloc[:17][col], win.iloc[17:][col]
    if kind == "W":
        return float(a.min()), float(b.min()), win.loc[a.idxmin():b.idxmin()]
    return float(a.max()), float(b.max()), win.loc[a.idxmax():b.idxmax()]


def _zigzag(w_df, zz):
    """ATR 動態轉折（轉折幅度 zz）：回傳 (pivots, trend, last_p, last_i)；pivots 元素為 (H/L, 位置, 價格)。改用 list 取值，結果與逐筆 iloc 完全相同"""
    hi_a, lo_a = w_df["High"].to_numpy(dtype=float).tolist(), w_df["Low"].to_numpy(dtype=float).tolist()
    pivots = []
    trend_w, last_p, last_i = 0, float(w_df["Close"].iloc[0]), 0
    for idx_w in range(1, len(hi_a)):
        hi_w, lo_w = hi_a[idx_w], lo_a[idx_w]
        if trend_w == 0:
            if hi_w >= last_p * (1 + zz):
                pivots.append(("L", last_i, last_p)); trend_w, last_p, last_i = 1, hi_w, idx_w
            elif lo_w <= last_p * (1 - zz):
                pivots.append(("H", last_i, last_p)); trend_w, last_p, last_i = -1, lo_w, idx_w
        elif trend_w == 1:
            if hi_w > last_p:
                last_p, last_i = hi_w, idx_w
            elif lo_w <= last_p * (1 - zz):
                pivots.append(("H", last_i, last_p)); trend_w, last_p, last_i = -1, lo_w, idx_w
        else:
            if lo_w < last_p:
                last_p, last_i = lo_w, idx_w
            elif hi_w >= last_p * (1 + zz):
                pivots.append(("L", last_i, last_p)); trend_w, last_p, last_i = 1, hi_w, idx_w
    return pivots, trend_w, last_p, last_i


def detect_patterns(df, strict=False):
    """底部反轉、K線組合與中繼型態（含 W底突破、看漲旗型）→ (標籤, 加分)；strict=True 為看板自選股用，會先過濾位階不佳者"""
    if len(df) < 35:
        return [], 0
    o, h, l, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close")]
    op, cp, lp = [float(df[k].iloc[-2]) for k in ("Open", "Close", "Low")]
    lp5 = float(df["Low"].iloc[-6:-1].min())
    body, l_shd, u_shd = abs(c - o), min(c, o) - l, h - max(c, o)
    pct = (c - cp) / cp * 100 if cp > 0 else 0.0
    cs, vs = df["Close"], df["Volume"]

    ma240 = float(cs.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    has_240 = ma240 is not None and not pd.isna(ma240)
    strong_pull = (c > cp) or (c > o and (c - o) / max(o, 1e-6) >= 0.012 and c >= h - (h - l) * 0.25)
    below_240 = has_240 and l < ma240 * 0.985 and c > o and strong_pull and l >= lp * 0.995
    reclaim_240 = has_240 and float(df["Low"].iloc[-3:].min()) < ma240 and c > ma240 * 1.005 and c > o

    base_bo, deep_bot = False, below_240
    if len(df) >= 60:
        ma20, ma60 = float(cs.rolling(20).mean().iloc[-1]), float(cs.rolling(60).mean().iloc[-1])
        rsi = float(calc_rsi(cs, 14).iloc[-1])
        base_bo = float(cs.iloc[-6:-1].min()) < ma60 and c > ma20 and c > ma60 and ((c > o and pct >= 3.0) or pct >= 4.0) and rsi <= 76.0
        if not has_240 and c < ma60 * 0.84 and (rsi <= 34.0 or (c - ma20) / ma20 <= -0.09) and strong_pull and l >= lp * 0.985:
            deep_bot = True
        if strict:
            b20, b60 = (c - ma20) / ma20, (c - ma60) / ma60
            s60 = df.iloc[-60:]
            fib786 = float(s60["High"].max()) - float(s60["High"].max() - s60["Low"].min()) * 0.786
            if c < ma60:
                if not ((rsi <= 35.0 or b20 <= -0.085) and (deep_bot or reclaim_240 or abs(l - fib786) / fib786 <= 0.025)):
                    return [], 0
            elif not base_bo and (c < ma20 * 0.99 or rsi > 66.0 or b60 > 0.10):
                return [], 0

    tags, bonus = [], 0

    def add(tag, pts):
        nonlocal bonus
        tags.append(tag)
        bonus += pts

    is_ham = l_shd >= max(body, c * 0.003) * 1.5 and u_shd <= l_shd * 0.4
    if l < lp5 and c > lp5 and (c >= o or is_ham):
        add("🔨破底翻", 35)
    elif is_ham:
        add("🔨鎚子止跌", 25)

    is_eng = cp < op and c > o and o <= cp * 1.003 and c >= op
    if is_eng:
        add("🔥多頭吞噬", 35)

    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    is_ms = (op2 - cp2 > cp2 * 0.015) and (abs(cp - op) <= (op2 - cp2) * 0.45) and c > o and c >= (op2 + cp2) / 2.0
    if is_ms and not is_eng:
        add("🌟晨星反轉", 35)
    if base_bo:
        add("🚀築底突破", 40)
    if ((cp < op and c > o and c >= cp + (op - cp) * 0.5 and pct >= 2.5) or (c > o and pct >= 3.5 and u_shd <= body * 0.35) or reclaim_240) \
            and not (is_eng or is_ms or base_bo):
        add("⚡長紅反攻", 30)
    if not tags and deep_bot:
        add("🧲底部止跌", 30)

    sub12 = df.iloc[-13:-1]
    if len(sub12) >= 10:
        hmax, hmin = float(sub12["High"].max()), float(sub12["High"].rolling(4).max().dropna().min())
        if hmax > 0 and (hmax - hmin) / hmax <= 0.025 and float(sub12["Low"].iloc[6:].min()) > float(sub12["Low"].iloc[:6].min()) * 1.012 and c >= hmax * 0.995:
            add("📐上升三角", 30)

    l1, l2, mid = _swings(df, "W")
    if len(mid) >= 5 and l1 > 0:
        neck = float(mid["High"].max())
        if l2 >= l1 * 0.985 and (neck - l1) / l1 >= 0.045 and cp <= neck * 1.005 and c > neck and c > o and float(vs.iloc[-1]) > float(vs.iloc[-11:-1].mean()) * 1.15:
            add("🇼W底突破", 45)

    pole_low, pole_high, flag = float(df["Low"].iloc[-24:-10].min()), float(df["High"].iloc[-16:-6].max()), df.iloc[-8:-1]
    if pole_low > 0 and (pole_high - pole_low) / pole_low >= 0.14 and len(flag) >= 6:
        fh1, fh2 = float(flag["High"].iloc[:3].max()), float(flag["High"].iloc[-3:].max())
        fl1, fl2 = float(flag["Low"].iloc[:3].min()), float(flag["Low"].iloc[-3:].min())
        if fh2 < fh1 and fl2 <= fl1 and fl2 > pole_low + (pole_high - pole_low) * 0.45 \
                and float(flag["Volume"].mean()) < float(vs.iloc[-20:-8].mean()) * 0.85 and c > fh2 and c > o and pct >= 2.0:
            add("🚩看漲旗型", 40)
    # 1. 一陽穿三線（5/10/20日線糾結後長紅帶量突破）
    if len(df) >= 20:
        ma5_v, ma10_v, ma20_v = float(cs.rolling(5).mean().iloc[-1]), float(cs.rolling(10).mean().iloc[-1]), float(cs.rolling(20).mean().iloc[-1])
        ma_max, ma_min = max(ma5_v, ma10_v, ma20_v), min(ma5_v, ma10_v, ma20_v)
        if ma_min > 0 and (ma_max - ma_min) / ma_min <= 0.025 and o <= ma_min * 1.005 and c > ma_max and pct >= 3.0 \
                and float(vs.iloc[-1]) > float(vs.iloc[-6:-1].mean()) * 1.3:
            add("一陽穿三線", 40)

    # 2. 島狀反轉（低檔整理後跳空向上開高突破前期空方缺口）
    if len(df) >= 20:
        sub_isl = df.iloc[-20:-1]
        gap_down_lvl = None
        for k in range(len(sub_isl) - 3, 0, -1):
            if float(sub_isl["High"].iloc[k]) < float(sub_isl["Low"].iloc[k - 1]) * 0.992:
                gap_down_lvl = float(sub_isl["High"].iloc[k])
                break
        if gap_down_lvl and l > float(df["High"].iloc[-2]) * 1.003 and c > o and c >= gap_down_lvl:
            add("島狀反轉", 45)

    # 3. 自適應多時間尺度艾略特波浪理論（讀取 rules.json 可調時間 + ATR 動態轉折）
    if len(df) >= min(R["wave_short_days"], 80):
        atr_v = float(calc_atr(df, 14).iloc[-1]) if len(df) >= 15 else c * 0.025
        atr_pct = (atr_v / max(c, 1e-6)) if not pd.isna(atr_v) else 0.025
        base_zz = min(max(atr_pct * 3.2, 0.04), 0.14)
        vol_ok = float(vs.iloc[-1]) > float(vs.iloc[-11:-1].mean()) * 1.2

        scales = (
            (R["wave_short_days"], R["wave_short_scale"], "中短"),
            (R["wave_long_days"], R["wave_long_scale"], "大浪"),
        )
        for lookback, scale, lvl_tag in scales:
            if len(df) < lookback:
                continue
            zz = min(max(base_zz * scale, 0.035), 0.16)
            w_df = df.iloc[-int(lookback):-1]
            pivots, trend_w, last_p, last_i = _zigzag(w_df, zz)

            if len(pivots) >= 4:
                p0, p1, p2, p3 = pivots[-4], pivots[-3], pivots[-2], pivots[-1]
                if p1[0] == "L" and p2[0] == "H" and p3[0] == "L":
                    w1_len = p2[2] - p1[2]
                    ret2 = (p2[2] - p3[2]) / max(w1_len, 1e-6)
                    if w1_len > 0 and p3[2] > p1[2] * 1.01 and 0.35 <= ret2 <= 0.80 \
                            and cp <= p2[2] * 1.005 and c > p2[2] and c > o and vol_ok:
                        add(f"🌊第3浪主升({lvl_tag})", 50)

                if p0[0] == "H" and p1[0] == "L" and p2[0] == "H" and p3[0] == "L":
                    wa_len, wc_len = p0[2] - p1[2], p2[2] - p3[2]
                    if wa_len > 0 and p2[2] < p0[2] and 0.60 <= (wc_len / wa_len) <= 1.65 \
                            and l >= p3[2] * 0.985 and c > o and c > cp:
                        add(f"🌊C浪止跌({lvl_tag})", 45)

            if len(pivots) >= 5:
                p0, p1, p2, p3, p4 = pivots[-5], pivots[-4], pivots[-3], pivots[-2], pivots[-1]
                if p0[0] == "L" and p1[0] == "H" and p2[0] == "L" and p3[0] == "H" and p4[0] == "L":
                    w1_len, w3_len = p1[2] - p0[2], p3[2] - p2[2]
                    if w1_len > 0 and w3_len >= w1_len * 1.1 and p4[2] >= p1[2] * 0.985 \
                            and abs(l - p1[2]) / p1[2] <= 0.04 and c > o and c > cp:
                        add(f"🌊第4浪低接({lvl_tag})", 45)
    return tags, bonus



def detect_sell(df):
    """高檔反轉、M 頭破頸線與反彈遇 Fib 壓力收黑型態"""
    if len(df) < 60:
        return []
    o, h, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Close")]
    op, cp = float(df["Open"].iloc[-2]), float(df["Close"].iloc[-2])
    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    ma20, ma20p = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(20).mean().iloc[-2])
    ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
    h20 = float(df["High"].iloc[-20:].max())
    near_h = h >= h20 * 0.995 and float(calc_rsi(df["Close"], 14).iloc[-1]) >= 58.0

    tags = []
    if near_h and (cp2 - op2 > cp2 * 0.012) and abs(cp - op) <= (cp2 - op2) * 0.5 and c < o and c <= (op2 + cp2) / 2.0:
        tags.append("⚠️高檔夜星")
    elif near_h and cp > op and c < o and o >= cp * 0.997 and c <= op:
        tags.append("⚠️空頭吞噬")
    elif near_h and ((h - max(c, o)) >= max(abs(c - o), c * 0.003) * 1.2 or (h >= h20 and c < o)):
        tags.append("⚠️高檔避雷針")
    if cp >= ma20p and cp >= ma60 * 0.98 and c < ma20 and c < o and (c - cp) / cp * 100 <= -2.0:
        tags.append("⚠️破月線轉弱")

    # 低檔反彈觸及 Fib 0.500 或 0.618 壓力區收黑（短線停利提示）
    sub60 = df.iloc[-60:]
    h60, l60 = float(sub60["High"].max()), float(sub60["Low"].min())
    sw = h60 - l60
    if sw > 0 and c < ma60 and c < o and not tags:
        f5, f6 = h60 - sw * 0.5, h60 - sw * 0.618
        hit_fib = any(h >= lv * 0.992 and c <= lv * 1.015 for lv in (f5, f6))
        if hit_fib and (c < cp or (h - o) >= abs(c - o) * 0.5):
            tags.append("⚠️反彈遇壓")

    # M頭破頸線（支援左右峰高低差 ±6% 以內的標準與變形 M 頭）
    if len(df) >= 35:
        win = df.iloc[-35:]
        hi_arr = win["High"].astype(float).values
        lo_arr = win["Low"].astype(float).values
        best_pair = None
        for i in range(2, len(hi_arr) - 7):
            if hi_arr[i] >= max(hi_arr[max(0, i - 2):i + 3]):
                for j in range(i + 4, len(hi_arr) - 1):
                    if hi_arr[j] >= max(hi_arr[max(0, j - 2):min(len(hi_arr), j + 3)]):
                        p1, p2 = hi_arr[i], hi_arr[j]
                        neck = float(np.min(lo_arr[i:j + 1]))
                        if abs(p1 - p2) / max(p1, p2) <= 0.06 and min(p1, p2) >= neck * 1.035:
                            best_pair = (p1, p2, neck)
        if best_pair:
            _, _, neck = best_pair
            if c < neck * 0.995 and cp >= neck * 0.995 and "⚠️M頭破頸線" not in tags:
                tags.append("⚠️M頭破頸線")
    return tags


# ================= 資料來源 =================
def is_tw_trading_day(tw_now):
    """免維護自動判斷台股今日是否開盤（涵蓋週末、春節、國定連假與颱風假）"""
    if tw_now.weekday() >= 5:
        return False
    today_str = tw_now.strftime("%Y-%m-%d")

    # 1. 優先向證交所 MIS 查詢大盤最新交易日期（平日 09:00 後最準確）
    try:
        s = requests.Session()
        base = "https://mis.twse." + "com.tw/stock/"
        s.get(base + "fibest.jsp", headers=HDR, timeout=4)
        r = s.get(base + "api/getStockInfo.jsp?ex_ch=tse_t00.tw&json=1&delay=0", headers=HDR, timeout=4).json()
        if r.get("msgArray"):
            d = str(r["msgArray"][0].get("d", ""))
            if len(d) == 8:
                mis_date = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
                # 若現在已過開盤時間 (09:05)，但 MIS 報價日期仍不是今天，代表今日休市
                if tw_now.time() >= dtime(9, 5):
                    return mis_date == today_str
    except Exception as e:
        print(f"MIS 交易日檢查略過：{e}")

    # 2. 備援：檢查 Yahoo Finance 加權指數近 5 日是否包含今日（適用盤後 14:00 後）
    if tw_now.time() >= dtime(14, 0):
        try:
            df = yf.download("^TWII", period="5d", progress=False)
            if not df.empty:
                last_dt = df.index[-1].strftime("%Y-%m-%d")
                return last_dt == today_str
        except Exception:
            pass

    return True


def get_twii(lb=60):
    """加權指數 (^TWII)：證交所 MIS 即時行情（失敗改用 Yahoo）＋季線多空狀態"""
    try:
        df = yf.download("^TWII", period="18mo", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) < lb:
            return None
        ok = lambda v: v not in (None, "-", "")
        lp = lprev = None
        try:
            s, base = requests.Session(), "https://mis.twse." + "com.tw/stock/"
            s.get(base + "fibest.jsp", headers=HDR, timeout=4)
            r = s.get(base + "api/getStockInfo.jsp?ex_ch=tse_t00.tw&json=1&delay=0", headers=HDR, timeout=4).json()
            if r.get("msgArray"):
                info = r["msgArray"][0]
                lp = float(info["z"]) if ok(info.get("z")) else None
                lprev = float(info["y"]) if ok(info.get("y")) else None
        except Exception:
            pass
        if lp is None:
            try:
                meta = requests.get("https://" + "query1." + "finance.yahoo." + "com/v8/finance/chart/%5ETWII", headers=HDR, timeout=4).json()["chart"]["result"][0]["meta"]
                lp = float(meta["regularMarketPrice"])
                lprev = float(meta.get("previousClose") or meta.get("chartPreviousClose"))
            except Exception:
                pass
        cs = df["Close"].copy()
        if lp:
            cc, pc = lp, lprev or float(cs.iloc[-1])
            if abs(float(cs.iloc[-1]) - cc) > 1:
                cs = pd.concat([cs, pd.Series([cc])], ignore_index=True)
        else:
            cc, pc = float(cs.iloc[-1]), float(cs.iloc[-2])
        return {"close": cc, "pct": (cc - pc) / pc * 100, "ma60": float(cs.rolling(lb).mean().iloc[-1])}
    except Exception as e:
        print("get_twii 錯誤:", e)
        return None


def _fetch_openapi(url, tries=3):
    """OpenAPI 偶爾會 DNS／連線失敗，最多重試 3 次（間隔 3 秒）；回傳 list，失敗回傳 None"""
    for i in range(tries):
        try:
            r = requests.get(url, headers=HDR, timeout=12)
            if r.status_code == 200:
                return r.json()
            print(f"OpenAPI 回應 {r.status_code}（第 {i + 1}/{tries} 次）：{url}")
        except Exception as e:
            print(f"OpenAPI 讀取失敗（第 {i + 1}/{tries} 次）：{e}")
        if i < tries - 1:
            time.sleep(3)
    return None


def get_stocks():
    """上市櫃電子科技類股名單 {代號.TW/.TWO: {id, name}}；OpenAPI 取不到的市場，改用 twstock 內建名單補上（需安裝 twstock）"""
    smap = {}
    for url, suf, kc, kn, ki in [(TWSE_OPENAPI_URL, ".TW", "公司代號", "公司簡稱", "產業別"),
                                 (TPEX_OPENAPI_URL, ".TWO", "公司代號", "公司簡稱", "產業別")]:
        for x in _fetch_openapi(url) or []:
            c, n, ind = (str(x.get(k, "")).strip() for k in (kc, kn, ki))
            if len(c) == 4 and c.isdigit() and (ind in TECH_CODES or ind in TECH_IND):
                smap[c + suf] = {"id": c, "name": n}
    missing = [suf for suf in (".TW", ".TWO") if not any(k.endswith(suf) for k in smap)]
    if missing:
        try:
            import twstock
            print(f"OpenAPI 缺少 {missing}，改用 twstock 內建名單補上")
            for c, info in twstock.codes.items():
                suf = ".TW" if info.market == "上市" else ".TWO"
                if suf in missing and len(c) == 4 and c.isdigit() and info.type == "股票" and str(info.group).strip() in TECH_IND:
                    smap[c + suf] = {"id": c, "name": info.name}
        except Exception as e:
            print(f"twstock 備援無法使用（請在排程安裝 twstock）：{e}")
    return smap


def inst_5d(sid):
    """近 5 日三大法人買賣超（張）"""
    if not FINMIND_TOKEN:
        return 0
    try:
        res = requests.get(FINMIND_URL, timeout=8, params={
            "dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": sid,
            "start_date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"), "token": FINMIND_TOKEN}).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            recent = sorted(df["date"].unique())[-5:]
            return int(round(df[df["date"].isin(recent)]["net"].sum() / 1000))
    except Exception:
        pass
    return 0


def download_all(tickers, batch_size=200):
    """批次下載日K，只保留至少 125 個交易日的標的"""
    mdata = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        try:
            data = yf.download(batch, period="2y", group_by="ticker", progress=False, threads=True, auto_adjust=True)
            for t in batch:
                if t in data.columns.get_level_values(0):
                    d = data[t].dropna(subset=["Close", "Volume"])
                    if len(d) >= 125:
                        mdata[t] = d
        except Exception as e:
            print("批次下載錯誤:", e)
        time.sleep(0.15)
    return mdata


# ================= 三引擎選股 =================
def scan_stock(df, info, is_bear, min_vol=None, min_price=None):
    """單檔評估 → (引擎A, 引擎B, 引擎C) 各為訊號 dict 或 None"""
    none = (None, None, None)
    cl, op, hi, lo, vo = (df[k] for k in ("Close", "Open", "High", "Low", "Volume"))
    v5, cv, cc = float((vo / 1000).rolling(5).mean().iloc[-1]), float(vo.iloc[-1]) / 1000, float(cl.iloc[-1])
    if v5 < (R["min_vol"] if min_vol is None else min_vol) or cc < (R["min_price"] if min_price is None else min_price) or detect_sell(df):
        return none

    m5, m20, m120 = (float(cl.rolling(p).mean().iloc[-1]) for p in (5, 20, 120))
    m60s = cl.rolling(60).mean()
    m60, m60_20 = float(m60s.iloc[-1]), float(m60s.iloc[-21])
    m240 = float(cl.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    rs = calc_rsi(cl, 14)
    rsi, prsi = float(rs.iloc[-1]), float(rs.iloc[-2])
    if pd.isna(float(calc_atr(df, 14).iloc[-1])) or m60_20 <= 0 or m60 <= 0 or m20 <= 0:
        return none

    st_line_s, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
    st_val, st_dir, prev_st_dir = float(st_line_s.iloc[-1]), int(st_dir_s.iloc[-1]), int(st_dir_s.iloc[-2])
    if pd.isna(st_val):
        return none

    cp, lp = float(cl.iloc[-2]), float(lo.iloc[-2])
    co, ch, clow = float(op.iloc[-1]), float(hi.iloc[-1]), float(lo.iloc[-1])
    pct, vr = (cc - cp) / cp * 100, cv / v5
    b60, b20 = (cc - m60) / m60, (cc - m20) / m20

    ptags, pbonus = detect_patterns(df)
    st_flip_green = st_dir == 1 and prev_st_dir == -1
    if st_flip_green:
        ptags.insert(0, "🟢ST翻綠")
        pbonus += 35
    pstr = " ".join(ptags)
    is_etf = info["id"].startswith("00")
    ft = lambda v: fmt_tick(v, is_etf)

    box_r = (float(hi.iloc[-6:-1].max()) - float(lo.iloc[-6:-1].min())) / max(float(lo.iloc[-6:-1].min()), 1e-6)
    near = lambda lv, tol: abs(cc - lv) / lv <= tol or abs(clow - lv) / lv <= tol
    base = {"id": info["id"], "name": info["name"], "pat": pstr, "pstr": f"{ft(cc)} ({pct:+.1f}%)"}
    tgt_p, tgt_txt, _, _, lock = calc_dynamic_target(df, cc, m20, m60, is_etf)
    a = b = c_ = None

    # 引擎 A：SuperTrend 與均線型態雙軌順勢突破（含波浪第3浪主升、一陽穿三線獨立入選）
    is_pattern_bo = any(k in pstr for k in ("看漲旗型", "W底突破", "上升三角", "築底突破", "一陽穿三線", "🌊第3浪主升"))
    cond_a1 = (cc > m20 > m60 > m120 and st_dir == 1 and (m60 - m60_20) / m60_20 >= 0.015 and b60 <= 0.22
               and (box_r <= 0.095 or is_pattern_bo) and cc > float(cl.iloc[-21:-1].max()) and vr >= 1.20)
    cond_a2 = st_flip_green and cc > m60 and cc > m20 and m60 >= m60_20 * 0.995 and b60 <= 0.16 and vr >= 1.50
    cond_a_wave = any(k in pstr for k in ("🌊第3浪主升", "一陽穿三線")) and cc > m20 and vr >= 1.15
    if ((cond_a1 or cond_a2) and cc > co and (ch - cc) <= (cc - co) * R["a_shadow_live"] and 1.5 <= pct <= 9.5 and 48 <= rsi <= 80) or (cond_a_wave and cc > co):
        dyn_stop = min(cc * 0.975, max(cc * STOP_M, st_val))
        sig_a = "🌊第3浪主升" if "🌊第3浪主升" in pstr else ("一陽穿三線" if "一陽穿三線" in pstr else ("ST翻綠爆量" if cond_a2 and not cond_a1 else "主升突破"))
        a = {**base, "buy": f"{ft(cc * 0.995)}~{ft(cc * 1.01)}", "sell": f"目標{tgt_txt}｜{lock}｜守ST({ft(st_val)})/5日({ft(m5)})",
             "stop": f"收盤破 {ft(dyn_stop)} ({(dyn_stop - cc) / cc * 100:.1f}%)",
             "note": f"{sig_a}/量{vr:.1f}x",
             "sk": pbonus + vr * 10 + (20 if cond_a2 else 0)}

    # 引擎 B：黃金分割＋季線共振（含波浪第4浪低接獨立入選，適度放寬）
    h60, l60 = float(hi.iloc[-60:].max()), float(lo.iloc[-60:].min())
    sw = h60 - l60
    f5, f6, f7 = h60 - sw * 0.5, h60 - sw * 0.618, h60 - sw * 0.786
    cond_b_wave = "🌊第4浪低接" in pstr and cc > co
    if sw > 0 and (m60 > m60_20 * 0.995 or cond_b_wave):
        hf = f6 if near(f6, 0.03) else (f5 if near(f5, 0.03) else None)
        k_turn = cc >= m5 * 0.985 or (min(cc, co) - clow) > abs(cc - co) * 0.5 or cc > co
        if (hf and rsi <= 52 and rsi >= prsi * 0.98 and k_turn) or cond_b_wave:
            base_p = hf if hf else cc
            conf = hf is not None and abs(hf - m60) / m60 <= 0.03
            sig_b = "🌊第4浪低接" if cond_b_wave else ("🔥季線共振" if conf else "📐Fib回測")
            b = {**base, "buy": f"{ft(base_p * 0.99)}~{ft(base_p * 1.005)}", "sell": f"{tgt_txt}｜{lock}",
                 "stop": f"收盤破 {ft(max(f7, cc * STOP_M))} ({STOP_TXT})", "note": sig_b,
                 "sk": pbonus + (100 if conf else 0) + (55 - rsi)}

    # 引擎 C：低成本底部轉折＋左側超跌低接（站上5日線＋低檔RSI＋量增或法人買超，免等月線）
    if sw > 0:
        n120 = near(m120, 0.04)
        n240 = m240 is not None and not pd.isna(m240) and near(m240, 0.04)
        nf7 = near(f7, 0.035)
        right_turn = (cc >= m5 * 0.99 or cc > co) and rsi >= prsi * 0.98
        # 低成本波浪/缺口轉折：站上5日線收紅 + ATR動態RSI門檻 + (出量1.2x 或 法人買超)
        _tr_s = pd.concat([df["High"] - df["Low"], (df["High"] - cs.shift()).abs(), (df["Low"] - cs.shift()).abs()], axis=1).max(axis=1)
        _atr_s = float(_tr_s.rolling(14).mean().iloc[-1]) / max(cc, 1e-6) if len(df) >= 15 else 0.025
        _dyn_rsi_cap = min(max(45.0 + _atr_s * 450.0, 48.0), 72.0) - (4.0 if cc < m60 else 0.0)
        has_wave_or_gap = any(k in pstr for k in ("🌊C浪止跌", "島狀反轉", "🔨破底翻", "🔥多頭吞噬", "🧲底部止跌"))
        inst_ok = (inst_5d(info["id"]) > 0) if FINMIND_TOKEN else True
        cond_c_wave = has_wave_or_gap and (cc >= m5 * 0.995 or "🧲底部止跌" in pstr) and cc > co and rsi <= _dyn_rsi_cap and (vr >= 1.20 or inst_ok or "🧲底部止跌" in pstr)
        rsi_lim = (R["c_rsi_bear"] + 6) if is_bear else (R["c_rsi"] + 5)
        if ((n120 or n240 or nf7) and (rsi <= rsi_lim or b20 <= -(R["c_bias"] * 0.85)) and right_turn) or cond_c_wave:
            stag = next((k for k in ("🌊C浪止跌", "島狀反轉", "🔨破底翻", "🔥多頭吞噬", "🧲底部止跌") if k in pstr),
                        "🧲年線" if n240 else ("🧲半年線" if n120 else "🧲Fib786"))
            c_ = {**base, "buy": f"{ft(cc * 0.985)}~{ft(cc)}", "sell": f"{tgt_txt}｜{lock}",
                  "stop": f"收盤破 {ft(cc * STOP_M)} ({STOP_TXT})", "note": f"{stag}/RSI{rsi:.0f}", "sk": pbonus * 2 + (45 - rsi)}
    return a, b, c_

def pick_top(groups, is_bear):
    """各引擎取前 12 → 加入法人買賣超調整分數 → 空頭僅留法人買超 → 各取前 5"""
    top = [sorted(g, key=lambda i: i["sk"], reverse=True)[:R["cand_top"]] for g in groups]
    _cands = [x for grp in top for x in grp]
    with ThreadPoolExecutor(max_workers=8) as ex:  # 法人資料逐檔 HTTP 改並行，順序與結果不變
        for x, n in zip(_cands, ex.map(lambda x: inst_5d(x["id"]), _cands)):
            x["net"] = n
    for grp in top:
        for x in grp:
            x["sk"] += min(x["net"] / 50.0, 60.0) if x["net"] > 0 else (-25.0 if x["net"] < 0 else 0)
    if is_bear and FINMIND_TOKEN:
        top = [[x for x in grp if x["net"] > 0] for grp in top]
    return [sorted(g, key=lambda i: i["sk"], reverse=True)[:R["top_n"]] for g in top]


# ================= LINE Flex 卡片 =================
def T(text, size="sm", **kw):
    return {"type": "text", "text": text, "size": size, **kw}


def BOX(contents, layout="vertical", **kw):
    return {"type": "box", "layout": layout, "contents": contents, **kw}


def build_box(title, color, items):
    rows = [T(title, weight="bold", color=color, wrap=True)]
    for x in items:
        inst = f"法人{x['net']:+,}張" if FINMIND_TOKEN else ""
        pat = f"【{x['pat']}】" if x.get("pat") else ""
        # 點擊左側股票資訊區，直接發送代號查詢 K 線診斷圖
        act_chart = {"type": "message", "label": f"查詢 {x['id']}", "text": x["id"]}
        # 右側獨立「＋」按鈕，點擊直接加入自選股
        add_btn = BOX(
            [T("＋", weight="bold", color="#FFFFFF", align="center")],
            flex=0, width="26px", margin="sm", backgroundColor="#0F766E",
            cornerRadius="4px", paddingAll="2px", alignItems="center", justifyContent="center",
            action={"type": "message", "label": f"新增 {x['id']}", "text": f"新增 {x['id']}"}
        )
        rows.append(BOX([
            BOX([
                T(f"{x['id']} {x['name']}", weight="bold", color="#0F172A", flex=4, wrap=True, action=act_chart),
                T(x["pstr"], "xs", weight="bold", color="#DC2626" if "+" in x["pstr"] else "#16A34A", align="end", flex=4, adjustMode="shrink-to-fit", action=act_chart),
                add_btn
            ], "horizontal", alignItems="center"),
            *([T(pat, "xs", color="#7C3AED", weight="bold", margin="xs", wrap=True, action=act_chart)] if pat else []),
            T(f"買點: {x['buy']} ｜ 停利: {x['sell']}", "xs", color="#334155", margin="xs", wrap=True, action=act_chart),
            T(f"防守: {x['stop']} ｜ {x['note']} {inst}".strip(), "xs", color="#64748B", margin="xs", wrap=True, action=act_chart),
        ], margin="md", paddingAll="8px", backgroundColor="#F8FAFC", cornerRadius="6px"))
    return BOX(rows, margin="md")


def build_payload(twii, is_bear, bo, rb, lb, session_tag="📊盤後總結"):
    now = datetime.now(TW_TZ).strftime("%Y/%m/%d %H:%M")
    t_txt = f"加權 {twii['close']:,.0f} ({twii['pct']:+.2f}%) ｜ 季線 {twii['ma60']:,.0f}" if twii else "大盤讀取中"
    env_txt = "🚨 空頭防守 (收緊RSI≤28＋法人買超)" if is_bear else "🟢 多頭順風 (SuperTrend＋型態三引擎)"
    try:
        _twii_df = locals().get("twii") if isinstance(locals().get("twii"), pd.DataFrame) else (globals().get("twii_df") if isinstance(globals().get("twii_df"), pd.DataFrame) else yf.download("^TWII", period="6mo", progress=False))
        if isinstance(_twii_df.columns, pd.MultiIndex):
            _twii_df.columns = _twii_df.columns.get_level_values(0)
        wave_txt = detect_market_wave(_twii_df)
    except Exception as e:
        print("大盤波浪判讀略過：", e)
        wave_txt = "波浪資料計算中"
    body = [T(t_txt, "xs", weight="bold", color="#334155", wrap=True),
            T(f"環境：{env_txt}", "xs", color="#B91C1C" if is_bear else "#15803D", margin="xs", wrap=True),
            T(f"波浪：🌊 {wave_txt}", "xs", weight="bold", color="#1D4ED8", margin="xs", wrap=True)]
    sec_a = ("🚀 引擎A：ST翻綠爆量／順勢突破", "#2563EB", bo)
    sec_b = ("📉 引擎B：黃金分割＋季線共振", "#16A34A", rb)
    sec_c = ("🧲 引擎C：高勝率超跌止跌低接", "#D97706", lb)
    for title, col, items in ([sec_c, sec_b, sec_a] if is_bear else [sec_a, sec_b, sec_c]):
        if items:
            body += [{"type": "separator", "margin": "md"}, build_box(f"{title} ({len(items)}檔)", col, items)]

    all_codes = list(dict.fromkeys([x["id"] for x in (bo + rb + lb)]))
    footer_btns = []
    if all_codes:
        footer_btns.append({
            "type": "button", "style": "primary", "color": "#0F766E", "height": "sm",
            "action": {"type": "message", "label": f"➕ 一鍵全部加入自選 ({len(all_codes)}檔)", "text": f"新增 {' '.join(all_codes)}"}
        })
    footer_btns.append({
        "type": "button", "style": "primary", "color": "#2563EB", "height": "sm", "margin": "sm" if all_codes else "none",
        "action": {"type": "uri", "label": "📈 開啟互動 K 線與賣點看板", "uri": APP_URL}
    })
        if all_codes:
            footer_btns.append({
                "type": "button", "style": "primary", "color": "#0D9488", "height": "sm", "margin": "sm",
                "action": {"type": "message", "label": "➕ 今日精選一鍵加入自選", "text": "今日精選加自選"}
            })

    bubble = {
        "type": "bubble", "size": "mega",
        "header": BOX([T(f"📊 台股 AI 三引擎選股｜{session_tag}", "md", weight="bold", color="#FFFFFF", adjustMode="shrink-to-fit"),
                       T(f"推播時間：{now}（點擊個股看診斷圖）", "xs", color="#E2E8F0", margin="xs")],
                      backgroundColor="#991B1B" if is_bear else "#1E3A8A", paddingAll="14px"),
        "body": BOX(body),
        "footer": BOX(footer_btns, spacing="sm"),
    }
    return {"to": LINE_USER_ID, "messages": [{"type": "flex", "altText": f"📊 台股 AI 三引擎訊號 ({now})", "contents": bubble}]}


# ================= 盤中即時買賣訊號推播（執行：python scanner_bot.py alert）=================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WATCHLIST_FILE, ALERT_STATE_FILE = os.path.join(BASE_DIR, "watchlist.json"), os.path.join(BASE_DIR, "alert_state.json")
MIS_BASE = "https://mis.twse." + "com.tw/stock/"


def now_tw():
    return datetime.now(TW_TZ)


import re


def load_watchlist():
    """讀取同資料夾的 watchlist.json（支援 4 碼個股與 00929 等 4~6 碼 ETF）"""
    try:
        with open(WATCHLIST_FILE, encoding="utf-8") as f:
            raw = [str(x).strip().upper() for x in json.load(f)]
            return [c for c in dict.fromkeys(raw) if re.fullmatch(r"(?:00\d{3,4}[A-Za-z]?|\d{4})", c)]
    except Exception as e:
        print("讀取 watchlist.json 失敗：", e)
        return []

def load_daily_picks():
    """讀取本機或 GitHub 的 daily_picks.json，回傳最新盤後精選代號清單"""
    picks_file = os.path.join(BASE_DIR, "daily_picks.json")
    raw = None
    if GH_TOKEN and GH_REPO:
        try:
            r = requests.get(f"{GH_API_BASE}{GH_REPO}/contents/daily_picks.json",
                             headers={"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}, timeout=6)
            if r.status_code == 200:
                raw = json.loads(base64.b64decode(r.json()["content"]).decode("utf-8"))
        except Exception as e:
            print("讀取雲端 daily_picks 失敗：", e)
    if raw is None and os.path.exists(picks_file):
        try:
            with open(picks_file, encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            print("讀取本機 daily_picks 失敗：", e)
    if isinstance(raw, dict):
        ids = [str(x).strip().upper() for x in raw.get("all_ids", [])]
        return [c for c in dict.fromkeys(ids) if re.fullmatch(r"(?:00\d{3,4}[A-Za-z]?|\d{4})", c)]
    return []



def get_live_quotes(codes):
    """證交所 MIS 查盤中即時報價（含分批、重試與 Yahoo/FinMind 備援）"""
    out, ok = {}, (lambda v: v not in (None, "-", ""))
    s = requests.Session()
    try:
        s.get(MIS_BASE + "fibest.jsp", headers=HDR, timeout=6)
    except Exception:
        pass

    # 1. 證交所 MIS 分批（每批 8 檔）+ 重試 2 次，避免單次請求過大逾時
    for i in range(0, len(codes), 8):
        batch = codes[i:i + 8]
        ex = "|".join(f"{m}_{c}.tw" for c in batch for m in ("tse", "otc"))
        for attempt in range(2):
            try:
                r = s.get(MIS_BASE + f"api/getStockInfo.jsp?ex_ch={ex}&json=1&delay=0",
                          headers=HDR, timeout=10).json()
                for info in r.get("msgArray", []):
                    p = info.get("z") if ok(info.get("z")) else info.get("pz")
                    if ok(p) and float(p) > 0:
                        g = lambda k: float(info[k]) if ok(info.get(k)) else None
                        d = str(info.get("d", ""))
                        out[str(info.get("c"))] = {
                            "price": float(p), "yesterday": g("y"), "open": g("o"), "high": g("h"), "low": g("l"),
                            "volume": int(float(info["v"])) * 1000 if ok(info.get("v")) else None,
                            "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else None,
                            "name": info.get("n", ""), "suffix": ".TW" if info.get("ex") == "tse" else ".TWO",
                        }
                break
            except Exception as e:
                if attempt == 1:
                    print(f"MIS 批次 {i//8 + 1} 逾時：", e)
                time.sleep(1)

    # 2. 備援：若 MIS 阻擋海外 IP 導致部分標的缺漏，改用 Yahoo Finance / FinMind 補齊盤中即時價
    yf_chart_api = "".join(["ht", "tps://qu", "ery1.fi", "nance.ya", "hoo.co", "m/v8/fi", "nance/ch", "art/"])
    missing = [c for c in codes if c not in out]
    for c in missing:
        for sfx in (".TW", ".TWO"):
            try:
                r = requests.get(f"{yf_chart_api}{c}{sfx}?interval=1m&range=1d", headers=HDR, timeout=6).json()
                res = r.get("chart", {}).get("result")
                if res:
                    meta = res[0].get("meta", {})
                    cur = meta.get("regularMarketPrice")
                    prev = meta.get("previousClose") or meta.get("chartPreviousClose")
                    if cur and float(cur) > 0:
                        ts = meta.get("regularMarketTime")
                        d_str = datetime.fromtimestamp(ts, tz=timezone(timedelta(hours=8))).strftime("%Y-%m-%d") if ts else now_tw().strftime("%Y-%m-%d")
                        out[c] = {
                            "price": float(cur), "yesterday": float(prev) if prev else float(cur),
                            "open": float(meta.get("regularMarketOpen") or cur),
                            "high": float(meta.get("regularMarketDayHigh") or cur),
                            "low": float(meta.get("regularMarketDayLow") or cur),
                            "volume": int(meta.get("regularMarketVolume") or 0),
                            "date": d_str, "name": "", "suffix": sfx,
                        }
                        break
            except Exception:
                pass
    return out

def volume_factor(now):
    """盤中成交量推估倍數：把已開盤分鐘數換算成全日量（至少以 alert_min_elapsed 分鐘計，避免開盤初期放大過度）"""
    elapsed = (now.hour - 9) * 60 + now.minute
    return 1.0 if elapsed >= 270 else 270.0 / max(elapsed, R["alert_min_elapsed"])


def merge_live(df, q, vol_factor=1.0):
    """把即時報價併入日K：報價日已有一根就更新，沒有就新增（日期以報價為準）；成交量以推估全日量計"""
    p, y = q["price"], q["yesterday"]
    o, h, l, v = q["open"] or p, q["high"] or p, q["low"] or p, q["volume"]
    day = q["date"] or now_tw().strftime("%Y-%m-%d")
    df, loc = df.copy(), df.columns.get_loc
    if df.index[-1].strftime("%Y-%m-%d") == day:
        df.iloc[-1, loc("Close")] = p
        df.iloc[-1, loc("High")] = max(float(df["High"].iloc[-1]), h)
        df.iloc[-1, loc("Low")] = min(float(df["Low"].iloc[-1]), l)
        df.iloc[-1, loc("Open")] = o
        if v and v > 0:
            df.iloc[-1, loc("Volume")] = v * vol_factor
    else:
        row = df.iloc[[-1]].copy()
        row.index = pd.DatetimeIndex([day]).tz_localize(df.index.tz)
        row["Open"], row["High"], row["Low"], row["Close"] = o, h, l, p
        if v and v > 0:
            row["Volume"] = v * vol_factor
        df = pd.concat([df, row])
    if y and len(df) >= 2:
        df.iloc[-2, loc("Close")] = y
    return df


def sim_swing_exit(df):
    """與 K 線圖表 100% 同步：左側低接＋順勢突破一買配一賣，抱住洗盤（漲達 2.8x ATR 後，跌破月線或從波段高點回吐 3.2x ATR 才賣）"""
    lb = min(60, len(df))
    if len(df) < 65:
        return []
    sub = df.iloc[-lb:]
    off, gap_min = len(df) - lb, max(3, lb // 12)
    close_s = df["Close"]
    ma5_full = close_s.rolling(5).mean()
    ma20_full = close_s.rolling(20).mean()
    ma60_full = close_s.rolling(60).mean()
    ma120_full = close_s.rolling(120).mean()
    ma240_full = close_s.rolling(240).mean()
    vol_ma5_full = df["Volume"].rolling(5).mean()
    atr_full = calc_atr(df, 14)

    holding = False
    entry_p, peak_p = 0.0, 0.0
    last_bx_idx, last_sx_idx = -999, -999
    today_reasons = []

    for idx in range(lb):
        i = off + idx
        if i < 60:
            continue
        sl = df.iloc[:i + 1]
        cur_c, cur_o, cur_h, cur_l = float(sub["Close"].iloc[idx]), float(sub["Open"].iloc[idx]), float(sub["High"].iloc[idx]), float(sub["Low"].iloc[idx])
        prev_c = float(close_s.iloc[i - 1])
        m5 = float(ma5_full.iloc[i])
        m20 = float(ma20_full.iloc[i])
        m60 = float(ma60_full.iloc[i])
        m120 = float(ma120_full.iloc[i]) if not pd.isna(ma120_full.iloc[i]) else m60
        m240 = float(ma240_full.iloc[i]) if (len(df) >= 240 and not pd.isna(ma240_full.iloc[i])) else None
        h60 = float(df["High"].iloc[max(0, i - 59):i + 1].max())
        l60 = float(df["Low"].iloc[max(0, i - 59):i + 1].min())
        sw = max(h60 - l60, 1e-6)
        f6, f7 = h60 - sw * 0.618, h60 - sw * 0.786
        vr = float(df["Volume"].iloc[i]) / max(float(vol_ma5_full.iloc[i]), 1.0)
        s = detect_sell(sl)

        if not holding:
            near_sup = (
                abs(cur_l - f6) / f6 <= 0.028 or abs(cur_c - f6) / f6 <= 0.028 or
                abs(cur_l - f7) / f7 <= 0.035 or abs(cur_c - f7) / f7 <= 0.035 or
                abs(cur_l - m60) / m60 <= 0.025 or
                abs(cur_l - m120) / m120 <= 0.035 or
                (m240 is not None and abs(cur_l - m240) / m240 <= 0.035) or
                cur_l <= l60 * 1.015
            )
            left_turn = near_sup and cur_c > cur_o and cur_c >= m5 * 0.992 and (cur_c > prev_c or (cur_c - cur_o) / max(cur_o, 1e-6) >= 0.01)
            right_bo = (cur_c > m20 and cur_c > m60) and cur_c > cur_o and (cur_c - prev_c) / max(prev_c, 1e-6) >= 0.018 and vr >= 1.2
            if not s and (left_turn or right_bo) and (idx - last_bx_idx >= gap_min):
                holding = True
                entry_p, peak_p = cur_c, cur_h
                last_bx_idx = idx
        else:
            peak_p = max(peak_p, cur_h)
            atr_v = float(atr_full.iloc[i]) if not pd.isna(atr_full.iloc[i]) else entry_p * 0.025
            atr_pct = atr_v / max(entry_p, 1e-6)
            trend_mult = 0.80 if entry_p < m60 else 1.0
            vol_regime = (h60 - l60) / max(l60, 1e-6)
            base_mult = min(max(2.6 - vol_regime * 2.5, 1.85), 2.6)
            dyn_trig = atr_pct * base_mult * trend_mult
            high_trig = atr_pct * (base_mult * 1.65)
            armed = peak_p >= entry_p * (1 + dyn_trig)
            high_profit = peak_p >= entry_p * (1 + high_trig)
            hit_lock_high = high_profit and (cur_c < m5 or cur_c <= peak_p - atr_v * (base_mult * 0.65)) and cur_c < prev_c
            hit_trail = armed and (cur_c < m20 * 0.995 or cur_c <= peak_p - atr_v * base_mult) and cur_c < prev_c
            hit_top = armed and any(k in t for t in s for k in ("夜星", "吞噬", "避雷針", "M頭", "破月線", "爆量長黑")) and cur_c < cur_o
            hit_stop = cur_c <= entry_p * 0.935 or cur_l <= entry_p * 0.895

            sell_reasons = []
            if hit_stop:
                sell_reasons.append(f"動態停損(-{R['close_stop']*100:.1f}%)")
            elif hit_top:
                sell_reasons.extend(s)
            elif hit_lock_high:
                sell_reasons.append(f"ATR高檔鎖利(獲利逾{high_trig*100:.1f}%轉弱)")
            elif hit_trail:
                sell_reasons.append("ATR移動停利(破月線/回吐2.6xATR)")

            if sell_reasons and (idx - last_sx_idx >= gap_min):
                last_sx_idx = idx
                holding = False
                if idx == lb - 1:
                    today_reasons = [(r, entry_p) for r in sell_reasons]
    return today_reasons


def collect_alerts(code, df, name, is_bear):
    """回傳 [(類型, 標籤, 說明)]（類型 buy / sell）：與看板 K 線圖買賣倒三角完全同步"""
    is_etf = code.startswith("00")
    ft = lambda v: fmt_tick(v, is_etf)
    cc = float(df["Close"].iloc[-1])
    m5 = float(df["Close"].rolling(5).mean().iloc[-1])
    m20 = float(df["Close"].rolling(20).mean().iloc[-1])
    m60 = float(df["Close"].rolling(60).mean().iloc[-1])
    stop_txt = f"收盤破 {ft(cc * STOP_M)} ({STOP_TXT})"

    h20 = float(df["High"].iloc[-20:].max())
    h60 = float(df["High"].iloc[-60:].max()) if len(df) >= 60 else h20
    cands_res = [
        (float(df["Close"].rolling(p).mean().iloc[-1]), nm)
        for p, nm in ((20, "月線"), (60, "季線"), (120, "半年線"), (240, "年線"))
        if len(df) >= p
    ] + [(h20, "20日高"), (h60, "60日高")]
    above_res = [(v, nm) for v, nm in cands_res if not pd.isna(v) and v > cc * 1.005]
    res_hint = f"{min(above_res, key=lambda x: x[0])[1]}({ft(min(above_res, key=lambda x: x[0])[0])})" if above_res else f"前高({ft(max(h20, cc * 1.065))})"

    out = []
    # 1. 波段停利(+12%) / 停損 / 保本倒三角賣訊（與看板 K 線圖 100% 同步）
    for reason, ep in sim_swing_exit(df):
        gain_pct = (cc - ep) / ep * 100
        out.append(("sell", f"▼{reason}", f"現價 {ft(cc)}（波段進場參考 {ft(ep)}，累計 {gain_pct:+.1f}%）｜觸發看板賣出倒三角，建議分批獲利或嚴守紀律"))

    # 2. 單日高檔轉弱型態（排除與上面重複的標籤）
    exist_tags = {x[1] for x in out}
    for t in detect_sell(df):
        if f"▼{t}" not in exist_tags and t not in exist_tags:
            res_tgt = m20 if cc < m20 else h20
            out.append(("sell", t, f"現價 {ft(cc)}｜反彈不過 {ft(res_tgt)} 建議減碼｜{stop_txt}"))

    # 🛡️ 互斥保護：若已觸發停利／停損或轉弱賣訊（out 不為空），不再發送買進訊號，避免自相矛盾
    if not out:
        # 3. 買進型態訊號
        buys, _ = detect_patterns(df, False)
        _, st_dir = calc_supertrend(df, period=10, multiplier=3.0)
        if int(st_dir.iloc[-1]) == 1 and int(st_dir.iloc[-2]) == -1:
            buys = ["🟢ST翻綠"] + buys

        default_buy = f"{ft(cc * 0.99)}~{ft(cc * 1.005)}"
        _, tgt_txt, _, _, lock = calc_dynamic_target(df, cc, m20, m60, is_etf)
        if cc < m20:
            default_sell = f"{tgt_txt}｜壓力 {res_hint} 分批落袋｜{lock}"
        else:
            default_sell = f"目標{tgt_txt}｜{lock}｜過壓看 {res_hint}｜守5日({ft(m5)})"
        for t in buys:
            out.append(("buy", t, f"買點 {default_buy} ｜ 停利 {default_sell} ｜ 防守 {stop_txt}"))

        # 4. 三引擎進場訊號
        for tag, hit in zip(("🚀引擎A", "📉引擎B", "🧲引擎C"), scan_stock(df, {"id": code, "name": name}, is_bear, 0, 0)):
            if hit:
                out.append(("buy", f"{tag} {hit['note']}", f"買點 {hit['buy']} ｜ 停利 {hit['sell']} ｜ 防守 {hit['stop']}"))

    return out

def price_targets(df):
    """與看板同一套：低接目標價＝收盤價下方最近的支撐（若破底則自動改用 ATR 通道＋Fib 1.272 動態測距）；高出目標價＝收盤價上方最近的壓力 → (低接, 高出)"""
    cl, hi, lo = df["Close"], df["High"], df["Low"]
    c = float(cl.iloc[-1])
    ma = lambda p: float(cl.rolling(p).mean().iloc[-1]) if len(df) >= p else None
    h60, l60 = float(hi.iloc[-60:].max()), float(lo.iloc[-60:].min())
    sw = h60 - l60
    levels = [("月線", ma(20)), ("季線", ma(60)), ("半年線", ma(120)), ("年線", ma(240)),
              ("Fib 0.500", h60 - sw * 0.5), ("Fib 0.618", h60 - sw * 0.618), ("Fib 0.786", h60 - sw * 0.786),
              ("近20日高", float(cl.iloc[-21:-1].max())), ("近60日高", h60), ("近60日低", l60)]
    ok = [(v, n) for n, v in levels if v is not None and not pd.isna(v) and v > 0]
    below, above = [x for x in ok if x[0] < c * 0.99], [x for x in ok if x[0] > c * 1.02]

    if below:
        low_t = max(below)
    else:
        # 破底無近期支撐時，自動啟用 AI 動態測距（Fib 1.272 延伸 vs 月線 - 2.5x ATR）
        atr_v = float(calc_atr(df, 14).iloc[-1]) if len(df) >= 15 else c * 0.025
        atr_v = c * 0.025 if pd.isna(atr_v) else atr_v
        m20 = ma(20) or c
        fib_ext127 = h60 - sw * 1.272
        atr_chan = m20 - atr_v * 2.5
        est_p = max(min(fib_ext127, atr_chan, c * 0.985), c * 0.91)
        low_t = (est_p, "AI動態測距")

    return low_t, (min(above) if above else None)
def touch_alerts(df_done, q, is_etf=False):
    """盤中到價提醒：目標價用「已收盤的日K」算，再拿即時報價比對並依台股升降單位格式化"""
    if len(df_done) < 60:
        return []
    ft = lambda v: fmt_tick(v, is_etf)
    low_t, high_t = price_targets(df_done)
    p = q["price"]
    lo_d, hi_d = q["low"] or p, q["high"] or p
    out = []
    if low_t and lo_d <= low_t[0] * 1.005 and p >= low_t[0] * 0.97:
        out.append(("buy", f"🎯到價：低接目標 {ft(low_t[0])}（{low_t[1]}）",
                    f"現價 {ft(p)}｜盤中低 {ft(lo_d)}｜防守：收盤破 {ft(p * STOP_M)} ({STOP_TXT})"))
    if high_t and hi_d >= high_t[0] * 0.995:
        out.append(("sell", f"🎯到價：高出目標 {ft(high_t[0])}（{high_t[1]}）", f"現價 {ft(p)}｜盤中高 {ft(hi_d)}｜若持有可分批落袋"))
    return out

_ALERT_SHA = None


def load_alert_state(today):
    global _ALERT_SHA
    if GH_TOKEN and GH_REPO:
        try:
            r = requests.get(f"{GH_API_BASE}{GH_REPO}/contents/alert_state.json",
                             headers={"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}, timeout=6)
            if r.status_code == 200:
                data = r.json()
                _ALERT_SHA = data["sha"]
                st = json.loads(base64.b64decode(data["content"]).decode("utf-8"))
                if st.get("date") == today and isinstance(st.get("sent"), list):
                    return st
        except Exception as e:
            print("讀取雲端 alert_state 失敗：", e)
    try:
        with open(ALERT_STATE_FILE, encoding="utf-8") as f:
            st = json.load(f)
        if st.get("date") == today and isinstance(st.get("sent"), list):
            return st
    except Exception:
        pass
    return {"date": today, "sent": []}

def build_alert_payload(items, twii, now, history=None):
    """items: [(代號, 名稱, 現價文字, 類型, 標籤, 說明)] -> 點擊股票看K線、右側「＋」加自選、底部一鍵全加"""
    grouped = {}
    for code, name, px, kind, tag, detail in items:
        gk = (code, kind)
        if gk not in grouped:
            grouped[gk] = {"code": code, "name": name, "px": px, "kind": kind, "tags": [], "detail": ""}
        if tag not in grouped[gk]["tags"]:
            grouped[gk]["tags"].append(tag)
        if detail and (not grouped[gk]["detail"] or any(e in tag for e in ("引擎A", "引擎B", "引擎C"))):
            grouped[gk]["detail"] = detail

    rows = []
    merged_list = list(grouped.values())
    for g in merged_list[:15]:
        buy = g["kind"] == "buy"
        tag_str = " / ".join(g["tags"])
        # 點擊左側股票名稱或價格，直接送出代號查詢 K 線診斷圖
        act_chart = {"type": "message", "label": f"查詢 {g['code']}", "text": g["code"]}
        # 右側獨立「＋」按鈕，點擊直接加入自選股
        add_btn = BOX(
            [T("＋", "xs", weight="bold", color="#FFFFFF", align="center")],
            flex=0, width="26px", margin="sm", backgroundColor="#0F766E",
            cornerRadius="4px", paddingAll="3px", alignItems="center", justifyContent="center",
            action={"type": "message", "label": f"新增 {g['code']}", "text": f"新增 {g['code']}"}
        )
        rows.append(BOX([
            BOX([
                T(f"{'🟢買' if buy else '🔴賣'} {g['code']} {g['name']}", weight="bold", color="#0F172A", flex=5, wrap=True, action=act_chart),
                T(g["px"], "xs", weight="bold", color="#DC2626" if "+" in g["px"] else "#16A34A", align="end", flex=4, adjustMode="shrink-to-fit", action=act_chart),
                add_btn
            ], "horizontal", alignItems="center"),
            T(tag_str, color="#B91C1C" if buy else "#15803D", weight="bold", margin="xs", wrap=True, action=act_chart),
            *([T(g["detail"], "xs", color="#475569", margin="xs", wrap=True, action=act_chart)] if g["detail"] else []),
        ], margin="md", paddingAll="8px", backgroundColor="#F8FAFC", cornerRadius="6px"))

    # 下方連在一起顯示「今日盤中已出現訊號累計（點擊任一列也可直接看 K 線圖）」
    if history:
        hist_rows = [T("📌 今日盤中已出現訊號累計（點列看K線）", "xs", weight="bold", color="#0F172A")]
        hist_merged = {}
        for h in history:
            parts = h.split("|")
            if len(parts) >= 5:
                h_code, h_name, h_kind, h_px, h_tag = parts[0], parts[1], parts[2], parts[3], parts[4]
                uid = (h_code, h_kind)
                if uid not in hist_merged:
                    hist_merged[uid] = {"code": h_code, "name": h_name, "kind": h_kind, "px": h_px, "tags": []}
                if h_tag not in hist_merged[uid]["tags"]:
                    hist_merged[uid]["tags"].append(h_tag)
        for item in hist_merged.values():
            icon = "🟢買" if item["kind"] == "buy" else "🔴賣"
            act_label = "買進價" if item["kind"] == "buy" else "賣出價"
            col = "#B91C1C" if item["kind"] == "buy" else "#15803D"
            tags_txt = "/".join(item["tags"])
            hist_rows.append(T(
                f"{icon} {item['code']} {item['name']}｜{act_label} {item['px']} ({tags_txt})",
                "xs", color=col, margin="xs", wrap=True,
                action={"type": "message", "label": f"查詢 {item['code']}", "text": item["code"]}
            ))
        if len(hist_rows) > 1:
            rows.append({"type": "separator", "margin": "md"})
            rows.append(BOX(hist_rows, margin="md", paddingAll="8px", backgroundColor="#F1F5F9", cornerRadius="6px"))

    unique_codes = list(dict.fromkeys(g["code"] for g in merged_list))
    codes_csv = ",".join(unique_codes)
    footer_btns = []
    if unique_codes:
        footer_btns.append({
            "type": "button", "style": "primary", "color": "#0F766E", "height": "sm",
            "action": {"type": "message", "label": f"➕ 一鍵全部加入自選 ({len(unique_codes)}檔)", "text": f"新增 {' '.join(unique_codes)}"}
        })
    footer_btns.append({
        "type": "button", "style": "primary", "color": "#2563EB", "height": "sm",
        "margin": "sm" if unique_codes else "none",
        "action": {"type": "uri", "label": "📈 開啟看板", "uri": f"{APP_URL}/?watch={codes_csv}"}
    })

    bubble = {
        "type": "bubble", "size": "mega",
        "header": BOX([T("🔔 盤中買賣訊號", "md", weight="bold", color="#FFFFFF"),
                       T(f"推播時間：{now:%Y/%m/%d %H:%M}", "xs", color="#E2E8F0", margin="xs")],
                      backgroundColor="#7C2D12", paddingAll="14px"),
        "body": BOX(rows),
        "footer": BOX(footer_btns, spacing="sm"),
    }
    return {"to": LINE_USER_ID, "messages": [{"type": "flex", "altText": f"🔔 盤中買賣訊號 {len(merged_list)} 檔（{now:%H:%M}）", "contents": bubble}]}


def alert_main():
    """盤中輪詢自選股與盤後精選：同檔股票當日買／賣各只主動推播 1 次（記錄在 alert_state.json）"""
    now = now_tw()
    if now.weekday() >= 5 or not (dtime(9, 0) <= now.time() <= dtime(13, 35)):
        print("非盤中時段，略過")
        return
    if not LINE_TOKEN or not LINE_USER_ID:
        print("未設定 LINE 環境變數，略過")
        return
    wl_codes = load_watchlist()
    pick_codes = load_daily_picks()
    codes = list(dict.fromkeys(wl_codes + pick_codes))
    if not codes:
        print("自選股與盤後精選清單皆為空，略過")
        return
    print(f"盤中監控共 {len(codes)} 檔（自選 {len(wl_codes)} 檔 + 盤後精選 {len(pick_codes)} 檔）")
    quotes = get_live_quotes(codes)
    dates = {q["date"] for q in quotes.values() if q.get("date")}
    today = now.strftime("%Y-%m-%d")
    if not quotes or today not in dates:
        print(f"今日 ({today}) 無盤中交易資料（假日或尚未開盤），略過")
        return

    state = load_alert_state(today)
    sent = set()
    for s_key in state.get("sent", []):
        parts = s_key.split("|")
        if len(parts) >= 2:
            sent.add(f"{parts[0]}|{parts[1]}")

    df_map = download_all([f"{c}{quotes[c]['suffix']}" for c in quotes])
    twii = get_twii(60)
    is_bear = bool(twii and twii["close"] < twii["ma60"])

    picks_map = {}
    picks_file = os.path.join(BASE_DIR, "daily_picks.json")
    if GH_TOKEN and GH_REPO:
        try:
            r_pk = requests.get(f"{GH_API_BASE}{GH_REPO}/contents/daily_picks.json",
                                headers={"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}, timeout=5)
            if r_pk.status_code == 200:
                pk_json = json.loads(base64.b64decode(r_pk.json()["content"]).decode("utf-8"))
                picks_map = pk_json.get("picks", {}) if isinstance(pk_json, dict) else {}
        except Exception:
            pass
    if not picks_map and os.path.exists(picks_file):
        try:
            with open(picks_file, encoding="utf-8") as f:
                pk_json = json.load(f)
            picks_map = pk_json.get("picks", {}) if isinstance(pk_json, dict) else {}
        except Exception:
            pass

    new, keys = [], []
    hist_list = state.setdefault("history", [])
    hist_keys = {"|".join(h.split("|")[:3]) + "|" + h.split("|")[4] for h in hist_list if len(h.split("|")) >= 5}
    hist_changed = False
    vf = volume_factor(now)

    for code, q in quotes.items():
        df = df_map.get(code + q["suffix"])
        if df is None or len(df) < 35:
            continue
        df = merge_live(df, q, vf)
        is_etf = code.startswith("00")
        ft = lambda v: fmt_tick(v, is_etf)
        name = q["name"] or code
        chg = (q["price"] - q["yesterday"]) / q["yesterday"] * 100
        px = f"{ft(q['price'])} ({chg:+.1f}%)"

        stock_sigs = []
        if code in picks_map:
            pk = picks_map[code]
            b_low, b_high = pk.get("buy_low"), pk.get("buy_high")
            s_tgt = pk.get("sell_target")
            if b_low and b_high and (b_low * 0.995 <= q["low"] <= b_high * 1.005):
                stock_sigs.append(("buy", f"🎯到價：{pk.get('buy_label', '低接目標')} {ft(b_high)}",
                                   f"現價 {ft(q['price'])}｜盤中低 {ft(q['low'])}｜防守：{pk.get('stop', '')}"))
            if s_tgt and (q["high"] >= s_tgt * 0.995):
                stock_sigs.append(("sell", f"🎯到價：{pk.get('sell_label', '高出目標')} {ft(s_tgt)}",
                                   f"現價 {ft(q['price'])}｜盤中高 {ft(q['high'])}｜觸及預設停利區間，建議分批落袋"))

        stock_sigs.extend(collect_alerts(code, df, name, is_bear))

        for kind, tag, detail in stock_sigs:
            h_uid = f"{code}|{kind}|{tag}"
            if h_uid not in hist_keys:
                hist_keys.add(h_uid)
                hist_list.append(f"{code}|{name}|{kind}|{ft(q['price'])}|{tag}")
                hist_changed = True

            dedup_key = f"{code}|{kind}"
            if dedup_key not in sent:
                sent.add(dedup_key)
                keys.append(dedup_key)
                new.append((code, name, px, kind, tag, detail))

    if not new:
        if hist_changed:
            with open(ALERT_STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=1)
        print("盤中監控無新訊號")
        return

    resp = requests.post(LINE_PUSH_URL, headers={"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"},
                         json=build_alert_payload(new, twii, now, state.get("history", [])), timeout=15)
    print("LINE Push Status:", resp.status_code, resp.text)
    if resp.status_code == 200:
        state["sent"] = sorted(sent)
        with open(ALERT_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
        if GH_TOKEN and GH_REPO:
            try:
                payload = {
                    "message": f"Update alert_state ({now:%Y-%m-%d %H:%M})",
                    "content": base64.b64encode(json.dumps(state, ensure_ascii=False, indent=1).encode("utf-8")).decode("utf-8"),
                }
                if _ALERT_SHA:
                    payload["sha"] = _ALERT_SHA
                requests.put(f"{GH_API_BASE}{GH_REPO}/contents/alert_state.json",
                             headers={"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"},
                             json=payload, timeout=8)
            except Exception as e:
                print("同步雲端 alert_state 失敗:", e)
def _update_market_live(mdata):
    """用證交所/櫃買 OpenAPI 盤中即時成交價與成交量，批次更新全市場日K的最後一根"""
    now = now_tw()
    if now.weekday() >= 5 or not (dtime(9, 0) <= now.time() <= dtime(13, 35)):
        return mdata
    today_str = now.strftime("%Y-%m-%d")
    vf = volume_factor(now)
    live_map = {}

    for url, suf, kc, kp, ko, kh, kl, kv in [
        ("https://openapi.twse." + "com.tw/v1/exchangeReport/STOCK_DAY_ALL", ".TW", "Code", "ClosingPrice", "OpeningPrice", "HighestPrice", "LowestPrice", "TradeVolume"),
        ("https://www.tpex." + "org.tw/openapi/v1/tpex_mainboard_quotes", ".TWO", "SecuritiesCompanyCode", "Close", "Open", "High", "Low", "TradingShares"),
    ]:
        try:
            r = requests.get(url, headers=HDR, timeout=8)
            if r.status_code == 200:
                for row in r.json():
                    c = str(row.get(kc, "")).strip()
                    p_str = str(row.get(kp, "")).replace(",", "").strip()
                    if c and p_str and p_str not in ("-", "--", "---", ""):
                        try:
                            p = float(p_str)
                            if p > 0:
                                g = lambda k: float(str(row.get(k, "")).replace(",", "")) if str(row.get(k, "")).replace(",", "").strip() not in ("", "-", "--", "---") else p
                                v_raw = str(row.get(kv, "")).replace(",", "").strip()
                                v = float(v_raw) if v_raw.isdigit() else 0
                                live_map[c + suf] = {"price": p, "yesterday": None, "open": g(ko), "high": g(kh), "low": g(kl), "volume": v, "date": today_str}
                        except Exception:
                            pass
        except Exception as e:
            print(f"全市場即時報價略過 ({suf}): {e}")

    updated = 0
    for tk, q in live_map.items():
        if tk in mdata:
            try:
                mdata[tk]["Volume"] = mdata[tk]["Volume"].astype(float)
                mdata[tk] = merge_live(mdata[tk], q, vf)
                updated += 1
            except Exception:
                pass
    print(f"已更新全市場盤中報價：{updated} 檔")
    return mdata


def main():
    tw_now = datetime.now(TW_TZ)
    is_manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    if not is_manual:
        if tw_now.time() < dtime(8, 50):
            print(f"排程延遲至凌晨時段（{tw_now:%H:%M}），略過推播")
            return
        if not is_tw_trading_day(tw_now):
            print(f"今日為台股休市日（{tw_now:%Y/%m/%d}），略過推播")
            return
        if tw_now.time() > dtime(13, 35) and tw_now.hour < 18:
            print("盤後 13:35 ~ 18:00 之間略過（等待 18:00 盤後完整總結）")
            return

    twii = get_twii(60)
    is_bear = bool(twii and twii["close"] < twii["ma60"])
    smap = get_stocks()
    if not smap:
        print("無法取得科技股清單，結束執行")
        sys.exit(1)

    mdata = download_all(list(smap.keys()))
    mdata = _update_market_live(mdata)

    groups = [[], [], []]
    for t, df in mdata.items():
        try:
            hits = scan_stock(df, smap[t], is_bear)
        except Exception as e:
            print(f"{t} 掃描失敗：{e}")
            continue
        for g, hit in zip(groups, hits):
            if hit:
                g.append(hit)

    bo, rb, lb = pick_top(groups, is_bear)
    tw_now = datetime.now(TW_TZ)
    today_str = tw_now.strftime("%Y-%m-%d")
    is_intraday = (tw_now.hour < 13) or (tw_now.hour == 13 and tw_now.minute <= 35)
    session_tag = "⚡盤中快報" if is_intraday else "📊盤後總結"
    new_all_ids = list(dict.fromkeys([x["id"] for x in (bo + rb + lb)]))

    # 讀取雲端 daily_picks.json，取得今日已推播過的精選代號（盤中僅推播「新進榜標的」，徹底避免旺宏等舊名單重複洗版）
    prev_data = {}
    sha = None
    if GH_TOKEN and GH_REPO:
        try:
            url = f"{GH_API_BASE}{GH_REPO}/contents/daily_picks.json"
            hdr = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
            r_get = requests.get(url, headers=hdr, timeout=6)
            if r_get.status_code == 200:
                raw_json = r_get.json()
                sha = raw_json.get("sha")
                prev_data = json.loads(base64.b64decode(raw_json["content"]).decode("utf-8"))
        except Exception as e:
            print(f"讀取 daily_picks.json 略過: {e}")

    pushed_today = set(prev_data.get("pushed_ids", [])) if prev_data.get("pushed_date") == today_str else set()
    fresh_ids = [cid for cid in new_all_ids if cid not in pushed_today] if (is_intraday and not is_manual) else new_all_ids

    # 針對即將推播的標的補上真實盤中即時報價與漲跌幅（修正 (+0.0%) 問題）
    if is_intraday and fresh_ids:
        rt_top = get_live_quotes(fresh_ids)
        for grp in (bo, rb, lb):
            for x in grp:
                q = rt_top.get(x["id"])
                if q and q.get("price") and q.get("yesterday"):
                    ft = lambda v: fmt_tick(v, x["id"].startswith("00"))
                    chg = (q["price"] - q["yesterday"]) / q["yesterday"] * 100
                    x["pstr"] = f"{ft(q['price'])} ({chg:+.1f}%)"

    # 盤中時段過濾掉今日已推播過的重複標的（盤後 18:00 總結與手動觸發則保留完整總榜）
    if is_intraday and not is_manual:
        bo = [x for x in bo if x["id"] in fresh_ids]
        rb = [x for x in rb if x["id"] in fresh_ids]
        lb = [x for x in lb if x["id"] in fresh_ids]

    all_pushed_now = sorted(pushed_today | set(fresh_ids))
    if GH_TOKEN and GH_REPO and new_all_ids:
        try:
            url = f"{GH_API_BASE}{GH_REPO}/contents/daily_picks.json"
            hdr = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
            picks_data = {
                "updated_at": tw_now.strftime("%Y-%m-%d %H:%M"),
                "session": session_tag,
                "pushed_date": today_str,
                "pushed_ids": all_pushed_now,
                "A": [x["id"] for x in bo],
                "B": [x["id"] for x in rb],
                "C": [x["id"] for x in lb],
                "all_ids": new_all_ids,
            }
            payload = {
                "message": f"Update daily_picks ({tw_now.strftime('%Y-%m-%d %H:%M')})",
                "content": base64.b64encode(json.dumps(picks_data, ensure_ascii=False, indent=2).encode("utf-8")).decode("utf-8"),
            }
            if sha:
                payload["sha"] = sha
            requests.put(url, headers=hdr, json=payload, timeout=10)
        except Exception as e:
            print(f"同步 daily_picks.json 失敗: {e}")

    if not LINE_TOKEN or not LINE_USER_ID or not (bo or rb or lb):
        print("盤中無新進榜精選標的（已略過重複推播以節省 LINE 額度）")
        return

    resp = requests.post(LINE_PUSH_URL, headers={"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"},
                         json=build_payload(twii, is_bear, bo, rb, lb, session_tag), timeout=15)
    print("LINE Push Status:", resp.status_code, resp.text)


if __name__ == "__main__":
    alert_main() if sys.argv[1:2] == ["alert"] else main()
