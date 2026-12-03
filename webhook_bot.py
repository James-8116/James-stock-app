import os
import re
import json
import time
import base64
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from flask import Flask, request

app = Flask(__name__)

# ================= 環境變數與自選股設定 =================
LINE_TOKEN = "".join((os.environ.get("LINE_TOKEN") or os.environ.get("LINE_CHANNEL_ACCESS_TOKEN") or "").split())
FINMIND_TOKEN = "".join((os.environ.get("FINMIND_TOKEN") or "").split())
GH_TOKEN = "".join((os.environ.get("GITHUB_TOKEN") or "").split())
GH_REPO = "".join((os.environ.get("GITHUB_REPO") or "").split())

FINMIND_URL = "https://api.finmindtrade." + "com/api/v4/data"
TWSE_STOCK_URL = "https://openapi.twse." + "com.tw/v1/exchangeReport/STOCK_DAY_ALL"
TPEX_STOCK_URL = "https://www.tpex." + "org.tw/openapi/v1/tpex_mainboard_quotes"
LINE_REPLY_URL = "https://api.line." + "me/v2/bot/message/reply"
LINE_PUSH_URL = "https://api.line." + "me/v2/bot/message/push"
GH_API_BASE = "https://" + "api.github." + "com/repos/"

DEFAULT_WATCHLIST = [
    "2330", "2317", "2454", "2303", "2382",
    "3231", "2603", "2881", "2882", "3017"
]
env_wl = os.environ.get("WATCHLIST", "").strip()
BASE_WATCHLIST = [s.strip() for s in re.split(r"[,，\s]+", env_wl) if re.fullmatch(r"\d{4}", s.strip())] or DEFAULT_WATCHLIST
WATCHLIST_FILE = "user_watchlists.json"
USER_WATCHLISTS = {}
GH_WL_SHA = None


def load_gh_watchlist():
    global GH_WL_SHA
    if not GH_TOKEN or not GH_REPO:
        return None
    url = f"{GH_API_BASE}{GH_REPO}/contents/watchlist.json"
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    try:
        r = requests.get(url, headers=headers, timeout=6)
        if r.status_code == 200:
            data = r.json()
            GH_WL_SHA = data.get("sha")
            content = base64.b64decode(data["content"]).decode("utf-8")
            codes = json.loads(content)
            if isinstance(codes, list):
                return [str(c) for c in codes if re.fullmatch(r"\d{4}", str(c))]
    except Exception as e:
        print("讀取 GitHub watchlist 失敗:", e)
    return None


def save_gh_watchlist(codes):
    global GH_WL_SHA
    if not GH_TOKEN or not GH_REPO:
        return
    url = f"{GH_API_BASE}{GH_REPO}/contents/watchlist.json"
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    try:
        if not GH_WL_SHA:
            r_get = requests.get(url, headers=headers, timeout=5)
            if r_get.status_code == 200:
                GH_WL_SHA = r_get.json().get("sha")
        b64_str = base64.b64encode(json.dumps(codes, ensure_ascii=False).encode("utf-8")).decode("utf-8")
        payload = {"message": "Sync watchlist.json from LINE Bot", "content": b64_str}
        if GH_WL_SHA:
            payload["sha"] = GH_WL_SHA
        r_put = requests.put(url, headers=headers, json=payload, timeout=8)
        if r_put.status_code in (200, 201):
            GH_WL_SHA = r_put.json()["content"]["sha"]
    except Exception as e:
        print("寫入 GitHub watchlist 失敗:", e)


def load_watchlists():
    global USER_WATCHLISTS
    if os.path.exists(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                USER_WATCHLISTS = json.load(f)
        except Exception:
            USER_WATCHLISTS = {}


def save_watchlists(user_id=None):
    try:
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(USER_WATCHLISTS, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("儲存本機自選股失敗:", e)
    if user_id and (user_id in USER_WATCHLISTS):
        save_gh_watchlist(USER_WATCHLISTS[user_id])


def get_user_watchlist(user_id):
    key = user_id or "default"
    gh_list = load_gh_watchlist()
    if gh_list is not None:
        USER_WATCHLISTS[key] = gh_list
        return USER_WATCHLISTS[key]
    if key not in USER_WATCHLISTS:
        USER_WATCHLISTS[key] = list(BASE_WATCHLIST)
        save_watchlists(key)
    return USER_WATCHLISTS[key]


load_watchlists()
STOCK_NAME_CACHE = {}
CACHE_EXPIRE_TS = 0


def get_stock_name(stock_id):
    global STOCK_NAME_CACHE, CACHE_EXPIRE_TS
    now_ts = time.time()
    if not STOCK_NAME_CACHE or now_ts > CACHE_EXPIRE_TS:
        temp_map = {}
        try:
            rows = requests.get(TWSE_STOCK_URL, timeout=10).json()
            for r in rows:
                sid = str(r.get("Code", "")).strip()
                sname = str(r.get("Name", "")).strip()
                if sid and sname:
                    temp_map[sid] = sname
        except Exception:
            pass
        try:
            rows_o = requests.get(TPEX_STOCK_URL, timeout=10).json()
            for r in rows_o:
                sid = str(r.get("SecuritiesCompanyCode", "")).strip()
                sname = str(r.get("CompanyName", "")).strip()
                if sid and sname:
                    temp_map[sid] = sname
        except Exception:
            pass
        if not temp_map and FINMIND_TOKEN:
            try:
                res = requests.get(
                    FINMIND_URL,
                    params={"dataset": "TaiwanStockInfo", "token": FINMIND_TOKEN},
                    timeout=10
                ).json()
                if res.get("msg") == "success" and res.get("data"):
                    for row in res["data"]:
                        sid = str(row.get("stock_id", "")).strip()
                        sname = str(row.get("stock_name", "")).strip()
                        if sid and sname:
                            temp_map[sid] = sname
            except Exception:
                pass
        if temp_map:
            STOCK_NAME_CACHE = temp_map
            CACHE_EXPIRE_TS = now_ts + 43200
    return STOCK_NAME_CACHE.get(stock_id, stock_id)


def fetch_realtime_quote(stock_id):
    """抓取證交所/櫃買盤中即時報價 (MIS API)，失敗時安全回傳 None"""
    hdr = {"User-Agent": "Mozilla/5.0"}
    try:
        s = requests.Session()
        mis_base = "https://mis.twse." + "com.tw/stock/"
        s.get(mis_base + "fibest.jsp", headers=hdr, timeout=3)
        r = s.get(
            mis_base + f"api/getStockInfo.jsp?ex_ch=tse_{stock_id}.tw|otc_{stock_id}.tw&json=1&delay=0",
            headers=hdr,
            timeout=3
        ).json()
        for info in r.get("msgArray", []):
            raw_p = info.get("z") if info.get("z") not in (None, "-", "") else info.get("pz")
            if raw_p not in (None, "-", "") and float(raw_p) > 0:
                live_p = float(raw_p)
                live_y = float(info["y"]) if info.get("y") not in (None, "-", "") else None
                live_o = float(info["o"]) if info.get("o") not in (None, "-", "") else None
                live_h = float(info["h"]) if info.get("h") not in (None, "-", "") else None
                live_l = float(info["l"]) if info.get("l") not in (None, "-", "") else None
                live_v = int(float(info["v"])) * 1000 if info.get("v") not in (None, "-", "") else None
                return {
                    "price": live_p,
                    "yesterday": live_y,
                    "open": live_o,
                    "high": live_h,
                    "low": live_l,
                    "volume": live_v
                }
    except Exception as e:
        print(f"即時報價略過 ({stock_id}): {e}")
    return None
def check_inst_buy_5d(stock_id):
    if not FINMIND_TOKEN:
        return None
    start = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")
    params = {
        "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
        "data_id": stock_id,
        "start_date": start,
        "token": FINMIND_TOKEN,
    }
    try:
        res = requests.get(FINMIND_URL, params=params, timeout=10).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            recent = sorted(df["date"].unique())[-5:]
            return int(round(df[df["date"].isin(recent)]["net"].sum() / 1000))
    except Exception:
        pass
    return None


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + (avg_gain / avg_loss)))


def calculate_atr(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1
    ).max(axis=1)
    return tr.rolling(period).mean()


def calculate_supertrend(df, period=10, multiplier=3.0):
    """計算 SuperTrend(10, 3) 指標線與趨勢方向 (1=多頭綠線, -1=空頭紅線)"""
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)
    pc = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()],
        axis=1
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().values

    hl2 = (high + low) / 2.0
    basic_ub = hl2 + multiplier * atr
    basic_lb = hl2 - multiplier * atr
    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)
    st_dir = np.ones(n, dtype=int)
    st_line = np.full(n, np.nan)

    for i in range(1, n):
        if np.isnan(atr[i]):
            continue
        if np.isnan(final_ub[i - 1]):
            final_ub[i], final_lb[i] = basic_ub[i], basic_lb[i]
            st_dir[i] = 1 if close[i] > final_ub[i] else -1
            st_line[i] = final_lb[i] if st_dir[i] == 1 else final_ub[i]
            continue
        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]) else final_ub[i - 1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]) else final_lb[i - 1]
        if st_dir[i - 1] == -1 and close[i] > final_ub[i - 1]:
            st_dir[i] = 1
        elif st_dir[i - 1] == 1 and close[i] < final_lb[i - 1]:
            st_dir[i] = -1
        else:
            st_dir[i] = st_dir[i - 1]
        st_line[i] = final_lb[i] if st_dir[i] == 1 else final_ub[i]

    return pd.Series(st_line, index=df.index), pd.Series(st_dir, index=df.index)
def detect_chart_patterns(df):
    """辨識高勝率型態（W底突破、看漲旗型、破底翻、多頭吞噬）與做頭避雷（M頭破頸線）"""
    buy_tags, sell_tags = [], []
    if len(df) < 35:
        return buy_tags, sell_tags

    o, h, l, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close")]
    op, cp = float(df["Open"].iloc[-2]), float(df["Close"].iloc[-2])
    lp5 = float(df["Low"].iloc[-6:-1].min())
    body, l_shd, u_shd = abs(c - o), min(c, o) - l, h - max(c, o)
    pct = (c - cp) / cp * 100 if cp > 0 else 0.0
    vs = df["Volume"]

    is_ham = l_shd >= max(body, c * 0.003) * 1.5 and u_shd <= l_shd * 0.4
    if l < lp5 and c > lp5 and (c >= o or is_ham):
        buy_tags.append("破底翻")
    if cp < op and c > o and o <= cp * 1.003 and c >= op:
        buy_tags.append("多頭吞噬")

    win_w = df.iloc[-35:-1]
    left_p, right_p = win_w.iloc[:17], win_w.iloc[17:]
    l1, l1_idx = float(left_p["Low"].min()), left_p["Low"].idxmin()
    l2, l2_idx = float(right_p["Low"].min()), right_p["Low"].idxmin()
    mid_df = win_w.loc[l1_idx:l2_idx]
    if len(mid_df) >= 5 and l1 > 0:
        neck = float(mid_df["High"].max())
        v10 = float(vs.iloc[-11:-1].mean())
        if l2 >= l1 * 0.985 and (neck - l1) / l1 >= 0.045 and cp <= neck * 1.005 and c > neck and c > o and float(vs.iloc[-1]) > v10 * 1.15:
            buy_tags.append("W底突破")

    pole_low = float(df["Low"].iloc[-24:-10].min())
    pole_high = float(df["High"].iloc[-16:-6].max())
    flag_df = df.iloc[-8:-1]
    if pole_low > 0 and (pole_high - pole_low) / pole_low >= 0.14 and len(flag_df) >= 6:
        fh1, fh2 = float(flag_df["High"].iloc[:3].max()), float(flag_df["High"].iloc[-3:].max())
        fl1, fl2 = float(flag_df["Low"].iloc[:3].min()), float(flag_df["Low"].iloc[-3:].min())
        if fh2 < fh1 and fl2 <= fl1 and fl2 > pole_low + (pole_high - pole_low) * 0.45 and float(flag_df["Volume"].mean()) < float(df["Volume"].iloc[-20:-8].mean()) * 0.85 and c > fh2 and c > o and pct >= 2.0:
            buy_tags.append("看漲旗型")

    h1, h1_idx = float(left_p["High"].max()), left_p["High"].idxmax()
    h2, h2_idx = float(right_p["High"].max()), right_p["High"].idxmax()
    mid_m = win_w.loc[h1_idx:h2_idx]
    if len(mid_m) >= 5 and h1 > 0:
        m_neck = float(mid_m["Low"].min())
        if abs(h1 - h2) / h1 <= 0.035 and (h1 - m_neck) / h1 >= 0.05 and cp >= m_neck and c < m_neck and c < o:
            sell_tags.append("M頭破頸線")

    return buy_tags, sell_tags


def run_v6_backtest(df):
    """引擎 A：順勢突破＋ST翻綠爆量 2 年回測（收盤確認停損＋+6.5%移動保本）"""
    if len(df) < 130:
        return 0, 0.0, 0.0
    close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
    ma5, ma20, ma60, ma120 = close.rolling(5).mean(), close.rolling(20).mean(), close.rolling(60).mean(), close.rolling(120).mean()
    vol_ma5 = vol.rolling(5).mean()
    rsi = calculate_rsi(close, 14)
    _, st_dir_s = calculate_supertrend(df, period=10, multiplier=3.0)

    trades = []
    in_pos, entry_p, stop_p, be_armed, above_m20, hold_days = False, 0.0, 0.0, False, False, 0
    fee = 0.00585

    for i in range(122, len(df) - 1):
        c, o, l, h = float(close.iloc[i]), float(open_p.iloc[i]), float(low.iloc[i]), float(high.iloc[i])
        c_prev = float(close.iloc[i - 1])
        v, v_ma5 = float(vol.iloc[i]), float(vol_ma5.iloc[i])
        m5, m20, m60, m120 = float(ma5.iloc[i]), float(ma20.iloc[i]), float(ma60.iloc[i]), float(ma120.iloc[i])
        m60_20d_ago = float(ma60.iloc[i - 20])
        r = float(rsi.iloc[i])
        st_cur, st_prev = int(st_dir_s.iloc[i]), int(st_dir_s.iloc[i - 1])

        if m60_20d_ago <= 0 or m60 <= 0:
            continue

        prev_20d_high = float(close.iloc[i - 20 : i].max())
        box_h = float(high.iloc[i - 5 : i].max())
        box_l = float(low.iloc[i - 5 : i].min())
        box_range = (box_h - box_l) / box_l if box_l > 0 else 1.0
        ma60_bias = (c - m60) / m60

        if not in_pos:
            body = c - o
            upper_shadow = h - c
            pct_chg = (c - c_prev) / c_prev
            is_clean_k = (body > 0) and (upper_shadow <= body * 0.45) and (0.018 <= pct_chg <= 0.09) and (52 <= r <= 76)

            cond_a1 = (c > m20 > m60 > m120) and (st_cur == 1) and ((m60 - m60_20d_ago) / m60_20d_ago >= 0.015) and (ma60_bias <= 0.22) and (box_range <= 0.095) and (c > prev_20d_high) and (v > v_ma5 * 1.20)
            cond_a2 = (st_cur == 1 and st_prev == -1) and (c > m60) and (c > m20) and (m60 >= m60_20d_ago * 0.995) and (ma60_bias <= 0.16) and (v > v_ma5 * 1.50)

            if (cond_a1 or cond_a2) and is_clean_k:
                in_pos = True
                entry_p = c
                stop_p = c * 0.935
                be_armed = False
                above_m20 = True
                hold_days = 0
        else:
            hold_days += 1
            if h >= entry_p * 1.065:
                be_armed = True
            if c > m20:
                above_m20 = True

            if h >= entry_p * 1.12:
                trades.append(((max(o, entry_p * 1.12) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif above_m20 and c < m5 and c >= entry_p * 1.025:
                trades.append(((c - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif be_armed and c <= entry_p * 1.025:
                trades.append(((max(c, entry_p * 1.025) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif l <= entry_p * 0.895:
                trades.append(((min(o, entry_p * 0.895) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif c <= stop_p or hold_days >= 18:
                trades.append(((c - entry_p) / entry_p - fee) * 100)
                in_pos = False

    if not trades:
        return 0, 0.0, 0.0
    wins = [t for t in trades if t > 0]
    return len(trades), len(wins) / len(trades) * 100, sum(trades) / len(trades)
def run_fib_rebound_backtest(df):
    """引擎 B：黃金分割共振 2 年回測（+6.5%移動保本＋觸及月線/5日線移動停利＋收盤停損）"""
    if len(df) < 70:
        return 0, 0.0, 0.0
    close, open_p, high, low = df["Close"], df["Open"], df["High"], df["Low"]
    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    rsi = calculate_rsi(close, 14)

    trades = []
    in_pos, entry_p, stop_p, be_armed, hold_days = False, 0.0, 0.0, False, 0
    fee = 0.00585

    for i in range(62, len(df) - 1):
        c, o, l, h = float(close.iloc[i]), float(open_p.iloc[i]), float(low.iloc[i]), float(high.iloc[i])
        m5, m20 = float(ma5.iloc[i]), float(ma20.iloc[i])
        m60, m60_prev = float(ma60.iloc[i]), float(ma60.iloc[i - 20])
        r, r_prev = float(rsi.iloc[i]), float(rsi.iloc[i - 1])
        h60, l60 = float(high.iloc[i - 60 : i].max()), float(low.iloc[i - 60 : i].min())
        swing = h60 - l60

        if not in_pos:
            if swing <= 0 or m60 <= m60_prev:
                continue
            fib500 = h60 - swing * 0.500
            fib618 = h60 - swing * 0.618

            hit_fib = (abs(l - fib500) / fib500 <= 0.025) or (abs(l - fib618) / fib618 <= 0.025) or (abs(c - fib500) / fib500 <= 0.025) or (abs(c - fib618) / fib618 <= 0.025)
            lower_shadow = min(c, o) - l
            is_stop_drop = (r <= 45) and (r > r_prev) and (c >= m5 * 0.99 or lower_shadow > abs(c - o) * 0.6 or c > o)

            if hit_fib and is_stop_drop:
                in_pos = True
                entry_p = c
                stop_p = c * 0.935
                be_armed = False
                hold_days = 0
        else:
            hold_days += 1
            if h >= entry_p * 1.065:
                be_armed = True

            if h >= entry_p * 1.12:
                trades.append(((max(o, entry_p * 1.12) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif h >= m20 and m20 >= entry_p * 1.025:
                trades.append(((m20 - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif be_armed and c <= entry_p * 1.025:
                trades.append(((max(c, entry_p * 1.025) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif l <= entry_p * 0.895:
                trades.append(((min(o, entry_p * 0.895) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif c <= stop_p or hold_days >= 18:
                trades.append(((c - entry_p) / entry_p - fee) * 100)
                in_pos = False

    if not trades:
        return 0, 0.0, 0.0
    wins = [t for t in trades if t > 0]
    return len(trades), len(wins) / len(trades) * 100, sum(trades) / len(trades)


def run_left_oversold_backtest(df):
    """引擎 C：高勝率左側超跌低接 2 年回測（站上5日線＋RSI勾頭＋年線趨勢保護＋+6.5%移動保本）"""
    if len(df) < 265:
        return 0, 0.0, 0.0
    close, open_p, high, low = df["Close"], df["Open"], df["High"], df["Low"]
    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma120 = close.rolling(120).mean()
    ma240 = close.rolling(240).mean()
    rsi = calculate_rsi(close, 14)

    trades = []
    in_pos, entry_p, stop_p, be_armed, hold_days = False, 0.0, 0.0, False, 0
    fee = 0.00585

    for i in range(262, len(df) - 1):
        c, o, l, h = float(close.iloc[i]), float(open_p.iloc[i]), float(low.iloc[i]), float(high.iloc[i])
        l_prev = float(low.iloc[i - 1])
        m5, m20, m120, m240 = float(ma5.iloc[i]), float(ma20.iloc[i]), float(ma120.iloc[i]), float(ma240.iloc[i])
        m240_prev = float(ma240.iloc[i - 20])
        r, r_prev = float(rsi.iloc[i]), float(rsi.iloc[i - 1])
        if pd.isna(m240) or pd.isna(m240_prev) or pd.isna(r) or m20 <= 0:
            continue

        h60, l60 = float(high.iloc[i - 59 : i + 1].max()), float(low.iloc[i - 59 : i + 1].min())
        swing = h60 - l60
        fib786 = h60 - swing * 0.786 if swing > 0 else 0

        if not in_pos:
            near_ma120 = abs(c - m120) / m120 <= 0.035 or abs(l - m120) / m120 <= 0.035
            near_ma240 = abs(c - m240) / m240 <= 0.035 or abs(l - m240) / m240 <= 0.035
            near_fib786 = fib786 > 0 and (abs(c - fib786) / fib786 <= 0.030 or abs(l - fib786) / fib786 <= 0.030)
            ma20_bias = (c - m20) / m20
            is_oversold = (r <= 30.0) or (ma20_bias <= -0.10)
            is_right_turn = (c > m5) and (r > r_prev) and (c >= l_prev or c > o)
            long_term_ok = m240 >= m240_prev * 0.995

            if (near_ma120 or near_ma240 or near_fib786) and is_oversold and is_right_turn and long_term_ok:
                in_pos = True
                entry_p = c
                stop_p = c * 0.935
                be_armed = False
                hold_days = 0
        else:
            hold_days += 1
            if h >= entry_p * 1.065:
                be_armed = True

            if h >= entry_p * 1.12:
                trades.append(((max(o, entry_p * 1.12) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif h >= m20 and m20 >= entry_p * 1.025:
                trades.append(((m20 - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif be_armed and c <= entry_p * 1.025:
                trades.append(((max(c, entry_p * 1.025) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif l <= entry_p * 0.895:
                trades.append(((min(o, entry_p * 0.895) - entry_p) / entry_p - fee) * 100)
                in_pos = False
            elif c <= stop_p or hold_days >= 18:
                trades.append(((c - entry_p) / entry_p - fee) * 100)
                in_pos = False

    if not trades:
        return 0, 0.0, 0.0
    wins = [t for t in trades if t > 0]
    return len(trades), len(wins) / len(trades) * 100, sum(trades) / len(trades)
def analyze_single_stock_v6(stock_id, include_backtest=True, include_inst=True):
    df = yf.download(f"{stock_id}.TW", period="2y", progress=False, auto_adjust=True)
    if df.empty:
        df = yf.download(f"{stock_id}.TWO", period="2y", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close", "Volume"])

    if df.empty or len(df) < 125:
        return None

    rt = fetch_realtime_quote(stock_id)
    is_live = False
    if rt and rt["price"]:
        is_live = True
        live_p = rt["price"]
        live_y = rt["yesterday"]
        live_o = rt["open"] or live_p
        live_h = rt["high"] or live_p
        live_l = rt["low"] or live_p
        live_v = rt["volume"]

        today_str = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")
        if df.index[-1].strftime("%Y-%m-%d") == today_str:
            df.iloc[-1, df.columns.get_loc("Close")] = live_p
            df.iloc[-1, df.columns.get_loc("High")] = max(float(df["High"].iloc[-1]), live_h)
            df.iloc[-1, df.columns.get_loc("Low")] = min(float(df["Low"].iloc[-1]), live_l)
            if live_o:
                df.iloc[-1, df.columns.get_loc("Open")] = live_o
            if live_v and live_v > 0:
                df.iloc[-1, df.columns.get_loc("Volume")] = live_v
        else:
            new_row = df.iloc[[-1]].copy()
            new_row.index = pd.to_datetime([today_str])
            new_row["Open"], new_row["High"], new_row["Low"], new_row["Close"] = live_o, live_h, live_l, live_p
            if live_v and live_v > 0:
                new_row["Volume"] = live_v
            df = pd.concat([df, new_row])
        if live_y and len(df) >= 2:
            df.iloc[-2, df.columns.get_loc("Close")] = live_y

    name = get_stock_name(stock_id)
    inst_5d = check_inst_buy_5d(stock_id) if include_inst else None
    buy_tags, sell_tags = detect_chart_patterns(df)

    st_line_s, st_dir_s = calculate_supertrend(df, period=10, multiplier=3.0)
    st_val = float(st_line_s.iloc[-1])
    st_dir = int(st_dir_s.iloc[-1])
    prev_st_dir = int(st_dir_s.iloc[-2])
    st_flip_green = (st_dir == 1 and prev_st_dir == -1)
    if st_flip_green:
        buy_tags.insert(0, "🟢ST翻綠")

    close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
    curr_c, c_prev = float(close.iloc[-1]), float(close.iloc[-2])
    l_prev = float(low.iloc[-2])
    curr_o, curr_h, curr_l = float(open_p.iloc[-1]), float(high.iloc[-1]), float(low.iloc[-1])
    pct_chg = (curr_c - c_prev) / c_prev * 100

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60_s = close.rolling(60).mean()
    ma60, ma60_20d_ago = float(ma60_s.iloc[-1]), float(ma60_s.iloc[-21])
    ma120 = float(close.rolling(120).mean().iloc[-1])
    ma240 = float(close.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    ma240_20d_ago = float(close.rolling(240).mean().iloc[-21]) if len(df) >= 261 else None
    rsi_s = calculate_rsi(close, 14)
    rsi, prev_rsi = float(rsi_s.iloc[-1]), float(rsi_s.iloc[-2])

    vol_ma5 = float(vol.rolling(5).mean().iloc[-1])
    curr_v = float(vol.iloc[-1])
    vol_ratio = curr_v / vol_ma5 if vol_ma5 > 0 else 1.0

    prev_20d_high = float(close.iloc[-21:-1].max())
    box_h = float(high.iloc[-6:-1].max())
    box_l = float(low.iloc[-6:-1].min())
    box_range = (box_h - box_l) / box_l * 100 if box_l > 0 else 99.0
    ma60_slope = (ma60 - ma60_20d_ago) / ma60_20d_ago * 100 if ma60_20d_ago > 0 else 0.0
    ma60_bias = (curr_c - ma60) / ma60 * 100 if ma60 > 0 else 0.0
    ma20_bias = (curr_c - ma20) / ma20 * 100 if ma20 > 0 else 0.0

    h60 = float(high.iloc[-60:].max())
    l60 = float(low.iloc[-60:].min())
    swing = h60 - l60
    fib500 = h60 - swing * 0.500
    fib618 = h60 - swing * 0.618
    fib786 = h60 - swing * 0.786
    has_bull_pat = any(k in buy_tags for k in ("W底突破", "看漲旗型"))
    c1_trend = (curr_c > ma20 > ma60 > ma120) and (st_dir == 1) and (ma60_slope >= 1.5) and (ma60_bias <= 22.0)
    c2_box = (box_range <= 9.5) or has_bull_pat
    body = curr_c - curr_o
    upper_shadow = curr_h - curr_c
    c3_clean_k = (body > 0) and (upper_shadow <= body * 0.45) and (1.8 <= pct_chg <= 9.0)
    c4_break = (curr_c > prev_20d_high) and (vol_ratio >= 1.20) and (52 <= rsi <= 76)

    cond_a1 = c1_trend and c2_box and c3_clean_k and c4_break
    cond_a2 = (
        st_flip_green
        and (curr_c > ma60)
        and (curr_c > ma20)
        and (ma60 >= ma60_20d_ago * 0.995)
        and (ma60_bias <= 16.0)
        and (vol_ratio >= 1.50)
        and c3_clean_k
        and (52 <= rsi <= 76)
    )
    is_v6_pass = (cond_a1 or cond_a2) and (not sell_tags)

    near_fib500 = abs(curr_c - fib500) / fib500 <= 0.025 or abs(curr_l - fib500) / fib500 <= 0.025
    near_fib618 = abs(curr_c - fib618) / fib618 <= 0.025 or abs(curr_l - fib618) / fib618 <= 0.025
    lower_shadow = min(curr_c, curr_o) - curr_l
    is_rebound_ready = (
        (ma60 > ma60_20d_ago)
        and (near_fib500 or near_fib618)
        and (rsi <= 45)
        and (rsi > prev_rsi)
        and (curr_c >= ma5 * 0.99 or lower_shadow > abs(body) * 0.6 or curr_c > curr_o)
        and (not sell_tags)
    )

    near_ma120 = abs(curr_c - ma120) / ma120 <= 0.035 or abs(curr_l - ma120) / ma120 <= 0.035
    near_ma240 = (ma240 is not None and not pd.isna(ma240)) and (
        abs(curr_c - ma240) / ma240 <= 0.035 or abs(curr_l - ma240) / ma240 <= 0.035
    )
    near_fib786 = abs(curr_c - fib786) / fib786 <= 0.030 or abs(curr_l - fib786) / fib786 <= 0.030
    is_oversold = (rsi <= 30.0) or (ma20_bias <= -10.0)
    is_right_turn = (curr_c > ma5) and (rsi > prev_rsi) and (curr_c >= l_prev or curr_c > curr_o)
    long_term_ok = True if (ma240_20d_ago is None or pd.isna(ma240_20d_ago) or ma240 is None or pd.isna(ma240)) else (ma240 >= ma240_20d_ago * 0.995)
    is_left_buy_ready = (near_ma120 or near_ma240 or near_fib786) and is_oversold and is_right_turn and long_term_ok and (not sell_tags)

    close_stop = curr_c * 0.935
    dyn_stop = min(curr_c * 0.975, max(close_stop, st_val)) if st_dir == 1 else close_stop
    be_trigger = curr_c * 1.065
    be_lock = curr_c * 1.025
    trail_5ma = max(ma5, be_lock)

    if include_backtest:
        v6_cnt, v6_win, v6_ret = run_v6_backtest(df)
        reb_cnt, reb_win, reb_ret = run_fib_rebound_backtest(df)
        left_cnt, left_win, left_ret = run_left_oversold_backtest(df)

        if is_v6_pass or (v6_cnt > 0 and curr_c >= ma20):
            bt_label = f"順勢/ST回測 {v6_cnt}次｜勝率 {v6_win:.0f}%｜均報 {v6_ret:+.1f}%"
        elif is_left_buy_ready and left_cnt > 0:
            bt_label = f"超跌低接回測 {left_cnt}次｜勝率 {left_win:.0f}%｜均報 {left_ret:+.1f}%"
        elif reb_cnt > 0:
            bt_label = f"黃金共振回測 {reb_cnt}次｜勝率 {reb_win:.0f}%｜均報 {reb_ret:+.1f}%"
        elif left_cnt > 0:
            bt_label = f"超跌低接回測 {left_cnt}次｜勝率 {left_win:.0f}%｜均報 {left_ret:+.1f}%"
        else:
            bt_label = "近 2 年無完全吻合之波段訊號"
    else:
        bt_label = ""

    pat_suffix = f"（型態：{'、'.join(buy_tags)}）" if buy_tags else ""

    if sell_tags:
        mode = "WAIT"
        short_tag = "⚠️做頭警示"
        action_summary = f"⚠️ 警示：偵測到【{'、'.join(sell_tags)}】做頭轉弱訊號，建議觀望或減碼！"
        buy_advice = f"暫停追高，靜待回測 {fib618:.1f} 元止跌"
        sell_advice = f"若持有，反彈不過月線 {ma20:.1f} 元建議獲利了結"
        stop_advice = f"收盤跌破 {close_stop:.1f} 元嚴格停損"
    elif is_v6_pass:
        mode = "BREAKOUT"
        short_tag = "🟢ST翻綠爆量" if (cond_a2 and not cond_a1) else "🚀順勢突破"
        action_summary = f"{short_tag}！{pat_suffix}多頭點火可順勢進場。"
        buy_advice = f"{curr_c * 0.995:.1f} ~ {curr_c * 1.01:.1f} 元（突破確認區）"
        sell_advice = f"漲逾 {be_trigger:.1f} (+6.5%) 啟動保本，守 ST({st_val:.1f}) / 5日線({trail_5ma:.1f})"
        stop_advice = f"收盤價跌破 {dyn_stop:.1f} 元 ({(dyn_stop - curr_c)/curr_c*100:.1f}%) 停損"
    elif is_left_buy_ready:
        mode = "LEFT_BUY"
        short_tag = "🧲超跌低接"
        sup_lvl = "年線 240MA" if near_ma240 else ("半年線 120MA" if near_ma120 else "Fib 0.786 深水區")
        action_summary = f"🧲 觸及 {sup_lvl} 且站上 5 日線＋RSI 勾頭確認止跌！{pat_suffix}"
        buy_advice = f"{curr_c * 0.985:.1f} ~ {curr_c:.1f} 元（分批左側低接）"
        sell_advice = f"觸月線 {ma20:.1f} 元落袋；或漲逾 {be_trigger:.1f} (+6.5%) 守 5日線 ({trail_5ma:.1f})"
        stop_advice = f"收盤價跌破 {close_stop:.1f} 元 (-6.5%) 停損（盤中極端 -10.5% 保護）"
    elif is_rebound_ready:
        mode = "REBOUND"
        short_tag = "📐黃金反彈"
        hit_lvl = "0.618 黃金深水區" if near_fib618 else "0.500 半山腰支撐"
        reb_stop = max(fib786, close_stop)
        action_summary = f"📐 觸及 {hit_lvl} 且季線向上、RSI 勾頭止跌！{pat_suffix}"
        buy_advice = f"{curr_l:.1f} ~ {curr_c:.1f} 元（貼近黃金支撐低接）"
        sell_advice = f"觸月線 {ma20:.1f} 元落袋；或漲逾 {be_trigger:.1f} (+6.5%) 守 5日線 ({trail_5ma:.1f})"
        stop_advice = f"收盤價跌破 {reb_stop:.1f} 元停損；空手跌破站回可抓破底翻"
    else:
        mode = "WAIT"
        short_tag = "🟢ST翻綠" if st_flip_green else "⏳觀望"
        if curr_c > fib500:
            next_fib_txt = f"0.500 支撐 {fib500:.1f} 元"
            reb_stop = fib618
        elif curr_c > fib618:
            next_fib_txt = f"0.618 支撐 {fib618:.1f} 元"
            reb_stop = fib786
        else:
            next_fib_txt = f"0.786 極限支撐 {fib786:.1f} 元（等站上 5日線 {ma5:.1f}）"
            reb_stop = close_stop
        action_summary = f"{'🟢 SuperTrend 剛翻綠轉強（量比不足1.5x），建議觀察量能補出。' if st_flip_green else '⏳ 尚未滿足止跌／突破共振條件，建議耐心等待。'}{pat_suffix}"
        buy_advice = f"低接等 {next_fib_txt}；追強等站上 {prev_20d_high:.1f} 元"
        sell_advice = f"若持有，觸及月線 {ma20:.1f} 元可先分批落袋"
        stop_advice = f"收盤價跌破 {reb_stop:.1f} 元停損（防盤中下影線洗盤）"

    return {
        "id": stock_id, "name": name, "inst_5d": inst_5d, "mode": mode, "short_tag": short_tag,
        "is_live": is_live,
        "close": curr_c, "pct": pct_chg, "rsi": rsi,
        "st_val": st_val, "st_dir": st_dir,
        "vol_ratio": vol_ratio, "box_range": box_range, "ma60_slope": ma60_slope,
        "ma60_bias": ma60_bias, "ma20_bias": ma20_bias,
        "break_lvl": prev_20d_high, "fib500": fib500, "fib618": fib618, "fib786": fib786,
        "ma120": ma120, "ma240": ma240,
        "c1": c1_trend, "c2": c2_box, "c3": c3_clean_k, "c4": c4_break,
        "bt_label": bt_label, "action_summary": action_summary,
        "buy_advice": buy_advice, "sell_advice": sell_advice, "stop_advice": stop_advice
    }
def build_stock_reply_card(s, in_watchlist=False):
    if s["mode"] == "BREAKOUT":
        header_bg, status_title, title_color = "#B91C1C", f"{s['short_tag']}（含ST翻綠/旗型/W底）！", "#FDE047"
    elif s["mode"] == "LEFT_BUY":
        header_bg, status_title, title_color = "#B45309", "🧲 符合高勝率超跌止跌買點！", "#FEF08A"
    elif s["mode"] == "REBOUND":
        header_bg, status_title, title_color = "#0F766E", "📐 黃金分割支撐止跌（搶反彈訊號）", "#99F6E4"
    else:
        header_bg, status_title, title_color = "#1E293B", "🔍 三引擎＋SuperTrend 診斷建議", "#93C5FD"

    pct_sign = "+" if s["pct"] >= 0 else ""
    price_tag = "⚡即時" if s.get("is_live") else "收盤"

    if s["inst_5d"] is not None:
        inst_sign = "+" if s["inst_5d"] > 0 else ""
        inst_color = "#D32F2F" if s["inst_5d"] > 0 else ("#2E7D32" if s["inst_5d"] < 0 else "#475569")
        inst_text = f"近5日三大法人：{inst_sign}{s['inst_5d']:,} 張"
    else:
        inst_color = "#475569"
        inst_text = "近5日三大法人：盤後更新中"

    check_icon = lambda ok: "✅" if ok else "❌"
    ma240_txt = f"{s['ma240']:.1f}" if (s["ma240"] is not None and not pd.isna(s["ma240"])) else "—"
    st_status_txt = f"🟢多頭支撐 {s['st_val']:.1f}" if s["st_dir"] == 1 else f"🔴空頭壓力 {s['st_val']:.1f}"
    st_status_col = "#0D9488" if s["st_dir"] == 1 else "#BE185D"

    wl_btn = {
        "type": "button",
        "style": "secondary" if in_watchlist else "primary",
        "color": "#64748B" if in_watchlist else "#0F766E",
        "height": "sm",
        "action": {
            "type": "message",
            "label": "➖ 移出自選股" if in_watchlist else "➕ 加入自選股",
            "text": f"刪除 {s['id']}" if in_watchlist else f"新增 {s['id']}"
        }
    }
    scan_btn = {
        "type": "button",
        "style": "secondary",
        "height": "sm",
        "action": {
            "type": "message",
            "label": "📋 掃描自選股",
            "text": "掃描"
        }
    }

    bubble = {
        "type": "bubble",
        "size": "mega",
        "header": {
            "type": "box", "layout": "vertical", "backgroundColor": header_bg, "paddingAll": "16px",
            "contents": [
                {"type": "text", "text": status_title, "color": title_color, "size": "sm", "weight": "bold"},
                {"type": "text", "text": f"{s['id']} {s['name']}", "color": "#FFFFFF", "size": "xxl", "weight": "bold", "margin": "xs"},
                {"type": "text", "text": f"{price_tag}：{s['close']:.2f} ({pct_sign}{s['pct']:.2f}%) ｜ RSI：{s['rsi']:.1f} ｜ 月乖離：{s['ma20_bias']:+.1f}%", "color": "#F1F5F9", "size": "xs", "margin": "xs", "wrap": True},
            ]
        },
        "body": {
            "type": "box", "layout": "vertical", "paddingAll": "16px",
            "contents": [
                {"type": "text", "text": f"🏦 {inst_text}", "size": "sm", "weight": "bold", "color": inst_color},
                {"type": "text", "text": f"📈 ST(10,3) 軌道：{st_status_txt}", "size": "sm", "weight": "bold", "color": st_status_col, "margin": "xs"},
                {"type": "text", "text": f"📊 {s['bt_label']}", "size": "sm", "weight": "bold", "color": "#1E3A8A", "margin": "xs", "wrap": True},
                {"type": "separator", "margin": "md"},
                {
                    "type": "box", "layout": "vertical", "margin": "md", "backgroundColor": "#F8FAFC", "paddingAll": "12px", "cornerRadius": "8px",
                    "contents": [
                        {"type": "text", "text": s["action_summary"], "size": "md", "weight": "bold", "color": "#0F172A", "wrap": True},
                        {"type": "text", "text": f"🟢 買進：{s['buy_advice']}", "size": "sm", "color": "#1E40AF", "weight": "bold", "margin": "md", "wrap": True},
                        {"type": "text", "text": f"🔴 停利：{s['sell_advice']}", "size": "sm", "color": "#B91C1C", "weight": "bold", "margin": "sm", "wrap": True},
                        {"type": "text", "text": f"🛡️ 防守/停損：{s['stop_advice']}", "size": "sm", "color": "#15803D", "weight": "bold", "margin": "sm", "wrap": True},
                    ]
                },
                {"type": "separator", "margin": "md"},
                {
                    "type": "box", "layout": "horizontal", "margin": "md", "backgroundColor": "#F1F5F9", "paddingAll": "8px", "cornerRadius": "6px",
                    "contents": [
                        {"type": "text", "text": f"Fib 0.500\n{s['fib500']:.1f}", "size": "xs", "color": "#334155", "weight": "bold", "align": "center", "wrap": True},
                        {"type": "text", "text": f"Fib 0.618\n{s['fib618']:.1f}", "size": "xs", "color": "#0F766E", "weight": "bold", "align": "center", "wrap": True},
                        {"type": "text", "text": f"Fib 0.786\n{s['fib786']:.1f}", "size": "xs", "color": "#B91C1C", "weight": "bold", "align": "center", "wrap": True},
                    ]
                },
                {
                    "type": "box", "layout": "horizontal", "margin": "xs", "backgroundColor": "#F8FAFC", "paddingAll": "6px", "cornerRadius": "6px",
                    "contents": [
                        {"type": "text", "text": f"半年線 120MA：{s['ma120']:.1f}", "size": "xs", "color": "#6D28D9", "weight": "bold", "align": "center"},
                        {"type": "text", "text": f"年線 240MA：{ma240_txt}", "size": "xs", "color": "#475569", "weight": "bold", "align": "center"},
                    ]
                },
                {"type": "separator", "margin": "lg"},
                {"type": "text", "text": "📋 順勢突破條件檢核：", "size": "sm", "weight": "bold", "color": "#475569", "margin": "md"},
                {"type": "text", "text": f"{check_icon(s['c1'])} 四線多頭＋ST綠線＋季線斜率 ({s['ma60_slope']:+.1f}%)", "size": "sm", "margin": "sm", "color": "#334155", "wrap": True},
                {"type": "text", "text": f"{check_icon(s['c2'])} 箱型壓縮 ({s['box_range']:.1f}%<=9.5%) 或旗型/W底", "size": "sm", "margin": "xs", "color": "#334155", "wrap": True},
                {"type": "text", "text": f"{check_icon(s['c3'])} 實體飽滿紅K防隔日沖 (漲幅1.8~9%)", "size": "sm", "margin": "xs", "color": "#334155", "wrap": True},
                {"type": "text", "text": f"{check_icon(s['c4'])} 突破20日高 {s['break_lvl']:.1f} ＋ 出量 ({s['vol_ratio']:.1f}x)", "size": "sm", "margin": "xs", "color": "#334155", "wrap": True},
            ]
        },
        "footer": {
            "type": "box",
            "layout": "horizontal",
            "spacing": "sm",
            "paddingAll": "12px",
            "contents": [wl_btn, scan_btn]
        }
    }
    return {"type": "flex", "altText": f"{s['id']} {s['name']} 三引擎診斷報告", "contents": bubble}
def scan_watchlist(stock_ids):
    """併發掃描多檔自選股並依訊號優先度排序"""
    if not stock_ids:
        return []
    priority = {"BREAKOUT": 0, "LEFT_BUY": 1, "REBOUND": 2, "WAIT": 3}
    results = []
    get_stock_name(stock_ids[0])
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_map = {
            executor.submit(analyze_single_stock_v6, sid, False, False): sid
            for sid in stock_ids
        }
        for fut in as_completed(future_map):
            try:
                res = fut.result()
                if res:
                    results.append(res)
            except Exception as e:
                print(f"掃描 {future_map[fut]} 失敗: {e}")
    results.sort(key=lambda x: (priority.get(x["mode"], 9), -x["pct"]))
    return results


def build_watchlist_scan_card(results, title_text="📋 自選股三引擎快篩總覽"):
    """組裝自選股清單掃描的 Flex Message 卡片（點擊任一檔可直接查詢詳細診斷）"""
    now_tw = (datetime.utcnow() + timedelta(hours=8)).strftime("%m/%d %H:%M")
    triggered = [r for r in results if r["mode"] != "WAIT"]

    mode_badge_color = {
        "BREAKOUT": "#B91C1C",
        "LEFT_BUY": "#B45309",
        "REBOUND": "#0F766E",
        "WAIT": "#64748B"
    }

    rows = []
    for r in results:
        pct_sign = "+" if r["pct"] >= 0 else ""
        pct_color = "#DC2626" if r["pct"] > 0 else ("#16A34A" if r["pct"] < 0 else "#475569")
        live_dot = "⚡" if r.get("is_live") else ""
        row_bg = "#FFFBEB" if r["mode"] != "WAIT" else "#FFFFFF"

        rows.append({
            "type": "box",
            "layout": "horizontal",
            "backgroundColor": row_bg,
            "paddingAll": "8px",
            "cornerRadius": "6px",
            "margin": "xs",
            "action": {
                "type": "message",
                "label": f"查詢 {r['id']}",
                "text": r["id"]
            },
            "contents": [
                {
                    "type": "box",
                    "layout": "vertical",
                    "flex": 4,
                    "contents": [
                        {"type": "text", "text": f"{r['id']} {r['name']}", "size": "sm", "weight": "bold", "color": "#0F172A"},
                        {"type": "text", "text": f"ST {r['st_val']:.1f} ｜ 量 {r['vol_ratio']:.1f}x", "size": "xxs", "color": "#64748B"}
                    ]
                },
                {
                    "type": "box",
                    "layout": "vertical",
                    "flex": 3,
                    "alignItems": "flex-end",
                    "contents": [
                        {"type": "text", "text": f"{live_dot}{r['close']:.2f}", "size": "sm", "weight": "bold", "color": "#0F172A"},
                        {"type": "text", "text": f"{pct_sign}{r['pct']:.2f}%", "size": "xs", "weight": "bold", "color": pct_color}
                    ]
                },
                {
                    "type": "box",
                    "layout": "vertical",
                    "flex": 3,
                    "justifyContent": "center",
                    "alignItems": "flex-end",
                    "contents": [
                        {"type": "text", "text": r["short_tag"], "size": "xs", "weight": "bold", "color": mode_badge_color.get(r["mode"], "#64748B")}
                    ]
                }
            ]
        })

    if not rows:
        rows.append({"type": "text", "text": "📭 自選股清單目前為空，請輸入「新增 2330」加入股票。", "size": "sm", "color": "#64748B", "wrap": True})

    bubble = {
        "type": "bubble",
        "size": "mega",
        "header": {
            "type": "box",
            "layout": "vertical",
            "backgroundColor": "#0F172A",
            "paddingAll": "16px",
            "contents": [
                {"type": "text", "text": f"⏱️ 更新時間：{now_tw}（點擊個股看詳細）", "color": "#93C5FD", "size": "xs", "weight": "bold"},
                {"type": "text", "text": title_text, "color": "#FFFFFF", "size": "xl", "weight": "bold", "margin": "xs"},
                {"type": "text", "text": f"共掃描 {len(results)} 檔 ｜ 觸發訊號：{len(triggered)} 檔", "color": "#FDE047" if triggered else "#CBD5E1", "size": "xs", "weight": "bold", "margin": "xs"}
            ]
        },
        "body": {
            "type": "box",
            "layout": "vertical",
            "paddingAll": "12px",
            "contents": rows
        },
        "footer": {
            "type": "box",
            "layout": "vertical",
            "paddingAll": "10px",
            "contents": [
                {"type": "text", "text": "💡 指令：新增 2330 ｜ 刪除 2330 ｜ 清單 ｜ 重設自選", "size": "xxs", "color": "#64748B", "align": "center", "wrap": True}
            ]
        }
    }
    return {"type": "flex", "altText": f"{title_text}（觸發 {len(triggered)} 檔）", "contents": bubble}
def format_watchlist_summary(wl):
    if not wl:
        return "📭 你的自選股清單目前是空的。\n輸入「新增 2330 2303」可加入股票，或輸入「重設自選」恢復預設清單。"
    sync_tag = "☁️雲端同步中" if (GH_TOKEN and GH_REPO) else "本機暫存"
    lines = [f"• {sid} {get_stock_name(sid)}" for sid in wl]
    return (
        f"📋 目前自選股清單（{sync_tag}，共 {len(wl)}/15 檔）：\n"
        + "\n".join(lines)
        + "\n\n💡 常用指令：\n"
        "• 輸入「掃描」：一鍵快篩所有自選股\n"
        "• 輸入「新增 2330 2603」：加入清單\n"
        "• 輸入「刪除 2330」：移出清單\n"
        "• 輸入「重設自選」：恢復預設清單"
    )


def send_line_reply(reply_token, user_id, messages):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"}
    sent = False
    if reply_token:
        r = requests.post(
            LINE_REPLY_URL,
            headers=headers,
            json={"replyToken": reply_token, "messages": messages},
            timeout=15
        )
        print("LINE Reply 結果：", r.status_code, r.text)
        if r.status_code == 200:
            sent = True
    if not sent and user_id:
        r2 = requests.post(
            LINE_PUSH_URL,
            headers=headers,
            json={"to": user_id, "messages": messages},
            timeout=15
        )
        print("LINE Push 備援結果：", r2.status_code, r2.text)


@app.route("/callback", methods=["POST"])
def callback():
    body = request.get_json(silent=True)
    if not body or "events" not in body:
        return "OK"

    for event in body["events"]:
        if event.get("type") == "message" and event.get("message", {}).get("type") == "text":
            user_text = event["message"]["text"].strip()
            user_id = event.get("source", {}).get("userId")
            key = user_id or "default"
            reply_token = event.get("replyToken")
            wl = get_user_watchlist(key)

            # 指令 A：查看目前自選股清單或指令說明
            if re.fullmatch(r"(清單|列表|自選清單|我的自選|list|help|\?|？|說明|指令)", user_text, re.IGNORECASE):
                msg = {"type": "text", "text": format_watchlist_summary(wl)}
                send_line_reply(reply_token, user_id, [msg])
                continue

            # 指令 B：重設自選股為預設值
            if re.fullmatch(r"(重設自選|重置自選|恢復預設|reset)", user_text, re.IGNORECASE):
                USER_WATCHLISTS[key] = list(BASE_WATCHLIST)
                save_watchlists(key)
                msg = {"type": "text", "text": "✅ 已將自選股恢復為預設清單：\n" + format_watchlist_summary(USER_WATCHLISTS[key])}
                send_line_reply(reply_token, user_id, [msg])
                continue

            # 指令 C：清空自選股
            if re.fullmatch(r"(清空自選|清除自選|clear)", user_text, re.IGNORECASE):
                USER_WATCHLISTS[key] = []
                save_watchlists(key)
                msg = {"type": "text", "text": "🗑️ 已清空你的自選股清單。\n隨時可輸入「新增 2330」重新加入。"}
                send_line_reply(reply_token, user_id, [msg])
                continue
            # 指令 D：新增自選股
            add_match = re.match(r"^(?:新增|加入|add|\+)\s*(.+)$", user_text, re.IGNORECASE)
            if add_match:
                codes = list(dict.fromkeys(re.findall(r"\b(\d{4})\b", add_match.group(1))))
                if not codes:
                    msg = {"type": "text", "text": "⚠️ 請輸入正確的 4 碼股票代號，例如：新增 2330 2603"}
                else:
                    added, existed, skipped = [], [], []
                    for sid in codes:
                        if sid in wl:
                            existed.append(f"{sid} {get_stock_name(sid)}")
                        elif len(wl) >= 15:
                            skipped.append(sid)
                        else:
                            wl.append(sid)
                            added.append(f"{sid} {get_stock_name(sid)}")
                    save_watchlists(key)
                    parts = []
                    if added:
                        parts.append("✅ 已加入自選股：\n" + "\n".join(f"• {x}" for x in added))
                    if existed:
                        parts.append("ℹ️ 已在清單中：\n" + "\n".join(f"• {x}" for x in existed))
                    if skipped:
                        parts.append("⚠️ 自選股上限為 15 檔，未加入：" + ", ".join(skipped))
                    parts.append(f"\n📊 目前共 {len(wl)}/15 檔（輸入「掃描」立即快篩）")
                    msg = {"type": "text", "text": "\n".join(parts)}
                send_line_reply(reply_token, user_id, [msg])
                continue

            # 指令 E：刪除自選股
            del_match = re.match(r"^(?:刪除|移除|移出|delete|del|remove|-)\s*(.+)$", user_text, re.IGNORECASE)
            if del_match:
                codes = list(dict.fromkeys(re.findall(r"\b(\d{4})\b", del_match.group(1))))
                if not codes:
                    msg = {"type": "text", "text": "⚠️ 請輸入要刪除的 4 碼股票代號，例如：刪除 2330"}
                else:
                    removed, not_found = [], []
                    for sid in codes:
                        if sid in wl:
                            wl.remove(sid)
                            removed.append(f"{sid} {get_stock_name(sid)}")
                        else:
                            not_found.append(sid)
                    save_watchlists(key)
                    parts = []
                    if removed:
                        parts.append("🗑️ 已移出自選股：\n" + "\n".join(f"• {x}" for x in removed))
                    if not_found:
                        parts.append("ℹ️ 不在清單中：" + ", ".join(not_found))
                    parts.append(f"\n📊 目前剩餘 {len(wl)}/15 檔（輸入「清單」查看全部）")
                    msg = {"type": "text", "text": "\n".join(parts)}
                send_line_reply(reply_token, user_id, [msg])
                continue

            # 指令 F：掃描個人自選股清單
            if re.fullmatch(r"(掃描|自選|自選股|快篩|watchlist|scan)", user_text, re.IGNORECASE):
                print(f"執行自選股掃描 ({user_id})：{wl}")
                results = scan_watchlist(wl)
                msg = build_watchlist_scan_card(results, f"📋 我的自選股掃描 ({len(wl)} 檔)")
                send_line_reply(reply_token, user_id, [msg])
                continue

            # 指令 G：單檔詳細診斷 或 臨時多檔快篩
            stock_ids = list(dict.fromkeys(re.findall(r"\b(\d{4})\b", user_text)))
            if len(stock_ids) >= 2:
                target_ids = stock_ids[:15]
                print(f"執行臨時多檔掃描：{target_ids}")
                results = scan_watchlist(target_ids)
                msg = build_watchlist_scan_card(results, f"🔎 臨時清單掃描 ({len(target_ids)} 檔)")
                send_line_reply(reply_token, user_id, [msg])
            elif len(stock_ids) == 1:
                stock_id = stock_ids[0]
                print(f"收到單檔查詢：{stock_id}，來自：{user_id}")
                try:
                    res = analyze_single_stock_v6(stock_id, include_backtest=True, include_inst=True)
                    if res:
                        msg = build_stock_reply_card(res, in_watchlist=(stock_id in wl))
                    else:
                        msg = {"type": "text", "text": f"❌ 找不到代號 {stock_id} 或上市櫃資料不足 125 個交易日。"}
                except Exception as e:
                    print("分析錯誤：", e)
                    msg = {"type": "text", "text": f"⚠️ 分析 {stock_id} 時發生錯誤：{e}"}
                send_line_reply(reply_token, user_id, [msg])

    return "OK"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
