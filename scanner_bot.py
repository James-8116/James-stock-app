import os
import time
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta, timezone

LINE_TOKEN = "".join(str(os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")).split())
LINE_USER_ID = "".join(str(os.environ.get("LINE_USER_ID", "")).split())
FINMIND_TOKEN = "".join(str(os.environ.get("FINMIND_TOKEN", "")).split())
FINMIND_URL = "https://finmindtrade.com"
TW_TZ = timezone(timedelta(hours=8))

TECH_INDUSTRIES = {
    "半導體業", "電腦及週邊設備業", "電子零組件業", "光電業",
    "通信網路業", "電子通路業", "資訊服務業", "其他電子業"
}
TECH_CODES_TWSE = {"24", "25", "26", "27", "28", "29", "30", "31"}
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + (avg_gain / avg_loss)))


def calculate_atr(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def detect_instant_patterns(df):
    if len(df) < 15:
        return [], 0
    o = float(df["Open"].iloc[-1])
    h = float(df["High"].iloc[-1])
    l = float(df["Low"].iloc[-1])
    c = float(df["Close"].iloc[-1])

    o_prev = float(df["Open"].iloc[-2])
    c_prev = float(df["Close"].iloc[-2])
    l_prev = float(df["Low"].iloc[-2])
    l_prev5 = float(df["Low"].iloc[-6:-1].min())

    body = abs(c - o)
    lower_shadow = min(c, o) - l
    upper_shadow = h - max(c, o)
    pct_chg = (c - c_prev) / c_prev * 100 if c_prev > 0 else 0.0

    close_s = df["Close"]
    ma240_val = float(close_s.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    has_ma240 = ma240_val is not None and not pd.isna(ma240_val)

    below_ma240_stabilize = has_ma240 and (l < ma240_val * 0.985) and (c > o) and (l >= l_prev * 0.995)
    reclaim_ma240 = has_ma240 and (float(df["Low"].iloc[-3:].min()) < ma240_val) and (c > ma240_val * 1.005) and (c > o)

    base_breakout = False
    deep_bottom_stabilize = below_ma240_stabilize

    if len(df) >= 60:
        ma20 = float(close_s.rolling(20).mean().iloc[-1])
        ma60 = float(close_s.rolling(60).mean().iloc[-1])
        rsi_val = float(calculate_rsi(close_s, 14).iloc[-1])
        ma20_bias = (c - ma20) / ma20 if ma20 > 0 else 0.0

        was_below_ma60_5d = float(close_s.iloc[-6:-1].min()) < ma60
        is_strong_surge = ((c > o) and (pct_chg >= 3.0)) or (pct_chg >= 4.0)
        base_breakout = was_below_ma60_5d and (c > ma20) and (c > ma60) and is_strong_surge and (rsi_val <= 76.0)

        if not has_ma240 and (c < ma60 * 0.84) and (rsi_val <= 34.0 or ma20_bias <= -0.09) and (c > c_prev) and (l >= l_prev * 0.985):
            deep_bottom_stabilize = True

    tags = []
    bonus = 0

    is_hammer = (lower_shadow >= max(body, c * 0.003) * 1.5) and (upper_shadow <= lower_shadow * 0.4)
    is_spring = (l < l_prev5) and (c > l_prev5) and (c >= o or is_hammer)
    if is_spring:
        tags.append("破底翻")
        bonus += 35
    elif is_hammer:
        tags.append("鎚子止跌")
        bonus += 25

    is_engulfing = (c_prev < o_prev) and (c > o) and (o <= c_prev * 1.003) and (c >= o_prev)
    if is_engulfing:
        tags.append("多頭吞噬")
        bonus += 35

    o_prev2 = float(df["Open"].iloc[-3])
    c_prev2 = float(df["Close"].iloc[-3])
    prev2_body = o_prev2 - c_prev2
    prev1_body = abs(c_prev - o_prev)
    is_morning_star = (
        (prev2_body > c_prev2 * 0.015)
        and (prev1_body <= prev2_body * 0.45)
        and (c > o)
        and (c >= (o_prev2 + c_prev2) / 2.0)
    )
    if is_morning_star and not is_engulfing:
        tags.append("晨星反轉")
        bonus += 35

    if base_breakout:
        tags.append("築底突破")
        bonus += 40

    prev_black_body = o_prev - c_prev
    is_piercing = (c_prev < o_prev) and (c > o) and (c >= c_prev + prev_black_body * 0.5) and (pct_chg >= 2.5)
    is_strong_rebound_k = ((c > o) and (pct_chg >= 3.5) and (upper_shadow <= body * 0.35)) or reclaim_ma240
    if (is_piercing or is_strong_rebound_k) and not is_engulfing and not is_morning_star and not base_breakout:
        tags.append("長紅反攻")
        bonus += 30

    if not tags and deep_bottom_stabilize:
        tags.append("底部止跌")
        bonus += 30

    sub12 = df.iloc[-13:-1]
    if len(sub12) >= 10:
        first_half_low = float(sub12["Low"].iloc[:6].min())
        second_half_low = float(sub12["Low"].iloc[6:].min())
        high_max = float(sub12["High"].max())
        high_min_peak = float(sub12["High"].rolling(4).max().dropna().min())
        flat_top = (high_max - high_min_peak) / high_max <= 0.025 if high_max > 0 else False
        rising_lows = second_half_low > first_half_low * 1.012
        if flat_top and rising_lows and c >= high_max * 0.995:
            tags.append("上升三角")
            bonus += 30

    return tags, bonus
def get_tw_stock_list(tech_only=True):
    stock_map = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r_twse = requests.get("https://twse.com.tw", headers=headers, timeout=15)
        if r_twse.status_code == 200:
            for item in r_twse.json():
                code = str(item.get("公司代號", "")).strip()
                name = str(item.get("公司簡稱", "")).strip()
                ind = str(item.get("產業別", "")).strip()
                if len(code) == 4 and code.isdigit():
                    if tech_only and ind not in TECH_CODES_TWSE and ind not in TECH_INDUSTRIES:
                        continue
                    stock_map[f"{code}.TW"] = {"id": code, "name": name}
    except Exception:
        pass

    try:
        r_tpex = requests.get("https://tpex.org.tw", headers=headers, timeout=15)
        if r_tpex.status_code == 200:
            for item in r_tpex.json():
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                name = str(item.get("CompanyAbbreviation", "")).strip()
                ind = str(item.get("SecuritiesIndustryCode", "")).strip()
                if len(code) == 4 and code.isdigit():
                    if tech_only and ind not in TECH_CODES_TWSE and ind not in TECH_INDUSTRIES:
                        continue
                    stock_map[f"{code}.TWO"] = {"id": code, "name": name}
    except Exception:
        pass

    try:
        import twstock
        for c_id, c_info in twstock.codes.items():
            if len(c_id) == 4 and c_id.isdigit() and c_info.type in ("股票", "ETF"):
                if f"{c_id}.TW" not in stock_map and f"{c_id}.TWO" not in stock_map:
                    if tech_only and c_info.group not in TECH_INDUSTRIES:
                        continue
                    suffix = ".TW" if c_info.market == "上市" else ".TWO"
                    stock_map[f"{c_id}{suffix}"] = {"id": c_id, "name": c_info.name}
    except Exception:
        pass

    return stock_map


def check_inst_buy_5d(stock_id):
    if not FINMIND_TOKEN:
        return 0
    start = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")
    params = {"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": stock_id, "start_date": start, "token": FINMIND_TOKEN}
    try:
        res = requests.get(FINMIND_URL, params=params, timeout=8).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            recent = sorted(df["date"].unique())[-5:]
            return int(round(df[df["date"].isin(recent)]["net"].sum() / 1000))
    except Exception:
        pass
    return 0


def send_line_push(text):
    if not LINE_TOKEN or not LINE_USER_ID:
        print("未設定 LINE_CHANNEL_ACCESS_TOKEN 或 LINE_USER_ID，略過推播。")
        return
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"}
    payload = {"to": LINE_USER_ID, "messages": [{"type": "text", "text": text[:4900]}]}
    r = requests.post("https://line.me", headers=headers, json=payload, timeout=15)
    print(f"LINE Push 狀態碼: {r.status_code}")
def run_daily_scan():
    now_tw = datetime.now(TW_TZ).strftime("%Y/%m/%d %H:%M")

    twii_df = yf.download("^TWII", period="6mo", progress=False, auto_adjust=True)
    if isinstance(twii_df.columns, pd.MultiIndex):
        twii_df.columns = twii_df.columns.get_level_values(0)
    twii_c = float(twii_df["Close"].iloc[-1])
    twii_prev = float(twii_df["Close"].iloc[-2])
    twii_ma60 = float(twii_df["Close"].rolling(60).mean().iloc[-1])
    twii_pct = (twii_c - twii_prev) / twii_prev * 100
    is_bear = twii_c < twii_ma60

    tech_map = get_tw_stock_list(tech_only=True)
    tickers = list(tech_map.keys())
    all_dfs = {}
    for i in range(0, len(tickers), 200):
        batch = tickers[i:i + 200]
        try:
            data = yf.download(batch, period="14mo", group_by="ticker", progress=False, threads=True, auto_adjust=True)
            for t in batch:
                if t in data.columns.get_level_values(0):
                    df = data[t].dropna(subset=["Close", "Volume"])
                    if len(df) >= 125:
                        all_dfs[t] = df
        except Exception:
            pass
        time.sleep(0.2)

    breakouts, rebounds, left_buys = [], [], []

    for t, df in all_dfs.items():
        if t not in tech_map:
            continue
        close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
        vol_ma5 = float((vol / 1000).rolling(5).mean().iloc[-1])
        curr_v = float(vol.iloc[-1]) / 1000
        curr_c = float(close.iloc[-1])
        if vol_ma5 < 1000 or curr_c < 20:
            continue

        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60_s = close.rolling(60).mean()
        ma60, ma60_20d_ago = float(ma60_s.iloc[-1]), float(ma60_s.iloc[-21])
        ma120 = float(close.rolling(120).mean().iloc[-1])
        ma240 = float(close.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
        rsi_s = calculate_rsi(close, 14)
        rsi, prev_rsi = float(rsi_s.iloc[-1]), float(rsi_s.iloc[-2])
        curr_atr = float(calculate_atr(df, 14).iloc[-1])
        if pd.isna(curr_atr) or ma60_20d_ago <= 0 or ma60 <= 0 or ma20 <= 0:
            continue

        c_prev = float(close.iloc[-2])
        l_prev = float(low.iloc[-2])
        curr_o, curr_h, curr_l = float(open_p.iloc[-1]), float(high.iloc[-1]), float(low.iloc[-1])
        pct_chg = (curr_c - c_prev) / c_prev * 100
        vol_ratio = curr_v / vol_ma5 if vol_ma5 > 0 else 1.0
        ma60_bias = (curr_c - ma60) / ma60
        ma20_bias = (curr_c - ma20) / ma20
        info = tech_map[t]
        pat_tags, pat_bonus = detect_instant_patterns(df)
        pat_str = f" [{' '.join(pat_tags)}]" if pat_tags else ""

        prev_20d_high = float(close.iloc[-21:-1].max())
        box_h, box_l = float(high.iloc[-6:-1].max()), float(low.iloc[-6:-1].min())
        box_range = (box_h - box_l) / box_l if box_l > 0 else 1.0
        if (
            (curr_c > ma20 > ma60 > ma120)
            and ((ma60 - ma60_20d_ago) / ma60_20d_ago >= 0.025)
            and (ma60_bias <= 0.20)
            and (box_range <= 0.085)
            and (curr_c > prev_20d_high)
            and (curr_c > curr_o)
            and ((curr_h - curr_c) <= (curr_c - curr_o) * 0.35)
            and (2.0 <= pct_chg <= 8.0)
            and (vol_ratio >= 1.25)
            and (55 <= rsi <= 73)
        ):
            init_stop = max(curr_l * 0.99, curr_c - 1.8 * curr_atr, curr_c * 0.945)
            breakouts.append((pat_bonus + vol_ratio * 10, info["id"], f"• {info['id']} {info['name']}{pat_str} 現價{curr_c:.1f} ({pct_chg:+.1f}%) | 守{init_stop:.1f}"))

        h60, l60 = float(high.iloc[-60:].max()), float(low.iloc[-60:].min())
        swing = h60 - l60
        if swing > 0 and (ma60 > ma60_20d_ago):
            fib500, fib618, fib786 = h60 - swing * 0.500, h60 - swing * 0.618, h60 - swing * 0.786
            hit_fib = fib618 if (abs(curr_c - fib618)/fib618 <= 0.025 or abs(curr_l - fib618)/fib618 <= 0.025) else (
                      fib500 if (abs(curr_c - fib500)/fib500 <= 0.025 or abs(curr_l - fib500)/fib500 <= 0.025) else None)
            if hit_fib and (rsi <= 44) and (rsi >= prev_rsi - 1.0 or (min(curr_c, curr_o) - curr_l) > abs(curr_c - curr_o) * 0.7):
                is_conf = abs(hit_fib - ma60) / ma60 <= 0.025
                dual_stop = max(fib786, curr_c * 0.945)
                tag = "🔥共振" if is_conf else "📐低接"
                rebounds.append((pat_bonus + (100 if is_conf else 0) + (50 - rsi), info["id"], f"• {info['id']} {info['name']} ({tag}){pat_str} 現價{curr_c:.1f} | 守{dual_stop:.1f}"))

        if swing > 0:
            fib786 = h60 - swing * 0.786
            near_ma120 = abs(curr_c - ma120) / ma120 <= 0.035 or abs(curr_l - ma120) / ma120 <= 0.035
            near_ma240 = (ma240 is not None and not pd.isna(ma240)) and (abs(curr_c - ma240) / ma240 <= 0.035 or abs(curr_l - ma240) / ma240 <= 0.035)
            near_fib786 = abs(curr_c - fib786) / fib786 <= 0.030 or abs(curr_l - fib786) / fib786 <= 0.030
            if (near_ma120 or near_ma240 or near_fib786) and ((rsi <= 30.0) or (ma20_bias <= -0.10)):
                sup = "年線" if near_ma240 else ("半年線" if near_ma120 else "Fib0.786")
                left_buys.append((pat_bonus * 2 + abs(ma20_bias) * 100, info["id"], f"• {info['id']} {info['name']} ({sup}){pat_str} 現價{curr_c:.1f} | 守{curr_c*0.955:.1f}"))
    def filter_top(lst):
        lst.sort(key=lambda x: x, reverse=True)
        out = []
        for _, cid, line in lst[:8]:
            if is_bear and FINMIND_TOKEN and check_inst_buy_5d(cid) <= 0:
                continue
            out.append(line)
            if len(out) >= 3:
                break
        return out

    b_lines = filter_top(breakouts)
    r_lines = filter_top(rebounds)
    l_lines = filter_top(left_buys)

    if not b_lines and not r_lines and not l_lines:
        print("今日三引擎皆無符合嚴格訊號之標的，不發送 LINE 推播。")
        return

    env_str = f"🚨空頭防守(季線{twii_ma60:,.0f}下，持股<30%)" if is_bear else f"🟢多頭順風(季線{twii_ma60:,.0f}上)"
    msg = [
        f"📊 台股 AI 三引擎盤後訊號 ({now_tw})",
        f"加權指數：{twii_c:,.0f} ({twii_pct:+.2f}%)",
        f"環境判讀：{env_str}",
    ]

    if l_lines:
        msg.extend(["", "🧲【引擎C：左側超跌低接】", "\n".join(l_lines)])
    if r_lines:
        msg.extend(["", "📉【引擎B：黃金分割共振】", "\n".join(r_lines)])
    if b_lines:
        msg.extend(["", "🚀【引擎A：V6強勢突破】", "\n".join(b_lines)])

    send_line_push("\n".join(msg))


if __name__ == "__main__":
    run_daily_scan()
