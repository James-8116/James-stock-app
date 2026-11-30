import os
import time
import requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta, timezone

FINMIND_TOKEN = "".join(str(os.environ.get("FINMIND_TOKEN", "")).split())
LINE_CHANNEL_ACCESS_TOKEN = "".join(str(
    os.environ.get("LINE_CHANNEL_ACCESS_TOKEN")
    or os.environ.get("LINE_TOKEN")
    or os.environ.get("LINE_ACCESS_TOKEN")
    or ""
).split())
LINE_USER_ID = "".join(str(
    os.environ.get("LINE_USER_ID")
    or os.environ.get("USER_ID")
    or ""
).split())
STREAMLIT_APP_URL = os.environ.get("STREAMLIT_APP_URL", "https://streamlit.app")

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
        tags.append("🔨破底翻")
        bonus += 35
    elif is_hammer:
        tags.append("🔨鎚子止跌")
        bonus += 25

    is_engulfing = (c_prev < o_prev) and (c > o) and (o <= c_prev * 1.003) and (c >= o_prev)
    if is_engulfing:
        tags.append("🔥多頭吞噬")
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
        tags.append("🌟晨星反轉")
        bonus += 35

    if base_breakout:
        tags.append("🚀築底突破")
        bonus += 40

    prev_black_body = o_prev - c_prev
    is_piercing = (c_prev < o_prev) and (c > o) and (c >= c_prev + prev_black_body * 0.5) and (pct_chg >= 2.5)
    is_strong_rebound_k = ((c > o) and (pct_chg >= 3.5) and (upper_shadow <= body * 0.35)) or reclaim_ma240
    if (is_piercing or is_strong_rebound_k) and not is_engulfing and not is_morning_star and not base_breakout:
        tags.append("⚡長紅反攻")
        bonus += 30

    if not tags and deep_bottom_stabilize:
        tags.append("🧲底部止跌")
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
            tags.append("📐上升三角")
            bonus += 30

    return tags, bonus


def detect_sell_signals(df):
    if len(df) < 60:
        return []
    o = float(df["Open"].iloc[-1])
    h = float(df["High"].iloc[-1])
    c = float(df["Close"].iloc[-1])

    o_prev = float(df["Open"].iloc[-2])
    c_prev = float(df["Close"].iloc[-2])
    o_prev2 = float(df["Open"].iloc[-3])
    c_prev2 = float(df["Close"].iloc[-3])

    ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
    ma20_prev = float(df["Close"].rolling(20).mean().iloc[-2])
    ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
    rsi_sell = float(calculate_rsi(df["Close"], 14).iloc[-1])
    h20 = float(df["High"].iloc[-20:].max())
    near_20d_high = (h >= h20 * 0.995) and (rsi_sell >= 58.0)

    body = abs(c - o)
    upper_shadow = h - max(c, o)
    pct_chg = (c - c_prev) / c_prev * 100 if c_prev > 0 else 0.0

    sell_tags = []

    prev2_red_body = c_prev2 - o_prev2
    prev1_body = abs(c_prev - o_prev)
    is_evening_star = (
        near_20d_high
        and (prev2_red_body > c_prev2 * 0.012)
        and (prev1_body <= prev2_red_body * 0.5)
        and (c < o)
        and (c <= (o_prev2 + c_prev2) / 2.0)
    )
    if is_evening_star:
        sell_tags.append("⚠️高檔夜星")

    is_bear_engulfing = (
        near_20d_high
        and (c_prev > o_prev)
        and (c < o)
        and (o >= c_prev * 0.997)
        and (c <= o_prev)
    )
    if is_bear_engulfing and not is_evening_star:
        sell_tags.append("⚠️空頭吞噬")

    is_shooting_star = (
        near_20d_high
        and (
            (upper_shadow >= max(body, c * 0.003) * 1.2)
            or (h >= h20 and c < o)
        )
    )
    if is_shooting_star and not sell_tags:
        sell_tags.append("⚠️高檔避雷針")

    if (c_prev >= ma20_prev) and (c_prev >= ma60 * 0.98) and (c < ma20) and (c < o) and (pct_chg <= -2.0):
        sell_tags.append("⚠️破月線轉弱")

    return sell_tags
def get_twii_status(lookback_days=60):
    try:
        df = yf.download("^TWII", period="18mo", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty or len(df) < 60:
            return None
        close = df["Close"]
        curr_c, prev_c = float(close.iloc[-1]), float(close.iloc[-2])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        sub = df.iloc[-lookback_days:]
        h_val, l_val = float(sub["High"].max()), float(sub["Low"].min())
        swing = h_val - l_val
        return {
            "close": curr_c,
            "diff": curr_c - prev_c,
            "pct": ((curr_c - prev_c) / prev_c) * 100,
            "ma60": ma60,
            "fib500": h_val - swing * 0.500,
            "fib618": h_val - swing * 0.618,
            "date": df.index[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        print(f"TWII Error: {e}")
        return None


def get_tw_stock_list(token, tech_only=True):
    stock_map = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r_twse = requests.get("https://twse.com.tw", headers=headers, timeout=10)
        if r_twse.status_code == 200:
            for item in r_twse.json():
                code = str(item.get("公司代號", "")).strip()
                name = str(item.get("公司簡稱", "")).strip()
                ind = str(item.get("產業別", "")).strip()
                if len(code) == 4 and code.isdigit():
                    if tech_only and ind not in TECH_CODES_TWSE and ind not in TECH_INDUSTRIES:
                        continue
                    stock_map[f"{code}.TW"] = {"id": code, "name": name}
    except Exception as e:
        print(f"TWSE OpenAPI Error: {e}")

    try:
        r_tpex = requests.get("https://tpex.org.tw", headers=headers, timeout=10)
        if r_tpex.status_code == 200:
            for item in r_tpex.json():
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                name = str(item.get("CompanyAbbreviation", "")).strip()
                ind = str(item.get("SecuritiesIndustryCode", "")).strip()
                if len(code) == 4 and code.isdigit():
                    if tech_only and ind not in TECH_CODES_TWSE and ind not in TECH_INDUSTRIES:
                        continue
                    stock_map[f"{code}.TWO"] = {"id": code, "name": name}
    except Exception as e:
        print(f"TPEx OpenAPI Error: {e}")

    if stock_map:
        return stock_map

    if token:
        try:
            res = requests.get(FINMIND_URL, params={"dataset": "TaiwanStockInfo", "token": token}, timeout=12).json()
            if res.get("msg") == "success":
                df = pd.DataFrame(res["data"])
                latest_date = pd.to_datetime(df["date"]).max()
                cutoff = (latest_date - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
                cond = (
                    df["type"].isin(["twse", "tpex"])
                    & (df["stock_id"].str.len() == 4)
                    & (df["stock_id"].str.isdigit())
                    & (df["date"] >= cutoff)
                )
                if tech_only and "industry_category" in df.columns:
                    cond = cond & (df["industry_category"].isin(TECH_INDUSTRIES))
                df = df[cond].drop_duplicates(subset=["stock_id"], keep="last")
                for _, r in df.iterrows():
                    suffix = ".TW" if r["type"] == "twse" else ".TWO"
                    stock_map[r["stock_id"] + suffix] = {"id": r["stock_id"], "name": r["stock_name"]}
                if stock_map:
                    return stock_map
        except Exception as e:
            print(f"FinMind List Error: {e}")

    # 終極離線保底：內建 twstock 全市場資料庫（0 延遲、永不斷線）
    try:
        import twstock
        for c_id, c_info in twstock.codes.items():
            if len(c_id) == 4 and c_id.isdigit() and c_info.type == "股票":
                ind = str(c_info.group or "").strip()
                if tech_only and ind not in TECH_INDUSTRIES:
                    continue
                suffix = ".TW" if c_info.market == "上市" else ".TWO"
                stock_map[f"{c_id}{suffix}"] = {"id": c_id, "name": c_info.name}
    except Exception as e:
        print(f"twstock fallback error: {e}")

    return stock_map


def download_market_data(tickers):
    all_dfs = {}
    batch_size = 200
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        try:
            data = yf.download(batch, period="14mo", group_by="ticker", progress=False, threads=True, auto_adjust=True)
            for t in batch:
                if t in data.columns.get_level_values(0):
                    df = data[t].dropna(subset=["Close", "Volume"])
                    if len(df) >= 125:
                        all_dfs[t] = df
        except Exception as e:
            print(f"Batch download error: {e}")
        time.sleep(0.2)
    return all_dfs


def check_inst_buy_5d(stock_id, token):
    if not token:
        return 0
    start = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")
    params = {"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": stock_id, "start_date": start, "token": token}
    try:
        res = requests.get(FINMIND_URL, params=params, timeout=10).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            recent = sorted(df["date"].unique())[-5:]
            return int(round(df[df["date"].isin(recent)]["net"].sum() / 1000))
    except Exception:
        pass
    return 0
def build_engine_box(title, accent_color, items):
    rows = [
        {
            "type": "text",
            "text": title,
            "weight": "bold",
            "size": "sm",
            "color": accent_color,
            "wrap": True,
        }
    ]
    for item in items:
        inst_str = f"法人{item['net']:+,}張" if FINMIND_TOKEN else ""
        pat_str = f"【{item['pat']}】" if item.get("pat") else ""
        rows.append({
            "type": "box",
            "layout": "vertical",
            "margin": "md",
            "paddingAll": "8px",
            "backgroundColor": "#F8FAFC",
            "cornerRadius": "6px",
            "contents": [
                {
                    "type": "box",
                    "layout": "horizontal",
                    "contents": [
                        {"type": "text", "text": f"{item['id']} {item['name']} {pat_str}".strip(), "weight": "bold", "size": "sm", "color": "#0F172A", "flex": 6, "wrap": True},
                        {"type": "text", "text": item["price_str"], "size": "xs", "color": "#DC2626" if "+" in item["price_str"] else "#16A34A", "align": "end", "flex": 4},
                    ],
                },
                {
                    "type": "text",
                    "text": f"買點: {item['buy']} ｜ 抱波段: {item['sell']}",
                    "size": "xs",
                    "color": "#334155",
                    "margin": "xs",
                    "wrap": True,
                },
                {
                    "type": "text",
                    "text": f"防守: {item['stop']} ｜ {item['note']} {inst_str}".strip(),
                    "size": "xs",
                    "color": "#64748B",
                    "margin": "xs",
                    "wrap": True,
                },
            ],
        })
    return {
        "type": "box",
        "layout": "vertical",
        "margin": "md",
        "contents": rows,
    }


def send_line_flex_message(twii, is_bear, breakouts, rebounds, left_buys):
    if not LINE_CHANNEL_ACCESS_TOKEN or not LINE_USER_ID:
        print("Missing LINE credentials! Check LINE_CHANNEL_ACCESS_TOKEN and LINE_USER_ID.")
        return

    if not breakouts and not rebounds and not left_buys:
        print("今日三引擎皆無符合嚴格訊號之標的，不發送 LINE 推播。")
        return

    now_tw = datetime.now(TW_TZ).strftime("%Y/%m/%d %H:%M")
    status_badge = "🚨 空頭防守 (季線下，收緊RSI≤28)" if is_bear else "🟢 多頭順風 (季線上，抱波段守5日線)"
    header_bg = "#991B1B" if is_bear else "#1E3A8A"

    twii_text = f"加權 {twii['close']:,.0f} ({twii['pct']:+.2f}%) ｜ 季線 {twii['ma60']:,.0f}" if twii else "大盤報價讀取中"

    body_contents = [
        {
            "type": "text",
            "text": twii_text,
            "size": "xs",
            "weight": "bold",
            "color": "#334155",
            "wrap": True,
        },
        {
            "type": "text",
            "text": f"環境狀態：{status_badge}",
            "size": "xs",
            "color": "#B91C1C" if is_bear else "#15803D",
            "margin": "xs",
            "wrap": True,
        },
    ]

    ordered_sections = (
        [
            ("🧲 引擎C：左側超跌低接 (空頭優先)", "#D97706", left_buys),
            ("📉 引擎B：黃金分割＋季線共振", "#16A34A", rebounds),
            ("🚀 引擎A：V6 強勢突破", "#2563EB", breakouts),
        ]
        if is_bear
        else [
            ("🚀 引擎A：V6 強勢突破", "#2563EB", breakouts),
            ("📉 引擎B：黃金分割＋季線共振", "#16A34A", rebounds),
            ("🧲 引擎C：左側超跌低接", "#D97706", left_buys),
        ]
    )

    for title, color, items in ordered_sections:
        if items:
            body_contents.append({"type": "separator", "margin": "md"})
            body_contents.append(build_engine_box(f"{title} ({len(items)}檔)", color, items))

    flex_payload = {
        "to": LINE_USER_ID,
        "messages": [
            {
                "type": "flex",
                "altText": f"📊 台股 AI 三引擎盤後訊號 ({now_tw})",
                "contents": {
                    "type": "bubble",
                    "size": "mega",
                    "header": {
                        "type": "box",
                        "layout": "vertical",
                        "backgroundColor": header_bg,
                        "paddingAll": "14px",
                        "contents": [
                            {"type": "text", "text": "📊 台股 AI 三引擎選股訊號", "weight": "bold", "size": "md", "color": "#FFFFFF"},
                            {"type": "text", "text": f"推播時間：{now_tw} (同步回測抱波段策略)", "size": "xs", "color": "#E2E8F0", "margin": "xs"},
                        ],
                    },
                    "body": {
                        "type": "box",
                        "layout": "vertical",
                        "contents": body_contents,
                    },
                    "footer": {
                        "type": "box",
                        "layout": "vertical",
                        "contents": [
                            {
                                "type": "button",
                                "style": "primary",
                                "color": "#2563EB",
                                "height": "sm",
                                "action": {
                                    "type": "uri",
                                    "label": "📈 開啟互動 K 線與賣點看板",
                                    "uri": STREAMLIT_APP_URL,
                                },
                            }
                        ],
                    },
                },
            }
        ],
    }

    resp = requests.post(
        "https://line.me",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"},
        json=flex_payload,
        timeout=15,
    )
    print("LINE Push Status:", resp.status_code, resp.text)
def main():
    twii = get_twii_status(60)
    is_bear = bool(twii and twii["close"] < twii["ma60"])

    tech_stock_map = get_tw_stock_list(FINMIND_TOKEN, tech_only=True)
    if not tech_stock_map:
        print("Failed to load stock list.")
        return

    market_data = download_market_data(list(tech_stock_map.keys()))
    breakouts, rebounds, left_buys = [], [], []

    for t, df in market_data.items():
        if t not in tech_stock_map:
            continue
        close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
        vol_ma5 = float((vol / 1000).rolling(5).mean().iloc[-1])
        curr_v = float(vol.iloc[-1]) / 1000
        curr_c = float(close.iloc[-1])
        if vol_ma5 < 1000 or curr_c < 20:
            continue

        if detect_sell_signals(df):
            continue

        ma5 = float(close.rolling(5).mean().iloc[-1])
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
        info = tech_stock_map[t]

        pat_tags, pat_bonus = detect_instant_patterns(df)
        pat_str = " ".join(pat_tags)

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
            trail_ref = max(ma5, curr_c - 2.0 * curr_atr)
            breakouts.append({
                "id": info["id"], "name": info["name"], "pat": pat_str,
                "price_str": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                "buy": f"{curr_c*0.995:.1f}~{curr_c*1.01:.1f}",
                "sell": f"守5日({trail_ref:.1f})/+10%({curr_c*1.10:.1f})",
                "stop": f"{init_stop:.1f}",
                "note": f"量比{vol_ratio:.1f}x",
                "sort_key": pat_bonus + vol_ratio * 10,
            })

        h60, l60 = float(high.iloc[-60:].max()), float(low.iloc[-60:].min())
        swing = h60 - l60
        if swing > 0 and (ma60 > ma60_20d_ago):
            fib500, fib618, fib786 = h60 - swing * 0.500, h60 - swing * 0.618, h60 - swing * 0.786
            hit_fib = fib618 if (abs(curr_c - fib618)/fib618 <= 0.025 or abs(curr_l - fib618)/fib618 <= 0.025) else (
                      fib500 if (abs(curr_c - fib500)/fib500 <= 0.025 or abs(curr_l - fib500)/fib500 <= 0.025) else None)
            if hit_fib and (rsi <= 44) and (rsi >= prev_rsi - 1.0 or (min(curr_c, curr_o) - curr_l) > abs(curr_c - curr_o) * 0.7):
                is_conf = abs(hit_fib - ma60) / ma60 <= 0.025
                dual_stop = max(fib786, curr_c * 0.945)
                rebounds.append({
                    "id": info["id"], "name": info["name"], "pat": pat_str,
                    "price_str": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                    "buy": f"{hit_fib*0.99:.1f}~{hit_fib*1.005:.1f}",
                    "sell": f"過月({ma20:.1f})守5日/前高({h60:.1f})",
                    "stop": f"{dual_stop:.1f}",
                    "note": "🔥季線共振" if is_conf else "📐Fib回測",
                    "sort_key": pat_bonus + (100 if is_conf else 0) + (50 - rsi),
                })

        if swing > 0:
            fib786 = h60 - swing * 0.786
            near_ma120 = abs(curr_c - ma120) / ma120 <= 0.035 or abs(curr_l - ma120) / ma120 <= 0.035
            near_ma240 = (ma240 is not None and not pd.isna(ma240)) and (abs(curr_c - ma240) / ma240 <= 0.035 or abs(curr_l - ma240) / ma240 <= 0.035)
            near_fib786 = abs(curr_c - fib786) / fib786 <= 0.030 or abs(curr_l - fib786) / fib786 <= 0.030

            eff_rsi_limit = 28.0 if is_bear else 30.0
            is_oversold = (rsi <= eff_rsi_limit) or (ma20_bias <= -0.10)
            is_stabilizing = (curr_c >= l_prev) or (curr_c > curr_o) or ((min(curr_c, curr_o) - curr_l) > abs(curr_c - curr_o) * 0.8)

            if (near_ma120 or near_ma240 or near_fib786) and is_oversold and is_stabilizing:
                sup_tag = "年線" if near_ma240 else ("半年線" if near_ma120 else "Fib786")
                hard_stop = curr_c * 0.945
                target_bounce = curr_c * 1.10
                left_buys.append({
                    "id": info["id"], "name": info["name"], "pat": pat_str,
                    "price_str": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                    "buy": f"{curr_c*0.985:.1f}~{curr_c:.1f}",
                    "sell": f"過月({ma20:.1f})守5日/+10%({target_bounce:.1f})",
                    "stop": f"{hard_stop:.1f}(-5.5%)",
                    "note": f"🧲{sup_tag}/RSI{rsi:.0f}",
                    "sort_key": pat_bonus * 2 + abs(ma20_bias) * 100 + (40 - rsi),
                })

    breakouts = sorted(breakouts, key=lambda x: x["sort_key"], reverse=True)[:10]
    rebounds = sorted(rebounds, key=lambda x: x["sort_key"], reverse=True)[:10]
    left_buys = sorted(left_buys, key=lambda x: x["sort_key"], reverse=True)[:10]

    for grp in (breakouts, rebounds, left_buys):
        for item in grp:
            item["net"] = check_inst_buy_5d(item["id"], FINMIND_TOKEN)

    if is_bear and FINMIND_TOKEN:
        breakouts = [x for x in breakouts if x["net"] > 0]
        rebounds = [x for x in rebounds if x["net"] > 0]
        left_buys = [x for x in left_buys if x["net"] > 0]

    send_line_flex_message(twii, is_bear, breakouts[:5], rebounds[:5], left_buys[:5])


if __name__ == "__main__":
    main()
