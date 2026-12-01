import os
import time
import requests
import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta, timezone

st.set_page_config(page_title="台股 AI 全天候三引擎波段監控看板", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1280px; }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF; border: 1px solid #E2E8F0;
        padding: 14px 18px; border-radius: 10px; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .engine-card {
        background-color: #F8FAFC; border-left: 5px solid #2563EB;
        border-top: 1px solid #E2E8F0; border-right: 1px solid #E2E8F0; border-bottom: 1px solid #E2E8F0;
        padding: 14px 18px; border-radius: 8px; margin-bottom: 12px; margin-top: 8px;
    }
    .engine-card-amber { border-left-color: #D97706; }
    .engine-card-green { border-left-color: #16A34A; }
    .engine-card-blue  { border-left-color: #2563EB; }
    .engine-title { font-size: 1.15rem; font-weight: 700; color: #0F172A; margin-bottom: 4px; }
    .engine-desc { font-size: 0.88rem; color: #475569; margin: 0; }
    div[data-testid="stElementToolbar"] {
        transform: scale(1.2);
        transform-origin: bottom right;
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12) !important;
        padding: 2px 6px !important;
    }
    div[data-testid="stElementToolbar"] button[aria-label*="Delete"] svg {
        color: #EF4444 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    _secret_token = st.secrets.get("FINMIND_TOKEN", "")
except Exception:
    _secret_token = ""

FINMIND_TOKEN = "".join(str(_secret_token or os.environ.get("FINMIND_TOKEN", "")).split())
FINMIND_URL = "https://finmindtrade.com"
TW_TZ = timezone(timedelta(hours=8))

TECH_INDUSTRIES = {
    "半導體業", "電腦及週邊設備業", "電子零組件業", "光電業",
    "通信網路業", "電子通路業", "資訊服務業", "其他電子業"
}
TECH_CODES_TWSE = {"24", "25", "26", "27", "28", "29", "30", "31"}

DEFAULT_HOLDINGS = [
    {"代號": "2330"},
    {"代號": "2303"},
]
BACKTEST_UNIVERSE = [
    "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2382.TW", "3711.TW", "2303.TW", "3034.TW",
    "2379.TW", "3008.TW", "2357.TW", "3231.TW", "6669.TW", "2345.TW", "3017.TW", "2327.TW",
    "3037.TW", "3443.TW", "3661.TW", "2301.TW", "2376.TW", "2395.TW", "4938.TW", "2408.TW",
    "3533.TW", "2383.TW", "6239.TW", "2449.TW", "3044.TW", "2368.TW", "2356.TW", "2324.TW",
    "8046.TW", "3189.TW", "2353.TW", "2377.TW", "5483.TWO", "6488.TWO", "3105.TWO", "8299.TWO"
]


@st.cache_data(ttl=86400)
def resolve_tw_stock_name(code):
    for suffix in (".TW", ".TWO"):
        try:
            url = f"https://yahoo.com{code}{suffix}?range=1d&interval=1d"
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5).json()
            res_list = r.get("chart", {}).get("result") or []
            if res_list:
                meta = res_list[0].get("meta", {})
                s_name = str(meta.get("shortName") or meta.get("longName") or "").strip()
                if s_name and s_name != f"{code}{suffix}":
                    return s_name
        except Exception:
            pass
    return ""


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
def detect_instant_patterns(df, strict_chart_filter=False):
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
        ma60_bias = (c - ma60) / ma60 if ma60 > 0 else 0.0

        was_below_ma60_5d = float(close_s.iloc[-6:-1].min()) < ma60
        is_strong_surge = ((c > o) and (pct_chg >= 3.0)) or (pct_chg >= 4.0)
        base_breakout = was_below_ma60_5d and (c > ma20) and (c > ma60) and is_strong_surge and (rsi_val <= 76.0)

        if not has_ma240 and (c < ma60 * 0.84) and (rsi_val <= 34.0 or ma20_bias <= -0.09) and (c > c_prev) and (l >= l_prev * 0.985):
            deep_bottom_stabilize = True

        if strict_chart_filter:
            sub60 = df.iloc[-60:]
            h60, l60 = float(sub60["High"].max()), float(sub60["Low"].min())
            swing = h60 - l60
            fib786 = h60 - swing * 0.786

            if c < ma60:
                is_deep_oversold = (rsi_val <= 35.0) or (ma20_bias <= -0.085)
                near_deep_support = deep_bottom_stabilize or reclaim_ma240 or (abs(l - fib786) / fib786 <= 0.025)
                if not (is_deep_oversold and near_deep_support):
                    return [], 0
            else:
                if not base_breakout and (c < ma20 * 0.99 or rsi_val > 66.0 or ma60_bias > 0.10):
                    return [], 0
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
        sell_tags.append("高檔夜星")

    is_bear_engulfing = (
        near_20d_high
        and (c_prev > o_prev)
        and (c < o)
        and (o >= c_prev * 0.997)
        and (c <= o_prev)
    )
    if is_bear_engulfing and not is_evening_star:
        sell_tags.append("空頭吞噬")

    is_shooting_star = (
        near_20d_high
        and (
            (upper_shadow >= max(body, c * 0.003) * 1.2)
            or (h >= h20 and c < o)
        )
    )
    if is_shooting_star and not sell_tags:
        sell_tags.append("高檔避雷針")

    if (c_prev >= ma20_prev) and (c_prev >= ma60 * 0.98) and (c < ma20) and (c < o) and (pct_chg <= -2.0):
        sell_tags.append("破月線轉弱")

    return sell_tags
def render_candlestick_chart(df, title_label):
    days = st.radio(
        "📅 切換 K 線顯示天數：",
        options=(30, 60, 120, 180),
        index=1,
        horizontal=True,
        format_func=lambda x: f"近 {x} 日",
        key=f"chart_days_{title_label}",
    )
    lookback = min(days, len(df))
    sub = df.iloc[-lookback:].copy()
    dates_str = [d.strftime("%m/%d") for d in sub.index]
    ma20 = df["Close"].rolling(20).mean().iloc[-lookback:]
    ma60 = df["Close"].rolling(60).mean().iloc[-lookback:]
    ma120 = df["Close"].rolling(120).mean().iloc[-lookback:] if len(df) >= 120 else None
    ma240 = df["Close"].rolling(240).mean().iloc[-lookback:] if len(df) >= 240 else None

    h_win, l_win = float(sub["High"].max()), float(sub["Low"].min())
    swing = h_win - l_win
    fib500 = h_win - swing * 0.500
    fib618 = h_win - swing * 0.618
    fib786 = h_win - swing * 0.786

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=dates_str, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
            name="日K線", increasing_line_color="#EF4444", decreasing_line_color="#22C55E",
        )
    )
    fig.add_trace(go.Scatter(x=dates_str, y=ma20, mode="lines", name="月線 (20MA)", line=dict(color="#F59E0B", width=1.6)))
    fig.add_trace(go.Scatter(x=dates_str, y=ma60, mode="lines", name="季線 (60MA)", line=dict(color="#3B82F6", width=1.8)))
    if ma120 is not None and not ma120.isna().all():
        fig.add_trace(go.Scatter(x=dates_str, y=ma120, mode="lines", name="半年線 (120MA)", line=dict(color="#8B5CF6", width=1.5, dash="dot")))
    if ma240 is not None and not ma240.isna().all():
        fig.add_trace(go.Scatter(x=dates_str, y=ma240, mode="lines", name="年線 (240MA)", line=dict(color="#475569", width=1.6, dash="dashdot")))

    buy_x, buy_y, buy_txt = [], [], []
    sell_x, sell_y, sell_txt, sell_c = [], [], [], []
    start_offset = len(df) - len(sub)
    min_gap = max(3, lookback // 12)

    for idx_in_sub in range(len(sub)):
        abs_idx = start_offset + idx_in_sub
        if abs_idx < 60:
            continue
        slice_df = df.iloc[:abs_idx + 1]
        b_tags, _ = detect_instant_patterns(slice_df, strict_chart_filter=True)
        s_tags = detect_sell_signals(slice_df)

        if b_tags:
            gap = idx_in_sub - dates_str.index(buy_x[-1]) if buy_x else 999
            curr_l = float(sub["Low"].iloc[idx_in_sub])
            is_true_bottom = any(k in b_tags for k in ("底部止跌", "破底翻"))
            prev_is_bottom = bool(buy_txt and any(k in buy_txt[-1] for k in ("底部止跌", "破底翻")))
            if gap >= min_gap:
                buy_x.append(dates_str[idx_in_sub])
                buy_y.append(curr_l * 0.985)
                buy_txt.append(" ".join(b_tags))
            elif is_true_bottom and buy_y and (not prev_is_bottom or curr_l < (buy_y[-1] / 0.985)):
                buy_x[-1] = dates_str[idx_in_sub]
                buy_y[-1] = curr_l * 0.985
                buy_txt[-1] = " ".join(b_tags)

        if s_tags:
            gap = idx_in_sub - dates_str.index(sell_x[-1]) if sell_x else 999
            curr_h = float(sub["High"].iloc[idx_in_sub])
            curr_c = float(sub["Close"].iloc[idx_in_sub])
            is_top_reversal = any(k in s_tags for k in ("高檔避雷針", "高檔夜星", "空頭吞噬"))
            is_ma20_break = "破月線轉弱" in s_tags
            if gap >= min_gap:
                sell_x.append(dates_str[idx_in_sub])
                sell_y.append(curr_h * 1.015)
                sell_txt.append(" ".join(s_tags))
                sell_c.append(curr_c)
            elif sell_y and (
                (is_top_reversal and curr_h > (sell_y[-1] / 1.015))
                or (is_ma20_break and sell_c and curr_c < sell_c[-1] * 0.985)
            ):
                sell_x[-1] = dates_str[idx_in_sub]
                sell_y[-1] = curr_h * 1.015
                sell_txt[-1] = " ".join(s_tags)
                sell_c[-1] = curr_c

    if buy_x:
        fig.add_trace(
            go.Scatter(
                x=buy_x, y=buy_y, mode="markers+text", name="買點/止跌訊號",
                text=buy_txt, textposition="bottom center",
                textfont=dict(color="#DC2626", size=11),
                marker=dict(symbol="triangle-up", size=12, color="#EF4444"),
            )
        )

    if sell_x:
        fig.add_trace(
            go.Scatter(
                x=sell_x, y=sell_y, mode="markers+text", name="賣點/轉弱訊號",
                text=sell_txt, textposition="top center",
                textfont=dict(color="#15803D", size=11),
                marker=dict(symbol="triangle-down", size=12, color="#16A34A"),
            )
        )

    for lvl, label, color in [
        (fib500, f"Fib 0.500 ({fib500:.1f})", "#8B5CF6"),
        (fib618, f"Fib 0.618 ({fib618:.1f})", "#EC4899"),
        (fib786, f"防守 0.786 ({fib786:.1f})", "#64748B"),
    ]:
        fig.add_hline(y=lvl, line_dash="dash", line_color=color, line_width=1, annotation_text=label, annotation_position="top left")

    st.markdown(f"**📈 {title_label} — 近 {lookback} 日 K 線與五線譜 / 買賣轉折訊號**")
    fig.update_layout(
        xaxis_rangeslider_visible=False, height=490,
        margin=dict(l=20, r=20, t=40, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(type="category", nticks=12), yaxis=dict(title="股價 (元)"),
    )
    st.plotly_chart(fig, use_container_width=True)
@st.cache_data(ttl=55)
def get_twii_status(lookback_days=60):
    try:
        df = yf.download("^TWII", period="18mo", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.empty or len(df) < 60:
            return None

        live_price, live_prev = None, None
        try:
            mis_url = "https://twse.com.tw"
            r = requests.get(mis_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5).json()
            if r.get("msgArray"):
                info = r["msgArray"][0]
                z_val, y_val = info.get("z", "-"), info.get("y", "-")
                if z_val != "-" and float(z_val) > 0:
                    live_price = float(z_val)
                if y_val != "-" and float(y_val) > 0:
                    live_prev = float(y_val)
        except Exception:
            pass

        close = df["Close"].copy()
        if live_price is not None:
            curr_c = live_price
            prev_c = live_prev if live_prev is not None else float(close.iloc[-1])
            if abs(float(close.iloc[-1]) - curr_c) > 1.0:
                close_calc = pd.concat([close, pd.Series([curr_c])], ignore_index=True)
            else:
                close_calc = close
        else:
            curr_c, prev_c = float(close.iloc[-1]), float(close.iloc[-2])
            close_calc = close

        ma60 = float(close_calc.rolling(60).mean().iloc[-1])
        rsi = float(calculate_rsi(close_calc, 14).iloc[-1])
        sub = df.iloc[-lookback_days:]
        h_val = max(float(sub["High"].max()), curr_c)
        l_val = min(float(sub["Low"].min()), curr_c)
        swing = h_val - l_val

        return {
            "close": curr_c, "diff": curr_c - prev_c, "pct": ((curr_c - prev_c) / prev_c) * 100,
            "ma60": ma60, "rsi": rsi,
            "fib500": h_val - swing * 0.500, "fib618": h_val - swing * 0.618, "fib786": h_val - swing * 0.786,
        }
    except Exception:
        return None


def get_tw_stock_list(token, tech_only=True):
    cache_key = f"stock_list_cache_{tech_only}"
    if cache_key in st.session_state and st.session_state[cache_key]:
        return st.session_state[cache_key], st.session_state.get(f"{cache_key}_src", "快取")

    stock_map = {}
    headers = {"User-Agent": "Mozilla/5.0"}

    try:
        r_twse = requests.get("https://twse.com.tw", headers=headers, timeout=8)
        if r_twse.status_code == 200:
            for item in r_twse.json():
                code = str(item.get("公司代號", "")).strip()
                name = str(item.get("公司簡稱", "")).strip()
                ind = str(item.get("產業別", "")).strip()
                if len(code) == 4 and code.isdigit():
                    if tech_only and ind not in TECH_CODES_TWSE and ind not in TECH_INDUSTRIES:
                        continue
                    stock_map[f"{code}.TW"] = {"id": code, "name": name, "industry": ind}
    except Exception:
        pass

    try:
        r_tpex = requests.get("https://tpex.org.tw", headers=headers, timeout=8)
        if r_tpex.status_code == 200:
            for item in r_tpex.json():
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                name = str(item.get("CompanyAbbreviation", "")).strip()
                ind = str(item.get("SecuritiesIndustryCode", "")).strip()
                if len(code) == 4 and code.isdigit():
                    if tech_only and ind not in TECH_CODES_TWSE and ind not in TECH_INDUSTRIES:
                        continue
                    stock_map[f"{code}.TWO"] = {"id": code, "name": name, "industry": ind}
    except Exception:
        pass

    if stock_map:
        st.session_state[cache_key] = stock_map
        st.session_state[f"{cache_key}_src"] = "官方證交所/櫃買 OpenAPI"
        return stock_map, "官方證交所/櫃買 OpenAPI"

    if token:
        try:
            res = requests.get(FINMIND_URL, params={"dataset": "TaiwanStockInfo", "token": token}, timeout=10).json()
            if res.get("msg") == "success" and res.get("data"):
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
                    stock_map[r["stock_id"] + suffix] = {
                        "id": r["stock_id"], "name": r["stock_name"], "industry": r.get("industry_category", "電子科技")
                    }
                if stock_map:
                    st.session_state[cache_key] = stock_map
                    st.session_state[f"{cache_key}_src"] = "FinMind 備援接口"
                    return stock_map, "FinMind 備援接口"
        except Exception:
            pass

    try:
        import twstock
        for c_id, c_info in twstock.codes.items():
            if len(c_id) == 4 and c_id.isdigit() and c_info.type == "股票":
                ind = str(c_info.group or "").strip()
                if tech_only and ind not in TECH_INDUSTRIES:
                    continue
                suffix = ".TW" if c_info.market == "上市" else ".TWO"
                stock_map[f"{c_id}{suffix}"] = {"id": c_id, "name": c_info.name, "industry": ind}
        if stock_map:
            st.session_state[cache_key] = stock_map
            st.session_state[f"{cache_key}_src"] = "內建 twstock 離線資料庫"
            return stock_map, "內建 twstock 離線資料庫"
    except Exception:
        pass

    return {}, "連線異常"
@st.cache_data(ttl=3600)
def download_market_data(tickers):
    all_dfs = {}
    batch_size = 200
    bar = st.progress(0, text="下載 14 個月還原日 K 線中（含年線 240MA 與幾何型態計算）...")
    total = (len(tickers) + batch_size - 1) // batch_size
    for idx, i in enumerate(range(0, len(tickers), batch_size)):
        batch = tickers[i:i + batch_size]
        try:
            data = yf.download(batch, period="14mo", group_by="ticker", progress=False, threads=True, auto_adjust=True)
            for t in batch:
                if t in data.columns.get_level_values(0):
                    df = data[t].dropna(subset=["Close", "Volume"])
                    if len(df) >= 125:
                        all_dfs[t] = df
        except Exception:
            pass
        bar.progress((idx + 1) / total)
        time.sleep(0.15)
    bar.empty()
    return all_dfs


@st.cache_data(ttl=300)
def fetch_single_stock_history(code):
    df = yf.download(f"{code}.TW", period="14mo", progress=False, auto_adjust=True)
    if df.empty:
        df = yf.download(f"{code}.TWO", period="14mo", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


@st.cache_data(ttl=3600)
def download_backtest_data(tickers):
    all_dfs = {}
    data = yf.download(tickers, period="2y", group_by="ticker", progress=False, threads=True, auto_adjust=True)
    for t in tickers:
        if t in data.columns.get_level_values(0):
            df = data[t].dropna(subset=["Close", "Volume"])
            if len(df) >= 250:
                all_dfs[t] = df
    twii = yf.download("^TWII", period="2y", progress=False, auto_adjust=True)
    if isinstance(twii.columns, pd.MultiIndex):
        twii.columns = twii.columns.get_level_values(0)
    return all_dfs, twii


def run_three_engine_backtest(engine_choice, exit_mode, rsi_thresh, bias_thresh, tp_pct, sl_pct, max_hold_days=18):
    stock_dfs, twii_df = download_backtest_data(BACKTEST_UNIVERSE)
    if twii_df.empty:
        return None
    twii_ma60 = twii_df["Close"].rolling(60).mean()
    trades = []

    for ticker, df in stock_dfs.items():
        close, high, low, open_p, vol = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
        ma5 = close.rolling(5).mean()
        ma20 = close.rolling(20).mean()
        ma60 = close.rolling(60).mean()
        ma120 = close.rolling(120).mean()
        ma240 = close.rolling(240).mean()
        rsi = calculate_rsi(close, 14)
        vol_ma5 = vol.rolling(5).mean()
        h60, l60 = high.rolling(60).max(), low.rolling(60).min()

        i, n = 245, len(df)
        while i < n - 1:
            curr_c, curr_l, curr_h, curr_o = float(close.iloc[i]), float(low.iloc[i]), float(high.iloc[i]), float(open_p.iloc[i])
            prev_c, prev_l = float(close.iloc[i - 1]), float(low.iloc[i - 1])
            m20, m60, m60_20d = float(ma20.iloc[i]), float(ma60.iloc[i]), float(ma60.iloc[i - 20])
            m120, m240 = float(ma120.iloc[i]), float(ma240.iloc[i])
            r_val, prev_r = float(rsi.iloc[i]), float(rsi.iloc[i - 1])
            v_val, v_ma5 = float(vol.iloc[i]), float(vol_ma5.iloc[i])
            swing = float(h60.iloc[i] - l60.iloc[i])

            if pd.isna(m240) or pd.isna(r_val) or m20 <= 0 or m60 <= 0 or swing <= 0:
                i += 1
                continue

            entry_date = df.index[i]
            is_bull_mkt = True
            if entry_date in twii_df.index:
                t_c = float(twii_df.loc[entry_date, "Close"])
                t_m60 = float(twii_ma60.loc[entry_date])
                if not pd.isna(t_m60):
                    is_bull_mkt = t_c >= t_m60

            pct_chg = (curr_c - prev_c) / prev_c * 100
            vol_ratio = v_val / v_ma5 if v_ma5 > 0 else 1.0
            ma20_bias = (curr_c - m20) / m20 * 100
            ma60_bias = (curr_c - m60) / m60
            triggered_engine = None

            if "引擎 A" in engine_choice or "三引擎全天候" in engine_choice:
                prev_20d_high = float(close.iloc[i - 20:i].max())
                box_range = (float(high.iloc[i - 5:i].max()) - float(low.iloc[i - 5:i].min())) / max(float(low.iloc[i - 5:i].min()), 1e-6)
                if (
                    is_bull_mkt
                    and (curr_c > m20 > m60 > m120)
                    and ((m60 - m60_20d) / m60_20d >= 0.025)
                    and (ma60_bias <= 0.20)
                    and (box_range <= 0.085)
                    and (curr_c > prev_20d_high)
                    and (curr_c > curr_o)
                    and (2.0 <= pct_chg <= 8.0)
                    and (vol_ratio >= 1.25)
                    and (55 <= r_val <= 73)
                ):
                    triggered_engine = "🚀引擎A突破"

            if not triggered_engine and ("引擎 B" in engine_choice or "三引擎全天候" in engine_choice):
                fib500, fib618 = float(h60.iloc[i]) - swing * 0.500, float(h60.iloc[i]) - swing * 0.618
                hit_fib = fib618 if (abs(curr_c - fib618) / fib618 <= 0.025 or abs(curr_l - fib618) / fib618 <= 0.025) else (
                          fib500 if (abs(curr_c - fib500) / fib500 <= 0.025 or abs(curr_l - fib500) / fib500 <= 0.025) else None)
                if hit_fib and (m60 > m60_20d) and (r_val <= 44) and (r_val >= prev_r - 1.0):
                    triggered_engine = "📉引擎B共振"

            if not triggered_engine and ("引擎 C" in engine_choice or "三引擎全天候" in engine_choice):
                fib786 = float(h60.iloc[i]) - swing * 0.786
                near_sup = (
                    (abs(curr_c - m240) / m240 <= 0.035 or abs(curr_l - m240) / m240 <= 0.035)
                    or (abs(curr_c - m120) / m120 <= 0.035 or abs(curr_l - m120) / m120 <= 0.035)
                    or (abs(curr_c - fib786) / fib786 <= 0.030 or abs(curr_l - fib786) / fib786 <= 0.030)
                )
                eff_rsi = min(rsi_thresh, 28) if not is_bull_mkt else rsi_thresh
                is_oversold = (r_val <= eff_rsi) or (ma20_bias <= -bias_thresh)
                is_stab = (curr_c >= prev_l) or (curr_c > curr_o)
                if near_sup and is_oversold and is_stab:
                    triggered_engine = "🧲引擎C低接"

            if triggered_engine:
                entry_price = curr_c
                exit_price, exit_reason, hold_days = None, "時間到期", 1
                crossed_ma20 = False

                for j in range(1, max_hold_days + 1):
                    if i + j >= n:
                        break
                    hold_days = j
                    d_c, d_h, d_l, d_o = float(close.iloc[i + j]), float(high.iloc[i + j]), float(low.iloc[i + j]), float(open_p.iloc[i + j])
                    d_m5, d_m20 = float(ma5.iloc[i + j]), float(ma20.iloc[i + j])
                    stop_price = entry_price * (1 - sl_pct / 100.0)
                    tp_price = entry_price * (1 + tp_pct / 100.0)

                    if d_l <= stop_price:
                        exit_price = min(d_o, stop_price)
                        exit_reason = "硬停損"
                        break
                    if d_h >= tp_price:
                        exit_price = max(d_o, tp_price)
                        exit_reason = f"停利(+{tp_pct:.0f}%)"
                        break

                    if "抱波段" in exit_mode:
                        if d_c > d_m20:
                            crossed_ma20 = True
                        if crossed_ma20 and d_c < d_m5 and d_c > entry_price * 1.015:
                            exit_price = d_c
                            exit_reason = "抱波段破5日線停利"
                            break
                    else:
                        if d_h >= d_m20 and d_m20 > entry_price * 1.015:
                            exit_price = d_m20
                            exit_reason = "觸及月線即停利"
                            break

                if exit_price is None:
                    exit_price = float(close.iloc[min(i + max_hold_days, n - 1)])

                net_ret = ((exit_price - entry_price) / entry_price - 0.00585) * 100
                trades.append({
                    "策略引擎": triggered_engine,
                    "代號": ticker.replace(".TW", "").replace(".TWO", ""),
                    "進場日": entry_date.strftime("%Y-%m-%d"),
                    "大盤環境": "多頭(季線上)" if is_bull_mkt else "空頭(季線下)",
                    "出場原因": exit_reason,
                    "持有天數": hold_days,
                    "淨報酬(%)": round(net_ret, 2),
                })
                i += hold_days + 1
            else:
                i += 1

    return pd.DataFrame(trades)
def check_inst_buy_5d(stock_id, token):
    if not token:
        return 0
    start = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")
    params = {"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": stock_id, "start_date": start, "token": token}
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


twii = get_twii_status(60)
is_bear_market = bool(twii and twii["close"] < twii["ma60"])

with st.sidebar:
    st.header("🎯 三引擎選股設定")
    only_tech = st.toggle("💻 鎖定電子 / AI / 半導體族群", value=True)
    min_vol = st.number_input("5日均量下限 (張)", 300, 10000, 1000, 100)
    min_price = st.number_input("最低股價 (元)", 10, 200, 20, 5)
    req_inst = st.checkbox("🏦 強制近 5 日三大法人買超 > 0", value=is_bear_market)
    only_pattern = st.checkbox("🕯️ 僅顯示觸發即時反轉/突破型態標的", value=False)
    top_each = st.slider("每組顯示檔數 (TOP N)", 3, 10, 5)
    st.divider()
    if not FINMIND_TOKEN:
        FINMIND_TOKEN = st.text_input("輸入 FinMind Token (選填，用於法人籌碼)", type="password")

st.title("📊 台股 AI 全天候三引擎波段監控看板")

if twii:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🇹🇼 加權指數", f"{twii['close']:,.0f}", f"{twii['diff']:+,.0f} ({twii['pct']:+.2f}%)")
    c2.metric("🛡️ 季線 (60MA)", f"{twii['ma60']:,.0f}", "多頭順風" if not is_bear_market else "空頭防守",
              delta_color="normal" if not is_bear_market else "inverse")
    c3.metric("📐 大盤 Fib 0.500", f"{twii['fib500']:,.0f}")
    c4.metric("📐 大盤 Fib 0.618", f"{twii['fib618']:,.0f}")

    st.write("")
    if is_bear_market:
        st.error(
            f"🚨 **大盤空頭防守警報**：加權指數目前位於季線（{twii['ma60']:,.0f}）下方！\n"
            f"* 建議將總持股水位降至 **30% 以下**，系統已自動套用回測最佳化防守：**置頂引擎 C、收緊超賣門檻（RSI ≤ 28）並預設開啟法人買超濾網**。"
        )
    else:
        st.success(
            f"🟢 **大盤多頭順風環境**：加權指數穩站季線（{twii['ma60']:,.0f}）之上，三引擎全天候正常運作（已套用抱波段移動停利目標）。"
        )

tab1, tab2, tab3 = st.tabs([
    "🚀 三引擎全天候選股 (突破 ＋ 共振 ＋ 左側低接)",
    "📊 三引擎 2 年歷史回測與抱波段驗證",
    "🔔 自選股階梯支撐監控"
])

with tab1:
    b1, b2 = st.columns(2)
    run_scan = b1.button("🚀 執行三引擎全天候掃描", type="primary", use_container_width=True)
    force_refresh = b2.button("🔄 強制更新最新報價", use_container_width=True)
    if force_refresh:
        get_twii_status.clear()
        download_market_data.clear()
        fetch_single_stock_history.clear()
        for k in list(st.session_state.keys()):
            if k.startswith("stock_list_cache_"):
                del st.session_state[k]
        st.rerun()

    if run_scan or force_refresh or "dual_cached" in st.session_state:
        stock_map, list_src = get_tw_stock_list(FINMIND_TOKEN, tech_only=only_tech)
        if not stock_map:
            st.error("❌ 無法取得台股清單，請稍後再試或檢查網路連線。")
            st.stop()

        st.caption(f"📡 清單來源：{list_src}（共載入 {len(stock_map)} 檔目標股票）")
        market_data = download_market_data(list(stock_map.keys()))
        st.session_state["dual_cached"] = True

        breakouts, rebounds, left_buys = [], [], []
        chart_candidates = {}
        for t, df in market_data.items():
            if t not in stock_map:
                continue
            close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
            vol_ma5 = float((vol / 1000).rolling(5).mean().iloc[-1])
            curr_v = float(vol.iloc[-1]) / 1000
            curr_c = float(close.iloc[-1])
            if vol_ma5 < min_vol or curr_c < min_price:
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
            info = stock_map[t]

            pat_tags, pat_bonus = detect_instant_patterns(df)
            pat_str = " ".join(pat_tags) if pat_tags else "—"
            if only_pattern and not pat_tags:
                continue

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
                label = f"{info['id']} {info['name']} 🚀突破"
                breakouts.append({
                    "代號": info["id"], "名稱": f"{info['name']} 🚀突破",
                    "即時型態": pat_str,
                    "技術位階": f"量比 {vol_ratio:.1f}x / RSI {rsi:.0f}",
                    "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                    "建議買點": f"{curr_c*0.995:.1f} ~ {curr_c*1.01:.1f}",
                    "抱波段賣點": f"守5日線({trail_ref:.1f}) / +10%({curr_c*1.10:.1f})",
                    "雙重防守": f"{init_stop:.1f}",
                    "sort_key": pat_bonus + vol_ratio * 10,
                    "_df": df, "_label": label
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
                    tag = "🔥共振" if is_conf else "📐低接"
                    label = f"{info['id']} {info['name']} {tag}"
                    rebounds.append({
                        "代號": info["id"], "名稱": f"{info['name']} {tag}",
                        "即時型態": pat_str,
                        "技術位階": f"{'季線共振' if is_conf else 'Fib支撐'} / RSI {rsi:.0f}",
                        "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                        "建議買點": f"{hit_fib*0.99:.1f} ~ {hit_fib*1.005:.1f}",
                        "抱波段賣點": f"過月線({ma20:.1f})守5日 / 前高({h60:.1f})",
                        "雙重防守": f"{dual_stop:.1f}",
                        "sort_key": pat_bonus + (100 if is_conf else 0) + (50 - rsi),
                        "_df": df, "_label": label
                    })
            if swing > 0:
                fib786 = h60 - swing * 0.786
                near_ma120 = abs(curr_c - ma120) / ma120 <= 0.035 or abs(curr_l - ma120) / ma120 <= 0.035
                near_ma240 = (ma240 is not None and not pd.isna(ma240)) and (abs(curr_c - ma240) / ma240 <= 0.035 or abs(curr_l - ma240) / ma240 <= 0.035)
                near_fib786 = abs(curr_c - fib786) / fib786 <= 0.030 or abs(curr_l - fib786) / fib786 <= 0.030

                eff_rsi_limit = 28.0 if is_bear_market else 30.0
                is_oversold = (rsi <= eff_rsi_limit) or (ma20_bias <= -0.10)
                is_stabilizing = (curr_c >= l_prev) or (curr_c > curr_o) or ((min(curr_c, curr_o) - curr_l) > abs(curr_c - curr_o) * 0.8)

                if (near_ma120 or near_ma240 or near_fib786) and is_oversold and is_stabilizing:
                    sup_tag = "年線240MA" if near_ma240 else ("半年線120MA" if near_ma120 else "Fib 0.786")
                    hard_stop = curr_c * 0.945
                    target_bounce = curr_c * 1.10
                    label = f"{info['id']} {info['name']} 🧲{sup_tag}"
                    left_buys.append({
                        "代號": info["id"], "名稱": f"{info['name']} 🧲{sup_tag}",
                        "即時型態": pat_str,
                        "技術位階": f"RSI {rsi:.0f} / 月乖離 {ma20_bias*100:.1f}%",
                        "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                        "建議買點": f"{curr_c*0.985:.1f} ~ {curr_c:.1f}",
                        "抱波段賣點": f"過月線({ma20:.1f})守5日 / +10%({target_bounce:.1f})",
                        "雙重防守": f"{hard_stop:.1f} (-5.5%)",
                        "sort_key": pat_bonus * 2 + abs(ma20_bias) * 100 + (40 - rsi),
                        "_df": df, "_label": label
                    })

        breakouts = sorted(breakouts, key=lambda x: x["sort_key"], reverse=True)[:10]
        rebounds = sorted(rebounds, key=lambda x: x["sort_key"], reverse=True)[:10]
        left_buys = sorted(left_buys, key=lambda x: x["sort_key"], reverse=True)[:10]

        with st.spinner("核對三大法人買賣超中..."):
            for grp in (breakouts, rebounds, left_buys):
                for item in grp:
                    net = check_inst_buy_5d(item["代號"], FINMIND_TOKEN)
                    item["5日法人"] = f"{net:+,}張" if FINMIND_TOKEN else "未填Token"
                    item["_net"] = net

        if req_inst and FINMIND_TOKEN:
            breakouts = [x for x in breakouts if x["_net"] > 0]
            rebounds = [x for x in rebounds if x["_net"] > 0]
            left_buys = [x for x in left_buys if x["_net"] > 0]

        for grp in (breakouts[:top_each], rebounds[:top_each], left_buys[:top_each]):
            for item in grp:
                chart_candidates[item["_label"]] = (item["_df"], item["_label"], item["現價"])

        def render_engine_section(title, desc, items, card_style):
            st.markdown(f'<div class="engine-card {card_style}"><div class="engine-title">{title}（符合 {len(items)} 檔）</div><p class="engine-desc">{desc}</p></div>', unsafe_allow_html=True)
            if items:
                cols = ["代號", "名稱", "即時型態", "5日法人", "技術位階", "現價", "建議買點", "抱波段賣點", "雙重防守"]
                df_show = pd.DataFrame(items[:top_each])[cols]
                st.dataframe(df_show, use_container_width=True, hide_index=True)
            else:
                st.info("今日無符合此策略嚴格條件之標的。")

        if is_bear_market:
            render_engine_section(
                f"🧲 引擎 C：左側超跌急跌低接 TOP {top_each}（空頭收緊至 RSI ≤ 28 優先置頂）",
                "觸及半年線 / 年線 / Fib 0.786 深幅支撐，站上月線後改守 5 日線抱波段，出現即時反轉型態自動置頂排序。",
                left_buys,
                "engine-card-amber",
            )
            render_engine_section(
                f"📉 引擎 B：黃金分割＋季線共振低接 TOP {top_each}",
                "季線維持上揚的多頭格局中，股價回測 Fib 0.500 或 0.618 支撐且 RSI ≤ 44 止穩。",
                rebounds,
                "engine-card-green",
            )
            render_engine_section(
                f"🚀 引擎 A：V6 強勢突破 TOP {top_each}",
                "均線多頭排列、季線上揚且乖離率 ≤ 20%，經過箱型整理或「上升三角」收斂後帶量突破 20 日高點。",
                breakouts,
                "engine-card-blue",
            )
        else:
            render_engine_section(
                f"🚀 引擎 A：V6 強勢突破 TOP {top_each}",
                "均線多頭排列、季線上揚且乖離率 ≤ 20%，經過箱型整理或「上升三角」收斂後帶量突破 20 日高點。",
                breakouts,
                "engine-card-blue",
            )
            render_engine_section(
                f"📉 引擎 B：黃金分割＋季線共振低接 TOP {top_each}",
                "季線維持上揚的多頭格局中，股價回測 Fib 0.500 或 0.618 支撐且 RSI ≤ 44 止穩。",
                rebounds,
                "engine-card-green",
            )
            render_engine_section(
                f"🧲 引擎 C：左側超跌急跌低接 TOP {top_each}",
                "觸及半年線 / 年線 / Fib 0.786 深幅支撐，站上月線後改守 5 日線抱波段，出現即時反轉型態自動置頂。",
                left_buys,
                "engine-card-amber",
            )

        if chart_candidates:
            st.divider()
            st.subheader("🕯️ 篩選標的互動五線譜 K 線與買賣轉折預覽")
            selected_label = st.selectbox("選擇要檢視線圖的標的：", list(chart_candidates.keys()), key="sel_scan")
            sel_df, sel_name, sel_price = chart_candidates[selected_label]
            render_candlestick_chart(sel_df, f"{sel_name} — 現價 {sel_price}")
with tab2:
    st.subheader("📊 「三引擎全天候策略」2 年歷史勝率與抱波段驗證")
    st.caption("測試標的池：40 檔台股具代表性半導體、AI 伺服器、IC 設計與電子權值股（已自動扣除台股來回手續費與證交稅共 0.585%，大盤空頭自動收緊 RSI ≤ 28）。")

    col_bt1, col_bt2, col_bt3 = st.columns(3)
    bt_engine = col_bt1.selectbox(
        "選擇回測策略引擎",
        [
            "🌐 三引擎全天候組合 (突破 ＋ 共振 ＋ 左側低接)",
            "🧲 引擎 C：左側超跌低接",
            "📉 引擎 B：黃金分割＋季線共振",
            "🚀 引擎 A：V6 強勢突破"
        ],
    )
    bt_exit = col_bt2.selectbox(
        "出場停利機制",
        [
            "🚀 抱波段移動停利 (突破月線後改守 5 日線)",
            "🛡️ 保守短打停利 (觸及月線即獲利了結)"
        ],
    )
    bt_rsi = col_bt3.slider("引擎 C RSI 超賣門檻 (≤)", 25, 40, 30)

    col_bt4, col_bt5, col_bt6 = st.columns(3)
    bt_bias = col_bt4.slider("引擎 C 月線負乖離門檻 (≥ %)", 5.0, 15.0, 10.0, 0.5)
    bt_tp = col_bt5.slider("固定停利上限 (%)", 6.0, 18.0, 10.0, 0.5)
    bt_sl = col_bt6.slider("硬停損防守 (%)", 3.5, 8.0, 5.5, 0.5)

    if st.button("🚀 開始執行 2 年歷史數據回測", type="primary", use_container_width=True):
        with st.spinner("正在下載 40 檔代表性電子股 2 年歷史 K 線並模擬交易中（約需 15～25 秒）..."):
            bt_df = run_three_engine_backtest(bt_engine, bt_exit, bt_rsi, bt_bias, bt_tp, bt_sl)

        if bt_df is None or bt_df.empty:
            st.warning("⚠️ 在此嚴格參數下，過去 2 年無觸發任何交易訊號，請適度放寬門檻。")
        else:
            total_trades = len(bt_df)
            win_trades = bt_df[bt_df["淨報酬(%)"] > 0]
            loss_trades = bt_df[bt_df["淨報酬(%)"] <= 0]
            win_rate = len(win_trades) / total_trades * 100
            avg_ret = bt_df["淨報酬(%)"].mean()
            avg_win = win_trades["淨報酬(%)"].mean() if len(win_trades) > 0 else 0.0
            avg_loss = abs(loss_trades["淨報酬(%)"].mean()) if len(loss_trades) > 0 else 1.0
            profit_factor = avg_win / avg_loss if avg_loss > 0 else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("總觸發交易次數", f"{total_trades} 次")
            m2.metric("整體淨勝率 (扣成本)", f"{win_rate:.1f}%")
            m3.metric("平均單筆淨報酬", f"{avg_ret:+.2f}%", delta_color="normal" if avg_ret > 0 else "inverse")
            m4.metric("賺賠比 (平均賺/賠)", f"{profit_factor:.2f} 倍")

            st.write("")
            st.markdown("#### 🎯 各引擎獨立勝率與報酬拆解")
            eng_summary = bt_df.groupby("策略引擎").agg(
                交易次數=("淨報酬(%)", "count"),
                勝率百分比=("淨報酬(%)", lambda x: round((x > 0).mean() * 100, 1)),
                平均淨報酬=("淨報酬(%)", lambda x: round(x.mean(), 2)),
                平均持有天數=("持有天數", lambda x: round(x.mean(), 1)),
            ).reset_index()
            st.dataframe(eng_summary, use_container_width=True, hide_index=True)

            st.markdown("#### 🌍 大盤多空環境下的表現拆解")
            env_summary = bt_df.groupby("大盤環境").agg(
                交易次數=("淨報酬(%)", "count"),
                勝率百分比=("淨報酬(%)", lambda x: round((x > 0).mean() * 100, 1)),
                平均淨報酬=("淨報酬(%)", lambda x: round(x.mean(), 2)),
                平均持有天數=("持有天數", lambda x: round(x.mean(), 1)),
            ).reset_index()
            st.dataframe(env_summary, use_container_width=True, hide_index=True)

            st.markdown("#### 📋 最近 20 筆歷史模擬交易明細")
            st.dataframe(bt_df.sort_values("進場日", ascending=False).head(20), use_container_width=True, hide_index=True)
with tab3:
    st.subheader("🔔 自選股階梯支撐與頂部賣點監控")
    st.caption("直接在下方表格「代號名稱」欄位新增（點最下方空白列）、修改或勾選左側方框刪除（支援輸入 2330、台亞、4720 德淵）：")

    full_stock_map, _ = get_tw_stock_list(FINMIND_TOKEN, tech_only=False)
    code_to_name = {v["id"]: v["name"] for v in full_stock_map.values()}
    name_to_code = {v["name"]: v["id"] for v in full_stock_map.values()}

    try:
        import twstock
        for c_id, c_info in twstock.codes.items():
            if len(c_id) == 4 and c_id.isdigit() and c_info.type in ("股票", "ETF"):
                code_to_name.setdefault(c_id, c_info.name)
                name_to_code.setdefault(c_info.name, c_id)
    except Exception:
        pass

    def parse_stock_code(raw_text):
        raw_input = str(raw_text or "").strip()
        if not raw_input:
            return "", ""
        digits_only = "".join(ch for ch in raw_input if ch.isdigit())
        chinese_only = "".join(ch for ch in raw_input if "\u4e00" <= ch <= "\u9fff")
        if len(digits_only) >= 4:
            return digits_only[:4], chinese_only
        if raw_input in name_to_code:
            return name_to_code[raw_input], chinese_only
        if chinese_only and chinese_only in name_to_code:
            return name_to_code[chinese_only], chinese_only
        query_key = chinese_only if chinese_only else raw_input
        matched = [cid for cname, cid in name_to_code.items() if query_key in cname]
        return next(iter(matched), raw_input), chinese_only

    if "watch_codes" not in st.session_state:
        saved_watch = st.query_params.get("watch", "")
        raw_list = [x.strip() for x in saved_watch.split(",") if x.strip()] if saved_watch else [d["代號"] for d in DEFAULT_HOLDINGS]
        st.session_state["watch_codes"] = [parse_stock_code(x) for x in raw_list if parse_stock_code(x)]

    rows_out = []
    watch_chart_dict = {}
    valid_codes = []

    for code in st.session_state["watch_codes"]:
        df = fetch_single_stock_history(code)
        if df.empty or len(df) < 60:
            continue
        valid_codes.append(code)

        stock_name = code_to_name.get(code, "")
        if not stock_name:
            stock_name = resolve_tw_stock_name(code)
            if stock_name:
                code_to_name[code] = stock_name

        label_title = f"{code} {stock_name}".strip()
        curr_c = float(df["Close"].iloc[-1])
        prev_c = float(df["Close"].iloc[-2])
        pct_chg = (curr_c - prev_c) / prev_c * 100
        ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
        ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
        rsi_val = float(calculate_rsi(df["Close"], 14).iloc[-1])

        h60, l60 = float(df["High"].iloc[-60:].max()), float(df["Low"].iloc[-60:].min())
        swing = h60 - l60
        fib500 = h60 - swing * 0.5
        fib618 = h60 - swing * 0.618
        fib786 = h60 - swing * 0.786

        buy_tags, _ = detect_instant_patterns(df, strict_chart_filter=True)
        sell_tags = detect_sell_signals(df)
        all_tags = [f"▼{t}" for t in sell_tags] + [f"▲{t}" for t in buy_tags]
        pat_str = " ".join(all_tags) if all_tags else "—"

        resist_targets = [x for x in (ma20, ma60, fib500, h60) if x > curr_c * 1.01]
        sell_target_str = f"{min(resist_targets):.1f} / {h60:.1f}" if resist_targets else f"{h60:.1f} (波段前高)"

        if sell_tags:
            status_tag = f"🚨觸發賣訊({'/'.join(sell_tags)})"
        elif curr_c < fib786:
            status_tag = "⚠️跌破0.786"
        elif curr_c < ma60:
            status_tag = "🔻季線下"
        elif rsi_val >= 75:
            status_tag = "🔥短線過熱"
        elif rsi_val <= 30:
            status_tag = "🧲超賣區"
        else:
            status_tag = "🟢多頭守穩"

        rows_out.append({
            "代號名稱": label_title,
            "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
            "買賣訊號": pat_str,
            "RSI / 狀態": f"{rsi_val:.0f} / {status_tag}",
            "反壓賣點目標": sell_target_str,
            "月線": f"{ma20:.1f}",
            "季線": f"{ma60:.1f}",
            "Fib 0.618": f"{fib618:.1f}",
            "防守 0.786": f"{fib786:.1f}",
        })
        watch_chart_dict[label_title] = (df, label_title)

    base_df = pd.DataFrame(rows_out) if rows_out else pd.DataFrame(
        columns=["代號名稱", "現價", "買賣訊號", "RSI / 狀態", "反壓賣點目標", "月線", "季線", "Fib 0.618", "防守 0.786"]
    )

    edited_df = st.data_editor(
        base_df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="unified_watch_editor",
        column_config={
            "代號名稱": st.column_config.TextColumn("代號名稱 (可新增/修改/勾選刪除)"),
            "現價": st.column_config.TextColumn("現價", disabled=True),
            "買賣訊號": st.column_config.TextColumn("買賣訊號", disabled=True),
            "RSI / 狀態": st.column_config.TextColumn("RSI / 狀態", disabled=True),
            "反壓賣點目標": st.column_config.TextColumn("反壓賣點目標", disabled=True),
            "月線": st.column_config.TextColumn("月線", disabled=True),
            "季線": st.column_config.TextColumn("季線", disabled=True),
            "Fib 0.618": st.column_config.TextColumn("Fib 0.618", disabled=True),
            "防守 0.786": st.column_config.TextColumn("防守 0.786", disabled=True),
        },
    )

    new_codes = []
    for _, r in edited_df.iterrows():
        raw_val = str(r.get("代號名稱", "") or "").strip()
        if not raw_val or raw_val == "None":
            continue
        parsed_code, ch_hint = parse_stock_code(raw_val)
        if not parsed_code:
            continue
        test_df = fetch_single_stock_history(parsed_code)
        if test_df.empty or len(test_df) < 60:
            st.warning(f"⚠️ 找不到「{raw_val}」的歷史報價，請確認輸入的代號或中文股名是否正確。")
            continue
        if ch_hint and parsed_code not in code_to_name:
            code_to_name[parsed_code] = ch_hint
        if parsed_code not in new_codes:
            new_codes.append(parsed_code)

    if new_codes != valid_codes:
        st.session_state["watch_codes"] = new_codes
        if new_codes:
            st.query_params["watch"] = ",".join(new_codes)
        elif "watch" in st.query_params:
            del st.query_params["watch"]
        st.rerun()

    if watch_chart_dict:
        st.divider()
        sel_watch = st.selectbox("📈 選擇自選股預覽五線譜 K 線圖（含 ▲ 買點與 ▼ 賣點標記）：", list(watch_chart_dict.keys()), key="sel_watch")
        w_df, w_title = watch_chart_dict[sel_watch]
        render_candlestick_chart(w_df, w_title)
