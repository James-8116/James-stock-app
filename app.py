import os
import time
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta, timezone

st.set_page_config(page_title="台股 AI 三引擎全天候波段監控看板", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e6e9ef;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .engine-card {
        background-color: #f8fafc;
        border-left: 5px solid #2563eb;
        padding: 12px 16px;
        border-radius: 6px;
        margin-top: 12px;
        margin-bottom: 10px;
    }
    .engine-card-left {
        background-color: #fffbeb;
        border-left: 5px solid #d97706;
        padding: 12px 16px;
        border-radius: 6px;
        margin-top: 12px;
        margin-bottom: 10px;
    }
    .engine-card-rebound {
        background-color: #f0fdf4;
        border-left: 5px solid #16a34a;
        padding: 12px 16px;
        border-radius: 6px;
        margin-top: 12px;
        margin-bottom: 10px;
    }
    .engine-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
    }
    .engine-desc {
        font-size: 0.88rem;
        color: #475569;
        margin: 4px 0 0 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

components.html(
    """
    <script>
    const doc = window.parent.document;
    const setNumeric = () => {
        doc.querySelectorAll('input[type="text"], input[type="search"]').forEach(el => {
            el.setAttribute('inputmode', 'numeric');
            el.setAttribute('pattern', '[0-9.]*');
        });
    };
    setNumeric();
    new MutationObserver(setNumeric).observe(doc.body, { childList: true, subtree: true });
    </script>
    """,
    height=0,
)

try:
    _secret_token = st.secrets.get("FINMIND_TOKEN", "")
except Exception:
    _secret_token = ""

FINMIND_TOKEN = "".join(str(_secret_token or os.environ.get("FINMIND_TOKEN", "")).split())
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TW_TZ = timezone(timedelta(hours=8))

TECH_INDUSTRIES = {
    "半導體業", "電腦及週邊設備業", "電子零組件業", "光電業",
    "通信網路業", "電子通路業", "資訊服務業", "其他電子業"
}
TECH_CODES_TWSE = {"24", "25", "26", "27", "28", "29", "30", "31"}

DEFAULT_HOLDINGS = [
    {"代號": "2330", "買進成本": 0.0},
    {"代號": "2303", "買進成本": 0.0},
]

BACKTEST_POOL = [
    "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2382.TW", "3711.TW", "2303.TW", "3231.TW",
    "2357.TW", "3034.TW", "2379.TW", "3008.TW", "2345.TW", "3017.TW", "2327.TW", "2408.TW",
    "3443.TW", "3661.TW", "2301.TW", "2376.TW", "2356.TW", "4938.TW", "2449.TW", "3037.TW",
    "2368.TW", "6239.TW", "2344.TW", "2383.TW", "3533.TW", "2409.TW", "3481.TW", "2324.TW",
    "6669.TW", "3044.TW", "2313.TW", "2360.TW", "3653.TW", "6415.TW", "5274.TWO", "8299.TWO"
]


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
    """即時反轉與突破 K 線幾何型態偵測（當天收盤確認，不落後）"""
    if len(df) < 15:
        return [], 0
    o = float(df["Open"].iloc[-1])
    h = float(df["High"].iloc[-1])
    l = float(df["Low"].iloc[-1])
    c = float(df["Close"].iloc[-1])

    o_prev = float(df["Open"].iloc[-2])
    c_prev = float(df["Close"].iloc[-2])
    o_prev2 = float(df["Open"].iloc[-3])
    c_prev2 = float(df["Close"].iloc[-3])
    l_prev5 = float(df["Low"].iloc[-6:-1].min())

    body = abs(c - o)
    lower_shadow = min(c, o) - l
    upper_shadow = h - max(c, o)
    pct_chg = (c - c_prev) / c_prev * 100 if c_prev > 0 else 0

    tags = []
    bonus = 0

    # 1. 破底翻 / 鎚子線 (Spring / Hammer)
    is_hammer = (lower_shadow >= max(body, c * 0.003) * 1.5) and (upper_shadow <= lower_shadow * 0.4)
    is_spring = (l < l_prev5) and (c > l_prev5) and (c >= o or is_hammer)
    if is_spring:
        tags.append("🔨破底翻")
        bonus += 35
    elif is_hammer:
        tags.append("🔨鎚子止跌")
        bonus += 25

    # 2. 多頭吞噬 (Bullish Engulfing)
    if (c_prev < o_prev) and (c > o) and (o <= c_prev * 1.003) and (c >= o_prev):
        tags.append("🔥多頭吞噬")
        bonus += 35

    # 3. 晨星反轉 (Morning Star)：前日長黑 -> 昨日小實體星線 -> 今日紅K深入前日黑K實體一半以上
    prev2_body = o_prev2 - c_prev2
    prev_body = abs(c_prev - o_prev)
    if (prev2_body > c_prev2 * 0.02) and (prev_body <= prev2_body * 0.45) and (c > o) and (c >= (o_prev2 + c_prev2) / 2):
        tags.append("🌟晨星反轉")
        bonus += 35

    # 4. 長紅反攻 / 貫穿線 (Strong Bullish Reversal / Piercing)
    is_piercing = (c_prev < o_prev) and (c > o) and (o < c_prev) and (c >= (o_prev + c_prev) / 2)
    is_strong_red = (c > o) and (pct_chg >= 3.5) and (upper_shadow <= body * 0.35)
    if is_piercing or is_strong_red:
        if "🔥多頭吞噬" not in tags and "🌟晨星反轉" not in tags:
            tags.append("⚡長紅反攻")
            bonus += 30

    # 5. 上升三角形 / 收斂墊高突破 (Ascending Triangle)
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


def render_kline_chart(df, title_label):
    sub = df.tail(60).copy()
    sub["DateStr"] = sub.index.strftime("%Y-%m-%d")
    ma20 = df["Close"].rolling(20).mean().tail(60)
    ma60 = df["Close"].rolling(60).mean().tail(60)
    ma120 = df["Close"].rolling(120).mean().tail(60)
    ma240 = df["Close"].rolling(240).mean().tail(60)

    h60, l60 = float(sub["High"].max()), float(sub["Low"].min())
    swing = h60 - l60
    fib500 = h60 - swing * 0.500
    fib618 = h60 - swing * 0.618
    fib786 = h60 - swing * 0.786

    tags, _ = detect_instant_patterns(df)

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=sub["DateStr"],
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            increasing_line_color="#ef4444",
            increasing_fillcolor="#ef4444",
            decreasing_line_color="#22c55e",
            decreasing_fillcolor="#22c55e",
            name="日K線",
        )
    )
    fig.add_trace(go.Scatter(x=sub["DateStr"], y=ma20, mode="lines", line=dict(color="#f59e0b", width=1.6), name="月線 (20MA)"))
    fig.add_trace(go.Scatter(x=sub["DateStr"], y=ma60, mode="lines", line=dict(color="#3b82f6", width=1.8), name="季線 (60MA)"))
    if not ma120.isna().all():
        fig.add_trace(go.Scatter(x=sub["DateStr"], y=ma120, mode="lines", line=dict(color="#a855f7", width=1.5, dash="dot"), name="半年線 (120MA)"))
    if not ma240.isna().all():
        fig.add_trace(go.Scatter(x=sub["DateStr"], y=ma240, mode="lines", line=dict(color="#64748b", width=1.5, dash="dashdot"), name="年線 (240MA)"))

    if tags:
        last_date = sub["DateStr"].iloc[-1]
        last_low = float(sub["Low"].iloc[-1])
        fig.add_trace(
            go.Scatter(
                x=[last_date],
                y=[last_low * 0.985],
                mode="markers+text",
                marker=dict(symbol="triangle-up", size=14, color="#d97706"),
                text=[" ".join(tags)],
                textposition="bottom center",
                textfont=dict(color="#b45309", size=12, family="Arial Black"),
                name="即時型態訊號",
            )
        )

    for val, label, color in [
        (fib500, f"Fib 0.500 ({fib500:.1f})", "#8b5cf6"),
        (fib618, f"Fib 0.618 ({fib618:.1f})", "#ec4899"),
        (fib786, f"防守 0.786 ({fib786:.1f})", "#6b7280"),
    ]:
        fig.add_hline(y=val, line_dash="dash", line_color=color, line_width=1.1, annotation_text=label, annotation_position="top left")

    st.markdown(f"**📈 {title_label} — 近 60 日 K 線與五線譜 / 黃金分割支撐位階**")
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=460,
        margin=dict(l=20, r=20, t=35, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(type="category", nticks=10),
        yaxis=dict(title="股價 (元)"),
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
        close = df["Close"]
        curr_c, prev_c = float(close.iloc[-1]), float(close.iloc[-2])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        rsi = float(calculate_rsi(close, 14).iloc[-1])
        sub = df.iloc[-lookback_days:]
        h_val, l_val = float(sub["High"].max()), float(sub["Low"].min())
        swing = h_val - l_val
        return {
            "close": curr_c, "diff": curr_c - prev_c, "pct": ((curr_c - prev_c) / prev_c) * 100,
            "ma60": ma60, "rsi": rsi,
            "fib500": h_val - swing * 0.500, "fib618": h_val - swing * 0.618, "fib786": h_val - swing * 0.786,
            "df": df,
        }
    except Exception:
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_official_openapi_list(tech_only=True):
    stock_map = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r_twse = requests.get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", headers=headers, timeout=12)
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
        r_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", headers=headers, timeout=12)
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
    return stock_map


@st.cache_data(ttl=86400, show_spinner=False)
def _fetch_finmind_list(token, tech_only=True):
    if not token:
        return {}
    try:
        res = requests.get(FINMIND_URL, params={"dataset": "TaiwanStockInfo", "token": token}, timeout=15).json()
        if res.get("msg") != "success":
            return {}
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
        return {
            r["stock_id"] + (".TW" if r["type"] == "twse" else ".TWO"): {
                "id": r["stock_id"], "name": r["stock_name"], "industry": r.get("industry_category", "電子科技")
            }
            for _, r in df.iterrows()
        }
    except Exception:
        return {}


def get_tw_stock_list(token, tech_only=True):
    s_map = _fetch_official_openapi_list(tech_only=tech_only)
    if s_map:
        return s_map, "官方證交所/櫃買 OpenAPI"
    s_map = _fetch_finmind_list(token, tech_only=tech_only)
    if s_map:
        return s_map, "FinMind 備援接口"
    return {}, "連線失敗"


@st.cache_data(ttl=3600)
def download_market_data(tickers):
    all_dfs = {}
    batch_size = 200
    bar = st.progress(0, text="下載 14 個月還原日 K 線中（含年線與即時幾何型態掃描）...")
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
def download_backtest_pool(tickers):
    data = yf.download(tickers, period="2y", group_by="ticker", progress=False, threads=True, auto_adjust=True)
    res = {}
    for t in tickers:
        if t in data.columns.get_level_values(0):
            df = data[t].dropna(subset=["Close", "High", "Low", "Open"])
            if len(df) >= 260:
                res[t] = df
    return res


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
    st.header("🎯 三引擎全天候設定")
    only_tech = st.toggle("💻 鎖定電子 / AI / 半導體族群", value=True)
    min_vol = st.number_input("5日均量下限 (張)", 300, 10000, 1000, 100)
    min_price = st.number_input("最低股價 (元)", 10, 200, 20, 5)
    req_inst = st.checkbox("🏦 強制近 5 日三大法人買超 > 0", value=is_bear_market)
    only_pattern = st.checkbox("🕯️ 僅顯示「觸發即時反轉/突破型態」標的", value=False)
    top_each = st.slider("每組顯示檔數 (TOP N)", 3, 10, 5)
    st.divider()
    st.caption(
        "⚡ 即時型態加分制（當天收盤確認）：\n"
        "🔨 破底翻 / 鎚子止跌\n"
        "🔥 多頭吞噬\n"
        "🌟 晨星反轉\n"
        "⚡ 長紅反攻 / 貫穿線\n"
        "📐 上升三角形收斂突破"
    )
    if not FINMIND_TOKEN:
        FINMIND_TOKEN = st.text_input("輸入 FinMind Token (查法人用)", type="password")

st.title("📊 台股 AI 三引擎全天候波段監控看板")

if twii:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🇹🇼 加權指數", f"{twii['close']:,.0f}", f"{twii['diff']:+,.0f} ({twii['pct']:+.2f}%)")
    c2.metric("🛡️ 季線 (60MA)", f"{twii['ma60']:,.0f}", "多頭順風" if not is_bear_market else "空頭防守",
              delta_color="normal" if not is_bear_market else "inverse")
    c3.metric("📐 大盤 Fib 0.500", f"{twii['fib500']:,.0f}")
    c4.metric("📐 大盤 Fib 0.618", f"{twii['fib618']:,.0f}")

    if is_bear_market:
        st.error(
            f"🚨 **大盤空頭防守警報**：加權指數目前位於季線（{twii['ma60']:,.0f}）下方！\n"
            f"* 建議將總持股水位降至 **30% 以下**，已自動將「**🧲 引擎 C：左側超跌急跌低接**」置頂，並優先排序觸發「🔨破底翻 / 🔥多頭吞噬 / ⚡長紅反攻」即時轉折股。"
        )
    else:
        st.success(
            f"🟢 **大盤多頭順風環境**：加權指數穩站季線（{twii['ma60']:,.0f}）之上，三引擎全天候正常運作，依紀律分批布局。"
        )

tab1, tab2, tab3 = st.tabs([
    "🚀 三引擎全天候選股 (含即時型態偵測)",
    "📊 左側低接歷史勝率回測驗證",
    "🔔 自選股階梯支撐監控"
])

with tab1:
    b1, b2 = st.columns(2)
    run_scan = b1.button("🚀 執行三引擎全天候 TOP 掃描", type="primary", use_container_width=True)
    force_refresh = b2.button("🔄 強制更新最新報價", use_container_width=True)
    if force_refresh:
        download_market_data.clear()

    if run_scan or force_refresh or "tri_cached" in st.session_state:
        stock_map, source_label = get_tw_stock_list(FINMIND_TOKEN, tech_only=only_tech)
        if not stock_map:
            st.error("❌ 無法取得台股清單，請稍後再試或檢查網路連線。")
            st.stop()

        st.caption(f"📡 清單來源：{source_label}（共載入 {len(stock_map)} 檔目標股票）")
        market_data = download_market_data(list(stock_map.keys()))
        st.session_state["tri_cached"] = True

        breakouts, rebounds, left_buys = [], [], []
        for t, df in market_data.items():
            if t not in stock_map:
                continue
            close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
            vol_ma5 = float((vol / 1000).rolling(5).mean().iloc[-1])
            curr_v = float(vol.iloc[-1]) / 1000
            curr_c = float(close.iloc[-1])
            if vol_ma5 < min_vol or curr_c < min_price:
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
            info = stock_map[t]

            pat_tags, pat_bonus = detect_instant_patterns(df)
            pat_str = " ".join(pat_tags) if pat_tags else "—"

            # 引擎 A：V6 強勢突破 + 上升三角形加分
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
                trail_ref = max(ma20, curr_c - 2.2 * curr_atr)
                breakouts.append({
                    "ticker": t,
                    "has_pattern": bool(pat_tags),
                    "代號": info["id"], "名稱": f"{info['name']} 🚀突破",
                    "即時型態": pat_str,
                    "技術位階": f"量比 {vol_ratio:.1f}x / RSI {rsi:.0f}",
                    "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                    "建議買點": f"{curr_c*0.995:.1f} ~ {curr_c*1.01:.1f}",
                    "賣點目標": f"{trail_ref:.1f} / {curr_c*1.09:.1f}",
                    "雙重防守": f"{init_stop:.1f}",
                    "sort_key": pat_bonus + vol_ratio * 10
                })

            # 引擎 B：黃金分割＋季線共振低接 + 即時反轉型態加分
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
                        "ticker": t,
                        "has_pattern": bool(pat_tags),
                        "代號": info["id"], "名稱": f"{info['name']} {'🔥共振' if is_conf else '📐低接'}",
                        "即時型態": pat_str,
                        "技術位階": f"{'季線共振' if is_conf else 'Fib回測'} / RSI {rsi:.0f}",
                        "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                        "建議買點": f"{hit_fib*0.99:.1f} ~ {hit_fib*1.005:.1f}",
                        "賣點目標": f"{ma20:.1f} / {h60:.1f}",
                        "雙重防守": f"{dual_stop:.1f}",
                        "sort_key": pat_bonus + (100 if is_conf else 0) + (50 - rsi)
                    })

            # 引擎 C：左側超跌低接（回測黃金參數 + 即時反轉型態優先置頂）
            if swing > 0:
                fib786 = h60 - swing * 0.786
                near_ma120 = abs(curr_c - ma120) / ma120 <= 0.035 or abs(curr_l - ma120) / ma120 <= 0.035
                near_ma240 = (ma240 is not None and not pd.isna(ma240)) and (abs(curr_c - ma240) / ma240 <= 0.035 or abs(curr_l - ma240) / ma240 <= 0.035)
                near_fib786 = abs(curr_c - fib786) / fib786 <= 0.030 or abs(curr_l - fib786) / fib786 <= 0.030

                is_oversold = (rsi <= 30.0) or (ma20_bias <= -0.10)
                is_stabilizing = (curr_c >= l_prev) or (curr_c > curr_o) or ((min(curr_c, curr_o) - curr_l) > abs(curr_c - curr_o) * 0.8)

                if (near_ma120 or near_ma240 or near_fib786) and is_oversold and is_stabilizing:
                    sup_tag = "年線240MA" if near_ma240 else ("半年線120MA" if near_ma120 else "Fib 0.786")
                    hard_stop = curr_c * 0.955
                    target_bounce = min(ma20, curr_c * 1.08)
                    left_buys.append({
                        "ticker": t,
                        "has_pattern": bool(pat_tags),
                        "代號": info["id"], "名稱": f"{info['name']} 🧲{sup_tag}",
                        "即時型態": pat_str,
                        "技術位階": f"RSI {rsi:.0f} / 月乖離 {ma20_bias*100:.1f}%",
                        "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                        "建議買點": f"{curr_c*0.985:.1f} ~ {curr_c:.1f}",
                        "賣點目標": f"{target_bounce:.1f} (月線/+8%)",
                        "雙重防守": f"{hard_stop:.1f} (-4.5%)",
                        "sort_key": pat_bonus * 2 + abs(ma20_bias) * 100 + (40 - rsi)
                    })

        if only_pattern:
            breakouts = [x for x in breakouts if x["has_pattern"]]
            rebounds = [x for x in rebounds if x["has_pattern"]]
            left_buys = [x for x in left_buys if x["has_pattern"]]

        breakouts = sorted(breakouts, key=lambda x: x["sort_key"], reverse=True)[:10]
        rebounds = sorted(rebounds, key=lambda x: x["sort_key"], reverse=True)[:10]
        left_buys = sorted(left_buys, key=lambda x: x["sort_key"], reverse=True)[:10]

        with st.spinner("核對三大法人買賣超中..."):
            for grp in (breakouts, rebounds, left_buys):
                for item in grp:
                    net = check_inst_buy_5d(item["代號"], FINMIND_TOKEN)
                    item["5日法人"] = f"{net:+,}張" if FINMIND_TOKEN else "未設Token"
                    item["_net"] = net

        if req_inst and FINMIND_TOKEN:
            breakouts = [x for x in breakouts if x["_net"] > 0]
            rebounds = [x for x in rebounds if x["_net"] > 0]
            left_buys = [x for x in left_buys if x["_net"] > 0]

        def render_engine_section(card_class, title, desc, data_list):
            st.markdown(
                f'<div class="{card_class}"><p class="engine-title">{title}（符合 {len(data_list[:top_each])} 檔）</p>'
                f'<p class="engine-desc">{desc}</p></div>',
                unsafe_allow_html=True,
            )
            if data_list:
                df_out = pd.DataFrame(data_list[:top_each])[
                    ["代號", "名稱", "即時型態", "5日法人", "技術位階", "現價", "建議買點", "賣點目標", "雙重防守"]
                ]
                st.dataframe(df_out, use_container_width=True, hide_index=True)
            else:
                st.info("今日無符合此策略嚴格條件之標的。")

        if is_bear_market:
            render_engine_section(
                "engine-card-left",
                f"🧲 引擎 C：左側超跌急跌低接 TOP {top_each}（空頭優先置頂）",
                "觸及半年線 / 年線 / Fib 0.786 深幅支撐，符合黃金參數（RSI ≤ 30 或月線負乖離 ≤ -10%），當日出現「🔨破底翻 / 🔥多頭吞噬 / 🌟晨星 / ⚡長紅反攻」自動置頂排序。",
                left_buys,
            )
            render_engine_section(
                "engine-card-rebound",
                f"📉 引擎 B：黃金分割＋季線共振低接 TOP {top_each}",
                "季線維持上揚的多頭格局中，股價回測 Fib 0.500 或 0.618 支撐且 RSI ≤ 44 止穩。",
                rebounds,
            )
            render_engine_section(
                "engine-card",
                f"🚀 引擎 A：V6 強勢順勢突破 TOP {top_each}",
                "均線多頭排列、季線乖離 ≤ 20%、6 日箱型整理後帶量突破 20 日高點（若具「📐上升三角」收斂突破特徵優先排序）。",
                breakouts,
            )
        else:
            render_engine_section(
                "engine-card",
                f"🚀 引擎 A：V6 強勢順勢突破 TOP {top_each}",
                "均線多頭排列、季線乖離 ≤ 20%、6 日箱型整理後帶量突破 20 日高點（若具「📐上升三角」收斂突破特徵優先排序）。",
                breakouts,
            )
            render_engine_section(
                "engine-card-rebound",
                f"📉 引擎 B：黃金分割＋季線共振低接 TOP {top_each}",
                "季線維持上揚的多頭格局中，股價回測 Fib 0.500 或 0.618 支撐且 RSI ≤ 44 止穩。",
                rebounds,
            )
            render_engine_section(
                "engine-card-left",
                f"🧲 引擎 C：左側超跌急跌低接 TOP {top_each}",
                "觸及半年線 / 年線 / Fib 0.786 深幅支撐，符合黃金參數（RSI ≤ 30 或月線負乖離 ≤ -10%），當日出現「🔨破底翻 / 🔥多頭吞噬 / 🌟晨星 / ⚡長紅反攻」自動置頂排序。",
                left_buys,
            )

        all_candidates = left_buys[:top_each] + rebounds[:top_each] + breakouts[:top_each] if is_bear_market else (
            breakouts[:top_each] + rebounds[:top_each] + left_buys[:top_each]
        )
        if all_candidates:
            st.divider()
            st.subheader("🕯️ 篩選標的 K 線與五線譜 / 即時型態標記預覽")
            options = {f"{item['代號']} {item['名稱']} ({item['即時型態']}) — 現價 {item['現價']}": item["ticker"] for item in all_candidates}
            selected_label = st.selectbox("選擇要檢視技術線圖的標的：", list(options.keys()))
            sel_ticker = options[selected_label]
            if sel_ticker in market_data:
                render_kline_chart(market_data[sel_ticker], selected_label)

with tab2:
    st.subheader("📊 左側低接策略 — 過去 2 年歷史勝率回測驗證")
    st.caption("回測標的池：40 檔台股具代表性上市櫃電子權值與中小型成長股｜已扣除台股來回手續費與證交稅共 0.585%")

    bc1, bc2, bc3 = st.columns(3)
    bt_mode = bc1.selectbox("策略參數模式", ["黃金定案版 (半年線/年線/Fib786)", "黃金版＋即時反轉型態(破底翻/吞噬/長紅)", "保守版 (僅限年線240MA＋量縮)"])
    bt_rsi = bc2.slider("RSI 超賣門檻 (≤)", 20, 45, 30 if "黃金" in bt_mode else 32)
    bt_bias = bc3.slider("月線負乖離門檻 (%)", 4.0, 15.0, 10.0, 0.5)

    bc4, bc5 = st.columns(2)
    bt_tp = bc4.slider("反彈停利上限 (%) (或觸及月線即停利)", 4.0, 15.0, 8.0, 0.5)
    bt_sl = bc5.slider("硬停損防守 (%)", 3.0, 10.0, 4.5, 0.5)

    if st.button("🚀 開始執行 2 年歷史數據回測", type="primary", use_container_width=True):
        with st.spinner("下載 40 檔代表股 2 年還原歷史 K 線並模擬交易中（約 15~25 秒）..."):
            pool_data = download_backtest_pool(BACKTEST_POOL)
            twii_df = twii["df"] if twii and "df" in twii else None
            twii_ma60_map = {}
            if twii_df is not None:
                t_close = twii_df["Close"]
                t_ma60 = t_close.rolling(60).mean()
                for dt_idx in twii_df.index:
                    if not pd.isna(t_ma60.loc[dt_idx]):
                        twii_ma60_map[dt_idx.strftime("%Y-%m-%d")] = bool(t_close.loc[dt_idx] >= t_ma60.loc[dt_idx])

            trades = []
            cost_rate = 0.00585

            for ticker, df in pool_data.items():
                close = df["Close"].values
                high = df["High"].values
                low = df["Low"].values
                open_p = df["Open"].values
                vol = df["Volume"].values
                dates = df.index

                ma20 = df["Close"].rolling(20).mean().values
                ma120 = df["Close"].rolling(120).mean().values
                ma240 = df["Close"].rolling(240).mean().values
                rsi_arr = calculate_rsi(df["Close"], 14).values
                vol_ma5 = df["Volume"].rolling(5).mean().values

                i = 245
                while i < len(df) - 16:
                    c = close[i]
                    l_val = low[i]
                    h_val = high[i]
                    o_val = open_p[i]
                    m20 = ma20[i]
                    m120 = ma120[i]
                    m240 = ma240[i]
                    r_val = rsi_arr[i]
                    v_ma5 = vol_ma5[i]

                    if pd.isna(m240) or pd.isna(r_val) or m20 <= 0:
                        i += 1
                        continue

                    h60 = high[i - 59:i + 1].max()
                    l60 = low[i - 59:i + 1].min()
                    swing = h60 - l60
                    fib786 = h60 - swing * 0.786 if swing > 0 else 0

                    near_ma240 = abs(c - m240) / m240 <= 0.035 or abs(l_val - m240) / m240 <= 0.035
                    near_ma120 = abs(c - m120) / m120 <= 0.035 or abs(l_val - m120) / m120 <= 0.035
                    near_fib786 = fib786 > 0 and (abs(c - fib786) / fib786 <= 0.030 or abs(l_val - fib786) / fib786 <= 0.030)

                    support_ok = near_ma240 if "保守版" in bt_mode else (near_ma240 or near_ma120 or near_fib786)
                    ma20_bias = (c - m20) / m20
                    oversold_ok = (r_val <= bt_rsi) or (ma20_bias <= -(bt_bias / 100.0))
                    stab_ok = (c >= low[i - 1]) or (c > o_val) or ((min(c, o_val) - l_val) > abs(c - o_val) * 0.8)
                    vol_ok = (vol[i] <= v_ma5 * 0.85) if "保守版" in bt_mode else True

                    pattern_ok = True
                    if "即時反轉型態" in bt_mode:
                        body = abs(c - o_val)
                        lower_sh = min(c, o_val) - l_val
                        upper_sh = h_val - max(c, o_val)
                        pct_c = (c - close[i - 1]) / close[i - 1] * 100 if close[i - 1] > 0 else 0
                        is_ham = (lower_sh >= max(body, c * 0.003) * 1.5) and (upper_sh <= lower_sh * 0.4)
                        is_spr = (l_val < low[i - 5:i].min()) and (c > low[i - 5:i].min())
                        is_eng = (close[i - 1] < open_p[i - 1]) and (c > o_val) and (o_val <= close[i - 1] * 1.003) and (c >= open_p[i - 1])
                        is_red = (c > o_val) and (pct_c >= 3.5) and (upper_sh <= body * 0.35)
                        pattern_ok = is_ham or is_spr or is_eng or is_red

                    if support_ok and oversold_ok and stab_ok and vol_ok and pattern_ok:
                        entry_price = c
                        entry_date = dates[i].strftime("%Y-%m-%d")
                        is_bull = twii_ma60_map.get(entry_date, True)
                        exit_price = close[i + 15]
                        hold_days = 15
                        exit_reason = "時間停損(15日)"

                        for d in range(1, 16):
                            fut_h = high[i + d]
                            fut_l = low[i + d]
                            fut_m20 = ma20[i + d]

                            if fut_l <= entry_price * (1 - bt_sl / 100.0):
                                exit_price = entry_price * (1 - bt_sl / 100.0)
                                hold_days = d
                                exit_reason = "觸及硬停損"
                                break
                            if fut_h >= entry_price * (1 + bt_tp / 100.0):
                                exit_price = entry_price * (1 + bt_tp / 100.0)
                                hold_days = d
                                exit_reason = "達停利上限"
                                break
                            if fut_h >= fut_m20 and fut_m20 > entry_price * 1.015:
                                exit_price = fut_m20
                                hold_days = d
                                exit_reason = "反彈觸及月線"
                                break

                        net_ret = ((exit_price - entry_price) / entry_price - cost_rate) * 100
                        trades.append({
                            "日期": entry_date,
                            "代號": ticker.replace(".TW", "").replace(".TWO", ""),
                            "大盤環境": "多頭(季線上)" if is_bull else "空頭(季線下)",
                            "進場價": round(entry_price, 1),
                            "出場價": round(exit_price, 1),
                            "持有天數": hold_days,
                            "出場原因": exit_reason,
                            "淨報酬(%)": round(net_ret, 2),
                            "是否獲利": net_ret > 0
                        })
                        i += hold_days
                    else:
                        i += 1

            if trades:
                df_tr = pd.DataFrame(trades)
                total_cnt = len(df_tr)
                win_rate = df_tr["是否獲利"].mean() * 100
                avg_ret = df_tr["淨報酬(%)"].mean()
                wins = df_tr[df_tr["淨報酬(%)"] > 0]["淨報酬(%)"]
                losses = df_tr[df_tr["淨報酬(%)"] <= 0]["淨報酬(%)"]
                payoff = (wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and losses.mean() != 0) else 0

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("總觸發交易次數", f"{total_cnt} 次")
                m2.metric("扣除成本後總勝率", f"{win_rate:.1f}%")
                m3.metric("平均單筆淨報酬", f"{avg_ret:+.2f}%")
                m4.metric("賺賠比 (平均賺/平均賠)", f"{payoff:.2f} 倍")

                st.markdown("#### 🔍 多頭 vs 空頭環境績效拆解（檢視目前大盤季線下表現）")
                env_summary = df_tr.groupby("大盤環境").agg(
                    交易次數=("淨報酬(%)", "count"),
                    勝率_pct=("是否獲利", lambda x: round(x.mean() * 100, 1)),
                    平均淨報酬_pct=("淨報酬(%)", lambda x: round(x.mean(), 2)),
                    平均持有天數=("持有天數", lambda x: round(x.mean(), 1))
                ).reset_index().rename(columns={"勝率_pct": "勝率 (%)", "平均淨報酬_pct": "平均淨報酬 (%)"})
                st.dataframe(env_summary, use_container_width=True, hide_index=True)

                st.markdown("#### 📋 最近 20 筆歷史模擬交易明細")
                st.dataframe(df_tr.sort_values("日期", ascending=False).head(20), use_container_width=True, hide_index=True)
            else:
                st.warning("在目前設定的嚴格參數下，過去 2 年無觸發任何交易，請適度放寬 RSI 或負乖離門檻。")

with tab3:
    st.subheader("🔔 自選股階梯支撐與雙重防守速查")
    col_watch_left, col_watch_right = st.columns([1.15, 1])

    with col_watch_left:
        st.caption("直接點擊表格編輯代號或輸入買進成本，系統將自動試算損益與五線譜支撐：")
        edited_df = st.data_editor(pd.DataFrame(DEFAULT_HOLDINGS), num_rows="dynamic", use_container_width=True, hide_index=True)
        rows_out = []
        watch_dfs = {}
        for _, r in edited_df.iterrows():
            code = str(r.get("代號", "")).strip()
            cost = float(r.get("買進成本") or 0.0)
            if not code:
                continue
            df = fetch_single_stock_history(code)
            if df.empty or len(df) < 60:
                continue
            watch_dfs[code] = df
            curr_c = float(df["Close"].iloc[-1])
            ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
            ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
            h60, l60 = float(df["High"].iloc[-60:].max()), float(df["Low"].iloc[-60:].min())
            swing = h60 - l60
            pnl_str = f"{((curr_c - cost) / cost * 100):+.2f}%" if cost > 0 else "—"
            pat_tags, _ = detect_instant_patterns(df)
            rows_out.append({
                "代號": code, "現價": f"{curr_c:.1f}", "即時型態": " ".join(pat_tags) if pat_tags else "—",
                "未實現損益": pnl_str, "月線": f"{ma20:.1f}", "季線": f"{ma60:.1f}",
                "Fib 0.500": f"{h60 - swing*0.5:.1f}", "Fib 0.618": f"{h60 - swing*0.618:.1f}", "防守 0.786": f"{h60 - swing*0.786:.1f}"
            })
        if rows_out:
            st.dataframe(pd.DataFrame(rows_out), use_container_width=True, hide_index=True)

    with col_watch_right:
        if watch_dfs:
            sel_watch = st.selectbox("選擇要檢視線圖的自選股：", list(watch_dfs.keys()))
            render_kline_chart(watch_dfs[sel_watch], f"自選股 {sel_watch}")
