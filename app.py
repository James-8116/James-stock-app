import os
import time
import urllib3
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta, timezone

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

st.set_page_config(page_title="台股 AI 雙策略波段監控看板", page_icon="📊", layout="wide")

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

TECH_CODES = {"24", "25", "26", "27", "28", "29", "30", "31"}
TECH_INDUSTRIES = {
    "半導體業", "電腦及週邊設備業", "電子零組件業", "光電業",
    "通信網路業", "電子通路業", "資訊服務業", "其他電子業"
}

DEFAULT_HOLDINGS = [
    {"代號": "2330", "買進成本": 0.0},
    {"代號": "2303", "買進成本": 0.0},
]

# 回測代表性台股標的池（涵蓋晶圓代工、IC設計、AI伺服器、零組件、光電、網通等 40 檔核心電子股）
BACKTEST_UNIVERSE = [
    "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2382.TW", "3711.TW", "2303.TW", "3034.TW",
    "3008.TW", "2357.TW", "3231.TW", "2379.TW", "2345.TW", "3017.TW", "2327.TW", "6669.TW",
    "3661.TW", "3533.TW", "2395.TW", "2408.TW", "3443.TW", "3037.TW", "2376.TW", "2383.TW",
    "6239.TW", "3044.TW", "2344.TW", "2449.TW", "4958.TW", "2356.TW", "5483.TWO", "6488.TWO",
    "8069.TWO", "5347.TWO", "3293.TWO", "5274.TWO", "3529.TWO", "6147.TWO", "3105.TWO", "8299.TWO"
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


def plot_stock_kline(df, title_label):
    """繪製近 60 日台股紅漲綠跌 K 線圖、月/季/半年/年均線與黃金分割支撐位"""
    sub = df.tail(65).copy()
    sub["MA20"] = df["Close"].rolling(20).mean().tail(65)
    sub["MA60"] = df["Close"].rolling(60).mean().tail(65)
    sub["MA120"] = df["Close"].rolling(120).mean().tail(65)
    sub["MA240"] = df["Close"].rolling(240).mean().tail(65)

    h60 = float(df["High"].iloc[-60:].max())
    l60 = float(df["Low"].iloc[-60:].min())
    swing = h60 - l60
    fib500 = h60 - swing * 0.500
    fib618 = h60 - swing * 0.618
    fib786 = h60 - swing * 0.786

    dates_str = [d.strftime("%Y-%m-%d") for d in sub.index]

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=dates_str,
        open=sub["Open"],
        high=sub["High"],
        low=sub["Low"],
        close=sub["Close"],
        name="日K線",
        increasing_line_color="#ef5350",
        increasing_fillcolor="#ef5350",
        decreasing_line_color="#26a69a",
        decreasing_fillcolor="#26a69a",
    ))

    fig.add_trace(go.Scatter(
        x=dates_str, y=sub["MA20"], mode="lines", name="月線 (20MA)",
        line=dict(color="#ffa726", width=1.6)
    ))

    fig.add_trace(go.Scatter(
        x=dates_str, y=sub["MA60"], mode="lines", name="季線 (60MA)",
        line=dict(color="#42a5f5", width=2.0)
    ))

    if sub["MA120"].notna().any():
        fig.add_trace(go.Scatter(
            x=dates_str, y=sub["MA120"], mode="lines", name="半年線 (120MA)",
            line=dict(color="#9c27b0", width=1.4, dash="dot")
        ))

    if sub["MA240"].notna().any():
        fig.add_trace(go.Scatter(
            x=dates_str, y=sub["MA240"], mode="lines", name="年線 (240MA)",
            line=dict(color="#607d8b", width=1.6, dash="dashdot")
        ))

    fib_levels = [
        (fib500, f"Fib 0.500 ({fib500:.1f})", "#ab47bc"),
        (fib618, f"Fib 0.618 ({fib618:.1f})", "#ec407a"),
        (fib786, f"防守 0.786 ({fib786:.1f})", "#78909c"),
    ]
    for val, label, color in fib_levels:
        fig.add_hline(
            y=val,
            line_dash="dash",
            line_color=color,
            line_width=1.2,
            annotation_text=label,
            annotation_position="top left",
            annotation_font_color=color,
        )

    st.markdown(f"**📈 {title_label} — 近 60 日 K 線與均線/黃金分割支撐位階**")
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=460,
        margin=dict(l=20, r=20, t=40, b=20),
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
        }
    except Exception:
        return None


@st.cache_data(ttl=86400)
def _fetch_official_tw_stocks(tech_only=True):
    stock_map = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r_twse = requests.get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", headers=headers, timeout=15, verify=False)
        if r_twse.status_code == 200:
            for item in r_twse.json():
                sid = str(item.get("公司代號", "")).strip()
                name = str(item.get("公司簡稱", "")).strip()
                ind = str(item.get("產業別", "")).strip()
                if len(sid) == 4 and sid.isdigit():
                    if not tech_only or (ind in TECH_CODES or ind in TECH_INDUSTRIES):
                        stock_map[f"{sid}.TW"] = {"id": sid, "name": name, "industry": ind or "上市電子"}
    except Exception:
        pass

    try:
        r_tpex = requests.get("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O", headers=headers, timeout=15, verify=False)
        if r_tpex.status_code == 200:
            for item in r_tpex.json():
                sid = str(item.get("SecuritiesCompanyCode", "")).strip()
                name = str(item.get("CompanyAbbreviation", "")).strip()
                ind = str(item.get("SecuritiesIndustryCode", "")).strip()
                if len(sid) == 4 and sid.isdigit():
                    if not tech_only or (ind in TECH_CODES or ind in TECH_INDUSTRIES):
                        stock_map[f"{sid}.TWO"] = {"id": sid, "name": name, "industry": ind or "上櫃電子"}
    except Exception:
        pass

    if not stock_map:
        raise RuntimeError("Official OpenAPI returned empty")
    return stock_map


@st.cache_data(ttl=86400)
def _fetch_finmind_tw_stocks(token, tech_only=True):
    if not token:
        raise RuntimeError("No FinMind token")
    res = requests.get(FINMIND_URL, params={"dataset": "TaiwanStockInfo", "token": token}, timeout=15).json()
    if res.get("msg") != "success" or not res.get("data"):
        raise RuntimeError(f"FinMind error: {res.get('msg')}")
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
    result = {
        r["stock_id"] + (".TW" if r["type"] == "twse" else ".TWO"): {
            "id": r["stock_id"], "name": r["stock_name"], "industry": r.get("industry_category", "電子科技")
        }
        for _, r in df.iterrows()
    }
    if not result:
        raise RuntimeError("FinMind filtered list empty")
    return result


def get_tw_stock_list(token, tech_only=True):
    try:
        return _fetch_official_tw_stocks(tech_only=tech_only), "官方證交所/櫃買 OpenAPI"
    except Exception:
        pass
    try:
        return _fetch_finmind_tw_stocks(token, tech_only=tech_only), "FinMind 備援接口"
    except Exception as e:
        return {}, str(e)


@st.cache_data(ttl=3600)
def download_market_data(tickers):
    all_dfs = {}
    batch_size = 200
    bar = st.progress(0, text="下載 1.5 年還原日 K 線中（含年線計算）...")
    total = (len(tickers) + batch_size - 1) // batch_size
    for idx, i in enumerate(range(0, len(tickers), batch_size)):
        batch = tickers[i:i + batch_size]
        try:
            data = yf.download(batch, period="18mo", group_by="ticker", progress=False, threads=True, auto_adjust=True)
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
    df = yf.download(f"{code}.TW", period="15mo", progress=False, auto_adjust=True)
    if df.empty:
        df = yf.download(f"{code}.TWO", period="15mo", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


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


@st.cache_data(ttl=3600)
def run_left_side_backtest(rsi_limit, bias_limit, tp_pct, sl_pct, hold_days, mode_name):
    """回測積極版與保守版左側低接策略在過去 2 年台股（分多頭/空頭環境）的真實勝率與報酬"""
    twii_df = yf.download("^TWII", period="3y", progress=False, auto_adjust=True)
    if isinstance(twii_df.columns, pd.MultiIndex):
        twii_df.columns = twii_df.columns.get_level_values(0)
    twii_df["MA60"] = twii_df["Close"].rolling(60).mean()
    twii_bull_map = (twii_df["Close"] >= twii_df["MA60"]).to_dict()

    raw = yf.download(BACKTEST_UNIVERSE, period="3y", group_by="ticker", progress=False, threads=True, auto_adjust=True)
    trades = []
    fee_cost = 0.00585  # 台股來回手續費 + 證交稅 0.585%

    for t in BACKTEST_UNIVERSE:
        if t not in raw.columns.get_level_values(0):
            continue
        df = raw[t].dropna(subset=["Close", "Volume"]).copy()
        if len(df) < 300:
            continue

        df["MA20"] = df["Close"].rolling(20).mean()
        df["MA120"] = df["Close"].rolling(120).mean()
        df["MA240"] = df["Close"].rolling(240).mean()
        df["RSI"] = calculate_rsi(df["Close"], 14)
        df["H60"] = df["High"].rolling(60).max()
        df["L60"] = df["Low"].rolling(60).min()
        df["Fib786"] = df["H60"] - (df["H60"] - df["L60"]) * 0.786
        df["VolMA5"] = df["Volume"].rolling(5).mean()

        # 只回測近 2 年（約 500 個交易日），確保前方有 240 日均線暖機
        start_idx = max(250, len(df) - 500)
        cooldown_until = -1

        for i in range(start_idx, len(df) - hold_days - 1):
            if i <= cooldown_until:
                continue

            row = df.iloc[i]
            prev = df.iloc[i - 1]
            c, o, l = float(row["Close"]), float(row["Open"]), float(row["Low"])
            ma20, ma120, ma240 = float(row["MA20"]), float(row["MA120"]), float(row["MA240"])
            rsi, fib786 = float(row["RSI"]), float(row["Fib786"])
            if pd.isna(ma240) or pd.isna(rsi) or ma20 <= 0:
                continue

            bias20 = (c - ma20) / ma20 * 100
            is_oversold = (rsi <= rsi_limit) or (bias20 <= -abs(bias_limit))

            # 支撐判斷：積極版包含半年線(120MA)、年線(240MA)或 Fib 0.786；保守版僅限年線(240MA)
            near_ma240 = abs(c - ma240) / ma240 <= 0.035 or abs(l - ma240) / ma240 <= 0.035
            near_ma120 = abs(c - ma120) / ma120 <= 0.035 or abs(l - ma120) / ma120 <= 0.035
            near_fib786 = fib786 > 0 and (abs(c - fib786) / fib786 <= 0.03 or abs(l - fib786) / fib786 <= 0.03)

            if mode_name == "保守版":
                hit_support = near_ma240 and (float(row["Volume"]) < float(row["VolMA5"]) * 0.85)
            else:
                hit_support = near_ma120 or near_ma240 or near_fib786

            # 初步止穩 K 線（收紅或未跌破前日低點或下影線）
            stabilized = (c >= o) or (c >= float(prev["Low"])) or ((min(c, o) - l) > abs(c - o) * 0.8)

            if is_oversold and hit_support and stabilized:
                entry_price = c
                exit_price = float(df.iloc[i + hold_days]["Close"])
                exit_reason = "時間到期"
                actual_days = hold_days

                for d in range(1, hold_days + 1):
                    fut = df.iloc[i + d]
                    f_h, f_l, f_c = float(fut["High"]), float(fut["Low"]), float(fut["Close"])
                    f_ma20 = float(fut["MA20"])

                    # 觸發硬停損
                    if f_l <= entry_price * (1 - sl_pct / 100):
                        exit_price = entry_price * (1 - sl_pct / 100)
                        exit_reason = "硬停損"
                        actual_days = d
                        break
                    # 觸發停利（達目標漲幅或反彈碰觸月線）
                    if f_h >= entry_price * (1 + tp_pct / 100) or f_h >= f_ma20:
                        target_p = min(entry_price * (1 + tp_pct / 100), max(f_ma20, entry_price * 1.015))
                        exit_price = min(f_h, target_p)
                        exit_reason = "反彈停利"
                        actual_days = d
                        break

                net_ret = ((exit_price - entry_price) / entry_price - fee_cost) * 100
                trade_date = df.index[i]
                is_bull = twii_bull_map.get(trade_date, True)
                trades.append({
                    "日期": trade_date.strftime("%Y-%m-%d"),
                    "代號": t.replace(".TW", "").replace(".TWO", ""),
                    "大盤環境": "多頭(季線上)" if is_bull else "空頭(季線下)",
                    "進場價": round(entry_price, 1),
                    "出場價": round(exit_price, 1),
                    "持有天數": actual_days,
                    "出場原因": exit_reason,
                    "淨報酬(%)": round(net_ret, 2),
                    "是否獲利": net_ret > 0
                })
                cooldown_until = i + actual_days  # 同一檔股票持有期間不重複進場

    return pd.DataFrame(trades)


twii = get_twii_status(60)
is_bear_market = bool(twii and twii["close"] < twii["ma60"])

with st.sidebar:
    st.header("🎯 三引擎選股設定")
    only_tech = st.toggle("💻 鎖定電子 / AI / 半導體族群", value=True)
    min_vol = st.number_input("5日均量下限 (張)", 300, 10000, 1000, 100)
    min_price = st.number_input("最低股價 (元)", 10, 200, 20, 5)
    req_inst = st.checkbox("🏦 強制近 5 日三大法人買超 > 0", value=is_bear_market)
    top_each = st.slider("每組顯示檔數 (TOP N)", 3, 10, 5)
    st.divider()
    if not FINMIND_TOKEN:
        FINMIND_TOKEN = st.text_input("輸入 FinMind Token (選填，用於查法人買賣超)", type="password")

st.title("📊 台股 AI 三策略全天候選股與回測看板")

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
            f"* 建議將總持股水位降至 **30% 以下**，嚴格執行停損。\n"
            f"* 空頭環境下「突破策略」勝率較低，建議優先觀察 **引擎 B（季線共振）** 與 **引擎 C（積極左側急跌低接）**。"
        )
    else:
        st.success(
            f"🟢 **大盤多頭順風環境**：加權指數穩站季線（{twii['ma60']:,.0f}）之上，三引擎策略可依紀律分批布局。"
        )

tab1, tab2, tab3 = st.tabs([
    "🚀 三引擎全天候選股 (突破 / 共振 / 左側低接)",
    "📊 左側低接歷史勝率回測驗證",
    "🔔 自選股階梯支撐監控"
])

with tab1:
    b1, b2 = st.columns(2)
    run_scan = b1.button("🚀 執行三引擎全天候掃描", type="primary", use_container_width=True)
    force_refresh = b2.button("🔄 強制更新最新報價", use_container_width=True)
    if force_refresh:
        download_market_data.clear()
        _fetch_official_tw_stocks.clear()
        _fetch_finmind_tw_stocks.clear()

    if run_scan or force_refresh or "dual_cached" in st.session_state:
        stock_map, source_msg = get_tw_stock_list(FINMIND_TOKEN, tech_only=only_tech)
        if not stock_map:
            st.error(f"❌ 無法取得台股清單（原因：{source_msg}）。請稍後再試或檢查網路連線。")
            st.stop()

        st.caption(f"📡 清單來源：{source_msg}（共載入 {len(stock_map)} 檔目標股票）")
        market_data = download_market_data(list(stock_map.keys()))
        st.session_state["dual_cached"] = True

        breakouts, rebounds, left_dips = [], [], []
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
            ma240_s = close.rolling(240).mean()
            ma240 = float(ma240_s.iloc[-1]) if len(df) >= 240 and pd.notna(ma240_s.iloc[-1]) else 0.0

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
            ma20_bias_pct = (curr_c - ma20) / ma20 * 100
            info = stock_map[t]

            # 引擎 A：V6 強勢順勢突破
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
                    "ticker": t, "代號": info["id"], "名稱": f"{info['name']} 🚀突破",
                    "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                    "建議買點": f"{curr_c*0.995:.1f}~{curr_c*1.01:.1f}",
                    "賣點目標": f"{trail_ref:.1f} / {curr_c*1.09:.1f}",
                    "雙重防守": f"{init_stop:.1f}", "sort_key": vol_ratio
                })

            # 引擎 B：黃金分割＋季線共振低接（多頭回檔）
            h60, l60 = float(high.iloc[-60:].max()), float(low.iloc[-60:].min())
            swing = h60 - l60
            fib500 = h60 - swing * 0.500 if swing > 0 else 0
            fib618 = h60 - swing * 0.618 if swing > 0 else 0
            fib786 = h60 - swing * 0.786 if swing > 0 else 0

            if swing > 0 and (ma60 > ma60_20d_ago):
                hit_fib = fib618 if (abs(curr_c - fib618)/fib618 <= 0.025 or abs(curr_l - fib618)/fib618 <= 0.025) else (
                          fib500 if (abs(curr_c - fib500)/fib500 <= 0.025 or abs(curr_l - fib500)/fib500 <= 0.025) else None)
                if hit_fib and (rsi <= 44) and (rsi >= prev_rsi - 1.0 or (min(curr_c, curr_o) - curr_l) > abs(curr_c - curr_o) * 0.7):
                    is_conf = abs(hit_fib - ma60) / ma60 <= 0.025
                    dual_stop = max(fib786, curr_c * 0.945)
                    rebounds.append({
                        "ticker": t, "代號": info["id"], "名稱": f"{info['name']} {'🔥共振' if is_conf else '📐低接'}",
                        "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                        "建議買點": f"{hit_fib*0.99:.1f}~{hit_fib*1.005:.1f}",
                        "賣點目標": f"{ma20:.1f} / {h60:.1f}",
                        "雙重防守": f"{dual_stop:.1f}", "sort_key": (100 if is_conf else 0) + (50 - rsi)
                    })

            # 引擎 C：積極版左側急跌低接（回測半年線/年線/Fib0.786 + 超賣 + 止穩訊號）
            near_ma120 = ma120 > 0 and (abs(curr_c - ma120) / ma120 <= 0.035 or abs(curr_l - ma120) / ma120 <= 0.035)
            near_ma240 = ma240 > 0 and (abs(curr_c - ma240) / ma240 <= 0.035 or abs(curr_l - ma240) / ma240 <= 0.035)
            near_fib786 = fib786 > 0 and (abs(curr_c - fib786) / fib786 <= 0.03 or abs(curr_l - fib786) / fib786 <= 0.03)
            is_oversold = (rsi <= 38) or (ma20_bias_pct <= -7.0)
            stabilized = (curr_c >= curr_o) or (curr_c >= l_prev) or ((min(curr_c, curr_o) - curr_l) > abs(curr_c - curr_o) * 0.8)

            if is_oversold and (near_ma120 or near_ma240 or near_fib786) and stabilized:
                sup_tag = "年線" if near_ma240 else ("半年線" if near_ma120 else "Fib786")
                sup_price = ma240 if near_ma240 else (ma120 if near_ma120 else fib786)
                stop_p = min(sup_price * 0.96, curr_c * 0.945)
                left_dips.append({
                    "ticker": t, "代號": info["id"], "名稱": f"{info['name']} 🧲{sup_tag}",
                    "現價": f"{curr_c:.1f} ({pct_chg:+.1f}%)",
                    "超賣指標": f"RSI {rsi:.0f} / 乖離{ma20_bias_pct:.1f}%",
                    "左側分批買點": f"{sup_price*0.985:.1f}~{curr_c:.1f}",
                    "反彈目標(月線)": f"{ma20:.1f} (+{((ma20-curr_c)/curr_c*100):.1f}%)",
                    "硬停損防守": f"{stop_p:.1f}",
                    "sort_key": (45 - rsi) + abs(ma20_bias_pct)
                })

        breakouts = sorted(breakouts, key=lambda x: x["sort_key"], reverse=True)[:10]
        rebounds = sorted(rebounds, key=lambda x: x["sort_key"], reverse=True)[:10]
        left_dips = sorted(left_dips, key=lambda x: x["sort_key"], reverse=True)[:10]

        with st.spinner("核對三大法人買賣超中..."):
            for grp in (breakouts, rebounds, left_dips):
                for item in grp:
                    if FINMIND_TOKEN:
                        net = check_inst_buy_5d(item["代號"], FINMIND_TOKEN)
                        item["5日法人"] = f"{net:+,}張"
                        item["_net"] = net
                    else:
                        item["5日法人"] = "未設Token"
                        item["_net"] = 0

        if req_inst and FINMIND_TOKEN:
            breakouts = [x for x in breakouts if x["_net"] > 0]
            rebounds = [x for x in rebounds if x["_net"] > 0]
            left_dips = [x for x in left_dips if x["_net"] > 0]

        top_b = breakouts[:top_each]
        top_r = rebounds[:top_each]
        top_l = left_dips[:top_each]

        # 若大盤處於空頭防守期，把左側低接放在最上方醒目顯示
        if is_bear_market:
            st.subheader(f"🧲 引擎 C：積極左側急跌低接 TOP {top_each}（空頭防守期主力參考）")
            if top_l:
                df_l = pd.DataFrame(top_l)[["代號", "名稱", "5日法人", "現價", "超賣指標", "左側分批買點", "反彈目標(月線)", "硬停損防守"]]
                st.dataframe(df_l, use_container_width=True, hide_index=True)
            else:
                st.info("今日無符合積極左側低接條件之標的。")
            st.divider()

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader(f"🚀 引擎 A：V6 強勢突破 TOP {top_each}")
            if top_b:
                df_b = pd.DataFrame(top_b)[["代號", "名稱", "5日法人", "現價", "建議買點", "賣點目標", "雙重防守"]]
                st.dataframe(df_b, use_container_width=True, hide_index=True)
            else:
                st.info("今日無符合 V6 嚴格突破條件之標的。")

        with col_right:
            st.subheader(f"📉 引擎 B：黃金分割＋季線共振 TOP {top_each}")
            if top_r:
                df_r = pd.DataFrame(top_r)[["代號", "名稱", "5日法人", "現價", "建議買點", "賣點目標", "雙重防守"]]
                st.dataframe(df_r, use_container_width=True, hide_index=True)
            else:
                st.info("今日無符合黃金分割止跌共振之標的。")

        if not is_bear_market:
            st.divider()
            st.subheader(f"🧲 引擎 C：積極左側急跌低接 TOP {top_each}")
            if top_l:
                df_l = pd.DataFrame(top_l)[["代號", "名稱", "5日法人", "現價", "超賣指標", "左側分批買點", "反彈目標(月線)", "硬停損防守"]]
                st.dataframe(df_l, use_container_width=True, hide_index=True)
            else:
                st.info("今日無符合積極左側低接條件之標的。")

        # 個股 K 線圖預覽區（整合三引擎所有候選股）
        candidates = top_l + top_b + top_r if is_bear_market else top_b + top_r + top_l
        if candidates:
            st.divider()
            st.subheader("🕯️ 篩選標的 K 線與均線 / 黃金分割位階預覽")
            option_map = {f"{item['代號']} {item['名稱']} — 現價 {item['現價']}": item["ticker"] for item in candidates}
            selected_label = st.selectbox("選擇要檢視技術線圖的標的：", list(option_map.keys()))
            selected_ticker = option_map[selected_label]
            if selected_ticker in market_data:
                plot_stock_kline(market_data[selected_ticker], selected_label)

with tab2:
    st.subheader("📊 左側低接策略 — 過去 2 年歷史勝率回測驗證")
    st.caption("回測標的池：40 檔台股具代表性上市櫃電子權值與中小型成長股｜已扣除台股來回手續費與證交稅共 0.585%")

    rc1, rc2, rc3, rc4 = st.columns(4)
    bt_mode = rc1.selectbox("策略參數模式", ["積極版 (半年線/年線/Fib786)", "保守版 (僅年線+量縮)"])
    bt_rsi = rc2.slider("RSI 超賣門檻 (≤)", 25, 45, 38 if "積極" in bt_mode else 32)
    bt_bias = rc3.slider("月線負乖離門檻 (%)", 4.0, 15.0, 7.0 if "積極" in bt_mode else 10.0, 0.5)
    bt_hold = rc4.slider("最長持有天數 (時間停損)", 5, 25, 15)

    rc5, rc6 = st.columns(2)
    bt_tp = rc5.slider("反彈停利上限 (%)（或觸及月線即停利）", 4.0, 15.0, 8.0, 0.5)
    bt_sl = rc6.slider("硬停損防守 (%)", 3.0, 10.0, 5.5, 0.5)

    if st.button("🧪 開始執行 2 年歷史數據回測", type="primary", use_container_width=True):
        mode_key = "保守版" if "保守" in bt_mode else "積極版"
        with st.spinner("正在下載 40 檔代表股 3 年歷史日 K 線並模擬交易（約需 10~20 秒）..."):
            bt_df = run_left_side_backtest(bt_rsi, bt_bias, bt_tp, bt_sl, bt_hold, mode_key)

        if bt_df.empty:
            st.warning("⚠️ 在此嚴格參數下過去 2 年無觸發任何交易，請放寬 RSI 或負乖離門檻後重試。")
        else:
            total_trades = len(bt_df)
            win_rate = (bt_df["是否獲利"].sum() / total_trades) * 100
            avg_ret = bt_df["淨報酬(%)"].mean()
            wins = bt_df[bt_df["淨報酬(%)"] > 0]["淨報酬(%)"]
            losses = bt_df[bt_df["淨報酬(%)"] <= 0]["淨報酬(%)"]
            avg_win = wins.mean() if not wins.empty else 0.0
            avg_loss = abs(losses.mean()) if not losses.empty else 1.0
            pf_ratio = avg_win / avg_loss if avg_loss > 0 else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("總觸發交易次數", f"{total_trades} 次")
            m2.metric("扣除成本後總勝率", f"{win_rate:.1f}%")
            m3.metric("平均單筆淨報酬", f"{avg_ret:+.2f}%", delta_color="normal" if avg_ret > 0 else "inverse")
            m4.metric("賺賠比 (平均賺/平均賠)", f"{pf_ratio:.2f} 倍")

            st.markdown("#### 🔍 多頭 vs 空頭環境績效拆解（檢視目前大盤季線下表現）")
            env_summary = bt_df.groupby("大盤環境").agg(
                交易次數=("是否獲利", "count"),
                勝率_pct=("是否獲利", lambda s: round(s.mean() * 100, 1)),
                平均淨報酬_pct=("淨報酬(%)", lambda s: round(s.mean(), 2)),
                平均持有天數=("持有天數", lambda s: round(s.mean(), 1))
            ).reset_index()
            env_summary.columns = ["大盤環境", "交易次數", "勝率 (%)", "平均淨報酬 (%)", "平均持有天數"]
            st.dataframe(env_summary, use_container_width=True, hide_index=True)

            st.markdown("#### 📋 最近 20 筆歷史模擬交易明細")
            st.dataframe(bt_df.sort_values("日期", ascending=False).head(20), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("📋 自選股階梯支撐與雙重防守速查")
    edited_df = st.data_editor(pd.DataFrame(DEFAULT_HOLDINGS), num_rows="dynamic", use_container_width=True, hide_index=True)
    rows_out = []
    valid_histories = {}
    for _, r in edited_df.iterrows():
        code = str(r.get("代號", "")).strip()
        cost = float(r.get("買進成本") or 0.0)
        if not code:
            continue
        df = fetch_single_stock_history(code)
        if df.empty or len(df) < 60:
            continue
        valid_histories[code] = df
        curr_c = float(df["Close"].iloc[-1])
        ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
        ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
        h60, l60 = float(df["High"].iloc[-60:].max()), float(df["Low"].iloc[-60:].min())
        swing = h60 - l60
        pnl_str = f"{((curr_c - cost) / cost * 100):+.2f}%" if cost > 0 else "—"
        rows_out.append({
            "代號": code, "現價": f"{curr_c:.1f}", "未實現損益": pnl_str,
            "月線": f"{ma20:.1f}", "季線": f"{ma60:.1f}",
            "Fib 0.500": f"{h60 - swing*0.5:.1f}", "Fib 0.618": f"{h60 - swing*0.618:.1f}", "防守 0.786": f"{h60 - swing*0.786:.1f}"
        })
    if rows_out:
        st.dataframe(pd.DataFrame(rows_out), use_container_width=True, hide_index=True)
        st.divider()
        sel_hold = st.selectbox("檢視自選股 K 線與黃金分割圖：", list(valid_histories.keys()), key="hold_kline_sel")
        if sel_hold:
            plot_stock_kline(valid_histories[sel_hold], f"{sel_hold} 自選股監控")
