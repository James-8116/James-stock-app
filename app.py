import os, time, json, base64, requests
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="台股 AI 全天候三引擎波段監控看板", page_icon="📊", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.5rem;padding-bottom:2rem;max-width:1280px}
div[data-testid="stMetric"]{background:#FFF;border:1px solid #E2E8F0;padding:12px 16px;border-radius:10px}
.ec{background:#F8FAFC;border-left:5px solid #2563EB;border:1px solid #E2E8F0;padding:12px 16px;border-radius:8px;margin:8px 0 12px}
.ec-amber{border-left-color:#D97706}.ec-green{border-left-color:#16A34A}.ec-blue{border-left-color:#2563EB}
.et{font-size:1.1rem;font-weight:700;color:#0F172A;margin-bottom:3px}.ed{font-size:0.86rem;color:#475569;margin:0}
</style>""", unsafe_allow_html=True)

try:
    _sec = st.secrets.get("FINMIND_TOKEN", "")
    _gh_tok = st.secrets.get("GITHUB_TOKEN", "")
    _gh_repo = st.secrets.get("GITHUB_REPO", "")
except Exception:
    _sec, _gh_tok, _gh_repo = "", "", ""

FINMIND_TOKEN = "".join(str(_sec or os.environ.get("FINMIND_TOKEN", "")).split())
GH_TOKEN = "".join(str(_gh_tok or os.environ.get("GITHUB_TOKEN", "")).split())
GH_REPO = "".join(str(_gh_repo or os.environ.get("GITHUB_REPO", "")).split())

FINMIND_URL = "https://api.finmindtrade." + "com/api/v4/data"
TWSE_OPENAPI_URL = "https://openapi.twse." + "com.tw/v1/opendata/t187ap03_L"
TPEX_OPENAPI_URL = "https://www.tpex." + "org.tw/openapi/v1/mopsfin_t187ap03_O"
GH_API_BASE = "https://" + "api.github." + "com/repos/"

TECH_IND = {"半導體業", "電腦及週邊設備業", "電子零組件業", "光電業", "通信網路業", "電子通路業", "資訊服務業", "其他電子業"}
TECH_CODES = {"24", "25", "26", "27", "28", "29", "30", "31"}
BT_UNIVERSE = [
    "2330.TW", "2317.TW", "2454.TW", "2308.TW", "2382.TW", "3711.TW", "2303.TW", "3034.TW", "2379.TW", "3008.TW",
    "2357.TW", "3231.TW", "6669.TW", "2345.TW", "3017.TW", "2327.TW", "3037.TW", "3443.TW", "3661.TW", "2301.TW",
    "2376.TW", "2395.TW", "4938.TW", "2408.TW", "3533.TW", "2383.TW", "6239.TW", "2449.TW", "3044.TW", "2368.TW",
    "2356.TW", "2324.TW", "8046.TW", "3189.TW", "2353.TW", "2377.TW", "5483.TWO", "6488.TWO", "3105.TWO", "8299.TWO"
]
def load_watchlist_gh():
    if not GH_TOKEN or not GH_REPO:
        return ["2330", "2303"]
    url = f"{GH_API_BASE}{GH_REPO}/contents/watchlist.json"
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    try:
        r = requests.get(url, headers=headers, timeout=6)
        if r.status_code == 200:
            data = r.json()
            st.session_state["wl_sha"] = data["sha"]
            content = base64.b64decode(data["content"]).decode("utf-8")
            codes = json.loads(content)
            if isinstance(codes, list) and codes:
                return [str(c) for c in codes]
    except Exception:
        pass
    return ["2330", "2303"]


def save_watchlist_gh(codes):
    if not GH_TOKEN or not GH_REPO:
        return
    url = f"{GH_API_BASE}{GH_REPO}/contents/watchlist.json"
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    try:
        sha = st.session_state.get("wl_sha")
        if not sha:
            r_get = requests.get(url, headers=headers, timeout=5)
            if r_get.status_code == 200:
                sha = r_get.json().get("sha")
        b64_str = base64.b64encode(json.dumps(codes, ensure_ascii=False).encode("utf-8")).decode("utf-8")
        payload = {"message": "Update watchlist.json", "content": b64_str}
        if sha:
            payload["sha"] = sha
        r_put = requests.put(url, headers=headers, json=payload, timeout=8)
        if r_put.status_code in (200, 201):
            st.session_state["wl_sha"] = r_put.json()["content"]["sha"]
    except Exception as e:
        st.warning(f"雲端同步略過：{e}")

def load_daily_picks_gh():
    """從 GitHub daily_picks.json 讀取最新盤後精選標的"""
    if not GH_TOKEN or not GH_REPO:
        return None
    url = f"{GH_API_BASE}{GH_REPO}/contents/daily_picks.json"
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    try:
        r = requests.get(url, headers=headers, timeout=6)
        if r.status_code == 200:
            content = base64.b64decode(r.json()["content"]).decode("utf-8")
            return json.loads(content)
    except Exception:
        pass
    return None

def calc_rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    return 100 - (100 / (1 + g / l))


def calc_atr(df, p=14):
    pc = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1).rolling(p).mean()


def calc_supertrend(df, period=10, multiplier=3.0):
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    n = len(df)
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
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
def detect_patterns(df, strict=False):
    if len(df) < 15:
        return [], 0
    o, h, l, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close")]
    op, cp, lp = [float(df[k].iloc[-2]) for k in ("Open", "Close", "Low")]
    lp5 = float(df["Low"].iloc[-6:-1].min())
    body, l_shd, u_shd = abs(c - o), min(c, o) - l, h - max(c, o)
    pct = (c - cp) / cp * 100 if cp > 0 else 0.0
    cs = df["Close"]
    vs = df["Volume"]

    ma240 = float(cs.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    has_240 = ma240 is not None and not pd.isna(ma240)
    below_240 = has_240 and l < ma240 * 0.985 and c > o and l >= lp * 0.995
    reclaim_240 = has_240 and float(df["Low"].iloc[-3:].min()) < ma240 and c > ma240 * 1.005 and c > o

    base_bo, deep_bot = False, below_240
    if len(df) >= 60:
        ma20, ma60 = float(cs.rolling(20).mean().iloc[-1]), float(cs.rolling(60).mean().iloc[-1])
        rsi = float(calc_rsi(cs, 14).iloc[-1])
        b20, b60 = (c - ma20) / ma20, (c - ma60) / ma60
        base_bo = float(cs.iloc[-6:-1].min()) < ma60 and c > ma20 and c > ma60 and ((c > o and pct >= 3.0) or pct >= 4.0) and rsi <= 76.0
        if not has_240 and c < ma60 * 0.84 and (rsi <= 34.0 or b20 <= -0.09) and c > cp and l >= lp * 0.985:
            deep_bot = True
        if strict:
            s60 = df.iloc[-60:]
            fib786 = float(s60["High"].max()) - float(s60["High"].max() - s60["Low"].min()) * 0.786
            if c < ma60:
                if not ((rsi <= 35.0 or b20 <= -0.085) and (deep_bot or reclaim_240 or abs(l - fib786) / fib786 <= 0.025)):
                    return [], 0
            elif not base_bo and (c < ma20 * 0.99 or rsi > 66.0 or b60 > 0.10):
                return [], 0

    tags, bonus = [], 0
    is_ham = l_shd >= max(body, c * 0.003) * 1.5 and u_shd <= l_shd * 0.4
    if l < lp5 and c > lp5 and (c >= o or is_ham):
        tags.append("破底翻")
        bonus += 35
    elif is_ham:
        tags.append("鎚子止跌")
        bonus += 25

    is_eng = cp < op and c > o and o <= cp * 1.003 and c >= op
    if is_eng:
        tags.append("多頭吞噬")
        bonus += 35

    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    is_ms = (op2 - cp2 > cp2 * 0.015) and (abs(cp - op) <= (op2 - cp2) * 0.45) and c > o and c >= (op2 + cp2) / 2.0
    if is_ms and not is_eng:
        tags.append("晨星反轉")
        bonus += 35

    if base_bo:
        tags.append("築底突破")
        bonus += 40

    if ((cp < op and c > o and c >= cp + (op - cp) * 0.5 and pct >= 2.5) or (c > o and pct >= 3.5 and u_shd <= body * 0.35) or reclaim_240) and not (is_eng or is_ms or base_bo):
        tags.append("長紅反攻")
        bonus += 30

    if not tags and deep_bot:
        tags.append("底部止跌")
        bonus += 30

    sub12 = df.iloc[-13:-1]
    if len(sub12) >= 10:
        hmax = float(sub12["High"].max())
        hmin = float(sub12["High"].rolling(4).max().dropna().min())
        if hmax > 0 and (hmax - hmin) / hmax <= 0.025 and float(sub12["Low"].iloc[6:].min()) > float(sub12["Low"].iloc[:6].min()) * 1.012 and c >= hmax * 0.995:
            tags.append("上升三角")
            bonus += 30

    if len(df) >= 35:
        win_w = df.iloc[-35:-1]
        left_part, right_part = win_w.iloc[:17], win_w.iloc[17:]
        l1, l1_idx = float(left_part["Low"].min()), left_part["Low"].idxmin()
        l2, l2_idx = float(right_part["Low"].min()), right_part["Low"].idxmin()
        mid_df = win_w.loc[l1_idx:l2_idx]
        if len(mid_df) >= 5 and l1 > 0:
            neckline = float(mid_df["High"].max())
            vol_avg10 = float(vs.iloc[-11:-1].mean())
            if l2 >= l1 * 0.985 and (neckline - l1) / l1 >= 0.045 and cp <= neckline * 1.005 and c > neckline and c > o and float(vs.iloc[-1]) > vol_avg10 * 1.15:
                tags.append("W底突破")
                bonus += 45

    if len(df) >= 25:
        pole_low = float(df["Low"].iloc[-24:-10].min())
        pole_high = float(df["High"].iloc[-16:-6].max())
        flag_df = df.iloc[-8:-1]
        if pole_low > 0 and (pole_high - pole_low) / pole_low >= 0.14 and len(flag_df) >= 6:
            f_first_h, f_last_h = float(flag_df["High"].iloc[:3].max()), float(flag_df["High"].iloc[-3:].max())
            f_first_l, f_last_l = float(flag_df["Low"].iloc[:3].min()), float(flag_df["Low"].iloc[-3:].min())
            flag_vol = float(flag_df["Volume"].mean())
            pole_vol = float(df["Volume"].iloc[-20:-8].mean())
            if f_last_h < f_first_h and f_last_l <= f_first_l and f_last_l > pole_low + (pole_high - pole_low) * 0.45 and flag_vol < pole_vol * 0.85 and c > f_last_h and c > o and pct >= 2.0:
                tags.append("看漲旗型")
                bonus += 40

    return tags, bonus


def detect_sell(df):
    if len(df) < 60:
        return []
    o, h, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Close")]
    op, cp = float(df["Open"].iloc[-2]), float(df["Close"].iloc[-2])
    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    ma20, ma20p = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(20).mean().iloc[-2])
    ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
    rsi = float(calc_rsi(df["Close"], 14).iloc[-1])
    h20 = float(df["High"].iloc[-20:].max())
    near_h = h >= h20 * 0.995 and rsi >= 58.0
    tags = []
    if near_h and (cp2 - op2 > cp2 * 0.012) and abs(cp - op) <= (cp2 - op2) * 0.5 and c < o and c <= (op2 + cp2) / 2.0:
        tags.append("高檔夜星")
    elif near_h and cp > op and c < o and o >= cp * 0.997 and c <= op:
        tags.append("空頭吞噬")
    elif near_h and ((h - max(c, o)) >= max(abs(c - o), c * 0.003) * 1.2 or (h >= h20 and c < o)):
        tags.append("高檔避雷針")
    if cp >= ma20p and cp >= ma60 * 0.98 and c < ma20 and c < o and (c - cp) / cp * 100 <= -2.0:
        tags.append("破月線轉弱")

    win_m = df.iloc[-35:-1]
    left_m, right_m = win_m.iloc[:17], win_m.iloc[17:]
    h1, h1_idx = float(left_m["High"].max()), left_m["High"].idxmax()
    h2, h2_idx = float(right_m["High"].max()), right_m["High"].idxmax()
    mid_m = win_m.loc[h1_idx:h2_idx]
    if len(mid_m) >= 5 and h1 > 0:
        m_neck = float(mid_m["Low"].min())
        if abs(h1 - h2) / h1 <= 0.035 and (h1 - m_neck) / h1 >= 0.05 and cp >= m_neck and c < m_neck and c < o:
            tags.append("M頭破頸線")

    return tags
def render_chart(df, title):
    days = st.radio("📅 切換 K 線天數：", (30, 60, 120, 180), index=1, horizontal=True, format_func=lambda x: f"近 {x} 日", key=f"cd_{title}")
    lb = min(days, len(df))
    sub = df.iloc[-lb:]
    ds = [d.strftime("%m/%d") for d in sub.index]
    hw, lw = float(sub["High"].max()), float(sub["Low"].min())
    sw = hw - lw
    fig = go.Figure([go.Candlestick(x=ds, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"], name="日K", increasing_line_color="#EF4444", decreasing_line_color="#22C55E")])

    for p, nm, col, dash in [(20, "月線", "#F59E0B", "solid"), (60, "季線", "#3B82F6", "solid"), (120, "半年線", "#8B5CF6", "dot"), (240, "年線", "#475569", "dashdot")]:
        if len(df) >= p:
            fig.add_trace(go.Scatter(x=ds, y=df["Close"].rolling(p).mean().iloc[-lb:], mode="lines", name=nm, line=dict(color=col, width=1.5, dash=dash)))

    st_line_full, st_dir_full = calc_supertrend(df, period=10, multiplier=3.0)
    st_line_sub = st_line_full.iloc[-lb:].values
    st_dir_sub = st_dir_full.iloc[-lb:].values
    st_bull = np.where(st_dir_sub == 1, st_line_sub, np.nan)
    st_bear = np.where(st_dir_sub == -1, st_line_sub, np.nan)

    fig.add_trace(go.Scatter(x=ds, y=st_bull, mode="lines", name="ST 多頭支撐", line=dict(color="#0D9488", width=2.2), connectgaps=False))
    fig.add_trace(go.Scatter(x=ds, y=st_bear, mode="lines", name="ST 空頭壓力", line=dict(color="#BE185D", width=2.0, dash="dash"), connectgaps=False))

    bx, by, bt, sx, sy, stxt = [], [], [], [], [], []
    off, gap_min = len(df) - lb, max(3, lb // 12)
    for idx in range(lb):
        if off + idx < 60:
            continue
        sl = df.iloc[:off + idx + 1]
        b, _ = detect_patterns(sl, True)
        if int(st_dir_full.iloc[off + idx]) == 1 and int(st_dir_full.iloc[off + idx - 1]) == -1:
            b = ["🟢ST翻綠"] + b
        s = detect_sell(sl)
        if b and (not bx or idx - ds.index(bx[-1]) >= gap_min):
            bx.append(ds[idx]); by.append(float(sub["Low"].iloc[idx]) * 0.985); bt.append(" ".join(b))
        if s and (not sx or idx - ds.index(sx[-1]) >= gap_min):
            sx.append(ds[idx]); sy.append(float(sub["High"].iloc[idx]) * 1.015); stxt.append(" ".join(s))

    if bx:
        fig.add_trace(go.Scatter(x=bx, y=by, mode="markers+text", name="買點", text=bt, textposition="bottom center", textfont=dict(color="#DC2626", size=11), marker=dict(symbol="triangle-up", size=11, color="#EF4444")))
    if sx:
        fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers+text", name="賣點", text=stxt, textposition="top center", textfont=dict(color="#15803D", size=11), marker=dict(symbol="triangle-down", size=11, color="#16A34A")))

    for r, nm, col in [(0.5, "Fib 0.500", "#8B5CF6"), (0.618, "Fib 0.618", "#EC4899"), (0.786, "防守 0.786", "#64748B")]:
        v = hw - sw * r
        fig.add_hline(y=v, line_dash="dash", line_color=col, line_width=1, annotation_text=f"{nm} ({v:.1f})", annotation_position="top left")

    latest_st = float(st_line_full.iloc[-1])
    latest_dir = int(st_dir_full.iloc[-1])
    st_badge = f"🟢 ST多頭支撐: {latest_st:.1f}" if latest_dir == 1 else f"🔴 ST空頭壓力: {latest_st:.1f}"

    fig.update_layout(title=f"📈 {title} ｜ {st_badge}", xaxis_rangeslider_visible=False, height=480, margin=dict(l=15, r=15, t=45, b=30), legend=dict(orientation="h", y=1.02), xaxis=dict(type="category", nticks=12))
    st.plotly_chart(fig, use_container_width=True)
@st.cache_data(ttl=30)
def get_twii(lb=60):
    try:
        df = yf.download("^TWII", period="18mo", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) < 60:
            return None
        lp, lprev = None, None
        hdr = {"User-Agent": "Mozilla/5.0"}
        try:
            s = requests.Session()
            mis_base = "https://mis.twse." + "com.tw/stock/"
            s.get(mis_base + "fibest.jsp", headers=hdr, timeout=4)
            r = s.get(mis_base + "api/getStockInfo.jsp?ex_ch=tse_t00.tw&json=1&delay=0", headers=hdr, timeout=4).json()
            if r.get("msgArray"):
                info = r["msgArray"][0]
                if info.get("z", "-") not in ("-", ""):
                    lp = float(info["z"])
                if info.get("y", "-") not in ("-", ""):
                    lprev = float(info["y"])
        except Exception:
            pass
        if lp is None:
            try:
                yahoo_api = "https://" + "query1." + "finance.yahoo." + "com/v8/finance/chart/%5ETWII"
                yr = requests.get(yahoo_api, headers=hdr, timeout=4).json()
                meta = yr["chart"]["result"][0]["meta"]
                lp = float(meta["regularMarketPrice"])
                lprev = float(meta.get("previousClose") or meta.get("chartPreviousClose"))
            except Exception:
                pass
        cs = df["Close"].copy()
        if lp:
            cc, pc = lp, (lprev or float(cs.iloc[-1]))
            cs = pd.concat([cs, pd.Series([cc])], ignore_index=True) if abs(float(cs.iloc[-1]) - cc) > 1 else cs
        else:
            cc, pc = float(cs.iloc[-1]), float(cs.iloc[-2])
        sub = df.iloc[-lb:]
        hv, lv = max(float(sub["High"].max()), cc), min(float(sub["Low"].min()), cc)
        sw = hv - lv
        return {"close": cc, "diff": cc - pc, "pct": (cc - pc) / pc * 100, "ma60": float(cs.rolling(60).mean().iloc[-1]), "fib500": hv - sw * 0.5, "fib618": hv - sw * 0.618}
    except Exception:
        return None


def get_stocks(token, tech=True):
    ck = f"sl_{tech}"
    if ck in st.session_state:
        return st.session_state[ck]
    smap, hdr = {}, {"User-Agent": "Mozilla/5.0"}
    for url, suf, kc, kn, ki in [
        (TWSE_OPENAPI_URL, ".TW", "公司代號", "公司簡稱", "產業別"),
        (TPEX_OPENAPI_URL, ".TWO", "SecuritiesCompanyCode", "CompanyAbbreviation", "SecuritiesIndustryCode")
    ]:
        try:
            r = requests.get(url, headers=hdr, timeout=10)
            if r.status_code == 200:
                for x in r.json():
                    c, n, ind = str(x.get(kc, "")).strip(), str(x.get(kn, "")).strip(), str(x.get(ki, "")).strip()
                    if len(c) == 4 and c.isdigit() and (not tech or ind in TECH_CODES or ind in TECH_IND):
                        smap[c + suf] = {"id": c, "name": n}
        except Exception:
            pass
    if not smap:
        try:
            import twstock
            for c, info in twstock.codes.items():
                if len(c) == 4 and c.isdigit() and info.type == "股票" and (not tech or str(info.group).strip() in TECH_IND):
                    smap[c + (".TW" if info.market == "上市" else ".TWO")] = {"id": c, "name": info.name}
        except Exception:
            pass
    if smap:
        st.session_state[ck] = smap
    return smap


@st.cache_data(ttl=3600)
def dl_market(tickers):
    dfs, bs = {}, 200
    bar = st.progress(0, text="下載 14 個月還原日 K 線中...")
    for idx, i in enumerate(range(0, len(tickers), bs)):
        batch = tickers[i:i + bs]
        try:
            data = yf.download(batch, period="14mo", group_by="ticker", progress=False, threads=True, auto_adjust=True)
            for t in batch:
                if t in data.columns.get_level_values(0):
                    d = data[t].dropna(subset=["Close", "Volume"])
                    if len(d) >= 125:
                        dfs[t] = d
        except Exception:
            pass
        bar.progress((idx + 1) / ((len(tickers) + bs - 1) // bs))
        time.sleep(0.1)
    bar.empty()
    return dfs


@st.cache_data(ttl=300)
def dl_single(code):
    df = yf.download(f"{code}.TW", period="14mo", progress=False, auto_adjust=True)
    if df.empty:
        df = yf.download(f"{code}.TWO", period="14mo", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def inst_5d(sid, token):
    if not token:
        return 0
    try:
        res = requests.get(FINMIND_URL, params={"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": sid, "start_date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"), "token": token}, timeout=6).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            return int(round(df[df["date"].isin(sorted(df["date"].unique())[-5:])]["net"].sum() / 1000))
    except Exception:
        pass
    return 0
twii = get_twii(60)
is_bear = bool(twii and twii["close"] < twii["ma60"])

with st.sidebar:
    st.header("🎯 三引擎選股設定")
    only_tech = st.toggle("💻 鎖定電子 / AI 族群", True)
    min_vol = st.number_input("5日均量下限 (張)", 300, 10000, 1000, 100)
    min_price = st.number_input("最低股價 (元)", 10, 200, 20, 5)
    req_inst = st.checkbox("🏦 強制近 5 日三大法人買超 > 0", value=is_bear)
    only_pat = st.checkbox("🕯️ 僅顯示即時反轉/突破型態", False)
    top_n = st.slider("每組顯示檔數 (TOP N)", 3, 10, 5)
    if not FINMIND_TOKEN:
        FINMIND_TOKEN = st.text_input("FinMind Token (選填)", type="password")
    if GH_TOKEN and GH_REPO:
        st.success("☁️ 自選股雲端同步已連線")

st.title("📊 台股 AI 全天候三引擎波段監控看板")
if twii:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🇹🇼 加權指數", f"{twii['close']:,.0f}", f"{twii['diff']:+,.0f} ({twii['pct']:+.2f}%)")
    c2.metric("🛡️ 季線 (60MA)", f"{twii['ma60']:,.0f}", "空頭防守" if is_bear else "多頭順風", delta_color="inverse" if is_bear else "normal")
    c3.metric("📐 大盤 Fib 0.500", f"{twii['fib500']:,.0f}")
    c4.metric("📐 大盤 Fib 0.618", f"{twii['fib618']:,.0f}")
    if is_bear:
        st.error(f"🚨 **空頭防守警報**：指數低於季線（{twii['ma60']:,.0f}），建議持股 ≤ 30%，系統已置頂引擎 C 並收緊 RSI ≤ 28。")
    else:
        st.success(f"🟢 **多頭順風環境**：指數站穩季線（{twii['ma60']:,.0f}）之上，SuperTrend(10,3)＋移動保本（+6.5% 鎖利 +2.5%）已啟用。")

if st.query_params.get("watch", "").strip():
    t3, t1, t2 = st.tabs(["🔔 自選股階梯支撐監控", "🚀 三引擎全天候選股", "📊 2 年歷史回測驗證"])
else:
    t1, t2, t3 = st.tabs(["🚀 三引擎全天候選股", "📊 2 年歷史回測驗證", "🔔 自選股階梯支撐監控"])
with t1:
    b1, b2 = st.columns(2)
    run_btn = b1.button("🚀 執行三引擎全天候掃描", type="primary", use_container_width=True)
    if b2.button("🔄 強制更新最新報價", use_container_width=True):
        get_twii.clear(); dl_market.clear(); dl_single.clear()
        for k in [k for k in st.session_state if k.startswith("sl_")]:
            del st.session_state[k]
        st.rerun()

    if run_btn or "scanned" in st.session_state:
        smap = get_stocks(FINMIND_TOKEN, only_tech)
        mdata = dl_market(list(smap.keys()))
        st.session_state["scanned"] = True
        bo, rb, lb, charts = [], [], [], {}
        for t, df in mdata.items():
            if t not in smap:
                continue
            cl, op, hi, lo, vo = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
            v5, cv, cc = float((vo / 1000).rolling(5).mean().iloc[-1]), float(vo.iloc[-1]) / 1000, float(cl.iloc[-1])
            if v5 < min_vol or cc < min_price or detect_sell(df):
                continue
            m5, m20, m120 = float(cl.rolling(5).mean().iloc[-1]), float(cl.rolling(20).mean().iloc[-1]), float(cl.rolling(120).mean().iloc[-1])
            m60s = cl.rolling(60).mean()
            m60, m60_20 = float(m60s.iloc[-1]), float(m60s.iloc[-21])
            m240 = float(cl.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
            rs = calc_rsi(cl, 14)
            rsi, prsi, atr = float(rs.iloc[-1]), float(rs.iloc[-2]), float(calc_atr(df, 14).iloc[-1])
            if pd.isna(atr) or m60_20 <= 0 or m60 <= 0 or m20 <= 0:
                continue

            st_line_s, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
            st_val, st_dir, prev_st_dir = float(st_line_s.iloc[-1]), int(st_dir_s.iloc[-1]), int(st_dir_s.iloc[-2])
            if pd.isna(st_val):
                continue

            cp, lp = float(cl.iloc[-2]), float(lo.iloc[-2])
            co, ch, clow = float(op.iloc[-1]), float(hi.iloc[-1]), float(lo.iloc[-1])
            pct, vr, b60, b20 = (cc - cp) / cp * 100, cv / v5, (cc - m60) / m60, (cc - m20) / m20
            info = smap[t]
            ptags, pbonus = detect_patterns(df)
            st_flip_green = (st_dir == 1 and prev_st_dir == -1)
            if st_flip_green:
                ptags.insert(0, "🟢ST翻綠")
                pbonus += 35

            if only_pat and not ptags:
                continue
            pstr = " ".join(ptags) if ptags else "—"
            box_r = (float(hi.iloc[-6:-1].max()) - float(lo.iloc[-6:-1].min())) / max(float(lo.iloc[-6:-1].min()), 1e-6)

            is_pat_bo = any(k in pstr for k in ("看漲旗型", "W底突破", "上升三角", "築底突破"))
            cond_a1 = (
                cc > m20 > m60 > m120 and st_dir == 1 and (m60 - m60_20) / m60_20 >= 0.015
                and b60 <= 0.22 and (box_r <= 0.095 or is_pat_bo)
                and cc > float(cl.iloc[-21:-1].max()) and vr >= 1.20
            )
            cond_a2 = (
                st_flip_green and cc > m60 and cc > m20
                and m60 >= m60_20 * 0.995 and b60 <= 0.16 and vr >= 1.50
            )

            if (cond_a1 or cond_a2) and cc > co and (ch - cc) <= (cc - co) * 0.40 and 1.8 <= pct <= 9.0 and 52 <= rsi <= 76:
                dyn_stop = min(cc * 0.975, max(cc * 0.935, st_val))
                stop_pct = (dyn_stop - cc) / cc * 100
                mode_tag = "ST翻綠爆量" if (cond_a2 and not cond_a1) else "🚀突破"
                lbl = f"{info['id']} {info['name']} {mode_tag}"
                bo.append({"代號": info["id"], "名稱": f"{info['name']} {mode_tag}", "即時型態": pstr, "技術位階": f"量比 {vr:.1f}x / ST {st_val:.1f}", "現價": f"{cc:.1f} ({pct:+.1f}%)", "建議買點": f"{cc*0.995:.1f}~{cc*1.01:.1f}", "抱波段賣點": f"漲6.5%鎖利{cc*1.025:.1f}｜守ST({st_val:.1f})/5日({m5:.1f})", "雙重防守": f"收盤破 {dyn_stop:.1f} ({stop_pct:.1f}%)", "sk": pbonus + vr * 10 + (20 if cond_a2 else 0), "_df": df, "_lbl": lbl})

            h60, l60 = float(hi.iloc[-60:].max()), float(lo.iloc[-60:].min())
            sw = h60 - l60
            if sw > 0 and m60 > m60_20:
                f5, f6, f7 = h60 - sw * 0.5, h60 - sw * 0.618, h60 - sw * 0.786
                hf = f6 if (abs(cc - f6) / f6 <= 0.025 or abs(clow - f6) / f6 <= 0.025) else (f5 if (abs(cc - f5) / f5 <= 0.025 or abs(clow - f5) / f5 <= 0.025) else None)
                k_turn = (cc >= m5 * 0.99 or (min(cc, co) - clow) > abs(cc - co) * 0.6 or cc > co)
                if hf and rsi <= 45 and rsi > prsi and k_turn:
                    conf = abs(hf - m60) / m60 <= 0.025
                    tag = "🔥共振" if conf else "📐低接"
                    lbl = f"{info['id']} {info['name']} {tag}"
                    rb.append({"代號": info["id"], "名稱": f"{info['name']} {tag}", "即時型態": pstr, "技術位階": f"{'季線共振' if conf else 'Fib支撐'} / RSI {rsi:.0f}", "現價": f"{cc:.1f} ({pct:+.1f}%)", "建議買點": f"{hf*0.99:.1f}~{hf*1.005:.1f}", "抱波段賣點": f"觸月線({m20:.1f})落袋｜漲6.5%鎖利{cc*1.025:.1f}", "雙重防守": f"收盤破 {max(f7, cc*0.935):.1f} (-6.5%)", "sk": pbonus + (100 if conf else 0) + (50 - rsi), "_df": df, "_lbl": lbl})

            if sw > 0:
                f7 = h60 - sw * 0.786
                n120 = abs(cc - m120) / m120 <= 0.035 or abs(clow - m120) / m120 <= 0.035
                n240 = m240 is not None and not pd.isna(m240) and (abs(cc - m240) / m240 <= 0.035 or abs(clow - m240) / m240 <= 0.035)
                nf7 = abs(cc - f7) / f7 <= 0.03 or abs(clow - f7) / f7 <= 0.03
                is_right_turn = (cc > m5) and (rsi > prsi) and (cc >= lp or cc > co)
                ma240_20 = float(cl.rolling(240).mean().iloc[-21]) if len(df) >= 261 else None
                long_term_ok = True if (ma240_20 is None or pd.isna(ma240_20) or m240 is None or pd.isna(m240)) else (m240 >= ma240_20 * 0.995)
                if (n120 or n240 or nf7) and (rsi <= (28 if is_bear else 30) or b20 <= -0.1) and is_right_turn and long_term_ok:
                    stag = "年線" if n240 else ("半年線" if n120 else "Fib786")
                    lbl = f"{info['id']} {info['name']} 🧲{stag}"
                    lb.append({"代號": info["id"], "名稱": f"{info['name']} 🧲{stag}", "即時型態": pstr, "技術位階": f"RSI {rsi:.0f} / 月乖離 {b20*100:.1f}%", "現價": f"{cc:.1f} ({pct:+.1f}%)", "建議買點": f"{cc*0.985:.1f}~{cc:.1f}", "抱波段賣點": f"觸月線({m20:.1f})落袋｜漲6.5%鎖利{cc*1.025:.1f}", "雙重防守": f"收盤破 {cc*0.935:.1f} (-6.5%)", "sk": pbonus * 2 + (40 - rsi), "_df": df, "_lbl": lbl})
        bo, rb, lb = [sorted(x, key=lambda i: i["sk"], reverse=True)[:12] for x in (bo, rb, lb)]
        for grp in (bo, rb, lb):
            for x in grp:
                x["_net"] = inst_5d(x["代號"], FINMIND_TOKEN)
                x["5日法人"] = f"{x['_net']:+,}張" if FINMIND_TOKEN else "未填Token"
                if x["_net"] > 0:
                    x["sk"] += min(x["_net"] / 50.0, 60.0)
                elif x["_net"] < 0:
                    x["sk"] -= 25.0
        if req_inst and FINMIND_TOKEN:
            bo, rb, lb = [[x for x in grp if x["_net"] > 0] for grp in (bo, rb, lb)]
        bo, rb, lb = [sorted(x, key=lambda i: i["sk"], reverse=True) for x in (bo, rb, lb)]
        for grp in (bo[:top_n], rb[:top_n], lb[:top_n]):
            for x in grp:
                charts[x["_lbl"]] = (x["_df"], f"{x['_lbl']} — {x['現價']}")

        if "wcodes" not in st.session_state:
            q_init = st.query_params.get("watch", "")
            if q_init:
                st.session_state["wcodes"] = [x.strip() for x in q_init.split(",") if x.strip().isdigit()]
            else:
                st.session_state["wcodes"] = load_watchlist_gh()

        sections = [(f"🧲 引擎 C：高勝率超跌止跌低接 TOP {top_n}", "觸及半年線/年線/Fib 0.786 支撐，且站上 5 日線＋RSI 勾頭確認", lb, "ec-amber"), (f"📉 引擎 B：黃金分割＋季線共振 TOP {top_n}", "季線上揚回測 Fib 0.5/0.618 且 RSI 勾頭向上", rb, "ec-green"), (f"🚀 引擎 A：ST翻綠爆量／順勢突破 TOP {top_n}", "均線多頭排列突破，或 SuperTrend(10,3) 剛翻綠＋爆量站上季線起漲點", bo, "ec-blue")]
        if not is_bear:
            sections = [sections[2], sections[1], sections[0]]
        for idx_s, (title, desc, items, css) in enumerate(sections):
            st.markdown(f'<div class="ec {css}"><div class="et">{title}（符合 {len(items)} 檔）</div><p class="ed">{desc}</p></div>', unsafe_allow_html=True)
            if items:
                df_show = pd.DataFrame(items[:top_n])[["代號", "名稱", "即時型態", "5日法人", "技術位階", "現價", "建議買點", "抱波段賣點", "雙重防守"]].copy()
                df_show.insert(0, "＋自選", df_show["代號"].isin(st.session_state["wcodes"]))
                edited_df = st.data_editor(
                    df_show,
                    key=f"ed_sec_{idx_s}",
                    use_container_width=True,
                    hide_index=True,
                    disabled=["代號", "名稱", "即時型態", "5日法人", "技術位階", "現價", "建議買點", "抱波段賣點", "雙重防守"],
                    column_config={"＋自選": st.column_config.CheckboxColumn("＋加入自選", help="勾選即永久同步至雲端自選股", default=False)}
                )
                changed = False
                for _, r_row in edited_df.iterrows():
                    sid = str(r_row["代號"])
                    if r_row["＋自選"] and sid not in st.session_state["wcodes"]:
                        st.session_state["wcodes"].append(sid)
                        st.toast(f"✅ 已將 {sid} 永久加入自選股！")
                        changed = True
                    elif not r_row["＋自選"] and sid in st.session_state["wcodes"]:
                        st.session_state["wcodes"].remove(sid)
                        st.toast(f"➖ 已將 {sid} 移出自選股")
                        changed = True
                if changed:
                    save_watchlist_gh(st.session_state["wcodes"])
                    if st.session_state["wcodes"]:
                        st.query_params["watch"] = ",".join(st.session_state["wcodes"])
                    elif "watch" in st.query_params:
                        del st.query_params["watch"]
                    st.rerun()
            else:
                st.info("今日無符合條件之標的。")
        if charts:
            st.divider()
            sel = st.selectbox("🕯️ 選擇檢視五線譜＋SuperTrend K 線標的：", list(charts.keys()))
            render_chart(*charts[sel])
with t2:
    st.subheader("📊 2 年歷史勝率與抱波段回測（40 檔代表性電子股，已扣 0.585% 交易成本）")
    c1, c2, c3 = st.columns(3)
    bt_eng = c1.selectbox("策略引擎", ["🌐 三引擎全天候組合", "🚀 引擎 A：強勢突破＋ST翻綠", "📉 引擎 B：黃金分割共振", "🧲 引擎 C：左側低接"])
    bt_ext = c2.selectbox("出場機制", ["🛡️ 移動保本＋觸及月線/波段停利 (高勝率推薦)", "🚀 抱波段移動停利 (過月線守5日線)"])
    bt_rsi = c3.slider("引擎 C RSI 門檻 (≤)", 25, 40, 30)
    c4, c5, c6 = st.columns(3)
    bt_bias, bt_tp, bt_sl = c4.slider("月線負乖離 (≥%)", 5.0, 15.0, 10.0, 0.5), c5.slider("固定停利 (%)", 6.0, 18.0, 12.0, 0.5), c6.slider("收盤停損門檻 (%)", 4.0, 10.0, 6.5, 0.5)
    f1, f2, f3, f4 = st.columns(4)
    use_close_sl = f1.checkbox("✅ 收盤價確認停損", value=True)
    use_be_lock = f2.checkbox("✅ 移動保本 (+6.5%鎖+2.5%)", value=True)
    use_right_turn = f3.checkbox("✅ 止跌與年線保護", value=True)
    use_st_bt = f4.checkbox("✅ 納入 ST(10,3) 翻綠爆量", value=True)

    if st.button("🚀 執行 2 年歷史回測", type="primary", use_container_width=True):
        with st.spinner("下載歷史數據模擬回測中..."):
            sdfs = dl_market(BT_UNIVERSE)
            tw = yf.download("^TWII", period="2y", progress=False, auto_adjust=True)
            if isinstance(tw.columns, pd.MultiIndex):
                tw.columns = tw.columns.get_level_values(0)
            tw_m60, trades = tw["Close"].rolling(60).mean(), []
            for tk, df in sdfs.items():
                if len(df) < 265:
                    continue
                cl, hi, lo, op, vo = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
                m5, m20, m60, m120, m240 = [cl.rolling(p).mean() for p in (5, 20, 60, 120, 240)]
                rs, vm5, h60, l60 = calc_rsi(cl, 14), vo.rolling(5).mean(), hi.rolling(60).max(), lo.rolling(60).min()
                _, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
                i, n = 262, len(df)
                while i < n - 1:
                    cc, clw, ch, co, pc, pl = float(cl.iloc[i]), float(lo.iloc[i]), float(hi.iloc[i]), float(op.iloc[i]), float(cl.iloc[i-1]), float(lo.iloc[i-1])
                    v5, v20, v60, v60p, v120, v240, v240p = float(m5.iloc[i]), float(m20.iloc[i]), float(m60.iloc[i]), float(m60.iloc[i-20]), float(m120.iloc[i]), float(m240.iloc[i]), float(m240.iloc[i-20])
                    rv, prv, sw = float(rs.iloc[i]), float(rs.iloc[i-1]), float(h60.iloc[i] - l60.iloc[i])
                    if pd.isna(v240) or pd.isna(v240p) or pd.isna(rv) or v20 <= 0 or v60 <= 0 or sw <= 0:
                        i += 1
                        continue
                    dt = df.index[i]
                    bull = float(tw.loc[dt, "Close"]) >= float(tw_m60.loc[dt]) if dt in tw.index and not pd.isna(tw_m60.loc[dt]) else True
                    pct, vr, b20, b60, eng = (cc - pc) / pc * 100, float(vo.iloc[i]) / max(float(vm5.iloc[i]), 1), (cc - v20) / v20 * 100, (cc - v60) / v60, None

                    st_cur, st_prev = int(st_dir_s.iloc[i]), int(st_dir_s.iloc[i-1])
                    cond_a1 = cc > v20 > v60 > v120 and st_cur == 1 and (v60 - v60p) / v60p >= 0.015 and b60 <= 0.22 and cc > float(cl.iloc[i-20:i].max()) and vr >= 1.20
                    cond_a2 = use_st_bt and (st_cur == 1 and st_prev == -1) and cc > v60 and cc > v20 and v60 >= v60p * 0.995 and b60 <= 0.16 and vr >= 1.50
                    if ("引擎 A" in bt_eng or "全天候" in bt_eng) and (cond_a1 or cond_a2) and cc > co and (ch - cc) <= (cc - co) * 0.45 and 1.8 <= pct <= 9.0 and 52 <= rv <= 76:
                        eng = "🟢ST翻綠爆量" if (cond_a2 and not cond_a1) else "🚀引擎A突破"

                    if not eng and ("引擎 B" in bt_eng or "全天候" in bt_eng):
                        f5, f6 = float(h60.iloc[i]) - sw * 0.5, float(h60.iloc[i]) - sw * 0.618
                        near_fib = (abs(cc - f6)/f6 <= 0.025 or abs(clw - f6)/f6 <= 0.025 or abs(cc - f5)/f5 <= 0.025 or abs(clw - f5)/f5 <= 0.025)
                        k_turn = (cc >= v5 * 0.99 or (min(cc, co) - clw) > abs(cc - co) * 0.6 or cc > co) if use_right_turn else True
                        if near_fib and v60 > v60p and rv <= 45 and rv > prv and k_turn:
                            eng = "📉引擎B共振"

                    if not eng and ("引擎 C" in bt_eng or "全天候" in bt_eng):
                        f7 = float(h60.iloc[i]) - sw * 0.786
                        turn_ok = ((cc > v5) and (rv > prv) and (cc >= pl or cc > co)) if use_right_turn else (cc >= pl or cc > co)
                        long_ok = (v240 >= v240p * 0.995) if use_right_turn else True
                        if (abs(cc - v240)/v240 <= 0.035 or abs(cc - v120)/v120 <= 0.035 or abs(cc - f7)/f7 <= 0.03) and (rv <= (min(bt_rsi, 28) if not bull else bt_rsi) or b20 <= -bt_bias) and turn_ok and long_ok:
                            eng = "🧲引擎C低接"
                    if eng:
                        ep, xp, xr, hd, cm20 = cc, None, "時間到期", 1, False
                        stop_lvl = ep * (1 - bt_sl / 100)
                        disaster_lvl = ep * 0.895
                        be_armed = False

                        for j in range(1, min(19, n - i)):
                            hd = j
                            dc, dh, dl, do, dm5, dm20 = float(cl.iloc[i+j]), float(hi.iloc[i+j]), float(lo.iloc[i+j]), float(op.iloc[i+j]), float(m5.iloc[i+j]), float(m20.iloc[i+j])
                            if use_be_lock and dh >= ep * 1.065:
                                be_armed = True
                            if dh >= ep * (1 + bt_tp / 100):
                                xp, xr = max(do, ep * (1 + bt_tp / 100)), "達停利上限"
                                break
                            if "移動保本" in bt_ext:
                                if eng not in ("🚀引擎A突破", "🟢ST翻綠爆量") and dh >= dm20 and dm20 >= ep * 1.025:
                                    xp, xr = dm20, "觸及月線停利"
                                    break
                                if dc > dm20:
                                    cm20 = True
                                if cm20 and dc < dm5 and dc >= ep * 1.02:
                                    xp, xr = dc, "破5日線移動停利"
                                    break
                            else:
                                if dc > dm20:
                                    cm20 = True
                                if cm20 and dc < dm5 and dc >= ep * 1.02:
                                    xp, xr = dc, "破5日線停利"
                                    break
                            if be_armed and dc <= ep * 1.025:
                                xp, xr = max(dc, ep * 1.025), "移動保本鎖利(+2.5%)"
                                break
                            if use_close_sl:
                                if dl <= disaster_lvl:
                                    xp, xr = min(do, disaster_lvl), "極端災難停損"
                                    break
                                if dc <= stop_lvl:
                                    xp, xr = dc, "收盤破停損線"
                                    break
                            else:
                                if dl <= stop_lvl:
                                    xp, xr = min(do, stop_lvl), "盤中觸價停損"
                                    break

                        if xp is None:
                            xp = float(cl.iloc[min(i + 18, n - 1)])
                        trades.append({"引擎": eng, "代號": tk.split(".")[0], "進場日": dt.strftime("%Y-%m-%d"), "環境": "多頭" if bull else "空頭", "出場": xr, "天數": hd, "淨報酬(%)": round(((xp - ep) / ep - 0.00585) * 100, 2)})
                        i += hd + 1
                    else:
                        i += 1
        if trades:
            bdf = pd.DataFrame(trades)
            w = bdf[bdf["淨報酬(%)"] > 0]
            m1, m2, m3 = st.columns(3)
            m1.metric("總交易次數", f"{len(bdf)} 次")
            m2.metric("整體淨勝率", f"{len(w)/len(bdf)*100:.1f}%")
            m3.metric("平均單筆淨報酬", f"{bdf['淨報酬(%)'].mean():+.2f}%")
            st.dataframe(bdf.groupby("引擎").agg(次數=("淨報酬(%)", "count"), 勝率=("淨報酬(%)", lambda x: round((x > 0).mean() * 100, 1)), 均報酬=("淨報酬(%)", lambda x: round(x.mean(), 2))).reset_index(), use_container_width=True, hide_index=True)
            st.dataframe(bdf.sort_values("進場日", ascending=False).head(25), use_container_width=True, hide_index=True)
        else:
            st.warning("無符合條件之歷史訊號。")
with t3:
    st.subheader("🔔 自選股階梯支撐與 SuperTrend 監控")
          dp = load_daily_picks_gh()
          if dp and dp.get("all_ids"):
              col_dp1, col_dp2 = st.columns([3, 1])
              col_dp1.info(f"📅 最新盤後精選備份時間：**{dp.get('updated_at', '')}**（共 {len(dp['all_ids'])} 檔：{', '.join(dp['all_ids'])}）")
              if col_dp2.button("📥 一鍵匯入盤後精選", use_container_width=True):
                  cur_list = st.session_state.get("wcodes", load_watchlist_gh())
                  merged = list(dict.fromkeys(cur_list + [str(x) for x in dp["all_ids"]]))
                  st.session_state["wcodes"] = merged
                  save_watchlist_gh(merged)
                  st.query_params["watch"] = ",".join(merged)
                  st.toast(f"✅ 已將盤後精選合併至雲端自選股（共 {len(merged)} 檔）！")
                  st.rerun()

    fmap = get_stocks(FINMIND_TOKEN, False)
    c2n = {v["id"]: v["name"] for v in fmap.values()}
    n2c = {v["name"]: v["id"] for v in fmap.values()}
    def parse_code(txt):
        s = str(txt or "").strip()
        d = "".join(c for c in s if c.isdigit())
        if len(d) >= 4:
            return d[:4]
        return n2c.get(s, next((cid for cn, cid in n2c.items() if s and s in cn), ""))

    if "wcodes" not in st.session_state:
        q = st.query_params.get("watch", "")
        if q:
            st.session_state["wcodes"] = [parse_code(x) for x in q.split(",") if parse_code(x)]
        else:
            st.session_state["wcodes"] = load_watchlist_gh()

    rows, wcharts, vcodes = [], {}, []
    for c in st.session_state["wcodes"]:
        df = dl_single(c)
        if len(df) < 60:
            continue
        vcodes.append(c)
        lbl = f"{c} {c2n.get(c, '')}".strip()
        cc, pc = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
        m20, m60, rsi = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(60).mean().iloc[-1]), float(calc_rsi(df["Close"], 14).iloc[-1])
        h60, l60 = float(df["High"].iloc[-60:].max()), float(df["Low"].iloc[-60:].min())
        f6, f7 = h60 - (h60 - l60) * 0.618, h60 - (h60 - l60) * 0.786

        st_line_s, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
        st_val, st_dir, prev_dir = float(st_line_s.iloc[-1]), int(st_dir_s.iloc[-1]), int(st_dir_s.iloc[-2])
        st_flip = (st_dir == 1 and prev_dir == -1)

        bt, _ = detect_patterns(df, True)
        if st_flip:
            bt = ["🟢ST翻綠"] + bt
        stags = detect_sell(df)
        pat = " ".join([f"▼{x}" for x in stags] + [f"▲{x}" for x in bt]) or "—"
        stat = f"🚨賣訊({'/'.join(stags)})" if stags else ("🟢ST剛翻綠" if st_flip else ("⚠️破0.786" if cc < f7 else ("🔻季線下" if cc < m60 else ("🧲超賣" if rsi <= 30 else "🟢守穩"))))
        st_col = f"🟢支撐 {st_val:.1f}" if st_dir == 1 else f"🔴壓力 {st_val:.1f}"

        rows.append({"代號名稱": lbl, "現價": f"{cc:.1f} ({(cc-pc)/pc*100:+.1f}%)", "買賣訊號": pat, "RSI / 狀態": f"{rsi:.0f} / {stat}", "ST(10,3)軌道": st_col, "月線": f"{m20:.1f}", "季線": f"{m60:.1f}", "Fib 0.618": f"{f6:.1f}", "防守 0.786": f"{f7:.1f}"})
        wcharts[lbl] = (df, lbl)

    edf = st.data_editor(pd.DataFrame(rows) if rows else pd.DataFrame(columns=["代號名稱", "現價", "買賣訊號", "RSI / 狀態", "ST(10,3)軌道", "月線", "季線", "Fib 0.618", "防守 0.786"]), num_rows="dynamic", use_container_width=True, hide_index=True)
    ncodes = [parse_code(r.get("代號名稱")) for _, r in edf.iterrows() if parse_code(r.get("代號名稱"))]
    ncodes = list(dict.fromkeys([c for c in ncodes if len(dl_single(c)) >= 60]))
    if ncodes != vcodes:
        st.session_state["wcodes"] = ncodes
        save_watchlist_gh(ncodes)
        if ncodes:
            st.query_params["watch"] = ",".join(ncodes)
        elif "watch" in st.query_params:
            del st.query_params["watch"]
        st.rerun()
    if wcharts:
        st.divider()
        sw = st.selectbox("📈 選擇自選股預覽五線譜＋SuperTrend K 線圖：", list(wcharts.keys()))
        render_chart(*wcharts[sw])
