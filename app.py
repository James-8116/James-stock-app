import os, time, json, base64, requests
from concurrent.futures import ThreadPoolExecutor
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta, timezone, time as dtime
from types import SimpleNamespace

st.set_page_config(page_title="台股 AI 全天候三引擎波段監控看板", page_icon="📊", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.5rem;padding-bottom:2rem;max-width:1280px}
div[data-testid="stMetric"]{background:rgba(128,128,128,.10);border:1px solid rgba(128,128,128,.30);padding:12px 16px;border-radius:10px}
.ec{background:rgba(128,128,128,.10);border:1px solid rgba(128,128,128,.30);border-left:5px solid #2563EB;padding:12px 16px;border-radius:8px;margin:8px 0 12px}
.ec-amber{border-left-color:#D97706}.ec-green{border-left-color:#16A34A}.ec-blue{border-left-color:#2563EB}
.et{font-size:1.1rem;font-weight:700;margin-bottom:3px}.ed{font-size:0.86rem;opacity:.75;margin:0}
@media (max-width:640px){
.block-container{padding-left:1rem;padding-right:1rem}
.et{font-size:1rem}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]){flex-direction:row !important;flex-wrap:wrap !important;gap:.5rem !important}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div{flex:1 1 calc(50% - .5rem) !important;min-width:calc(50% - .5rem) !important}
}
</style>""", unsafe_allow_html=True)

try:
    _sec, _gh_tok, _gh_repo = (st.secrets.get(k, "") for k in ("FINMIND_TOKEN", "GITHUB_TOKEN", "GITHUB_REPO"))
except Exception:
    _sec, _gh_tok, _gh_repo = "", "", ""

_clean = lambda v, env: "".join(str(v or os.environ.get(env, "")).split())
FINMIND_TOKEN, GH_TOKEN, GH_REPO = _clean(_sec, "FINMIND_TOKEN"), _clean(_gh_tok, "GITHUB_TOKEN"), _clean(_gh_repo, "GITHUB_REPO")

# 網址刻意拆開相加（避免貼上時被自動轉成超連結而損壞）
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
    "2356.TW", "2324.TW", "8046.TW", "3189.TW", "2353.TW", "2377.TW", "5483.TWO", "6488.TWO", "3105.TWO", "8299.TWO",
]
# ================= 共用規則（rules.json）=================
RULE_DEFAULTS = {
    "be_trigger": 0.065, "be_lock": 0.025, "take_profit": 0.12, "close_stop": 0.065,
    "disaster_stop": 0.105, "max_hold": 18, "fee": 0.00585, "a_shadow_live": 0.40,
    "a_shadow_bt": 0.45, "c_rsi": 30, "c_rsi_bear": 28, "c_bias": 0.10,
    "min_vol": 1000, "min_price": 20, "cand_top": 12, "top_n": 5, "max_watchlist": 15,
    "wave_short_days": 140, "wave_short_scale": 0.65,
    "wave_long_days": 480, "wave_long_scale": 1.15, "alert_min_elapsed": 30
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


R = load_rules("app")
_m = lambda p: round(1 + p, 6)  # 百分比 → 倍率（0.065 → 1.065；負數為下跌倍率）
FEE = R["fee"]  # 來回交易成本
STOP_M, LOCK_M, BE_M, DIS_M = _m(-R["close_stop"]), _m(R["be_lock"]), _m(R["be_trigger"]), _m(-R["disaster_stop"])
STOP_TXT, LOCK_TXT = f"-{R['close_stop'] * 100:.1f}%", f"漲{R['be_trigger'] * 100:.1f}%鎖利"
BE_PCT, LOCK_PCT = f"{R['be_trigger'] * 100:.1f}", f"{R['be_lock'] * 100:.1f}"


# ================= GitHub 雲端同步（自選股 / 盤後精選）=================
def _gh(name, method="get", **kw):
    hdr = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    return getattr(requests, method)(f"{GH_API_BASE}{GH_REPO}/contents/{name}", headers=hdr, **kw)


def load_watchlist_gh():
    if GH_TOKEN and GH_REPO:
        try:
            r = _gh("watchlist.json", timeout=6)
            if r.status_code == 200:
                data = r.json()
                st.session_state["wl_sha"] = data["sha"]
                codes = json.loads(base64.b64decode(data["content"]).decode("utf-8"))
                if isinstance(codes, list) and codes:
                    return [str(c) for c in codes]
        except Exception:
            pass
    return ["2330", "2303"]


def save_watchlist_gh(codes):
    if not GH_TOKEN or not GH_REPO:
        return
    try:
        sha = st.session_state.get("wl_sha")
        if not sha:
            r_get = _gh("watchlist.json", timeout=5)
            if r_get.status_code == 200:
                sha = r_get.json().get("sha")
        payload = {"message": "Update watchlist.json", "content": base64.b64encode(json.dumps(codes, ensure_ascii=False).encode("utf-8")).decode("utf-8")}
        if sha:
            payload["sha"] = sha
        r_put = _gh("watchlist.json", "put", json=payload, timeout=8)
        if r_put.status_code in (200, 201):
            st.session_state["wl_sha"] = r_put.json()["content"]["sha"]
    except Exception as e:
        st.warning(f"雲端同步略過：{e}")


def load_daily_picks_gh():
    """從 GitHub daily_picks.json 讀取最新盤後精選標的"""
    if GH_TOKEN and GH_REPO:
        try:
            r = _gh("daily_picks.json", timeout=6)
            if r.status_code == 200:
                return json.loads(base64.b64decode(r.json()["content"]).decode("utf-8"))
        except Exception:
            pass
    return None


def sync_watch(codes, toast=None):
    """寫回 session、雲端與網址參數後重新整理（自動套用 max_watchlist 上限）"""
    max_wl = R["max_watchlist"]
    codes = list(dict.fromkeys(codes))
    if len(codes) > max_wl:
        codes = codes[:max_wl]
        toast = f"⚠️ 自選股上限為 {max_wl} 檔，已自動保留前 {max_wl} 檔"
    st.session_state["wcodes"] = codes
    save_watchlist_gh(codes)
    if codes:
        st.query_params["watch"] = ",".join(codes)
    elif "watch" in st.query_params:
        del st.query_params["watch"]
    if toast:
        st.toast(toast)
    st.rerun()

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

# ================= 技術指標與型態 =================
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


def detect_patterns(df, strict=False, rsi=None):
    """買點型態 → (標籤, 加分)；strict=True 用於 K 線圖標記，會先過濾位階不佳者"""
    if len(df) < 15:
        return [], 0
    o, h, l, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close")]
    op, cp, lp = [float(df[k].iloc[-2]) for k in ("Open", "Close", "Low")]
    lp5 = float(df["Low"].iloc[-6:-1].min())
    body, l_shd, u_shd = abs(c - o), min(c, o) - l, h - max(c, o)
    pct = (c - cp) / cp * 100 if cp > 0 else 0.0
    cs, vs = df["Close"], df["Volume"]

    ma240 = float(cs.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    has_240 = ma240 is not None and not pd.isna(ma240)
    below_240 = has_240 and l < ma240 * 0.985 and c > o and l >= lp * 0.995
    reclaim_240 = has_240 and float(df["Low"].iloc[-3:].min()) < ma240 and c > ma240 * 1.005 and c > o

    base_bo, deep_bot = False, below_240
    if len(df) >= 60:
        ma20, ma60 = float(cs.rolling(20).mean().iloc[-1]), float(cs.rolling(60).mean().iloc[-1])
        rsi = float(calc_rsi(cs, 14).iloc[-1]) if rsi is None else rsi  # K線圖迴圈可預先傳入（RSI 只依賴過去資料，值相同）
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

    def add(tag, pts):
        nonlocal bonus
        tags.append(tag)
        bonus += pts

    is_ham = l_shd >= max(body, c * 0.003) * 1.5 and u_shd <= l_shd * 0.4
    if l < lp5 and c > lp5 and (c >= o or is_ham):
        add("破底翻", 35)
    elif is_ham:
        add("鎚子止跌", 25)

    is_eng = cp < op and c > o and o <= cp * 1.003 and c >= op
    if is_eng:
        add("多頭吞噬", 35)

    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    is_ms = (op2 - cp2 > cp2 * 0.015) and (abs(cp - op) <= (op2 - cp2) * 0.45) and c > o and c >= (op2 + cp2) / 2.0
    if is_ms and not is_eng:
        add("晨星反轉", 35)
    if base_bo:
        add("築底突破", 40)
    if ((cp < op and c > o and c >= cp + (op - cp) * 0.5 and pct >= 2.5) or (c > o and pct >= 3.5 and u_shd <= body * 0.35) or reclaim_240) \
            and not (is_eng or is_ms or base_bo):
        add("長紅反攻", 30)
    if not tags and deep_bot:
        add("底部止跌", 30)

    sub12 = df.iloc[-13:-1]
    if len(sub12) >= 10:
        hmax, hmin = float(sub12["High"].max()), float(sub12["High"].rolling(4).max().dropna().min())
        if hmax > 0 and (hmax - hmin) / hmax <= 0.025 and float(sub12["Low"].iloc[6:].min()) > float(sub12["Low"].iloc[:6].min()) * 1.012 and c >= hmax * 0.995:
            add("上升三角", 30)

    if len(df) >= 35:
        l1, l2, mid = _swings(df, "W")
        if len(mid) >= 5 and l1 > 0:
            neck = float(mid["High"].max())
            if l2 >= l1 * 0.985 and (neck - l1) / l1 >= 0.045 and cp <= neck * 1.005 and c > neck and c > o and float(vs.iloc[-1]) > float(vs.iloc[-11:-1].mean()) * 1.15:
                add("W底突破", 45)

    if len(df) >= 25:
        pole_low, pole_high, flag = float(df["Low"].iloc[-24:-10].min()), float(df["High"].iloc[-16:-6].max()), df.iloc[-8:-1]
        if pole_low > 0 and (pole_high - pole_low) / pole_low >= 0.14 and len(flag) >= 6:
            fh1, fh2 = float(flag["High"].iloc[:3].max()), float(flag["High"].iloc[-3:].max())
            fl1, fl2 = float(flag["Low"].iloc[:3].min()), float(flag["Low"].iloc[-3:].min())
            if fh2 < fh1 and fl2 <= fl1 and fl2 > pole_low + (pole_high - pole_low) * 0.45 \
                    and float(flag["Volume"].mean()) < float(vs.iloc[-20:-8].mean()) * 0.85 and c > fh2 and c > o and pct >= 2.0:
                add("看漲旗型", 40)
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

    # 3. 自適應多時間尺度艾略特波浪理論（優先讀取看板側邊欄滑桿，其次 rules.json）
    scales = st.session_state.get("wave_cfg") or (
        (R["wave_short_days"], R["wave_short_scale"], "中短"),
        (R["wave_long_days"], R["wave_long_scale"], "大浪"),
    )
    atr_v = float(calc_atr(df, 14).iloc[-1]) if len(df) >= 15 else c * 0.025
    atr_pct = (atr_v / max(c, 1e-6)) if not pd.isna(atr_v) else 0.025
    base_zz = min(max(atr_pct * 3.2, 0.04), 0.14)  # 依個股波動自動調整 4% ~ 14%
    vol_ok = float(vs.iloc[-1]) > float(vs.iloc[-11:-1].mean()) * 1.2

    for lookback, scale, lvl_tag in scales:
        if len(df) < lookback:
            continue
        zz = min(max(base_zz * scale, 0.035), 0.16)
        w_df = df.iloc[-lookback:-1]
        pivots, trend_w, last_p, last_i = _zigzag(w_df, zz)

        if len(pivots) >= 4:
            p0, p1, p2, p3 = pivots[-4], pivots[-3], pivots[-2], pivots[-1]
            # 🌊 第3浪主升突破（含 Fib 時間窗加分）
            if p1[0] == "L" and p2[0] == "H" and p3[0] == "L":
                w1_len, t1 = p2[2] - p1[2], max(p2[1] - p1[1], 1)
                ret2, t2 = (p2[2] - p3[2]) / max(w1_len, 1e-6), max(p3[1] - p2[1], 1)
                fib_time_bonus = 10 if any(abs(t2 / t1 - r) <= 0.25 for r in (0.618, 1.0, 1.618)) else 0
                if w1_len > 0 and p3[2] > p1[2] * 1.01 and 0.35 <= ret2 <= 0.80 \
                        and cp <= p2[2] * 1.005 and c > p2[2] and c > o and vol_ok:
                    tag_nm = f"🌊第3浪主升({lvl_tag})"
                    if tag_nm not in tags:
                        add(tag_nm, 50 + fib_time_bonus)

            # 🌊 ABC修正C浪止跌（含 Fib 時間對稱加分）
            if p0[0] == "H" and p1[0] == "L" and p2[0] == "H" and p3[0] == "L":
                wa_len, wc_len = p0[2] - p1[2], p2[2] - p3[2]
                ta, tc = max(p1[1] - p0[1], 1), max(p3[1] - p2[1], 1)
                fib_time_bonus = 10 if any(abs(tc / ta - r) <= 0.25 for r in (0.618, 1.0, 1.618)) else 0
                if wa_len > 0 and p2[2] < p0[2] and 0.60 <= (wc_len / wa_len) <= 1.65 \
                        and l >= p3[2] * 0.985 and c > o and c > cp:
                    tag_nm = f"🌊C浪止跌({lvl_tag})"
                    if tag_nm not in tags:
                        add(tag_nm, 45 + fib_time_bonus)

        if len(pivots) >= 5:
            p0, p1, p2, p3, p4 = pivots[-5], pivots[-4], pivots[-3], pivots[-2], pivots[-1]
            # 🌊 第4浪低接（0->1->2->3主升->4回測不破1浪高）
            if p0[0] == "L" and p1[0] == "H" and p2[0] == "L" and p3[0] == "H" and p4[0] == "L":
                w1_len, w3_len = p1[2] - p0[2], p3[2] - p2[2]
                if w1_len > 0 and w3_len >= w1_len * 1.1 and p4[2] >= p1[2] * 0.985 \
                        and abs(l - p1[2]) / p1[2] <= 0.04 and c > o and c > cp:
                    tag_nm = f"🌊第4浪低接({lvl_tag})"
                    if tag_nm not in tags:
                        add(tag_nm, 45)
    return tags, bonus



def detect_sell(df, rsi=None):
    """高檔反轉、M 頭破頸線與反彈遇 Fib 壓力收黑型態"""
    if len(df) < 60:
        return []
    o, h, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Close")]
    op, cp = float(df["Open"].iloc[-2]), float(df["Close"].iloc[-2])
    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    ma20, ma20p = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(20).mean().iloc[-2])
    ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
    h20 = float(df["High"].iloc[-20:].max())
    rsi = float(calc_rsi(df["Close"], 14).iloc[-1]) if rsi is None else rsi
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

    # 新增：低檔反彈觸及 Fib 0.500 或 0.618 壓力區收黑（短線停利提示）
    sub60 = df.iloc[-60:]
    h60, l60 = float(sub60["High"].max()), float(sub60["Low"].min())
    sw = h60 - l60
    if sw > 0 and c < ma60 and c < o and not tags:
        f5, f6 = h60 - sw * 0.5, h60 - sw * 0.618
        hit_fib = any(h >= lv * 0.992 and c <= lv * 1.015 for lv in (f5, f6))
        if hit_fib and (c < cp or (h - o) >= abs(c - o) * 0.5):
            tags.append("反彈遇壓")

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
            if c < neck * 0.995 and cp >= neck * 0.995 and "M頭破頸線" not in tags:
                tags.append("M頭破頸線")
    return tags


# ================= K 線圖 =================
def render_chart(df, title):
    days = st.radio("🗓️ K 線天數：", (30, 60, 120, 180), index=1, horizontal=True, format_func=lambda x: f"近 {x} 日", key=f"cd_{title}")
    init_lb = min(days, len(df))
    lb = min(250, len(df))
    sub = df.iloc[-lb:]
    ds = [d.strftime("%Y/%m/%d") if d.year != df.index[-1].year else d.strftime("%m/%d") for d in sub.index]
    hw, lw = float(sub["High"].iloc[-init_lb:].max()), float(sub["Low"].iloc[-init_lb:].min())

    fig = go.Figure([go.Candlestick(
        x=ds, open=sub["Open"], high=sub["High"], low=sub["Low"], close=sub["Close"],
        name="日K", increasing_line_color="#EF4444", decreasing_line_color="#22C55E",
        increasing_fillcolor="#EF4444", decreasing_fillcolor="#22C55E",
    )])

    for p, nm, col, dash in [(20, "月線", "#F59E0B", "solid"), (60, "季線", "#3B82F6", "solid"), (120, "半年線", "#8B5CF6", "dot"), (240, "年線", "#475569", "dashdot")]:
        if len(df) >= p:
            fig.add_trace(go.Scatter(x=ds, y=df["Close"].rolling(p).mean().iloc[-lb:], mode="lines", name=nm, visible="legendonly", line=dict(color=col, width=1.4, dash=dash)))

    st_line_full, st_dir_full = calc_supertrend(df, period=10, multiplier=3.0)
    st_line_sub, st_dir_sub = st_line_full.iloc[-lb:].values, st_dir_full.iloc[-lb:].values
    fig.add_trace(go.Scatter(x=ds, y=np.where(st_dir_sub == 1, st_line_sub, np.nan), mode="lines", name="ST支撐", line=dict(color="#0D9488", width=2.0), connectgaps=False))
    fig.add_trace(go.Scatter(x=ds, y=np.where(st_dir_sub == -1, st_line_sub, np.nan), mode="lines", name="ST壓力", line=dict(color="#BE185D", width=1.8, dash="dash"), connectgaps=False))

    # 買賣訊號標記（精簡字體與偏移，避免互相遮擋）
    bx, by, bt, sx, sy, stxt = [], [], [], [], [], []
    off, gap_min = len(df) - lb, max(3, lb // 12)
    holding, entry_p, entry_idx, peak_p = False, 0.0, 0, 0.0
    rsi_all = calc_rsi(df["Close"], 14)
    for idx in range(lb):
        if off + idx < 60:
            continue
        sl = df.iloc[:off + idx + 1]
        cur_c, cur_h, cur_l = float(sub["Close"].iloc[idx]), float(sub["High"].iloc[idx]), float(sub["Low"].iloc[idx])
        b, _ = detect_patterns(sl, True, rsi_all.iloc[off + idx])
        if int(st_dir_full.iloc[off + idx]) == 1 and int(st_dir_full.iloc[off + idx - 1]) == -1:
            b = ["ST翻綠"] + b
        s = detect_sell(sl, rsi_all.iloc[off + idx])

        if not holding and b and (not bx or idx - ds.index(bx[-1]) >= gap_min):
            bx.append(ds[idx]); by.append(cur_l * 0.982); bt.append(" ".join(b))
            holding, entry_p, entry_idx, peak_p = True, cur_c, idx, cur_c
        elif holding:
            peak_p = max(peak_p, cur_h)
            sell_reasons = list(s)
            if cur_c <= entry_p * (1 - R["close_stop"]):
                sell_reasons.append(f"停損(-{R['close_stop']*100:.1f}%)")
            elif peak_p >= entry_p * (1 + R["be_trigger"]) and cur_c <= entry_p * (1 + R["be_lock"]):
                sell_reasons.append("保本出")
            elif cur_c >= entry_p * (1 + R["take_profit"]):
                sell_reasons.append(f"停利(+{R['take_profit']*100:.0f}%)")
            elif idx - entry_idx >= R["max_hold"]:
                sell_reasons.append(f"到期({R['max_hold']}日)")

            if sell_reasons and (not sx or idx - ds.index(sx[-1]) >= gap_min):
                sx.append(ds[idx]); sy.append(cur_h * 1.018); stxt.append(" ".join(sell_reasons))
                holding = False

    if bx:
        fig.add_trace(go.Scatter(x=bx, y=by, mode="markers", name="買點", text=bt, hoverinfo="x+text", marker=dict(symbol="triangle-up", size=10, color="#EF4444")))
        for k, (x_v, y_v, txt_v) in enumerate(zip(bx, by, bt)):
            fig.add_annotation(
                x=x_v, y=y_v, text=f"<b>{txt_v}</b>",
                showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor="rgba(220,38,38,0.4)",
                ax=0, ay=16 + (k % 2) * 18,
                font=dict(color="#DC2626", size=10),
                bgcolor="rgba(254,242,242,0.92)", bordercolor="rgba(220,38,38,0.3)", borderwidth=1, borderpad=2
            )
    if sx:
        fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", name="賣點", text=stxt, hoverinfo="x+text", marker=dict(symbol="triangle-down", size=10, color="#16A34A")))
        for k, (x_v, y_v, txt_v) in enumerate(zip(sx, sy, stxt)):
            fig.add_annotation(
                x=x_v, y=y_v, text=f"<b>{txt_v}</b>",
                showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor="rgba(21,128,61,0.4)",
                ax=0, ay=-(16 + (k % 2) * 18),
                font=dict(color="#15803D", size=10),
                bgcolor="rgba(240,253,244,0.92)", bordercolor="rgba(21,128,61,0.3)", borderwidth=1, borderpad=2
            )

    # 🌊 自適應多時間尺度波浪理論（永遠保留中短與大浪圖例，以波浪轉折算買賣點）
    w_scales = st.session_state.get("wave_cfg") or (
        (R["wave_short_days"], R["wave_short_scale"], "中短"),
        (R["wave_long_days"], R["wave_long_scale"], "大浪"),
    )
    atr_v = float(calc_atr(df, 14).iloc[-1]) if len(df) >= 15 else float(df["Close"].iloc[-1]) * 0.025
    atr_pct = (atr_v / max(float(df["Close"].iloc[-1]), 1e-6)) if not pd.isna(atr_v) else 0.025
    base_zz = min(max(atr_pct * 3.2, 0.04), 0.14)
    view_start = df.index[-lb]
    fib_hi, fib_lo, fib_tag, wave_is_down = hw, lw, "", False
    labeled = set()

    for lookback, scale, lvl_tag in list(w_scales):
        if len(df) < max(int(lookback) // 2, 40):
            continue
        zz = min(max(base_zz * scale, 0.035), 0.18)
        w_df = df.iloc[-int(lookback):]
        pivots, trend_w, last_p, last_i = _zigzag(w_df, zz)
        pivots.append(("H" if trend_w == 1 else "L", last_i, last_p))

        if len(pivots) >= 2:
            p_prev, p_last = pivots[-2][2], pivots[-1][2]
            fib_hi, fib_lo = max(p_prev, p_last), min(p_prev, p_last)
            wave_is_down = p_prev > p_last
            fib_tag = f"{lvl_tag}"

        vis_piv = []
        for t, i, p in pivots:
            if w_df.index[i] >= view_start:
                d_str = w_df.index[i].strftime("%m/%d")
                vis_piv.append((d_str, p, t, "" if (d_str, t) in labeled else t))
                labeled.add((d_str, t))
        if len(vis_piv) >= 2:
            w_color = "#7C3AED" if lvl_tag == "中短" else "#D97706"
            fig.add_trace(go.Scatter(
                x=[x[0] for x in vis_piv],
                y=[x[1] for x in vis_piv],
                mode="lines+markers+text",
                text=[x[3] for x in vis_piv],
                textposition=["top center" if x[2] == "H" else "bottom center" for x in vis_piv],
                textfont=dict(size=9, color=w_color),
                line=dict(color=w_color, width=1.6, dash="dot"),
                marker=dict(size=5, color=w_color),
                name=f"🌊{lvl_tag}浪",
            ))

    # 🎯 專業看盤軟體設計：水平線只畫線，所有價位標籤整齊排在「圖表正右方外側邊欄」，100% 不壓到任何一根 K 線！
    is_etf_chart = str(title).strip().startswith("00")
    ft_c = lambda v: fmt_tick(v, is_etf_chart)
    fib_sw = max(fib_hi - fib_lo, 1e-6)
    lvl_specs = [
        (0.500, "#7C3AED", "賣壓0.5" if wave_is_down else "買點0.5", 10),
        (0.618, "#DB2777", "強壓0.618" if wave_is_down else "黃金0.618", 0),
        (0.786, "#475569", "極限0.786" if wave_is_down else "防守0.786", -10),
    ]
    for r, col, nm, y_nudge in lvl_specs:
        v = fib_hi - fib_sw * r
        fig.add_hline(y=v, line_dash="dash", line_color=col, line_width=1.1, opacity=0.8)
        fig.add_annotation(
            xref="paper", x=1.008, xanchor="left",
            yref="y", y=v, yanchor="middle", yshift=y_nudge,
            text=f"<b>{nm} {ft_c(v)}</b>",
            showarrow=False,
            font=dict(size=10, color="#FFFFFF"),
            bgcolor=col,
            borderpad=3,
        )

    latest_st, latest_dir = float(st_line_full.iloc[-1]), int(st_dir_full.iloc[-1])
    st_badge = f"🟢 ST多頭支撐: {ft_c(latest_st)} ｜ 波浪基準: {fib_tag}浪" if latest_dir == 1 else f"🔴 ST空頭壓力: {ft_c(latest_st)} ｜ 波浪基準: {fib_tag}浪"

    fig.update_layout(
        title=dict(text=f"📈 {title}<br><sup>{st_badge}</sup>", font=dict(size=15), y=0.98, x=0),
        dragmode="pan",
        xaxis_rangeslider_visible=False,
        height=560,
        margin=dict(l=40, r=90, t=95, b=35),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", font=dict(size=11)),
        xaxis=dict(type="category", range=[max(0, lb - init_lb) - 0.5, lb - 0.5], nticks=14, tickangle=0, showgrid=True, gridcolor="rgba(128,128,128,0.12)"),
        yaxis=dict(fixedrange=False, range=[lw * 0.96, hw * 1.04], showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displayModeBar": False,
            "displaylogo": False,
        },
    )
    # 🏦 在 K 線圖下方自動顯示「主力與大戶籌碼面板」
    import re
    sid_match = re.search(r"(\d{4})", str(title))
    if sid_match and FINMIND_TOKEN:
        chip = analyze_chips_detail(sid_match.group(1), FINMIND_TOKEN)
        if chip:
            pos_pct = int((chip["score"] + 1.0) * 50)
            st.markdown(f"""
            <div style="border:1px solid rgba(128,128,128,0.28);border-radius:12px;padding:16px 20px;margin-top:8px;background:rgba(128,128,128,0.05);">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
                <div>
                  <div style="font-size:1.15rem;font-weight:700;">🏦 主力與大戶籌碼追蹤</div>
                  <div style="font-size:1.0rem;font-weight:700;color:{chip['color']};margin-top:4px;">{chip['verdict']}</div>
                  <div style="font-size:0.8rem;opacity:0.7;margin-top:2px;">籌碼最新統計日：{chip['hold_date'] or '近20日'}</div>
                </div>
                <div style="min-width:220px;flex:0 1 280px;">
                  <div style="font-weight:700;color:{chip['color']};margin-bottom:4px;">籌碼多空指標：{chip['score']:+.2f}</div>
                  <div style="position:relative;height:8px;background:linear-gradient(90deg,#EF4444,#F59E0B,#22C55E);border-radius:4px;">
                    <div style="position:absolute;top:-5px;left:calc({pos_pct}% - 8px);width:16px;height:16px;border-radius:50%;background:#FFFFFF;border:3px solid #1E293B;"></div>
                  </div>
                  <div style="display:flex;justify-content:space-between;font-size:0.78rem;opacity:0.75;margin-top:4px;">
                    <span>偏空(倒貨)</span><span>中性</span><span>偏多(吸貨)</span>
                  </div>
                </div>
              </div>
              <ul style="margin:12px 0 0 18px;padding:0;font-size:0.9rem;line-height:1.7;">
                <li>{chip['bullets'][0]}</li>
                <li>{chip['bullets'][1]}</li>
                <li>{chip['bullets'][2]}</li>
              </ul>
            </div>
            """, unsafe_allow_html=True)
# ================= 資料來源 =================
@st.cache_data(ttl=30)
def get_twii(lb=60):
    try:
        df = yf.download("^TWII", period="18mo", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) < 60:
            return None
        lp, lprev, hdr = None, None, {"User-Agent": "Mozilla/5.0"}
        try:
            s, base = requests.Session(), "https://mis.twse." + "com.tw/stock/"
            s.get(base + "fibest.jsp", headers=hdr, timeout=4)
            r = s.get(base + "api/getStockInfo.jsp?ex_ch=tse_t00.tw&json=1&delay=0", headers=hdr, timeout=4).json()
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
                meta = requests.get("https://" + "query1." + "finance.yahoo." + "com/v8/finance/chart/%5ETWII", headers=hdr, timeout=4).json()["chart"]["result"][0]["meta"]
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
    for url, suf, kc, kn, ki in [(TWSE_OPENAPI_URL, ".TW", "公司代號", "公司簡稱", "產業別"),
                                 (TPEX_OPENAPI_URL, ".TWO", "公司代號", "公司簡稱", "產業別")]:
        try:
            r = requests.get(url, headers=hdr, timeout=10)
            if r.status_code == 200:
                for x in r.json():
                    c, n, ind = (str(x.get(k, "")).strip() for k in (kc, kn, ki))
                    if len(c) == 4 and c.isdigit() and (not tech or ind in TECH_CODES or ind in TECH_IND):
                        smap[c + suf] = {"id": c, "name": n}
        except Exception:
            pass
    if not any(k.endswith(".TWO") for k in smap):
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
            data = yf.download(batch, period="2y", group_by="ticker", progress=False, threads=True, auto_adjust=True)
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
@st.cache_data(ttl=300)
def dl_single(code):
    df = yf.download(f"{code}.TW", period="2y", progress=False, auto_adjust=True)
    if df.empty:
        df = yf.download(f"{code}.TWO", period="2y", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"])


def inst_5d(sid, token):
    if not token:
        return 0
    try:
        res = requests.get(FINMIND_URL, timeout=6, params={
            "dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": sid,
            "start_date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"), "token": token}).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            return int(round(df[df["date"].isin(sorted(df["date"].unique())[-5:])]["net"].sum() / 1000))
    except Exception:
        pass
    return 0

@st.cache_data(ttl=1800)
def analyze_chips_detail(sid, token):
    """抓取 FinMind 免費開放的三大法人(外資/投信/自營)與融資餘額，判斷主力有沒有跑掉"""
    if not token or not str(sid).isdigit() or str(sid).startswith("00"):
        return None
    try:
        start_d = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d")
        r_inst = requests.get(FINMIND_URL, timeout=7, params={
            "dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": sid, "start_date": start_d, "token": token
        }).json()
        r_margin = requests.get(FINMIND_URL, timeout=7, params={
            "dataset": "TaiwanStockMarginPurchaseShortSale", "data_id": sid, "start_date": start_d, "token": token
        }).json()

        inst_5, inst_10, inst_20, f_5, t_5, d_5, last_date = 0, 0, 0, 0, 0, 0, ""
        streak = 0
        if r_inst.get("msg") == "success" and r_inst.get("data"):
            df_i = pd.DataFrame(r_inst["data"])
            df_i["net"] = (df_i["buy"] - df_i["sell"]) / 1000.0
            dates_i = sorted(df_i["date"].unique())
            if dates_i:
                last_date = dates_i[-1]
            d5, d10, d20 = set(dates_i[-5:]), set(dates_i[-10:]), set(dates_i[-20:])
            inst_5 = int(round(df_i[df_i["date"].isin(d5)]["net"].sum()))
            inst_10 = int(round(df_i[df_i["date"].isin(d10)]["net"].sum()))
            inst_20 = int(round(df_i[df_i["date"].isin(d20)]["net"].sum()))
            f_5 = int(round(df_i[df_i["date"].isin(d5) & df_i["name"].str.contains("Foreign", na=False)]["net"].sum()))
            t_5 = int(round(df_i[df_i["date"].isin(d5) & df_i["name"].str.contains("Investment_Trust", na=False)]["net"].sum()))
            d_5 = int(round(df_i[df_i["date"].isin(d5) & df_i["name"].str.contains("Dealer", na=False)]["net"].sum()))
            daily_net = df_i.groupby("date")["net"].sum().reindex(dates_i).fillna(0).tolist()
            for v in reversed(daily_net):
                if v > 0 and streak >= 0:
                    streak += 1
                elif v < 0 and streak <= 0:
                    streak -= 1
                else:
                    break

        m_diff5, m_bal = 0, 0
        if r_margin.get("msg") == "success" and r_margin.get("data"):
            df_m = pd.DataFrame(r_margin["data"]).sort_values("date")
            if len(df_m) >= 6:
                m_bal = int(df_m["MarginPurchaseTodayBalance"].iloc[-1])
                m_diff5 = int(m_bal - df_m["MarginPurchaseTodayBalance"].iloc[-6])

        # 綜合計算主力動向分數 (-1.0 ~ +1.0)
        score = max(min(inst_5 / 2500.0, 0.45), -0.45) + max(min(inst_20 / 8000.0, 0.35), -0.35) - max(min(m_diff5 / 2000.0, 0.20), -0.20)
        score = round(max(min(score, 1.0), -1.0), 2)

        if score >= 0.20:
            verdict, color = "🟢 主力法人持續吃貨 — 籌碼偏多（沒跑）", "#16A34A"
        elif score <= -0.20:
            verdict, color = "🔴 法人連續倒貨／散戶融資接刀 — 主力有跑掉跡象", "#DC2626"
        else:
            verdict, color = "🟡 土洋對作／籌碼換手整理 — 中性觀察", "#D97706"

        streak_txt = f"連買 {streak} 日" if streak > 0 else (f"連賣 {abs(streak)} 日" if streak < 0 else "買賣互見")
        margin_txt = f"融資近5日 <b>{m_diff5:+,} 張</b>（餘額 {m_bal:,} 張，{'散戶融資增、籌碼轉亂' if m_diff5 > 200 else ('融資減肥、籌碼安定' if m_diff5 < -200 else '水位穩定')}）"
        bullets = [
            f"<b>三大法人近 5 日</b> 合計 <b>{inst_5:+,} 張</b>（<b>{streak_txt}</b>），其中外資 {f_5:+,} 張、投信 {t_5:+,} 張、自營 {d_5:+,} 張。",
            f"<b>中長線波段籌碼</b> 近 10 日累計 <b>{inst_10:+,} 張</b>、近 20 日累計 <b>{inst_20:+,} 張</b>（{'波段大戶持續布局' if inst_20 > 0 else '波段資金持續撤出'}）。",
            f"<b>散戶融資動向</b> {margin_txt}。",
        ]
        return {"score": score, "verdict": verdict, "color": color, "bullets": bullets, "hold_date": last_date}
    except Exception:
        return None

# ================= 即時報價（證交所 MIS，供自選股分頁「⚡ 即時股價」使用）=================
MIS_BASE = "https://mis.twse." + "com.tw/stock/"


@st.cache_data(ttl=20)
def get_live(codes):
    """一次查多檔盤中即時報價；回傳 ({代號: 報價}, 更新時間)，失敗時報價為空"""
    hdr, out = {"User-Agent": "Mozilla/5.0"}, {}
    ok = lambda v: v not in (None, "-", "")
    try:
        s = requests.Session()
        s.get(MIS_BASE + "fibest.jsp", headers=hdr, timeout=4)
        ex = "|".join(f"{m}_{c}.tw" for c in codes for m in ("tse", "otc"))
        r = s.get(MIS_BASE + f"api/getStockInfo.jsp?ex_ch={ex}&json=1&delay=0", headers=hdr, timeout=6).json()
        for info in r.get("msgArray", []):
            p = info.get("z") if ok(info.get("z")) else info.get("pz")
            if ok(p) and float(p) > 0:
                g = lambda k: float(info[k]) if ok(info.get(k)) else None
                d = str(info.get("d", ""))
                out[str(info.get("c"))] = {"price": float(p), "yesterday": g("y"), "open": g("o"), "high": g("h"), "low": g("l"),
                                           "volume": int(float(info["v"])) * 1000 if ok(info.get("v")) else None,
                                           "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else None}
    except Exception:
        pass
    tw_now = datetime.now(timezone.utc) + timedelta(hours=8)
    missing = [c for c in codes if str(c) not in out]
    if missing:
        try:
            today_str = tw_now.strftime("%Y-%m-%d")
            tickers = [f"{c}{sfx}" for c in missing for sfx in (".TW", ".TWO")]
            yd = yf.download(tickers, period="1d", interval="1m", group_by="ticker", progress=False, threads=True)
            for c in missing:
                for sfx in (".TW", ".TWO"):
                    tk = f"{c}{sfx}"
                    sub = yd[tk] if isinstance(yd.columns, pd.MultiIndex) and tk in yd.columns.get_level_values(0) else (yd if len(tickers) == 1 else None)
                    if sub is not None and not sub.dropna(subset=["Close"]).empty:
                        sub = sub.dropna(subset=["Close"])
                        out[str(c)] = {
                            "price": float(sub["Close"].iloc[-1]),
                            "yesterday": None,
                            "open": float(sub["Open"].iloc[0]),
                            "high": float(sub["High"].max()),
                            "low": float(sub["Low"].min()),
                            "volume": int(sub["Volume"].sum()),
                            "date": today_str,
                        }
                        break
        except Exception:
            pass
    return out, tw_now.strftime("%H:%M:%S")


def volume_factor(day, now):
    """盤中成交量推估倍數（與 scanner_bot 同一公式）：只有「報價日＝今天、平日 09:00~13:30」才把已開盤量換算成全日量（至少以 alert_min_elapsed 分鐘計）；盤後、假日、報價是舊資料時一律 1.0"""
    if day != now.strftime("%Y-%m-%d") or now.weekday() >= 5 or not (dtime(9, 0) <= now.time() <= dtime(13, 30)):
        return 1.0
    elapsed = (now.hour - 9) * 60 + now.minute
    return 1.0 if elapsed >= 270 else 270.0 / max(elapsed, R["alert_min_elapsed"])


def merge_live(df, q):
    """把即時報價併入日K：交易日已有一根就更新，沒有就新增（若報價無效或為 NaN 則安全略過）"""
    p = q.get("price")
    if p is None or pd.isna(p) or float(p) <= 0:
        return df
    p = float(p)
    y = q.get("yesterday")
    y = float(y) if (y is not None and not pd.isna(y) and float(y) > 0) else None
    o = float(q["open"]) if (q.get("open") and not pd.isna(q["open"])) else p
    h = float(q["high"]) if (q.get("high") and not pd.isna(q["high"])) else p
    l = float(q["low"]) if (q.get("low") and not pd.isna(q["low"])) else p
    v = q.get("volume")
    day = q.get("date") or (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%Y-%m-%d")
    df, loc = df.copy(), df.columns.get_loc
    v = int(round(v * volume_factor(day, datetime.now(timezone.utc) + timedelta(hours=8)))) if (v and not pd.isna(v)) else v
    if df.index[-1].strftime("%Y-%m-%d") == day:
        df.iloc[-1, loc("Close")] = p
        df.iloc[-1, loc("High")] = max(float(df["High"].iloc[-1]), h)
        df.iloc[-1, loc("Low")] = min(float(df["Low"].iloc[-1]), l)
        df.iloc[-1, loc("Open")] = o
        if v and v > 0:
            df.iloc[-1, loc("Volume")] = v
    else:
        row = df.iloc[[-1]].copy()
        row.index = pd.DatetimeIndex([day]).tz_localize(df.index.tz)
        row["Open"], row["High"], row["Low"], row["Close"] = o, h, l, p
        if v and v > 0:
            row["Volume"] = v
        df = pd.concat([df, row])
    if y and len(df) >= 2:
        df.iloc[-2, loc("Close")] = y
    return df

# ================= 三引擎選股（單檔評估）=================
def scan_stock(df, info, is_bear, min_vol, min_price, only_pat):
    """回傳 (引擎A, 引擎B, 引擎C)，各為表格列 dict 或 None"""
    none = (None, None, None)
    cl, op, hi, lo, vo = (df[k] for k in ("Close", "Open", "High", "Low", "Volume"))
    v5, cv, cc = float((vo / 1000).rolling(5).mean().iloc[-1]), float(vo.iloc[-1]) / 1000, float(cl.iloc[-1])
    if v5 < min_vol or cc < min_price or detect_sell(df):
        return none
    m5, m20, m120 = (float(cl.rolling(p).mean().iloc[-1]) for p in (5, 20, 120))
    m60s = cl.rolling(60).mean()
    m60, m60_20 = float(m60s.iloc[-1]), float(m60s.iloc[-21])
    m240 = float(cl.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    rs = calc_rsi(cl, 14)
    rsi, prsi, atr = float(rs.iloc[-1]), float(rs.iloc[-2]), float(calc_atr(df, 14).iloc[-1])
    if pd.isna(atr) or m60_20 <= 0 or m60 <= 0 or m20 <= 0:
        return none
    st_line_s, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
    st_val, st_dir, prev_st_dir = float(st_line_s.iloc[-1]), int(st_dir_s.iloc[-1]), int(st_dir_s.iloc[-2])
    if pd.isna(st_val):
        return none

    cp, lp = float(cl.iloc[-2]), float(lo.iloc[-2])
    co, ch, clow = float(op.iloc[-1]), float(hi.iloc[-1]), float(lo.iloc[-1])
    pct, vr, b60, b20 = (cc - cp) / cp * 100, cv / v5, (cc - m60) / m60, (cc - m20) / m20
    ptags, pbonus = detect_patterns(df)
    st_flip_green = st_dir == 1 and prev_st_dir == -1
    if st_flip_green:
        ptags.insert(0, "🟢ST翻綠")
        pbonus += 35
    if only_pat and not ptags:
        return none
    pstr = " ".join(ptags) if ptags else "—"
    is_etf = info["id"].startswith("00")
    ft = lambda v: fmt_tick(v, is_etf)

    box_r = (float(hi.iloc[-6:-1].max()) - float(lo.iloc[-6:-1].min())) / max(float(lo.iloc[-6:-1].min()), 1e-6)
    near = lambda lv, tol: abs(cc - lv) / lv <= tol or abs(clow - lv) / lv <= tol
    tgt_p, tgt_txt, _, _, lock = calc_dynamic_target(df, cc, m20, m60, is_etf)

    def row(suffix, level, buy, sell, stop, sk):
        return {"代號": info["id"], "名稱": f"{info['name']} {suffix}", "型態": pstr, "位階": level, "現價": f"{ft(cc)} ({pct:+.1f}%)",
                "買點": buy, "賣點": sell, "防守": stop, "sk": sk, "_df": df, "_lbl": f"{info['id']} {info['name']} {suffix}"}

    a = b = c_ = None
    # 引擎 A：SuperTrend 與均線型態雙軌順勢突破（含波浪第3浪主升、一陽穿三線獨立入選）
    is_pat_bo = any(k in pstr for k in ("看漲旗型", "W底突破", "上升三角", "築底突破", "一陽穿三線", "🌊第3浪主升"))
    cond_a1 = (cc > m20 > m60 > m120 and st_dir == 1 and (m60 - m60_20) / m60_20 >= 0.015 and b60 <= 0.22
               and (box_r <= 0.095 or is_pat_bo) and cc > float(cl.iloc[-21:-1].max()) and vr >= 1.20)
    cond_a2 = st_flip_green and cc > m60 and cc > m20 and m60 >= m60_20 * 0.995 and b60 <= 0.16 and vr >= 1.50
    cond_a_wave = any(k in pstr for k in ("🌊第3浪主升", "一陽穿三線")) and cc > m20 and vr >= 1.15
    if ((cond_a1 or cond_a2) and cc > co and (ch - cc) <= (cc - co) * R["a_shadow_live"] and 1.5 <= pct <= 9.5 and 48 <= rsi <= 80) or (cond_a_wave and cc > co):
        dyn_stop = min(cc * 0.975, max(cc * STOP_M, st_val))
        sig_a = "🌊第3浪主升" if "🌊第3浪主升" in pstr else ("一陽穿三線" if "一陽穿三線" in pstr else ("ST翻綠爆量" if cond_a2 and not cond_a1 else "主升突破"))
        a = row(f"({sig_a})", f"量{vr:.1f}x/RSI{rsi:.0f}", f"{ft(cc * 0.995)}~{ft(cc * 1.01)}",
                f"目標{tgt_txt}｜{lock}｜守ST({ft(st_val)})/5日({ft(m5)})", f"收盤破 {ft(dyn_stop)} ({(dyn_stop - cc) / cc * 100:.1f}%)",
                pbonus + vr * 10 + (20 if cond_a2 else 0))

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
            sig_b = "🌊第4浪低接" if cond_b_wave else ("🔥季線共振" if conf else "📐低接")
            b = row(sig_b, f"Fib{'618' if hf == f6 else '500'}/RSI{rsi:.0f}" if hf else f"第4浪/RSI{rsi:.0f}",
                    f"{ft(base_p * 0.99)}~{ft(base_p * 1.005)}", f"{tgt_txt}｜{lock}",
                    f"收盤破 {ft(max(f7, cc * STOP_M))} ({STOP_TXT})", pbonus + (100 if conf else 0) + (55 - rsi))

    # 引擎 C：高勝率左側超跌低接（含波浪C浪止跌、島狀反轉獨立入選，放寬空頭限制）
    if sw > 0:
        n120 = near(m120, 0.04)
        n240 = m240 is not None and not pd.isna(m240) and near(m240, 0.04)
        nf7 = near(f7, 0.035)
        right_turn = (cc >= m5 * 0.99 or cc > co) and rsi >= prsi * 0.98
        cond_c_wave = any(k in pstr for k in ("🌊C浪止跌", "島狀反轉")) and cc > co and rsi <= 58 and b20 <= 0.08
        rsi_lim = (R["c_rsi_bear"] + 6) if is_bear else (R["c_rsi"] + 5)
        if ((n120 or n240 or nf7) and (rsi <= rsi_lim or b20 <= -(R["c_bias"] * 0.85)) and right_turn) or cond_c_wave:
            stag = "🌊C浪止跌" if "🌊C浪止跌" in pstr else ("島狀反轉" if "島狀反轉" in pstr else ("🧲年線" if n240 else ("🧲半年線" if n120 else "🧲Fib786")))
            c_ = row(stag, f"乖離{b20 * 100:.1f}%/RSI{rsi:.0f}", f"{ft(cc * 0.985)}~{ft(cc)}",
                  f"{tgt_txt}｜{lock}", f"收盤破 {ft(cc * STOP_M)} ({STOP_TXT})",
                     pbonus * 2 + (45 - rsi))
    return a, b, c_

# ================= 2 年歷史回測 =================
def bt_exit(eng, i, n, ep, S, P):
    """進場後最多持有 max_hold 日；回傳 (出場價, 出場原因, 持有天數)"""
    stop_lvl, disaster, tp = ep * (1 - P.sl / 100), ep * DIS_M, ep * (1 + P.tp / 100)
    armed, cm20, mv = False, False, "移動保本" in P.ext
    j = 1
    for j in range(1, min(R["max_hold"] + 1, n - i)):
        dc, dh, dl, do, dm5, dm20 = (float(S[k].iloc[i + j]) for k in ("cl", "hi", "lo", "op", "m5", "m20"))
        if P.be_lock and dh >= ep * BE_M:
            armed = True
        if dh >= tp:
            return max(do, tp), "達停利上限", j
        if dc > dm20:
            cm20 = True
        if mv and eng not in ("🚀引擎A突破", "🟢ST翻綠爆量") and dh >= dm20 and dm20 >= ep * 1.025:
            return dm20, "觸及月線停利", j
        if cm20 and dc < dm5 and dc >= ep * 1.02:
            return dc, ("破5日線移動停利" if mv else "破5日線停利"), j
        if armed and dc <= ep * LOCK_M:
            return max(dc, ep * LOCK_M), f"移動保本鎖利(+{LOCK_PCT}%)", j
        if P.close_sl:
            if dl <= disaster:
                return min(do, disaster), "極端災難停損", j
            if dc <= stop_lvl:
                return dc, "收盤破停損線", j
        elif dl <= stop_lvl:
            return min(do, stop_lvl), "盤中觸價停損", j
    return float(S["cl"].iloc[min(i + R["max_hold"], n - 1)]), "時間到期", j


def bt_ticker(tk, df, tw, tw_m60, P):
    cl, hi, lo, op, vo = (df[k] for k in ("Close", "High", "Low", "Open", "Volume"))
    m5, m20, m60, m120, m240 = [cl.rolling(p).mean() for p in (5, 20, 60, 120, 240)]
    rs, vm5, h60, l60 = calc_rsi(cl, 14), vo.rolling(5).mean(), hi.rolling(60).max(), lo.rolling(60).min()
    _, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
    S = {"cl": cl, "hi": hi, "lo": lo, "op": op, "m5": m5, "m20": m20}
    all_eng = "全天候" in P.eng
    trades, i, n = [], 262, len(df)
    while i < n - 1:
        cc, clw, ch, co, pc, pl = (float(s.iloc[j]) for s, j in ((cl, i), (lo, i), (hi, i), (op, i), (cl, i - 1), (lo, i - 1)))
        v5, v20, v60, v60p, v120, v240, v240p = (float(m5.iloc[i]), float(m20.iloc[i]), float(m60.iloc[i]), float(m60.iloc[i - 20]),
                                                 float(m120.iloc[i]), float(m240.iloc[i]), float(m240.iloc[i - 20]))
        rv, prv, sw = float(rs.iloc[i]), float(rs.iloc[i - 1]), float(h60.iloc[i] - l60.iloc[i])
        if pd.isna(v240) or pd.isna(v240p) or pd.isna(rv) or v20 <= 0 or v60 <= 0 or sw <= 0:
            i += 1
            continue
        dt = df.index[i]
        bull = float(tw.loc[dt, "Close"]) >= float(tw_m60.loc[dt]) if dt in tw.index and not pd.isna(tw_m60.loc[dt]) else True
        pct, vr, b20, b60, eng = (cc - pc) / pc * 100, float(vo.iloc[i]) / max(float(vm5.iloc[i]), 1), (cc - v20) / v20 * 100, (cc - v60) / v60, None

        st_cur, st_prev = int(st_dir_s.iloc[i]), int(st_dir_s.iloc[i - 1])
        cond_a1 = cc > v20 > v60 > v120 and st_cur == 1 and (v60 - v60p) / v60p >= 0.015 and b60 <= 0.22 and cc > float(cl.iloc[i - 20:i].max()) and vr >= 1.20
        cond_a2 = P.st_bt and (st_cur == 1 and st_prev == -1) and cc > v60 and cc > v20 and v60 >= v60p * 0.995 and b60 <= 0.16 and vr >= 1.50
        if ("引擎 A" in P.eng or all_eng) and (cond_a1 or cond_a2) and cc > co and (ch - cc) <= (cc - co) * R["a_shadow_bt"] and 1.8 <= pct <= 9.0 and 52 <= rv <= 76:
            eng = "🟢ST翻綠爆量" if (cond_a2 and not cond_a1) else "🚀引擎A突破"
        h60i = float(h60.iloc[i])
        if not eng and ("引擎 B" in P.eng or all_eng):
            f5, f6 = h60i - sw * 0.5, h60i - sw * 0.618
            near_fib = abs(cc - f6) / f6 <= 0.025 or abs(clw - f6) / f6 <= 0.025 or abs(cc - f5) / f5 <= 0.025 or abs(clw - f5) / f5 <= 0.025
            k_turn = (cc >= v5 * 0.99 or (min(cc, co) - clw) > abs(cc - co) * 0.6 or cc > co) if P.right_turn else True
            if near_fib and v60 > v60p and rv <= 45 and rv > prv and k_turn:
                eng = "📉引擎B共振"
        if not eng and ("引擎 C" in P.eng or all_eng):
            f7 = h60i - sw * 0.786
            turn_ok = ((cc > v5) and (rv > prv) and (cc >= pl or cc > co)) if P.right_turn else (cc >= pl or cc > co)
            long_ok = (v240 >= v240p * 0.995) if P.right_turn else True
            if (abs(cc - v240) / v240 <= 0.035 or abs(cc - v120) / v120 <= 0.035 or abs(cc - f7) / f7 <= 0.03) \
                    and (rv <= (min(P.rsi, 28) if not bull else P.rsi) or b20 <= -P.bias) and turn_ok and long_ok:
                eng = "🧲引擎C低接"
        if not eng:
            i += 1
            continue
        xp, xr, hd = bt_exit(eng, i, n, cc, S, P)
        trades.append({"引擎": eng, "代號": tk.split(".")[0], "進場日": dt.strftime("%Y-%m-%d"), "環境": "多頭" if bull else "空頭", "出場": xr, "天數": hd,
                       "淨報酬(%)": round(((xp - cc) / cc - FEE) * 100, 2)})
        i += hd + 1
    return trades


# ================= 頁面 =================
twii = get_twii(60)
if twii:
    try:
        _t1m = yf.download("^TWII", period="1d", interval="1m", progress=False)
        if isinstance(_t1m.columns, pd.MultiIndex):
            _t1m.columns = _t1m.columns.get_level_values(0)
        if not _t1m.dropna(subset=["Close"]).empty:
            _live_idx = float(_t1m.dropna(subset=["Close"])["Close"].iloc[-1])
            _prev_idx = twii["close"] - twii["diff"]
            twii = {**twii, "close": _live_idx, "diff": _live_idx - _prev_idx, "pct": (_live_idx - _prev_idx) / max(_prev_idx, 1e-6) * 100}
    except Exception:
        pass
is_bear = bool(twii and twii["close"] < twii["ma60"])

with st.sidebar:
    st.header("🎯 三引擎選股設定")
    only_tech = st.toggle("💻 鎖定電子 / AI 族群", True)
    min_vol = st.number_input("5日均量下限 (張)", 300, 10000, R["min_vol"], 100)
    min_price = st.number_input("最低股價 (元)", 10, 200, R["min_price"], 5)
    req_inst = st.checkbox("🏦 法人5日買超才留", value=is_bear)
    only_pat = st.checkbox("🕯️ 只看有型態", False)
    top_n = st.slider("每組顯示檔數 (TOP N)", 3, 10, R["top_n"])
    with st.expander("🌊 波浪理論時間設定"):
        w_short_d = st.slider("中短浪回溯天數", 40, 240, R["wave_short_days"], 10)
        w_short_s = st.slider("中短浪轉折靈敏度", 0.40, 1.00, float(R["wave_short_scale"]), 0.05)
        w_long_d = st.slider("大浪回溯天數", 200, 500, R["wave_long_days"], 20)
        w_long_s = st.slider("大浪轉折靈敏度", 0.80, 1.60, float(R["wave_long_scale"]), 0.05)
        st.session_state["wave_cfg"] = (
            (w_short_d, w_short_s, "中短"),
            (w_long_d, w_long_s, "大浪"),
        )
        if st.button("💾 儲存波浪設定至雲端", use_container_width=True):
            if GH_TOKEN and GH_REPO:
                try:
                    import base64
                    gh_host = "api." + "github.com"
                    url = f"https://{gh_host}/repos/{GH_REPO}/contents/rules.json"
                    hdr = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
                    res = requests.get(url, headers=hdr, timeout=10).json()
                    cfg_data = json.loads(base64.b64decode(res["content"]).decode("utf-8"))
                    cfg_data.setdefault("common", {}).update({
                        "wave_short_days": int(w_short_d),
                        "wave_short_scale": round(float(w_short_s), 2),
                        "wave_long_days": int(w_long_d),
                        "wave_long_scale": round(float(w_long_s), 2),
                    })
                    new_b64 = base64.b64encode(json.dumps(cfg_data, ensure_ascii=False, indent=2).encode("utf-8")).decode("utf-8")
                    put_r = requests.put(url, headers=hdr, json={
                        "message": f"Update wave params: {w_short_d}d/{w_long_d}d",
                        "content": new_b64,
                        "sha": res["sha"]
                    }, timeout=10)
                    if put_r.status_code in (200, 201):
                        st.success("✅ 已同步寫入 rules.json！三引擎全面套用")
                    else:
                        st.error(f"寫入失敗：{put_r.status_code}")
                except Exception as e:
                    st.error(f"雲端同步錯誤：{e}")
            else:
                st.warning("尚未設定 GH_TOKEN / GH_REPO")

    if not FINMIND_TOKEN:
        FINMIND_TOKEN = st.text_input("FinMind Token (選填)", type="password")
    if GH_TOKEN and GH_REPO:
        st.success("☁️ 自選股雲端同步已連線")

st.title("📊 台股三引擎看板")
if twii:
    # 🌊 計算大盤即時波浪位階（隨左側波浪天數滑桿同步更新）
    tw_raw = yf.download("^TWII", period="2y", progress=False, auto_adjust=True)
    tw_df = tw_raw.droplevel(1, axis=1) if isinstance(tw_raw.columns, pd.MultiIndex) else tw_raw
    tw_wave_status, tw_wave_sub = "震盪整理中", f"季線 {twii['ma60']:,.0f}（{'空頭' if is_bear else '多頭'}）"
    if tw_df is not None and len(tw_df) >= 60:
        w_scales = st.session_state.get("wave_cfg") or (
            (R["wave_short_days"], R["wave_short_scale"], "中短"),
            (R["wave_long_days"], R["wave_long_scale"], "大浪"),
        )
        lb_s, sc_s, _ = w_scales[0]
        sub_df = tw_df.iloc[-int(lb_s):]
        sub_c = sub_df["Close"]
        pos_pct = (twii["close"] - float(sub_c.min())) / max(float(sub_c.max()) - float(sub_c.min()), 1e-6) * 100

        atr_v = float(calc_atr(tw_df, 14).iloc[-1]) if len(tw_df) >= 15 else twii["close"] * 0.02
        zz = min(max((atr_v / max(twii["close"], 1e-6)) * 3.2 * sc_s, 0.03), 0.14)
        pivs, tr_w, lp = [], 0, float(sub_c.iloc[0])
        for idx_w in range(1, len(sub_df)):
            hi_w, lo_w = float(sub_df["High"].iloc[idx_w]), float(sub_df["Low"].iloc[idx_w])
            if tr_w == 0:
                if hi_w >= lp * (1 + zz): pivs.append(("L", lp)); tr_w, lp = 1, hi_w
                elif lo_w <= lp * (1 - zz): pivs.append(("H", lp)); tr_w, lp = -1, lo_w
            elif tr_w == 1:
                if hi_w > lp: lp = hi_w
                elif lo_w <= lp * (1 - zz): pivs.append(("H", lp)); tr_w, lp = -1, lo_w
            else:
                if lo_w < lp: lp = lo_w
                elif hi_w >= lp * (1 + zz): pivs.append(("L", lp)); tr_w, lp = 1, hi_w

        wave_name = "波段整理"
        est_target = f"區間高 {float(sub_c.max()):,.0f} / 低 {float(sub_c.min()):,.0f}"
        curr_idx = twii["close"]

        if len(pivs) >= 3:
            p1, p2, p3 = pivs[-3], pivs[-2], pivs[-1]
            if tr_w == 1:  # 目前往上：p1(L) -> p2(H) -> p3(L) -> 往上衝
                if p3[1] > p1[1] and not is_bear:
                    wave_name = "主升第3浪推進"
                    w1_rise = p2[1] - p1[1]
                    est_target = f"🎯主升目標：{p3[1] + w1_rise * 1.618:,.0f} ~ {p3[1] + w1_rise * 2.0:,.0f}"
                else:
                    wave_name = "初升第1浪 / B浪反彈"
                    a_drop = p2[1] - p3[1]
                    est_target = f"🎯反彈壓力：{p3[1] + a_drop * 0.5:,.0f} ~ {p3[1] + a_drop * 0.618:,.0f}"
            else:  # 目前往下：p1(H) -> p2(L) -> p3(H) -> 往下殺
                # 若 B 浪高點低於前高(p3 < p1)，或已跌破前波低點(curr_idx < p2)，皆視為空頭修正浪
                if p3[1] < p1[1] or curr_idx < p2[1]:
                    wave_name = "修正C浪趕底"
                    a_drop = (p1[1] - p2[1]) if p3[1] < p1[1] else (p3[1] - p2[1])
                    b_top = p3[1]
                    for mult in (1.0, 1.272, 1.382, 1.618, 2.0, 2.618):
                        t_low = b_top - a_drop * mult
                        if t_low < curr_idx * 0.995:  # 自動找到「低於現價」的下一道費波那契滿足點
                            t_deep = b_top - a_drop * (mult + 0.236)
                            est_target = f"🎯下檔測距({mult:.2f}x)：{t_low:,.0f} ~ {t_deep:,.0f}"
                            break
                else:
                    wave_name = "第2/4浪回檔"
                    up_rise = p3[1] - p2[1]
                    est_target = f"🎯支撐區間：{p3[1] - up_rise * 0.382:,.0f} ~ {p3[1] - up_rise * 0.618:,.0f}"
        elif len(pivs) >= 1 and tr_w == -1:
            wave_name = "主跌浪趕底"
            drop_so_far = pivs[-1][1] - curr_idx
            est_target = f"🎯下檔測距：{curr_idx - drop_so_far * 0.382:,.0f} ~ {curr_idx - drop_so_far * 0.618:,.0f}"

        tw_wave_status = f"{wave_name} ({pos_pct:.0f}%)"
        tw_wave_sub = est_target
    @st.fragment(run_every=30)
    def _render_live_twii():
        _tw = twii
        _tw_ts = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%H:%M:%S")
        try:
            _txt = requests.get("https://" + "tw" + ".quote.finance." + "yahoo" + ".net/quote/q?type=ta&perd=d&mkt=10&sym=%23001", headers={"User-Agent": "Mozilla/5.0"}, timeout=4, verify=False).text
            _j = json.loads(_txt[_txt.find("{"):_txt.rfind("}")+1])
            _ta = (_j.get("ta") or [{}])[-1]
            _li = float(_ta.get("c") or 0)
            _pi = float((_j.get("mem") or {}).get("129") or (_tw["close"] - _tw["diff"]))
            if _li > 1000 and _pi > 1000:
                _tw = {**_tw, "close": _li, "diff": _li - _pi, "pct": (_li - _pi) / _pi * 100}
        except Exception:
            pass

        _ib = bool(_tw["close"] < _tw["ma60"])
        st.markdown("""<style>[data-testid="stMetricDelta"]{font-size:1.35rem !important;font-weight:700 !important;color:#334155 !important;background:#F1F5F9;padding:4px 10px;border-radius:6px;margin-top:4px;}[data-testid="stMetricDelta"] svg{display:none;}</style>""", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric(f"TW 加權指數（⚡ {_tw_ts}）", f"{_tw['close']:,.0f}", f"{_tw['diff']:+,.0f} ({_tw['pct']:+.2f}%) ｜ {tw_wave_sub.replace('↑ ', '').replace('↓ ', '')}")
        c2.metric("🌊 大盤波浪位階", tw_wave_status, f"季線：{_tw['ma60']:,.0f}（乖離 {(_tw['close']/_tw['ma60']-1)*100:+.1f}%）", delta_color="inverse")
        _mkt_wave = f"{tw_wave_status}（{tw_wave_sub.replace('↑ ', '').replace('↓ ', '')}）"
        if _ib:
            st.error(f"🚨 **空頭防守**：低於季線 ({_tw['ma60']:,.0f})｜🌊 **{_mkt_wave}**｜持股 ≤ 30%，引擎 C 置頂、RSI ≤ {R['c_rsi_bear']}。")
        else:
            st.success(f"🟢 **多頭順風**：站上季線 ({_tw['ma60']:,.0f})｜🌊 **{_mkt_wave}**｜ST(10,3)＋ATR 動態鎖利。")

    _render_live_twii()


t3, t1, t2 = st.tabs(["🔔 自選股", "🚀 選股", "📊 回測"])
# ---------- 分頁 1：三引擎全天候選股 ----------
with t1:
    b1, b2 = st.columns(2)
    run_btn = b1.button("🚀 執行掃描", type="primary", use_container_width=True)
    if b2.button("🔄 更新報價", use_container_width=True):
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
            if t in smap:
                for grp, hit in zip((bo, rb, lb), scan_stock(df, smap[t], is_bear, min_vol, min_price, only_pat)):
                    if hit:
                        grp.append(hit)
        bo, rb, lb = [sorted(x, key=lambda i: i["sk"], reverse=True)[:R["cand_top"]] for x in (bo, rb, lb)]
        _cands = [x for grp in (bo, rb, lb) for x in grp]
        with ThreadPoolExecutor(max_workers=8) as _ex:  # 法人資料逐檔 HTTP 改並行，順序與結果不變
            for x, _n in zip(_cands, _ex.map(lambda x: inst_5d(x["代號"], FINMIND_TOKEN), _cands)):
                x["_net"] = _n
        for grp in (bo, rb, lb):
            for x in grp:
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
            if GH_TOKEN and GH_REPO:
                st.session_state["wcodes"] = load_watchlist_gh()
            else:
                q_init = st.query_params.get("watch", "")
                st.session_state["wcodes"] = [x.strip() for x in q_init.split(",") if x.strip().isdigit()] if q_init else ["2330", "2303"]

        sections = [(f"🧲 引擎 C：超跌止跌低接 TOP {top_n}", "半年線/年線/Fib 0.786 支撐＋站上 5 日線＋RSI 勾頭", lb, "ec-amber"),
                    (f"📉 引擎 B：黃金分割共振 TOP {top_n}", "季線上揚回測 Fib 0.5/0.618＋RSI 勾頭", rb, "ec-green"),
                    (f"🚀 引擎 A：順勢突破 TOP {top_n}", "均線多頭突破，或 ST(10,3) 翻綠爆量站上季線", bo, "ec-blue")]
        if not is_bear:
            sections.reverse()
        show_cols = ["代號", "名稱", "型態", "現價", "買點", "賣點", "防守", "5日法人", "位階"]
        for idx_s, (title, desc, items, css) in enumerate(sections):
            st.markdown(f'<div class="ec {css}"><div class="et">{title}（符合 {len(items)} 檔）</div><p class="ed">{desc}</p></div>', unsafe_allow_html=True)
            if not items:
                st.info("今日無符合條件之標的。")
                continue
            top_items = items[:top_n]
            df_show = pd.DataFrame(top_items)[show_cols].copy()
            sel_ev = st.dataframe(
                df_show,
                key=f"df_sec_{idx_s}",
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
            )
            sel_r = sel_ev.selection.rows if sel_ev and sel_ev.selection else []
            if sel_r and sel_r[0] < len(top_items):
                picked_lbl = top_items[sel_r[0]]["_lbl"]
                if st.session_state.get("scan_chart_lbl") != picked_lbl:
                    st.session_state["scan_chart_lbl"] = picked_lbl

            # 保留快速勾選加入/移出自選股（收合在表格下方，不干擾點擊看線）
            with st.expander(f"⭐ 快速增刪自選股（{title.split('：')[0]}）"):
                df_chk = df_show[["代號", "名稱"]].copy()
                df_chk.insert(0, "＋自選", df_chk["代號"].isin(st.session_state["wcodes"]))
                edited_df = st.data_editor(df_chk, key=f"ed_sec_{idx_s}", use_container_width=True, hide_index=True, disabled=["代號", "名稱"],
                                           column_config={"＋自選": st.column_config.CheckboxColumn("＋自選", help="勾選即同步至雲端自選股", default=False)})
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
                    sync_watch(st.session_state["wcodes"])

        if charts:
            st.divider()
            cur_lbl = st.session_state.get("scan_chart_lbl")
            if cur_lbl not in charts:
                cur_lbl = next(iter(charts.keys()))
            render_chart(*charts[cur_lbl])

# ---------- 分頁 2：2 年歷史回測 ----------
with t2:
    st.subheader(f"📊 2 年回測（40 檔電子股，已扣 {FEE * 100:.3f}% 成本）")
    c1, c2, c3 = st.columns(3)
    bt_eng = c1.selectbox("策略引擎", ["🌐 全天候（A+B+C）", "🚀 引擎 A：突破", "📉 引擎 B：黃金分割", "🧲 引擎 C：低接"])
    bt_ext = c2.selectbox("出場機制", ["🛡️ 移動保本＋月線停利（推薦）", "🚀 抱波段（守5日線）"])
    bt_rsi = c3.slider("C 的 RSI ≤", 25, 40, R["c_rsi"])
    c4, c5, c6 = st.columns(3)
    bt_bias, bt_tp, bt_sl = c4.slider("月乖離 ≥%", 5.0, 15.0, round(R["c_bias"] * 100, 6), 0.5), c5.slider("停利 %", 6.0, 18.0, round(R["take_profit"] * 100, 6), 0.5), c6.slider("停損 %", 4.0, 10.0, round(R["close_stop"] * 100, 6), 0.5)
    f1, f2, f3, f4 = st.columns(4)
    use_close_sl = f1.checkbox("✅ 收盤停損", value=True)
    use_be_lock = f2.checkbox(f"✅ 移動保本（+{BE_PCT}%→+{LOCK_PCT}%）", value=True)
    use_right_turn = f3.checkbox("✅ 止跌／年線保護", value=True)
    use_st_bt = f4.checkbox("✅ 含 ST 翻綠爆量", value=True)

    if st.button("🚀 執行回測", type="primary", use_container_width=True):
        P = SimpleNamespace(eng=bt_eng, ext=bt_ext, rsi=bt_rsi, bias=bt_bias, tp=bt_tp, sl=bt_sl,
                            close_sl=use_close_sl, be_lock=use_be_lock, right_turn=use_right_turn, st_bt=use_st_bt)
        with st.spinner("回測中..."):
            sdfs = dl_market(BT_UNIVERSE)
            tw = yf.download("^TWII", period="2y", progress=False, auto_adjust=True)
            if isinstance(tw.columns, pd.MultiIndex):
                tw.columns = tw.columns.get_level_values(0)
            tw_m60, trades = tw["Close"].rolling(60).mean(), []
            for tk, df in sdfs.items():
                if len(df) >= 265:
                    trades += bt_ticker(tk, df, tw, tw_m60, P)
        if trades:
            bdf = pd.DataFrame(trades)
            w = bdf[bdf["淨報酬(%)"] > 0]
            m1, m2, m3 = st.columns(3)
            m1.metric("交易數", f"{len(bdf)} 次")
            m2.metric("勝率", f"{len(w) / len(bdf) * 100:.1f}%")
            m3.metric("平均報酬", f"{bdf['淨報酬(%)'].mean():+.2f}%")
            st.dataframe(bdf.groupby("引擎").agg(次數=("淨報酬(%)", "count"), 勝率=("淨報酬(%)", lambda x: round((x > 0).mean() * 100, 1)), 均報酬=("淨報酬(%)", lambda x: round(x.mean(), 2))).reset_index(), use_container_width=True, hide_index=True)
            st.dataframe(bdf.sort_values("進場日", ascending=False).head(25), use_container_width=True, hide_index=True)
        else:
            st.warning("無歷史訊號。")

# ---------- 分頁 3：自選股階梯支撐監控 ----------
with t3:
    st.subheader("🔔 自選股監控")
    dp = load_daily_picks_gh()
    has_dp = bool(dp and dp.get("all_ids"))
    if has_dp:
        st.info(f"📅 盤後精選 **{dp.get('updated_at', '')}**（{len(dp['all_ids'])} 檔：{', '.join(dp['all_ids'])}）")
    btn_cols = st.columns(2) if has_dp else [st.container()]
    if has_dp and btn_cols[0].button("📥 匯入精選", use_container_width=True):
        cur_list = st.session_state.get("wcodes", load_watchlist_gh())
        merged = list(dict.fromkeys(cur_list + [str(x) for x in dp["all_ids"]]))
        sync_watch(merged, toast=f"✅ 已將盤後精選合併至雲端自選股（共 {len(merged)} 檔）！")
    if btn_cols[-1].button("⚡ 即時股價", use_container_width=True):
        st.session_state["live_on"] = True
        get_live.clear(); dl_single.clear(); get_twii.clear()
        st.rerun()
    fmap = get_stocks(FINMIND_TOKEN, False)
    c2n = {v["id"]: v["name"] for v in fmap.values()}
    n2c = {v["name"]: v["id"] for v in fmap.values()}

    import re
    def parse_code(txt):
        s = str(txt or "").strip().upper()
        m = re.search(r"(?<![0-9A-Za-z])(00\d{3,4}[A-Za-z]?|\d{4})(?![0-9A-Za-z])", s)
        return m.group(1) if m else n2c.get(s, next((cid for cn, cid in n2c.items() if s and s in cn), ""))

    if "wcodes" not in st.session_state:
        if GH_TOKEN and GH_REPO:
            st.session_state["wcodes"] = load_watchlist_gh()
        else:
            q = st.query_params.get("watch", "")
            st.session_state["wcodes"] = [parse_code(x) for x in q.split(",") if parse_code(x)] if q else ["2330", "2303"]

    _now_tw = datetime.now(timezone.utc) + timedelta(hours=8)
    _is_open = _now_tw.weekday() < 5 and (dtime(9, 0) <= _now_tw.time() <= dtime(13, 35))

    @st.fragment(run_every=30 if _is_open else None)
    def render_watchlist_live():
        live, live_ts = get_live(tuple(st.session_state["wcodes"]))
        if True:
            if live:
                st.caption(f"⚡ {'盤中自動更新中（每30秒）' if _is_open else '即時報價'} {live_ts}（{len(live)}/{len(st.session_state['wcodes'])} 檔）")
            else:
                st.warning("⚠️ 即時報價取得失敗，暫用日K資料")

        WCOLS = ["股票", "現價", "買點區間", "目標賣點", "訊號"]
        rows, wcharts, vcodes = [], {}, []
        for c in st.session_state["wcodes"]:
            df = dl_single(c)
            if len(df) < 60:
                continue
            vcodes.append(c)
            if c in live:
                df = merge_live(df, live[c])
            sname = c2n.get(c, "")
            if not sname:
                try:
                    import twstock
                    sname = twstock.codes[c].name if c in twstock.codes else ""
                except Exception:
                    pass
            lbl = f"{c} {sname}".strip()

            cc, pc = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
            m5 = float(df["Close"].rolling(5).mean().iloc[-1])
            m20, m60, rsi = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(60).mean().iloc[-1]), float(calc_rsi(df["Close"], 14).iloc[-1])
            h20 = float(df["High"].iloc[-20:].max())
            h60, l60 = float(df["High"].iloc[-60:].max()), float(df["Low"].iloc[-60:].min())
            f6, f7 = h60 - (h60 - l60) * 0.618, h60 - (h60 - l60) * 0.786
            st_line_s, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
            st_val, st_dir, prev_dir = float(st_line_s.iloc[-1]), int(st_dir_s.iloc[-1]), int(st_dir_s.iloc[-2])
            st_flip = st_dir == 1 and prev_dir == -1
            bt, _ = detect_patterns(df, True)
            if st_flip:
                bt = ["🟢ST翻綠"] + bt
            stags = detect_sell(df)
            pat = " ".join([f"▼{x}" for x in stags] + [f"▲{x}" for x in bt]) or "—"

            m120 = float(df["Close"].rolling(120).mean().iloc[-1]) if len(df) >= 120 else None
            m240 = float(df["Close"].rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
            atr_v = float(calc_atr(df, 14).iloc[-1]) if len(df) >= 15 else cc * 0.025
            atr_v = cc * 0.025 if pd.isna(atr_v) else atr_v

            is_etf = c.startswith("00")
            ft = lambda v: fmt_tick(v, is_etf)

            # 計算現價上方最近的結構壓力（月線 / 季線 / 半年線 / 年線 / 20日高 / 60日高）
            cands_res = [
                (v, nm) for v, nm in ((m20, "月線"), (m60, "季線"), (m120, "半年線"), (m240, "年線"), (h20, "20日高"), (h60, "60日高"))
                if v is not None and not pd.isna(v) and v > cc * 1.005
            ]
            if cands_res:
                res_v, res_nm = min(cands_res, key=lambda x: x[0])
                next_res_txt = f"{res_nm}({ft(res_v)})"
            else:
                next_res_txt = f"前高({ft(max(h20, cc * 1.065))})"

            has_trend_buy = any(any(kw in b for kw in ("突破", "主升", "翻綠", "穿三線", "旗型", "三角", "島狀", "吞噬", "止跌", "破底翻")) for b in bt)
            tgt_p, tgt_txt, _, _, dyn_lock_txt = calc_dynamic_target(df, cc, m20, m60, is_etf)
            _h60, _l60 = float(df["High"].tail(60).max()), float(df["Low"].tail(60).min())
            _h20 = float(df["High"].tail(20).max())
            _fib236 = _l60 + (_h60 - _l60) * 0.236
            _fib382 = _l60 + (_h60 - _l60) * 0.382
            _res_cands = [
                ("月線", m20),
                ("ST壓", st_val if st_dir == -1 else None),
                ("季線", m60),
                ("Fib0.236", _fib236),
                ("前高", _h20),
                ("Fib0.382", _fib382),
            ]
            _valid_half = [(nm, val) for nm, val in _res_cands if val is not None and not pd.isna(val) and cc * 1.02 <= val <= tgt_p * 0.97]
            if _valid_half:
                _h_nm, _h_val = min(_valid_half, key=lambda x: x[1])
                half_lbl = f"出一半 {ft(_h_val)}({_h_nm})｜"
            elif tgt_p >= cc * 1.045:
                half_lbl = f"出一半 {ft((cc + tgt_p) / 2.0)}(中點)｜"
            else:
                half_lbl = ""
                
            if cc >= m20 and st_dir == 1:
                sup_b = max(m5, st_val) if max(m5, st_val) <= cc * 1.01 else m20
                buy_rng = f"{ft(sup_b * 0.995)}~{ft(sup_b * 1.008)}"
                sell_rng = f"{half_lbl}過壓看 {next_res_txt} / 守ST({ft(st_val)})" if has_trend_buy else f"{half_lbl}{tgt_txt} / 守ST({ft(st_val)})"
            else:
                all_sups = [x for x in (f6, m60, f7, m120, m240, l60) if x is not None and not pd.isna(x) and x > 0]
                below_sups = [x for x in all_sups if x <= cc * 1.002]
                if below_sups:
                    sup_b = max(below_sups)
                    buy_rng = f"{ft(sup_b * 0.99)}~{ft(sup_b * 1.002)}"
                else:
                    fib_ext127 = h60 - (h60 - l60) * 1.272
                    atr_chan = m20 - atr_v * 2.5
                    est_low = max(min(fib_ext127, atr_chan, cc * 0.985), cc * 0.91)
                    est_high = max(min(max(fib_ext127, atr_chan), cc * 0.992), est_low * 1.012)
                    buy_rng = f"⚡測距 {ft(est_low)}~{ft(est_high)}"

                if has_trend_buy:
                    sell_rng = f"{half_lbl}壓力 {next_res_txt} / {LOCK_TXT}{ft(cc * LOCK_M)}"
                elif cc < m20:
                    sell_rng = f"{half_lbl}{tgt_txt}｜{dyn_lock_txt}"
                else:
                    sell_rng = f"{half_lbl}{tgt_txt}｜{dyn_lock_txt}"
            rows.append({"股票": lbl, "現價": f"{'⚡' if c in live else ''}{ft(cc)} ({(cc - pc) / pc * 100:+.1f}%)",
                         "買點區間": buy_rng, "目標賣點": sell_rng, "訊號": pat})
            wcharts[lbl] = (df, lbl)

        df_watch = pd.DataFrame(rows) if rows else pd.DataFrame(columns=WCOLS)

        # 頂部快速「新增 / 刪除勾選」操作列
        ac1, ac2, ac3 = st.columns([3, 1.2, 1.5])
        new_in = ac1.text_input("➕ 新增股票/ETF", placeholder="輸入代號或名稱（如 2330、00929）", label_visibility="collapsed", key="wl_quick_add")
        if ac2.button("➕ 新增", use_container_width=True, key="wl_add_btn"):
            nc = parse_code(new_in)
            if nc and len(dl_single(nc)) >= 60:
                if nc not in st.session_state["wcodes"]:
                    sync_watch(st.session_state["wcodes"] + [nc], toast=f"✅ 已加入 {nc} {c2n.get(nc, '')}")
                else:
                    st.toast(f"ℹ️ {nc} 已在自選股中")
            else:
                st.toast("⚠️ 找不到該代號或資料不足")

        # 表格：左側支援「多選勾選刪除」，點擊「股票」儲存格直接切換下方 K 線圖
        _fit_w = lambda col: min(max(
            max([sum(2 if ord(ch) > 127 else 1 for ch in str(v)) for v in [col] + df_watch[col].tolist()]) * 8 + 24,
            75), 260)
        sel_event = st.dataframe(
            df_watch,
            use_container_width=True,
            hide_index=True,
            height=420,
            on_select="rerun",
            selection_mode=["multi-row", "single-cell"],
            column_config={
                c_name: st.column_config.TextColumn(c_name, width=_fit_w(c_name), pinned=(c_name == "股票"))
                for c_name in WCOLS
            },
            key="watch_table_sel",
        )
        sel_rows = sel_event.selection.rows if sel_event and sel_event.selection else []
        sel_cells = sel_event.selection.cells if sel_event and sel_event.selection else []

        # 若勾選了左側方框，顯示「🗑️ 刪除勾選 (N)」按鈕
        if sel_rows:
            if ac3.button(f"🗑️ 刪除勾選 ({len(sel_rows)})", type="primary", use_container_width=True, key="wl_del_btn"):
                del_codes = {vcodes[i] for i in sel_rows if i < len(vcodes)}
                rem = [c for c in st.session_state["wcodes"] if c not in del_codes]
                sync_watch(rem, toast=f"🗑️ 已刪除 {len(del_codes)} 檔自選股")

        # 點擊「股票」欄位的任一列，立即切換下方 K 線圖
        if sel_cells:
            r_idx, col_name = sel_cells[0][0], sel_cells[0][1]
            if col_name == "股票" and r_idx < len(rows):
                st.session_state["wl_chart_lbl"] = rows[r_idx]["股票"]

        if wcharts:
            st.divider()
            target_lbl = st.session_state.get("wl_chart_lbl")
            if target_lbl not in wcharts:
                target_lbl = rows[0]["股票"]
            render_chart(*wcharts[target_lbl])

    render_watchlist_live()



