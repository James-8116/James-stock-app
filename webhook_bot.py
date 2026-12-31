import os, re, io, json, time, threading, requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone, time as dtime
from flask import Flask, request, send_file
app = Flask(__name__)

# ================= 環境變數與自選股設定 =================
LINE_TOKEN = "".join((os.environ.get("LINE_TOKEN") or "").split())
FINMIND_TOKEN = "".join((os.environ.get("FINMIND_TOKEN") or "").split())
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TWSE_STOCK_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
TPEX_STOCK_URL = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes"
MIS_BASE = "https://mis.twse.com.tw/stock/"
LINE_REPLY_URL = "https://api.line.me/v2/bot/message/reply"
LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_LOADING_URL = "https://api.line.me/v2/bot/chat/loading/start"

# ================= 共用規則（rules.json）=================
RULE_DEFAULTS = {
    "be_trigger": 0.045, "be_lock": 0.015, "take_profit": 0.12, "close_stop": 0.065,
    "disaster_stop": 0.105, "max_hold": 18, "fee": 0.00585, "a_shadow_live": 0.45,
    "a_shadow_bt": 0.45, "c_rsi": 30, "c_bias": 0.10, "max_watchlist": 15,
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


R = load_rules("webhook")
_m = lambda p: round(1 + p, 6)  # 百分比 → 倍率（0.065 → 1.065；負數為下跌倍率）
MAX_WL, FEE = R["max_watchlist"], R["fee"]
BE_M, LOCK_M, TP_M = _m(R["be_trigger"]), _m(R["be_lock"]), _m(R["take_profit"])
STOP_M, DIS_M = _m(-R["close_stop"]), _m(-R["disaster_stop"])
BE_PCT, STOP_PCT, DIS_PCT = f"{R['be_trigger'] * 100:.1f}", f"{R['close_stop'] * 100:.1f}", f"{R['disaster_stop'] * 100:.1f}"

DEFAULT_WATCHLIST = ["2330", "2317", "2454", "2303", "2382", "3231", "2603", "2881", "2882", "3017"]
BASE_WATCHLIST = [s.strip().upper() for s in re.split(r"[,，\s]+", os.environ.get("WATCHLIST", "").strip()) if re.fullmatch(r"(?:00\d{3,4}[A-Za-z]?|\d{4})", s.strip())] or DEFAULT_WATCHLIST

import base64

GH_TOKEN = "".join((os.environ.get("GITHUB_TOKEN") or "").split())
GH_REPO = "".join((os.environ.get("GITHUB_REPO") or "").split())
GH_API_BASE = "https://api.github." + "com/repos/"
WATCHLIST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watchlist.json")
USER_WATCHLISTS = {}
_WL_SHA = None
_WL_CACHE_TS = 0


def now_tw():
    return datetime.now(timezone.utc) + timedelta(hours=8)


def _gh_wl(method="get", **kw):
    hdr = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    return getattr(requests, method)(f"{GH_API_BASE}{GH_REPO}/contents/watchlist.json", headers=hdr, **kw)


def load_watchlists(force=False):
    global USER_WATCHLISTS, _WL_SHA, _WL_CACHE_TS
    now_ts = time.time()
    if not force and "shared" in USER_WATCHLISTS and now_ts < _WL_CACHE_TS:
        return
    if GH_TOKEN and GH_REPO:
        try:
            r = _gh_wl("get", timeout=6)
            if r.status_code == 200:
                data = r.json()
                _WL_SHA = data["sha"]
                codes = json.loads(base64.b64decode(data["content"]).decode("utf-8"))
                if isinstance(codes, list):
                    USER_WATCHLISTS["shared"] = [str(c) for c in codes][:MAX_WL]
                    _WL_CACHE_TS = now_ts + 30
                    return
        except Exception as e:
            print("讀取 GitHub 自選股失敗:", e)
    if os.path.exists(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            codes = raw if isinstance(raw, list) else raw.get("shared", [])
            USER_WATCHLISTS["shared"] = [str(c) for c in codes][:MAX_WL]
            _WL_CACHE_TS = now_ts + 30
        except Exception:
            USER_WATCHLISTS = {}


def save_watchlists():
    global _WL_SHA, _WL_CACHE_TS
    shared_codes = USER_WATCHLISTS.get("shared", list(BASE_WATCHLIST))[:MAX_WL]
    USER_WATCHLISTS["shared"] = shared_codes
    if GH_TOKEN and GH_REPO:
        try:
            if not _WL_SHA:
                r_get = _gh_wl("get", timeout=5)
                if r_get.status_code == 200:
                    _WL_SHA = r_get.json().get("sha")
            payload = {
                "message": "Sync watchlist from LINE",
                "content": base64.b64encode(json.dumps(shared_codes, ensure_ascii=False).encode("utf-8")).decode("utf-8"),
            }
            if _WL_SHA:
                payload["sha"] = _WL_SHA
            r_put = _gh_wl("put", json=payload, timeout=8)
            if r_put.status_code in (200, 201):
                _WL_SHA = r_put.json()["content"]["sha"]
        except Exception as e:
            print("同步 GitHub 自選股失敗:", e)
    try:
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(shared_codes, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("儲存本機自選股失敗:", e)
    _WL_CACHE_TS = time.time() + 30


def get_user_watchlist(user_id):
    load_watchlists()
    if "shared" not in USER_WATCHLISTS:
        USER_WATCHLISTS["shared"] = list(BASE_WATCHLIST)[:MAX_WL]
        save_watchlists()
    return USER_WATCHLISTS["shared"]


load_watchlists()

STOCK_NAME_CACHE, CACHE_EXPIRE_TS = {}, 0


def get_stock_name(stock_id):
    global STOCK_NAME_CACHE, CACHE_EXPIRE_TS
    stock_id = str(stock_id).strip().upper()
    now_ts = time.time()
    if not STOCK_NAME_CACHE or now_ts > CACHE_EXPIRE_TS:
        temp = {}
        # 1. 先載入 twstock 內建上市櫃股票/ETF 名單（本地毫秒級讀取，絕對不會連線逾時）
        try:
            import twstock
            for sid, info in twstock.codes.items():
                if sid and info.name:
                    temp[str(sid).strip()] = str(info.name).strip()
        except Exception:
            pass

        # 2. 再用證交所／櫃買中心 OpenAPI 覆蓋更新（補齊最新上市櫃標的與最新簡稱）
        apis = [
            (TWSE_STOCK_URL, ("Code", "公司代號"), ("Name", "公司簡稱", "證券名稱")),
            (TPEX_STOCK_URL, ("SecuritiesCompanyCode", "公司代號", "Code"), ("CompanyName", "公司名稱", "公司簡稱", "Name")),
            ("https://www.tpex." + "org.tw/openapi/v1/mopsfin_t187ap03_O", ("公司代號",), ("公司簡稱", "公司名稱")),
        ]
        for url, k_codes, k_names in apis:
            try:
                data = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8).json()
                if isinstance(data, list):
                    for r in data:
                        sid = next((str(r[k]).strip() for k in k_codes if r.get(k)), "")
                        sname = next((str(r[k]).strip() for k in k_names if r.get(k)), "")
                        if sid and sname and sid != sname:
                            temp[sid] = sname
            except Exception:
                pass

        if temp:
            STOCK_NAME_CACHE, CACHE_EXPIRE_TS = temp, now_ts + 43200

    # 3. 若快取仍沒有（例如剛掛牌新股），向證交所 MIS 即時查詢
    if stock_id not in STOCK_NAME_CACHE or STOCK_NAME_CACHE[stock_id] == stock_id:
        try:
            s = requests.Session()
            s.get(MIS_BASE + "fibest.jsp", headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
            r = s.get(
                MIS_BASE + f"api/getStockInfo.jsp?ex_ch=tse_{stock_id}.tw|otc_{stock_id}.tw&json=1&delay=0",
                headers={"User-Agent": "Mozilla/5.0"}, timeout=5
            ).json()
            for info in r.get("msgArray", []):
                if str(info.get("c", "")).strip() == stock_id and info.get("n"):
                    name_val = str(info["n"]).strip()
                    if name_val and name_val != stock_id:
                        STOCK_NAME_CACHE[stock_id] = name_val
                        break
        except Exception:
            pass

    return STOCK_NAME_CACHE.get(stock_id, stock_id)
def get_big_holder_diff(sid):
    """FinMind 查近 20 日三大法人買賣超與近 5 日融資增減（相容原有 (inst20, mdiff5) 回傳格式）"""
    if not FINMIND_TOKEN or not str(sid).isdigit() or str(sid).startswith("00"):
        return None
    try:
        start_d = (datetime.now() - timedelta(days=35)).strftime("%Y-%m-%d")
        r_i = requests.get(FINMIND_URL, timeout=5, params={
            "dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": sid, "start_date": start_d, "token": FINMIND_TOKEN
        }).json()
        r_m = requests.get(FINMIND_URL, timeout=5, params={
            "dataset": "TaiwanStockMarginPurchaseShortSale", "data_id": sid, "start_date": start_d, "token": FINMIND_TOKEN
        }).json()
        inst20, mdiff5 = 0, 0
        if r_i.get("msg") == "success" and r_i.get("data"):
            df_i = pd.DataFrame(r_i["data"])
            df_i["net"] = (df_i["buy"] - df_i["sell"]) / 1000.0
            d20 = set(sorted(df_i["date"].unique())[-20:])
            inst20 = int(round(df_i[df_i["date"].isin(d20)]["net"].sum()))
        if r_m.get("msg") == "success" and r_m.get("data"):
            df_m = pd.DataFrame(r_m["data"]).sort_values("date")
            if "MarginPurchaseTodayBalance" in df_m.columns and "MarginPurchaseYesterdayBalance" in df_m.columns:
                df_m["m_diff"] = df_m["MarginPurchaseTodayBalance"] - df_m["MarginPurchaseYesterdayBalance"]
                mdiff5 = int(round(df_m.tail(5)["m_diff"].sum()))
            elif len(df_m) >= 6:
                mdiff5 = int(df_m["MarginPurchaseTodayBalance"].iloc[-1] - df_m["MarginPurchaseTodayBalance"].iloc[-6])
        return inst20, mdiff5
    except Exception:
        return None

def fetch_realtime_quote(stock_id):
    """證交所/櫃買盤中即時報價 (MIS API 含委買委賣備援 ＋ Yahoo 1m 即時)，絕不在盤中誤抓昨收表"""
    hdr = {"User-Agent": "Mozilla/5.0"}
    ok = lambda v: v not in (None, "-", "", "--", "---")
    # 1. 第一層：證交所 / 櫃買 MIS 即時報價（含買一/賣一委價備援，避免盤中瞬間無成交時 z 為 "-"）
    try:
        s = requests.Session()
        s.get(MIS_BASE + "fibest.jsp", headers=hdr, timeout=4)
        r = s.get(MIS_BASE + f"api/getStockInfo.jsp?ex_ch=tse_{stock_id}.tw|otc_{stock_id}.tw&json=1&delay=0", headers=hdr, timeout=6).json()
        for info in r.get("msgArray", []):
            raw_p = info.get("z") if ok(info.get("z")) else info.get("pz")
            if not ok(raw_p):
                b_first = str(info.get("b", "")).split("_")[0]
                a_first = str(info.get("a", "")).split("_")[0]
                raw_p = b_first if ok(b_first) else a_first
            if ok(raw_p) and float(raw_p) > 0:
                g = lambda k: float(info[k]) if ok(info[k]) else None
                d = str(info.get("d", ""))
                return {"price": float(raw_p), "yesterday": g("y"), "open": g("o"), "high": g("h"), "low": g("l"),
                        "volume": int(float(info["v"])) * 1000 if ok(info.get("v")) else None,
                        "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else None}
    except Exception as e:
        print(f"MIS 即時報價略過 ({stock_id}): {e}")

    # 2. 第二層：Yahoo Finance 盤中即時報價（三段字串相加，防止自動轉超連結吃掉 query1）
    yf_chart_api = "".join(["ht", "tps://qu", "ery1.fi", "nance.ya", "hoo.co", "m/v8/fi", "nance/ch", "art/"])
    symbols = ["%5ETWII"] if stock_id.lower() == "t00" else [f"{stock_id}.TW", f"{stock_id}.TWO"]
    for sym in symbols:
        try:
            yr = requests.get(f"{yf_chart_api}{sym}?interval=1m&range=1d", headers=hdr, timeout=6).json()
            res = yr.get("chart", {}).get("result")
            if res:
                meta = res[0].get("meta", {})
                cur = meta.get("regularMarketPrice")
                prev = meta.get("previousClose") or meta.get("chartPreviousClose")
                if cur and float(cur) > 0:
                    ts = meta.get("regularMarketTime")
                    d_str = datetime.fromtimestamp(ts, tz=timezone(timedelta(hours=8))).strftime("%Y-%m-%d") if ts else now_tw().strftime("%Y-%m-%d")
                    return {"price": float(cur), "yesterday": float(prev) if prev else float(cur),
                            "open": float(meta.get("regularMarketOpen") or cur),
                            "high": float(meta.get("regularMarketDayHigh") or cur),
                            "low": float(meta.get("regularMarketDayLow") or cur),
                            "volume": int(meta.get("regularMarketVolume") or 0), "date": d_str}
        except Exception:
            pass

    return None


def check_inst_buy_5d(stock_id):
    if not FINMIND_TOKEN:
        return None
    params = {"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": stock_id,
              "start_date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"), "token": FINMIND_TOKEN}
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

def calculate_rsi(series, period=14):
    d = series.diff()
    g = d.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return 100 - (100 / (1 + g / l))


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


def detect_chart_patterns(df):
    """買點型態（破底翻、多頭吞噬、W底突破、看漲旗型）與做頭避雷（M頭破頸線）"""
    buy, sell = [], []
    if len(df) < 35:
        return buy, sell
    o, h, l, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close")]
    op, cp = float(df["Open"].iloc[-2]), float(df["Close"].iloc[-2])
    lp5 = float(df["Low"].iloc[-6:-1].min())
    body, l_shd, u_shd = abs(c - o), min(c, o) - l, h - max(c, o)
    pct = (c - cp) / cp * 100 if cp > 0 else 0.0
    vs = df["Volume"]

    is_ham = l_shd >= max(body, c * 0.003) * 1.5 and u_shd <= l_shd * 0.4
    if l < lp5 and c > lp5 and (c >= o or is_ham):
        buy.append("破底翻")
    if cp < op and c > o and o <= cp * 1.003 and c >= op:
        buy.append("多頭吞噬")

    win = df.iloc[-35:-1]
    left, right = win.iloc[:17], win.iloc[17:]
    l1, l1i, l2, l2i = float(left["Low"].min()), left["Low"].idxmin(), float(right["Low"].min()), right["Low"].idxmin()
    mid = win.loc[l1i:l2i]
    if len(mid) >= 5 and l1 > 0:
        neck, v10 = float(mid["High"].max()), float(vs.iloc[-11:-1].mean())
        if l2 >= l1 * 0.985 and (neck - l1) / l1 >= 0.045 and cp <= neck * 1.005 and c > neck and c > o and float(vs.iloc[-1]) > v10 * 1.15:
            buy.append("W底突破")

    pole_low, pole_high, flag = float(df["Low"].iloc[-24:-10].min()), float(df["High"].iloc[-16:-6].max()), df.iloc[-8:-1]
    if pole_low > 0 and (pole_high - pole_low) / pole_low >= 0.14 and len(flag) >= 6:
        fh1, fh2 = float(flag["High"].iloc[:3].max()), float(flag["High"].iloc[-3:].max())
        fl1, fl2 = float(flag["Low"].iloc[:3].min()), float(flag["Low"].iloc[-3:].min())
        if fh2 < fh1 and fl2 <= fl1 and fl2 > pole_low + (pole_high - pole_low) * 0.45 and float(flag["Volume"].mean()) < float(vs.iloc[-20:-8].mean()) * 0.85 and c > fh2 and c > o and pct >= 2.0:
            buy.append("看漲旗型")
    # 1. 一陽穿三線（5/10/20日線糾結後長紅帶量突破）
    if len(df) >= 20:
        ma5_v, ma10_v, ma20_v = float(df["Close"].rolling(5).mean().iloc[-1]), float(df["Close"].rolling(10).mean().iloc[-1]), float(df["Close"].rolling(20).mean().iloc[-1])
        ma_max, ma_min = max(ma5_v, ma10_v, ma20_v), min(ma5_v, ma10_v, ma20_v)
        if ma_min > 0 and (ma_max - ma_min) / ma_min <= 0.025 and o <= ma_min * 1.005 and c > ma_max and pct >= 3.0 \
                and float(vs.iloc[-1]) > float(vs.iloc[-6:-1].mean()) * 1.3:
            buy.append("一陽穿三線")

    # 2. 島狀反轉（低檔整理後跳空向上開高突破前期空方缺口）
    if len(df) >= 20:
        sub_isl = df.iloc[-20:-1]
        gap_down_lvl = None
        for k in range(len(sub_isl) - 3, 0, -1):
            if float(sub_isl["High"].iloc[k]) < float(sub_isl["Low"].iloc[k - 1]) * 0.992:
                gap_down_lvl = float(sub_isl["High"].iloc[k])
                break
        if gap_down_lvl and l > float(df["High"].iloc[-2]) * 1.003 and c > o and c >= gap_down_lvl:
            buy.append("島狀反轉")

    # 2.5 底部止跌（折衷條件：高於昨收，或開低走高紅 K 實體拉升 >= 1.2% 且收在當日高點附近，與 scanner_bot 同步）
    if not buy and len(df) >= 60:
        ma20_b, ma60_b = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(60).mean().iloc[-1])
        ma240_b = float(df["Close"].rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
        has_240 = ma240_b is not None and not pd.isna(ma240_b)
        lp = float(df["Low"].iloc[-2])
        rsi_b = float(calculate_rsi(df["Close"], 14).iloc[-1])
        strong_pull = (c > cp) or (c > o and (c - o) / max(o, 1e-6) >= 0.012 and c >= h - (h - l) * 0.25)
        below_240 = has_240 and l < ma240_b * 0.985 and c > o and strong_pull and l >= lp * 0.995
        deep_bot = (not has_240) and c < ma60_b * 0.84 and (rsi_b <= 34.0 or (c - ma20_b) / ma20_b <= -0.09) and strong_pull and l >= lp * 0.985
        if below_240 or deep_bot:
            buy.append("底部止跌")

    # 3. 自適應多時間尺度艾略特波浪理論（讀取 rules.json 可調時間 + ATR 動態轉折）
    if len(df) >= min(R["wave_short_days"], 80):
        cs = df["Close"]
        pc_s = cs.shift(1)
        tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc_s).abs(), (df["Low"] - pc_s).abs()], axis=1).max(axis=1)
        atr_v = float(tr.rolling(14).mean().iloc[-1]) if len(df) >= 15 else c * 0.025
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
                        buy.append(f"🌊第3浪主升({lvl_tag})")

                if p0[0] == "H" and p1[0] == "L" and p2[0] == "H" and p3[0] == "L":
                    wa_len, wc_len = p0[2] - p1[2], p2[2] - p3[2]
                    if wa_len > 0 and p2[2] < p0[2] and 0.60 <= (wc_len / wa_len) <= 1.65 \
                            and l >= p3[2] * 0.985 and c > o and c > cp:
                        buy.append(f"🌊C浪止跌({lvl_tag})")

            if len(pivots) >= 5:
                p0, p1, p2, p3, p4 = pivots[-5], pivots[-4], pivots[-3], pivots[-2], pivots[-1]
                if p0[0] == "L" and p1[0] == "H" and p2[0] == "L" and p3[0] == "H" and p4[0] == "L":
                    w1_len, w3_len = p1[2] - p0[2], p3[2] - p2[2]
                    if w1_len > 0 and w3_len >= w1_len * 1.1 and p4[2] >= p1[2] * 0.985 \
                            and abs(l - p1[2]) / p1[2] <= 0.04 and c > o and c > cp:
                        buy.append(f"🌊第4浪低接({lvl_tag})")

    # 高檔反轉與破月線轉弱（與 app / scanner 的 detect_sell 同一套判斷）
    if len(df) >= 60:
        op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
        ma20, ma20p = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(20).mean().iloc[-2])
        ma60_t = float(df["Close"].rolling(60).mean().iloc[-1])
        h20 = float(df["High"].iloc[-20:].max())
        near_h = h >= h20 * 0.995 and float(calculate_rsi(df["Close"], 14).iloc[-1]) >= 58.0
        if near_h and (cp2 - op2 > cp2 * 0.012) and abs(cp - op) <= (cp2 - op2) * 0.5 and c < o and c <= (op2 + cp2) / 2.0:
            sell.append("高檔夜星")
        elif near_h and cp > op and c < o and o >= cp * 0.997 and c <= op:
            sell.append("空頭吞噬")
        elif near_h and ((h - max(c, o)) >= max(abs(c - o), c * 0.003) * 1.2 or (h >= h20 and c < o)):
            sell.append("高檔避雷針")
        if cp >= ma20p and cp >= ma60_t * 0.98 and c < ma20 and c < o and (c - cp) / cp * 100 <= -2.0:
            sell.append("破月線轉弱")

    # 低檔反彈觸及 Fib 0.500 或 0.618 壓力區收黑（短線停利提示）
    ma60 = float(df["Close"].rolling(60).mean().iloc[-1])
    h60, l60 = float(df["High"].iloc[-60:].max()), float(df["Low"].iloc[-60:].min())
    sw = h60 - l60
    if sw > 0 and c < ma60 and c < o and not sell:
        f5, f6 = h60 - sw * 0.5, h60 - sw * 0.618
        if any(h >= lv * 0.992 and c <= lv * 1.015 for lv in (f5, f6)) and (c < cp or (h - o) >= abs(c - o) * 0.5):
            sell.append("反彈遇壓")

    # M頭破頸線（支援左右峰高低差 ±6% 以內的標準與變形 M 頭）
    if len(df) >= 35:
        win_m = df.iloc[-35:]
        hi_arr = win_m["High"].astype(float).values
        lo_arr = win_m["Low"].astype(float).values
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
            if c < neck * 0.995 and cp >= neck * 0.995 and "M頭破頸線" not in sell:
                sell.append("M頭破頸線")
    return buy, sell

# ================= 回測：三引擎共用一個引擎 =================
def _backtest(df, min_len, start, entry, exit2, pre=None):
    """entry(i,x,c,o,l,h)→是否進場；exit2(c,h,m5,m20,ep)→第二類出場價或 None；pre(i,x)→False 則略過該根。
    共通出場：停利｜exit2｜啟動保本(鎖利/5日線)｜災難停損｜收盤停損或持有滿 max_hold 日（數值見 rules.json）。"""
    if len(df) < min_len:
        return 0, 0.0, 0.0
    cl, op, hi, lo, vo = (df[k] for k in ("Close", "Open", "High", "Low", "Volume"))
    x = {"cl": cl, "op": op, "hi": hi, "lo": lo, "vo": vo, "vma5": vo.rolling(5).mean(), "rsi": calculate_rsi(cl, 14),
         **{p: cl.rolling(p).mean() for p in (5, 20, 60, 120, 240)}}
    trades, ep, hold, armed = [], None, 0, False
    for i in range(start, len(df) - 1):
        c, o, l, h = (float(s.iloc[i]) for s in (cl, op, lo, hi))
        if pre and not pre(i, x):
            continue
        if ep is None:
            if entry(i, x, c, o, l, h):
                ep, hold, armed = c, 0, False
            continue
        hold += 1
        m5, m20 = float(x[5].iloc[i]), float(x[20].iloc[i])
        armed = armed or h >= ep * BE_M
        xp, t2 = None, exit2(c, h, m5, m20, ep)
        if h >= ep * TP_M:
            xp = max(o, ep * TP_M)
        elif t2 is not None:
            xp = t2
        elif armed and c <= max(ep * LOCK_M, m5):
            xp = max(c, ep * LOCK_M)
        elif l <= ep * DIS_M:
            xp = min(o, ep * DIS_M)
        elif c <= ep * STOP_M or hold >= R["max_hold"]:
            xp = c
        if xp is not None:
            trades.append(((xp - ep) / ep - FEE) * 100)
            ep = None
    if not trades:
        return 0, 0.0, 0.0
    return len(trades), sum(t > 0 for t in trades) / len(trades) * 100, sum(trades) / len(trades)


_exit_5ma = lambda c, h, m5, m20, ep: c if (c < m5 and c >= ep * 1.015) else None          # 引擎A：沿5日線抱波段
_exit_20ma = lambda c, h, m5, m20, ep: m20 if (h >= m20 and m20 >= ep * 1.018) else None   # 引擎B/C：觸月線落袋


def _entry_breakout(i, x, c, o, l, h):
    m20, m60, m120 = (float(x[p].iloc[i]) for p in (20, 60, 120))
    m60p = float(x[60].iloc[i - 20])
    bh, bl = float(x["hi"].iloc[i - 5:i].max()), float(x["lo"].iloc[i - 5:i].min())
    box_range = (bh - bl) / bl if bl > 0 else 1.0
    body, pct = c - o, (c - float(x["cl"].iloc[i - 1])) / float(x["cl"].iloc[i - 1])
    return ((c > m20 > m60 > m120) and ((m60 - m60p) / m60p >= 0.015) and ((c - m60) / m60 <= 0.22) and box_range <= 0.095
            and (c > float(x["cl"].iloc[i - 20:i].max())) and body > 0 and (h - c) <= body * R["a_shadow_bt"] and 0.018 <= pct <= 0.09
            and float(x["vo"].iloc[i]) > float(x["vma5"].iloc[i]) * 1.20 and 52 <= float(x["rsi"].iloc[i]) <= 76)


def _entry_fib(i, x, c, o, l, h):
    m5, m60, m60p = float(x[5].iloc[i]), float(x[60].iloc[i]), float(x[60].iloc[i - 20])
    r, rp = float(x["rsi"].iloc[i]), float(x["rsi"].iloc[i - 1])
    h60, l60 = float(x["hi"].iloc[i - 60:i].max()), float(x["lo"].iloc[i - 60:i].min())
    sw = h60 - l60
    if sw <= 0 or m60 <= m60p:
        return False
    f5, f6 = h60 - sw * 0.5, h60 - sw * 0.618
    hit = any(abs(v - f) / f <= 0.025 for f in (f5, f6) for v in (l, c))
    return hit and r <= 45 and r > rp and (c >= m5 * 0.99 or (min(c, o) - l) > abs(c - o) * 0.6 or c > o)


def _entry_oversold(i, x, c, o, l, h):
    m5, m20, m120, m240, m240p = float(x[5].iloc[i]), float(x[20].iloc[i]), float(x[120].iloc[i]), float(x[240].iloc[i]), float(x[240].iloc[i - 20])
    r, rp, lp = float(x["rsi"].iloc[i]), float(x["rsi"].iloc[i - 1]), float(x["lo"].iloc[i - 1])
    h60, l60 = float(x["hi"].iloc[i - 59:i + 1].max()), float(x["lo"].iloc[i - 59:i + 1].min())
    f7 = h60 - (h60 - l60) * 0.786 if h60 - l60 > 0 else 0
    near = lambda lv, tol: abs(c - lv) / lv <= tol or abs(l - lv) / lv <= tol
    return ((near(m120, 0.035) or near(m240, 0.035) or (f7 > 0 and near(f7, 0.030)))
            and (r <= R["c_rsi"] or (c - m20) / m20 <= -R["c_bias"]) and (c > m5 and r > rp and (c >= lp or c > o)) and m240 >= m240p * 0.995)


def run_v6_backtest(df):
    """引擎 A：順勢突破 2 年回測"""
    return _backtest(df, 130, 122, _entry_breakout, _exit_5ma,
                     pre=lambda i, x: not (float(x[60].iloc[i - 20]) <= 0 or float(x[60].iloc[i]) <= 0))


def run_fib_rebound_backtest(df):
    """引擎 B：黃金分割共振 2 年回測"""
    return _backtest(df, 70, 62, _entry_fib, _exit_20ma)


def run_left_oversold_backtest(df):
    """引擎 C：高勝率左側超跌低接 2 年回測"""
    ok = lambda i, x: not (pd.isna(x[240].iloc[i]) or pd.isna(x[240].iloc[i - 20]) or pd.isna(x["rsi"].iloc[i]) or float(x[20].iloc[i]) <= 0)
    return _backtest(df, 265, 262, _entry_oversold, _exit_20ma, pre=ok)


# ================= 單檔三引擎診斷 =================
def _load_df(stock_id):
    df = yf.download(f"{stock_id}.TW", period="2y", progress=False, auto_adjust=True)
    if df.empty:
        df = yf.download(f"{stock_id}.TWO", period="2y", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close", "Volume"])


def volume_factor(day, now):
    """盤中成交量推估倍數（與 scanner_bot 同一公式）：只有「報價日＝今天、平日 09:00~13:30」才把已開盤量換算成全日量（至少以 alert_min_elapsed 分鐘計）；盤後、假日、報價是舊資料時一律 1.0"""
    if day != now.strftime("%Y-%m-%d") or now.weekday() >= 5 or not (dtime(9, 0) <= now.time() <= dtime(13, 30)):
        return 1.0
    elapsed = (now.hour - 9) * 60 + now.minute
    return 1.0 if elapsed >= 270 else 270.0 / max(elapsed, R["alert_min_elapsed"])


def _merge_live(df, rt):
    """把即時報價併入日K：報價日已有一根就更新，沒有就新增（日期以報價為準，假日不會多一根）"""
    p, y = rt["price"], rt["yesterday"]
    o, h, l, v = rt["open"] or p, rt["high"] or p, rt["low"] or p, rt["volume"]
    today = rt.get("date") or now_tw().strftime("%Y-%m-%d")
    v = int(round(v * volume_factor(today, now_tw()))) if v else v  # 盤中量推估為全日量
    loc = df.columns.get_loc
    if df.index[-1].strftime("%Y-%m-%d") == today:
        df.iloc[-1, loc("Close")] = p
        df.iloc[-1, loc("High")] = max(float(df["High"].iloc[-1]), h)
        df.iloc[-1, loc("Low")] = min(float(df["Low"].iloc[-1]), l)
        df.iloc[-1, loc("Open")] = o
        if v and v > 0:
            df.iloc[-1, loc("Volume")] = v
    else:
        row = df.iloc[[-1]].copy()
        row.index = pd.DatetimeIndex([today]).tz_localize(df.index.tz)
        row["Open"], row["High"], row["Low"], row["Close"] = o, h, l, p
        if v and v > 0:
            row["Volume"] = v
        df = pd.concat([df, row])
    if y and len(df) >= 2:
        df.iloc[-2, df.columns.get_loc("Close")] = y
    return df


_ANALYZE_CACHE = {}  # key: (stock_id, include_backtest, include_inst) -> (expire_ts, result)


def analyze_single_stock_v6(stock_id, include_backtest=True, include_inst=True, prefetched_df=None, prefetched_rt=None):
    cache_key = (stock_id, include_backtest, include_inst)
    now_ts = time.time()
    if prefetched_df is None and cache_key in _ANALYZE_CACHE and now_ts < _ANALYZE_CACHE[cache_key][0]:
        return _ANALYZE_CACHE[cache_key][1]

    df = prefetched_df if prefetched_df is not None else _load_df(stock_id)
    if df is None or df.empty or len(df) < 125:
        return None
    rt = prefetched_rt if prefetched_rt is not None else fetch_realtime_quote(stock_id)
    is_live = bool(rt and rt.get("price"))
    if is_live:
        df = _merge_live(df, rt)


    name = get_stock_name(stock_id)
    inst_5d = check_inst_buy_5d(stock_id) if include_inst else None
    buy_tags, sell_tags = detect_chart_patterns(df)

    close, vol = df["Close"], df["Volume"]
    curr_c, c_prev, l_prev = float(close.iloc[-1]), float(close.iloc[-2]), float(df["Low"].iloc[-2])
    curr_o, curr_h, curr_l = float(df["Open"].iloc[-1]), float(df["High"].iloc[-1]), float(df["Low"].iloc[-1])
    pct_chg = (curr_c - c_prev) / c_prev * 100

    ma5, ma20, ma120 = (float(close.rolling(p).mean().iloc[-1]) for p in (5, 20, 120))
    ma60_s = close.rolling(60).mean()
    ma60, ma60_20d_ago = float(ma60_s.iloc[-1]), float(ma60_s.iloc[-21])
    ma240 = float(close.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    ma240_20d_ago = float(close.rolling(240).mean().iloc[-21]) if len(df) >= 261 else None
    rsi_s = calculate_rsi(close, 14)
    rsi, prev_rsi = float(rsi_s.iloc[-1]), float(rsi_s.iloc[-2])

    vol_ma5, curr_v = float(vol.rolling(5).mean().iloc[-1]), float(vol.iloc[-1])
    vol_ratio = curr_v / vol_ma5 if vol_ma5 > 0 else 1.0
    prev_20d_high = float(close.iloc[-21:-1].max())
    box_h, box_l = float(df["High"].iloc[-6:-1].max()), float(df["Low"].iloc[-6:-1].min())
    box_range = (box_h - box_l) / box_l * 100 if box_l > 0 else 99.0
    ma60_slope = (ma60 - ma60_20d_ago) / ma60_20d_ago * 100 if ma60_20d_ago > 0 else 0.0
    ma60_bias = (curr_c - ma60) / ma60 * 100 if ma60 > 0 else 0.0
    ma20_bias = (curr_c - ma20) / ma20 * 100 if ma20 > 0 else 0.0

    h60, l60 = float(df["High"].iloc[-60:].max()), float(df["Low"].iloc[-60:].min())
    swing = h60 - l60
    fib500, fib618, fib786 = h60 - swing * 0.5, h60 - swing * 0.618, h60 - swing * 0.786
    near = lambda lv, tol: abs(curr_c - lv) / lv <= tol or abs(curr_l - lv) / lv <= tol
    body, upper_shadow, lower_shadow = curr_c - curr_o, curr_h - curr_c, min(curr_c, curr_o) - curr_l

    # 引擎 A：順勢突破（W底/旗型放寬箱型限制，且排除 M頭）
    c1_trend = (curr_c > ma20 > ma60 > ma120) and (ma60_slope >= 1.5) and (ma60_bias <= 22.0)
    c2_box = (box_range <= 9.5) or any(k in buy_tags for k in ("W底突破", "看漲旗型"))
    c3_clean_k = (body > 0) and (upper_shadow <= body * R["a_shadow_live"]) and (1.8 <= pct_chg <= 9.0)
    c4_break = (curr_c > prev_20d_high) and (vol_ratio >= 1.20) and (52 <= rsi <= 76)
    is_v6_pass = c1_trend and c2_box and c3_clean_k and c4_break and not sell_tags

    # 引擎 B：黃金分割＋季線向上＋RSI勾頭（同步波浪第4浪低接）
    near_fib500, near_fib618 = near(fib500, 0.025), near(fib618, 0.025)
    cond_b_wave = any("第4浪低接" in b for b in buy_tags) and curr_c > curr_o
    is_rebound_ready = (((ma60 > ma60_20d_ago * 0.995) and (near_fib500 or near_fib618) and rsi <= 52 and rsi >= prev_rsi * 0.98
                        and (curr_c >= ma5 * 0.985 or lower_shadow > abs(body) * 0.5 or curr_c > curr_o)) or cond_b_wave) and not sell_tags

    # 引擎 C：低成本底部轉折＋左側超跌低接（站上5日線＋低檔RSI＋量增或法人買超，免等月線）
    near_ma120 = near(ma120, 0.04)
    near_ma240 = (ma240 is not None and not pd.isna(ma240)) and near(ma240, 0.04)
    near_fib786 = near(fib786, 0.035)
    is_right_turn = (curr_c >= ma5 * 0.99 or curr_c > curr_o) and (rsi >= prev_rsi * 0.98)
    has_wave_or_gap = any(k in b for b in buy_tags for k in ("C浪止跌", "島狀反轉", "破底翻", "多頭吞噬", "底部止跌"))
    inst_ok = (inst_5d > 0) if (inst_5d is not None) else True
    _tr = pd.concat([df["High"] - df["Low"], (df["High"] - df["Close"].shift()).abs(), (df["Low"] - df["Close"].shift()).abs()], axis=1).max(axis=1)
    _atr_pct = float(_tr.rolling(14).mean().iloc[-1]) / max(curr_c, 1e-6) if len(df) >= 15 else 0.025
    _dyn_rsi_cap = min(max(45.0 + _atr_pct * 450.0, 48.0), 72.0) - (4.0 if curr_c < ma60 else 0.0)
    cond_c_wave = has_wave_or_gap and (curr_c >= ma5 * 0.995 or "底部止跌" in buy_tags) and curr_c > curr_o and rsi <= _dyn_rsi_cap and (vol_ratio >= 1.20 or inst_ok or "底部止跌" in buy_tags)
    is_left_buy_ready = (((near_ma120 or near_ma240 or near_fib786) and (rsi <= R["c_rsi"] + 5 or ma20_bias <= -(R["c_bias"] * 85))
                         and is_right_turn) or cond_c_wave) and not sell_tags
    close_stop = curr_c * STOP_M
    _dyn_trig = min(max(_atr_pct * 2.8, R["be_trigger"]), 0.15)
    _dyn_lock = max(_dyn_trig * 0.4, R["be_lock"])
    be_trigger = curr_c * (1 + _dyn_trig)
    trail_5ma = max(ma5, curr_c * (1 + _dyn_lock))


    bt_label = ""
    if include_backtest:
        v6, reb, left = run_v6_backtest(df), run_fib_rebound_backtest(df), run_left_oversold_backtest(df)
        fmt = lambda nm, r: f"{nm}回測 {r[0]}次｜勝率 {r[1]:.0f}%｜均報 {r[2]:+.1f}%"
        if is_v6_pass or (v6[0] > 0 and curr_c >= ma20):
            bt_label = fmt("順勢突破", v6)
        elif is_left_buy_ready and left[0] > 0:
            bt_label = fmt("超跌低接", left)
        elif reb[0] > 0:
            bt_label = fmt("黃金共振", reb)
        elif left[0] > 0:
            bt_label = fmt("超跌低接", left)
        else:
            bt_label = "近 2 年無完全吻合之波段訊號"

    is_etf = stock_id.startswith("00")
    ft = lambda v: fmt_tick(v, is_etf)

    pat_suffix = f"（型態：{'、'.join(buy_tags)}）" if buy_tags else ""

    # 計算現價上方最近的結構壓力（月線 / 季線 / 半年線 / 年線 / 20日高 / 60日高）作為賣出價參考
    cands_res = [
        (v, nm) for v, nm in ((ma20, "月線"), (ma60, "季線"), (ma120, "半年線"), (ma240, "年線"), (prev_20d_high, "20日高"), (h60, "60日高"))
        if v is not None and not pd.isna(v) and v > curr_c * 1.005
    ]
    if cands_res:
        res_v, res_nm = min(cands_res, key=lambda x: x[0])
        next_res_txt = f"{res_nm} {ft(res_v)} 元"
    else:
        next_res_txt = f"前高 {ft(max(prev_20d_high, curr_c * 1.065))} 元"

    has_trend_buy = any(any(kw in b for kw in ("突破", "主升", "翻綠", "穿三線", "旗型", "三角", "島狀", "吞噬", "止跌", "破底翻")) for b in buy_tags)
    if curr_c >= ma20 and has_trend_buy:
        take_profit = f"過壓看 {next_res_txt}；或漲逾 {ft(be_trigger)} (+{_dyn_trig*100:.1f}%) 守 5日線 ({ft(trail_5ma)})"
    elif has_trend_buy:
        take_profit = f"短壓 {next_res_txt} 分批落袋；或漲逾 {ft(be_trigger)} (+{_dyn_trig*100:.1f}%) 守 5日線 ({ft(trail_5ma)})"
    else:
        _sw60 = max(float(df["High"].iloc[-60:].max()) - float(df["Low"].iloc[-60:].min()), 1e-6)
        _l60 = float(df["Low"].iloc[-60:].min())
        _cands = [(ma20, "月線"), (ma60, "季線"), (_l60 + _sw60 * 0.382, "Fib0.382"), (_l60 + _sw60 * 0.5, "Fib0.5"), (_l60 + _sw60 * 0.618, "Fib0.618")]
        _valid = sorted([(p, nm) for p, nm in _cands if p >= curr_c * 1.04], key=lambda x: x[0])
        _rebound_tgt = f"{_valid[0][1]} {ft(_valid[0][0])} 元" if _valid else f"{ft(be_trigger)} 元"
        take_profit = f"反彈看 {_rebound_tgt} 落袋；或漲逾 {ft(be_trigger)} (+{_dyn_trig*100:.1f}%) 守 5日線 ({ft(trail_5ma)})"

    close_stop_txt = f"收盤價跌破 {ft(close_stop)} 元 (-{STOP_PCT}%) 停損"

    if sell_tags:
        mode, short_tag = "WAIT", "⚠️做頭警示"
        warn_sups = [(lv, nm) for lv, nm in ((fib618, "Fib 0.618"), (fib786, "Fib 0.786"), (ma120, "半年線"), (ma240, "年線"), (l60, "60日低"))
                     if lv is not None and not pd.isna(lv) and 0 < lv <= curr_c * 0.995]
        if warn_sups:
            w_p, w_nm = max(warn_sups)
            warn_buy_txt = f"{w_nm} {ft(w_p)} 元"
        else:
            tr = pd.concat([df["High"] - df["Low"], (df["High"] - close.shift(1)).abs(), (df["Low"] - close.shift(1)).abs()], axis=1).max(axis=1)
            atr_v = float(tr.rolling(14).mean().iloc[-1]) if len(df) >= 15 else curr_c * 0.025
            atr_v = curr_c * 0.025 if pd.isna(atr_v) else atr_v
            est_p = max(min(h60 - swing * 1.272, ma20 - atr_v * 2.5, curr_c * 0.985), curr_c * 0.91)
            warn_buy_txt = f"AI動態測距 {ft(est_p)} 元"
        res_tgt = ma20 if curr_c < ma20 else prev_20d_high
        action_summary = f"⚠️ 警示：偵測到【{'、'.join(sell_tags)}】做頭轉弱訊號，建議觀望或減碼！"
        buy_advice = f"暫停追高，靜待回測 {warn_buy_txt}止跌"
        sell_advice = f"若持有，反彈不過{'月線' if curr_c < ma20 else '前高'} {ft(res_tgt)} 元建議獲利了結"
        stop_advice = f"收盤跌破 {ft(close_stop)} 元嚴格停損"
    elif is_v6_pass:
        mode, short_tag = "BREAKOUT", "🚀順勢突破"
        action_summary = f"🚀 符合順勢突破買點！{pat_suffix}多頭點火可順勢進場。"
        buy_advice = f"{ft(curr_c * 0.995)} ~ {ft(curr_c * 1.01)} 元（突破確認區）"
        sell_advice = f"過壓看 {next_res_txt}；漲逾 {ft(be_trigger)} (+{BE_PCT}%) 啟動保本，沿 5日線 ({ft(trail_5ma)}) 抱波段"
        stop_advice = f"{close_stop_txt}（防盤中洗盤）"
    elif is_left_buy_ready:
        mode, short_tag = "LEFT_BUY", "🧲超跌低接"
        wave_c_tags = [b for b in buy_tags if any(k in b for k in ("C浪止跌", "島狀反轉", "破底翻", "多頭吞噬", "底部止跌"))]
        sup_lvl = wave_c_tags[0] if wave_c_tags else ("年線 240MA" if near_ma240 else ("半年線 120MA" if near_ma120 else "Fib 0.786 深水區"))
        action_summary = f"🧲 觸發 {sup_lvl} 低檔轉折買點（站上5日線止跌）！{pat_suffix}"
        buy_advice = f"{ft(curr_c * 0.985)} ~ {ft(curr_c)} 元（分批低成本卡位）"
        sell_advice = take_profit
        stop_advice = f"{close_stop_txt}（盤中極端 -{DIS_PCT}% 保護）"
    elif is_rebound_ready:
        mode, short_tag = "REBOUND", "📐黃金反彈"
        hit_lvl = "0.618 黃金深水區" if near_fib618 else "0.500 半山腰支撐"
        action_summary = f"📐 觸及 {hit_lvl} 且季線向上、RSI 勾頭止跌！{pat_suffix}"
        buy_advice = f"{ft(curr_l)} ~ {ft(curr_c)} 元（貼近黃金支撐低接）"
        sell_advice = take_profit
        stop_advice = f"收盤價跌破 {ft(max(fib786, close_stop))} 元停損；空手跌破站回可抓破底翻"
    else:
        mode, short_tag = "WAIT", "⏳觀望"
        if curr_c > fib500:
            next_fib_txt, reb_stop = f"0.500 支撐 {ft(fib500)} 元", fib618
        elif curr_c > fib618:
            next_fib_txt, reb_stop = f"0.618 支撐 {ft(fib618)} 元", fib786
        elif curr_c > fib786:
            next_fib_txt, reb_stop = f"0.786 極限支撐 {ft(fib786)} 元（等站上 5日線 {ft(ma5)}）", close_stop
        else:
            deep_sups = [(lv, nm) for lv, nm in ((ma120, "半年線"), (ma240, "年線"), (l60, "60日低"))
                         if lv is not None and not pd.isna(lv) and 0 < lv <= curr_c * 0.995]
            if deep_sups:
                sup_p, sup_nm = max(deep_sups)
                next_fib_txt = f"{sup_nm}支撐 {ft(sup_p)} 元"
            else:
                tr = pd.concat([df["High"] - df["Low"], (df["High"] - close.shift(1)).abs(), (df["Low"] - close.shift(1)).abs()], axis=1).max(axis=1)
                atr_v = float(tr.rolling(14).mean().iloc[-1]) if len(df) >= 15 else curr_c * 0.025
                atr_v = curr_c * 0.025 if pd.isna(atr_v) else atr_v
                est_p = max(min(h60 - swing * 1.272, ma20 - atr_v * 2.5, curr_c * 0.985), curr_c * 0.91)
                next_fib_txt = f"AI動態測距 {ft(est_p)} 元"
            reb_stop = close_stop
        action_summary = f"⏳ 尚未滿足止跌／突破共振條件，建議耐心等待。{pat_suffix}"
        trig_txt = f"追強等站上 {ft(prev_20d_high)} 元" if prev_20d_high > curr_c else f"守穩 {ft(ma20)} 元續抱"
        buy_advice = f"低接等 {next_fib_txt}；{trig_txt}"
        sell_advice = take_profit
        stop_advice = f"收盤價跌破 {ft(reb_stop)} 元停損（防盤中下影線洗盤）"
    res = {
        "id": stock_id, "name": name, "inst_5d": inst_5d, "mode": mode, "short_tag": short_tag, "is_live": is_live,
        "close": curr_c, "pct": pct_chg, "rsi": rsi, "vol_ratio": vol_ratio, "box_range": box_range,
        "ma60_slope": ma60_slope, "ma60_bias": ma60_bias, "ma20_bias": ma20_bias, "break_lvl": prev_20d_high,
        "fib500": fib500, "fib618": fib618, "fib786": fib786, "ma120": ma120, "ma240": ma240,
        "c1": c1_trend, "c2": c2_box, "c3": c3_clean_k, "c4": c4_break, "bt_label": bt_label,
        "action_summary": action_summary, "buy_advice": buy_advice, "sell_advice": sell_advice, "stop_advice": stop_advice,
    }
    _ANALYZE_CACHE[cache_key] = (time.time() + 10, res)
    return res


# ================= LINE Flex 卡片 =================
def T(text, size="sm", **kw):
    return {"type": "text", "text": text, "size": size, **kw}


def BOX(contents, layout="vertical", **kw):
    return {"type": "box", "layout": layout, "contents": contents, **kw}


def say(text):
    return {"type": "text", "text": text}


MODE_COLOR = {"BREAKOUT": "#B91C1C", "LEFT_BUY": "#B45309", "REBOUND": "#0F766E", "WAIT": "#64748B"}
CARD_STYLE = {  # mode: (header 背景, 狀態標題, 標題色)
    "BREAKOUT": ("#B91C1C", "🚀 符合順勢突破買點（含旗型/W底）！", "#FDE047"),
    "LEFT_BUY": ("#B45309", "🧲 符合高勝率超跌止跌買點！", "#FEF08A"),
    "REBOUND": ("#0F766E", "📐 黃金分割支撐止跌（搶反彈）", "#99F6E4"),
    "WAIT": ("#1E293B", "🔍 三引擎診斷（突破/共振/左側）", "#93C5FD"),
}


def msg_btn(label, text, **kw):
    return {"type": "button", "height": "sm", "action": {"type": "message", "label": label, "text": text}, **kw}


def build_stock_reply_card(s, in_watchlist=False):
    header_bg, status_title, title_color = CARD_STYLE.get(s["mode"], CARD_STYLE["WAIT"])
    price_tag = "⚡即時" if s.get("is_live") else "收盤"
    inst = s["inst_5d"]
    if inst is not None:
        inst_color = "#D32F2F" if inst > 0 else ("#2E7D32" if inst < 0 else "#475569")
        inst_text = f"近5日三大法人：{'+' if inst > 0 else ''}{inst:,} 張"
    else:
        inst_color, inst_text = "#475569", "近5日三大法人：盤後更新中"
    ck = lambda ok: "✅" if ok else "❌"
    sid = s["id"]
    is_etf = sid.startswith("00")
    bh = get_big_holder_diff(sid) if not is_etf else None
    if bh:
        inst20, mdiff5 = bh
        inst5 = inst or 0
        if inst5 > 0 and inst20 > 0 and mdiff5 < 0:
            big_tag, big_color = "🔥主力波段吃貨＋散戶下車", "#D32F2F"
        elif inst5 > 0 and mdiff5 < 0:
            big_tag, big_color = "🟢主力吃貨／散戶退場", "#D32F2F"
        elif inst5 < 0 and inst20 < 0 and mdiff5 > 0:
            big_tag, big_color = "⚠️主力倒貨／散戶接刀", "#2E7D32"
        elif inst5 < 0 and inst20 < 0:
            big_tag, big_color = "🔴法人持續調節賣超", "#2E7D32"
        else:
            big_tag, big_color = "🟡法人與融資多空換手", "#D97706"
        big_text = f"🏦 20日法人：{inst20:+,}張｜{big_tag}\n💳 散戶融資近5日：{mdiff5:+,}張"
    else:
        big_color, big_text = "#475569", "👥 籌碼動向：ETF無融資分級" if is_etf else "👥 籌碼動向：盤後更新中"
    
    ft = lambda v: fmt_tick(v, is_etf)
    ma240_txt = ft(s["ma240"])
    wl_btn = msg_btn("➖ 移出自選股" if in_watchlist else "➕ 加入自選股", f"刪除 {sid}" if in_watchlist else f"新增 {sid}",
                     style="secondary" if in_watchlist else "primary", color="#64748B" if in_watchlist else "#0F766E")
    fib = lambda lbl, k, col: T(f"{lbl}\n{ft(s[k])}", "xs", color=col, weight="bold", align="center", wrap=True)
    cond = lambda i, txt, m="xs": T(f"{ck(s[f'c{i}'])} {txt}", margin=m, color="#334155", wrap=True)
    _bm = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*元", s.get("buy_advice", ""))
    _sm = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*元", s.get("sell_advice", ""))
    low_str = f"{_bm.group(1)}元" if _bm else "-"
    high_str = f"{_sm.group(1)}元" if _sm else "-"

    render_url = os.environ.get("RENDER_EXTERNAL_URL", "https://" + "james-stock-app" + ".onrender.com").rstrip("/")
    chart_img_url = f"{render_url}/chart/{sid}.png?t={int(time.time() // 60)}"
    try:
        serve_stock_chart(sid)
    except Exception:
        pass

    bubble = {
        "type": "bubble", "size": "giga",
        "hero": {
            "type": "image",
            "url": chart_img_url,
            "size": "full",
            "aspectRatio": "4:3",
            "aspectMode": "cover",
            "action": {
                "type": "uri",
                "uri": "https://" + "james-stockapp" + ".streamlit.app/?watch=" + str(sid)
            }
        },
        "header": BOX([
            T(status_title, color=title_color, weight="bold"),
            T(f"{sid} {s['name']}", "xxl", color="#FFFFFF", weight="bold", margin="xs"),
            T(f"{price_tag}：{ft(s['close'])} ({'+' if s['pct'] >= 0 else ''}{s['pct']:.2f}%)",
              "sm", color="#FFD166", weight="bold", margin="xs"),
            T(f"🟢 低接：{low_str}  ｜  🔴 賣出：{high_str}",
              "sm", color="#FFFFFF", weight="bold", margin="xs", wrap=True),
            T(f"🟡 出一半：{ft((float(''.join(c for c in str(low_str) if c in '0123456789.')) + float(''.join(c for c in str(high_str) if c in '0123456789.'))) / 2)}元（先落袋一半、餘抱目標）",
              "sm", color="#FDE047", weight="bold", margin="xs", wrap=True),
                *([T(f"{s['action_summary']}（參考停利/減碼價：{high_str}）", "sm", color="#FCA5A5", weight="bold", margin="sm", wrap=True)] if "警示" in str(s.get("action_summary", "")) else []),
        ], backgroundColor=header_bg, paddingAll="16px"),
        "body": BOX([
            T(f"🏦 {inst_text}", color=inst_color, weight="bold"),
            T(big_text, color=big_color, weight="bold", margin="xs", wrap=True),
        T(f"📊 {s['bt_label']}", color="#1E3A8A", weight="bold", margin="xs", wrap=True),
        T(f"🌊 大盤波浪：{s.get('mkt_wave') or (lambda d: (lambda c: ('多頭第 3 浪主升段' if c[-1] >= c[-60:].mean() and c[-1] > c[-20:-1].max() else ('多頭回檔整理浪' if c[-1] >= c[-60:].mean() else ('空頭 B 浪反彈（遇壓宜減碼）' if c[-1] > c[-10:-1].min() * 1.02 else '空頭 C 浪修正（嚴控水位）'))) if len(c) >= 60 else '資料計算中')(np.asarray(d['Close'], dtype=float).ravel()))(yf.download('^TWII', period='4mo', progress=False))}", color="#0369A1", weight="bold", margin="xs", wrap=True),
        {"type": "separator", "margin": "md"},
            BOX([
                *([T(s["action_summary"], "md", color="#0F172A", weight="bold", wrap=True)] if "警示" not in str(s.get("action_summary", "")) else []),
                T(f"🟢 買進：{s['buy_advice']}", color="#1E40AF", weight="bold", margin="none" if "警示" in str(s.get("action_summary", "")) else "md", wrap=True),
                T(f"🔴 停利：{s['sell_advice']}", color="#B91C1C", weight="bold", margin="sm", wrap=True),
                T(f"🛡️ 防守/停損：{s['stop_advice']}", color="#15803D", weight="bold", margin="sm", wrap=True),
            ], margin="md", backgroundColor="#F8FAFC", paddingAll="12px", cornerRadius="8px"),
            {"type": "separator", "margin": "md"},
            BOX([fib("Fib 0.500", "fib500", "#334155"), fib("Fib 0.618", "fib618", "#0F766E"), fib("Fib 0.786", "fib786", "#B91C1C")],
                "horizontal", margin="md", backgroundColor="#F1F5F9", paddingAll="8px", cornerRadius="6px"),
            BOX([T(f"半年線 120MA：{ft(s['ma120'])}", "xs", color="#6D28D9", weight="bold", align="center"),
                 T(f"年線 240MA：{ma240_txt}", "xs", color="#475569", weight="bold", align="center")],
                "horizontal", margin="xs", backgroundColor="#F8FAFC", paddingAll="6px", cornerRadius="6px"),
            {"type": "separator", "margin": "lg"},
            T("📋 順勢突破條件檢核：", color="#475569", weight="bold", margin="md"),
            cond(1, f"四線多頭＋季線斜率 ({s['ma60_slope']:+.1f}% / 乖離 {s['ma60_bias']:.1f}%)", "sm"),
            cond(2, f"箱型壓縮 ({s['box_range']:.1f}%<=9.5%) 或旗型/W底"),
            cond(3, "實體飽滿紅K防隔日沖 (漲幅1.8~9%)"),
            cond(4, f"突破20日高 {ft(s['break_lvl'])} ＋ 出量 ({s['vol_ratio']:.1f}x)"),
        ], paddingAll="16px"),
        "footer": BOX([
            wl_btn,
            msg_btn("🔍 掃描自選股", "掃描", style="primary", color="#2563EB"),
            {"type": "button", "style": "primary", "color": "#00897B", "height": "sm",
             "action": {"type": "uri", "label": f"⚡ 富邦下單 {sid}", "uri": "https://fbs.com." + "tw/MobileMessage/Index"}}
        ], "horizontal", spacing="sm", paddingAll="12px"),
    }
    return {"type": "flex", "altText": f"{sid} {s['name']} 三引擎診斷報告", "contents": bubble}

def _batch_realtime_quotes(stock_ids):
    """一次向證交所 MIS 查詢多檔即時報價，避免逐檔建立連線被限流"""
    hdr = {"User-Agent": "Mozilla/5.0"}
    ok = lambda v: v not in (None, "-", "")
    out = {}
    try:
        s = requests.Session()
        s.get(MIS_BASE + "fibest.jsp", headers=hdr, timeout=3)
        ex = "|".join(f"{m}_{sid}.tw" for sid in stock_ids for m in ("tse", "otc"))
        r = s.get(MIS_BASE + f"api/getStockInfo.jsp?ex_ch={ex}&json=1&delay=0", headers=hdr, timeout=5).json()
        for info in r.get("msgArray", []):
            raw_p = info.get("z") if ok(info.get("z")) else info.get("pz")
            if ok(raw_p) and float(raw_p) > 0:
                g = lambda k: float(info[k]) if ok(info.get(k)) else None
                d = str(info.get("d", ""))
                out[str(info.get("c"))] = {
                    "price": float(raw_p), "yesterday": g("y"), "open": g("o"), "high": g("h"), "low": g("l"),
                    "volume": int(float(info["v"])) * 1000 if ok(info.get("v")) else None,
                    "date": f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else None,
                }
    except Exception as e:
        print(f"批次即時報價略過: {e}")
    return out


def scan_watchlist(stock_ids):
    """批次抓取日K與即時報價並依訊號優先度排序"""
    if not stock_ids:
        return []
    priority, results = {"BREAKOUT": 0, "LEFT_BUY": 1, "REBOUND": 2, "WAIT": 3}, []
    get_stock_name(stock_ids[0])
    rt_map = _batch_realtime_quotes(stock_ids)

    tickers = [f"{sid}.TW" for sid in stock_ids] + [f"{sid}.TWO" for sid in stock_ids]
    df_map = {}
    try:
        raw = yf.download(tickers, period="2y", group_by="ticker", progress=False, threads=True, auto_adjust=True)
        lvl0 = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
        for sid in stock_ids:
            for suf in (".TW", ".TWO"):
                tk = sid + suf
                if tk in lvl0:
                    d = raw[tk].dropna(subset=["Close", "Volume"])
                    if len(d) >= 125:
                        df_map[sid] = d
                        break
    except Exception as e:
        print(f"批次下載日K失敗: {e}")

    for sid in stock_ids:
        try:
            res = analyze_single_stock_v6(
                sid, include_backtest=False, include_inst=False,
                prefetched_df=df_map.get(sid), prefetched_rt=rt_map.get(sid, {})
            )
            if res:
                results.append(res)
        except Exception as e:
            print(f"掃描 {sid} 失敗: {e}")
    results.sort(key=lambda r: (priority.get(r["mode"], 9), -r["pct"]))
    return results


def build_watchlist_scan_card(results, title_text="📋 自選股三引擎快篩總覽"):
    triggered = [r for r in results if r["mode"] != "WAIT"]
    app_url = os.environ.get("STREAMLIT_APP_URL", "https://streamlit.app")
    watch_all = ",".join(r["id"] for r in results)

    # 燈號文字精簡對照，避免手機直向螢幕被截斷成「...」
    # 燈號文字統一精簡為 2 個中文字，徹底避免與價格擠在一起
    SHORT_MAP = {
        "⚠️做頭警示": "⚠️做頭", "⚠️做空/轉弱": "⚠️轉弱", "⚠️高檔轉弱": "⚠️轉弱",
        "🚀順勢突破": "🚀突破", "📐黃金反彈": "📐反彈", "🧲超跌低接": "🧲低接",
    }

    def _make_row(r):
        pct_color = "#DC2626" if r["pct"] > 0 else ("#16A34A" if r["pct"] < 0 else "#475569")
        act = {"type": "message", "label": r["id"], "text": r["id"]}
        tag_clean = SHORT_MAP.get(r["short_tag"], r["short_tag"][:3])
        px_clean = f"{fmt_tick(r['close'], r['id'].startswith('00'))} {r['pct']:+.1f}%"
        btn_del = BOX(
            [T("✕", "xxs", color="#FFFFFF", weight="bold", align="center")],
            backgroundColor="#EF4444", cornerRadius="4px", paddingAll="2px", flex=0, width="22px", margin="sm",
            alignItems="center", justifyContent="center",
            action={"type": "message", "label": f"刪除 {r['id']}", "text": f"刪除 {r['id']}"}
        )
        return BOX([
            T(f"{r['id']} {r['name']}", "xs", color="#0F172A", weight="bold", flex=4, adjustMode="shrink-to-fit", action=act),
            T(px_clean, "xs", color=pct_color, weight="bold", flex=4, align="end", adjustMode="shrink-to-fit", action=act),
            T(tag_clean, "xs", color=MODE_COLOR.get(r["mode"], "#64748B"), weight="bold", flex=3, align="end", margin="sm", action=act),
            btn_del,
        ], "horizontal", alignItems="center", paddingTop="6px", paddingBottom="6px")

    # 每頁最多 10 檔，超過自動切成左右滑動分頁（避開 LINE 50KB 限制）
    page_size = 10
    chunks = [results[i:i + page_size] for i in range(0, len(results), page_size)] or [[]]
    total_pages = len(chunks)
    bubbles = []

    for idx, chunk in enumerate(chunks, 1):
        page_tag = f"（第 {idx}/{total_pages} 頁）" if total_pages > 1 else ""
        rows = []
        for i, r in enumerate(chunk):
            if i > 0:
                rows.append({"type": "separator", "color": "#F1F5F9"})
            rows.append(_make_row(r))
        if not rows:
            rows.append(T("目前自選股清單為空，可輸入「新增 2330」加入", "xs", color="#64748B", align="center", margin="md"))

        rows.append({"type": "separator", "margin": "md"})
        rows.append(T("💡 點左側看K線診斷 ｜ 點「✕」移出自選", "xxs", color="#64748B", align="center", margin="sm"))

        bubbles.append({
            "type": "bubble",
            "size": "mega",
            "header": BOX([
                T(f"{title_text}{page_tag}", "md", weight="bold", color="#FFFFFF", adjustMode="shrink-to-fit"),
                T(f"共 {len(results)} 檔 ｜ 觸發訊號 {len(triggered)} 檔", "xs", color="#E2E8F0", margin="xs"),
            ], backgroundColor="#1E3A8A", paddingAll="14px"),
            "body": BOX(rows, paddingAll="12px"),
            "footer": BOX([{
                "type": "button", "style": "primary", "color": "#2563EB", "height": "sm",
                "action": {"type": "uri", "label": "📈 在看板中開啟此清單", "uri": f"{app_url}/?watch={watch_all}" if watch_all else app_url}
            }], paddingAll="12px"),
        })

    contents = bubbles[0] if len(bubbles) == 1 else {"type": "carousel", "contents": bubbles}
    return {"type": "flex", "altText": f"{title_text}（觸發 {len(triggered)} 檔）", "contents": contents}


# ================= LINE 收發 =================
def format_watchlist_summary(wl):
    if not wl:
        return "📭 你的自選股清單目前是空的。\n輸入「新增 2330 2303」可加入股票，或輸入「重設自選」恢復預設清單。"
    return (f"📋 目前自選股清單（共 {len(wl)}/{MAX_WL} 檔）：\n" + "\n".join(f"• {sid} {get_stock_name(sid)}" for sid in wl)
            + "\n\n💡 常用指令：\n• 輸入「掃描」：一鍵快篩所有自選股\n• 輸入「新增 2330 2603」：加入清單\n"
              "• 輸入「刪除 2330」：移出清單\n• 輸入「重設自選」：恢復預設清單")


def send_line_reply(reply_token, user_id, messages):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"}
    if reply_token:
        r = requests.post(LINE_REPLY_URL, headers=headers, json={"replyToken": reply_token, "messages": messages}, timeout=15)
        print("LINE Reply 結果：", r.status_code, r.text)
        if r.status_code == 200:
            return
    if user_id:
        r2 = requests.post(LINE_PUSH_URL, headers=headers, json={"to": user_id, "messages": messages}, timeout=15)
        print("LINE Push 備援結果：", r2.status_code, r2.text)


def _codes(text):
    return list(dict.fromkeys(m.upper() for m in re.findall(r"(?<![0-9A-Za-z])(00\d{3,4}[A-Za-z]?|\d{4})(?![0-9A-Za-z])", text)))

def _fmt_ids(ids):
    return [f"{sid} {get_stock_name(sid)}" for sid in ids]


def _bullets(title, items):
    return title + "\n" + "\n".join(f"• {x}" for x in items)


_WL_LOCK = threading.Lock()


def _locked(fn):
    def wrapper(*a, **kw):
        with _WL_LOCK:
            return fn(*a, **kw)
    return wrapper


@_locked
def cmd_add(wl, codes):
    added, existed, skipped = [], [], []
    for sid in codes:
        if sid in wl:
            existed.append(sid)
        elif len(wl) >= MAX_WL:
            skipped.append(sid)
        else:
            wl.append(sid)
            added.append(sid)
    save_watchlists()
    parts = []
    if added:
        parts.append(_bullets("✅ 已加入自選股：", _fmt_ids(added)))
    if existed:
        parts.append(_bullets("ℹ️ 已在清單中：", _fmt_ids(existed)))
    if skipped:
        parts.append(f"⚠️ 自選股上限為 {MAX_WL} 檔，未加入：" + ", ".join(skipped))
    parts.append(f"\n📊 目前共 {len(wl)}/{MAX_WL} 檔（輸入「掃描」立即快篩）")
    return "\n".join(parts)


@_locked
def cmd_del(wl, codes):
    removed = [sid for sid in codes if sid in wl]
    not_found = [sid for sid in codes if sid not in wl]
    names = _fmt_ids(removed)  # 先取名稱再刪除
    for sid in removed:
        wl.remove(sid)
    save_watchlists()
    parts = []
    if removed:
        parts.append(_bullets("🗑️ 已移出自選股：", names))
    if not_found:
        parts.append("ℹ️ 不在清單中：" + ", ".join(not_found))
    parts.append(f"\n📊 目前剩餘 {len(wl)}/{MAX_WL} 檔（輸入「清單」查看全部）")
    return "\n".join(parts)


def get_line_quota():
    """向 LINE API 查詢本月免費推播總額度與已使用則數（完全免費不扣額度）"""
    headers = {"Authorization": f"Bearer {LINE_TOKEN}"}
    try:
        q = requests.get("https://api.line." + "me/v2/bot/message/quota", headers=headers, timeout=5).json()
        c = requests.get("https://api.line." + "me/v2/bot/message/quota/consumption", headers=headers, timeout=5).json()
        limit = q.get("value", 200)
        used = c.get("totalUsage", 0)
        remain = max(limit - used, 0)
        pct = used / limit * 100 if limit > 0 else 0
        return (
            f"📊 本月 LINE 主動推播額度統計：\n"
            f"• 已使用：{used} 則（{pct:.1f}%）\n"
            f"• 剩餘額度：{remain} / {limit} 則\n\n"
            f"💡 註：你主動傳訊息查詢、按按鈕回覆的卡片皆為「免費回覆」，不會扣除這 {limit} 則額度。"
        )
    except Exception as e:
        return f"⚠️ 查詢額度失敗：{e}"

def setup_rich_menu():
    """透過 LINE Messaging API 自動建立日夜雙棲莫蘭迪灰調 2x3 六宮格底部圖文選單"""
    import io
    if not LINE_TOKEN:
        return "未設定 LINE_CHANNEL_ACCESS_TOKEN，無法建立圖文選單"
    api_base = "https://api.line." + "me/v2/bot"
    data_base = "https://api-data.line." + "me/v2/bot"
    headers = {"Authorization": f"Bearer {LINE_TOKEN}", "Content-Type": "application/json"}
    try:
        from PIL import Image, ImageDraw, ImageFont
        old = requests.get(f"{api_base}/richmenu/list", headers=headers, timeout=8).json()
        for rm in old.get("richmenus", []):
            requests.delete(f"{api_base}/richmenu/{rm['richMenuId']}", headers=headers, timeout=5)

        menu_body = {
            "size": {"width": 1200, "height": 540},
            "selected": True,
            "name": "JamesStockMenu6",
            "chatBarText": "📊 開啟看盤快捷選單",
            "areas": [
                {"bounds": {"x": 0, "y": 0, "width": 400, "height": 270}, "action": {"type": "message", "label": "自選掃描", "text": "掃描"}},
                {"bounds": {"x": 400, "y": 0, "width": 400, "height": 270}, "action": {"type": "message", "label": "全市場選股", "text": "選股"}},
                {"bounds": {"x": 800, "y": 0, "width": 400, "height": 270}, "action": {"type": "message", "label": "排程狀態", "text": "狀態"}},
                {"bounds": {"x": 0, "y": 270, "width": 400, "height": 270}, "action": {"type": "message", "label": "大盤分析", "text": "大盤"}},
                {"bounds": {"x": 400, "y": 270, "width": 400, "height": 270}, "action": {"type": "message", "label": "今日訊號", "text": "今日訊號"}},
                {"bounds": {"x": 800, "y": 270, "width": 400, "height": 270}, "action": {"type": "message", "label": "查詢額度", "text": "額度"}},
            ]
        }
        r = requests.post(f"{api_base}/richmenu", headers=headers, json=menu_body, timeout=8)
        if r.status_code != 200:
            return f"建立選單結構失敗：{r.status_code} {r.text}"
        rich_menu_id = r.json().get("richMenuId")

        img = Image.new("RGB", (1200, 540), (44, 53, 69))
        draw = ImageDraw.Draw(img)
        import glob
        cjk_cands = glob.glob("/usr/share/fonts/**/*CJK*", recursive=True) + glob.glob("/usr/share/fonts/**/*NotoSans*", recursive=True) + glob.glob("/usr/share/fonts/**/*wqy*", recursive=True)
        font_path = next((p for p in cjk_cands if p.endswith((".ttc", ".ttf", ".otf"))), None)
        if not font_path:
            font_path = "/tmp/NotoSansTC-Bold.otf"
            if not os.path.exists(font_path):
                f_url = "https://raw.githubusercontent." + "com/googlefonts/noto-cjk/main/Sans/OTF/TraditionalChinese/NotoSansCJKtc-Bold.otf"
                r_f = requests.get(f_url, timeout=15)
                if r_f.status_code == 200 and len(r_f.content) > 100000:
                    with open(font_path, "wb") as f:
                        f.write(r_f.content)
        font_lg = ImageFont.truetype(font_path, 52) if os.path.exists(font_path) else ImageFont.load_default()
        font_sm = ImageFont.truetype(font_path, 28) if os.path.exists(font_path) else ImageFont.load_default()

        cells = [
            ("自選掃描", "快篩自選股訊號", (44, 53, 69), (241, 245, 249), (148, 163, 184)),
            ("全市場選股", "AI 三引擎精選", (40, 58, 62), (236, 253, 245), (153, 184, 180)),
            ("排程狀態", "查自動掃描時間", (56, 52, 50), (250, 245, 240), (184, 174, 166)),
            ("大盤分析", "加權波浪與多空", (52, 50, 62), (245, 243, 255), (175, 170, 195)),
            ("今日訊號", "盤中買賣觸發紀錄", (38, 62, 78), (224, 242, 254), (147, 197, 253)),
            ("查詢額度", "本月免費推播數", (46, 56, 68), (240, 249, 255), (156, 178, 198)),
        ]

        for idx, (title, sub, bg, tc, sc) in enumerate(cells):
            col, row = idx % 3, idx // 3
            x0, y0 = col * 400, row * 270
            draw.rectangle([x0, y0, x0 + 400, y0 + 270], fill=bg, outline=(71, 85, 105), width=2)
            tw = draw.textlength(title, font=font_lg)
            sw = draw.textlength(sub, font=font_sm)
            draw.text((x0 + (400 - tw) / 2, y0 + 75), title, fill=tc, font=font_lg)
            draw.text((x0 + (400 - sw) / 2, y0 + 148), sub, fill=sc, font=font_sm)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        up = requests.post(f"{data_base}/richmenu/{rich_menu_id}/content",
                           headers={"Authorization": f"Bearer {LINE_TOKEN}", "Content-Type": "image/png"},
                           data=buf.getvalue(), timeout=10)
        if up.status_code != 200:
            return f"上傳選單圖片失敗：{up.status_code} {up.text}"

        sd = requests.post(f"{api_base}/user/all/richmenu/{rich_menu_id}", headers={"Authorization": f"Bearer {LINE_TOKEN}"}, timeout=8)
        if sd.status_code != 200:
            return f"套用預設選單失敗：{sd.status_code} {sd.text}"
        return "✅ 已成功升級為「2×3 六宮格」底部快捷選單！\n（請退出聊天室再重新點進來即可看到新版選單）"
    except Exception as e:
        return f"建立圖文選單發生錯誤：{e}"

def trigger_github_scan():
    """透過 GitHub API 立即觸發 daily_scan.yml 執行全市場三引擎選股"""
    if not GH_TOKEN or not GH_REPO:
        return "⚠️ 尚未設定 GITHUB_TOKEN 或 GITHUB_REPO，無法遠端觸發。"
    url = f"{GH_API_BASE}{GH_REPO}/actions/workflows/daily_scan.yml/dispatches"
    headers = {
        "Authorization": f"token {GH_TOKEN}",
        "Accept": "application/vnd.github.v3+json"
    }
    try:
        r = requests.post(url, headers=headers, json={"ref": "main"}, timeout=8)
        if r.status_code == 204:
            return "🚀 已啟動雲端 AI 三引擎全市場掃描！\n約 40～60 秒後將自動推播最新「盤中快報／盤後總結」卡片給您。"
        if r.status_code == 403:
            return "⚠️ 權限不足（403）：請確認 Render 環境變數中的 GITHUB_TOKEN 有勾選 workflow 權限。"
        return f"⚠️ 啟動掃描失敗（狀態碼 {r.status_code}）：{r.text[:100]}"
    except Exception as e:
        return f"⚠️ 連線 GitHub 失敗：{e}"

def handle_text(user_text, user_id):
    """回傳要送出的 LINE 訊息（單一訊息 dict），無需回覆則回傳 None"""
    wl = get_user_watchlist(user_id)
    full = lambda pat: re.fullmatch(pat, user_text, re.IGNORECASE)
    if any(k in str(user_text) for k in ("今日精選", "一鍵加自選", "全部加入自選")):
        _say = lambda m: {"type": "text", "text": str(m)}
        try:
            import base64
            picks_data = {}
            gh_tk = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
            gh_rp = os.environ.get("GITHUB_REPO") or os.environ.get("GH_REPO", "James-8116/James-stock-app")
            if gh_tk:
                gr = requests.get(
                    f"{''.join(['ht','tps://a','pi.git','hub.co','m/rep','os/'])}{gh_rp}/contents/daily_picks.json",
                    headers={"Authorization": f"token {gh_tk}", "Accept": "application/vnd.github.v3+json"},
                    timeout=6
                )
                if gr.status_code == 200:
                    picks_data = json.loads(base64.b64decode(gr.json()["content"]).decode("utf-8"))
            if not picks_data and os.path.exists("daily_picks.json"):
                with open("daily_picks.json", "r", encoding="utf-8") as f:
                    picks_data = json.load(f)

            all_p = (picks_data.get("engine_a") or []) + (picks_data.get("engine_b") or []) + (picks_data.get("engine_c") or [])
            new_codes = []
            for it in all_p:
                c = str(it.get("code", "")).strip()
                if c.isdigit() and len(c) == 4 and c not in new_codes:
                    new_codes.append(c)
            if not new_codes:
                for c in (picks_data.get("all_ids") or []):
                    cs = str(c).strip()
                    if cs.isdigit() and len(cs) == 4 and cs not in new_codes:
                        new_codes.append(cs)
            if not new_codes:
                return _say("⚠️ 目前雲端尚無今日精選名單，請先輸入「選股」掃描後再執行一鍵加入！")

            max_wl = 30
            added, skipped = [], []
            for c in new_codes:
                if c in wl:
                    skipped.append(c)
                elif len(wl) < max_wl:
                    wl.append(c)
                    added.append(c)
            if added:
                save_watchlists()
            msg_lines = [f"✅ 今日精選一鍵同步完成（目前自選共 {len(wl)}/{max_wl} 檔）"]
            if added:
                msg_lines.append(f"➕ 新加入：{', '.join(added)}")
            if skipped:
                msg_lines.append(f"• 已在清單中：{', '.join(skipped)}")
            msg_lines.append("🔔 盤中警報與 Streamlit 看板已同步開始監控！")
            return _say("\n".join(msg_lines))
        except Exception as e:
            return _say(f"⚠️ 今日精選同步失敗：{e}")
    
    if full(r"(建立選單|設定選單|richmenu)"):
        return say(setup_rich_menu())
    if full(r"(大盤|大盤分析|加權|指數|twii)"):
        try:
            df_tw = yf.download("^TWII", period="6mo", progress=False)
            if isinstance(df_tw.columns, pd.MultiIndex):
                df_tw.columns = df_tw.columns.get_level_values(0)
            df_tw = df_tw.dropna(subset=["Close"])
            rt_tw = fetch_realtime_quote("t00")
            cl = df_tw["Close"].astype(float)
            today_str = now_tw().strftime("%Y-%m-%d")
            last_bar_date = df_tw.index[-1].strftime("%Y-%m-%d")

            cc = float(rt_tw["price"]) if (rt_tw and rt_tw.get("price")) else float(cl.iloc[-1])
            # 昨收基準：嚴格過濾出「日期小於今日」的最後一根收盤價（確保為 12/30 昨收 39,075.91，絕不抓錯前天或 Yahoo 延遲昨收）
            past_bars = cl[df_tw.index.strftime("%Y-%m-%d") < today_str]
            if len(past_bars) > 0:
                pc = float(past_bars.iloc[-1])
            elif rt_tw and rt_tw.get("yesterday") and float(rt_tw["yesterday"]) > 0:
                pc = float(rt_tw["yesterday"])
            else:
                pc = float(cl.iloc[-2])

            chg = cc - pc
            pct = chg / pc * 100
            m5 = float(cl.rolling(5).mean().iloc[-1])
            m20 = float(cl.rolling(20).mean().iloc[-1])
            m60 = float(cl.rolling(60).mean().iloc[-1])

            h20, l20 = float(df_tw["High"].iloc[-20:].max()), float(df_tw["Low"].iloc[-20:].min())
            h60, l60 = float(df_tw["High"].iloc[-60:].max()), float(df_tw["Low"].iloc[-60:].min())
            pos_pct = (cc - l60) / max(h60 - l60, 1.0) * 100
            is_bear = cc < m60
            if not is_bear:
                env = "🟢 多頭順風（站穩季線，順勢偏多操作）"
                wave_desc = "多頭第 5 浪高檔震盪" if pos_pct >= 85 else ("多頭第 3 浪主升段" if cc >= m20 else "多頭第 2/4 浪回測支撐")
            else:
                env = "🚨 空頭防守（季線之下，嚴控持股 ≤ 3 成）"
                wave_desc = "空頭 B 浪反彈（遇壓宜減碼）" if cc >= m5 else "空頭 C 浪修正（靜待底部止跌）"

            hi_120, lo_120 = float(df_tw["High"].iloc[-120:].max()), float(df_tw["Low"].iloc[-120:].min())
            rng_120 = hi_120 - lo_120
            fib618_tw = hi_120 - rng_120 * 0.618 if rng_120 > 0 else h60
            fib500_tw = hi_120 - rng_120 * 0.500 if rng_120 > 0 else h60

            cands = sorted([
                (v, nm) for v, nm in (
                    (m20, "月線"), (fib618_tw, "Fib 0.618"), (m60, "季線"),
                    (fib500_tw, "Fib 0.5"), (h20, "20日高"), (h60, "60日高")
                ) if v > cc * 1.003
            ], key=lambda x: x[0])
            res1_txt = f"{cands[0][0]:,.0f}（{cands[0][1]}短壓）" if len(cands) >= 1 else f"{h60:,.0f}（前高）"
            res2_txt = f"{cands[1][0]:,.0f}（{cands[1][1]}大壓）" if len(cands) >= 2 else f"{max(h60, m60):,.0f}（大壓）"
            sup1 = m5 if cc >= m5 else (m20 if cc >= m20 else l20)

            # 同步先產生並快取大盤圖表（不放背景執行緒），保證 LINE 卡片一跳出來圖就已經在上面
            try:
                serve_stock_chart("TWII")
            except Exception:
                pass
            base_url = (os.environ.get("RENDER_EXTERNAL_URL") or ("https://james-stock-app." + "onrender.com")).rstrip("/")
            chart_url = f"{base_url}/chart/TWII.png?t={int(time.time())}"

            bubble = {
                "type": "bubble", "size": "giga",
                "header": BOX([
                    T("📊 台股加權指數即時分析", "md", weight="bold", color="#FFFFFF"),
                    T(f"最新：{cc:,.0f}（{chg:+,.0f} 點 / {pct:+.2f}%）", "sm", weight="bold", color="#FDE047" if chg >= 0 else "#86EFAC", margin="xs")
                ], backgroundColor="#1E293B", paddingAll="14px"),
                "hero": {
                    "type": "image", "url": chart_url, "size": "full", "aspectRatio": "4:3", "aspectMode": "fit",
                    "action": {"type": "uri", "uri": chart_url}
                },
                "body": BOX([
                    T(f"• 上檔壓力：{res1_txt} ／ {res2_txt}", "xs", color="#0F172A", wrap=True),
                    T(f"• 下檔支撐：{sup1:,.0f}（短撐）／ {l20:,.0f}（20日低）", "xs", color="#0F172A", wrap=True, margin="xs"),
                    T(f"• 波浪位階：🌊 {wave_desc}", "xs", color="#1E40AF", wrap=True, margin="xs"),
                    {"type": "separator", "margin": "sm", "color": "#E2E8F0"},
                    T(f"🎯 操作策略：{env}", "xs", weight="bold", color="#B91C1C" if is_bear else "#15803D", wrap=True, margin="sm")
                ], paddingAll="12px")
            }
            return {"type": "flex", "altText": f"📊 台股加權指數 {cc:,.0f} ({chg:+,.0f}點)", "contents": bubble}
        except Exception as e:
            return say(f"大盤資料讀取失敗：{e}")

    if full(r"(今日訊號|買賣訊號|訊號清單|今日買賣|signals)"):
        today_str = now_tw().strftime("%Y-%m-%d")
        hist = []
        if GH_TOKEN and GH_REPO:
            try:
                r = requests.get(f"{GH_API_BASE}{GH_REPO}/contents/alert_state.json",
                                 headers={"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}, timeout=6)
                if r.status_code == 200:
                    st = json.loads(base64.b64decode(r.json()["content"]).decode("utf-8"))
                    if st.get("date") == today_str:
                        hist = st.get("history", [])
            except Exception as e:
                return say(f"讀取今日訊號失敗：{e}")
        if not hist:
            return say(f"📭 今日（{today_str}）盤中暫無觸發買賣訊號的個股紀錄。")

        merged = {}
        for h in hist:
            parts = h.split("|")
            if len(parts) >= 5:
                c, nm, kd, px, tg = parts[0], parts[1], parts[2], parts[3], parts[4]
                uid = (c, kd)
                if uid not in merged:
                    merged[uid] = {"code": c, "name": nm, "kind": kd, "px": px, "tags": []}
                if tg not in merged[uid]["tags"]:
                    merged[uid]["tags"].append(tg)

        # 批次抓最新即時價（補齊 MIS 未回傳者），並依「買進一類、賣出一類」分類＋「股價由低到高」排序
        all_items = list(merged.values())
        all_sids = list(dict.fromkeys(x["code"] for x in all_items))
        rt_map = _batch_realtime_quotes(all_sids)
        for sid in all_sids:
            if sid not in rt_map:
                q_fb = fetch_realtime_quote(sid)
                if q_fb:
                    rt_map[sid] = q_fb

        def _sort_price(x):
            q = rt_map.get(x["code"])
            if q and q.get("price"):
                return float(q["price"])
            try:
                return float(re.sub(r"[^0-9.]", "", str(x["px"])) or 0)
            except Exception:
                return 0.0

        buy_items = sorted([x for x in all_items if x["kind"] == "buy"], key=_sort_price)[:15]
        sell_items = sorted([x for x in all_items if x["kind"] == "sell"], key=_sort_price)[:15]

        rows = []
        sections = [
            (f"🟢 買進訊號（共 {len(buy_items)} 檔｜股價由低→高）", "#B91C1C", buy_items),
            (f"🔴 賣出訊號（共 {len(sell_items)} 檔｜股價由低→高）", "#15803D", sell_items),
        ]
        first_sec = True
        for sec_title, sec_col, sec_list in sections:
            if not sec_list:
                continue
            if not first_sec:
                rows.append({"type": "separator", "margin": "md", "color": "#CBD5E1"})
            first_sec = False
            rows.append(T(sec_title, "xs", weight="bold", color=sec_col, margin="sm"))
            for item in sec_list:
                is_b = item["kind"] == "buy"
                act = {"type": "message", "label": item["code"], "text": item["code"]}
                q_now = rt_map.get(item["code"])
                if q_now and q_now.get("price"):
                    ft_i = lambda v: fmt_tick(v, item["code"].startswith("00"))
                    cur_p = q_now["price"]
                    prev_p = q_now.get("yesterday")
                    pct_s = f" ({(cur_p - prev_p) / prev_p * 100:+.1f}%)" if prev_p else ""
                    px_line = f"{'買' if is_b else '賣'}價 {item['px']} ｜ 現價 {ft_i(cur_p)}{pct_s}"
                else:
                    px_line = f"{'買' if is_b else '賣'}價 {item['px']}"

                rows.append(BOX([
                    T(f"{'🟢買' if is_b else '🔴賣'} {item['code']} {item['name']}", "xs", weight="bold", color="#0F172A", flex=4, adjustMode="shrink-to-fit", action=act),
                    T(px_line, "xs", weight="bold", color="#DC2626" if is_b else "#16A34A", flex=6, align="end", adjustMode="shrink-to-fit", action=act),
                ], "horizontal", alignItems="center", paddingTop="4px"))
                rows.append(T(" / ".join(item["tags"]), "xxs", color="#B91C1C" if is_b else "#15803D", wrap=True, action=act))
                rows.append({"type": "separator", "margin": "xs", "color": "#F1F5F9"})

        rows.append(T("💡 點擊任一檔股票可直接查看 K 線診斷圖", "xxs", color="#64748B", align="center", margin="sm"))
        bubble = {
            "type": "bubble", "size": "mega",
            "header": BOX([
                T(f"🔔 今日盤中買賣訊號總覽 ({len(merged)}筆)", "md", weight="bold", color="#FFFFFF"),
                T(f"日期：{today_str}（依買賣分類＋股價由低到高）", "xs", color="#E2E8F0", margin="xs")
            ], backgroundColor="#7C2D12", paddingAll="14px"),
            "body": BOX(rows, paddingAll="12px")
        }
        return {"type": "flex", "altText": f"🔔 今日盤中買賣訊號總覽 ({len(merged)}筆)", "contents": bubble}
        
    if full(r"(狀態|選股狀態|排程|status)"):
        picks_info = "尚未取得雲端掃描紀錄"
        if GH_TOKEN and GH_REPO:
            try:
                r = requests.get(f"{GH_API_BASE}{GH_REPO}/contents/daily_picks.json",
                                 headers={"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}, timeout=6)
                if r.status_code == 200:
                    data = json.loads(base64.b64decode(r.json()["content"]).decode("utf-8"))
                    upd = data.get("updated_at", "未知")
                    sess = data.get("session", "")
                    ids = ", ".join(data.get("all_ids", [])) or "無"
                    picks_info = f"🕒 最後掃描：{upd} ({sess})\n📋 最新名單：{ids}"
            except Exception as e:
                picks_info = f"讀取雲端紀錄失敗：{e}"
        last_ts = _get_last_scan_ts()
        if last_ts > 0:
            tw_tz = timezone(timedelta(hours=8))
            last_auto = datetime.fromtimestamp(last_ts, tz=tw_tz).strftime("%H:%M:%S")
            next_auto = datetime.fromtimestamp(last_ts + 420, tz=tw_tz).strftime("%H:%M") + " 左右"
        else:
            last_auto, next_auto = "等待下次自動觸發", "啟動後每 7 分鐘一次"
        return say(f"✅ 盤中自動選股系統運作中（每 7 分鐘巡檢）\n"
                   f"⏱️ 上次自動觸發：{last_auto}\n"
                   f"⏭️ 預計下次觸發：{next_auto}\n"
                   f"{picks_info}\n\n"
                   f"💡 註：為節省 LINE 額度，僅在精選名單有新變化時才會主動推播；若想立即重掃請輸入「選股」。")

    if full(r"(選股|全市場掃描|立即選股|大盤掃描|scan_all)"):
        return say(trigger_github_scan())
    if full(r"(額度|用量|推播額度|quota)"):
        return say(get_line_quota())
    if full(r"(清單|列表|自選清單|我的自選|list|help|\?|？|說明|指令)"):
        return say(format_watchlist_summary(wl))
     
    if full(r"(重設自選|重置自選|恢復預設|reset)"):
        with _WL_LOCK:
            wl[:] = list(BASE_WATCHLIST)
            save_watchlists()
        return say("✅ 已將自選股恢復為預設清單：\n" + format_watchlist_summary(wl))
    if full(r"(清空自選|清除自選|clear)"):
        with _WL_LOCK:
            wl.clear()
            save_watchlists()
        return say("🗑️ 已清空你的自選股清單。\n隨時可輸入「新增 2330」重新加入。")
    if (m := re.match(r"^(?:新增|加入|add|\+)\s*(.+)$", user_text, re.IGNORECASE)):
        codes = _codes(m.group(1))
        return say(cmd_add(wl, codes) if codes else "⚠️ 請輸入正確的 4 碼股票代號，例如：新增 2330 2603")
    if (m := re.match(r"^(?:刪除|移除|移出|delete|del|remove|-)\s*(.+)$", user_text, re.IGNORECASE)):
        codes = _codes(m.group(1))
        return say(cmd_del(wl, codes) if codes else "⚠️ 請輸入要刪除的 4 碼股票代號，例如：刪除 2330")
    if full(r"(掃描|自選|自選股|快篩|watchlist|scan)"):
        print(f"執行自選股掃描 ({user_id})：{wl}")
        return build_watchlist_scan_card(scan_watchlist(wl), f"📋 我的自選股掃描 ({len(wl)} 檔)")

    ids = _codes(user_text)
    if len(ids) >= 2:
        ids = ids[:MAX_WL]
        print(f"執行臨時多檔掃描：{ids}")
        return build_watchlist_scan_card(scan_watchlist(ids), f"🔎 臨時清單掃描 ({len(ids)} 檔)")
    if len(ids) == 1:
        sid = ids[0]
        print(f"收到單檔查詢：{sid}，來自：{user_id}")
        try:
            res = analyze_single_stock_v6(sid, include_backtest=True, include_inst=True)
            return build_stock_reply_card(res, in_watchlist=(sid in wl)) if res else say(f"❌ 找不到代號 {sid} 或上市櫃資料不足 125 個交易日。")
        except Exception as e:
            print("分析錯誤：", e)
            return say(f"⚠️ 分析 {sid} 時發生錯誤：{e}")
    return None


@app.route("/", methods=["GET", "HEAD"])
def health():
    """健康檢查：給 UptimeRobot 之類的外部監控定時呼叫，避免 Render 免費方案閒置休眠"""
    return "OK"
_LAST_SCAN_FILE = "/tmp/last_scan.txt"

def _get_last_scan_ts():
    try:
        with open(_LAST_SCAN_FILE) as f:
            return float(f.read().strip())
    except Exception:
        return 0.0
def trigger_github_workflow(workflow_file="daily_scan.yml"):
    if not (GH_TOKEN and GH_REPO):
        return False, "Missing GH_TOKEN or GH_REPO"
    url = f"{GH_API_BASE}{GH_REPO}/actions/workflows/{workflow_file}/dispatches"
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    for branch in ("main", "master"):
        r = requests.post(url, headers=headers, json={"ref": branch}, timeout=8)
        if r.status_code in (200, 204):
            return True, f"OK ({branch})"
    return False, f"{r.status_code}: {r.text}"

@app.route("/cron/scan/<secret_key>", methods=["GET", "POST", "HEAD"])
@app.route("/cron/scan", methods=["GET", "POST", "HEAD"])
def cron_trigger_scan(secret_key=None):
    key = secret_key or request.args.get("key")
    if key != "james2026scan":
        return "Forbidden", 403
    tw_now = now_tw()
    t = tw_now.time()
    in_session = (tw_now.weekday() < 5) and ((dtime(9, 0) <= t <= dtime(13, 35)) or (dtime(18, 0) <= t <= dtime(18, 5)))
    if not in_session:
        return f"OK (Wakeup only at {tw_now:%H:%M})", 200

    # 開盤首發直通車：09:01 ~ 09:05 之間只要今日尚未執行過開盤掃描，直接放行（無視冷卻時間）
    open_flag = f"/tmp/open_scan_{tw_now:%Y%m%d}.txt"
    is_open_burst = (dtime(9, 1) <= t <= dtime(9, 5)) and not os.path.exists(open_flag)

    now_ts = time.time()
    if not is_open_burst and (now_ts - _get_last_scan_ts() < 410):
        return f"OK (Cooldown)", 200

    try:
        with open(_LAST_SCAN_FILE, "w") as f:
            f.write(str(now_ts))
        if is_open_burst:
            with open(open_flag, "w") as f:
                f.write("1")
    except Exception:
        pass

    def _trigger_both():
        trigger_github_workflow("daily_scan.yml")
        trigger_github_workflow("intraday_alert.yml")

    threading.Thread(target=_trigger_both, daemon=True).start()
    return f"Triggered async at {tw_now:%H:%M:%S}", 200


def _show_loading(user_id):
    """LINE 一對一聊天室顯示「輸入中」動畫（不占用 replyToken；失敗就略過）"""
    try:
        requests.post(LINE_LOADING_URL, headers={"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"},
                      json={"chatId": user_id, "loadingSeconds": 30}, timeout=5)
    except Exception as e:
        print("載入動畫略過：", e)


def _process_event(ev):
    """背景處理單則文字訊息：算完再用 replyToken 回覆（失敗自動改 push）。這樣 webhook 可立刻回應 LINE，不受分析時間影響"""
    user_id = ev.get("source", {}).get("userId")
    try:
        if user_id and ev.get("source", {}).get("type") == "user":
            _show_loading(user_id)
            raw_in = ev["message"]["text"].strip()
            if any(k in raw_in for k in ("今日精選", "一鍵加自選", "全部加入自選")):
                import base64
                picks_data = {}
                gh_tk = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
                gh_rp = os.environ.get("GITHUB_REPO") or os.environ.get("GH_REPO", "James-8116/James-stock-app")
                if gh_tk:
                    gr = requests.get(
                        f"{''.join(['ht','tps://a','pi.git','hub.co','m/rep','os/'])}{gh_rp}/contents/daily_picks.json",
                        headers={"Authorization": f"token {gh_tk}", "Accept": "application/vnd.github.v3+json"},
                        timeout=6
                    )
                    if gr.status_code == 200:
                        picks_data = json.loads(base64.b64decode(gr.json()["content"]).decode("utf-8"))
                if not picks_data and os.path.exists("daily_picks.json"):
                    with open("daily_picks.json", "r", encoding="utf-8") as f:
                        picks_data = json.load(f)
                all_p = (picks_data.get("engine_a") or []) + (picks_data.get("engine_b") or []) + (picks_data.get("engine_c") or [])
                new_codes = []
                for it in all_p:
                    c = str(it.get("code", "")).strip()
                    if c.isdigit() and len(c) == 4 and c not in new_codes:
                        new_codes.append(c)
                if not new_codes:
                    for c in (picks_data.get("all_ids") or []):
                        cs = str(c).strip()
                        if cs.isdigit() and len(cs) == 4 and cs not in new_codes:
                            new_codes.append(cs)
                if not new_codes:
                    send_line_reply(ev.get("replyToken"), user_id, [{"type": "text", "text": "⚠️ 目前雲端尚無今日精選名單，請先輸入「選股」掃描後再執行一鍵加入！"}])
                    return
                cur_wl = get_user_watchlist(user_id)
                added, skipped = [], []
                for c in new_codes:
                    if c in cur_wl:
                        skipped.append(c)
                    elif len(cur_wl) < 30:
                        cur_wl.append(c)
                        added.append(c)
                if added:
                    save_watchlists()
                res_lines = [f"✅ 今日精選一鍵同步完成（目前自選共 {len(cur_wl)}/30 檔）"]
                if added:
                    res_lines.append(f"➕ 新加入：{', '.join(added)}")
                if skipped:
                    res_lines.append(f"• 已在清單中：{', '.join(skipped)}")
                res_lines.append("🔔 盤中警報與 Streamlit 看板已同步開始監控！")
                send_line_reply(ev.get("replyToken"), user_id, [{"type": "text", "text": "\n".join(res_lines)}])
                return
            
        msg = handle_text(ev["message"]["text"].strip(), user_id)
    except Exception as e:
        print("處理訊息錯誤：", e)
        msg = say(f"⚠️ 處理時發生錯誤：{e}")
    if msg:
        try:
            send_line_reply(ev.get("replyToken"), user_id, [msg])
        except Exception as e:
            print("送出回覆失敗：", e)

@app.route("/chart/<sid>.png")
def serve_stock_chart(sid):
    sid = re.sub(r"[^0-9A-Za-z]", "", sid).upper()
    cache_path = f"/tmp/chart_{sid}.png"
    try:
        if os.path.exists(cache_path) and (time.time() - os.path.getmtime(cache_path) < 60):
            return send_file(cache_path, mimetype="image/png")
    except Exception:
        pass

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 1. 中文字型偵測與雲端自動下載備援
    has_zh = False
    zh_font = None
    for fpath in font_manager.findSystemFonts():
        if any(k in fpath.lower() for k in ("noto", "wqy", "ming", "hei", "kai", "msjh")):
            zh_font = fpath
            break
    if not zh_font:
        tmp_font = "/tmp/NotoSansTC-Bold.otf"
        if not os.path.exists(tmp_font):
            try:
                f_url = "https://raw.githubusercontent." + "com/googlefonts/noto-cjk/main/Sans/OTF/TraditionalChinese/NotoSansCJKtc-Bold.otf"
                r_f = requests.get(f_url, timeout=10)
                if r_f.status_code == 200 and len(r_f.content) > 100000:
                    with open(tmp_font, "wb") as f:
                        f.write(r_f.content)
            except Exception:
                pass
        if os.path.exists(tmp_font):
            zh_font = tmp_font
    if zh_font:
        font_manager.fontManager.addfont(zh_font)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=zh_font).get_name()]
        has_zh = True
    plt.rcParams["axes.unicode_minus"] = False

    # 2. 取得中文股名與歷史日K
    sname = "加權指數" if sid == "TWII" else get_stock_name(sid)
    display_title = f"{sid} {sname}" if (has_zh and sname and sname != sid) else sid

    df = None
    if sid == "TWII":
        try:
            tmp = yf.download("^TWII", period="1y", progress=False)
            if not tmp.empty:
                if isinstance(tmp.columns, pd.MultiIndex):
                    tmp.columns = tmp.columns.get_level_values(0)
                df = tmp.dropna(subset=["Close"])
                rt_tw = fetch_realtime_quote("t00")
                if rt_tw and rt_tw.get("price"):
                    df["Volume"] = df["Volume"].astype(float)
                    df = _merge_live(df, rt_tw)
        except Exception:
            pass
    else:
        for suf in (".TW", ".TWO"):
            tmp = yf.download(f"{sid}{suf}", period="1y", progress=False)
            if not tmp.empty:
                if isinstance(tmp.columns, pd.MultiIndex):
                    tmp.columns = tmp.columns.get_level_values(0)
                df = tmp
                break
    if df is not None and not df.empty:
        rt = fetch_realtime_quote(sid)
        if rt and rt.get("price"):
            df = _merge_live(df, rt)

    # 3. 繪製手機 4:3 雙層圖面（上方 K 線主圖 + 下方成交量副圖）
    fig, (ax, ax_vol) = plt.subplots(
        2, 1, figsize=(7.2, 5.4), dpi=140, sharex=True,
        gridspec_kw={"height_ratios": [3.6, 1.0], "hspace": 0.06}
    )
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    ax_vol.set_facecolor("#0F172A")

    if df is None or len(df) < 30:
        ax.text(0.5, 0.5, f"{display_title} 無足夠資料", color="white", ha="center", va="center", fontsize=16)
        ax.axis("off")
        ax_vol.axis("off")
    else:
        sub = df.iloc[-45:].copy().reset_index(drop=True)
        x = np.arange(len(sub))
        o, h, l, c = sub["Open"].values, sub["High"].values, sub["Low"].values, sub["Close"].values
        vol_lots = (sub["Volume"].fillna(0).values) / (1.0 if sid == "TWII" else 1000.0)
        is_etf = sid.startswith("00")
        ft = lambda v: fmt_tick(v, is_etf)

        # 繪製 K 棒與成交量柱
        bar_colors = ["#EF4444" if c[i] >= o[i] else "#10B981" for i in range(len(sub))]
        for i in range(len(sub)):
            col = bar_colors[i]
            ax.plot([x[i], x[i]], [l[i], h[i]], color=col, linewidth=1.5, zorder=2)
            bot, height = min(o[i], c[i]), max(abs(c[i] - o[i]), (h.max() - l.min()) * 0.005)
            ax.add_patch(plt.Rectangle((x[i] - 0.35, bot), 0.70, height, color=col, zorder=3))

        ax_vol.bar(x, vol_lots, width=0.68, color=bar_colors, alpha=0.82, zorder=2)
        vma5 = (df["Volume"].fillna(0) / (1.0 if sid == "TWII" else 1000.0)).rolling(5).mean().iloc[-len(sub):].values
        ax_vol.plot(x, vma5, color="#FACC15", linewidth=1.4, alpha=0.95, zorder=3, label="5VMA")

        # 月線 (20MA) & 季線 (60MA)
        ma20 = df["Close"].rolling(20).mean().iloc[-len(sub):].values
        ma60 = df["Close"].rolling(60).mean().iloc[-len(sub):].values
        ax.plot(x, ma20, color="#F59E0B", linewidth=1.8, alpha=0.9, label="20MA")
        ax.plot(x, ma60, color="#38BDF8", linewidth=2.0, alpha=0.95, label="60MA")

        # 黃金分割關卡
        hi_w, lo_w = float(df["High"].iloc[-120:].max()), float(df["Low"].iloc[-120:].min())
        rng = hi_w - lo_w
        y_min_v, y_max_v = float(l.min()), float(h.max())
        if rng > 0:
            for ratio, col, lbl in [(0.5, "#60A5FA", "0.5"), (0.618, "#F472B6", "0.618"), (0.786, "#94A3B8", "0.786")]:
                lvl = hi_w - rng * ratio
                if y_min_v * 0.96 <= lvl <= y_max_v * 1.04:
                    ax.axhline(lvl, color=col, linestyle="--", linewidth=1.1, alpha=0.7)
                    ax.text(len(sub) - 0.3, lvl, f" {lbl}: {ft(lvl)}", color=col, fontsize=8.8, fontweight="bold", va="center")

        # 波浪折線
        if "_zigzag" in globals():
            pivots, _, _, _ = _zigzag(df.iloc[-140:], 0.08)
            offset = len(df) - len(sub)
            px = [p[1] + (len(df) - 140) - offset for p in pivots if (p[1] + len(df) - 140) >= offset]
            py = [p[2] for p in pivots if (p[1] + len(df) - 140) >= offset]
            if len(px) >= 2:
                ax.plot(px, py, color="#FBBF24", linestyle=":", linewidth=2.0, alpha=0.95)

        # 買賣訊號箭頭與最新標籤
        if "detect_chart_patterns" in globals():
            buy_pts, sell_pts = [], []
            for i in range(max(20, len(df) - len(sub)), len(df)):
                idx = i - (len(df) - len(sub))
                b_tags, s_tags = detect_chart_patterns(df.iloc[:i + 1])
                if b_tags:
                    ax.scatter(idx, l[idx] * 0.985, marker="^", color="#EF4444", s=75, zorder=5)
                    buy_pts.append((idx, l[idx], b_tags[0]))
                elif s_tags:
                    ax.scatter(idx, h[idx] * 1.015, marker="v", color="#10B981", s=75, zorder=5)
                    sell_pts.append((idx, h[idx], s_tags[0]))

            def _place_smart_label(target_x, target_y, text, is_buy, used_boxes):
                y_span = max(y_max_v - y_min_v, 1e-6)
                x_cands = [target_x - 7, target_x - 4, target_x - 10, target_x + 2, target_x - 13]
                y_offsets = [-0.22, -0.30, 0.25, 0.34, -0.15, 0.18] if is_buy else [0.24, 0.33, -0.22, -0.30, 0.16, -0.16]
                best_pos = (target_x, target_y * (0.93 if is_buy else 1.07))
                best_score = -1e9
                for cx in x_cands:
                    if cx < 3 or cx > len(sub) - 4:
                        continue
                    for dy in y_offsets:
                        cy = target_y + dy * y_span
                        if cy < y_min_v - y_span * 0.10 or cy > y_max_v + y_span * 0.10:
                            continue
                        win_idx = range(max(0, int(cx) - 5), min(len(sub), int(cx) + 6))
                        min_d = 1e9
                        for k in win_idx:
                            for ref_y in (h[k], l[k], ma20[k], ma60[k]):
                                if not np.isnan(ref_y):
                                    dist = abs(cy - ref_y) / y_span
                                    if dist < min_d:
                                        min_d = dist
                        for ux, uy in used_boxes:
                            if abs(cx - ux) < 11 and abs(cy - uy) < y_span * 0.12:
                                min_d -= 0.5
                        if min_d > best_score:
                            best_score = min_d
                            best_pos = (cx, cy)
                used_boxes.append(best_pos)
                fg = "#FCA5A5" if is_buy else "#6EE7B7"
                bg = "#450A0A" if is_buy else "#064E3B"
                bd = "#EF4444" if is_buy else "#10B981"
                ax.annotate(
                    text,
                    xy=(target_x, target_y * (0.985 if is_buy else 1.015)),
                    xytext=best_pos,
                    color=fg, fontsize=8.6, ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=bd, alpha=0.92),
                    arrowprops=dict(arrowstyle="-|>", color=bd, lw=1.1, ls="--", shrinkA=2, shrinkB=2),
                    zorder=7
                )

            used_boxes = []
            if buy_pts:
                bi, bl, btag = buy_pts[-1]
                _place_smart_label(bi, bl, f"▲ {btag if has_zh else 'BUY'} {ft(bl)}", True, used_boxes)
            if sell_pts:
                si, sh, stag = sell_pts[-1]
                _place_smart_label(si, sh, f"▼ {stag if has_zh else 'SELL'} {ft(sh)}", False, used_boxes)

        # 座標軸與樣式設定
        raw_dates = df.index[-len(sub):]
        tick_pos = np.linspace(0, len(sub) - 1, 5, dtype=int)
        tick_lbls = [d.strftime("%m/%d") if hasattr(d, "strftime") else str(d)[5:10] for d in raw_dates[tick_pos]]
        ax_vol.set_xticks(tick_pos)
        ax_vol.set_xticklabels(tick_lbls)

        pad_y = (y_max_v - y_min_v) * 0.16
        ax.set_ylim(y_min_v - pad_y, y_max_v + pad_y)
        ax.set_xlim(-1.5, len(sub) + 8.0)

        vmax = float(np.nanmax(vol_lots)) if len(vol_lots) > 0 else 1.0
        ax_vol.set_ylim(0, max(vmax * 1.25, 1.0))
        ax_vol.yaxis.set_major_locator(plt.MaxNLocator(2))
        ax_vol.text(len(sub) - 0.3, vmax * 0.75, f" 5VMA: {int(round(vma5[-1])):,}" if not np.isnan(vma5[-1]) else "",
                    color="#FACC15", fontsize=8.2, fontweight="bold", va="center")

        title_suffix = " (近45日)" if has_zh else " (45D)"
        ax.set_title(f"{display_title}{title_suffix}", color="#F8FAFC", fontsize=12.5, fontweight="bold", loc="left", pad=8)
        ax.legend(loc="upper left", frameon=False, labelcolor="#CBD5E1", fontsize=8.8, ncol=4)
        ax.tick_params(colors="#CBD5E1", labelsize=9.2, labelbottom=False)
        ax_vol.tick_params(colors="#94A3B8", labelsize=8.5)
        ax.grid(True, color="#1E293B", linestyle="-", linewidth=0.7)
        ax_vol.grid(True, color="#1E293B", linestyle="-", linewidth=0.6)

        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
            ax_vol.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#334155")
        ax.spines["left"].set_color("#334155")
        ax_vol.spines["bottom"].set_color("#334155")
        ax_vol.spines["left"].set_color("#334155")

    buf = io.BytesIO()
    fig.subplots_adjust(left=0.10, right=0.97, top=0.92, bottom=0.07)
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    img_bytes = buf.getvalue()
    try:
        with open(cache_path, "wb") as f:
            f.write(img_bytes)
    except Exception:
        pass
    return send_file(io.BytesIO(img_bytes), mimetype="image/png")



_SEEN_EVENTS = {}  # webhookEventId -> 時間；LINE 失敗重送（redelivery）時避免同一則訊息處理兩次


def _already_seen(ev):
    eid = ev.get("webhookEventId")
    if not eid:
        return False
    now_ts = time.time()
    for k in [k for k, t in _SEEN_EVENTS.items() if now_ts - t > 3600]:
        del _SEEN_EVENTS[k]
    if eid in _SEEN_EVENTS:
        return True
    _SEEN_EVENTS[eid] = now_ts
    return False


@app.route("/callback", methods=["POST"])
def callback():
    body = request.get_json(silent=True)
    if not body or "events" not in body:
        return "OK"
    for ev in body["events"]:
        if ev.get("type") == "message" and ev.get("message", {}).get("type") == "text" and not _already_seen(ev):
            threading.Thread(target=_process_event, args=(ev,), daemon=True).start()
    return "OK"

_LAST_SCAN_TS = 0.0

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
