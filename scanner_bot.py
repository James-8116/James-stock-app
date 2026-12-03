import os
import time
import json
import base64
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

FINMIND_TOKEN = "".join(str(os.environ.get("FINMIND_TOKEN", "")).split())
LINE_TOKEN = "".join(str(
    os.environ.get("LINE_CHANNEL_ACCESS_TOKEN")
    or os.environ.get("LINE_TOKEN")
    or os.environ.get("LINE_ACCESS_TOKEN")
    or ""
).split())
LINE_USER_ID = "".join(str(os.environ.get("LINE_USER_ID") or os.environ.get("USER_ID") or "").split())
GH_TOKEN = "".join(str(os.environ.get("GITHUB_TOKEN", "")).split())
GH_REPO = "".join(str(os.environ.get("GITHUB_REPO", "")).split())
APP_URL = os.environ.get("STREAMLIT_APP_URL", "https://james-stockapp." + "streamlit.app")

FINMIND_URL = "https://api.finmindtrade." + "com/api/v4/data"
TWSE_OPENAPI_URL = "https://openapi.twse." + "com.tw/v1/opendata/t187ap03_L"
TPEX_OPENAPI_URL = "https://www.tpex." + "org.tw/openapi/v1/mopsfin_t187ap03_O"
LINE_PUSH_URL = "https://api.line." + "me/v2/bot/message/push"
GH_API_BASE = "https://" + "api.github." + "com/repos/"

TW_TZ = timezone(timedelta(hours=8))
TECH_IND = {"半導體業", "電腦及週邊設備業", "電子零組件業", "光電業", "通信網路業", "電子通路業", "資訊服務業", "其他電子業"}
TECH_CODES = {"24", "25", "26", "27", "28", "29", "30", "31"}
def backup_daily_picks_gh(bo, rb, lb):
    """將每日盤後三引擎選出的精選股自動備份至 GitHub daily_picks.json"""
    if not GH_TOKEN or not GH_REPO:
        return
    url = f"{GH_API_BASE}{GH_REPO}/contents/daily_picks.json"
    headers = {"Authorization": f"token {GH_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    try:
        sha = None
        r_get = requests.get(url, headers=headers, timeout=6)
        if r_get.status_code == 200:
            sha = r_get.json().get("sha")

        record = {
            "updated_at": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
            "engine_A_breakout": [{"id": x["id"], "name": x["name"], "price": x["pstr"], "note": x["note"]} for x in bo],
            "engine_B_rebound": [{"id": x["id"], "name": x["name"], "price": x["pstr"], "note": x["note"]} for x in rb],
            "engine_C_oversold": [{"id": x["id"], "name": x["name"], "price": x["pstr"], "note": x["note"]} for x in lb],
            "all_ids": list(dict.fromkeys([x["id"] for x in (bo + rb + lb)]))
        }

        b64_str = base64.b64encode(json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")).decode("utf-8")
        payload = {"message": f"Backup daily picks ({record['updated_at']})", "content": b64_str}
        if sha:
            payload["sha"] = sha

        r_put = requests.put(url, headers=headers, json=payload, timeout=10)
        print("GitHub 盤後選股備份狀態:", r_put.status_code)
    except Exception as e:
        print("GitHub 備份略過:", e)
def calc_rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / p, min_periods=p, adjust=False).mean()
    return 100 - (100 / (1 + g / l))


def calc_atr(df, p=14):
    pc = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()],
        axis=1
    ).max(axis=1)
    return tr.rolling(p).mean()


def calc_supertrend(df, period=10, multiplier=3.0):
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
def detect_patterns(df):
    """辨識高勝率底部反轉、K線組合與中繼型態（含 W底突破、看漲旗型）"""
    if len(df) < 35:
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
        base_bo = (
            float(cs.iloc[-6:-1].min()) < ma60
            and c > ma20
            and c > ma60
            and ((c > o and pct >= 3.0) or pct >= 4.0)
            and rsi <= 76.0
        )
        if not has_240 and c < ma60 * 0.84 and (rsi <= 34.0 or (c - ma20) / ma20 <= -0.09) and c > cp and l >= lp * 0.985:
            deep_bot = True

    tags, bonus = [], 0

    is_ham = l_shd >= max(body, c * 0.003) * 1.5 and u_shd <= l_shd * 0.4
    if l < lp5 and c > lp5 and (c >= o or is_ham):
        tags.append("🔨破底翻")
        bonus += 35
    elif is_ham:
        tags.append("🔨鎚子止跌")
        bonus += 25

    is_eng = cp < op and c > o and o <= cp * 1.003 and c >= op
    if is_eng:
        tags.append("🔥多頭吞噬")
        bonus += 35

    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    is_ms = (op2 - cp2 > cp2 * 0.015) and (abs(cp - op) <= (op2 - cp2) * 0.45) and c > o and c >= (op2 + cp2) / 2.0
    if is_ms and not is_eng:
        tags.append("🌟晨星反轉")
        bonus += 35

    if base_bo:
        tags.append("🚀築底突破")
        bonus += 40

    if (
        (cp < op and c > o and c >= cp + (op - cp) * 0.5 and pct >= 2.5)
        or (c > o and pct >= 3.5 and u_shd <= body * 0.35)
        or reclaim_240
    ) and not (is_eng or is_ms or base_bo):
        tags.append("⚡長紅反攻")
        bonus += 30

    if not tags and deep_bot:
        tags.append("🧲底部止跌")
        bonus += 30
    sub12 = df.iloc[-13:-1]
    if len(sub12) >= 10:
        hmax = float(sub12["High"].max())
        hmin = float(sub12["High"].rolling(4).max().dropna().min())
        if (
            hmax > 0
            and (hmax - hmin) / hmax <= 0.025
            and float(sub12["Low"].iloc[6:].min()) > float(sub12["Low"].iloc[:6].min()) * 1.012
            and c >= hmax * 0.995
        ):
            tags.append("📐上升三角")
            bonus += 30

    if len(df) >= 35:
        win_w = df.iloc[-35:-1]
        left_part = win_w.iloc[:17]
        right_part = win_w.iloc[17:]
        l1 = float(left_part["Low"].min())
        l1_idx = left_part["Low"].idxmin()
        l2 = float(right_part["Low"].min())
        l2_idx = right_part["Low"].idxmin()
        mid_df = win_w.loc[l1_idx:l2_idx]
        if len(mid_df) >= 5 and l1 > 0:
            neckline = float(mid_df["High"].max())
            vol_avg10 = float(vs.iloc[-11:-1].mean())
            if (
                l2 >= l1 * 0.985
                and (neckline - l1) / l1 >= 0.045
                and cp <= neckline * 1.005
                and c > neckline
                and c > o
                and float(vs.iloc[-1]) > vol_avg10 * 1.15
            ):
                tags.append("🇼W底突破")
                bonus += 45

    if len(df) >= 25:
        pole_low = float(df["Low"].iloc[-24:-10].min())
        pole_high = float(df["High"].iloc[-16:-6].max())
        flag_df = df.iloc[-8:-1]
        if pole_low > 0 and (pole_high - pole_low) / pole_low >= 0.14 and len(flag_df) >= 6:
            f_first_h = float(flag_df["High"].iloc[:3].max())
            f_last_h = float(flag_df["High"].iloc[-3:].max())
            f_first_l = float(flag_df["Low"].iloc[:3].min())
            f_last_l = float(flag_df["Low"].iloc[-3:].min())
            flag_vol = float(flag_df["Volume"].mean())
            pole_vol = float(df["Volume"].iloc[-20:-8].mean())
            if (
                f_last_h < f_first_h
                and f_last_l <= f_first_l
                and f_last_l > pole_low + (pole_high - pole_low) * 0.45
                and flag_vol < pole_vol * 0.85
                and c > f_last_h
                and c > o
                and pct >= 2.0
            ):
                tags.append("🚩看漲旗型")
                bonus += 40

    return tags, bonus
def detect_sell(df):
    """辨識高檔反轉與 M 頭破頸線避雷型態"""
    if len(df) < 60:
        return []

    o, h, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Close")]
    op, cp = float(df["Open"].iloc[-2]), float(df["Close"].iloc[-2])
    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    ma20 = float(df["Close"].rolling(20).mean().iloc[-1])
    ma20p = float(df["Close"].rolling(20).mean().iloc[-2])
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

    win_m = df.iloc[-35:-1]
    left_m = win_m.iloc[:17]
    right_m = win_m.iloc[17:]
    h1 = float(left_m["High"].max())
    h1_idx = left_m["High"].idxmax()
    h2 = float(right_m["High"].max())
    h2_idx = right_m["High"].idxmax()
    mid_m = win_m.loc[h1_idx:h2_idx]
    if len(mid_m) >= 5 and h1 > 0:
        m_neck = float(mid_m["Low"].min())
        if abs(h1 - h2) / h1 <= 0.035 and (h1 - m_neck) / h1 >= 0.05 and cp >= m_neck and c < m_neck and c < o:
            tags.append("⚠️M頭破頸線")

    return tags
def get_twii(lb=60):
    """抓取加權指數 (^TWII) 含證交所 MIS 即時行情與季線多空狀態"""
    try:
        df = yf.download("^TWII", period="18mo", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) < lb:
            return None

        lp, lprev, hdr = None, None, {"User-Agent": "Mozilla/5.0"}
        try:
            s = requests.Session()
            mis_base = "https://mis.twse." + "com.tw/stock/"
            s.get(mis_base + "fibest.jsp", headers=hdr, timeout=4)
            r = s.get(mis_base + "api/getStockInfo.jsp?ex_ch=tse_t00.tw&json=1&delay=0", headers=hdr, timeout=4).json()
            if r.get("msgArray"):
                info = r["msgArray"][0]
                if info.get("z") not in (None, "-", ""):
                    lp = float(info["z"])
                if info.get("y") not in (None, "-", ""):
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
            cc = lp
            pc = lprev or float(cs.iloc[-1])
            if abs(float(cs.iloc[-1]) - cc) > 1:
                cs = pd.concat([cs, pd.Series([cc])], ignore_index=True)
        else:
            cc, pc = float(cs.iloc[-1]), float(cs.iloc[-2])

        return {
            "close": cc,
            "pct": (cc - pc) / pc * 100,
            "ma60": float(cs.rolling(lb).mean().iloc[-1])
        }
    except Exception as e:
        print("get_twii 錯誤:", e)
        return None
def get_stocks():
    """取得上市櫃電子科技類股名單"""
    smap, hdr = {}, {"User-Agent": "Mozilla/5.0"}
    for url, suf, kc, kn, ki in [
        (TWSE_OPENAPI_URL, ".TW", "公司代號", "公司簡稱", "產業別"),
        (TPEX_OPENAPI_URL, ".TWO", "SecuritiesCompanyCode", "CompanyAbbreviation", "SecuritiesIndustryCode")
    ]:
        try:
            r = requests.get(url, headers=hdr, timeout=12)
            if r.status_code == 200:
                for x in r.json():
                    c = str(x.get(kc, "")).strip()
                    n = str(x.get(kn, "")).strip()
                    ind = str(x.get(ki, "")).strip()
                    if len(c) == 4 and c.isdigit() and (ind in TECH_CODES or ind in TECH_IND):
                        smap[c + suf] = {"id": c, "name": n}
        except Exception as e:
            print(f"OpenAPI 讀取略過 ({suf}): {e}")

    if not smap:
        try:
            import twstock
            for c, info in twstock.codes.items():
                if len(c) == 4 and c.isdigit() and info.type == "股票" and str(info.group).strip() in TECH_IND:
                    smap[c + (".TW" if info.market == "上市" else ".TWO")] = {"id": c, "name": info.name}
        except Exception:
            pass
    return smap


def inst_5d(sid):
    """查詢近 5 日三大法人買賣超（張）"""
    if not FINMIND_TOKEN:
        return 0
    try:
        res = requests.get(
            FINMIND_URL,
            params={
                "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
                "data_id": sid,
                "start_date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"),
                "token": FINMIND_TOKEN
            },
            timeout=8
        ).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            recent_dates = sorted(df["date"].unique())[-5:]
            return int(round(df[df["date"].isin(recent_dates)]["net"].sum() / 1000))
    except Exception:
        pass
    return 0
def build_box(title, color, items):
    rows = [{"type": "text", "text": title, "weight": "bold", "size": "sm", "color": color, "wrap": True}]
    for x in items:
        inst = f"法人{x['net']:+,}張" if FINMIND_TOKEN else ""
        pat = f"【{x['pat']}】" if x.get("pat") else ""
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
                    "alignItems": "center",
                    "contents": [
                        {"type": "text", "text": f"{x['id']} {x['name']} {pat}".strip(), "weight": "bold", "size": "sm", "color": "#0F172A", "flex": 5, "wrap": True},
                        {"type": "text", "text": x["pstr"], "size": "xs", "color": "#DC2626" if "+" in x["pstr"] else "#16A34A", "align": "end", "flex": 3},
                        {
                            "type": "box",
                            "layout": "vertical",
                            "flex": 1,
                            "margin": "sm",
                            "backgroundColor": "#0F766E",
                            "cornerRadius": "4px",
                            "paddingAll": "2px",
                            "alignItems": "center",
                            "justifyContent": "center",
                            "action": {"type": "message", "label": f"新增 {x['id']}", "text": f"新增 {x['id']}"},
                            "contents": [
                                {"type": "text", "text": "＋", "size": "sm", "weight": "bold", "color": "#FFFFFF", "align": "center"}
                            ]
                        }
                    ]
                },
                {"type": "text", "text": f"買點: {x['buy']} ｜ 停利: {x['sell']}", "size": "xs", "color": "#334155", "margin": "xs", "wrap": True},
                {"type": "text", "text": f"防守: {x['stop']} ｜ {x['note']} {inst}".strip(), "size": "xs", "color": "#64748B", "margin": "xs", "wrap": True}
            ]
        })
    return {"type": "box", "layout": "vertical", "margin": "md", "contents": rows}
def main():
    twii = get_twii(60)
    is_bear = bool(twii and twii["close"] < twii["ma60"])
    smap = get_stocks()
    if not smap:
        print("無法取得科技股清單，結束執行")
        return

    tickers, mdata = list(smap.keys()), {}
    for i in range(0, len(tickers), 200):
        batch = tickers[i:i + 200]
        try:
            data = yf.download(batch, period="14mo", group_by="ticker", progress=False, threads=True, auto_adjust=True)
            for t in batch:
                if t in data.columns.get_level_values(0):
                    d = data[t].dropna(subset=["Close", "Volume"])
                    if len(d) >= 125:
                        mdata[t] = d
        except Exception as e:
            print("批次下載錯誤:", e)
        time.sleep(0.15)

    bo, rb, lb = [], [], []
    for t, df in mdata.items():
        cl, op, hi, lo, vo = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
        v5 = float((vo / 1000).rolling(5).mean().iloc[-1])
        cv = float(vo.iloc[-1]) / 1000
        cc = float(cl.iloc[-1])

        if v5 < 1000 or cc < 20 or detect_sell(df):
            continue

        m5 = float(cl.rolling(5).mean().iloc[-1])
        m20 = float(cl.rolling(20).mean().iloc[-1])
        m120 = float(cl.rolling(120).mean().iloc[-1])
        m60s = cl.rolling(60).mean()
        m60, m60_20 = float(m60s.iloc[-1]), float(m60s.iloc[-21])
        m240 = float(cl.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None

        rs = calc_rsi(cl, 14)
        rsi, prsi = float(rs.iloc[-1]), float(rs.iloc[-2])
        atr = float(calc_atr(df, 14).iloc[-1])
        if pd.isna(atr) or m60_20 <= 0 or m60 <= 0 or m20 <= 0:
            continue

        st_line_s, st_dir_s = calc_supertrend(df, period=10, multiplier=3.0)
        st_val = float(st_line_s.iloc[-1])
        st_dir = int(st_dir_s.iloc[-1])
        prev_st_dir = int(st_dir_s.iloc[-2])
        if pd.isna(st_val):
            continue

        cp, lp = float(cl.iloc[-2]), float(lo.iloc[-2])
        co, ch, clow = float(op.iloc[-1]), float(hi.iloc[-1]), float(lo.iloc[-1])
        pct = (cc - cp) / cp * 100
        vr = cv / v5
        b60 = (cc - m60) / m60
        b20 = (cc - m20) / m20

        info = smap[t]
        ptags, pbonus = detect_patterns(df)
        st_flip_green = (st_dir == 1 and prev_st_dir == -1)

        if st_flip_green:
            ptags.insert(0, "🟢ST翻綠")
            pbonus += 35

        pstr = " ".join(ptags)
        box_r = (float(hi.iloc[-6:-1].max()) - float(lo.iloc[-6:-1].min())) / max(float(lo.iloc[-6:-1].min()), 1e-6)

        is_pattern_bo = any(k in pstr for k in ("看漲旗型", "W底突破", "上升三角", "築底突破"))

        cond_a1 = (
            cc > m20 > m60 > m120
            and st_dir == 1
            and (m60 - m60_20) / m60_20 >= 0.015
            and b60 <= 0.22
            and (box_r <= 0.095 or is_pattern_bo)
            and cc > float(cl.iloc[-21:-1].max())
            and vr >= 1.20
        )

        cond_a2 = (
            st_flip_green
            and cc > m60
            and cc > m20
            and m60 >= m60_20 * 0.995
            and b60 <= 0.16
            and vr >= 1.50
        )

        if (
            (cond_a1 or cond_a2)
            and cc > co
            and (ch - cc) <= (cc - co) * 0.40
            and 1.8 <= pct <= 9.0
            and 52 <= rsi <= 76
        ):
            dyn_stop = min(cc * 0.975, max(cc * 0.935, st_val))
            stop_pct = (dyn_stop - cc) / cc * 100
            mode_tag = "ST翻綠爆量" if cond_a2 and not cond_a1 else "主升突破"

            bo.append({
                "id": info["id"], "name": info["name"], "pat": pstr,
                "pstr": f"{cc:.1f} ({pct:+.1f}%)",
                "buy": f"{cc * 0.995:.1f}~{cc * 1.01:.1f}",
                "sell": f"漲6.5%鎖利{cc * 1.025:.1f}｜守ST({st_val:.1f})/5日({m5:.1f})",
                "stop": f"收盤破 {dyn_stop:.1f} ({stop_pct:.1f}%)",
                "note": f"{mode_tag}/量{vr:.1f}x",
                "sk": pbonus + vr * 10 + (20 if cond_a2 else 0)
            })
        # ================= 引擎 B：黃金分割＋季線共振 =================
        h60, l60 = float(hi.iloc[-60:].max()), float(lo.iloc[-60:].min())
        sw = h60 - l60
        if sw > 0 and m60 > m60_20:
            f5, f6, f7 = h60 - sw * 0.5, h60 - sw * 0.618, h60 - sw * 0.786
            hf = f6 if (abs(cc - f6) / f6 <= 0.025 or abs(clow - f6) / f6 <= 0.025) else (
                f5 if (abs(cc - f5) / f5 <= 0.025 or abs(clow - f5) / f5 <= 0.025) else None
            )
            k_turn = (cc >= m5 * 0.99 or (min(cc, co) - clow) > abs(cc - co) * 0.6 or cc > co)
            if hf and rsi <= 45 and rsi > prsi and k_turn:
                conf = abs(hf - m60) / m60 <= 0.025
                rb.append({
                    "id": info["id"], "name": info["name"], "pat": pstr,
                    "pstr": f"{cc:.1f} ({pct:+.1f}%)",
                    "buy": f"{hf * 0.99:.1f}~{hf * 1.005:.1f}",
                    "sell": f"觸月線({m20:.1f})落袋｜漲6.5%鎖利{cc * 1.025:.1f}",
                    "stop": f"收盤破 {max(f7, cc * 0.935):.1f} (-6.5%)",
                    "note": "🔥季線共振" if conf else "📐Fib回測",
                    "sk": pbonus + (100 if conf else 0) + (50 - rsi)
                })

        # ================= 引擎 C：高勝率左側超跌低接 =================
        if sw > 0:
            f7 = h60 - sw * 0.786
            n120 = abs(cc - m120) / m120 <= 0.035 or abs(clow - m120) / m120 <= 0.035
            n240 = m240 is not None and not pd.isna(m240) and (
                abs(cc - m240) / m240 <= 0.035 or abs(clow - m240) / m240 <= 0.035
            )
            nf7 = abs(cc - f7) / f7 <= 0.03 or abs(clow - f7) / f7 <= 0.03

            is_right_turn = (cc > m5) and (rsi > prsi) and (cc >= lp or cc > co)
            ma240_20 = float(cl.rolling(240).mean().iloc[-21]) if len(df) >= 261 else None
            long_term_ok = True if (ma240_20 is None or pd.isna(ma240_20) or m240 is None or pd.isna(m240)) else (m240 >= ma240_20 * 0.995)

            if (n120 or n240 or nf7) and (rsi <= (28 if is_bear else 30) or b20 <= -0.10) and is_right_turn and long_term_ok:
                stag = "年線" if n240 else ("半年線" if n120 else "Fib786")
                lb.append({
                    "id": info["id"], "name": info["name"], "pat": pstr,
                    "pstr": f"{cc:.1f} ({pct:+.1f}%)",
                    "buy": f"{cc * 0.985:.1f}~{cc:.1f}",
                    "sell": f"觸月線({m20:.1f})落袋｜漲6.5%鎖利{cc * 1.025:.1f}",
                    "stop": f"收盤破 {cc * 0.935:.1f} (-6.5%)",
                    "note": f"🧲{stag}/RSI{rsi:.0f}",
                    "sk": pbonus * 2 + (40 - rsi)
                })
    bo, rb, lb = [sorted(x, key=lambda i: i["sk"], reverse=True)[:12] for x in (bo, rb, lb)]
    for grp in (bo, rb, lb):
        for x in grp:
            x["net"] = inst_5d(x["id"])
            if x["net"] > 0:
                x["sk"] += min(x["net"] / 50.0, 60.0)
            elif x["net"] < 0:
                x["sk"] -= 25.0

    if is_bear and FINMIND_TOKEN:
        bo, rb, lb = [[x for x in grp if x["net"] > 0] for grp in (bo, rb, lb)]

    bo = sorted(bo, key=lambda i: i["sk"], reverse=True)[:5]
    rb = sorted(rb, key=lambda i: i["sk"], reverse=True)[:5]
    lb = sorted(lb, key=lambda i: i["sk"], reverse=True)[:5]

    if bo or rb or lb:
        backup_daily_picks_gh(bo, rb, lb)

    if not LINE_TOKEN or not LINE_USER_ID or not (bo or rb or lb):
        print("無符合條件之標的或未設定 LINE 環境變數")
        return

    now_tw = datetime.now(TW_TZ).strftime("%Y/%m/%d %H:%M")
    t_txt = f"加權 {twii['close']:,.0f} ({twii['pct']:+.2f}%) ｜ 季線 {twii['ma60']:,.0f}" if twii else "大盤讀取中"
    body = [
        {"type": "text", "text": t_txt, "size": "xs", "weight": "bold", "color": "#334155", "wrap": True},
        {"type": "text", "text": f"環境：{'🚨 空頭防守 (收緊RSI≤28＋法人買超)' if is_bear else '🟢 多頭順風 (SuperTrend＋型態三引擎)'}", "size": "xs", "color": "#B91C1C" if is_bear else "#15803D", "margin": "xs", "wrap": True}
    ]

    sec_c = ("🧲 引擎C：高勝率超跌止跌低接", "#D97706", lb)
    sec_b = ("📉 引擎B：黃金分割＋季線共振", "#16A34A", rb)
    sec_a = ("🚀 引擎A：ST翻綠爆量／順勢突破", "#2563EB", bo)

    secs = [sec_c, sec_b, sec_a] if is_bear else [sec_a, sec_b, sec_c]

    for title, col, items in secs:
        if items:
            body.extend([{"type": "separator", "margin": "md"}, build_box(f"{title} ({len(items)}檔)", col, items)])

    payload = {
        "to": LINE_USER_ID,
        "messages": [{
            "type": "flex",
            "altText": f"📊 台股 AI 三引擎盤後訊號 ({now_tw})",
            "contents": {
                "type": "bubble",
                "size": "mega",
                "header": {
                    "type": "box",
                    "layout": "vertical",
                    "backgroundColor": "#991B1B" if is_bear else "#1E3A8A",
                    "paddingAll": "14px",
                    "contents": [
                        {"type": "text", "text": "📊 台股 AI 三引擎選股訊號", "weight": "bold", "size": "md", "color": "#FFFFFF"},
                        {"type": "text", "text": f"推播時間：{now_tw}", "size": "xs", "color": "#E2E8F0", "margin": "xs"}
                    ]
                },
                "body": {"type": "box", "layout": "vertical", "contents": body},
                "footer": {
                    "type": "box",
                    "layout": "vertical",
                    "contents": [{
                        "type": "button",
                        "style": "primary",
                        "color": "#2563EB",
                        "height": "sm",
                        "action": {"type": "uri", "label": "📈 開啟互動 K 線與賣點看板", "uri": APP_URL}
                    }]
                }
            }
        }]
    }
    resp = requests.post(
        LINE_PUSH_URL,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"},
        json=payload,
        timeout=15
    )
    print("LINE Push Status:", resp.status_code, resp.text)


if __name__ == "__main__":
    main()
