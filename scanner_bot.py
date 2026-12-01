import os, time, requests
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta, timezone

FINMIND_TOKEN = "".join(str(os.environ.get("FINMIND_TOKEN", "")).split())
LINE_TOKEN = "".join(str(os.environ.get("LINE_CHANNEL_ACCESS_TOKEN") or os.environ.get("LINE_TOKEN") or os.environ.get("LINE_ACCESS_TOKEN") or "").split())
LINE_USER_ID = "".join(str(os.environ.get("LINE_USER_ID") or os.environ.get("USER_ID") or "").split())
APP_URL = os.environ.get("STREAMLIT_APP_URL", "https://streamlit.app")
FINMIND_URL = "https://finmindtrade.com"
TW_TZ = timezone(timedelta(hours=8))
TECH_IND = {"半導體業", "電腦及週邊設備業", "電子零組件業", "光電業", "通信網路業", "電子通路業", "資訊服務業", "其他電子業"}
TECH_CODES = {"24", "25", "26", "27", "28", "29", "30", "31"}

def calc_rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    return 100 - (100 / (1 + g / l))

def calc_atr(df, p=14):
    pc = df["Close"].shift(1)
    return pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1).rolling(p).mean()

def detect_patterns(df):
    if len(df) < 15: return [], 0
    o, h, l, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Low", "Close")]
    op, cp, lp = [float(df[k].iloc[-2]) for k in ("Open", "Close", "Low")]
    lp5 = float(df["Low"].iloc[-6:-1].min())
    body, l_shd, u_shd = abs(c - o), min(c, o) - l, h - max(c, o)
    pct = (c - cp) / cp * 100 if cp > 0 else 0.0
    cs = df["Close"]
    ma240 = float(cs.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
    has_240 = ma240 is not None and not pd.isna(ma240)
    below_240 = has_240 and l < ma240 * 0.985 and c > o and l >= lp * 0.995
    reclaim_240 = has_240 and float(df["Low"].iloc[-3:].min()) < ma240 and c > ma240 * 1.005 and c > o
    base_bo, deep_bot = False, below_240
    if len(df) >= 60:
        ma20, ma60 = float(cs.rolling(20).mean().iloc[-1]), float(cs.rolling(60).mean().iloc[-1])
        rsi = float(calc_rsi(cs, 14).iloc[-1])
        base_bo = float(cs.iloc[-6:-1].min()) < ma60 and c > ma20 and c > ma60 and ((c > o and pct >= 3.0) or pct >= 4.0) and rsi <= 76.0
        if not has_240 and c < ma60 * 0.84 and (rsi <= 34.0 or (c - ma20) / ma20 <= -0.09) and c > cp and l >= lp * 0.985:
            deep_bot = True
    tags, bonus = [], 0
    is_ham = l_shd >= max(body, c * 0.003) * 1.5 and u_shd <= l_shd * 0.4
    if l < lp5 and c > lp5 and (c >= o or is_ham): tags.append("🔨破底翻"); bonus += 35
    elif is_ham: tags.append("🔨鎚子止跌"); bonus += 25
    is_eng = cp < op and c > o and o <= cp * 1.003 and c >= op
    if is_eng: tags.append("🔥多頭吞噬"); bonus += 35
    op2, cp2 = float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    is_ms = (op2 - cp2 > cp2 * 0.015) and (abs(cp - op) <= (op2 - cp2) * 0.45) and c > o and c >= (op2 + cp2) / 2.0
    if is_ms and not is_eng: tags.append("🌟晨星反轉"); bonus += 35
    if base_bo: tags.append("🚀築底突破"); bonus += 40
    if ((cp < op and c > o and c >= cp + (op - cp) * 0.5 and pct >= 2.5) or (c > o and pct >= 3.5 and u_shd <= body * 0.35) or reclaim_240) and not (is_eng or is_ms or base_bo):
        tags.append("⚡長紅反攻"); bonus += 30
    if not tags and deep_bot: tags.append("🧲底部止跌"); bonus += 30
    sub12 = df.iloc[-13:-1]
    if len(sub12) >= 10:
        hmax, hmin = float(sub12["High"].max()), float(sub12["High"].rolling(4).max().dropna().min())
        if hmax > 0 and (hmax - hmin) / hmax <= 0.025 and float(sub12["Low"].iloc[6:].min()) > float(sub12["Low"].iloc[:6].min()) * 1.012 and c >= hmax * 0.995:
            tags.append("📐上升三角"); bonus += 30
    return tags, bonus

def detect_sell(df):
    if len(df) < 60: return []
    o, h, c = [float(df[k].iloc[-1]) for k in ("Open", "High", "Close")]
    op, cp, op2, cp2 = float(df["Open"].iloc[-2]), float(df["Close"].iloc[-2]), float(df["Open"].iloc[-3]), float(df["Close"].iloc[-3])
    ma20, ma20p, ma60 = float(df["Close"].rolling(20).mean().iloc[-1]), float(df["Close"].rolling(20).mean().iloc[-2]), float(df["Close"].rolling(60).mean().iloc[-1])
    h20 = float(df["High"].iloc[-20:].max())
    near_h = h >= h20 * 0.995 and float(calc_rsi(df["Close"], 14).iloc[-1]) >= 58.0
    tags = []
    if near_h and (cp2 - op2 > cp2 * 0.012) and abs(cp - op) <= (cp2 - op2) * 0.5 and c < o and c <= (op2 + cp2) / 2.0: tags.append("⚠️高檔夜星")
    elif near_h and cp > op and c < o and o >= cp * 0.997 and c <= op: tags.append("⚠️空頭吞噬")
    elif near_h and ((h - max(c, o)) >= max(abs(c - o), c * 0.003) * 1.2 or (h >= h20 and c < o)): tags.append("⚠️高檔避雷針")
    if cp >= ma20p and cp >= ma60 * 0.98 and c < ma20 and c < o and (c - cp) / cp * 100 <= -2.0: tags.append("⚠️破月線轉弱")
    return tags

def get_twii(lb=60):
    try:
        df = yf.download("^TWII", period="18mo", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        if len(df) < 60: return None
        lp, lprev, hdr = None, None, {"User-Agent": "Mozilla/5.0"}
        try:
            s = requests.Session()
            s.get("https://twse.com.tw", headers=hdr, timeout=4)
            r = s.get("https://twse.com.tw", headers=hdr, timeout=4).json()
            if r.get("msgArray"):
                info = r["msgArray"]
                if info.get("z", "-") not in ("-", ""): lp = float(info["z"])
                if info.get("y", "-") not in ("-", ""): lprev = float(info["y"])
        except Exception: pass
        if lp is None:
            try:
                yr = requests.get("https://yahoo.com", headers=hdr, timeout=4).json()
                meta = yr["chart"]["result"]["meta"]
                lp, lprev = float(meta["regularMarketPrice"]), float(meta.get("previousClose") or meta.get("chartPreviousClose"))
            except Exception: pass
        cs = df["Close"].copy()
        if lp:
            cc, pc = lp, (lprev or float(cs.iloc[-1]))
            cs = pd.concat([cs, pd.Series([cc])], ignore_index=True) if abs(float(cs.iloc[-1]) - cc) > 1 else cs
        else:
            cc, pc = float(cs.iloc[-1]), float(cs.iloc[-2])
        return {"close": cc, "pct": (cc - pc) / pc * 100, "ma60": float(cs.rolling(60).mean().iloc[-1])}
    except Exception: return None
def get_stocks():
    smap, hdr = {}, {"User-Agent": "Mozilla/5.0"}
    for url, suf, kc, kn, ki in [
        ("https://twse.com.tw", ".TW", "公司代號", "公司簡稱", "產業別"),
        ("https://tpex.org.tw", ".TWO", "SecuritiesCompanyCode", "CompanyAbbreviation", "SecuritiesIndustryCode")
    ]:
        try:
            r = requests.get(url, headers=hdr, timeout=10)
            if r.status_code == 200:
                for x in r.json():
                    c, n, ind = str(x.get(kc, "")).strip(), str(x.get(kn, "")).strip(), str(x.get(ki, "")).strip()
                    if len(c) == 4 and c.isdigit() and (ind in TECH_CODES or ind in TECH_IND):
                        smap[c + suf] = {"id": c, "name": n}
        except Exception: pass
    if not smap:
        try:
            import twstock
            for c, info in twstock.codes.items():
                if len(c) == 4 and c.isdigit() and info.type == "股票" and str(info.group).strip() in TECH_IND:
                    smap[c + (".TW" if info.market == "上市" else ".TWO")] = {"id": c, "name": info.name}
        except Exception: pass
    return smap

def inst_5d(sid):
    if not FINMIND_TOKEN: return 0
    try:
        res = requests.get(FINMIND_URL, params={"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "data_id": sid, "start_date": (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d"), "token": FINMIND_TOKEN}, timeout=8).json()
        if res.get("msg") == "success" and res.get("data"):
            df = pd.DataFrame(res["data"])
            df["net"] = df["buy"] - df["sell"]
            return int(round(df[df["date"].isin(sorted(df["date"].unique())[-5:])]["net"].sum() / 1000))
    except Exception: pass
    return 0

def build_box(title, color, items):
    rows = [{"type": "text", "text": title, "weight": "bold", "size": "sm", "color": color, "wrap": True}]
    for x in items:
        inst = f"法人{x['net']:+,}張" if FINMIND_TOKEN else ""
        pat = f"【{x['pat']}】" if x.get("pat") else ""
        rows.append({"type": "box", "layout": "vertical", "margin": "md", "paddingAll": "8px", "backgroundColor": "#F8FAFC", "cornerRadius": "6px", "contents": [
            {"type": "box", "layout": "horizontal", "contents": [
                {"type": "text", "text": f"{x['id']} {x['name']} {pat}".strip(), "weight": "bold", "size": "sm", "color": "#0F172A", "flex": 6, "wrap": True},
                {"type": "text", "text": x["pstr"], "size": "xs", "color": "#DC2626" if "+" in x["pstr"] else "#16A34A", "align": "end", "flex": 4}
            ]},
            {"type": "text", "text": f"買點: {x['buy']} ｜ 抱波段: {x['sell']}", "size": "xs", "color": "#334155", "margin": "xs", "wrap": True},
            {"type": "text", "text": f"防守: {x['stop']} ｜ {x['note']} {inst}".strip(), "size": "xs", "color": "#64748B", "margin": "xs", "wrap": True}
        ]})
    return {"type": "box", "layout": "vertical", "margin": "md", "contents": rows}

def main():
    twii = get_twii(60)
    is_bear = bool(twii and twii["close"] < twii["ma60"])
    smap = get_stocks()
    if not smap: return
    tickers, mdata = list(smap.keys()), {}
    for i in range(0, len(tickers), 200):
        batch = tickers[i:i + 200]
        try:
            data = yf.download(batch, period="14mo", group_by="ticker", progress=False, threads=True, auto_adjust=True)
            for t in batch:
                if t in data.columns.get_level_values(0):
                    d = data[t].dropna(subset=["Close", "Volume"])
                    if len(d) >= 125: mdata[t] = d
        except Exception: pass
        time.sleep(0.15)

    bo, rb, lb = [], [], []
    for t, df in mdata.items():
        cl, op, hi, lo, vo = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
        v5, cv, cc = float((vo / 1000).rolling(5).mean().iloc[-1]), float(vo.iloc[-1]) / 1000, float(cl.iloc[-1])
        if v5 < 1000 or cc < 20 or detect_sell(df): continue
        m5, m20, m120 = float(cl.rolling(5).mean().iloc[-1]), float(cl.rolling(20).mean().iloc[-1]), float(cl.rolling(120).mean().iloc[-1])
        m60s = cl.rolling(60).mean()
        m60, m60_20 = float(m60s.iloc[-1]), float(m60s.iloc[-21])
        m240 = float(cl.rolling(240).mean().iloc[-1]) if len(df) >= 240 else None
        rs = calc_rsi(cl, 14)
        rsi, prsi, atr = float(rs.iloc[-1]), float(rs.iloc[-2]), float(calc_atr(df, 14).iloc[-1])
        if pd.isna(atr) or m60_20 <= 0 or m60 <= 0 or m20 <= 0: continue
        cp, lp, co, ch, clow = float(cl.iloc[-2]), float(lo.iloc[-2]), float(op.iloc[-1]), float(hi.iloc[-1]), float(lo.iloc[-1])
        pct, vr, b60, b20 = (cc - cp) / cp * 100, cv / v5, (cc - m60) / m60, (cc - m20) / m20
        info = smap[t]
        ptags, pbonus = detect_patterns(df)
        pstr = " ".join(ptags)
        box_r = (float(hi.iloc[-6:-1].max()) - float(lo.iloc[-6:-1].min())) / max(float(lo.iloc[-6:-1].min()), 1e-6)
        if cc > m20 > m60 > m120 and (m60 - m60_20) / m60_20 >= 0.025 and b60 <= 0.2 and box_r <= 0.085 and cc > float(cl.iloc[-21:-1].max()) and cc > co and (ch - cc) <= (cc - co) * 0.35 and 2 <= pct <= 8 and vr >= 1.25 and 55 <= rsi <= 73:
            bo.append({"id": info["id"], "name": info["name"], "pat": pstr, "pstr": f"{cc:.1f} ({pct:+.1f}%)", "buy": f"{cc*0.995:.1f}~{cc*1.01:.1f}", "sell": f"守5日({max(m5, cc-2*atr):.1f})/+10%({cc*1.1:.1f})", "stop": f"{max(clow*0.99, cc-1.8*atr, cc*0.945):.1f}", "note": f"量比{vr:.1f}x", "sk": pbonus + vr * 10})
        h60, l60 = float(hi.iloc[-60:].max()), float(lo.iloc[-60:].min())
        sw = h60 - l60
        if sw > 0 and m60 > m60_20:
            f5, f6, f7 = h60 - sw * 0.5, h60 - sw * 0.618, h60 - sw * 0.786
            hf = f6 if (abs(cc - f6) / f6 <= 0.025 or abs(clow - f6) / f6 <= 0.025) else (f5 if (abs(cc - f5) / f5 <= 0.025 or abs(clow - f5) / f5 <= 0.025) else None)
            if hf and rsi <= 44 and (rsi >= prsi - 1 or (min(cc, co) - clow) > abs(cc - co) * 0.7):
                conf = abs(hf - m60) / m60 <= 0.025
                rb.append({"id": info["id"], "name": info["name"], "pat": pstr, "pstr": f"{cc:.1f} ({pct:+.1f}%)", "buy": f"{hf*0.99:.1f}~{hf*1.005:.1f}", "sell": f"過月({m20:.1f})守5日/前高({h60:.1f})", "stop": f"{max(f7, cc*0.945):.1f}", "note": "🔥季線共振" if conf else "📐Fib回測", "sk": pbonus + (100 if conf else 0) + (50 - rsi)})
        if sw > 0:
            f7 = h60 - sw * 0.786
            n120 = abs(cc - m120) / m120 <= 0.035 or abs(clow - m120) / m120 <= 0.035
            n240 = m240 is not None and not pd.isna(m240) and (abs(cc - m240) / m240 <= 0.035 or abs(clow - m240) / m240 <= 0.035)
            nf7 = abs(cc - f7) / f7 <= 0.03 or abs(clow - f7) / f7 <= 0.03
            if (n120 or n240 or nf7) and (rsi <= (28 if is_bear else 30) or b20 <= -0.1) and (cc >= lp or cc > co or (min(cc, co) - clow) > abs(cc - co) * 0.8):
                stag = "年線" if n240 else ("半年線" if n120 else "Fib786")
                lb.append({"id": info["id"], "name": info["name"], "pat": pstr, "pstr": f"{cc:.1f} ({pct:+.1f}%)", "buy": f"{cc*0.985:.1f}~{cc:.1f}", "sell": f"過月({m20:.1f})守5日/+10%({cc*1.1:.1f})", "stop": f"{cc*0.945:.1f}(-5.5%)", "note": f"🧲{stag}/RSI{rsi:.0f}", "sk": pbonus * 2 + abs(b20) * 100 + (40 - rsi)})

    bo, rb, lb = [sorted(x, key=lambda i: i["sk"], reverse=True)[:10] for x in (bo, rb, lb)]
    for grp in (bo, rb, lb):
        for x in grp: x["net"] = inst_5d(x["id"])
    if is_bear and FINMIND_TOKEN:
        bo, rb, lb = [[x for x in grp if x["net"] > 0] for grp in (bo, rb, lb)]
    bo, rb, lb = bo[:5], rb[:5], lb[:5]
    if not LINE_TOKEN or not LINE_USER_ID or not (bo or rb or lb): return

    now_tw = datetime.now(TW_TZ).strftime("%Y/%m/%d %H:%M")
    t_txt = f"加權 {twii['close']:,.0f} ({twii['pct']:+.2f}%) ｜ 季線 {twii['ma60']:,.0f}" if twii else "大盤讀取中"
    body = [{"type": "text", "text": t_txt, "size": "xs", "weight": "bold", "color": "#334155", "wrap": True}, {"type": "text", "text": f"環境：{'🚨 空頭防守 (收緊RSI≤28)' if is_bear else '🟢 多頭順風 (守5日線)'}", "size": "xs", "color": "#B91C1C" if is_bear else "#15803D", "margin": "xs", "wrap": True}]
    secs = [("🧲 引擎C：左側超跌低接", "#D97706", lb), ("📉 引擎B：黃金分割＋季線共振", "#16A34A", rb), ("🚀 引擎A：V6 強勢突破", "#2563EB", bo)]
    if not is_bear: secs = [secs, secs, secs]
    for title, col, items in secs:
        if items: body.extend([{"type": "separator", "margin": "md"}, build_box(f"{title} ({len(items)}檔)", col, items)])

    payload = {"to": LINE_USER_ID, "messages": [{"type": "flex", "altText": f"📊 台股 AI 三引擎盤後訊號 ({now_tw})", "contents": {"type": "bubble", "size": "mega", "header": {"type": "box", "layout": "vertical", "backgroundColor": "#991B1B" if is_bear else "#1E3A8A", "paddingAll": "14px", "contents": [{"type": "text", "text": "📊 台股 AI 三引擎選股訊號", "weight": "bold", "size": "md", "color": "#FFFFFF"}, {"type": "text", "text": f"推播時間：{now_tw}", "size": "xs", "color": "#E2E8F0", "margin": "xs"}]}, "body": {"type": "box", "layout": "vertical", "contents": body}, "footer": {"type": "box", "layout": "vertical", "contents": [{"type": "button", "style": "primary", "color": "#2563EB", "height": "sm", "action": {"type": "uri", "label": "📈 開啟互動 K 線與賣點看板", "uri": APP_URL}}]}}}]}
    resp = requests.post("https://line.me", headers={"Content-Type": "application/json", "Authorization": f"Bearer {LINE_TOKEN}"}, json=payload, timeout=15)
    print("LINE Push Status:", resp.status_code, resp.text)

if __name__ == "__main__":
    main()
