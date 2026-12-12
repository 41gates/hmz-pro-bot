from http.server import HTTPServer, BaseHTTPRequestHandler
import threading
class H(BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b"OK")
    def log_message(self, *a): pass
threading.Thread(target=lambda: HTTPServer(("0.0.0.0", int(os.environ.get("PORT", 10000))), H).serve_forever(), daemon=True).start()
import asyncio, csv, datetime, json, os, urllib.request, websockets
import hmz_core as core

# ================= CONFIGURATION =================
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "")
TG_CHAT_ID = "1209394933"

SYMBOLS = ["R_75", "R_100", "1HZ75V"]   # Scans all 3 Deriv indices simultaneously
MIN_ALERT_SCORE = 60                     # ML Win Score threshold (%)
MAX_DAILY_LOSSES = 2                     # Circuit breaker: pauses alerts after 2 SL hits/day
# =================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "hmz_training_data.csv")
JOURNAL_PATH = os.path.join(BASE_DIR, "hmz_journal.csv")

def tg_api(method, payload=None):
    url = bytes([104,116,116,112,115,58,47,47,97,112,105,46,116,101,108,101,103,114,97,109,46,111,114,103,47,98,111,116]).decode() + TG_BOT_TOKEN + "/" + method
    data = json.dumps(payload).encode() if payload else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"[TG Error] {e}")
        return None

def send_tg(text):
    tg_api("sendMessage", {"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "HTML"})

def log_journal(period, trades, wins, losses, bes, net_r, top_sym, notes):
    new_f = not os.path.exists(JOURNAL_PATH)
    with open(JOURNAL_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_f: w.writerow(["date_utc", "period", "trades", "wins", "losses", "be", "net_r", "top_symbol", "notes"])
        w.writerow([datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M"), period, trades, wins, losses, bes, round(net_r, 2), top_sym, notes])

def build_outlook(sym_states, clf, horizon="Daily"):
    lines = [f"🔮 <b>HMZ {horizon.upper()} OUTLOOK &amp; PREDICTIONS (Ghana/GMT)</b>"]
    for sym, st in sym_states.items():
        ft, engs = st["ft"], st["engs"]
        tr_d, tr_chg = ft.macro_trend()
        tr_txt = f"📈 Bullish ({tr_chg:+.2f}%)" if tr_d == 1 else f"📉 Bearish ({tr_chg:+.2f}%)"
        e1 = engs["1h"]
        fvg_txt = f"Bull FVG {e1.b_bot:.1f}-{e1.b_top:.1f}" if (tr_d == 1 and e1.b_st >= 1) else (f"Bear FVG {e1.s_bot:.1f}-{e1.s_top:.1f}" if (tr_d == -1 and e1.s_st >= 1) else "Awaiting fresh 1h FVG")
        rsi_v = ft.rsi(); atr_v = ft.atr_pct()
        regime = "High Volatility (Prime)" if atr_v > 0.08 else "Normal/Quiet Volatility"
        lines.append(f"\n• <b>{sym}:</b> {tr_txt} | RSI <code>{rsi_v:.0f}</code> | {regime}\n  🎯 <i>Key 1h Zone:</i> <code>{fvg_txt}</code>")
    lines.append("\n⏰ <b>Prime Killzones:</b> London (07:00–12:00 GMT) &amp; NY (12:00–18:00 GMT)\n🛡️ <i>Focus strictly on With-Trend setups with Risk &lt;= 0.30% &amp; +1.5R Break-Even.</i>")
    return "\n".join(lines)

class BotManager:
    def __init__(self):
        self.paused = False
        self.sym_states = {}
        self.clf = None
        self.tot_samples = self.tot_wins = 0
        self.day_w = self.day_l = self.day_be = 0
        self.wk_w = self.wk_l = self.wk_be = 0
        self.sym_r = {s: 0.0 for s in SYMBOLS}
        self.last_day = self.last_wk = None

    def retrain(self):
        self.clf, self.tot_samples, self.tot_wins = core.train_model_from_csv(CSV_PATH)
        wr = (100.0 * self.tot_wins / self.tot_samples) if self.tot_samples else 0.0
        return f"{self.tot_samples} setups ({self.tot_wins}W / {self.tot_samples - self.tot_wins}L, {wr:.1f}% WR)"

    async def telegram_poller(self):
        offset = 0
        while True:
            res = await asyncio.to_thread(tg_api, f"getUpdates?timeout=10&offset={offset}")
            if res and res.get("ok"):
                for u in res.get("result", []):
                    offset = u["update_id"] + 1
                    msg = u.get("message", {})
                    if str(msg.get("chat", {}).get("id")) != str(TG_CHAT_ID): continue
                    txt = msg.get("text", "").strip().lower()
                    if txt == "/pause":
                        self.paused = True; send_tg("⏸️ <b>Bot Paused.</b> Send <code>/resume</code> anytime to re-enable alerts.")
                    elif txt == "/resume":
                        self.paused = False; self.day_l = 0; send_tg("▶️ <b>Bot Resumed!</b> Daily circuit breaker reset. Watching live.")
                    elif txt == "/status":
                        rows = [f"📡 <b>LIVE BOT STATUS</b> ({'PAUSED' if self.paused else 'ACTIVE'})"]
                        for s, st in self.sym_states.items():
                            tr_d, chg = st["ft"].macro_trend()
                            tr_s = f"Bull {chg:+.2f}%" if tr_d == 1 else f"Bear {chg:+.2f}%"
                            tr_open = f"Open {('BUY' if st['live_tr']['dir']==1 else 'SELL')} @ {st['live_tr']['ent']:.2f}" if st["live_tr"] else "Scanning"
                            rows.append(f"• <b>{s}:</b> 24h {tr_s} | {tr_open}")
                        send_tg("\n".join(rows))
                    elif txt == "/stats":
                        dec = self.wk_w + self.wk_l
                        wr = (100.0 * self.wk_w / dec) if dec > 0 else 100.0
                        net = self.wk_w * core.RR_RATIO - self.wk_l
                        send_tg(f"📊 <b>LIVE PERFORMANCE SCORECARD</b>\n• Today: <b>{self.day_w}W / {self.day_l}L / {self.day_be}BE</b>\n• This Week: <b>{self.wk_w}W / {self.wk_l}L / {self.wk_be}BE</b> ({wr:.1f}% WR | <b>{net:+.1f}R</b>)\n• ML Model Base: <b>{self.tot_samples}</b> setups")
                    elif txt == "/outlook":
                        send_tg(build_outlook(self.sym_states, self.clf, "On-Demand"))
            await asyncio.sleep(2)

    async def scheduler(self):
        while True:
            now = datetime.datetime.now(datetime.timezone.utc)
            if now.hour == 23 and now.minute == 55 and self.last_day != now.date():
                self.last_day = now.date()
                tot = self.day_w + self.day_l + self.day_be
                net = self.day_w * core.RR_RATIO - self.day_l
                top_s = max(self.sym_r, key=self.sym_r.get)
                log_journal("DAILY", tot, self.day_w, self.day_l, self.day_be, net, top_s, "Auto Daily Close")
                outlook = build_outlook(self.sym_states, self.clf, "Next-Day")
                send_tg(f"📓 <b>END-OF-DAY TRADING JOURNAL ({now.date()})</b>\n• Trades: <b>{tot}</b> ({self.day_w}W / {self.day_l}L / {self.day_be}BE)\n• Daily Net Result: <b>{net:+.1f}R</b> | Top Pair: <b>{top_s}</b>\n\n{outlook}")
                self.day_w = self.day_l = self.day_be = 0
                if self.paused and self.day_l == 0: self.paused = False
            wk_id = now.isocalendar()[:2]
            if now.weekday() == 6 and now.hour == 23 and now.minute == 56 and self.last_wk != wk_id:
                self.last_wk = wk_id
                tot = self.wk_w + self.wk_l + self.wk_be
                net = self.wk_w * core.RR_RATIO - self.wk_l
                top_s = max(self.sym_r, key=self.sym_r.get)
                ml_stat = self.retrain()
                log_journal("WEEKLY", tot, self.wk_w, self.wk_l, self.wk_be, net, top_s, f"Retrained ML: {ml_stat}")
                wk_out = build_outlook(self.sym_states, self.clf, "Coming Week")
                send_tg(f"🏆 <b>WEEKLY PERFORMANCE JOURNAL &amp; ML RETRAIN</b>\n• Weekly Record: <b>{self.wk_w}W / {self.wk_l}L / {self.wk_be}BE</b> (<b>{net:+.1f}R</b>)\n• Top Performer: <b>{top_s}</b>\n• 🧠 ML Retrained: <code>{ml_stat}</code>\n\n{wk_out}")
                self.wk_w = self.wk_l = self.wk_be = 0
                self.sym_r = {s: 0.0 for s in SYMBOLS}
            await asyncio.sleep(25)
async def keep_alive(ws):
    try:
        while True:
            await asyncio.sleep(20)
            await ws.send(json.dumps({"ping": 1}))
    except Exception:
        pass

async def run_pro_bot():
    ws_url = bytes([119,115,115,58,47,47,97,112,105,46,100,101,114,105,118,119,115,46,99,111,109,47,116,114,97,100,105,110,103,47,118,49,47,111,112,116,105,111,110,115,47,119,115,47,112,117,98,108,105,99]).decode()
    mgr = BotManager()
    ml_stat = mgr.retrain()
    asyncio.create_task(mgr.telegram_poller())
    asyncio.create_task(mgr.scheduler())
    first_boot = True

    while True:
        try:
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                ping_t = asyncio.create_task(keep_alive(ws))
                for sym in SYMBOLS:
                    print(f"Warming up {sym} (15,000 bars)...")
                    all_c = []; end_t = "latest"
                    for _ in range(3):
                        await ws.send(json.dumps({"ticks_history": sym, "adjust_start_time": 1, "count": 5000, "end": end_t, "granularity": 60, "style": "candles"}))
                        while True:
                            m = json.loads(await ws.recv())
                            if "candles" in m:
                                all_c = m["candles"] + all_c; end_t = m["candles"][0]["epoch"] - 1; break
                    aggs = {lbl: core.Agg(sec) for lbl, sec in core.TF_SEC.items() if lbl != "1m"}
                    engs = {lbl: core.Eng() for lbl in core.TF_SEC}
                    ft = core.FeatureTracker()
                    for bar in all_c[:-1]:
                        ft.update(bar); core.step_all_tfs(bar, aggs, engs)
                    mgr.sym_states[sym] = {"aggs": aggs, "engs": engs, "ft": ft, "used": {}, "last_ep": all_c[-1]["epoch"], "prev": None, "live_tr": None}
                    await ws.send(json.dumps({"ticks_history": sym, "adjust_start_time": 1, "count": 2, "end": "latest", "granularity": 60, "style": "candles", "subscribe": 1}))

                if first_boot:
                    out_txt = build_outlook(mgr.sym_states, mgr.clf, "Immediate")
                    send_tg(f"🚀 <b>HMZ PRO DESK ONLINE</b>\n📡 Scanning: <code>{', '.join(SYMBOLS)}</code>\n🧠 ML Model: <code>{ml_stat}</code>\n💬 Commands: <code>/status</code> | <code>/stats</code> | <code>/outlook</code> | <code>/pause</code> | <code>/resume</code>\n\n{out_txt}")
                    first_boot = False
                print("All symbols warmed up! Watching live...")

                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("msg_type") == "pong" or "candles" in msg: continue
                    if "ohlc" in msg:
                        o = msg["ohlc"]; sym = o.get("symbol")
                        if sym not in mgr.sym_states: continue
                        st = mgr.sym_states[sym]
                        bar = {"epoch": o["open_time"], "open": float(o["open"]), "high": float(o["high"]), "low": float(o["low"]), "close": float(o["close"])}
                        if st["last_ep"] is not None and bar["epoch"] > st["last_ep"] and st["prev"]:
                            pb = st["prev"]
                            st["ft"].update(pb); core.step_all_tfs(pb, st["aggs"], st["engs"])
                            tr = st["live_tr"]
                            if tr is not None:
                                lg = tr["dir"] == 1; bhi, blo = pb["high"], pb["low"]; tr["bars"] += 1
                                if tr["ph"] == 1:
                                    if (lg and not (blo > tr["ent"])) or (not lg and not (bhi < tr["ent"])):
                                        tr["ph"] = 2
                                        send_tg(f"⚡ <b>ORDER FILLED — {sym}</b>\nSide: <b>{'BUY' if lg else 'SELL'}</b> @ <code>{tr['ent']:.2f}</code>\nSL: <code>{tr['stp']:.2f}</code> | TP: <code>{tr['tp']:.2f}</code>")
                                    elif (lg and not (bhi < tr["tp"])) or (not lg and not (blo > tr["tp"])) or tr["bars"] > 60:
                                        send_tg(f"⚪ <b>LIMIT CANCELLED — {sym}</b> (Expired/Target hit before fill)")
                                        st["live_tr"] = None; tr = None
                                if tr is not None and tr["ph"] == 2:
                                    rd = abs(tr["ent"] - tr["orig_stp"])
                                    be_px = tr["ent"] + core.BE_TRIGGER_R * rd if lg else tr["ent"] - core.BE_TRIGGER_R * rd
                                    pt_px = tr["ent"] + core.PARTIAL_R * rd if lg else tr["ent"] - core.PARTIAL_R * rd
                                    if not tr["be"] and ((lg and not (bhi < be_px)) or (not lg and not (blo > be_px))):
                                        tr["be"] = True; tr["stp"] = tr["ent"]
                                        send_tg(f"🛡️ <b>BREAK-EVEN LOCKED (+{core.BE_TRIGGER_R}R) — {sym}</b>\nSL moved to Entry <code>{tr['ent']:.2f}</code>")
                                    if not tr["pt"] and ((lg and not (bhi < pt_px)) or (not lg and not (blo > pt_px))):
                                        tr["pt"] = True
                                        send_tg(f"💵 <b>PARTIAL TP REACHED (+{core.PARTIAL_R}R) — {sym}</b>\nConsider banking 50% profit &amp; letting runner ride to <code>{tr['tp']:.2f}</code>!")
                                    hsl = (lg and not (blo > tr["stp"])) or (not lg and not (bhi < tr["stp"]))
                                    htp = (lg and not (bhi < tr["tp"])) or (not lg and not (blo > tr["tp"]))
                                    if hsl or htp:
                                        win = htp and not hsl; is_be = (not win) and tr["be"]
                                        pts = abs(tr["tp"] - tr["ent"]) if win else (0.0 if is_be else -rd)
                                        r_val = core.RR_RATIO if win else (0.0 if is_be else -1.0)
                                        if win: mgr.day_w += 1; mgr.wk_w += 1
                                        elif is_be: mgr.day_be += 1; mgr.wk_be += 1
                                        else: mgr.day_l += 1; mgr.wk_l += 1
                                        mgr.sym_r[sym] = mgr.sym_r.get(sym, 0.0) + r_val
                                        with open(CSV_PATH, "a", newline="") as f:
                                            csv.writer(f).writerow(tr["feat"] + [1 if win else 0])
                                        if mgr.day_l >= MAX_DAILY_LOSSES and not mgr.paused:
                                            mgr.paused = True
                                            send_tg(f"🛑 <b>CIRCUIT BREAKER TRIGGERED</b>\nReached {MAX_DAILY_LOSSES} losses today. New alerts paused until tomorrow (or send <code>/resume</code>).")
                                        hdr = f"🏆 <b>TRADE WON (TP HIT) — {sym}</b>" if win else (f"🛡️ <b>BREAK-EVEN SCRATCH (0R) — {sym}</b>" if is_be else f"❌ <b>TRADE LOST (SL HIT) — {sym}</b>")
                                        send_tg(f"{hdr}\nSide: <b>{'BUY' if lg else 'SELL'}</b>\nPoints/Pips: <b>{pts:+.2f} ({r_val:+.1f}R)</b>\n📊 Today: <b>{mgr.day_w}W / {mgr.day_l}L / {mgr.day_be}BE</b>")
                                        st["live_tr"] = None

                            if not mgr.paused and st["live_tr"] is None:
                                d, hh_l, ht_l, en_l, ent, stp, tp = core.check_signal(pb, st["engs"], st["used"], st["ft"])
                                if d != 0:
                                    e_hh, e_ht, e_en = st["engs"][hh_l], st["engs"][ht_l], st["engs"][en_l]
                                    st["used"][(en_l, d)] = (e_en.b_at if d == 1 else e_en.s_at) or 0
                                    feat = core.build_features(pb, d, hh_l, ht_l, en_l, ent, stp, e_hh, e_ht, e_en, st["ft"])
                                    score = int(round(mgr.clf.predict_proba([feat])[0][1] * 100)) if mgr.clf else 65
                                    if score >= MIN_ALERT_SCORE:
                                        tr_d, chg = st["ft"].macro_trend()
                                        s_nm, s_dr, s_chg, _ = st["ft"].session_info(pb["epoch"])
                                        hdr = f"🟢 <b>HMZ BUY LIMIT — {sym}</b>" if d == 1 else f"🔴 <b>HMZ SELL LIMIT — {sym}</b>"
                                        msg_t = (f"{hdr}\n⏱ Cascade: <b>{hh_l} → {ht_l} → {en_l}</b>\n"
                                                 f"Entry: <code>{ent:.2f}</code> | SL: <code>{stp:.2f}</code> | TP: <code>{tp:.2f}</code>\n"
                                                 f"🧠 <b>ML Win Score: {score}%</b> | 24h Trend: <code>{chg:+.2f}%</code> | {s_nm}")
                                        print(msg_t); send_tg(msg_t)
                                        st["live_tr"] = {"dir": d, "ph": 1, "ent": ent, "stp": stp, "orig_stp": stp, "tp": tp, "be": False, "pt": False, "bars": 0, "feat": feat}
                        st["last_ep"], st["prev"] = bar["epoch"], bar
                ping_t.cancel()
        except Exception as e:
            print(f"[Reconnecting in 5s] {e}")
            await asyncio.sleep(5)

if __name__ == "__main__":
    asyncio.run(run_pro_bot())
