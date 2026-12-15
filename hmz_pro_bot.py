import os
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")
    def log_message(self, *a):
        pass

threading.Thread(
    target=lambda: HTTPServer(("0.0.0.0", int(os.environ.get("PORT", 10000))), H).serve_forever(),
    daemon=True
).start()

import asyncio, csv, datetime, json, urllib.request, websockets
import cv2
from pydantic import BaseModel
from google import genai
from google.genai import types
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

# Initialize Free Gemini Vision Client (reads GEMINI_API_KEY from environment)
ai_client = genai.Client() if os.environ.get("GEMINI_API_KEY") else None

# --- STRUCTURED VISION SCHEMAS ---
class ZoneBox(BaseModel):
    label: str
    ymin: int
    xmin: int
    ymax: int
    xmax: int
    color: str

class TradeLevels(BaseModel):
    entry_y: int
    sl_y: int
    tp_y: int

class ChartAnalysis(BaseModel):
    symbol_and_tf: str
    hmz_rule_check: str
    vela_breakdown: str
    journal_summary: str
    zones: list[ZoneBox]
    levels: TradeLevels

def tg_api(method, payload=None):
    url = f"https://telegram.org{TG_BOT_TOKEN}/{method}"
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

def send_tg_photo(image_path, caption=""):
    boundary = "----HMZBoundary7MA4YWxkTrZu0gW"
    url = f"https://telegram.org{TG_BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as f:
        img_data = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="chat_id"\r\n\r\n{TG_CHAT_ID}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="parse_mode"\r\n\r\nHTML\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="caption"\r\n\r\n{caption[:1000]}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="photo"; filename="marked_chart.jpg"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + img_data + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"[TG Photo Error] {e}")
        return None

def download_tg_photo(file_id, save_path):
    res = tg_api(f"getFile?file_id={file_id}")
    if not res or not res.get("ok"):
        return False
    file_path = res["result"]["file_path"]
    dl_url = f"https://telegram.org{TG_BOT_TOKEN}/{file_path}"
    try:
        urllib.request.urlretrieve(dl_url, save_path)
        return True
    except Exception as e:
        print(f"[TG Download Error] {e}")
        return False

def analyze_and_draw_chart(input_path, output_path):
    if not ai_client:
        return False, "⚠️ <b>GEMINI_API_KEY</b> is missing in Render Environment settings."

    with open(input_path, "rb") as f:
        image_bytes = f.read()

    prompt = """
    You are the HMZ Pro Bot & Vela Quant Mentor. Analyze this chart screenshot strictly for educational purposes.
    Our bot rules:
    - Cascade: 1h -> 30m -> 1m (or 15m -> 5m -> 1m) Liquidity Sweep + Market Structure Shift (MSS) + Fair Value Gap (FVG edge entry).
    - Target R:R = 1:3.0, Auto Break-Even at +1.5R, Partial TP at +2.0R.
    - Killzones: London (07:00-12:00 GMT) & NY (12:00-18:00 GMT). Max SL Risk <= 0.30%, Min 1m FVG >= 0.03%.

    Tasks:
    1. Return normalized coordinates (0 to 1000, where 0 is top/left and 1000 is bottom/right) for:
       - Liquidity Sweep / Raid zone (color: "yellow")
       - Fair Value Gap (FVG) / Origin Zone (color: "blue")
    2. Return horizontal Y-levels (0 to 1000) for Entry, Stop Loss, and Take Profit.
    3. Grade whether the setup passes HMZ Pro Bot rules, give a concise Vela quantitative breakdown, and write a 1-line Journal Summary.
    """

    response = ai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ChartAnalysis,
        ),
    )

    analysis = ChartAnalysis.model_validate_json(response.text)

    img = cv2.imread(input_path)
    h, w, _ = img.shape

    color_map = {
        "yellow": (0, 255, 255),
        "blue": (255, 180, 0),
        "green": (0, 220, 0),
        "red": (0, 0, 255),
    }

    overlay = img.copy()
    for z in analysis.zones:
        x1, y1 = int((z.xmin / 1000) * w), int((z.ymin / 1000) * h)
        x2, y2 = int((z.xmax / 1000) * w), int((z.ymax / 1000) * h)
        bgr = color_map.get(z.color.lower(), (0, 255, 255))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bgr, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)
        cv2.putText(img, z.label, (x1 + 5, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2)

    cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)

    line_specs = [
        (analysis.levels.entry_y, (255, 255, 255), "ENTRY (FVG EDGE)"),
        (analysis.levels.sl_y, (0, 0, 255), "STOP LOSS"),
        (analysis.levels.tp_y, (0, 220, 0), "TAKE PROFIT (3R)"),
    ]
    for norm_y, bgr, tag in line_specs:
        if 0 < norm_y < 1000:
            py = int((norm_y / 1000) * h)
            cv2.line(img, (0, py), (w, py), bgr, 2)
            cv2.putText(img, tag, (15, max(py - 6, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2)

    cv2.imwrite(output_path, img)

    report = (
        f"📊 <b>HMZ &amp; VELA CHART AUDIT</b> ({analysis.symbol_and_tf})\n\n"
        f"✅ <b>HMZ Bot Alignment:</b>\n{analysis.hmz_rule_check}\n\n"
        f"🧠 <b>Vela Quant Breakdown:</b>\n{analysis.vela_breakdown}\n\n"
        f"📓 <b>Auto-Journal Note:</b>\n<code>{analysis.journal_summary}</code>"
    )
    return True, report

def log_journal(period, trades, wins, losses, bes, net_r, top_sym, notes):
    new_f = not os.path.exists(JOURNAL_PATH)
    with open(JOURNAL_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_f:
            w.writerow(["date_utc", "period", "trades", "wins", "losses", "be", "net_r", "top_symbol", "notes"])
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
                    if str(msg.get("chat", {}).get("id")) != str(TG_CHAT_ID):
                        continue

                    # --- HANDLE CHART SCREENSHOTS AUTOMATICALLY ---


