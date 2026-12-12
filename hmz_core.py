import csv, datetime, os
from sklearn.ensemble import RandomForestClassifier

TF_SEC = {"1h": 3600, "30m": 1800, "15m": 900, "5m": 300, "1m": 60}
CASCADES = [("1h", "30m", "1m")]
MSS_WIN, ZONE_LIFE, RR_RATIO = 15, 80, 3.0
ENTRY_MODE = "FVG edge"
USE_KILLZONES = True
BE_TRIGGER_R = 1.5
PARTIAL_R = 2.0
MIN_FVG_PCT = 0.03
MAX_RISK_PCT = 0.30

class Agg:
    def __init__(self, tf): self.tf, self.h, self.l, self.c, self.t, self.b = tf, None, None, None, None, None
    def step(self, bar):
        bk = bar["epoch"] // self.tf
        nb = self.b is None or bk != self.b
        out = (nb and self.t is not None, self.h, self.l, self.c, self.t)
        if nb: self.h, self.l, self.t, self.b = bar["high"], bar["low"], bar["epoch"], bk
        else: self.h, self.l = max(self.h, bar["high"]), min(self.l, bar["low"])
        self.c = bar["close"]
        return out

class Eng:
    def __init__(self):
        self.cnt = 0; self.h, self.l, self.t = [None]*3, [None]*3, [None]*3; self.sh = self.sl = None
        self.bf_t = self.bf_b = self.b_rl = self.b_rlt = self.b_pl = self.b_plt = self.b_top = self.b_bot = self.b_sl = self.b_rt = self.b_tt = self.b_at = None
        self.bf_m = -1; self.bf_live = self.b_raid = self.b_pend = False; self.b_rb = self.b_rlb = self.b_mb = self.b_an = self.b_st = 0
        self.sf_t = self.sf_b = self.s_rh = self.s_rht = self.s_ph = self.s_pht = self.s_top = self.s_bot = self.s_sl = self.s_rt = self.s_tt = self.s_at = None
        self.sf_m = -1; self.sf_live = self.s_raid = self.s_pend = False; self.s_rb = self.s_rhb = self.s_mb = self.s_an = self.s_st = 0

    def step(self, nb, bh, bl, bc, bt, lo, hi, tn):
        if self.b_st == 1 and lo <= self.b_top: self.b_st, self.b_tt = 2, tn
        if self.s_st == 1 and hi >= self.s_bot: self.s_st, self.s_tt = 2, tn
        if nb:
            self.cnt += 1
            if self.b_st > 0 and (bc < self.b_bot or self.cnt - self.b_an > ZONE_LIFE): self.b_st = 0
            if self.s_st > 0 and (bc > self.s_top or self.cnt - self.s_an > ZONE_LIFE): self.s_st = 0
            if self.bf_live and bl <= self.bf_t: self.bf_live = False
            if self.sf_live and bh >= self.sf_b: self.sf_live = False
            if self.sl is not None and bl < self.sl:
                if not self.b_raid: self.b_raid, self.b_rl, self.b_rlb, self.b_rlt = True, bl, self.cnt, bt
                self.b_rb = self.cnt
            if self.b_raid and bl < self.b_rl: self.b_rl, self.b_rlb, self.b_rlt = bl, self.cnt, bt
            if self.b_raid and self.cnt - self.b_rb > MSS_WIN: self.b_raid = False
            if self.b_raid and self.sh is not None and bc > self.sh and self.sh > self.b_rl:
                self.b_pend, self.b_mb, self.b_pl, self.b_plt, self.b_raid = True, self.cnt, self.b_rl, self.b_rlt, False
            if self.sh is not None and bh > self.sh:
                if not self.s_raid: self.s_raid, self.s_rh, self.s_rhb, self.s_rht = True, bh, self.cnt, bt
                self.s_rb = self.cnt
            if self.s_raid and bh > self.s_rh: self.s_rh, self.s_rhb, self.s_rht = bh, self.cnt, bt
            if self.s_raid and self.cnt - self.s_rb > MSS_WIN: self.s_raid = False
            if self.s_raid and self.sl is not None and bc < self.sl and self.sl < self.s_rh:
                self.s_pend, self.s_mb, self.s_ph, self.s_pht, self.s_raid = True, self.cnt, self.s_rh, self.s_rht, False
            self.h, self.l, self.t = [bh, self.h[0], self.h[1]], [bl, self.l[0], self.l[1]], [bt, self.t[0], self.t[1]]
            if self.cnt >= 3:
                if self.h[1] > self.h[2] and self.h[1] > self.h[0]: self.sh = self.h[1]
                if self.l[1] < self.l[2] and self.l[1] < self.l[0]: self.sl = self.l[1]
                if self.l[0] > self.h[2]: self.bf_t, self.bf_b, self.bf_m, self.bf_live = self.l[0], self.h[2], self.cnt - 1, True
                if self.h[0] < self.l[2]: self.sf_t, self.sf_b, self.sf_m, self.sf_live = self.l[2], self.h[0], self.cnt - 1, True
            if self.b_pend and self.cnt >= self.b_mb + 1:
                if self.bf_live and self.b_rlb <= self.bf_m <= self.b_mb:
                    self.b_st, self.b_top, self.b_bot, self.b_sl, self.b_rt, self.b_tt, self.b_at, self.b_an, self.s_st = 1, self.bf_t, self.bf_b, self.b_pl, self.b_plt, None, tn, self.cnt, 0
                self.b_pend = False
            if self.s_pend and self.cnt >= self.s_mb + 1:
                if self.sf_live and self.s_rhb <= self.sf_m <= self.s_mb:
                    self.s_st, self.s_top, self.s_bot, self.s_sl, self.s_rt, self.s_tt, self.s_at, self.s_an, self.b_st = 1, self.sf_t, self.sf_b, self.s_ph, self.s_pht, None, tn, self.cnt, 0
                self.s_pend = False

class FeatureTracker:
    def __init__(self):
        self.closes, self.trs, self.hist_1m = [], [], []
        self.prev_c = self.sess_key = self.sess_open = None
    def update(self, bar):
        c, h, l = bar["close"], bar["high"], bar["low"]
        tr = h - l if self.prev_c is None else max(h - l, abs(h - self.prev_c), abs(l - self.prev_c))
        self.prev_c = c; self.closes.append(c); self.trs.append(tr); self.hist_1m.append(c)
        if len(self.closes) > 30: self.closes.pop(0); self.trs.pop(0)
        if len(self.hist_1m) > 1500: self.hist_1m.pop(0)
        dt = datetime.datetime.fromtimestamp(bar["epoch"], datetime.timezone.utc)
        s_name = "Asian" if dt.hour < 7 else ("London" if dt.hour < 12 else ("NY" if dt.hour < 18 else "Late"))
        sk = (dt.date(), s_name)
        if sk != self.sess_key: self.sess_key, self.sess_open = sk, bar["open"]
    def macro_trend(self):
        if len(self.hist_1m) < 2: return 1, 0.0
        ref, cur = self.hist_1m[0], self.hist_1m[-1]
        return (1 if cur >= ref else -1), ((cur - ref) / ref * 100.0)
    def session_info(self, epoch):
        dt = datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc)
        in_kz = 7 <= dt.hour < 18
        s_name = "London KZ (07-12 GMT)" if 7 <= dt.hour < 12 else ("NY KZ (12-18 GMT)" if 12 <= dt.hour < 18 else ("Asian (00-07 GMT)" if dt.hour < 7 else "Late NY (18-00 GMT)"))
        cur = self.hist_1m[-1] if self.hist_1m else 0.0
        s_chg = ((cur - self.sess_open) / self.sess_open * 100.0) if self.sess_open else 0.0
        return s_name, ("Bullish" if s_chg >= 0 else "Bearish"), s_chg, in_kz
    def rsi(self):
        if len(self.closes) < 15: return 50.0
        g = [max(0.0, self.closes[i] - self.closes[i-1]) for i in range(-14, 0)]
        l = [max(0.0, self.closes[i-1] - self.closes[i]) for i in range(-14, 0)]
        ag, al = sum(g)/14.0, sum(l)/14.0
        return 100.0 if al == 0 else 100.0 - (100.0 / (1.0 + ag / al))
    def atr_pct(self):
        if not self.trs or not self.closes[-1]: return 0.0
        return (sum(self.trs[-14:]) / min(14, len(self.trs))) / self.closes[-1] * 100.0

def step_all_tfs(bar, aggs, engs):
    for lbl in TF_SEC:
        if lbl == "1m":
            engs[lbl].step(True, bar["high"], bar["low"], bar["close"], bar["epoch"], bar["low"], bar["high"], bar["epoch"])
        else:
            d, h, l, c, t = aggs[lbl].step(bar)
            engs[lbl].step(d, h, l, c, t, bar["low"], bar["high"], bar["epoch"])

def build_features(bar, d, hh_lbl, ht_lbl, en_lbl, ent, stp, e_hh, e_ht, e_en, ft):
    hr = datetime.datetime.fromtimestamp(bar["epoch"], datetime.timezone.utc).hour
    px = bar["close"]; tr_d, _ = ft.macro_trend()
    en_g = abs((e_en.b_top - e_en.b_bot) if d == 1 else (e_en.s_top - e_en.s_bot)) / px * 100.0
    ht_g = abs((e_ht.b_top - e_ht.b_bot) if d == 1 else (e_ht.s_top - e_ht.s_bot)) / px * 100.0
    hh_g = abs((e_hh.b_top - e_hh.b_bot) if d == 1 else (e_hh.s_top - e_hh.s_bot)) / px * 100.0
    rk = abs(ent - stp) / px * 100.0
    return [d, tr_d, TF_SEC[hh_lbl]//60, TF_SEC[ht_lbl]//60, TF_SEC[en_lbl]//60, hr, round(en_g,5), round(ht_g,5), round(hh_g,5), round(rk,5), round(ft.rsi(),2), round(ft.atr_pct(),5)]

def passes_pro_filters(bar, d, ent, stp, e_en, ft):
    px = bar["close"]
    en_g = abs((e_en.b_top - e_en.b_bot) if d == 1 else (e_en.s_top - e_en.s_bot)) / px * 100.0
    rk = abs(ent - stp) / px * 100.0
    _, _, _, in_kz = ft.session_info(bar["epoch"])
    if USE_KILLZONES and not in_kz: return False
    if en_g < MIN_FVG_PCT: return False
    if rk > MAX_RISK_PCT: return False
    return True

def check_signal(bar, engs, used_map, ft):
    tr_d, _ = ft.macro_trend()
    for hh_l, ht_l, en_l in CASCADES:
        e_hh, e_ht, e_en = engs[hh_l], engs[ht_l], engs[en_l]
        if tr_d == 1 and e_en.b_st == 1 and (e_en.b_at or 0) != used_map.get((en_l, 1), 0) and e_hh.b_st >= 1 and e_ht.b_st >= 1:
            ent = e_en.b_top if ENTRY_MODE == "FVG edge" else (e_en.b_top + e_en.b_bot)/2; stp = e_en.b_sl
            if ent > stp and passes_pro_filters(bar, 1, ent, stp, e_en, ft):
                return 1, hh_l, ht_l, en_l, ent, stp, ent + RR_RATIO*(ent - stp)
        if tr_d == -1 and e_en.s_st == 1 and (e_en.s_at or 0) != used_map.get((en_l, -1), 0) and e_hh.s_st >= 1 and e_ht.s_st >= 1:
            ent = e_en.s_bot if ENTRY_MODE == "FVG edge" else (e_en.s_top + e_en.s_bot)/2; stp = e_en.s_sl
            if stp > ent and passes_pro_filters(bar, -1, ent, stp, e_en, ft):
                return -1, hh_l, ht_l, en_l, ent, stp, ent - RR_RATIO*(stp - ent)
    return 0, None, None, None, 0, 0, 0

def train_model_from_csv(csv_path):
    if not os.path.exists(csv_path): return None, 0, 0
    X, y = [], []
    with open(csv_path, "r") as f:
        for r in list(csv.reader(f))[1:]:
            if len(r) == 13:
                X.append([float(v) for v in r[:12]])
                y.append(int(r[12]))
    wins = sum(y)
    if len(y) >= 8 and 0 < wins < len(y):
        clf = RandomForestClassifier(n_estimators=120, max_depth=5, random_state=42)
        clf.fit(X, y)
        return clf, len(y), wins
    return None, len(y), wins
