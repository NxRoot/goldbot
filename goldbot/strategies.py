"""Scalping genome: simple M1 candle patterns + a cost-aware trade simulator.

Every pattern reads only finished candles. The same `signals()`, `stops()` and exit
rules are used by the tuner (backtest) and by the live scalper, so live behaviour
matches what was measured.

Patterns ("money going in" is read from the candle itself: a big body that closes at
its extreme means one side dominated that minute):
  impulse   a large, decisive candle                      -> ride it (or fade it)
  breakout  a strong candle closing through resistance / support (N-bar high / low)
  engulf    a candle that swallows the previous opposite candle
  pinbar    a long rejection wick at a local extreme      -> trade the rejection
  run       several same-colour candles in a row          -> ride (or fade)
  inside    break out of an inside bar
"""
import numpy as np

from . import indicators as ind

# gene spec: ("int", lo, hi) | ("float", lo, hi) | ("choice", [..])
COMMON = {
    "tf": ("choice", [1, 5]),         # candle size in minutes
    "sl": ("float", 1.0, 4.0),        # stop distance in ATR(14); tight stops lose to the spread
    "rr": ("float", 0.4, 2.0),        # take-profit = sl * rr
    "hold": ("int", 1, 20),           # max candles in the trade (M5 is capped at 6 = 30 min)
    "surf": ("choice", [0, 1]),       # 1 = stay in while candles keep our colour, exit on the first opposite one
    "trend": ("choice", [0, 1, 2]),   # 0 none, 1 = with EMA50, 2 = with the H1 trend
    "sess": ("choice", [0, 1, 2, 3, 4]),
    "atr_min": ("choice", [0, 3, 4, 6, 8]),  # volatility gate: only trade when ATR >= k * spread
}
FAMILIES = {
    "impulse": {"k": ("float", 0.8, 2.5), "clv": ("float", 0.6, 0.95), "mode": ("choice", [1, -1])},
    "breakout": {"n": ("int", 5, 60), "k": ("float", 0.3, 1.5)},
    "engulf": {"k": ("float", 0.3, 1.5)},
    "pinbar": {"wick": ("float", 0.5, 0.8), "n": ("int", 5, 30), "k": ("float", 0.5, 2.0)},
    "run": {"n": ("int", 2, 5), "k": ("float", 0.8, 3.0), "mode": ("choice", [1, -1])},
    "inside": {"k": ("float", 0.2, 1.2)},
}
SESSIONS = {0: (0, 24), 1: (7, 21), 2: (12, 21), 3: (0, 7), 4: (7, 12)}  # UTC hours
SESSION_NAMES = {0: "24h", 1: "LDN+NY", 2: "NY", 3: "Asia", 4: "London"}
MIN_STOP_SPREADS = 3.0   # never place a stop tighter than 3 spreads
WARMUP = 250


# Scheduled US data releases (08:30 and 10:00 New York time) are blacked out in BOTH the
# backtest and live trading: candle data hides the spread blow-out and slippage there.
# No entries inside a window, and any open trade is closed at the first bar that closes
# inside one, so nothing is ever held through a release.
RELEASE_WINDOWS_ET = ((8 * 60 + 20, 8 * 60 + 50), (9 * 60 + 55, 10 * 60 + 15))  # minutes of day


def _us_dst_bounds(year):
    import calendar
    import datetime as dt
    def nth_sunday(month, n):
        d = dt.date(year, month, 1)
        d += dt.timedelta(days=(6 - d.weekday()) % 7 + 7 * (n - 1))
        return calendar.timegm((d.year, d.month, d.day, 7, 0, 0))   # 02:00 local ~ 07:00 UTC
    return nth_sunday(3, 2), nth_sunday(11, 1)


def et_minute_of_day(t):
    """New York local minute-of-day for UTC epoch seconds (array), DST aware."""
    t = np.asarray(t, dtype=float)
    off = np.full(t.shape, -5 * 3600.0)
    if t.size:
        import time as _time
        y0, y1 = _time.gmtime(float(t.min())).tm_year, _time.gmtime(float(t.max())).tm_year
        for y in range(y0, y1 + 1):
            a, b = _us_dst_bounds(y)
            off[(t >= a) & (t < b)] = -4 * 3600.0
    return ((t + off) % 86400) // 60


def in_release_window(t):
    m = et_minute_of_day(t)
    out = np.zeros(m.shape, bool)
    for a, b in RELEASE_WINDOWS_ET:
        out |= (m >= a) & (m < b)
    return out


class DS:
    """A candle dataset with lazily cached indicators and candle features."""

    def __init__(self, a):
        self.t, self.o, self.h, self.l, self.c, self.sp = (a[:, i] for i in range(6))
        self.n = len(a)
        self.hour = (self.t % 86400) // 3600
        self.tf = int(round(float(np.median(np.diff(self.t[-500:]))) / 60)) if self.n > 2 else 1
        self._a = a
        self._cache = {}
        # entries happen at the close of the signal bar: block those inside release windows
        self.blocked = in_release_window(self.t + self.tf * 60)
        self.body = self.c - self.o
        self.rng = np.maximum(self.h - self.l, 1e-9)
        self.clv = (self.c - self.l) / self.rng           # 1 = closed on the high, 0 = on the low
        self.green = self.body > 0
        self.red = self.body < 0

    def get(self, name, n=None):
        key = (name, n)
        v = self._cache.get(key)
        if v is None:
            v = self._compute(name, n)
            self._cache[key] = v
        return v

    def _compute(self, name, n):
        if name == "ema":
            return ind.ema(self.c, n)
        if name == "atr":
            return ind.atr(self.h, self.l, self.c, n)
        if name == "adx":
            return ind.adx(self.h, self.l, self.c, n)
        if name == "hh":   # resistance: highest high of the previous n bars (excludes current)
            return ind.shift(ind.rollmax(self.h, n))
        if name == "ll":   # support
            return ind.shift(ind.rollmin(self.l, n))
        if name == "lowest":    # lowest low of the last n bars including current
            return ind.rollmin(self.l, n)
        if name == "highest":
            return ind.rollmax(self.h, n)
        if name == "run":       # signed length of the current same-colour streak
            sgn = np.sign(self.body).astype(int).tolist()
            out, k = [0] * self.n, 0
            for i, v in enumerate(sgn):
                k = (k + v if k * v > 0 else v)
                out[i] = k
            return np.asarray(out)
        if name == "h1_trend":
            return self._h1_trend()
        if name == "next_blocked":
            # index of the first bar at or after i that closes inside a release window
            idx = np.where(self.blocked, np.arange(self.n), self.n + 10 ** 6)
            return np.minimum.accumulate(idx[::-1])[::-1]
        raise KeyError(name)

    def _h1_trend(self):
        """+1/-1: last COMPLETED 1h bar's close vs its EMA20 (no look-ahead)."""
        from .market import resample
        h1 = resample(self._a, self.tf, 60)
        d = np.sign(h1[:, 4] - ind.ema(h1[:, 4], 20))
        d[:20] = 0
        idx = np.searchsorted(h1[:, 0] + 3600, self.t + self.tf * 60, side="right") - 1
        return np.where(idx >= 0, d[np.maximum(idx, 0)], 0.0)


def _edge(cond):
    """True only on the first bar where cond becomes true."""
    out = cond.copy()
    out[1:] &= ~cond[:-1]
    return out


def signals(ds, p):
    """int8 array: +1 long / -1 short / 0. Value at i uses only data up to bar i's close;
    the trade is entered at the open of bar i+1."""
    c, o, h, l = ds.c, ds.o, ds.h, ds.l
    body, rng, clv = ds.body, ds.rng, ds.clv
    atr = ds.get("atr", 14)
    fam = p["family"]
    with np.errstate(invalid="ignore", divide="ignore"):
        if fam == "impulse":
            big = np.abs(body) >= p["k"] * atr
            up = big & ds.green & (clv >= p["clv"])
            dn = big & ds.red & (clv <= 1 - p["clv"])
            long, short = (up, dn) if p["mode"] > 0 else (dn, up)
        elif fam == "breakout":
            strong = np.abs(body) >= p["k"] * atr
            long = _edge(c > ds.get("hh", p["n"])) & ds.green & strong
            short = _edge(c < ds.get("ll", p["n"])) & ds.red & strong
        elif fam == "engulf":
            po, pc = ind.shift(o), ind.shift(c)
            strong = np.abs(body) >= p["k"] * atr
            long = ds.green & (pc < po) & (c >= po) & (o <= pc) & strong
            short = ds.red & (pc > po) & (c <= po) & (o >= pc) & strong
        elif fam == "pinbar":
            lower = (np.minimum(o, c) - l) / rng
            upper = (h - np.maximum(o, c)) / rng
            sized = rng >= p["k"] * atr
            long = (lower >= p["wick"]) & (l <= ds.get("lowest", p["n"])) & sized
            short = (upper >= p["wick"]) & (h >= ds.get("highest", p["n"])) & sized
        elif fam == "run":
            r = ds.get("run")
            n = p["n"]
            move = c - ind.shift(c, n)
            up = (r == n) & (move >= p["k"] * atr)          # fires once, when the run reaches n
            dn = (r == -n) & (-move >= p["k"] * atr)
            long, short = (up, dn) if p["mode"] > 0 else (dn, up)
        elif fam == "inside":
            ph, pl = ind.shift(h), ind.shift(l)
            pph, ppl = ind.shift(h, 2), ind.shift(l, 2)
            was_inside = (ph <= pph) & (pl >= ppl)
            strong = np.abs(body) >= p["k"] * atr
            long = was_inside & (c > pph) & strong
            short = was_inside & (c < ppl) & strong
        else:
            raise KeyError(fam)

        if p["trend"] == 1:
            e = ds.get("ema", 50)
            long = long & (c > e)
            short = short & (c < e)
        elif p["trend"] == 2:
            h1 = ds.get("h1_trend")
            long = long & (h1 > 0)
            short = short & (h1 < 0)
        if p["sess"]:
            h0, h1_ = SESSIONS[p["sess"]]
            ins = (ds.hour >= h0) & (ds.hour < h1_)
            long = long & ins
            short = short & ins
        valid = atr > 0
        if p["atr_min"]:
            valid &= atr >= p["atr_min"] * ds.sp
        valid &= ~ds.blocked
        long = long & valid
        short = short & valid

    sig = np.zeros(ds.n, np.int8)
    sig[long] = 1
    sig[short & ~long] = -1
    sig[:WARMUP] = 0
    return sig


def stops(p, atr, spread):
    """(stop_distance, profit_distance) in price units, measured from the entry fill."""
    sl = max(p["sl"] * atr, MIN_STOP_SPREADS * spread)
    return sl, sl * p["rr"]


def simulate(ds, sig, p, max_spread=0.9, slippage=0.05):
    """Simulate one-position-at-a-time trading of `sig`.

    Costs: entries pay the ask (long) / hit the bid (short) using each bar's real
    spread; stops fill with slippage and at the open if the bar gaps through; if
    stop and target are both touched in one bar the stop is assumed first.
    Exits, whichever comes first: stop, target, "surf" exit (the close of the first
    candle against us, if the strategy surfs), max hold, or a US release window.
    Returns (entry_times, R multiples).
    """
    n = ds.n
    o, h, l, c, sp, t = ds.o, ds.h, ds.l, ds.c, ds.sp, ds.t
    atr = ds.get("atr", 14)
    hold = int(p["hold"])
    surf = bool(p.get("surf"))
    gap = p["tf"] * 60 * 3 + 1
    next_blocked = ds.get("next_blocked")
    BIG = 10 ** 9
    times, rs = [], []
    free = 0
    for i in np.flatnonzero(sig).tolist():
        e = i + 1
        if e >= n or e < free:
            continue
        if t[e] - t[i] > gap or sp[e] > max_spread:
            continue  # session gap between signal and entry, or abnormal spread
        d = int(sig[i])
        half = sp[e] / 2
        entry = o[e] + d * half
        sl_d, tp_d = stops(p, atr[i], sp[i])
        end = min(e + hold - 1, n - 1, int(next_blocked[e]))
        if surf:
            against = (ds.red if d > 0 else ds.green)[e:end + 1]
            if against.any():
                end = e + int(against.argmax())      # leave at that candle's close
        hs = sp[e:end + 1] / 2
        if d > 0:
            hit_sl = (l[e:end + 1] - hs) <= entry - sl_d
            hit_tp = (h[e:end + 1] - hs) >= entry + tp_d
        else:
            hit_sl = (h[e:end + 1] + hs) >= entry + sl_d
            hit_tp = (l[e:end + 1] + hs) <= entry - tp_d
        js = int(hit_sl.argmax()) if hit_sl.any() else BIG
        jt = int(hit_tp.argmax()) if hit_tp.any() else BIG
        if js <= jt and js < BIG:
            j = js
            stop_px = entry - d * sl_d
            open_px = o[e + j] - d * hs[j]          # exit-side price at the bar open
            worse = min(stop_px, open_px) if d > 0 else max(stop_px, open_px)
            pnl = d * (worse - entry) - slippage
        elif jt < BIG:
            j = jt
            pnl = tp_d
        else:
            j = end - e
            pnl = d * ((c[end] - d * hs[j]) - entry)
        times.append(t[e])
        rs.append(pnl / sl_d)
        free = e + j + 1
    return np.asarray(times), np.asarray(rs)


def stats(r):
    n = len(r)
    if n == 0:
        return {"n": 0, "exp": 0.0, "pf": 0.0, "wr": 0.0, "t": 0.0, "dd": 0.0, "sum": 0.0}
    wins = r[r > 0].sum()
    losses = -r[r <= 0].sum()
    sd = r.std(ddof=1) if n > 1 else 0.0
    eq = np.cumsum(r)
    dd = float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max())
    return {"n": n, "exp": float(r.mean()),
            "pf": float(wins / losses) if losses > 0 else 99.0,
            "wr": float((r > 0).mean()),
            "t": float(r.mean() / sd * np.sqrt(n)) if sd > 0 else 0.0,
            "dd": dd, "sum": float(r.sum())}


def describe(p):
    core = {k: v for k, v in p.items() if k in FAMILIES[p["family"]]}
    inner = " ".join(f"{k}={round(v, 2) if isinstance(v, float) else v}" for k, v in core.items())
    return (f"{p['family']} M{p['tf']} [{inner}] stop {p['sl']:.1f}atr target {p['rr']:.1f}R max {p['hold'] * p['tf']}m"
            f"{' surf' if p.get('surf') else ''} {SESSION_NAMES[p['sess']]}"
            f"{('', ' +ema50', ' +H1trend')[p['trend']]}")
