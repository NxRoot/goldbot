"""The trading desk: nine cooperating agents sharing one Hub.

  feed        Capital.com tick stream -> bars, market spec, FX rate
  strategist  evolves + validates strategies on real history (separate process)
  analyst     evaluates approved strategies on every bar close, raises trade proposals
  news        economic-calendar blackouts + headline sentiment
  whale       large-trade flow, order-book imbalance, COT positioning, retail sentiment
  macro       US dollar index + 10y yield momentum
  risk        hard limits: daily loss, profit lock, cooldowns, spread, sessions, kill switch
  sizer       fixed-fractional position sizing with margin and minimum-size checks
  executor    places / monitors / closes the position through the broker
"""
import asyncio
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import aiohttp
import numpy as np

from .brokers import BrokerError
from .capital import SSL_CTX, CapitalError
from .config import DATA
from .hub import utc_day
from .lab import run_lab
from .market import BarBuilder, download_history, resample
from .strategies import DS, in_release_window, signals, stops

TAIL = {1: 6000, 5: 4000, 15: 3000}   # bars used for live signal evaluation
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


TIER_RANK = {"approved": 0, "probation": 1, "explore": 2}


def tradable(s, cfg):
    return not s.get("disabled") and TIER_RANK[s["tier"]] <= TIER_RANK[cfg.trade_tier]


class Ext:
    """Shared HTTP session for the free third-party data sources."""

    def __init__(self):
        self.http = None

    async def start(self):
        self.http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=SSL_CTX), headers=UA,
                                          timeout=aiohttp.ClientTimeout(total=12))

    async def text(self, url, params=None):
        async with self.http.get(url, params=params) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}")
            return await r.text()

    async def json(self, url, params=None):
        return json.loads(await self.text(url, params))

    async def close(self):
        if self.http:
            await self.http.close()


# ───────────────────────────────────────────────────────────── feed
class Feed:
    """Real-time quotes by polling the REST market snapshot ~4x/s (the WebSocket stream is
    delivered 6-8 s late). Bars close on real-time quotes and are then reconciled with the
    broker's official candles, the same data the strategies were tested on."""
    POLL = 0.25

    def __init__(self, hub, client, broker):
        self.hub, self.c, self.broker = hub, client, broker
        self.bb = BarBuilder()
        self.fx_epic = None
        self.fx_inverse = False
        self._polls = []
        self.errors = 0

    async def setup(self):
        hub = self.hub
        acct = self.c.session_info.get("currencyIsoCode", "")
        hub.account["currency"] = acct
        await self.poll_quote()
        instr = hub.spec["currency"]
        if acct == instr:
            hub.fx = 1.0
        else:
            for epic, inv in ((f"{acct}{instr}", False), (f"{instr}{acct}", True)):
                self.fx_epic, self.fx_inverse = epic, inv
                try:
                    await self.poll_fx()
                    break
                except (CapitalError, KeyError, TypeError):
                    self.fx_epic = None
            if not hub.fx:
                raise SystemExit(f"Cannot find an FX rate between {acct} and {instr}")

    async def poll_fx(self):
        if not self.fx_epic:
            return
        snap = (await self.c.market(self.fx_epic))["snapshot"]
        mid = (snap["bid"] + snap["offer"]) / 2
        self.hub.fx = 1 / mid if self.fx_inverse else mid

    async def load_history(self):
        hub, cfg = self.hub, self.hub.cfg

        def progress(tf, n, req):
            hub.status("feed", "busy", f"Loading M{tf} history… {n:,} bars", f"{req} requests")
        for tf, days in ((1, cfg.hist_days_m1), (5, cfg.hist_days_m5)):
            hub.candles[tf].load()
            n = await download_history(self.c, cfg.epic, hub.candles[tf], days, progress)
            c = hub.candles[tf]
            hub.say("feed", f"M{tf} history ready: {len(c):,} real bars "
                            f"({(c.last_t - c.a[0, 0]) / 86400:.0f} days, {n} requests)")
        hub.candles[15].a = resample(hub.candles[5].a, 5, 15)

    async def poll_quote(self):
        """One REST snapshot: real-time bid/offer, market status and contract rules."""
        hub = self.hub
        m = await self.c.market(hub.cfg.epic)
        ins, rules, snap = m["instrument"], m["dealingRules"], m["snapshot"]
        bid, ask = snap.get("bid"), snap.get("offer")
        px = bid or hub.bid or 0
        ms = rules.get("minStopOrProfitDistance", {})
        min_stop = ms.get("value", 0) * px / 100 if ms.get("unit") == "PERCENTAGE" else ms.get("value", 0)
        margin = ins.get("marginFactor", 5)
        hub.spec.update(
            min_size=rules.get("minDealSize", {}).get("value", 0.01),
            size_step=rules.get("minSizeIncrement", {}).get("value", 0.01),
            margin=margin / 100 if ins.get("marginFactorUnit") == "PERCENTAGE" else 1 / max(margin, 1),
            min_stop=min_stop, status=snap.get("marketStatus", "UNKNOWN"),
            currency=ins.get("currency", "USD"))
        if bid is None or ask is None or ask < bid:
            return
        hub.bid, hub.ask = bid, ask
        if hub.spec["status"] != "TRADEABLE":
            return
        now = time.time()
        hub.tick_local = now
        hub.ticks += 1
        self._polls.append(now)
        done = self.bb.on_tick(bid, ask, now)
        self.broker.on_tick()
        if done:
            asyncio.get_running_loop().create_task(self.close_bar(*done))

    def _aggregate(self, tf, start):
        """(Re)build one closed tf-minute bar starting at `start` from M1 bars."""
        a = self.hub.candles[1].a
        src = a[(a[:, 0] >= start) & (a[:, 0] < start + tf * 60)]
        if len(src):
            self.hub.candles[tf].merge(resample(src, 1, tf)[-1:])
            return True
        return False

    async def close_bar(self, row, complete):
        """A minute just ended. Act at once on the bar built from real-time quotes; older bars
        are replaced by the broker's official candles once settled (measured: an official
        candle keeps changing for ~10 s after its minute ends)."""
        hub = self.hub
        t = int(row[0])
        c1 = hub.candles[1]
        gap = int((t - c1.last_t) / 60) if len(c1) else 5
        c1.merge([row])
        closed_tfs = [1]
        for tf in (5, 15):
            if (t // 60 + 1) % tf == 0 and self._aggregate(tf, t + 60 - tf * 60):
                closed_tfs.append(tf)
        if complete and gap <= 2:
            for tf in closed_tfs:
                hub.emit_bar(tf)
        await asyncio.sleep(3)
        try:
            # Only bars that closed more than a minute ago are settled on the broker side;
            # the newest one stays quote-built (accurate to a few cents) until the next pass.
            rows = await self.c.prices(hub.cfg.epic, "MINUTE", limit=min(1000, max(5, gap + 5)))
            c1.merge([r for r in rows if r[0] <= t - 60])
            for tf in (5, 15):   # refresh the latest closed higher-timeframe bar from official M1 data
                self._aggregate(tf, ((t + 60) // (tf * 60)) * tf * 60 - tf * 60)
        except CapitalError as e:
            hub.say("feed", f"official candle sync failed: {e}", "warn")

    async def deep_sync(self):
        """Re-read the last hours of official candles. Guards against a one-off bad API
        response having been merged (observed once: a node returning misaligned bars)."""
        hub = self.hub
        now_min = int(time.time() // 60) * 60
        try:
            m1 = await self.c.prices(hub.cfg.epic, "MINUTE", limit=180)
            hub.candles[1].merge([r for r in m1 if r[0] <= now_min - 120])
            m5 = await self.c.prices(hub.cfg.epic, "MINUTE_5", limit=60)
            hub.candles[5].merge([r for r in m5 if r[0] <= now_min - 600])
            a5 = hub.candles[5].a
            a5 = a5[a5[:, 0] >= (now_min // 900) * 900 - 900 * 20]
            m15 = resample(a5, 5, 15)
            hub.candles[15].merge(m15[1:-1])     # drop possibly partial edge buckets
        except CapitalError as e:
            hub.say("feed", f"deep candle sync failed: {e}", "warn")

    async def run(self):
        hub = self.hub
        last_fx = last_save = time.time()
        was_stale = False
        while True:
            t0 = time.time()
            try:
                await self.poll_quote()
                self.errors = 0
            except (CapitalError, KeyError, TypeError) as e:
                self.errors += 1
                if self.errors in (3, 30):
                    hub.say("feed", f"quote polling failing: {e}", "warn")
            now = time.time()
            if now - last_fx > 30:
                last_fx = now
                try:
                    await self.poll_fx()
                except (CapitalError, KeyError, TypeError):
                    pass
            if now - last_save > 900:
                last_save = now
                await self.deep_sync()
                for tf in (1, 5):
                    hub.candles[tf].trim((hub.cfg.hist_days_m1 if tf == 1 else hub.cfg.hist_days_m5) * 86400 + 2 * 86400)
                    hub.candles[tf].save()
            self._polls = [t for t in self._polls if now - t < 10]
            open_ = hub.spec["status"] == "TRADEABLE"
            age = hub.feed_age()
            stale = (open_ and age > 15) or self.errors >= 3
            if stale and not was_stale:
                hub.say("feed", "Price feed stale — entries blocked until it recovers", "warn")
            was_stale = stale
            st = "warn" if stale else ("ok" if open_ else "idle")
            head = (f"{len(self._polls) / 10:.1f} quotes/s · {self.c.last_latency_ms}ms round-trip"
                    if open_ else f"Market {hub.spec['status'].lower()}")
            hub.status("feed", st, head,
                       f"Real-time REST · {len(hub.candles[1]):,} M1 / {len(hub.candles[5]):,} M5 bars"
                       + (f" · {self.errors} errors" if self.errors else ""))
            await asyncio.sleep(max(0.02, self.POLL - (time.time() - t0)))


# ───────────────────────────────────────────────────────────── strategist
class Strategist:
    def __init__(self, hub):
        self.hub = hub
        self.pool = ProcessPoolExecutor(1)
        self.force = asyncio.Event()

    async def run(self):
        hub = self.hub
        while not hub.ready:
            await asyncio.sleep(0.5)
        while True:
            try:
                await self.evolve()
            except Exception as e:  # the lab must never take the desk down
                hub.lab.update(state="error")
                hub.say("strategist", f"lab run failed: {type(e).__name__}: {e}", "warn")
                hub.status("strategist", "warn", "Lab run failed", str(e)[:80])
            self.force.clear()
            try:
                await asyncio.wait_for(self.force.wait(), hub.cfg.lab_interval_min * 60)
            except asyncio.TimeoutError:
                pass

    async def evolve(self):
        hub, cfg = self.hub, self.hub.cfg
        hub.candles[15].a = resample(hub.candles[5].a, 5, 15)
        data = {tf: hub.candles[tf].a.copy() for tf in (1, 5, 15)}
        hub.lab.update(state="running", started=time.time())
        hub.status("strategist", "busy", "Evolving strategies on real history…",
                   f"{sum(len(a) for a in data.values()):,} bars · population {cfg.lab_population}")
        hub.say("strategist", f"Lab run started: population {cfg.lab_population}, "
                              f"{cfg.lab_generations} generations")
        res = await asyncio.get_running_loop().run_in_executor(
            self.pool, partial(run_lab, data, cfg.lab_population, cfg.lab_generations, cfg.max_active,
                               cfg.max_spread, cfg.stop_slippage, explore_slots=cfg.explore_slots))
        active = res.pop("active")
        old = {s["id"]: s for s in hub.strategies}
        for s in active:
            s["live"] = old.get(s["id"], {}).get("live", {"n": 0, "sum_r": 0.0, "recent": []})
        hub.strategies = active
        hub.lab = {**res, "state": "done", "runs": hub.lab.get("runs", 0) + 1,
                   "next": time.time() + cfg.lab_interval_min * 60}
        (DATA / "strategies.json").write_text(json.dumps({"lab": hub.lab, "strategies": active}, indent=1))
        n_ok = sum(s["tier"] == "approved" for s in active)
        n_pb = sum(s["tier"] == "probation" for s in active)
        n_ex = sum(s["tier"] == "explore" for s in active)
        n_live = sum(tradable(s, cfg) for s in active)
        hub.say("strategist",
                f"Lab done in {res['duration']}s: {res['evaluated']:,} strategies tested → "
                f"{n_ok} approved, {n_pb} probation, {n_explore_txt(n_ex)}; trading {n_live} "
                f"(TRADE_TIER={cfg.trade_tier})")
        head = f"{n_ok} approved · {n_pb} probation · {n_ex} explore"
        if n_live and n_ok == n_live:
            hub.status("strategist", "ok", head, f"Trading {n_live} validated strategies")
        elif n_live:
            hub.status("strategist", "warn", head,
                       f"Trading {n_live} · {n_live - n_ok} unproven (no statistical edge) at half size")
        else:
            hub.status("strategist", "warn", "No tradable strategy — standing down",
                       f"{head} · TRADE_TIER={cfg.trade_tier}")


def n_explore_txt(n):
    return f"{n} explore (unproven)"


# ───────────────────────────────────────────────────────────── risk
class RiskManager:
    def __init__(self, hub):
        self.hub = hub
        self.executor = None
        self.news = None

    def check(self, pr=None):
        """Return None if a new entry is allowed, else the reason it is not."""
        hub, cfg = self.hub, self.hub.cfg
        now = time.time()
        g = time.gmtime(now)
        if hub.paused:
            return "paused by operator"
        h = hub.is_halted()
        if h:
            return f"halted: {h['reason']}"
        if hub.spec["status"] != "TRADEABLE":
            return f"market {hub.spec['status'].lower()}"
        if hub.feed_age() > 15:
            return "price feed stale"
        if hub.spread > cfg.max_spread:
            return f"spread {hub.spread:.2f} > {cfg.max_spread:.2f}"
        if hub.position:
            return "position already open"
        if hub.ctx["news"].get("block"):
            return hub.ctx["news"]["block"]
        if hub.account["equity"] <= 0:
            return "no funds on account"
        mins = g.tm_hour * 60 + g.tm_min
        if g.tm_wday == 4 and mins >= 20 * 60 + 30:
            return "no new trades before the weekend close"
        if 21 * 60 + 45 <= mins < 23 * 60 + 10:
            return "daily rollover window"
        d = hub.day_stats()
        if d["n"] >= cfg.max_trades_day:
            return f"max {cfg.max_trades_day} trades/day reached"
        if d["consec_losses"] >= cfg.max_consec_losses:
            left = cfg.cooldown_min * 60 - (now - d["last_close"])
            if left > 0:
                return f"cooldown after {d['consec_losses']} losses ({left / 60:.0f} min left)"
        return None

    async def run(self):
        hub, cfg = self.hub, self.hub.cfg
        while not hub.ready:
            await asyncio.sleep(0.5)
        while True:
            await asyncio.sleep(1)
            d = hub.day_stats()
            start = d["start"]
            if start > 0 and not hub.is_halted():
                if d["pnl"] <= -cfg.max_daily_loss * start:
                    hub.set_halt(f"daily loss limit −{cfg.max_daily_loss:.0%} hit")
                    await self.executor.flatten("daily loss limit")
                elif d["peak"] >= cfg.profit_lock_at * start and d["pnl"] <= d["peak"] * (1 - cfg.profit_giveback):
                    hub.set_halt(f"profit lock: kept {d['pnl']:+.2f} after peak {d['peak']:+.2f}")
                    await self.executor.flatten("profit lock")
            pos = hub.position
            if pos:
                ev = hub.ctx["news"].get("next")
                g = time.gmtime()
                if ev and 0 < ev["t"] - time.time() < 120:
                    await self.executor.flatten(f"high-impact news in 2 min: {ev['title']}")
                elif g.tm_wday == 4 and g.tm_hour * 60 + g.tm_min >= 20 * 60 + 50:
                    await self.executor.flatten("weekend close")
            why = self.check()
            lim = cfg.max_daily_loss * start
            detail = (f"Day {d['pnl']:+.2f} / stop −{lim:.2f} · {d['n']}/{cfg.max_trades_day} trades · "
                      f"streak −{d['consec_losses']}")
            if hub.halt:
                hub.status("risk", "block", "HALTED", hub.halt["reason"])
            elif why and why != "position already open":
                hub.status("risk", "warn", f"Entries blocked: {why}", detail)
            else:
                hub.status("risk", "ok", "Limits OK" + (" · in trade" if pos else " · armed"),
                           detail + (f" · {self.news.summary}" if self.news else ""))


# ───────────────────────────────────────────────────────────── sizer
class Sizer:
    def __init__(self, hub):
        self.hub = hub
        hub.status("sizer", "idle", f"Risk {hub.cfg.risk_per_trade:.1%} of equity per trade", "waiting for a proposal")

    def size(self, sl_dist, mult):
        """Return (size, risk_amount_in_account_ccy, note). size 0 means rejected."""
        hub, cfg, spec = self.hub, self.hub.cfg, self.hub.spec
        eq = hub.account["equity"]
        step, min_size = spec["size_step"], spec["min_size"]
        loss_per_unit = hub.to_account(sl_dist)
        if loss_per_unit <= 0 or eq <= 0:
            return 0, 0, "no equity / fx rate"
        target = eq * cfg.risk_per_trade * mult
        size = math.floor(target / loss_per_unit / step + 1e-9) * step
        note = ""
        if size < min_size:
            if min_size * loss_per_unit > eq * cfg.risk_per_trade * 2:
                why = (f"account too small: min size {min_size} risks "
                       f"{min_size * loss_per_unit:.2f} > 2× the {cfg.risk_per_trade:.1%} budget")
                hub.status("sizer", "warn", "Rejected — account too small for this stop", why)
                return 0, 0, why
            size, note = min_size, " (minimum size)"
        price = hub.mid
        max_by_margin = math.floor(hub.account["available"] * cfg.max_margin_use
                                   / hub.to_account(price * spec["margin"]) / step + 1e-9) * step
        if size > max_by_margin:
            size, note = max_by_margin, " (capped by margin)"
        if size < min_size:
            why = "not enough free margin for the minimum size"
            hub.status("sizer", "warn", "Rejected — margin", why)
            return 0, 0, why
        size = round(size, 4)
        risk = size * loss_per_unit
        hub.status("sizer", "ok", f"Size {size:g} · risk {risk:.2f} {hub.account['currency']} ({risk / eq:.2%})",
                   f"stop {sl_dist:.2f} · streak ×{mult:.2f}{note} · margin "
                   f"{hub.to_account(size * price * spec['margin']):.2f}")
        return size, risk, f"size {size:g}, risk {risk:.2f}{note}"


# ───────────────────────────────────────────────────────────── executor
class Executor:
    def __init__(self, hub):
        self.hub = hub
        self.broker = None
        self.lock = asyncio.Lock()
        hub.status("executor", "idle", "Flat", f"broker: {hub.cfg.mode}")

    def on_close(self, tr):
        hub = self.hub
        hub.record_trade(tr)
        ccy = hub.account["currency"]
        hub.say("executor", f"CLOSED {'LONG' if tr['dir'] > 0 else 'SHORT'} {tr['size']:g} @ {tr['exit']:.2f} "
                            f"({tr['reason']}) → {tr['pnl']:+.2f} {ccy} ({tr['r']:+.2f}R)",
                "good" if tr["pnl"] > 0 else "bad")
        hub.status("executor", "idle", f"Flat · last {tr['pnl']:+.2f} {ccy} ({tr['reason']})",
                   f"{tr['strategy']} · {tr['r']:+.2f}R")
        for s in hub.strategies:
            if s["id"] == tr["strategy"]:
                lv = s["live"]
                lv["n"] += 1
                lv["sum_r"] = round(lv["sum_r"] + tr["r"], 3)
                lv["recent"] = (lv["recent"] + [tr["r"]])[-6:]
                if len(lv["recent"]) >= 5 and sum(lv["recent"]) <= -4:
                    s["disabled"] = True
                    hub.say("risk", f"Strategy {s['id']} disabled: {sum(lv['recent']):+.1f}R over its last "
                                    f"{len(lv['recent'])} live trades", "warn")

    async def open(self, pr, size, risk):
        hub = self.hub
        async with self.lock:
            if hub.position:
                return "position already open"
            s = pr["strategy"]
            info = {"strategy": s["id"], "risk": risk, "tier": s["tier"], "tf": s["tf"],
                    "surf": bool(s.get("surf")),
                    "deadline": pr.get("deadline") or time.time() + s["hold"] * s["tf"] * 60}
            try:
                pos = await self.broker.open(pr["dir"], size, pr["sl_dist"], pr["tp_dist"], info)
            except (BrokerError, CapitalError) as e:
                hub.say("executor", f"Order failed: {e}", "warn")
                hub.status("executor", "warn", "Order failed", str(e)[:90])
                return str(e)
            hub.say("executor", f"OPENED {'LONG' if pos['dir'] > 0 else 'SHORT'} {pos['size']:g} @ {pos['entry']:.2f} "
                                f"SL {pos['sl']:.2f} TP {pos['tp']:.2f} [{s['id']}]", "trade")
            return None

    async def flatten(self, reason):
        async with self.lock:
            if not self.hub.position:
                return
            self.hub.say("executor", f"Closing position: {reason}", "warn")
            try:
                await self.broker.close(reason)
            except (BrokerError, CapitalError) as e:
                self.hub.say("executor", f"CLOSE FAILED: {e} — will retry", "bad")

    async def run(self):
        hub = self.hub
        while True:
            await asyncio.sleep(1)
            try:
                async with self.lock:
                    await self.broker.poll()
            except (CapitalError, BrokerError) as e:
                hub.say("executor", f"broker sync failed: {e}", "warn")
                continue
            pos = hub.position
            if pos:
                left = pos["deadline"] - time.time()
                hub.status("executor", "busy",
                           f"{'LONG' if pos['dir'] > 0 else 'SHORT'} {pos['size']:g} @ {pos['entry']:.2f} · "
                           f"{pos['upl']:+.2f} {hub.account['currency']}",
                           f"SL {pos['sl']:.2f} · TP {pos['tp']:.2f} · time exit in {max(0, left) / 60:.0f}m · {pos['strategy']}")
                if left <= 0:
                    await self.flatten("time exit")


# ───────────────────────────────────────────────────────────── analyst
class Analyst:
    """The scalper. On every finished candle it (1) manages the open trade — surf exit
    when the candle turns against us — and (2) looks for a pattern entry.
    A signal goes straight to Risk → Sizer → Executor."""

    def __init__(self, hub, risk, sizer, executor):
        self.hub, self.risk, self.sizer, self.executor = hub, risk, sizer, executor
        hub.bar_handlers.append(self.on_bar)
        self.regime = {}

    def streak(self):
        """Size multiplier from today's closed trades: up on wins, down on losses."""
        cfg, m = self.hub.cfg, 1.0
        for t in reversed(self.hub.today_trades()):
            if t["pnl"] > 0 and m >= 1.0:
                m = min(cfg.win_cap, m * cfg.win_step)
            elif t["pnl"] <= 0 and m <= 1.0:
                m = max(cfg.loss_floor, m * cfg.loss_step)
            else:
                break
        return m

    def update_regime(self):
        hub = self.hub
        a = hub.candles[1].tail(400)
        if len(a) < 100:
            return
        ds = DS(a)
        atr = float(ds.get("atr", 14)[-1])
        ratio = atr / hub.spread if hub.spread > 0 else 0.0
        last = a[-1]
        colour = "green" if last[4] > last[1] else "red" if last[4] < last[1] else "flat"
        self.regime = {"atr1": atr, "ratio": ratio}
        watch = [s for s in hub.strategies if tradable(s, hub.cfg)]
        speed = "fast" if ratio >= 6 else "normal" if ratio >= 3 else "slow"
        hub.status("analyst", "ok" if watch else "idle",
                   f"{speed.capitalize()} market · ATR(M1) {atr:.2f} = {ratio:.1f}× spread",
                   f"Last candle {colour} {abs(last[4] - last[1]):.2f} · watching {len(watch)} "
                   f"pattern{'' if len(watch) == 1 else 's'}")

    async def on_bar(self, tf):
        hub = self.hub
        if not hub.ready:
            return
        try:
            bars = hub.candles[tf]
            pos = hub.position
            if pos and pos.get("tf") == tf and len(bars):
                last = bars.a[-1]
                turned = (last[4] - last[1]) * pos["dir"] < 0
                if in_release_window(np.array([time.time()]))[0]:
                    # same rule as the backtest: never hold through a scheduled US data release
                    await self.executor.flatten("scheduled US data window")
                elif pos.get("surf") and turned and last[0] >= pos["opened"] - 5:
                    await self.executor.flatten("surf exit: candle turned")
            if tf == 1:
                self.update_regime()
            strs = [s for s in hub.strategies if s["tf"] == tf and tradable(s, hub.cfg)]
            if not strs or hub.position:
                return
            a = bars.tail(TAIL[tf])
            if len(a) < 600 or time.time() - (a[-1, 0] + tf * 60) > 20:
                return   # not enough data, or the bar is not the one that just closed
            ds = DS(a)
            votes = []
            for s in strs:
                sig = int(signals(ds, s)[-1])
                if sig:
                    votes.append((s, sig))
            if not votes:
                return
            if len({d for _, d in votes}) > 1:
                hub.say("analyst", "Patterns disagree on direction — no trade")
                return
            s, d = max(votes, key=lambda v: v[0]["oos"]["exp"])
            atr = float(ds.get("atr", 14)[-1])
            sl_dist, tp_dist = stops(s, atr, float(a[-1, 5]))
            sl_dist = max(sl_dist, hub.spec["min_stop"] * 2)
            await self.propose({"strategy": s, "dir": d, "atr": atr, "sl_dist": round(sl_dist, 2),
                                "tp_dist": round(tp_dist, 2),
                                "deadline": a[-1, 0] + tf * 60 + s["hold"] * tf * 60})
        except Exception as e:
            hub.say("analyst", f"scalper error: {type(e).__name__}: {e}", "warn")

    async def propose(self, pr):
        """Signal → Risk → Sizer → Executor."""
        hub = self.hub
        s, d = pr["strategy"], pr["dir"]
        side = "LONG" if d > 0 else "SHORT"
        dec = {"t": time.time(), "strategy": s["id"], "dir": d, "price": hub.mid, "steps": [], "outcome": ""}
        hub.decisions.append(dec)
        hub.say("analyst", f"{s['family'].upper()} {side} [{s['id']}] · stop {pr['sl_dist']:.2f} "
                           f"target {pr['tp_dist']:.2f}", "trade")

        def step(agent, ok, text):
            dec["steps"].append({"a": agent, "ok": ok, "m": text})
            if not ok:
                dec["outcome"] = f"rejected by {agent}: {text}"
                hub.say(agent, f"Rejected {side}: {text}")
            return ok

        why = self.risk.check(pr)
        if not step("risk", why is None, why or "within limits"):
            return dec
        mult = self.streak()
        size, risk, note = self.sizer.size(pr["sl_dist"], mult)
        if not step("sizer", size > 0, note):
            return dec
        err = await self.executor.open(pr, size, risk)
        if step("executor", err is None, err or "filled"):
            dec["outcome"] = f"opened {side} {size:g}"
        return dec


# ───────────────────────────────────────────────────────────── news
class NewsFilter:
    CAL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    RSS = "https://news.google.com/rss/search"

    def __init__(self, hub, ext):
        self.hub, self.ext = hub, ext
        self.events = []
        self.summary = "loading calendar…"
        self.cache = DATA / "calendar.json"

    async def fetch_calendar(self):
        try:
            raw = await self.ext.json(self.CAL)
            self.cache.write_text(json.dumps(raw))
        except Exception as e:
            if not self.cache.exists():
                raise
            raw = json.loads(self.cache.read_text())
            self.hub.say("news", f"calendar fetch failed ({e}); using cached copy", "warn")
        ev = []
        for e in raw:
            if e.get("impact") != "High" or e.get("country") not in ("USD", "All"):
                continue
            try:
                t = parsedate_iso(e["date"])
            except Exception:
                continue
            ev.append({"t": t, "title": e.get("title", "?"), "country": e.get("country")})
        self.events = sorted(ev, key=lambda x: x["t"])

    def evaluate(self):
        hub, cfg = self.hub, self.hub.cfg
        now = time.time()
        block, nxt = None, None
        for e in self.events:
            if e["t"] - cfg.news_before_min * 60 <= now <= e["t"] + cfg.news_after_min * 60:
                block = f"blackout: {e['title']} ({time.strftime('%H:%M', time.gmtime(e['t']))} UTC)"
            if e["t"] > now and nxt is None:
                nxt = e
        hub.ctx["news"].update(block=block, next=nxt)
        self.summary = (f"next: {nxt['title']} in {(nxt['t'] - now) / 3600:.1f}h" if nxt
                        else "no high-impact USD events left this week")

    async def run(self):
        last_cal = 0
        while True:
            now = time.time()
            try:
                if now - last_cal > 3600:
                    await self.fetch_calendar()
                    last_cal = now
                    if not getattr(self, "_announced", False):
                        self._announced = True
                        self.hub.say("news", f"Calendar loaded: {len(self.events)} high-impact USD events this week")
            except Exception as e:
                self.hub.say("news", f"source error: {type(e).__name__}: {e}", "warn")
                if not self.events and not self.cache.exists():
                    # Fail safe: without a calendar we cannot know about events.
                    self.hub.ctx["news"]["block"] = "economic calendar unavailable"
                    self.summary = "calendar unavailable — entries blocked"
                    await asyncio.sleep(60)
                    continue
            self.evaluate()
            await asyncio.sleep(5)


def parsedate_iso(s):
    import datetime as dt
    return dt.datetime.fromisoformat(s).timestamp()
