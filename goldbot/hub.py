"""Shared state every agent reads and writes. Single event loop, so no locking needed."""
import asyncio
import json
import time
from collections import deque

from .config import DATA
from .market import Candles

AGENTS = ["feed", "strategist", "analyst", "risk", "sizer", "executor"]
TITLES = {"feed": "Data Feed", "strategist": "Pattern Lab", "analyst": "Scalper",
          "risk": "Risk Manager", "sizer": "Sizer", "executor": "Executor"}


def utc_day(ts=None):
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


class Hub:
    def __init__(self, cfg):
        self.cfg = cfg
        self.started = time.time()
        self.candles = {1: Candles(1), 5: Candles(5), 15: Candles(15)}
        self.bid = self.ask = 0.0
        self.tick_local = 0.0          # local clock time of the last tick
        self.ticks = 0
        self.fx = 0.0                  # instrument currency per 1 unit of account currency
        self.spec = {"min_size": 0.01, "size_step": 0.01, "margin": 0.05, "min_stop": 0.05,
                     "status": "UNKNOWN", "currency": "USD"}
        self.account = {"currency": "", "balance": 0.0, "equity": 0.0, "available": 0.0}
        self.agents = {a: {"title": TITLES[a], "status": "idle", "headline": "starting…",
                           "detail": "", "ts": time.time()} for a in AGENTS}
        self.log = deque(maxlen=400)
        self.ctx = {"news": {"block": None, "next": None}}   # economic-calendar blackout
        self.strategies = []
        self.lab = {"state": "waiting", "runs": 0}
        self.position = None
        self.trades = self._load_trades()
        self.decisions = deque(maxlen=40)
        self.paused = False
        self.halt = None               # {"reason": str, "day": "YYYY-MM-DD"} blocks entries for the day
        self.day_peak = {"day": utc_day(), "peak": 0.0}
        self.bar_handlers = []
        self.ready = False             # history loaded and feed warm

    # ---- messaging
    def say(self, agent, msg, level="info"):
        self.log.append({"t": time.time(), "a": agent, "m": msg, "l": level})
        print(f"{time.strftime('%H:%M:%S')} [{agent:10s}] {msg}", flush=True)

    def status(self, agent, status, headline, detail=""):
        a = self.agents[agent]
        a.update(status=status, headline=headline, detail=detail, ts=time.time())

    def emit_bar(self, tf):
        for h in self.bar_handlers:
            asyncio.get_running_loop().create_task(h(tf))

    # ---- quotes
    @property
    def mid(self):
        return (self.bid + self.ask) / 2

    @property
    def spread(self):
        return self.ask - self.bid

    def feed_age(self):
        return time.time() - self.tick_local if self.tick_local else 1e9

    def to_account(self, amount_instr_ccy):
        return amount_instr_ccy / self.fx if self.fx else 0.0

    # ---- trades / day accounting
    def _load_trades(self):
        f = DATA / f"trades_{self.cfg.mode}.jsonl"
        out = []
        if f.exists():
            for line in f.read_text().splitlines()[-500:]:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def record_trade(self, tr):
        self.trades.append(tr)
        with open(DATA / f"trades_{self.cfg.mode}.jsonl", "a") as f:
            f.write(json.dumps(tr) + "\n")

    def today_trades(self):
        d = utc_day()
        return [t for t in self.trades if utc_day(t["closed"]) == d]

    def day_stats(self):
        tt = self.today_trades()
        realized = sum(t["pnl"] for t in tt)
        upl = self.position["upl"] if self.position else 0.0
        pnl = realized + upl
        equity = self.account["equity"]
        start = equity - pnl
        consec = 0
        for t in reversed(tt):
            if t["pnl"] < 0:
                consec += 1
            else:
                break
        if self.day_peak["day"] != utc_day():
            self.day_peak = {"day": utc_day(), "peak": 0.0}
        self.day_peak["peak"] = max(self.day_peak["peak"], pnl)
        return {"pnl": pnl, "realized": realized, "upl": upl, "start": start,
                "pct": pnl / start if start > 0 else 0.0,
                "n": len(tt), "wins": sum(t["pnl"] > 0 for t in tt),
                "losses": sum(t["pnl"] < 0 for t in tt), "consec_losses": consec,
                "last_close": tt[-1]["closed"] if tt else 0,
                "peak": self.day_peak["peak"],
                "sum_r": sum(t.get("r", 0) for t in tt)}

    def is_halted(self):
        if self.halt and self.halt["day"] != utc_day():
            self.say("risk", f"New UTC day — halt lifted ({self.halt['reason']})")
            self.halt = None
        return self.halt

    def set_halt(self, reason):
        if not self.halt:
            self.halt = {"reason": reason, "day": utc_day()}
            self.say("risk", f"TRADING HALTED for today: {reason}", "warn")
