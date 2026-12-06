"""Local dashboard server: static page + WebSocket state stream + operator commands."""
import asyncio
import json
import time

from aiohttp import WSMsgType, web

from .config import WEB
from .agents import tradable
from .hub import AGENTS


class Server:
    def __init__(self, hub, desk):
        self.hub, self.desk = hub, desk
        self.app = web.Application()
        self.app.add_routes([web.get("/", self.index), web.get("/ws", self.ws),
                             web.post("/api/cmd", self.cmd)])

    async def start(self):
        runner = web.AppRunner(self.app, access_log=None)
        await runner.setup()
        # Bound to localhost only: this page can pause, flatten and start the bot.
        await web.TCPSite(runner, "127.0.0.1", self.hub.cfg.port).start()

    async def index(self, _):
        return web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})

    def snapshot(self, tf):
        hub, cfg = self.hub, self.hub.cfg
        c = hub.candles[tf]
        rows = c.tail(240)[:, :5].round(2).tolist()
        part = self.desk["feed"].bb.partial()
        if part and tf == 1:
            rows.append([round(x, 2) for x in part[:5]])
        elif part and rows:
            # fold ticks since the last closed bar into a forming bar for display
            step = tf * 60
            start = (part[0] // step) * step
            m1 = hub.candles[1].a
            seg = m1[m1[:, 0] >= start]
            hi = max([part[2]] + seg[:, 2].tolist())
            lo = min([part[3]] + seg[:, 3].tolist())
            op = seg[0, 1] if len(seg) else part[1]
            if start > rows[-1][0]:
                rows.append([start, round(op, 2), round(hi, 2), round(lo, 2), round(part[4], 2)])
        d = hub.day_stats()
        pos = dict(hub.position) if hub.position else None
        closed = hub.trades[-200:]
        eq, acc = [], 0.0
        for t in closed:
            acc += t["pnl"]
            eq.append([t["closed"], round(acc, 4)])
        return {
            "now": time.time(), "mode": cfg.mode, "epic": cfg.epic, "uptime": time.time() - hub.started,
            "ready": hub.ready, "paused": hub.paused, "halt": hub.halt,
            "quote": {"bid": hub.bid, "ask": hub.ask, "spread": round(hub.spread, 2), "age": hub.feed_age(),
                      "status": hub.spec["status"]},
            "fx": hub.fx, "spec": hub.spec, "account": hub.account, "day": d,
            "limits": {"risk": cfg.risk_per_trade, "max_loss": cfg.max_daily_loss, "lock_at": cfg.profit_lock_at,
                       "max_trades": cfg.max_trades_day, "max_spread": cfg.max_spread},
            "agents": [{"id": a, **hub.agents[a]} for a in AGENTS],
            "sizing": {"streak": self.desk["analyst"].streak(), "win_cap": cfg.win_cap,
                       "loss_floor": cfg.loss_floor, "regime": self.desk["analyst"].regime},
            "news": {"block": hub.ctx["news"].get("block"), "next": hub.ctx["news"].get("next")},
            "strategies": [{**x, "tradable": tradable(x, cfg)} for x in hub.strategies],
            "lab": {k: v for k, v in hub.lab.items() if k != "board"} | {"board": hub.lab.get("board", [])[:6]},
            "trade_tier": cfg.trade_tier,
            "position": pos, "trades": closed[-40:], "equity": eq,
            "decisions": list(hub.decisions)[-12:], "log": list(hub.log)[-120:],
            "tf": tf, "candles": rows,
        }

    async def ws(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        state = {"tf": 5}

        async def reader():
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        tf = int(json.loads(msg.data).get("tf", 5))
                        if tf in (1, 5, 15):
                            state["tf"] = tf
                            await ws.send_str(json.dumps(self.snapshot(tf)))
                    except (ValueError, ConnectionError):
                        pass
        task = asyncio.create_task(reader())
        try:
            while not ws.closed:
                await ws.send_str(json.dumps(self.snapshot(state["tf"])))
                await asyncio.sleep(0.5)
        except (ConnectionError, asyncio.CancelledError, RuntimeError):
            pass
        finally:
            task.cancel()
        return ws

    async def cmd(self, request):
        hub, desk = self.hub, self.desk
        # Reject cross-site requests: only the dashboard itself may send commands.
        origin = request.headers.get("Origin", "")
        if origin and origin not in (f"http://127.0.0.1:{hub.cfg.port}", f"http://localhost:{hub.cfg.port}"):
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        try:
            c = (await request.json()).get("cmd")
        except ValueError:
            return web.json_response({"ok": False}, status=400)
        if c == "pause":
            hub.paused = True
            hub.say("risk", "Operator paused new entries", "warn")
        elif c == "resume":
            hub.paused = False
            hub.say("risk", "Operator resumed trading")
        elif c == "flatten":
            await desk["executor"].flatten("operator")
        elif c == "kill":
            hub.paused = True
            hub.say("risk", "KILL SWITCH: closing position and pausing", "bad")
            await desk["executor"].flatten("kill switch")
        elif c == "evolve":
            if hub.lab.get("state") != "running":
                desk["strategist"].force.set()
        elif c == "test_trade" and hub.cfg.mode == "paper":
            # Paper-only pipeline check: pushes a synthetic proposal through every agent.
            a = desk["analyst"]
            atr = a.regime.get("atr1") or 2.0
            last = hub.candles[1].a[-1]
            d = 1 if last[4] >= last[1] else -1          # follow the last candle
            sl = round(max(2 * atr, 3 * hub.spread), 2)
            s = {"id": "TEST", "family": "test", "tier": "explore", "tf": 1, "hold": 3, "surf": 1,
                 "oos": {"t": 0, "exp": 0}}
            await a.propose({"strategy": s, "dir": d, "atr": atr, "sl_dist": sl, "tp_dist": sl})
        else:
            return web.json_response({"ok": False, "error": "unknown command"}, status=400)
        return web.json_response({"ok": True})
