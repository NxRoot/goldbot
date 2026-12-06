"""Order execution back-ends.

PaperBroker   real Capital.com quotes, simulated fills (bid/ask, stop slippage). No orders sent.
CapitalBroker real orders on the Capital.com account (demo or live).

Both keep hub.position / hub.account up to date and call on_close(trade_dict) when a position ends.
A position is a dict:
  {id, dir(+1/-1), size, entry, sl, tp, opened, deadline, strategy, risk, upl, meta}
"""
import asyncio
import json
import time

from .capital import CapitalError
from .config import DATA


class BrokerError(Exception):
    pass


class BaseBroker:
    def __init__(self, hub, on_close):
        self.hub = hub
        self.on_close = on_close

    def _upl(self, pos):
        px = self.hub.bid if pos["dir"] > 0 else self.hub.ask
        return self.hub.to_account(pos["dir"] * (px - pos["entry"]) * pos["size"])

    def _trade(self, pos, exit_px, pnl, reason):
        return {"id": pos["id"], "strategy": pos["strategy"], "dir": pos["dir"], "size": pos["size"],
                "entry": round(pos["entry"], 2), "exit": round(exit_px, 2),
                "sl": round(pos["sl"], 2), "tp": round(pos["tp"], 2),
                "opened": pos["opened"], "closed": time.time(), "pnl": round(pnl, 4),
                "r": round(pnl / pos["risk"], 3) if pos["risk"] > 0 else 0.0,
                "reason": reason, "mode": self.hub.cfg.mode, "tier": pos.get("tier", "")}


class PaperBroker(BaseBroker):
    name = "paper"

    def __init__(self, hub, on_close):
        super().__init__(hub, on_close)
        self.file = DATA / "paper_account.json"
        self.balance = hub.cfg.paper_equity
        if self.file.exists():
            try:
                self.balance = json.loads(self.file.read_text())["balance"]
            except Exception:
                pass
        self._n = int(time.time())

    async def start(self):
        self.refresh_account()

    def _save(self):
        self.file.write_text(json.dumps({"balance": self.balance}))

    def refresh_account(self):
        hub, pos = self.hub, self.hub.position
        upl = margin = 0.0
        if pos and hub.bid:
            pos["upl"] = upl = self._upl(pos)
            margin = hub.to_account(pos["size"] * pos["entry"] * hub.spec["margin"])
        eq = self.balance + upl
        hub.account.update(balance=self.balance, equity=eq, available=max(0.0, eq - margin))

    async def open(self, direction, size, sl_dist, tp_dist, info):
        hub = self.hub
        if hub.position:
            raise BrokerError("position already open")
        entry = hub.ask if direction > 0 else hub.bid
        self._n += 1
        hub.position = {"id": f"P{self._n}", "dir": direction, "size": size, "entry": entry,
                        "sl": entry - direction * sl_dist, "tp": entry + direction * tp_dist,
                        "opened": time.time(), "upl": 0.0, **info}
        self.refresh_account()
        return hub.position

    def on_tick(self):
        """Check stop / target against the side we would exit on."""
        hub, pos = self.hub, self.hub.position
        if not pos:
            return
        px = hub.bid if pos["dir"] > 0 else hub.ask
        if pos["dir"] * (px - pos["sl"]) <= 0:
            # stop: fill at the worse of stop level and market, plus assumed slippage
            lvl = min(pos["sl"], px) if pos["dir"] > 0 else max(pos["sl"], px)
            self._close(lvl - pos["dir"] * hub.cfg.stop_slippage, "stop")
        elif pos["dir"] * (px - pos["tp"]) >= 0:
            self._close(pos["tp"], "target")

    async def close(self, reason):
        if self.hub.position:
            pos = self.hub.position
            self._close(self.hub.bid if pos["dir"] > 0 else self.hub.ask, reason)

    def _close(self, exit_px, reason):
        hub, pos = self.hub, self.hub.position
        pnl = hub.to_account(pos["dir"] * (exit_px - pos["entry"]) * pos["size"])
        self.balance += pnl
        self._save()
        hub.position = None
        self.refresh_account()
        self.on_close(self._trade(pos, exit_px, pnl, reason))

    async def poll(self):
        self.refresh_account()


class CapitalBroker(BaseBroker):
    name = "capital"

    def __init__(self, hub, on_close, client):
        super().__init__(hub, on_close)
        self.c = client
        self.file = DATA / f"position_{hub.cfg.mode}.json"
        self._bal_before = None
        self._closing = None

    async def start(self):
        await self.refresh_account()
        positions = [p for p in await self.c.positions() if p["market"]["epic"] == self.hub.cfg.epic]
        saved = None
        if self.file.exists():
            try:
                saved = json.loads(self.file.read_text())
            except Exception:
                saved = None
        ours = [p for p in positions if saved and p["position"]["dealId"] == saved["id"]]
        foreign = [p for p in positions if not (saved and p["position"]["dealId"] == saved["id"])]
        if ours:
            self.hub.position = saved
            self._bal_before = saved.get("bal_before")
            self.hub.say("executor", f"Re-adopted open position {saved['id']} after restart")
        elif saved:
            self.file.unlink(missing_ok=True)
            self.hub.say("executor", "Position from previous run was closed while the bot was offline", "warn")
        if foreign:
            self.hub.set_halt(f"{len(foreign)} {self.hub.cfg.epic} position(s) on the account were not "
                              "opened by this bot — close them manually and restart")

    async def refresh_account(self):
        accs = await self.c.accounts()
        cur = self.c.session_info.get("currentAccountId")
        acc = next((a for a in accs if a["accountId"] == cur), None) or \
            next((a for a in accs if a.get("preferred")), accs[0])
        b = acc["balance"]
        self.hub.account.update(currency=acc["currency"], balance=b["balance"],
                                equity=b["balance"] + b["profitLoss"], available=b["available"])
        return b["balance"]

    async def open(self, direction, size, sl_dist, tp_dist, info):
        hub = self.hub
        if hub.position:
            raise BrokerError("position already open")
        self._bal_before = await self.refresh_account()
        try:
            ref = await self.c.open_position(hub.cfg.epic, "BUY" if direction > 0 else "SELL",
                                             size, round(sl_dist, 2), round(tp_dist, 2))
        except CapitalError as e:
            # A network failure here leaves the order state unknown: check before giving up.
            if e.status == 0:
                await asyncio.sleep(1.0)
                found = await self._find_new_position()
                if found:
                    return self._adopt(found, direction, size, sl_dist, tp_dist, info)
            raise BrokerError(f"order rejected: {e}")
        conf = {}
        for _ in range(8):
            try:
                conf = await self.c.confirm(ref)
                if conf.get("dealStatus"):
                    break
            except CapitalError:
                pass
            await asyncio.sleep(0.25)
        if conf.get("dealStatus") != "ACCEPTED":
            found = await self._find_new_position()
            if not found:
                raise BrokerError(f"order not accepted: {conf.get('rejectReason') or conf.get('dealStatus') or 'no confirmation'}")
            return self._adopt(found, direction, size, sl_dist, tp_dist, info)
        deals = conf.get("affectedDeals") or []
        deal_id = deals[0]["dealId"] if deals else conf.get("dealId")
        entry = float(conf.get("level") or (hub.ask if direction > 0 else hub.bid))
        return self._register(deal_id, direction, float(conf.get("size") or size), entry, sl_dist, tp_dist, info)

    async def _find_new_position(self):
        for p in await self.c.positions():
            if p["market"]["epic"] == self.hub.cfg.epic:
                return p
        return None

    def _adopt(self, p, direction, size, sl_dist, tp_dist, info):
        pos = p["position"]
        return self._register(pos["dealId"], direction, float(pos.get("size", size)),
                              float(pos["level"]), sl_dist, tp_dist, info)

    def _register(self, deal_id, direction, size, entry, sl_dist, tp_dist, info):
        self.hub.position = {"id": deal_id, "dir": direction, "size": size, "entry": entry,
                             "sl": entry - direction * sl_dist, "tp": entry + direction * tp_dist,
                             "opened": time.time(), "upl": 0.0, "bal_before": self._bal_before, **info}
        self.file.write_text(json.dumps(self.hub.position))
        return self.hub.position

    async def close(self, reason):
        pos = self.hub.position
        if not pos:
            return
        self._closing = reason
        try:
            await self.c.close_position(pos["id"])
        except CapitalError as e:
            if e.status != 404:   # 404: already closed by stop/target
                self._closing = None
                raise BrokerError(f"close failed: {e}")
        await asyncio.sleep(0.4)
        await self.poll()

    async def poll(self):
        """Sync with the broker; detect closes done by stop / target on the server."""
        hub, pos = self.hub, self.hub.position
        if not pos:
            if time.time() % 10 < 1.1:
                await self.refresh_account()
            return
        positions = await self.c.positions()
        live = next((p for p in positions if p["position"]["dealId"] == pos["id"]), None)
        if live:
            pos["upl"] = float(live["position"].get("upl") or self._upl(pos))
            eq = hub.account["balance"] + pos["upl"]
            hub.account.update(equity=eq)
            return
        # position is gone: closed by stop, target, or our own close request
        px = hub.bid if pos["dir"] > 0 else hub.ask
        await asyncio.sleep(0.5)
        bal = await self.refresh_account()
        if self._bal_before is not None and bal == self._bal_before:
            await asyncio.sleep(1.5)          # balance not booked yet: give the server a moment
            bal = await self.refresh_account()
        if self._bal_before is not None:
            pnl = bal - self._bal_before
        else:
            pnl = hub.to_account(pos["dir"] * (px - pos["entry"]) * pos["size"])
        if self._closing:
            reason, exit_px = self._closing, px
        elif abs(px - pos["sl"]) < abs(px - pos["tp"]):
            reason, exit_px = "stop", pos["sl"]
        else:
            reason, exit_px = "target", pos["tp"]
        self._closing = None
        hub.position = None
        self.file.unlink(missing_ok=True)
        self.on_close(self._trade(pos, exit_px, pnl, reason))

    def on_tick(self):
        pos = self.hub.position
        if pos and self.hub.bid:
            pos["upl_est"] = self._upl(pos)
