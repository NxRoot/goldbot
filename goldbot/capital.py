"""Capital.com REST client (async).

The WebSocket quote stream is deliberately not used: measured against REST it is
delivered 6-8 seconds late, while REST market snapshots are real-time.
"""
import asyncio
import json
import ssl
import time

import aiohttp
import certifi

LIVE_URL = "https://api-capital.backend-capital.com"
DEMO_URL = "https://demo-api-capital.backend-capital.com"
SSL_CTX = ssl.create_default_context(cafile=certifi.where())


class CapitalError(Exception):
    def __init__(self, status, body):
        self.status = status
        self.body = body
        try:
            self.code = json.loads(body).get("errorCode", "")
        except Exception:
            self.code = ""
        super().__init__(f"HTTP {status} {self.code or body[:200]}")


class Capital:
    def __init__(self, key, user, password, demo=False):
        self.key, self.user, self.password = key, user, password
        self.base = DEMO_URL if demo else LIVE_URL
        self.http = None
        self.cst = self.sec = None
        self.session_info = {}
        self._login_lock = asyncio.Lock()
        self._last_login = 0.0
        self._throttle_lock = asyncio.Lock()
        self._last_req = 0.0
        self.last_latency_ms = 0

    async def start(self):
        self.http = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=SSL_CTX),
            timeout=aiohttp.ClientTimeout(total=15))
        await self.login()

    async def close(self):
        if self.http:
            await self.http.close()

    async def login(self):
        async with self._login_lock:
            if time.time() - self._last_login < 3 and self.cst:
                return  # another coroutine just refreshed the session
            wait = 1.1 - (time.time() - self._last_login)
            if wait > 0:
                await asyncio.sleep(wait)  # POST /session is limited to 1/s
            self._last_login = time.time()
            try:
                async with self.http.post(
                        self.base + "/api/v1/session",
                        headers={"X-CAP-API-KEY": self.key},
                        json={"identifier": self.user, "password": self.password}) as r:
                    body = await r.text()
                    if r.status != 200:
                        raise CapitalError(r.status, body)
                    self.cst = r.headers["CST"]
                    self.sec = r.headers["X-SECURITY-TOKEN"]
                    self.session_info = json.loads(body)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                # DNS / network down: report it as a normal API error so callers retry
                raise CapitalError(0, f"network: {type(e).__name__} {e}")

    async def _throttle(self):
        async with self._throttle_lock:  # API limit: 10 req/s, 1 order / 0.1 s
            wait = 0.11 - (time.time() - self._last_req)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_req = time.time()

    async def req(self, method, path, params=None, body=None, _retry=2):
        await self._throttle()
        t0 = time.time()
        try:
            async with self.http.request(
                    method, self.base + path, params=params, json=body,
                    headers={"CST": self.cst or "", "X-SECURITY-TOKEN": self.sec or ""}) as r:
                txt = await r.text()
                status = r.status
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            # Only idempotent requests are retried: re-sending an order could double it.
            if _retry and method == "GET":
                await asyncio.sleep(0.5)
                return await self.req(method, path, params, body, _retry - 1)
            raise CapitalError(0, f"network: {type(e).__name__} {e}")
        self.last_latency_ms = int((time.time() - t0) * 1000)
        if status == 401 and _retry:
            await self.login()
            return await self.req(method, path, params, body, _retry - 1)
        if status == 429 and _retry:
            await asyncio.sleep(1.0)
            return await self.req(method, path, params, body, _retry - 1)
        if status >= 400:
            raise CapitalError(status, txt)
        return json.loads(txt) if txt else {}

    # ---- account / market
    async def accounts(self):
        return (await self.req("GET", "/api/v1/accounts"))["accounts"]

    async def market(self, epic):
        return await self.req("GET", f"/api/v1/markets/{epic}")

    async def sentiment(self, epic):
        return await self.req("GET", f"/api/v1/clientsentiment/{epic}")

    async def prices(self, epic, resolution, frm=None, to=None, limit=1000):
        """Candles as rows (t_epoch, o, h, l, c, spread, volume); o/h/l/c are mid prices."""
        params = {"resolution": resolution, "max": limit}
        if frm:
            params["from"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(frm))
        if to:
            params["to"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(to))
        try:
            data = await self.req("GET", f"/api/v1/prices/{epic}", params=params)
        except CapitalError as e:
            if e.status == 404 or "not-found" in e.code:  # empty range (closed market)
                return []
            raise
        rows = []
        for p in data.get("prices", []):
            try:
                t = _parse_utc(p["snapshotTimeUTC"])
                ob, oa = p["openPrice"]["bid"], p["openPrice"]["ask"]
                hb, ha = p["highPrice"]["bid"], p["highPrice"]["ask"]
                lb, la = p["lowPrice"]["bid"], p["lowPrice"]["ask"]
                cb, ca = p["closePrice"]["bid"], p["closePrice"]["ask"]
            except (KeyError, TypeError):
                continue
            if None in (ob, oa, hb, ha, lb, la, cb, ca):
                continue
            rows.append((t, (ob + oa) / 2, (hb + ha) / 2, (lb + la) / 2, (cb + ca) / 2,
                         ca - cb, p.get("lastTradedVolume") or 0))
        return rows

    # ---- dealing
    async def positions(self):
        return (await self.req("GET", "/api/v1/positions"))["positions"]

    async def open_position(self, epic, direction, size, stop_distance, profit_distance):
        r = await self.req("POST", "/api/v1/positions", body={
            "epic": epic, "direction": direction, "size": size,
            "guaranteedStop": False, "trailingStop": False,
            "stopDistance": stop_distance, "profitDistance": profit_distance})
        return r["dealReference"]

    async def confirm(self, deal_reference):
        return await self.req("GET", f"/api/v1/confirms/{deal_reference}")

    async def close_position(self, deal_id):
        return await self.req("DELETE", f"/api/v1/positions/{deal_id}")

    async def transactions(self, last_period=600):
        r = await self.req("GET", "/api/v1/history/transactions",
                           params={"lastPeriod": last_period, "type": "TRADE"})
        return r.get("transactions", [])


def _parse_utc(s):
    import calendar
    return calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S"))
