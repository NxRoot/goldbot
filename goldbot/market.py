"""Candle storage, history download (with on-disk cache) and live bar building."""
import time

import numpy as np

from .config import DATA

RES = {1: "MINUTE", 5: "MINUTE_5"}
COLS = ("t", "o", "h", "l", "c", "sp", "v")


class Candles:
    """Columnar candle store. o/h/l/c are mid prices, sp is the bid/ask spread."""

    def __init__(self, tf):
        self.tf = tf
        self.a = np.zeros((0, 7))

    def __len__(self):
        return len(self.a)

    def col(self, name):
        return self.a[:, COLS.index(name)]

    @property
    def last_t(self):
        return int(self.a[-1, 0]) if len(self.a) else 0

    def merge(self, rows):
        """Insert/overwrite rows by timestamp, keep sorted."""
        if len(rows) == 0:
            return
        new = np.asarray(rows, dtype=float).reshape(-1, 7)
        if len(self.a) and new[0, 0] > self.a[-1, 0]:
            self.a = np.vstack([self.a, new])  # fast path: pure append
            return
        allr = np.vstack([self.a, new])
        # keep the last occurrence of each timestamp (new data wins)
        order = np.argsort(allr[:, 0], kind="stable")
        allr = allr[order]
        keep = np.ones(len(allr), bool)
        keep[:-1] = allr[1:, 0] != allr[:-1, 0]
        self.a = allr[keep]

    def trim(self, max_age_s):
        if len(self.a):
            self.a = self.a[self.a[:, 0] >= time.time() - max_age_s]

    def save(self):
        np.save(DATA / f"candles_{self.tf}.npy", self.a)

    def load(self):
        f = DATA / f"candles_{self.tf}.npy"
        if f.exists():
            try:
                self.a = np.load(f)
            except Exception:
                self.a = np.zeros((0, 7))

    def tail(self, n):
        return self.a[-n:]


def resample(a, tf_from, tf_to):
    """Aggregate candle rows (tf_from minutes) into tf_to-minute rows."""
    if len(a) == 0:
        return np.zeros((0, 7))
    step = tf_to * 60
    bucket = (a[:, 0] // step).astype(np.int64)
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    ends = np.r_[starts[1:], len(a)] - 1
    out = np.empty((len(starts), 7))
    out[:, 0] = bucket[starts] * step
    out[:, 1] = a[starts, 1]
    out[:, 2] = np.maximum.reduceat(a[:, 2], starts)
    out[:, 3] = np.minimum.reduceat(a[:, 3], starts)
    out[:, 4] = a[ends, 4]
    out[:, 5] = a[ends, 5]
    out[:, 6] = np.add.reduceat(a[:, 6], starts)
    return out


async def download_history(client, epic, candles, days, progress=None):
    """Fill `candles` back to `days` ago, paging backwards 1000 bars at a time.

    Only the missing ranges are fetched: the gap between the cache and now,
    and anything older than the cache start.
    """
    res = RES[candles.tf]
    now = int(time.time())
    want_from = now - days * 86400
    n_req = 0

    async def page_back(to_t, stop_t):
        nonlocal n_req
        while to_t is None or to_t > stop_t:
            rows = await client.prices(epic, res, to=to_t, limit=1000)
            n_req += 1
            if not rows:
                break
            candles.merge([r for r in rows if r[0] >= stop_t])
            if progress:
                progress(candles.tf, len(candles), n_req)
            first = rows[0][0]
            if to_t is not None and first >= to_t:
                break
            to_t = first - 1

    if len(candles) == 0:
        await page_back(None, want_from)
    else:
        first_t, last_t = int(candles.a[0, 0]), candles.last_t
        await page_back(None, last_t - candles.tf * 60 * 3)   # newest gap (+ overlap)
        if first_t > want_from + 86400 * 3:                        # extend further back
            await page_back(first_t - 1, want_from)
    candles.trim((days + 2) * 86400)
    candles.save()
    return n_req


class BarBuilder:
    """Accumulates real-time quotes into the forming M1 bar (chart + fallback if the
    official candle cannot be fetched)."""

    def __init__(self):
        self.cur = None            # [minute, o, h, l, c, spread, n, complete]
        self.prev_minute = None

    def on_tick(self, bid, ask, ts):
        """Add a quote. Returns the finished bar (row, complete) when a new minute starts."""
        minute = int(ts // 60)
        mid = (bid + ask) / 2
        done = None
        if self.cur is not None and minute > self.cur[0]:
            c = self.cur
            done = ((c[0] * 60, c[1], c[2], c[3], c[4], c[5], c[6]), c[7])
            self.prev_minute = c[0]
            self.cur = None
        if self.cur is None:
            # complete = continuous with the previous bar, or we saw its first seconds
            complete = self.prev_minute == minute - 1 or (ts % 60) < 5
            self.cur = [minute, mid, mid, mid, mid, ask - bid, 1, complete]
            return done
        c = self.cur
        c[2] = max(c[2], mid)
        c[3] = min(c[3], mid)
        c[4] = mid
        c[5] = ask - bid
        c[6] += 1
        return done

    def partial(self):
        c = self.cur
        return None if c is None else (c[0] * 60, c[1], c[2], c[3], c[4], c[5], c[6])
