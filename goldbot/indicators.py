"""Numpy indicators. All outputs are aligned with the input (value at i uses data up to i)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _recursive(x, alpha):
    out = np.empty(len(x))
    if len(x) == 0:
        return out
    acc = x[0]
    k = 1.0 - alpha
    xl = x.tolist()
    res = [0.0] * len(xl)
    for i, v in enumerate(xl):
        acc = alpha * v + k * acc
        res[i] = acc
    out[:] = res
    return out


def ema(x, n):
    return _recursive(x, 2.0 / (n + 1))


def rma(x, n):  # Wilder smoothing
    return _recursive(x, 1.0 / n)


def shift(x, k=1):
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:-k]
    return out


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up = rma(np.maximum(d, 0), n)
    dn = rma(np.maximum(-d, 0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100 - 100 / (1 + up / dn)
    r[dn == 0] = 100
    r[:n] = np.nan
    return r


def true_range(h, l, c):
    pc = shift(c)
    pc[0] = c[0]
    return np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def atr(h, l, c, n):
    a = rma(true_range(h, l, c), n)
    a[:n] = np.nan
    return a


def adx(h, l, c, n):
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = rma(true_range(h, l, c), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100 * rma(pdm, n) / tr
        ndi = 100 * rma(ndm, n) / tr
        dx = 100 * np.abs(pdi - ndi) / (pdi + ndi)
    dx = np.nan_to_num(dx)
    out = rma(dx, n)
    out[:2 * n] = np.nan
    return out


def _roll(x, n, fn):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = fn(sliding_window_view(x, n), axis=1)
    return out


def rollmax(x, n):
    return _roll(x, n, np.max)


def rollmin(x, n):
    return _roll(x, n, np.min)


def rollmean(x, n):
    return _roll(x, n, np.mean)


def rollstd(x, n):
    return _roll(x, n, np.std)
