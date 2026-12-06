"""Strategy lab: evolves strategies on real history and validates them out-of-sample.

Runs in a separate process so the trading loop never stalls.

Protocol (per timeframe dataset, split by time):
    train 60%  -> evolution fitness (t-statistic of R multiples)
    valid 20%  -> gate 1, never seen by evolution
    test  20%  -> gate 2, the most recent data
A strategy is approved only if, after costs, it is profitable on BOTH unseen
segments, its combined unseen-data t-statistic clears a threshold chosen so that
the chance of ANY of the finalists passing by luck is about 5% (Bonferroni over
the finalists), and slightly perturbed copies of it are profitable too.
If nothing passes, the bot stands down and does not trade.
"""
import random
import time
import zlib

import numpy as np

from .strategies import COMMON, DS, FAMILIES, describe, signals, simulate, stats

MIN_TRAIN, MIN_SEG = 40, 10
FINALISTS = 40          # diverse train winners that get to see unseen data
PER_CLUSTER = 3         # max finalists per idea cluster (family, timeframe, direction)
MIN_OOS_T = 3.0         # unseen-data t-stat: p~0.0013 one-sided, x40 finalists ~ 5% family-wise
PROBATION_T = 2.0       # weaker candidates: forward-tested in PAPER mode only, never with real money
NEIGHBOURS = 12         # robustness: perturbed copies of a candidate ...
MIN_ROBUST = 0.6        # ... of which this share must also be profitable out-of-sample


def _rand_gene(spec, rng):
    kind = spec[0]
    if kind == "int":
        return rng.randint(spec[1], spec[2])
    if kind == "float":
        return round(rng.uniform(spec[1], spec[2]), 2)
    return rng.choice(spec[1])


def random_genome(rng, tfs):
    fam = rng.choice(list(FAMILIES))
    p = {"family": fam}
    for k, spec in {**COMMON, **FAMILIES[fam]}.items():
        p[k] = _rand_gene(spec, rng)
    p["tf"] = rng.choice(tfs)
    return _fix(p)


def mutate(p, rng, tfs, scale=0.2, numeric_only=False):
    q = dict(p)
    spec_all = {**COMMON, **FAMILIES[p["family"]]}
    keys = [k for k in spec_all if k != "tf" and not (numeric_only and spec_all[k][0] == "choice")]
    for k in rng.sample(keys, min(len(keys), rng.randint(1, 3))):
        spec = spec_all[k]
        if spec[0] == "choice":
            q[k] = rng.choice(spec[1])
        else:
            span = max((spec[2] - spec[1]) * scale, 1 if spec[0] == "int" else 0.05)
            v = q[k] + rng.uniform(-span, span)
            v = min(max(v, spec[1]), spec[2])
            q[k] = int(round(v)) if spec[0] == "int" else round(v, 2)
    return _fix(q)


def _fix(p):
    if p.get("tf") == 5:
        p["hold"] = min(p["hold"], 6)
    if "fast" in p and "slow" in p and p["fast"] >= p["slow"]:
        p["fast"] = max(2, p["slow"] // 3)
    return p


def _key(p):
    return tuple(sorted((k, v) for k, v in p.items() if k != "id"))


def evaluate(ds_map, p, max_spread, slippage):
    ds = ds_map[p["tf"]]
    sig = signals(ds, p)
    t, r = simulate(ds, sig, p, max_spread, slippage)
    t0, t1 = ds.t[0], ds.t[-1]
    a, b = t0 + 0.6 * (t1 - t0), t0 + 0.8 * (t1 - t0)
    days = (t1 - t0) / 86400
    res = {"train": stats(r[t < a]), "val": stats(r[(t >= a) & (t < b)]),
           "test": stats(r[t >= b]), "oos": stats(r[t >= a]),
           "per_day": round(len(r) / max(days, 1) * 7 / 5, 2),
           "times": t[t >= a]}
    return res


def run_lab(data, population, generations, max_active, max_spread, slippage, seed=None,
            min_oos_t=MIN_OOS_T, explore_slots=0):
    """data: {tf: candle ndarray}. Returns a dict with approved strategies and lab diagnostics."""
    started = time.time()
    rng = random.Random(seed)
    ds_map = {tf: DS(a) for tf, a in data.items() if len(a) > 3000}
    tfs = [tf for tf in sorted(ds_map) if tf in COMMON["tf"][1]]
    if not tfs:
        return {"active": [], "error": "not enough history", "evaluated": 0}

    seen, scored = set(), []

    def run(p):
        k = _key(p)
        if k in seen:
            return
        seen.add(k)
        res = evaluate(ds_map, p, max_spread, slippage)
        tr = res["train"]
        fit = tr["t"] if tr["n"] >= MIN_TRAIN else -9.0
        scored.append((fit, p, res))

    for _ in range(population):
        run(random_genome(rng, tfs))
    for _ in range(generations):
        scored.sort(key=lambda x: -x[0])
        parents = [p for f, p, _ in scored[:max(10, population // 12)] if f > 0]
        if not parents:
            break
        for _ in range(population // 2):
            run(mutate(rng.choice(parents), rng, tfs))

    scored.sort(key=lambda x: -x[0])
    finalists, per_cluster = [], {}
    for f, p, r in scored:
        if f <= 1.0 or len(finalists) >= FINALISTS:
            break
        ck = (p["family"], p["tf"], p.get("mode", 0))
        if per_cluster.get(ck, 0) >= PER_CLUSTER:
            continue   # siblings of the same idea must not dominate the finalists
        per_cluster[ck] = per_cluster.get(ck, 0) + 1
        finalists.append((f, p, r))

    # Do train winners, as a group, stay profitable on data evolution never saw?
    with_oos = [r for _, _, r in finalists if r["oos"]["n"] >= MIN_SEG]
    persistence = (sum(r["oos"]["exp"] > 0 for r in with_oos) / len(with_oos)) if with_oos else 0.0

    approved, rejected = [], {"val": 0, "test": 0, "oos_t": 0, "fragile": 0}
    board = []

    def note(p, res, verdict):
        board.append({"desc": describe(p), "family": p["family"], "tf": p["tf"], "verdict": verdict,
                      "train": [res["train"]["n"], round(res["train"]["exp"], 3), round(res["train"]["t"], 2)],
                      "val": [res["val"]["n"], round(res["val"]["exp"], 3)],
                      "test": [res["test"]["n"], round(res["test"]["exp"], 3)],
                      "oos_t": round(res["oos"]["t"], 2)})

    for fit, p, res in finalists:
        v, te, oos = res["val"], res["test"], res["oos"]
        if v["n"] < MIN_SEG or v["exp"] <= 0 or v["pf"] < 1.1:
            rejected["val"] += 1
            note(p, res, "failed validation")
            continue
        if te["n"] < MIN_SEG or te["exp"] <= 0:
            rejected["test"] += 1
            note(p, res, "failed test")
            continue
        if oos["t"] < min(min_oos_t, PROBATION_T):
            rejected["oos_t"] += 1
            note(p, res, "edge too weak")
            continue
        # A real edge is smooth in parameter space; a fluke disappears when nudged.
        near = [evaluate(ds_map, mutate(p, rng, tfs, 0.06, True), max_spread, slippage)["oos"]
                for _ in range(NEIGHBOURS)]
        robust = sum(1 for o in near if o["n"] >= MIN_SEG and o["exp"] > 0) / NEIGHBOURS
        if robust < MIN_ROBUST:
            rejected["fragile"] += 1
            note(p, res, "fragile")
            continue
        res["robust"] = robust
        res["tier"] = "approved" if oos["t"] >= min_oos_t else "probation"
        note(p, res, res["tier"])
        approved.append((oos["t"], p, res))
    approved.sort(key=lambda x: -x[0])

    active, used = [], []

    def take(p, res, tier):
        # skip near-duplicates: most unseen-data entries coincide with an already chosen strategy
        bucket = set((res["times"] // 2700).astype(int).tolist())
        if any(len(bucket & u) > 0.4 * max(1, min(len(bucket), len(u))) for u in used):
            return
        used.append(bucket)
        s = dict(p)
        s["id"] = f"{p['family'][:3].upper()}{p['tf']}-{zlib.crc32(repr(_key(p)).encode()) % 10000:04d}"
        s["desc"] = describe(p)
        s["per_day"] = res["per_day"]
        s["robust"] = round(res.get("robust", 0.0), 2)
        s["tier"] = tier
        for seg in ("train", "val", "test", "oos"):
            s[seg] = {k: round(v, 3) for k, v in res[seg].items()}
        s["created"] = int(time.time())
        active.append(s)

    for _, p, res in approved:
        if len(active) >= max_active:
            break
        take(p, res, res["tier"])

    # "explore": the best of the rest. Profitable after costs in all three segments, but NOT
    # statistically distinguishable from luck (picked from thousands by their unseen-data
    # result). Traded only if the operator sets TRADE_TIER=explore.
    if explore_slots:
        pool = [(r["oos"]["t"], p, r) for f, p, r in scored
                if f > 0 and r["train"]["exp"] > 0 and r["val"]["exp"] > 0 and r["test"]["exp"] > 0
                and r["val"]["n"] >= MIN_SEG and r["test"]["n"] >= MIN_SEG and r["per_day"] >= 1.0]
        pool.sort(key=lambda x: -x[0])
        n0 = len(active)
        # Spread the picks over the trading day so there are entries in every session:
        # half the slots go to all-day / London+NY strategies, the rest to single sessions.
        quota = {0: (explore_slots + 1) // 2, 1: (explore_slots + 1) // 2, 2: 2, 3: 2, 4: 2}
        for _, p, res in pool:
            if len(active) - n0 >= explore_slots:
                break
            ex = [a for a in active if a["tier"] == "explore"]
            if sum(a["sess"] == p["sess"] for a in ex) >= quota[p["sess"]]:
                continue
            if sum(a["family"] == p["family"] and a["tf"] == p["tf"] for a in ex) >= 2:
                continue
            take(p, res, "explore")

    return {
        "active": active,
        "evaluated": len(scored),
        "finalists": len(finalists),
        "approved": sum(1 for a in active if a["tier"] == "approved"),
        "probation": sum(1 for a in active if a["tier"] == "probation"),
        "explore": sum(1 for a in active if a["tier"] == "explore"),
        "rejected": rejected,
        "board": board,
        "persistence": round(persistence, 2),
        "stand_down": not any(a["tier"] == "approved" for a in active),
        "min_oos_t": min_oos_t,
        "bars": {tf: int(ds.n) for tf, ds in ds_map.items()},
        "span_days": {tf: round((ds.t[-1] - ds.t[0]) / 86400, 1) for tf, ds in ds_map.items()},
        "best_train_t": round(scored[0][0], 2) if scored else 0,
        "duration": round(time.time() - started, 1),
        "finished": int(time.time()),
    }
