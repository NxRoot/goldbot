# Goldbot

Autonomous multi-agent trading desk for GOLD on <a href="https://capital.com">Capital.com</a>

<img src="https://i.postimg.cc/FsrKN4Wc/Captura-de-ecra-2026-12-05-a-s-02-18-17.png" ></img>

## How to Setup
Edit `.env` file credentials
```env
CAPITAL_USER=""
CAPITAL_PASS=""
CAPITAL_KEY=""
MODE="demo"
```

## How to use
Start bot then open http://127.0.0.1:8787
```console
./run.sh
```

## Modes (`MODE` in `.env`)

| Mode    | Quotes            | Orders                                   |
|---------|-------------------|------------------------------------------|
| `paper` | real Capital.com  | simulated locally (default)              |
| `demo`  | Capital.com demo  | real orders on a demo account            |
| `live`  | real Capital.com  | **real money** – also needs `LIVE_CONFIRM=I_ACCEPT_REAL_MONEY_RISK` |

## How it trades

A scalper built on simple candle patterns, read from finished M1 and M5 candles:

| Pattern  | What it looks for |
|----------|-------------------|
| impulse  | a large candle that closes at its extreme (one side dominated) – ride or fade |
| breakout | a strong candle closing through resistance / support (N-bar high / low) |
| engulf   | a candle that swallows the previous opposite candle |
| pinbar   | a long rejection wick at a local extreme |
| run      | several same-colour candles in a row – ride or fade |
| inside   | break out of an inside bar |

Every trade has a broker-side stop and target, a hard time limit (M1: up to 20 min,
M5: up to 30 min) and optionally a **surf exit**: stay in while candles keep our colour,
leave at the close of the first candle against us. A **volatility gate** only allows
entries when ATR is a multiple of the spread.

## Agents

| Agent        | Job |
|--------------|-----|
| Data Feed    | real-time REST quotes (4/s) → M1/M5 candles (Capital.com's WebSocket stream measured 6–8 s late, so it is not used) |
| Pattern Lab  | tests ~16k pattern variants on 120 days of M1 / 300 days of M5 real candles, arms the best |
| Scalper      | on each candle close: surf exit for the open trade, pattern entry for a new one |
| Risk Manager | daily loss stop, profit lock, cooldown, spread limit, news blackout (ForexFactory calendar), kill switch |
| Sizer        | compounding size: a fixed % of current equity, stepped up on wins and cut on losses |
| Executor     | opens with stop + target, time exit, reconciliation with the broker |

Pipeline: Pattern → Risk → Size → Execute.

## Evidence tiers

History is split by time (60% train, 20% validation, 20% test); costs are the real
spread plus stop slippage. `TRADE_TIER` sets the lowest tier the bot may trade:

- `approved` – profitable on both unseen segments with t ≥ 3 and robust to parameter nudges. Default for `MODE=live`.
- `probation` – same checks, t ≥ 2.
- `explore` – profitable in all three segments but not distinguishable from luck. Default for paper/demo.

Measured on this data: an average candle pattern loses about the spread per trade
(−0.07R with wide stops to −0.19R with tight ones). The armed set is the best of thousands,
so its displayed "tested edge" is optimistic.

Around scheduled US data releases (08:30 and 10:00 New York) there are no entries and
open trades are closed, in the backtest and live alike.

## Settings (`.env`, all optional)

```env
PAPER_EQUITY=100
TRADE_TIER=explore
EXPLORE_SLOTS=8

RISK_PER_TRADE=0.015
WIN_STEP=1.25
WIN_CAP=1.5
LOSS_STEP=0.6
LOSS_FLOOR=0.3

MAX_DAILY_LOSS=0.06
PROFIT_LOCK_AT=0.03
PROFIT_GIVEBACK=0.4

MAX_TRADES_DAY=60
MAX_CONSEC_LOSSES=3
COOLDOWN_MIN=10
MAX_SPREAD=0.9

LAB_INTERVAL_MIN=180
LAB_POPULATION=6000
HIST_DAYS_M1=120
HIST_DAYS_M5=300
```


Trade log: `data/trades_<mode>.jsonl`. 

Paper balance: `data/paper_account.json` (delete to reset).
