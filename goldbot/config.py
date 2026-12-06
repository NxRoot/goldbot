"""Configuration. Everything is read from the environment / .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
WEB = ROOT / "web"

LIVE_CONFIRM_PHRASE = "I_ACCEPT_REAL_MONEY_RISK"


def _load_env():
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()


def _f(name, default):
    return float(os.environ.get(name, default))


def _i(name, default):
    return int(float(os.environ.get(name, default)))


class Cfg:
    # --- credentials
    key = os.environ.get("CAPITAL_KEY", "")
    user = os.environ.get("CAPITAL_USER", "")
    password = os.environ.get("CAPITAL_PASS", "")

    # --- mode: paper (real quotes, simulated fills) | demo | live
    mode = os.environ.get("MODE", "paper").lower()
    live_confirm = os.environ.get("LIVE_CONFIRM", "")
    epic = os.environ.get("EPIC", "GOLD")
    port = _i("PORT", 8787)
    host = os.environ.get("HOST", "127.0.0.1")     # 0.0.0.0 exposes the dashboard to your network

    # --- money / risk (fractions of equity)
    paper_equity = _f("PAPER_EQUITY", 100)          # starting paper balance, account currency
    # Sizing compounds: every trade risks a fixed FRACTION of current equity, so size grows
    # exponentially as the account grows and shrinks as it falls. On top of that, size steps
    # up on a winning streak and is cut on a losing streak (never increased after a loss).
    risk_per_trade = _f("RISK_PER_TRADE", 0.015)    # equity fraction risked at the stop
    win_step = _f("WIN_STEP", 1.25)                 # size x per consecutive win today ...
    win_cap = _f("WIN_CAP", 1.5)                    # ... capped here
    loss_step = _f("LOSS_STEP", 0.6)                # size x per consecutive loss today ...
    loss_floor = _f("LOSS_FLOOR", 0.3)              # ... floored here
    max_daily_loss = _f("MAX_DAILY_LOSS", 0.06)     # hard stop for the UTC day
    profit_lock_at = _f("PROFIT_LOCK_AT", 0.03)     # once day P&L exceeds this ...
    profit_giveback = _f("PROFIT_GIVEBACK", 0.4)    # ... stop if this share of peak is given back
    max_trades_day = _i("MAX_TRADES_DAY", 60)
    max_consec_losses = _i("MAX_CONSEC_LOSSES", 3)
    cooldown_min = _i("COOLDOWN_MIN", 10)
    max_spread = _f("MAX_SPREAD", 0.9)              # USD; normal GOLD spread is ~0.50
    max_margin_use = _f("MAX_MARGIN_USE", 0.8)      # share of available funds usable as margin
    stop_slippage = _f("STOP_SLIPPAGE", 0.05)       # USD assumed slippage on stop fills

    # --- news
    news_before_min = _i("NEWS_BEFORE_MIN", 10)
    news_after_min = _i("NEWS_AFTER_MIN", 15)

    # --- strategy lab
    hist_days_m1 = _i("HIST_DAYS_M1", 120)
    hist_days_m5 = _i("HIST_DAYS_M5", 300)
    lab_interval_min = _i("LAB_INTERVAL_MIN", 180)
    lab_population = _i("LAB_POPULATION", 6000)
    lab_generations = _i("LAB_GENERATIONS", 4)
    max_active = _i("MAX_ACTIVE_STRATEGIES", 4)
    explore_slots = _i("EXPLORE_SLOTS", 8)
    # Lowest evidence tier the bot may trade: approved < probation < explore.
    # Real money defaults to approved only; paper/demo default to explore so the desk is active.
    trade_tier = os.environ.get("TRADE_TIER", "approved" if mode == "live" else "explore").lower()

    @classmethod
    def validate(cls):
        if not (cls.key and cls.user and cls.password):
            raise SystemExit("Missing CAPITAL_KEY / CAPITAL_USER / CAPITAL_PASS in .env")
        if cls.mode not in ("paper", "demo", "live"):
            raise SystemExit("MODE must be paper, demo or live")
        if cls.trade_tier not in ("approved", "probation", "explore"):
            raise SystemExit("TRADE_TIER must be approved, probation or explore")
        if cls.mode == "live" and cls.live_confirm != LIVE_CONFIRM_PHRASE:
            raise SystemExit(
                "MODE=live places REAL orders with REAL money.\n"
                f"To enable it set LIVE_CONFIRM={LIVE_CONFIRM_PHRASE} in .env")
