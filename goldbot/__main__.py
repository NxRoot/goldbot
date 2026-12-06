"""Entry point:  python -m goldbot"""
import asyncio
import signal

from .agents import Analyst, Executor, Ext, Feed, NewsFilter, RiskManager, Sizer, Strategist
from .brokers import CapitalBroker, PaperBroker
from .capital import Capital, CapitalError
from .config import Cfg
from .hub import Hub


async def main():
    Cfg.validate()
    hub = Hub(Cfg)
    hub.say("feed", f"GOLDBOT starting in {Cfg.mode.upper()} mode on {Cfg.epic}")
    client = Capital(Cfg.key, Cfg.user, Cfg.password, demo=Cfg.mode == "demo")
    while True:
        try:
            await (client.start() if client.http is None else client.login())
            break
        except CapitalError as e:
            if e.status == 0:        # no network / DNS yet (e.g. just booted): keep trying
                hub.say("feed", f"Cannot reach Capital.com ({e}); retrying in 10s", "warn")
                await asyncio.sleep(10)
                continue
            hint = " (no demo account exists for this login — create one in the Capital.com app)" \
                if Cfg.mode == "demo" and "accountId" in str(e) else ""
            raise SystemExit(f"Capital.com login failed: {e}{hint}")
    ext = Ext()
    await ext.start()

    executor = Executor(hub)
    broker = PaperBroker(hub, executor.on_close) if Cfg.mode == "paper" \
        else CapitalBroker(hub, executor.on_close, client)
    executor.broker = broker
    risk = RiskManager(hub)
    risk.executor = executor
    sizer = Sizer(hub)
    feed = Feed(hub, client, broker)
    analyst = Analyst(hub, risk, sizer, executor)
    strategist = Strategist(hub)
    desk = {"feed": feed, "analyst": analyst, "executor": executor, "strategist": strategist, "risk": risk}

    from .server import Server
    await Server(hub, desk).start()
    hub.say("feed", f"Dashboard → http://{'<this-machine-ip>' if Cfg.host == '0.0.0.0' else Cfg.host}:{Cfg.port}")

    await feed.setup()
    await broker.start()
    news = NewsFilter(hub, ext)
    risk.news = news
    tasks = [asyncio.create_task(news.run())]
    await feed.load_history()
    tasks += [asyncio.create_task(t) for t in (feed.run(), executor.run(), risk.run(), strategist.run())]
    hub.ready = True
    analyst.update_regime()
    hub.say("feed", "All agents online")

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    watcher = asyncio.create_task(_watch(tasks, hub))
    await stop.wait()
    if Cfg.mode == "paper":
        await executor.flatten("shutdown")       # paper positions only exist in memory
        hub.say("feed", "Shutting down")
    else:
        hub.say("feed", "Shutting down (an open position keeps its broker-side stop and target)")
    watcher.cancel()
    for t in tasks:
        t.cancel()
    for tf in (1, 5):
        hub.candles[tf].save()
    strategist.pool.shutdown(wait=False, cancel_futures=True)
    await client.close()
    await ext.close()


async def _watch(tasks, hub):
    """If any agent task dies unexpectedly, say so loudly and stop new entries."""
    while True:
        await asyncio.sleep(2)
        for t in tasks:
            if t.done() and not t.cancelled() and t.exception() and not getattr(t, "_reported", False):
                t._reported = True
                hub.paused = True
                hub.say("risk", f"AGENT CRASHED: {t.exception()!r} — entries paused, restart the bot", "bad")


if __name__ == "__main__":
    asyncio.run(main())
