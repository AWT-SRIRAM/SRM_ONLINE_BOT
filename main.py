"""Entrypoint for SRM Online Subtitle Bot (24/7 Cloud Edition)."""

import asyncio
import signal
from srm_bot.bot import run_bot
from srm_bot.web_server import start_web_server


async def main() -> None:
    runner = await start_web_server()
    bot_task = asyncio.create_task(run_bot())

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows event loop fallback
            pass

    done, pending = await asyncio.wait(
        [bot_task, asyncio.create_task(stop_event.wait())],
        return_when=asyncio.FIRST_COMPLETED,
    )

    for task in pending:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
