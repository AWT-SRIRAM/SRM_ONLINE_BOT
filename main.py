"""Entrypoint for SRM Online Subtitle Bot (24/7 Cloud Edition)."""

import asyncio
import signal
from srm_bot.bot import run_bot
from srm_bot.config import API_HASH, API_ID, BOT_TOKEN
from srm_bot.web_server import start_web_server


async def main() -> None:
    runner = await start_web_server()

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    tasks = [asyncio.create_task(stop_event.wait(), name="stop")]

    if API_ID and API_HASH and BOT_TOKEN:
        bot_task = asyncio.create_task(run_bot(), name="telegram_bot")
        tasks.append(bot_task)
    else:
        print(
            "⚠️ Telegram credentials (API_ID, API_HASH, BOT_TOKEN) are not set. "
            "Running in Web Studio mode only."
        )

    try:
        done, pending = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in done:
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    print(f"❌ Task '{task.get_name()}' stopped with error: {exc}")

        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
