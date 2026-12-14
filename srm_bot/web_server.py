"""Lightweight aiohttp healthcheck web server for 24/7 free cloud hosting."""

import time
from aiohttp import web
from .config import ASR_BACKEND, PORT, TRANSLATE_BACKEND

_start_time = time.time()


async def handle_health(request: web.Request) -> web.Response:
    uptime_sec = int(time.time() - _start_time)
    return web.json_response(
        {
            "status": "ok",
            "service": "srm-online-subtitle-bot",
            "uptime_seconds": uptime_sec,
            "asr_backend": ASR_BACKEND,
            "translate_backend": TRANSLATE_BACKEND,
        }
    )


async def start_web_server() -> web.AppRunner:
    """Start non-blocking aiohttp server on 0.0.0.0:$PORT."""
    app = web.Application()
    app.router.add_get("/", handle_health)
    app.router.add_get("/health", handle_health)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    print(f"🌐 Healthcheck server listening on http://0.0.0.0:{PORT}/health")
    return runner
