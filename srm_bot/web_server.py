"""Lightweight aiohttp web server: UI, conversion API, and 24/7 healthcheck."""

import os
import re
import time
import uuid
from aiohttp import web

from .asr_engine import transcribe_audio
from .config import (
    ASR_BACKEND,
    DOWNLOAD_DIR,
    MAX_CHARS_PER_LINE,
    PORT,
    TRANSLATE_BACKEND,
)
from .media_utils import extract_best_audio_track, extract_embedded_subtitle_smart
from .subtitle_utils import (
    apply_timing_rules,
    create_balanced_blocks,
    detect_subtitle_language,
    parse_ass,
    parse_srt,
    write_ass_file,
    write_srt_file,
)
from .translate_engine import translate_to_tamil

_start_time = time.time()
_INDEX_PATH = os.path.join(os.path.dirname(__file__), "static", "index.html")


async def handle_index(request: web.Request) -> web.Response:
    return web.FileResponse(_INDEX_PATH)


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


async def handle_convert(request: web.Request) -> web.Response:
    reader = await request.multipart()
    mode = "tamil"
    upload_name = "media.mp4"
    job_id = uuid.uuid4().hex[:10]
    in_path = audio_path = extracted_srt = out_path = None

    try:
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "mode":
                val = (await part.text()).strip().lower()
                if val in {"tamil", "ass"}:
                    mode = val
            elif part.name == "file":
                raw_name = os.path.basename(part.filename or "media.mp4")
                upload_name = raw_name
                clean_name = re.sub(r"[^\w\.-]", "_", raw_name)
                in_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_{clean_name}")
                with open(in_path, "wb") as f:
                    while True:
                        chunk = await part.read_chunk(65536)
                        if not chunk:
                            break
                        f.write(chunk)

        if not in_path or not os.path.exists(in_path):
            return web.json_response({"error": "No file uploaded."}, status=400)

        ext = upload_name.rsplit(".", 1)[-1].lower() if "." in upload_name else "mp4"
        blocks: list[tuple[float, float, str]] = []
        detected_lang = "en"

        if ext in {"srt", "ass"}:
            blocks = parse_srt(in_path) if ext == "srt" else parse_ass(in_path)
            sample = " ".join(b[2] for b in blocks[:20])
            detected_lang = detect_subtitle_language(sample)
        else:
            if mode == "tamil" and ext in {"mp4", "mkv", "avi", "mov", "webm"}:
                extracted_srt = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_ext.srt")
                if await extract_embedded_subtitle_smart(in_path, extracted_srt):
                    blocks = parse_srt(extracted_srt)
                    detected_lang = "en"

            if not blocks:
                use_mp3 = ASR_BACKEND in {"groq", "deepgram"}
                audio_ext = "mp3" if use_mp3 else "wav"
                audio_path = os.path.join(
                    DOWNLOAD_DIR, f"web_{job_id}_audio.{audio_ext}"
                )
                await extract_best_audio_track(
                    in_path,
                    audio_path,
                    prefer_english=(mode == "ass"),
                    as_mp3=use_mp3,
                )
                segments, detected_lang = await transcribe_audio(
                    audio_path,
                    language="en" if mode == "ass" else None,
                )
                raw_blocks = create_balanced_blocks(
                    segments, max_chars_per_line=MAX_CHARS_PER_LINE
                )
                blocks = apply_timing_rules(raw_blocks)

        if not blocks:
            return web.json_response(
                {"error": "No speech or subtitle text detected."}, status=422
            )

        base = os.path.splitext(upload_name)[0]
        if mode == "ass":
            out_name = f"{base}.ass"
            out_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}.ass")
            write_ass_file(blocks, out_path)
        else:
            texts = [t for _, _, t in blocks]
            translated = await translate_to_tamil(texts, detected_lang)
            tamil_blocks = [(s, e, tr) for (s, e, _), tr in zip(blocks, translated)]
            out_name = f"{base}_Tamil.srt"
            out_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_Tamil.srt")
            write_srt_file(tamil_blocks, out_path, watermark=True)

        with open(out_path, "rb") as f:
            data = f.read()

        safe_out_name = re.sub(r'["\r\n]', "_", out_name)
        return web.Response(
            body=data,
            headers={
                "Content-Disposition": f'attachment; filename="{safe_out_name}"',
                "Content-Type": "application/octet-stream",
            },
        )
    except Exception as e:
        return web.json_response({"error": str(e)[:300]}, status=500)
    finally:
        for p in (in_path, audio_path, extracted_srt, out_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


async def start_web_server() -> web.AppRunner:
    """Start non-blocking aiohttp server on 0.0.0.0:$PORT (max upload 200 MB)."""
    app = web.Application(client_max_size=200 * 1024 * 1024)
    app.router.add_get("/", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_post("/api/convert", handle_convert)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    print(f"🌐 Web UI & Healthcheck listening on http://0.0.0.0:{PORT}")
    return runner
