"""Lightweight aiohttp web server: UI, live conversion jobs API, and 24/7 healthcheck."""

import asyncio
import os
import re
import time
import uuid
from typing import Any
from aiohttp import web

from .asr_engine import transcribe_audio
from .config import (
    ASR_BACKEND,
    DEFAULT_WATERMARK,
    DEEPGRAM_API_KEY,
    DOWNLOAD_DIR,
    GROQ_API_KEY,
    MAX_CHARS_PER_LINE,
    MAX_CPS,
    MAX_UPLOAD_MB,
    PORT,
    SUBTITLE_OFFSET,
    TRANSLATE_BACKEND,
)
from .media_utils import (
    extract_best_audio_track,
    extract_embedded_subtitle_smart,
    is_ffmpeg_available,
)
from .subtitle_utils import (
    apply_timing_rules,
    create_balanced_blocks,
    detect_subtitle_language,
    parse_srt_text,
    parse_subtitle_file,
    write_ass_file,
    write_srt_file,
    write_vtt_file,
)
from .translate_engine import translate_to_tamil

_start_time = time.time()
_INDEX_PATH = os.path.join(os.path.dirname(__file__), "static", "index.html")
_ALLOWED_EXTS = {
    "mp3", "wav", "m4a", "ogg", "flac", "aac",
    "mp4", "mkv", "avi", "mov", "webm",
    "srt", "ass", "ssa", "vtt",
}
_SUB_EXTS = {"srt", "ass", "ssa", "vtt"}
_VIDEO_EXTS = {"mp4", "mkv", "avi", "mov", "webm"}

_JOBS: dict[str, dict[str, Any]] = {}
_JOB_TTL_SECONDS = 1800

_SAMPLE_SRT = """1
00:00:06,200 --> 00:00:08,800
Welcome to SRM Subtitle Studio.

2
00:00:09,100 --> 00:00:12,400
This sample shows automatic line balancing and Tamil translation.

3
00:00:12,800 --> 00:00:16,200
Every timestamp is rounded precisely to prevent drift on long videos.

4
00:00:16,600 --> 00:00:19,800
You can edit any line, shift timings, or export to SRT, ASS, or VTT.
"""


def _cleanup_expired_jobs() -> None:
    now = time.time()
    expired = [
        jid
        for jid, job in _JOBS.items()
        if now - job.get("updated_at", now) > _JOB_TTL_SECONDS
    ]
    for jid in expired:
        job = _JOBS.pop(jid, None)
        if job:
            out_path = job.get("out_path")
            if out_path and os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass


def _sanitize_stem(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    cleaned = re.sub(r"[^\w\s.-]", "_", stem).strip(" ._")
    return (cleaned or "subtitle")[:80]


def _serialize_job(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": job["id"],
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "mode": job["mode"],
        "filename": job["filename"],
        "out_name": job.get("out_name", ""),
        "detected_lang": job.get("detected_lang", "en"),
        "source_method": job.get("source_method", ""),
        "cue_count": len(job.get("cues", [])),
        "cues": job.get("cues", []),
        "error": job.get("error"),
        "created_at": job["created_at"],
    }


async def _run_conversion_job(
    job_id: str,
    in_path: str,
    upload_name: str,
    mode: str,
    watermark: bool,
    offset_sec: float,
    max_cps: float,
    max_cpl: int,
) -> None:
    job = _JOBS[job_id]
    audio_path = extracted_srt = None
    try:
        ext = upload_name.rsplit(".", 1)[-1].lower() if "." in upload_name else "mp4"
        blocks: list[tuple[float, float, str]] = []
        detected_lang = "en"
        source_method = "transcribed"

        if ext in _SUB_EXTS:
            job["stage"] = f"Parsing {ext.upper()} subtitle..."
            job["progress"] = 25
            job["updated_at"] = time.time()
            blocks = parse_subtitle_file(in_path, ext)
            if blocks and abs(offset_sec) > 1e-6:
                blocks = [
                    (max(0.0, s + offset_sec), max(0.1, e + offset_sec), t)
                    for s, e, t in blocks
                ]
            sample = " ".join(b[2] for b in blocks[:25])
            detected_lang = detect_subtitle_language(sample)
            source_method = f"parsed {ext.upper()}"
        else:
            if mode == "tamil" and ext in _VIDEO_EXTS:
                job["stage"] = "Scanning embedded subtitle tracks..."
                job["progress"] = 18
                job["updated_at"] = time.time()
                extracted_srt = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_ext.srt")
                if await extract_embedded_subtitle_smart(in_path, extracted_srt):
                    blocks = parse_subtitle_file(extracted_srt, "srt")
                    sample = " ".join(b[2] for b in blocks[:25])
                    detected_lang = detect_subtitle_language(sample)
                    source_method = "embedded track"

            if not blocks:
                job["stage"] = "Extracting & enhancing audio track..."
                job["progress"] = 30
                job["updated_at"] = time.time()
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

                job["stage"] = "Transcribing speech..."
                job["progress"] = 52
                job["updated_at"] = time.time()
                segments, detected_lang = await transcribe_audio(
                    audio_path,
                    language="en" if mode == "ass" else None,
                )

                job["stage"] = "Balancing lines & applying timing rules..."
                job["progress"] = 70
                job["updated_at"] = time.time()
                raw_blocks = create_balanced_blocks(segments, max_chars_per_line=max_cpl)
                blocks = apply_timing_rules(
                    raw_blocks, offset=offset_sec, max_cps=max_cps
                )

        if not blocks:
            raise RuntimeError("No speech or subtitle text was detected in this file.")

        base = _sanitize_stem(upload_name)
        source_blocks = list(blocks)

        if mode == "ass":
            out_name = f"{base}.ass"
            out_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}.ass")
            write_ass_file(blocks, out_path)
            final_blocks = blocks
        elif mode == "srt":
            out_name = f"{base}.srt"
            out_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}.srt")
            write_srt_file(blocks, out_path, watermark=False)
            final_blocks = blocks
        else:
            job["stage"] = f"Translating to Tamil ({detected_lang.upper()} -> TA)..."
            job["progress"] = 75
            job["updated_at"] = time.time()
            texts = [t for _, _, t in blocks]

            async def _on_pct(pct: int) -> None:
                job["progress"] = 75 + int(pct * 0.22)
                job["updated_at"] = time.time()

            translated = await translate_to_tamil(
                texts, detected_lang, progress_cb=_on_pct
            )
            final_blocks = [
                (s, e, tr) for (s, e, _), tr in zip(blocks, translated)
            ]
            out_name = f"{base}_Tamil.srt"
            out_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_Tamil.srt")
            write_srt_file(final_blocks, out_path, watermark=watermark)

        job["cues"] = [
            {
                "index": idx + 1,
                "start": round(s, 3),
                "end": round(e, 3),
                "sourceText": src_t.replace("\\N", "\n"),
                "text": out_t.replace("\\N", "\n"),
            }
            for idx, ((s, e, out_t), (_, _, src_t)) in enumerate(
                zip(final_blocks, source_blocks)
            )
        ]
        job["out_name"] = out_name
        job["out_path"] = out_path
        job["detected_lang"] = detected_lang
        job["source_method"] = source_method
        job["stage"] = "Ready"
        job["progress"] = 100
        job["status"] = "completed"
        job["updated_at"] = time.time()
    except Exception as e:
        job["status"] = "failed"
        job["stage"] = "Failed"
        job["error"] = str(e)[:360]
        job["updated_at"] = time.time()
    finally:
        for p in (in_path, audio_path, extracted_srt):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


async def handle_index(request: web.Request) -> web.Response:
    return web.FileResponse(_INDEX_PATH)


async def handle_health(request: web.Request) -> web.Response:
    _cleanup_expired_jobs()
    uptime_sec = int(time.time() - _start_time)
    return web.json_response(
        {
            "status": "ok",
            "service": "srm-online-subtitle-bot",
            "uptime_seconds": uptime_sec,
            "asr_backend": ASR_BACKEND,
            "asr_configured": bool(GROQ_API_KEY or DEEPGRAM_API_KEY or ASR_BACKEND == "local"),
            "translate_backend": TRANSLATE_BACKEND,
            "ffmpeg_available": is_ffmpeg_available(),
            "max_upload_mb": MAX_UPLOAD_MB,
        }
    )


async def _parse_upload_request(request: web.Request) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    mode = "tamil"
    watermark = DEFAULT_WATERMARK
    offset_sec = SUBTITLE_OFFSET
    max_cps = MAX_CPS
    max_cpl = MAX_CHARS_PER_LINE
    upload_name = "pasted_subtitle.srt"
    in_path: str | None = None
    pasted_text: str | None = None

    content_type = request.content_type or ""
    if content_type.startswith("application/json"):
        body = await request.json()
        mode = str(body.get("mode", "tamil")).strip().lower()
        if mode not in {"tamil", "ass", "srt"}:
            mode = "tamil"
        watermark = bool(body.get("watermark", DEFAULT_WATERMARK))
        offset_sec = float(body.get("offsetSec", 0.0))
        max_cps = float(body.get("maxCps", MAX_CPS))
        max_cpl = int(body.get("maxCharsPerLine", MAX_CHARS_PER_LINE))
        upload_name = str(body.get("filename") or "pasted_subtitle.srt")
        pasted_text = str(body.get("text") or "")
        if not pasted_text.strip():
            raise web.HTTPBadRequest(text="No subtitle text provided.")
        ext = upload_name.rsplit(".", 1)[-1].lower() if "." in upload_name else "srt"
        if ext not in _SUB_EXTS:
            ext = "srt"
            upload_name = f"{_sanitize_stem(upload_name)}.srt"
        in_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_pasted.{ext}")
        with open(in_path, "w", encoding="utf-8") as f:
            f.write(pasted_text)
    else:
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "mode":
                val = (await part.text()).strip().lower()
                if val in {"tamil", "ass", "srt"}:
                    mode = val
            elif part.name == "watermark":
                watermark = (await part.text()).strip().lower() in {"1", "true", "yes", "on"}
            elif part.name == "offsetSec":
                try:
                    offset_sec = float((await part.text()).strip())
                except ValueError:
                    pass
            elif part.name == "maxCps":
                try:
                    max_cps = max(8.0, min(35.0, float((await part.text()).strip())))
                except ValueError:
                    pass
            elif part.name == "maxCharsPerLine":
                try:
                    max_cpl = max(20, min(60, int((await part.text()).strip())))
                except ValueError:
                    pass
            elif part.name == "file":
                raw_name = os.path.basename(part.filename or "media.mp4")
                upload_name = raw_name
                ext = raw_name.rsplit(".", 1)[-1].lower() if "." in raw_name else ""
                if ext not in _ALLOWED_EXTS:
                    raise web.HTTPBadRequest(
                        text=f"Unsupported file extension '.{ext or 'unknown'}'."
                    )
                clean_name = re.sub(r"[^\w.-]", "_", raw_name)[:90]
                in_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_{clean_name}")
                total_bytes = 0
                max_bytes = MAX_UPLOAD_MB * 1024 * 1024
                with open(in_path, "wb") as f:
                    while True:
                        chunk = await part.read_chunk(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise web.HTTPRequestEntityTooLarge(
                                max_size=max_bytes, actual_size=total_bytes
                            )
                        f.write(chunk)
                if total_bytes == 0:
                    raise web.HTTPBadRequest(text="Uploaded file is empty.")

    if not in_path or not os.path.exists(in_path):
        raise web.HTTPBadRequest(text="No file uploaded.")

    return {
        "job_id": job_id,
        "in_path": in_path,
        "upload_name": upload_name,
        "mode": mode,
        "watermark": watermark,
        "offset_sec": offset_sec,
        "max_cps": max_cps,
        "max_cpl": max_cpl,
    }


async def handle_create_job(request: web.Request) -> web.Response:
    _cleanup_expired_jobs()
    try:
        parsed = await _parse_upload_request(request)
    except web.HTTPException as exc:
        return web.json_response({"error": exc.text or exc.reason}, status=exc.status)
    except Exception as exc:
        return web.json_response({"error": str(exc)[:300]}, status=400)

    job_id = parsed["job_id"]
    now = time.time()
    _JOBS[job_id] = {
        "id": job_id,
        "status": "processing",
        "stage": "Queued...",
        "progress": 10,
        "mode": parsed["mode"],
        "filename": parsed["upload_name"],
        "out_name": "",
        "out_path": None,
        "detected_lang": "en",
        "source_method": "",
        "cues": [],
        "error": None,
        "created_at": now,
        "updated_at": now,
    }

    asyncio.create_task(
        _run_conversion_job(
            job_id=job_id,
            in_path=parsed["in_path"],
            upload_name=parsed["upload_name"],
            mode=parsed["mode"],
            watermark=parsed["watermark"],
            offset_sec=parsed["offset_sec"],
            max_cps=parsed["max_cps"],
            max_cpl=parsed["max_cpl"],
        )
    )
    return web.json_response(_serialize_job(_JOBS[job_id]), status=202)


async def handle_sample_job(request: web.Request) -> web.Response:
    _cleanup_expired_jobs()
    body = await request.json() if request.can_read_body else {}
    mode = str(body.get("mode", "tamil")).strip().lower()
    if mode not in {"tamil", "ass", "srt"}:
        mode = "tamil"

    job_id = uuid.uuid4().hex[:10]
    in_path = os.path.join(DOWNLOAD_DIR, f"web_{job_id}_sample.srt")
    with open(in_path, "w", encoding="utf-8") as f:
        f.write(_SAMPLE_SRT)

    now = time.time()
    _JOBS[job_id] = {
        "id": job_id,
        "status": "processing",
        "stage": "Loading sample...",
        "progress": 15,
        "mode": mode,
        "filename": "SRM_Demo_Clip.srt",
        "out_name": "",
        "out_path": None,
        "detected_lang": "en",
        "source_method": "sample",
        "cues": [],
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    await _run_conversion_job(
        job_id=job_id,
        in_path=in_path,
        upload_name="SRM_Demo_Clip.srt",
        mode=mode,
        watermark=True,
        offset_sec=0.0,
        max_cps=MAX_CPS,
        max_cpl=MAX_CHARS_PER_LINE,
    )
    return web.json_response(_serialize_job(_JOBS[job_id]))


async def handle_get_job(request: web.Request) -> web.Response:
    job = _JOBS.get(request.match_info["id"])
    if not job:
        return web.json_response({"error": "Job not found or expired."}, status=404)
    return web.json_response(_serialize_job(job))


async def handle_download_job(request: web.Request) -> web.Response:
    job = _JOBS.get(request.match_info["id"])
    if not job or job.get("status") != "completed":
        return web.json_response({"error": "Job output is not ready."}, status=404)
    out_path = job.get("out_path")
    if not out_path or not os.path.exists(out_path):
        return web.json_response({"error": "Output file expired."}, status=404)
    with open(out_path, "rb") as f:
        data = f.read()
    safe_out_name = re.sub(r'["\r\n]', "_", job.get("out_name", "subtitle.srt"))
    return web.Response(
        body=data,
        headers={
            "Content-Disposition": f'attachment; filename="{safe_out_name}"',
            "Content-Type": "application/octet-stream",
        },
    )


async def handle_export_cues(request: web.Request) -> web.Response:
    """Export edited subtitle cues directly to .srt, .ass, or .vtt."""
    try:
        body = await request.json()
        cues = body.get("cues") or []
        fmt = str(body.get("format", "srt")).strip().lower()
        watermark = bool(body.get("watermark", False))
        filename = _sanitize_stem(str(body.get("filename", "subtitle")))
        blocks = [
            (
                max(0.0, float(c["start"])),
                max(0.1, float(c["end"])),
                str(c.get("text", "")).replace("\n", "\\N"),
            )
            for c in cues
            if str(c.get("text", "")).strip()
        ]
        if not blocks:
            return web.json_response({"error": "No subtitle cues to export."}, status=400)

        tmp_id = uuid.uuid4().hex[:8]
        out_path = os.path.join(DOWNLOAD_DIR, f"export_{tmp_id}.{fmt}")
        try:
            if fmt == "ass":
                write_ass_file(blocks, out_path)
                out_name = f"{filename}.ass"
            elif fmt == "vtt":
                write_vtt_file(blocks, out_path)
                out_name = f"{filename}.vtt"
            else:
                write_srt_file(blocks, out_path, watermark=watermark)
                out_name = f"{filename}.srt"
            with open(out_path, "rb") as f:
                data = f.read()
        finally:
            if os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass

        safe_out_name = re.sub(r'["\r\n]', "_", out_name)
        return web.Response(
            body=data,
            headers={
                "Content-Disposition": f'attachment; filename="{safe_out_name}"',
                "Content-Type": "application/octet-stream",
            },
        )
    except Exception as exc:
        return web.json_response({"error": str(exc)[:300]}, status=400)


async def handle_convert(request: web.Request) -> web.Response:
    """Backwards-compatible synchronous conversion endpoint."""
    _cleanup_expired_jobs()
    try:
        parsed = await _parse_upload_request(request)
    except web.HTTPException as exc:
        return web.json_response({"error": exc.text or exc.reason}, status=exc.status)
    except Exception as exc:
        return web.json_response({"error": str(exc)[:300]}, status=400)

    job_id = parsed["job_id"]
    now = time.time()
    _JOBS[job_id] = {
        "id": job_id,
        "status": "processing",
        "stage": "Processing...",
        "progress": 10,
        "mode": parsed["mode"],
        "filename": parsed["upload_name"],
        "out_name": "",
        "out_path": None,
        "detected_lang": "en",
        "source_method": "",
        "cues": [],
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    await _run_conversion_job(
        job_id=job_id,
        in_path=parsed["in_path"],
        upload_name=parsed["upload_name"],
        mode=parsed["mode"],
        watermark=parsed["watermark"],
        offset_sec=parsed["offset_sec"],
        max_cps=parsed["max_cps"],
        max_cpl=parsed["max_cpl"],
    )
    job = _JOBS.pop(job_id)
    out_path = job.get("out_path")
    try:
        if job["status"] != "completed" or not out_path or not os.path.exists(out_path):
            status_code = 422 if "No speech" in (job.get("error") or "") else 500
            return web.json_response(
                {"error": job.get("error") or "Conversion failed"}, status=status_code
            )
        with open(out_path, "rb") as f:
            data = f.read()
        safe_out_name = re.sub(r'["\r\n]', "_", job.get("out_name", "subtitle.srt"))
        return web.Response(
            body=data,
            headers={
                "Content-Disposition": f'attachment; filename="{safe_out_name}"',
                "Content-Type": "application/octet-stream",
            },
        )
    finally:
        if out_path and os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass


async def start_web_server() -> web.AppRunner:
    """Start non-blocking aiohttp server on 0.0.0.0:$PORT."""
    app = web.Application(client_max_size=(MAX_UPLOAD_MB + 5) * 1024 * 1024)
    app.router.add_get("/", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/api/health", handle_health)
    app.router.add_post("/api/convert", handle_convert)
    app.router.add_post("/api/jobs", handle_create_job)
    app.router.add_post("/api/sample", handle_sample_job)
    app.router.add_get("/api/jobs/{id}", handle_get_job)
    app.router.add_get("/api/jobs/{id}/download", handle_download_job)
    app.router.add_post("/api/export", handle_export_cues)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    print(f"🌐 Web UI & Healthcheck listening on http://0.0.0.0:{PORT}")
    return runner
