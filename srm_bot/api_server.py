"""Async FastAPI router exposing the shared SRM Subtitle Engine API on the existing Gradio server."""

import asyncio
import hmac
import ipaddress
import json
import os
import re
import socket
import tempfile
import uuid
from urllib.parse import urlparse

from fastapi import APIRouter, BackgroundTasks, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from .asr_engine import get_last_asr_status, transcribe_audio
from .cache_utils import audio_sha256, get_cached_ass, save_cached_ass
from .config import DOWNLOAD_DIR, MAX_CHARS_PER_LINE
from .media_utils import extract_best_audio_track
from .qc_audit import audit_ass_cues, format_audit_comment
from .subtitle_utils import (
    apply_timing_rules,
    borrow_lead_in_and_snap_starts,
    condense_over_cps_with_gemini,
    create_balanced_blocks,
    extend_cps_into_silence,
    refine_blocks_with_gemini,
    repair_orphan_splits,
    snap_blocks_to_scene_cuts,
    write_ass_file,
)

router = APIRouter(prefix="/api/v1", tags=["mica-subtitles"])
health_router = APIRouter(tags=["health"])

API_TOKEN = os.getenv("MICA_API_TOKEN", "").strip()
JOBS: dict[str, dict] = {}
JOB_SEMAPHORE = asyncio.Semaphore(2)
_MAX_JOBS = 200
_ASS_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")
_TAG_RE = re.compile(r"\{[^}]*\}")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.I)


def _verify_token(x_mica_key: str | None) -> None:
    expected = os.getenv("MICA_API_TOKEN", API_TOKEN).strip()
    if expected and not hmac.compare_digest((x_mica_key or "").strip(), expected):
        raise HTTPException(status_code=401, detail="Invalid client key")


def _prune_old_jobs() -> None:
    if len(JOBS) <= _MAX_JOBS:
        return
    overflow = len(JOBS) - _MAX_JOBS
    for k in list(JOBS.keys())[:overflow]:
        if JOBS[k].get("status") in {"done", "failed"}:
            JOBS.pop(k, None)


def _validate_stream_url(raw_url: str) -> str:
    """Block SSRF targets (non-http(s), localhost, private/link-local/reserved IPs)."""
    parsed = urlparse((raw_url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Only http/https stream URLs are allowed")
    host = parsed.hostname.lower().strip("[]")
    if host in {"localhost", "metadata.google.internal"}:
        raise HTTPException(status_code=400, detail="Blocked stream host")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise HTTPException(status_code=400, detail=f"Unresolvable stream host: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise HTTPException(status_code=400, detail="Blocked private/internal stream IP")
    return raw_url.strip()


def _ass_ts_to_vtt(ts: str) -> str:
    m = _ASS_TIME_RE.match(ts.strip())
    if not m:
        return ts
    h, mm, ss, cs = m.groups()
    return f"{int(h):02d}:{mm}:{ss}.{cs}0"


def ass_to_webvtt(ass_text: str) -> str:
    """Convert ASS Dialogue events into clean WebVTT with italics preserved."""
    out = ["WEBVTT", ""]
    idx = 1
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        start = _ass_ts_to_vtt(parts[1])
        end = _ass_ts_to_vtt(parts[2])
        body = parts[9].replace("\\N", "\n")
        body = body.replace("{\\i1}", "<i>").replace("{\\i0}", "</i>")
        body = _TAG_RE.sub("", body).strip()
        if not body:
            continue
        out.append(str(idx))
        out.append(f"{start} --> {end}")
        out.append(body)
        out.append("")
        idx += 1
    return "\n".join(out)


class UrlJobRequest(BaseModel):
    stream_url: str
    filename: str = "stream.mp4"
    headers: dict[str, str] = {}
    shot_cuts: list[float] = []
    genre: str = "anime"
    output_format: str = "ass"  # "ass" or "vtt"


async def run_subtitle_pipeline(
    audio_path: str,
    filename: str,
    shot_cuts: list[float] | None = None,
    output_format: str = "ass",
) -> tuple[str, str]:
    """Run full SRM_ONLINE_BOT pipeline on extracted audio; return (subtitle_text, sha256)."""
    audio_hash = await asyncio.to_thread(audio_sha256, audio_path)
    cached = get_cached_ass(audio_hash)
    if cached is not None:
        ass_text = cached.read_text(encoding="utf-8", errors="replace")
        return (ass_to_webvtt(ass_text) if output_format == "vtt" else ass_text), audio_hash

    segments, _ = await transcribe_audio(audio_path, language="en")
    raw_blocks = create_balanced_blocks(segments, max_chars_per_line=MAX_CHARS_PER_LINE)
    blocks = apply_timing_rules(raw_blocks)
    if not blocks:
        raise RuntimeError("No speech detected in audio")

    blocks = repair_orphan_splits(blocks, max_chars_per_line=MAX_CHARS_PER_LINE)
    blocks, gemini_status = await refine_blocks_with_gemini(
        blocks, media_context=filename, max_chars_per_line=MAX_CHARS_PER_LINE
    )
    blocks = apply_timing_rules(blocks)

    cuts = [float(c) for c in (shot_cuts or []) if isinstance(c, (int, float)) and c > 0.0]
    if cuts:
        cuts.sort()
        blocks = snap_blocks_to_scene_cuts(blocks, cuts)
    blocks = extend_cps_into_silence(blocks, cuts)
    blocks = borrow_lead_in_and_snap_starts(blocks, cuts, max_lead_in=0.12)
    audit_pre = audit_ass_cues(blocks)
    if audit_pre["cps_fails"]:
        blocks = await condense_over_cps_with_gemini(
            blocks, audit_pre["cps_fails"], max_chars_per_line=MAX_CHARS_PER_LINE
        )

    asr_note = get_last_asr_status()
    qc_note = format_audit_comment(audit_ass_cues(blocks))
    full_status = " | ".join(x for x in (asr_note, gemini_status, qc_note) if x)

    with tempfile.NamedTemporaryFile(suffix=".ass", delete=False, dir=DOWNLOAD_DIR) as tmp_out:
        out_path = tmp_out.name
    try:
        write_ass_file(blocks, out_path, status_comment=full_status)
        save_cached_ass(audio_hash, out_path)
        ass_text = open(out_path, encoding="utf-8", errors="replace").read()
    finally:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass

    return (ass_to_webvtt(ass_text) if output_format == "vtt" else ass_text), audio_hash


async def _run_audio_job_async(
    job_id: str,
    audio_path: str,
    filename: str,
    shot_cuts: list[float],
    fmt: str,
) -> None:
    try:
        async with JOB_SEMAPHORE:
            JOBS[job_id]["status"] = "processing"
            result_text, audio_hash = await run_subtitle_pipeline(
                audio_path=audio_path,
                filename=filename,
                shot_cuts=shot_cuts,
                output_format=fmt,
            )
        JOBS[job_id] = {
            "status": "done",
            "format": fmt,
            "sha256": audio_hash,
            "subtitle": result_text,
        }
    except Exception as exc:
        JOBS[job_id] = {"status": "failed", "error": str(exc)[:300]}
    finally:
        if os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except OSError:
                pass


async def _run_url_job_async(job_id: str, req: UrlJobRequest) -> None:
    audio_path = os.path.join(DOWNLOAD_DIR, f"api_url_{job_id}.mp3")
    try:
        async with JOB_SEMAPHORE:
            JOBS[job_id]["status"] = "processing"
            header_lines = "".join(f"{k}: {v}\r\n" for k, v in (req.headers or {}).items() if "\r" not in k and "\n" not in k and "\r" not in v and "\n" not in v)
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
            if header_lines:
                cmd.extend(["-headers", header_lines])
            cmd.extend(["-i", req.stream_url, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", audio_path])
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=180.0)
            except asyncio.TimeoutError:
                proc.kill()
                raise RuntimeError("Stream audio extraction timed out")
            if proc.returncode != 0 or not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
                raise RuntimeError(f"FFmpeg stream fetch failed: {stderr.decode('utf-8', 'replace')[:200]}")

            fmt = "vtt" if req.output_format.lower() == "vtt" else "ass"
            result_text, audio_hash = await run_subtitle_pipeline(
                audio_path=audio_path,
                filename=req.filename,
                shot_cuts=req.shot_cuts,
                output_format=fmt,
            )
        JOBS[job_id] = {
            "status": "done",
            "format": fmt,
            "sha256": audio_hash,
            "subtitle": result_text,
        }
    except Exception as exc:
        JOBS[job_id] = {"status": "failed", "error": str(exc)[:300]}
    finally:
        if os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except OSError:
                pass


@health_router.get("/health")
async def root_health():
    return {"status": "ok", "version": "1.0"}


@router.get("/health")
async def api_health():
    return {"status": "ok", "version": "1.0"}


@router.get("/cache/{audio_hash}")
async def check_cache(
    audio_hash: str,
    output_format: str = "ass",
    x_mica_key: str | None = Header(default=None),
):
    _verify_token(x_mica_key)
    if not _SHA256_RE.match(audio_hash):
        raise HTTPException(status_code=400, detail="Invalid sha256")
    cached = get_cached_ass(audio_hash.lower())
    if cached is None:
        return {"hit": False, "subtitle": None}
    ass_text = cached.read_text(encoding="utf-8", errors="replace")
    fmt = "vtt" if output_format.lower() == "vtt" else "ass"
    return {"hit": True, "format": fmt, "subtitle": ass_to_webvtt(ass_text) if fmt == "vtt" else ass_text}


@router.post("/jobs/audio", status_code=202)
async def create_audio_job(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    filename: str = Form("episode.mp4"),
    shot_cuts_json: str = Form("[]"),
    genre: str = Form("anime"),
    output_format: str = Form("ass"),
    x_mica_key: str | None = Header(default=None),
):
    _verify_token(x_mica_key)
    _prune_old_jobs()
    try:
        cuts = json.loads(shot_cuts_json or "[]")
        if not isinstance(cuts, list):
            cuts = []
    except Exception:
        cuts = []

    job_id = uuid.uuid4().hex
    ext = os.path.splitext(audio.filename or "audio.mp3")[1].lower() or ".mp3"
    temp_path = os.path.join(DOWNLOAD_DIR, f"api_{job_id}{ext}")
    with open(temp_path, "wb") as f:
        while chunk := await audio.read(1 << 20):
            f.write(chunk)

    fmt = "vtt" if output_format.lower() == "vtt" else "ass"
    JOBS[job_id] = {"status": "queued"}
    background_tasks.add_task(_run_audio_job_async, job_id, temp_path, filename, cuts, fmt)
    return {"job_id": job_id, "status": "queued"}


@router.post("/jobs/url", status_code=202)
async def create_url_job(
    req: UrlJobRequest,
    background_tasks: BackgroundTasks,
    x_mica_key: str | None = Header(default=None),
):
    _verify_token(x_mica_key)
    _prune_old_jobs()
    _validate_stream_url(req.stream_url)
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"status": "queued"}
    background_tasks.add_task(_run_url_job_async, job_id, req)
    return {"job_id": job_id, "status": "queued"}


@router.get("/jobs/{job_id}")
async def poll_job(job_id: str, x_mica_key: str | None = Header(default=None)):
    _verify_token(x_mica_key)
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]
