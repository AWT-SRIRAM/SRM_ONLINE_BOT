"""Hugging Face Gradio Space entrypoint: runs Pyrogram bot + Gradio web converter."""

import asyncio
import hmac
import json
import os
import re
import shutil
import threading
import uuid
import gradio as gr

from srm_bot.asr_engine import get_last_asr_status, transcribe_audio
from srm_bot.cache_utils import audio_sha256, get_cached_ass, save_cached_ass
from srm_bot.bot import run_bot
from srm_bot.config import (
    ASR_BACKEND,
    DOWNLOAD_DIR,
    ENABLE_SIGN_OCR,
    MAX_CHARS_PER_LINE,
)
from srm_bot.media_utils import detect_bottom_text_intervals, detect_scene_cuts, extract_best_audio_track, extract_embedded_subtitle_smart, extract_static_sign_events
from srm_bot.qc_audit import audit_ass_cues, format_audit_comment
from srm_bot.subtitle_utils import (
    apply_timing_rules,
    apply_top_positioning,
    borrow_lead_in_and_snap_starts,
    condense_over_cps_with_gemini,
    create_balanced_blocks,
    extend_cps_into_silence,
    detect_subtitle_language,
    parse_subtitle_file,
    refine_blocks_with_gemini,
    repair_orphan_splits,
    snap_blocks_to_scene_cuts,
    translate_sign_events_with_gemini,
    write_ass_file,
    write_srt_file,
)
from srm_bot.translate_engine import translate_to_tamil


ENABLE_TELEGRAM_BOT = os.getenv("ENABLE_TELEGRAM_BOT", "true").strip().lower() == "true"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.I)


def _start_telegram_bot_thread() -> None:
    if not ENABLE_TELEGRAM_BOT:
        print("Telegram bot disabled (ENABLE_TELEGRAM_BOT=false).")
        return

    def _runner() -> None:
        try:
            asyncio.run(run_bot())
        except Exception as exc:
            print(f"Telegram bot thread stopped: {exc}")

    t = threading.Thread(target=_runner, name="pyrogram-bot", daemon=True)
    t.start()


def _verify_mica_request(request: gr.Request | None) -> None:
    expected = os.getenv("MICA_API_TOKEN", "").strip()
    if not expected:
        return
    provided = ""
    if request is not None and getattr(request, "headers", None) is not None:
        provided = (request.headers.get("x-mica-key") or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise gr.Error("Unauthorized: invalid X-Mica-Key")


def mica_cache_check(
    audio_sha256_str: str,
    output_format: str = "ass",
    request: gr.Request = None,
) -> str:
    """Check SHA-256 subtitle cache via Gradio API so Mica skips uploading duplicate audio."""
    _verify_mica_request(request)
    digest = (audio_sha256_str or "").strip().lower()
    if not _SHA256_RE.match(digest):
        return json.dumps({"hit": False, "subtitle": None})
    cached = get_cached_ass(digest)
    if cached is None:
        return json.dumps({"hit": False, "subtitle": None})
    ass_text = cached.read_text(encoding="utf-8", errors="replace")
    fmt = "vtt" if (output_format or "ass").strip().lower() == "vtt" else "ass"
    if fmt == "vtt":
        from srm_bot.api_server import ass_to_webvtt

        return json.dumps({"hit": True, "format": fmt, "subtitle": ass_to_webvtt(ass_text)})
    return json.dumps({"hit": True, "format": fmt, "subtitle": ass_text})


def mica_transcribe(
    audio_file,
    filename: str = "episode.mp4",
    shot_cuts_json: str = "[]",
    genre: str = "anime",
    output_format: str = "ass",
    request: gr.Request = None,
) -> str:
    """Transcribe client-extracted audio only via frozen v1.0 pipeline (no stream_url)."""
    _verify_mica_request(request)
    if not audio_file:
        raise gr.Error("Please upload an extracted audio file.")
    src_path = audio_file if isinstance(audio_file, str) else getattr(audio_file, "name", "")
    if not src_path or not os.path.exists(src_path):
        raise gr.Error("Uploaded audio file not found.")
    try:
        cuts = json.loads(shot_cuts_json or "[]")
        if not isinstance(cuts, list):
            cuts = []
    except Exception:
        cuts = []
    fmt = "vtt" if (output_format or "ass").strip().lower() == "vtt" else "ass"
    ext = os.path.splitext(src_path)[1].lower() or ".mp3"
    temp_path = os.path.join(DOWNLOAD_DIR, f"mica_gr_{uuid.uuid4().hex[:10]}{ext}")
    shutil.copyfile(src_path, temp_path)
    try:
        from srm_bot.api_server import run_subtitle_pipeline

        result_text, _ = asyncio.run(
            run_subtitle_pipeline(
                audio_path=temp_path,
                filename=filename or "episode.mp4",
                shot_cuts=cuts,
                output_format=fmt,
            )
        )
        return result_text
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


async def _convert_file_async(file_path: str, mode_label: str) -> str:
    if not file_path or not os.path.exists(file_path):
        raise gr.Error("Please upload a file first.")

    upload_name = os.path.basename(file_path)
    ext = upload_name.rsplit(".", 1)[-1].lower() if "." in upload_name else "mp4"
    is_sub = ext in {"srt", "ass", "ssa", "vtt"}
    mode = "tamil" if is_sub or "Tamil" in mode_label else "ass"

    job_id = uuid.uuid4().hex[:10]
    in_copy = os.path.join(DOWNLOAD_DIR, f"hf_{job_id}_{upload_name}")
    audio_path = extracted_srt = out_path = None
    shutil.copyfile(file_path, in_copy)

    try:
        blocks: list[tuple[float, float, str]] = []
        detected_lang = "en"

        if is_sub:
            blocks = parse_subtitle_file(in_copy, ext)
            sample = " ".join(b[2] for b in blocks[:25])
            detected_lang = detect_subtitle_language(sample)
        else:
            if mode == "tamil" and ext in {"mp4", "mkv", "avi", "mov", "webm"}:
                extracted_srt = os.path.join(DOWNLOAD_DIR, f"hf_{job_id}_ext.srt")
                if await extract_embedded_subtitle_smart(in_copy, extracted_srt):
                    blocks = parse_subtitle_file(extracted_srt, "srt")
                    sample = " ".join(b[2] for b in blocks[:25])
                    detected_lang = detect_subtitle_language(sample)

            audio_hash = ""
            if not blocks:
                use_mp3 = ASR_BACKEND in {"groq", "deepgram"}
                audio_ext = "mp3" if use_mp3 else "wav"
                audio_path = os.path.join(DOWNLOAD_DIR, f"hf_{job_id}_audio.{audio_ext}")
                await extract_best_audio_track(
                    in_copy,
                    audio_path,
                    prefer_english=(mode == "ass"),
                    as_mp3=use_mp3,
                )
                if mode == "ass":
                    audio_hash = audio_sha256(audio_path)
                    cached_ass = get_cached_ass(audio_hash)
                    if cached_ass is not None:
                        base = os.path.splitext(upload_name)[0]
                        out_path = os.path.join(DOWNLOAD_DIR, f"{base}.ass")
                        shutil.copy2(cached_ass, out_path)
                        return out_path
                segments, detected_lang = await transcribe_audio(
                    audio_path,
                    language="en" if mode == "ass" else None,
                )
                raw_blocks = create_balanced_blocks(
                    segments, max_chars_per_line=MAX_CHARS_PER_LINE
                )
                blocks = apply_timing_rules(raw_blocks)

        if not blocks:
            raise gr.Error("No speech or subtitle text detected.")

        gemini_status = None
        if not is_sub and mode == "ass":
            blocks = repair_orphan_splits(blocks, max_chars_per_line=MAX_CHARS_PER_LINE)
            blocks, gemini_status = await refine_blocks_with_gemini(
                blocks, media_context=upload_name, max_chars_per_line=MAX_CHARS_PER_LINE
            )
            blocks = apply_timing_rules(blocks)

        scene_cuts: list[float] = []
        if ext in {"mp4", "mkv", "avi", "mov", "webm"}:
            scene_cuts = await detect_scene_cuts(in_copy)
            if scene_cuts:
                blocks = snap_blocks_to_scene_cuts(blocks, scene_cuts)
        sign_blocks: list[tuple[float, float, str]] = []
        if mode == "ass":
            blocks = extend_cps_into_silence(blocks, scene_cuts)
            blocks = borrow_lead_in_and_snap_starts(blocks, scene_cuts, max_lead_in=0.12)
            audit_pre = audit_ass_cues(blocks)
            if audit_pre["cps_fails"]:
                blocks = await condense_over_cps_with_gemini(
                    blocks, audit_pre["cps_fails"], max_chars_per_line=MAX_CHARS_PER_LINE
                )
            if scene_cuts and ext in {"mp4", "mkv", "avi", "mov", "webm"}:
                occupied = await detect_bottom_text_intervals(in_copy, scene_cuts, blocks)
                if occupied:
                    blocks = apply_top_positioning(blocks, occupied)
                if ENABLE_SIGN_OCR:
                    raw_signs = await extract_static_sign_events(in_copy, scene_cuts)
                    if raw_signs:
                        sign_blocks = await translate_sign_events_with_gemini(raw_signs, media_context=upload_name)

        base = os.path.splitext(upload_name)[0]
        if mode == "ass":
            out_path = os.path.join(DOWNLOAD_DIR, f"{base}.ass")
            asr_note = get_last_asr_status() if not is_sub else "ASR: subtitle-input"
            qc_note = format_audit_comment(audit_ass_cues(blocks))
            full_status = " | ".join(x for x in (asr_note, gemini_status, qc_note) if x)
            write_ass_file(blocks, out_path, status_comment=full_status, sign_blocks=sign_blocks)
            if not is_sub and audio_hash:
                save_cached_ass(audio_hash, out_path)
        else:
            texts = [t for _, _, t in blocks]
            translated = await translate_to_tamil(texts, detected_lang)
            tamil_blocks = [(s, e, tr) for (s, e, _), tr in zip(blocks, translated)]
            out_path = os.path.join(DOWNLOAD_DIR, f"{base}_Tamil.srt")
            write_srt_file(tamil_blocks, out_path, watermark=True)

        return out_path
    finally:
        for p in (in_copy, audio_path, extracted_srt):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def convert_sync(file_obj, mode_label: str) -> str:
    if not file_obj:
        raise gr.Error("Please upload an audio, video, or subtitle file.")
    file_path = file_obj if isinstance(file_obj, str) else file_obj.name
    return asyncio.run(_convert_file_async(file_path, mode_label))


try:
    import spaces

    @spaces.GPU
    def _hf_zerogpu_noop() -> str:
        return "ok"
except Exception:
    pass


_start_telegram_bot_thread()

from datetime import datetime, timedelta, timezone

_IST = timezone(timedelta(hours=5, minutes=30))
_CODE_MTIME = datetime.fromtimestamp(
    max(os.path.getmtime(__file__), os.path.getmtime("srm_bot/subtitle_utils.py")),
    tz=_IST,
).strftime("%Y-%m-%d %H:%M IST")

with gr.Blocks(title="SRM Subtitle Converter") as demo:
    gr.Markdown(
        "## SRM Subtitle Converter\n"
        f"**Last Updated:** `{_CODE_MTIME}` • *Netflix TTSG + 300Hz–3400Hz VAD + Gemini Polish*"
    )
    file_in = gr.File(label="Upload Audio, Video, or Subtitle (.srt / .ass)")
    mode_in = gr.Radio(
        choices=["Tamil (.srt)", "English (.ass)"],
        value="Tamil (.srt)",
        label="Output Mode (for audio/video)",
    )
    btn = gr.Button("Convert", variant="primary")
    file_out = gr.File(label="Download Subtitle")
    btn.click(fn=convert_sync, inputs=[file_in, mode_in], outputs=file_out)

    # Hidden named Gradio API endpoints for Mica PC & Mica Android (client-extracted audio only)
    with gr.Row(visible=False):
        cache_sha_in = gr.Textbox()
        cache_fmt_in = gr.Textbox(value="ass")
        cache_out = gr.Textbox()
        cache_btn = gr.Button()
        cache_btn.click(
            fn=mica_cache_check,
            inputs=[cache_sha_in, cache_fmt_in],
            outputs=cache_out,
            api_name="mica_cache_check",
        )

        mica_audio_in = gr.File()
        mica_name_in = gr.Textbox(value="episode.mp4")
        mica_cuts_in = gr.Textbox(value="[]")
        mica_genre_in = gr.Textbox(value="anime")
        mica_fmt_in = gr.Textbox(value="ass")
        mica_sub_out = gr.Textbox()
        mica_btn = gr.Button()
        mica_btn.click(
            fn=mica_transcribe,
            inputs=[mica_audio_in, mica_name_in, mica_cuts_in, mica_genre_in, mica_fmt_in],
            outputs=mica_sub_out,
            api_name="mica_transcribe",
            concurrency_limit=2,
        )

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        prevent_thread_lock=True,
    )
    try:
        from srm_bot.api_server import health_router, router as mica_api_router

        if getattr(demo, "app", None) is not None:
            # Prepend API & health routes BEFORE Gradio's catch-all SPA route so they return JSON
            existing_count = len(demo.app.router.routes)
            demo.app.include_router(health_router)
            demo.app.include_router(mica_api_router)
            new_routes = demo.app.router.routes[existing_count:]
            demo.app.router.routes[existing_count:] = []
            for r in reversed(new_routes):
                demo.app.router.routes.insert(0, r)
    except Exception as exc:
        print(f"Warning: could not mount Mica API router: {exc}")
    demo.block_thread()
