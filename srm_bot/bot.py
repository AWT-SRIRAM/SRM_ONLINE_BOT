"""Unified Pyrogram Telegram Bot (English Styled .ASS + Tamil .SRT + WebVTT)."""

import asyncio
import math
import os
import re
import time
from pyrogram import Client, filters
from pyrogram.errors import FloodWait, MessageNotModified, RPCError
from pyrogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)

from .asr_engine import get_last_asr_status, transcribe_audio
from .cache_utils import audio_sha256, get_cached_ass, save_cached_ass
from .config import (
    ALLOWED_USERS,
    API_HASH,
    API_ID,
    ASR_BACKEND,
    BOT_TOKEN,
    DEFAULT_MODE,
    DEFAULT_WATERMARK,
    DEEPGRAM_MODEL,
    DOWNLOAD_DIR,
    ENABLE_SIGN_OCR,
    GROQ_WHISPER_MODEL,
    MAX_CHARS_PER_LINE,
    MAX_CPS,
    MAX_DURATION,
    MIN_DURATION,
    TRANSLATE_BACKEND,
)
from .media_utils import (
    detect_bottom_text_intervals,
    detect_scene_cuts,
    extract_best_audio_track,
    extract_embedded_subtitle_smart,
    extract_static_sign_events,
    is_ffmpeg_available,
)
from .qc_audit import audit_ass_cues, format_audit_comment
from .subtitle_utils import (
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
from .translate_engine import translate_to_tamil

processing_lock = asyncio.Lock()
bot_start_time = time.time()

# Per-user preferences
user_modes: dict[int, str] = {}
user_watermarks: dict[int, bool] = {}

# Concurrency / duplicate-click guards and queue telemetry
active_jobs: set[tuple[int, int]] = set()
queued_count = 0
completed_count = 0
_flood_until: dict[int, float] = {}

_MIME_TO_EXT = {
    "video/mp4": "mp4",
    "video/x-matroska": "mkv",
    "video/webm": "webm",
    "video/quicktime": "mov",
    "video/x-msvideo": "avi",
    "audio/mpeg": "mp3",
    "audio/mp4": "m4a",
    "audio/ogg": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/flac": "flac",
    "audio/aac": "aac",
    "text/vtt": "vtt",
    "text/x-srt": "srt",
    "application/x-subrip": "srt",
}


def is_authorized(user_id: int) -> bool:
    return not ALLOWED_USERS or user_id in ALLOWED_USERS


def get_user_mode(user_id: int) -> str:
    return user_modes.get(user_id, DEFAULT_MODE)


def get_user_watermark(user_id: int) -> bool:
    return user_watermarks.get(user_id, DEFAULT_WATERMARK)


def format_eta(seconds: float) -> str:
    if seconds <= 0 or math.isinf(seconds):
        return "00s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s" if h > 0 else f"{m:02d}m {s:02d}s"


def format_uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {mins}m"
    if hours > 0:
        return f"{hours}h {mins}m"
    return f"{mins}m {secs}s"


def simple_progress(percent: int, length: int = 10) -> str:
    clamped = max(0, min(100, percent))
    filled = int(length * clamped // 100)
    return "█" * filled + "░" * (length - filled)


def _resolve_media_filename(message) -> tuple[str, str]:
    """Return (display_filename, extension) safely across document/video/audio/voice."""
    media_obj = (
        message.document
        or message.video
        or message.audio
        or message.voice
        or getattr(message, "video_note", None)
    )
    raw_name = getattr(media_obj, "file_name", None)
    mime = (getattr(media_obj, "mime_type", None) or "").lower()

    if raw_name:
        safe_display = os.path.basename(raw_name).strip()
        if "." in safe_display:
            ext = safe_display.rsplit(".", 1)[-1].lower()
            return safe_display, ext
        inferred = _MIME_TO_EXT.get(mime, "mp4")
        return f"{safe_display}.{inferred}", inferred

    if message.voice:
        return f"voice_{message.id}.ogg", "ogg"
    if getattr(message, "video_note", None):
        return f"video_note_{message.id}.mp4", "mp4"
    if message.audio:
        ext = _MIME_TO_EXT.get(mime, "mp3")
        return f"audio_{message.id}.{ext}", ext
    ext = _MIME_TO_EXT.get(mime, "mp4")
    return f"media_{message.id}.{ext}", ext


def _sanitize_stem(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    cleaned = re.sub(r"[^\w\s.-]", "_", stem).strip(" ._")
    return (cleaned or "subtitle")[:80]


async def safe_edit(message, text: str, reply_markup=None) -> None:
    chat_id = message.chat.id if message.chat else 0
    if time.time() < _flood_until.get(chat_id, 0):
        return
    try:
        await message.edit_text(text, reply_markup=reply_markup)
    except MessageNotModified:
        pass
    except FloodWait as fw:
        _flood_until[chat_id] = time.time() + float(fw.value) + 1.0
    except Exception:
        pass


async def progress_bar(current, total, status_msg, action_text, start_time, last_ref):
    now = time.time()
    if now - last_ref["time"] < 2.2 and current != total:
        return
    last_ref["time"] = now
    elapsed = max(now - start_time, 0.001)
    pct = (current / total) * 100 if total else 0.0
    bar = "█" * int(pct // 10) + "░" * (10 - int(pct // 10))
    speed = (current / (1024 * 1024)) / elapsed
    cur_mb, tot_mb = current / (1024 * 1024), total / (1024 * 1024)
    eta = ((total - current) / (current / elapsed)) if current > 0 else 0
    text = (
        f"{action_text}\n`[{bar}] {pct:.1f}%`\n"
        f"- Size: `{cur_mb:.1f} MB / {tot_mb:.1f} MB`\n"
        f"- Speed: `{speed:.2f} MB/s`\n"
        f"- ETA: `{format_eta(eta)}`"
    )
    await safe_edit(status_msg, text)


def _friendly_error(err: Exception) -> str:
    msg = str(err).strip()
    low = msg.lower()
    if "groq_api_key" in low:
        return (
            "Speech-to-text API key (`GROQ_API_KEY`) is missing on the server.\n"
            "You can still send `.srt`, `.ass`, or `.vtt` files for instant Tamil translation."
        )
    if "429" in low or "rate limit" in low:
        return "Cloud transcription rate limit reached. Please wait 30 seconds and try again."
    if "no audio track" in low:
        return "No audio stream was found in this file. Please send a file with audio or a subtitle file."
    if "timed out" in low:
        return "Processing timed out on this file. Try trimming the clip or sending an audio-only track."
    return msg[:360] or "Unexpected error while processing your file."


def get_start_keyboard(user_id: int) -> InlineKeyboardMarkup:
    mode = get_user_mode(user_id)
    if mode == "tamil":
        mode_label = "🇮🇳 Default: Tamil (.srt)"
    elif mode == "ass":
        mode_label = "🇬🇧 Default: English (.ass)"
    else:
        mode_label = "🎯 Default: Ask Every File"

    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton(mode_label, callback_data="toggle_mode")],
            [
                InlineKeyboardButton("⚡ Speed & Engine", callback_data="menu_speed"),
                InlineKeyboardButton("⚙️ Settings", callback_data="menu_settings"),
            ],
            [
                InlineKeyboardButton("📊 Bot Status", callback_data="menu_status"),
                InlineKeyboardButton("📖 How to Use", callback_data="menu_help"),
            ],
            [InlineKeyboardButton("ℹ️ About", callback_data="menu_about")],
        ]
    )


def get_settings_keyboard(user_id: int) -> InlineKeyboardMarkup:
    wm = get_user_watermark(user_id)
    wm_label = "🏷️ Intro Credit: ON" if wm else "🏷️ Intro Credit: OFF"
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton(wm_label, callback_data="toggle_watermark")],
            [InlineKeyboardButton("🔙 Back to Main Menu", callback_data="menu_start")],
        ]
    )


def get_back_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("🔙 Back to Main Menu", callback_data="menu_start")]]
    )


def build_start_text(user_id: int) -> str:
    mode = get_user_mode(user_id)
    if mode == "tamil":
        mode_desc = "**Tamil Subtitles (`.srt`)** — Extract/Transcribe + Translate to Tamil"
    elif mode == "ass":
        mode_desc = "**English Styled Subtitles (`.ass`)** — Transcribe English + SRM ASS Styling"
    else:
        mode_desc = "**Ask Every File** — Choose Tamil `.srt` or English `.ass` per upload"
    return (
        "👋 **Welcome to SRM Online Subtitle Bot**\n\n"
        "Unified 24/7 Cloud Edition combining `SRM_AUTOSUB_BOT` + `SRM_TAMIL_SUB`.\n\n"
        f"🎯 **Default Mode:** {mode_desc}\n\n"
        "📤 **Send any video, audio, voice note, or `.srt` / `.ass` / `.vtt` file to begin.**\n"
        "Tap the mode button below or use `/mode` to cycle defaults.\n\n"
        f"🕒 **Last Updated:** `{time.strftime('%Y-%m-%d %H:%M IST', time.gmtime(os.path.getmtime(__file__) + 19800))}` *(Netflix TTSG + VAD + Gemini)*"
    )


def build_speed_text() -> str:
    if ASR_BACKEND == "groq":
        asr_info = f"Groq Cloud (`{GROQ_WHISPER_MODEL}`)"
    elif ASR_BACKEND == "deepgram":
        asr_info = f"Deepgram Cloud (`{DEEPGRAM_MODEL}`)"
    else:
        asr_info = "Local CPU (`faster-whisper`)"

    if TRANSLATE_BACKEND == "groq":
        trans_info = "Groq LLM + Free Google Fallback"
    elif TRANSLATE_BACKEND == "nllb":
        trans_info = "NLLB-200 (HF Inference) + Free Google Fallback"
    else:
        trans_info = "Google Translate (Free, No Key)"

    return (
        "⚡ **Cloud Engine & Speed**\n\n"
        "• **Hosting:** `24/7 Online Mode`\n"
        f"• **ASR Engine:** {asr_info}\n"
        f"• **Tamil Translator:** {trans_info}\n"
        f"• **FFmpeg Ready:** `{'Yes' if is_ffmpeg_available() else 'No'}`\n"
        "• **Smart Fast-Track:** Automatically extracts embedded English subtitles before using ASR"
    )


def build_settings_text(user_id: int) -> str:
    wm = "Enabled (`@SRIRAM007` when intro allows)" if get_user_watermark(user_id) else "Disabled"
    return (
        "⚙️ **Subtitle Formatting & Rules**\n\n"
        f"• **Max Chars/Line:** `{MAX_CHARS_PER_LINE}`\n"
        "• **Max Lines/Block:** `2 lines (5-tier linguistic split)`\n"
        f"• **Reading Speed:** `{MAX_CPS} CPS`\n"
        f"• **Duration Range:** `{MIN_DURATION}s – {MAX_DURATION}s`\n"
        "• **English Style:** `Default 23pt Bold, #FFFFFF, Outline 2, Shadow 2 (.ass)`\n"
        "• **Tamil Output:** `UTF-8 BOM (.srt)` (VLC & MX Player ready)\n"
        f"• **Intro Credit:** {wm}"
    )


def build_status_text() -> str:
    uptime = format_uptime(time.time() - bot_start_time)
    state = "Busy processing a job" if processing_lock.locked() else "Idle & ready"
    return (
        "📊 **Bot Status**\n\n"
        f"• **State:** `{state}`\n"
        f"• **Active Queue:** `{queued_count} job(s)`\n"
        f"• **Completed This Session:** `{completed_count}`\n"
        f"• **Uptime:** `{uptime}`"
    )


def build_help_text() -> str:
    return (
        "📖 **How to Use SRM Subtitle Bot**\n\n"
        "1. Send any **video** (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`), **audio** (`.mp3`, `.m4a`, `.wav`, `.ogg`, `.flac`), **voice note**, or **subtitle** (`.srt`, `.ass`, `.vtt`).\n"
        "2. Pick **Tamil `.srt`** or **English Styled `.ass`** (or set your default via `/mode`).\n"
        "3. Wait for live progress updates and download your clean subtitle file.\n\n"
        "**Commands:** `/start` · `/mode` · `/settings` · `/speed` · `/status` · `/help` · `/about`"
    )


def build_about_text() -> str:
    return (
        "ℹ️ **About SRM Online Subtitle Bot**\n\n"
        "Unified 24/7 cloud edition built on:\n"
        "• `SRM_AUTOSUB_BOT` — English Speech-to-Text + Styled `.ass`\n"
        "• `SRM_TAMIL_SUB` — Smart Embedded Extraction + Multi-language → Tamil `.srt`\n\n"
        "**Original Developer:** SRIRAM S (`@SRIRAM007`)"
    )


def create_bot() -> Client:
    if not API_ID or not API_HASH or not BOT_TOKEN:
        raise RuntimeError(
            "Missing API_ID, API_HASH, or BOT_TOKEN environment variables."
        )

    app = Client(
        "srm_online_bot",
        api_id=API_ID,
        api_hash=API_HASH,
        bot_token=BOT_TOKEN,
        in_memory=True,
    )

    @app.on_message(filters.private & filters.command("start"))
    async def start_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return
        await message.reply_text(
            build_start_text(uid), reply_markup=get_start_keyboard(uid)
        )

    @app.on_message(filters.private & filters.command("mode"))
    async def mode_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return
        cycle = {"tamil": "ass", "ass": "ask", "ask": "tamil"}
        user_modes[uid] = cycle.get(get_user_mode(uid), "tamil")
        await message.reply_text(
            build_start_text(uid), reply_markup=get_start_keyboard(uid)
        )

    @app.on_message(filters.private & filters.command("speed"))
    async def speed_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return
        await message.reply_text(build_speed_text(), reply_markup=get_back_keyboard())

    @app.on_message(filters.private & filters.command("settings"))
    async def settings_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return
        await message.reply_text(
            build_settings_text(uid), reply_markup=get_settings_keyboard(uid)
        )

    @app.on_message(filters.private & filters.command("status"))
    async def status_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return
        await message.reply_text(build_status_text(), reply_markup=get_back_keyboard())

    @app.on_message(filters.private & filters.command("help"))
    async def help_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return
        await message.reply_text(build_help_text(), reply_markup=get_back_keyboard())

    @app.on_message(filters.private & filters.command("about"))
    async def about_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return
        await message.reply_text(build_about_text(), reply_markup=get_back_keyboard())

    @app.on_callback_query()
    async def callback_handler(client, cb: CallbackQuery):
        uid = cb.from_user.id if cb.from_user else 0
        if not is_authorized(uid):
            await cb.answer("You are not authorised to use this bot.", show_alert=True)
            return

        data = cb.data or ""
        if data == "toggle_mode":
            cycle = {"tamil": "ass", "ass": "ask", "ask": "tamil"}
            user_modes[uid] = cycle.get(get_user_mode(uid), "tamil")
            await cb.answer(f"Default mode: {user_modes[uid].upper()}")
            await safe_edit(
                cb.message, build_start_text(uid), reply_markup=get_start_keyboard(uid)
            )
        elif data == "toggle_watermark":
            user_watermarks[uid] = not get_user_watermark(uid)
            state_lbl = "ON" if user_watermarks[uid] else "OFF"
            await cb.answer(f"Intro credit: {state_lbl}")
            await safe_edit(
                cb.message,
                build_settings_text(uid),
                reply_markup=get_settings_keyboard(uid),
            )
        elif data == "menu_start":
            await cb.answer()
            await safe_edit(
                cb.message, build_start_text(uid), reply_markup=get_start_keyboard(uid)
            )
        elif data == "menu_speed":
            await cb.answer()
            await safe_edit(
                cb.message, build_speed_text(), reply_markup=get_back_keyboard()
            )
        elif data == "menu_settings":
            await cb.answer()
            await safe_edit(
                cb.message,
                build_settings_text(uid),
                reply_markup=get_settings_keyboard(uid),
            )
        elif data == "menu_status":
            await cb.answer()
            await safe_edit(
                cb.message, build_status_text(), reply_markup=get_back_keyboard()
            )
        elif data == "menu_help":
            await cb.answer()
            await safe_edit(
                cb.message, build_help_text(), reply_markup=get_back_keyboard()
            )
        elif data == "menu_about":
            await cb.answer()
            await safe_edit(
                cb.message, build_about_text(), reply_markup=get_back_keyboard()
            )
        elif data in {"pick_tamil", "pick_ass", "pick_cancel"}:
            if data == "pick_cancel":
                await cb.answer("Cancelled.")
                await safe_edit(cb.message, "🚫 **Cancelled.** Send another file anytime.")
                return

            media_msg = cb.message.reply_to_message
            if not media_msg:
                await cb.answer("Original media message not found.", show_alert=True)
                await safe_edit(
                    cb.message,
                    "❌ **Original media message not found.** Please send the file again.",
                )
                return

            job_key = (cb.message.chat.id, media_msg.id)
            if job_key in active_jobs:
                await cb.answer("Already processing this file!", show_alert=False)
                return

            chosen_mode = "tamil" if data == "pick_tamil" else "ass"
            await cb.answer(
                "Starting Tamil (.srt)..." if chosen_mode == "tamil" else "Starting English (.ass)..."
            )
            await _process_media_message(
                media_msg, chosen_mode, user_id=uid, status_msg=cb.message
            )
        else:
            await cb.answer()

    async def _reply_document_with_retry(message, **kwargs):
        for attempt in range(3):
            try:
                return await message.reply_document(**kwargs)
            except FloodWait as fw:
                if attempt == 2:
                    raise
                await asyncio.sleep(float(fw.value) + 1.0)

    async def _process_media_message(
        message, mode: str, user_id: int = 0, status_msg=None
    ):
        global queued_count, completed_count
        job_key = (message.chat.id, message.id)
        if job_key in active_jobs:
            return
        active_jobs.add(job_key)
        queued_count += 1
        pos = queued_count

        raw_name, ext = _resolve_media_filename(message)
        safe_stem = _sanitize_stem(raw_name)
        queue_text = (
            f"⏳ **Queued (position #{pos})...**"
            if processing_lock.locked()
            else "⏳ **Preparing your file...**"
        )
        status = status_msg or await message.reply_text(queue_text)
        if status_msg:
            await safe_edit(status, queue_text, reply_markup=None)

        succeeded = False
        job_start = time.time()

        try:
            async with processing_lock:
                dl_path = audio_path = extracted_srt = out_path = None
                try:
                    clean_disk = re.sub(r"[^\w.-]", "_", raw_name)[:90]
                    dl_path = os.path.join(DOWNLOAD_DIR, f"{message.id}_{clean_disk}")
                    dl_path = await message.download(
                        file_name=dl_path,
                        progress=progress_bar,
                        progress_args=(
                            status,
                            "📥 **Downloading file...**",
                            time.time(),
                            {"time": 0.0},
                        ),
                    )

                    if not dl_path or not os.path.exists(dl_path) or os.path.getsize(dl_path) == 0:
                        raise RuntimeError("Downloaded file is empty or unreadable.")

                    blocks: list[tuple[float, float, str]] = []
                    detected_lang = "en"
                    source_method = "transcribed"

                    if ext in {"srt", "ass", "ssa", "vtt"}:
                        blocks = parse_subtitle_file(dl_path, ext)
                        sample = " ".join(b[2] for b in blocks[:25])
                        detected_lang = detect_subtitle_language(sample)
                        source_method = f"parsed {ext.upper()}"
                        await safe_edit(
                            status,
                            f"📄 **Parsed {ext.upper()}** — `{len(blocks)}` cues · detected `{detected_lang.upper()}`",
                        )
                    else:
                        if mode == "tamil" and ext in {"mp4", "mkv", "avi", "mov", "webm"}:
                            extracted_srt = os.path.join(
                                DOWNLOAD_DIR, f"extracted_{message.id}.srt"
                            )
                            await safe_edit(status, "🔍 **Scanning embedded subtitles...**")
                            if await extract_embedded_subtitle_smart(dl_path, extracted_srt):
                                blocks = parse_subtitle_file(extracted_srt, "srt")
                                sample = " ".join(b[2] for b in blocks[:25])
                                detected_lang = detect_subtitle_language(sample)
                                source_method = "embedded track"
                                await safe_edit(
                                    status,
                                    f"✅ **Found embedded subtitle track** (`{len(blocks)}` lines) — skipping ASR!",
                                )

                        audio_hash = ""
                        if not blocks:
                            use_mp3 = ASR_BACKEND in {"groq", "deepgram"}
                            audio_ext = "mp3" if use_mp3 else "wav"
                            audio_path = os.path.join(
                                DOWNLOAD_DIR, f"audio_{message.id}.{audio_ext}"
                            )
                            await safe_edit(status, "🎧 **Extracting & enhancing audio...**")
                            await extract_best_audio_track(
                                dl_path,
                                audio_path,
                                prefer_english=(mode == "ass"),
                                as_mp3=use_mp3,
                            )
                            if mode == "ass":
                                audio_hash = audio_sha256(audio_path)
                                cached_ass = get_cached_ass(audio_hash)
                                if cached_ass is not None:
                                    out_path = os.path.join(
                                        DOWNLOAD_DIR, f"{safe_stem}_{message.id}.ass"
                                    )
                                    shutil.copy2(cached_ass, out_path)
                                    elapsed_s = time.time() - job_start
                                    await safe_edit(status, "📤 **Uploading cached `.ass`...**")
                                    await message.reply_document(
                                        document=out_path,
                                        caption=f"📄 **{safe_stem}.ass**\nEnglish Styled ASS (cached) · `{elapsed_s:.1f}s`",
                                    )
                                    try:
                                        await status.delete()
                                    except Exception:
                                        pass
                                    return

                            await safe_edit(status, "🎤 **Transcribing speech...**")
                            segments, detected_lang = await transcribe_audio(
                                audio_path,
                                language="en" if mode == "ass" else None,
                            )
                            await safe_edit(status, "📝 **Balancing lines & timing rules...**")
                            raw_blocks = create_balanced_blocks(
                                segments, max_chars_per_line=MAX_CHARS_PER_LINE
                            )
                            blocks = apply_timing_rules(raw_blocks)

                    if not blocks:
                        await safe_edit(
                            status,
                            "⚠️ **No speech or subtitle text detected.**\n"
                            "Make sure the file has audible dialogue or valid subtitle cues.",
                        )
                        return

                    if mode == "ass":
                        display_out = f"{safe_stem}.ass"
                        gemini_status = None
                        if source_method == "transcribed":
                            blocks = repair_orphan_splits(blocks, max_chars_per_line=MAX_CHARS_PER_LINE)
                            blocks, gemini_status = await refine_blocks_with_gemini(
                                blocks, media_context=raw_name, max_chars_per_line=MAX_CHARS_PER_LINE
                            )
                            blocks = apply_timing_rules(blocks)
                        scene_cuts: list[float] = []
                        if ext in {"mp4", "mkv", "avi", "mov", "webm"}:
                            scene_cuts = await detect_scene_cuts(dl_path)
                            if scene_cuts:
                                blocks = snap_blocks_to_scene_cuts(blocks, scene_cuts)
                        blocks = extend_cps_into_silence(blocks, scene_cuts)
                        blocks = borrow_lead_in_and_snap_starts(blocks, scene_cuts, max_lead_in=0.12)
                        audit_pre = audit_ass_cues(blocks)
                        if audit_pre["cps_fails"]:
                            blocks = await condense_over_cps_with_gemini(
                                blocks, audit_pre["cps_fails"], max_chars_per_line=MAX_CHARS_PER_LINE
                            )
                        sign_blocks: list[tuple[float, float, str]] = []
                        if scene_cuts and ext in {"mp4", "mkv", "avi", "mov", "webm"}:
                            occupied = await detect_bottom_text_intervals(dl_path, scene_cuts, blocks)
                            if occupied:
                                blocks = apply_top_positioning(blocks, occupied)
                            if ENABLE_SIGN_OCR:
                                raw_signs = await extract_static_sign_events(dl_path, scene_cuts)
                                if raw_signs:
                                    sign_blocks = await translate_sign_events_with_gemini(raw_signs, media_context=raw_name)
                        out_path = os.path.join(
                            DOWNLOAD_DIR, f"{safe_stem}_{message.id}.ass"
                        )
                        asr_note = get_last_asr_status() if source_method == "transcribed" else "ASR: embedded"
                        qc_note = format_audit_comment(audit_ass_cues(blocks))
                        full_status = " | ".join(x for x in (asr_note, gemini_status, qc_note) if x)
                        write_ass_file(blocks, out_path, status_comment=full_status, sign_blocks=sign_blocks)
                        if source_method == "transcribed" and audio_hash:
                            save_cached_ass(audio_hash, out_path)
                        elapsed_s = time.time() - job_start
                        caption = (
                            f"📄 **{display_out}**\n"
                            f"English Styled ASS · `{len(blocks)}` lines · `{elapsed_s:.1f}s`"
                        )
                    else:
                        texts = [t for _, _, t in blocks]

                        async def _on_trans_progress(pct: int) -> None:
                            await safe_edit(
                                status,
                                f"🌐 **Translating to Tamil ({detected_lang.upper()} → TA)...**\n"
                                f"`[{simple_progress(pct)}] {pct}%`",
                            )

                        translated = await translate_to_tamil(
                            texts, detected_lang, progress_cb=_on_trans_progress
                        )
                        tamil_blocks = [
                            (s, e, tr) for (s, e, _), tr in zip(blocks, translated)
                        ]
                        display_out = f"{safe_stem}_Tamil.srt"
                        out_path = os.path.join(
                            DOWNLOAD_DIR, f"{safe_stem}_{message.id}_Tamil.srt"
                        )
                        write_srt_file(
                            tamil_blocks,
                            out_path,
                            watermark=get_user_watermark(user_id),
                        )
                        elapsed_s = time.time() - job_start
                        caption = (
                            f"📄 **{display_out}**\n"
                            f"Tamil Subtitles ({detected_lang.upper()} → TA, {source_method}) · "
                            f"`{len(tamil_blocks)}` lines · `{elapsed_s:.1f}s`"
                        )

                    await safe_edit(status, "📤 **Uploading subtitle file...**")
                    await _reply_document_with_retry(
                        message,
                        document=out_path,
                        file_name=display_out,
                        caption=caption,
                        progress=progress_bar,
                        progress_args=(
                            status,
                            "📤 **Uploading subtitle file...**",
                            time.time(),
                            {"time": 0.0},
                        ),
                    )
                    succeeded = True
                    completed_count += 1
                except Exception as e:
                    await safe_edit(status, f"❌ **Conversion failed**\n{_friendly_error(e)}")
                finally:
                    for p in (dl_path, audio_path, extracted_srt, out_path):
                        if p and os.path.exists(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass
                    if succeeded:
                        try:
                            await status.delete()
                        except RPCError:
                            pass
        finally:
            active_jobs.discard(job_key)
            queued_count = max(0, queued_count - 1)

    @app.on_message(
        filters.private
        & (
            filters.document
            | filters.video
            | filters.audio
            | filters.voice
            | filters.video_note
        )
    )
    async def media_handler(client, message):
        if message.date and message.date.timestamp() < bot_start_time:
            return
        if message.from_user is None:
            return
        uid = message.from_user.id
        if not is_authorized(uid):
            await message.reply_text("❌ You are not authorised to use this bot.")
            return

        if message.document:
            mime = (message.document.mime_type or "").lower()
            fname = (message.document.file_name or "").lower()
            is_sub = fname.endswith((".srt", ".ass", ".ssa", ".vtt")) or mime in {
                "text/plain",
                "text/x-srt",
                "application/x-subrip",
                "text/vtt",
            }
            if not mime.startswith(("video/", "audio/")) and not is_sub:
                await message.reply_text(
                    "❌ **Unsupported file format.**\n"
                    "Please send a video, audio, voice note, or `.srt` / `.ass` / `.vtt` subtitle file."
                )
                return

        raw_name, ext = _resolve_media_filename(message)
        pref = get_user_mode(uid)

        # Subtitle files (.srt / .ass / .ssa / .vtt) automatically translate to Tamil
        if ext in {"srt", "ass", "ssa", "vtt"}:
            await _process_media_message(message, "tamil")
            return

        # For media files, if user prefers direct mode or asks per file
        if pref in {"tamil", "ass"}:
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "🇮🇳 Translated Tamil Sub (.srt)", callback_data="pick_tamil"
                        )
                    ],
                    [
                        InlineKeyboardButton(
                            "🇬🇧 English Styled Sub (.ass)", callback_data="pick_ass"
                        )
                    ],
                    [InlineKeyboardButton("✖️ Cancel", callback_data="pick_cancel")],
                ]
            )
            await message.reply_text(
                f"🎬 **Media received:** `{raw_name}`\n🎯 **What subtitle do you want?**",
                reply_markup=keyboard,
                reply_to_message_id=message.id,
            )
        else:
            keyboard = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "🇮🇳 Translated Tamil Sub (.srt)", callback_data="pick_tamil"
                        )
                    ],
                    [
                        InlineKeyboardButton(
                            "🇬🇧 English Styled Sub (.ass)", callback_data="pick_ass"
                        )
                    ],
                    [InlineKeyboardButton("✖️ Cancel", callback_data="pick_cancel")],
                ]
            )
            await message.reply_text(
                f"🎬 **Media received:** `{raw_name}`\n🎯 **What subtitle do you want?**",
                reply_markup=keyboard,
                reply_to_message_id=message.id,
            )

    return app


async def run_bot() -> None:
    """Start Pyrogram client, register commands, and wait until cancelled."""
    global bot_start_time
    app = create_bot()
    await app.start()
    bot_start_time = time.time()

    await app.set_bot_commands(
        [
            BotCommand("start", "Main menu & active mode"),
            BotCommand("mode", "Switch default output mode"),
            BotCommand("settings", "Subtitle rules & intro credit"),
            BotCommand("speed", "View cloud engine & speed"),
            BotCommand("status", "Check queue & bot uptime"),
            BotCommand("help", "How to use this bot"),
            BotCommand("about", "Bot & developer info"),
        ]
    )
    print("🤖 SRM Online Subtitle Bot is live!")
    try:
        await asyncio.Event().wait()
    finally:
        await app.stop()
