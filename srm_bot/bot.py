"""Unified Pyrogram Telegram Bot (English Styled .ASS + Tamil .SRT)."""

import asyncio
import math
import os
import re
import sys
import time
from pyrogram import Client, filters
from pyrogram.errors import MessageNotModified, RPCError
from pyrogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)

from .asr_engine import transcribe_audio
from .config import (
    ALLOWED_USERS,
    API_HASH,
    API_ID,
    ASR_BACKEND,
    BOT_TOKEN,
    DEFAULT_MODE,
    DOWNLOAD_DIR,
    GROQ_WHISPER_MODEL,
    MAX_CHARS_PER_LINE,
    MAX_CPS,
    MAX_DURATION,
    MIN_DURATION,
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

processing_lock = asyncio.Lock()
bot_start_time = time.time()

# Per-user output mode preference ("tamil" or "ass")
user_modes: dict[int, str] = {}


def get_user_mode(user_id: int) -> str:
    return user_modes.get(user_id, DEFAULT_MODE)


def format_eta(seconds: float) -> str:
    if seconds <= 0 or math.isinf(seconds):
        return "00s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s" if h > 0 else f"{m:02d}m {s:02d}s"


def simple_progress(percent: int, length: int = 10) -> str:
    filled = int(length * percent // 100)
    return "█" * filled + "░" * (length - filled)


async def safe_edit(message, text: str, reply_markup=None) -> None:
    try:
        await message.edit_text(text, reply_markup=reply_markup)
    except MessageNotModified:
        pass
    except Exception:
        pass


async def progress_bar(current, total, status_msg, action_text, start_time, last_ref):
    now = time.time()
    if now - last_ref["time"] < 2.0 and current != total:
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


def get_start_keyboard(user_id: int) -> InlineKeyboardMarkup:
    mode = get_user_mode(user_id)
    mode_label = "🇮🇳 Mode: Tamil (.srt)" if mode == "tamil" else "🇬🇧 Mode: English (.ass)"
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton(mode_label, callback_data="toggle_mode")],
            [
                InlineKeyboardButton("⚡ Speed & Engine", callback_data="menu_speed"),
                InlineKeyboardButton("⚙️ Formatting", callback_data="menu_settings"),
            ],
            [
                InlineKeyboardButton("📖 How to Use", callback_data="menu_help"),
                InlineKeyboardButton("ℹ️ About", callback_data="menu_about"),
            ],
        ]
    )


def get_back_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("🔙 Back to Main Menu", callback_data="menu_start")]]
    )


def build_start_text(user_id: int) -> str:
    mode = get_user_mode(user_id)
    mode_desc = (
        "**Tamil Subtitles (`.srt`)** — Extract/Transcribe + Translate to Tamil"
        if mode == "tamil"
        else "**English Styled Subtitles (`.ass`)** — Transcribe English + ASS Styling"
    )
    return (
        "👋 **Welcome to SRM ONLINE SUBTITLE BOT!**\n\n"
        "Running **24/7 Cloud Edition** (combines `SRM_AUTOSUB_BOT` + `SRM_TAMIL_SUB`).\n\n"
        f"🎯 **Active Mode:** {mode_desc}\n\n"
        "📤 **Send me any video, audio, voice note, or `.srt`/`.ass` subtitle file!**\n"
        "Use the button below or `/mode` to switch between **English (.ass)** and **Tamil (.srt)**."
    )


def create_bot() -> Client:
    if not API_ID or not API_HASH or not BOT_TOKEN:
        sys.exit(
            "❌ Missing API_ID, API_HASH, or BOT_TOKEN environment variables."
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
        await message.reply_text(
            build_start_text(uid), reply_markup=get_start_keyboard(uid)
        )

    @app.on_message(filters.private & filters.command("mode"))
    async def mode_handler(client, message):
        uid = message.from_user.id if message.from_user else 0
        new_mode = "ass" if get_user_mode(uid) == "tamil" else "tamil"
        user_modes[uid] = new_mode
        await message.reply_text(
            build_start_text(uid), reply_markup=get_start_keyboard(uid)
        )

    @app.on_message(filters.private & filters.command("speed"))
    async def speed_handler(client, message):
        if ASR_BACKEND == "groq":
            asr_info = f"Groq Cloud (`{GROQ_WHISPER_MODEL}`)"
        elif ASR_BACKEND == "deepgram":
            asr_info = "Deepgram Cloud (`nova-2`)"
        else:
            asr_info = "Local CPU (`faster-whisper`)"

        if TRANSLATE_BACKEND == "groq":
            trans_info = "Groq LLM + Google Fallback"
        elif TRANSLATE_BACKEND == "nllb":
            trans_info = "NLLB-200 (HF Inference API) + Google Fallback"
        else:
            trans_info = "Google Translate (Free)"
        await message.reply_text(
            f"⚡ **Cloud Engine & Speed**\n\n"
            f"• **Hosting:** `24/7 Online Mode`\n"
            f"• **ASR Engine:** {asr_info}\n"
            f"• **Tamil Translator:** {trans_info}\n"
            f"• **Smart Fast-Track:** Extracts embedded English subs directly when present",
            reply_markup=get_back_keyboard(),
        )

    @app.on_message(filters.private & filters.command("settings"))
    async def settings_handler(client, message):
        await message.reply_text(
            f"⚙️ **Subtitle Formatting Rules**\n\n"
            f"• **Max Chars/Line:** `{MAX_CHARS_PER_LINE}`\n"
            f"• **Max Lines/Block:** `2 lines`\n"
            f"• **Reading Speed:** `{MAX_CPS} CPS`\n"
            f"• **Duration Range:** `{MIN_DURATION}s – {MAX_DURATION}s`\n"
            f"• **English Style:** `Default 23pt Bold, #FFFFFF, Outline 2 (#000000 @ 204), Shadow 2 (@ 140) (.ass)`\n"
            f"• **Tamil Output:** `UTF-8 BOM (.srt)`",
            reply_markup=get_back_keyboard(),
        )

    @app.on_message(filters.private & filters.command("help"))
    async def help_handler(client, message):
        await message.reply_text(
            "📖 **How to Use**\n\n"
            "1️⃣ Choose output mode with `/mode` (**Tamil `.srt`** or **English `.ass`**).\n"
            "2️⃣ Send a **video**, **audio**, **voice note**, or **`.srt`/`.ass`** file.\n"
            "3️⃣ Wait while I extract/transcribe/translate and send your subtitle file!",
            reply_markup=get_back_keyboard(),
        )

    @app.on_message(filters.private & filters.command("about"))
    async def about_handler(client, message):
        await message.reply_text(
            "ℹ️ **About SRM Online Subtitle Bot**\n\n"
            "Unified 24/7 cloud version of:\n"
            "• `SRM_AUTOSUB_BOT` (English Styled `.ass`)\n"
            "• `SRM_TAMIL_SUB` (Multi-language → Tamil `.srt`)\n\n"
            "**Original Developer:** SRIRAM S",
            reply_markup=get_back_keyboard(),
        )

    @app.on_callback_query()
    async def callback_handler(client, cb: CallbackQuery):
        uid = cb.from_user.id if cb.from_user else 0
        data = cb.data
        await cb.answer()

        if data == "toggle_mode":
            new_mode = "ass" if get_user_mode(uid) == "tamil" else "tamil"
            user_modes[uid] = new_mode
            await safe_edit(
                cb.message, build_start_text(uid), reply_markup=get_start_keyboard(uid)
            )
        elif data == "menu_start":
            await safe_edit(
                cb.message, build_start_text(uid), reply_markup=get_start_keyboard(uid)
            )
        elif data == "menu_speed":
            await speed_handler(client, cb.message)
        elif data == "menu_settings":
            await settings_handler(client, cb.message)
        elif data == "menu_help":
            await help_handler(client, cb.message)
        elif data == "menu_about":
            await about_handler(client, cb.message)
        elif data in {"pick_tamil", "pick_ass"}:
            media_msg = cb.message.reply_to_message
            if not media_msg:
                await safe_edit(
                    cb.message, "❌ **Original media message not found. Please send the file again.**"
                )
                return
            chosen_mode = "tamil" if data == "pick_tamil" else "ass"
            await _process_media_message(media_msg, chosen_mode, status_msg=cb.message)

    async def _process_media_message(message, mode: str, status_msg=None):
        raw_name = getattr(
            message.document or message.video or message.audio or message.voice,
            "file_name",
            "media.mp4",
        ) or "media.mp4"
        raw_name = os.path.basename(raw_name)
        ext = raw_name.rsplit(".", 1)[-1].lower() if "." in raw_name else "mp4"

        status = status_msg or await message.reply_text("⏳ **Queued...**")
        if status_msg:
            await safe_edit(status, "⏳ **Queued...**")

        async with processing_lock:
            dl_path = audio_path = extracted_srt = out_path = None
            try:
                clean_name = re.sub(r"[^\w\.-]", "_", raw_name)
                dl_path = os.path.join(DOWNLOAD_DIR, f"{message.id}_{clean_name}")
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

                blocks: list[tuple[float, float, str]] = []
                detected_lang = "en"

                if ext in {"srt", "ass"}:
                    blocks = parse_srt(dl_path) if ext == "srt" else parse_ass(dl_path)
                    sample = " ".join(b[2] for b in blocks[:20])
                    detected_lang = detect_subtitle_language(sample)
                    await safe_edit(
                        status,
                        f"📄 **Parsed {ext.upper()}** (detected: `{detected_lang.upper()}`)",
                    )
                else:
                    if mode == "tamil":
                        extracted_srt = os.path.join(
                            DOWNLOAD_DIR, f"extracted_{message.id}.srt"
                        )
                        await safe_edit(status, "🔍 **Scanning embedded subtitles...**")
                        if await extract_embedded_subtitle_smart(dl_path, extracted_srt):
                            blocks = parse_srt(extracted_srt)
                            detected_lang = "en"
                            await safe_edit(
                                status,
                                f"✅ **Found English subtitle track ({len(blocks)} lines).**",
                            )

                    if not blocks:
                        use_mp3 = ASR_BACKEND in {"groq", "deepgram"}
                        audio_ext = "mp3" if use_mp3 else "wav"
                        audio_path = os.path.join(
                            DOWNLOAD_DIR, f"audio_{message.id}.{audio_ext}"
                        )
                        await safe_edit(status, "🎧 **Extracting audio stream...**")
                        await extract_best_audio_track(
                            dl_path,
                            audio_path,
                            prefer_english=(mode == "ass"),
                            as_mp3=use_mp3,
                        )

                        await safe_edit(status, "🎤 **Transcribing speech...**")
                        segments, detected_lang = await transcribe_audio(
                            audio_path,
                            language="en" if mode == "ass" else None,
                        )
                        await safe_edit(status, "📝 **Formatting timings & lines...**")
                        raw_blocks = create_balanced_blocks(
                            segments, max_chars_per_line=MAX_CHARS_PER_LINE
                        )
                        blocks = apply_timing_rules(raw_blocks)

                if not blocks:
                    await safe_edit(status, "⚠️ **No speech or subtitle text detected.**")
                    return

                base = os.path.splitext(raw_name)[0]

                if mode == "ass":
                    out_path = os.path.join(DOWNLOAD_DIR, f"{base}_{message.id}.ass")
                    write_ass_file(blocks, out_path)
                    caption = f"📄 **{base}.ass** (Styled English ASS)"
                else:
                    texts = [t for _, _, t in blocks]

                    async def _on_trans_progress(pct: int) -> None:
                        await safe_edit(
                            status,
                            f"🌐 **Translating to Tamil ({detected_lang.upper()}→TA)...**\n"
                            f"`[{simple_progress(pct)}] {pct}%`",
                        )

                    translated = await translate_to_tamil(
                        texts, detected_lang, progress_cb=_on_trans_progress
                    )
                    tamil_blocks = [
                        (s, e, tr) for (s, e, _), tr in zip(blocks, translated)
                    ]
                    out_path = os.path.join(
                        DOWNLOAD_DIR, f"{base}_{message.id}_Tamil.srt"
                    )
                    write_srt_file(tamil_blocks, out_path, watermark=True)
                    caption = f"📄 **{base}_Tamil.srt** (Tamil Subtitles)"

                await safe_edit(status, "📤 **Uploading subtitle file...**")
                await message.reply_document(
                    document=out_path,
                    caption=caption,
                    progress=progress_bar,
                    progress_args=(
                        status,
                        "📤 **Uploading subtitle file...**",
                        time.time(),
                        {"time": 0.0},
                    ),
                )
            except Exception as e:
                await safe_edit(status, f"❌ **Error:** `{str(e)[:400]}`")
            finally:
                for p in (dl_path, audio_path, extracted_srt, out_path):
                    if p and os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                try:
                    await status.delete()
                except RPCError:
                    pass

    @app.on_message(
        filters.private
        & (filters.document | filters.video | filters.audio | filters.voice)
    )
    async def media_handler(client, message):
        if message.date and message.date.timestamp() < bot_start_time:
            return
        if message.from_user is None:
            return
        uid = message.from_user.id
        if ALLOWED_USERS and uid not in ALLOWED_USERS:
            await message.reply_text("❌ You are not authorised to use this bot.")
            return

        if message.document:
            mime = message.document.mime_type or ""
            fname = (message.document.file_name or "").lower()
            is_sub = fname.endswith((".srt", ".ass")) or mime in {
                "text/plain",
                "text/x-srt",
                "application/x-subrip",
                "text/vtt",
            }
            if not mime.startswith(("video/", "audio/")) and not is_sub:
                await message.reply_text(
                    "❌ Unsupported file. Send a video, audio, or `.srt`/`.ass` file."
                )
                return

        raw_name = getattr(
            message.document or message.video or message.audio or message.voice,
            "file_name",
            "media.mp4",
        ) or "media.mp4"
        ext = raw_name.rsplit(".", 1)[-1].lower() if "." in raw_name else ""

        # Subtitle files (.srt / .ass) automatically translate to Tamil
        if ext in {"srt", "ass"}:
            await _process_media_message(message, "tamil")
            return

        # Audio / Video files ask the user which output format they want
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
            ]
        )
        await message.reply_text(
            "🎯 **What subtitle do you want?**",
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
            BotCommand("mode", "Switch Tamil (.srt) / English (.ass)"),
            BotCommand("speed", "View cloud engine & speed"),
            BotCommand("settings", "View subtitle formatting rules"),
            BotCommand("help", "How to use this bot"),
            BotCommand("about", "Bot & developer info"),
        ]
    )
    print("🤖 SRM Online Subtitle Bot is live!")
    try:
        await asyncio.Event().wait()
    finally:
        await app.stop()
