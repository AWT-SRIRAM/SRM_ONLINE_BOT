"""Cloud (Groq Whisper / Deepgram) and optional local (faster-whisper) ASR engine."""

import asyncio
import os
import aiohttp

from .config import (
    ASR_BACKEND,
    DEEPGRAM_API_KEY,
    DEEPGRAM_MODEL,
    GROQ_API_KEY,
    GROQ_WHISPER_MODEL,
    LOCAL_WHISPER_MODEL,
)
from .media_utils import split_audio_if_needed
from .subtitle_utils import SegmentItem, WordItem

GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEEPGRAM_LISTEN_URL = "https://api.deepgram.com/v1/listen"

_LANG_NAME_TO_CODE = {
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "mandarin": "zh",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "russian": "ru",
    "arabic": "ar",
    "hindi": "hi",
    "tamil": "ta",
    "telugu": "te",
    "malayalam": "ml",
    "kannada": "kn",
}

_local_whisper_model = None
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def _normalize_lang(lang: str | None) -> str:
    if not lang:
        return "en"
    low = lang.strip().lower()
    if len(low) == 2:
        return low
    return _LANG_NAME_TO_CODE.get(low, low[:2])


async def _transcribe_groq_chunk(
    session: aiohttp.ClientSession,
    chunk_path: str,
    offset: float,
    language: str | None,
) -> tuple[list[SegmentItem], str]:
    last_error = "Groq transcription failed"
    for attempt in range(3):
        form = aiohttp.FormData()
        form.add_field("model", GROQ_WHISPER_MODEL)
        form.add_field("response_format", "verbose_json")
        form.add_field("timestamp_granularities[]", "word")
        form.add_field("timestamp_granularities[]", "segment")
        form.add_field("temperature", "0")
        if language:
            form.add_field("language", language)

        try:
            with open(chunk_path, "rb") as f:
                form.add_field(
                    "file",
                    f,
                    filename=os.path.basename(chunk_path),
                    content_type="audio/mpeg",
                )
                headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
                async with session.post(
                    GROQ_TRANSCRIBE_URL, data=form, headers=headers
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        break
                    body = await resp.text()
                    last_error = f"Groq API error ({resp.status}): {body[:260]}"
                    if resp.status in _RETRYABLE_STATUSES and attempt < 2:
                        retry_after = resp.headers.get("Retry-After")
                        delay = (
                            min(float(retry_after), 20.0)
                            if retry_after and retry_after.replace(".", "", 1).isdigit()
                            else (2.5 * (attempt + 1))
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise RuntimeError(last_error)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_error = f"Groq connection error: {exc}"
            if attempt < 2:
                await asyncio.sleep(2.5 * (attempt + 1))
                continue
            raise RuntimeError(last_error) from exc
    else:
        raise RuntimeError(last_error)

    detected = _normalize_lang(data.get("language") or language)
    raw_words = data.get("words") or []
    raw_segments = data.get("segments") or []

    if raw_words:
        words = [
            WordItem(
                word=w.get("word", ""),
                start=float(w.get("start", 0.0)) + offset,
                end=float(w.get("end", 0.0)) + offset,
            )
            for w in raw_words
            if w.get("word", "").strip()
        ]
        if words:
            return [
                SegmentItem(
                    text=data.get("text", ""),
                    start=words[0].start,
                    end=words[-1].end,
                    words=words,
                )
            ], detected

    segments = []
    for seg in raw_segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        segments.append(
            SegmentItem(
                text=text,
                start=float(seg.get("start", 0.0)) + offset,
                end=float(seg.get("end", 0.0)) + offset,
                words=[],
            )
        )
    return segments, detected


async def _transcribe_groq(
    audio_path: str, language: str | None = None
) -> tuple[list[SegmentItem], str]:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add GROQ_API_KEY to your environment variables "
            "(free at https://console.groq.com) or configure DEEPGRAM_API_KEY."
        )

    chunks = await split_audio_if_needed(audio_path)
    all_segments: list[SegmentItem] = []
    detected_lang = language or "en"
    timeout = aiohttp.ClientTimeout(total=300)

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for idx, (chunk_path, offset) in enumerate(chunks):
                segs, lang = await _transcribe_groq_chunk(
                    session, chunk_path, offset, language
                )
                all_segments.extend(segs)
                if idx == 0 and lang:
                    detected_lang = lang
    finally:
        for chunk_path, _ in chunks:
            if chunk_path != audio_path and os.path.exists(chunk_path):
                try:
                    os.remove(chunk_path)
                except OSError:
                    pass

    return all_segments, detected_lang


def _transcribe_local_sync(
    audio_path: str, language: str | None = None
) -> tuple[list[SegmentItem], str]:
    global _local_whisper_model
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Set ASR_BACKEND=groq (recommended for free cloud) "
            "or install faster-whisper for local transcription."
        ) from exc

    if _local_whisper_model is None:
        _local_whisper_model = WhisperModel(
            LOCAL_WHISPER_MODEL, device="cpu", compute_type="int8"
        )

    raw_segs, info = _local_whisper_model.transcribe(
        audio_path,
        task="transcribe",
        language=language,
        beam_size=1,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
        vad_parameters=dict(
            threshold=0.15,
            min_speech_duration_ms=100,
            min_silence_duration_ms=300,
            speech_pad_ms=300,
        ),
    )

    segments: list[SegmentItem] = []
    for seg in raw_segs:
        words = [
            WordItem(word=w.word, start=w.start, end=w.end)
            for w in (seg.words or [])
            if w.word.strip()
        ]
        segments.append(
            SegmentItem(text=seg.text, start=seg.start, end=seg.end, words=words)
        )
    return segments, _normalize_lang(getattr(info, "language", language))


async def _transcribe_deepgram(
    audio_path: str, language: str | None = None
) -> tuple[list[SegmentItem], str]:
    if not DEEPGRAM_API_KEY:
        raise RuntimeError(
            "DEEPGRAM_API_KEY is not set. Get a free key at https://console.deepgram.com"
        )

    params = {
        "model": DEEPGRAM_MODEL,
        "smart_format": "true",
        "punctuate": "true",
        "utterances": "true",
    }
    if language:
        params["language"] = language
    else:
        params["detect_language"] = "true"

    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/mpeg",
    }
    timeout = aiohttp.ClientTimeout(total=300)
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    data = None
    last_error = "Deepgram transcription failed"
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for attempt in range(3):
            try:
                async with session.post(
                    DEEPGRAM_LISTEN_URL, params=params, headers=headers, data=audio_bytes
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        break
                    body = await resp.text()
                    last_error = f"Deepgram API error ({resp.status}): {body[:260]}"
                    if resp.status in _RETRYABLE_STATUSES and attempt < 2:
                        await asyncio.sleep(2.5 * (attempt + 1))
                        continue
                    raise RuntimeError(last_error)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_error = f"Deepgram connection error: {exc}"
                if attempt < 2:
                    await asyncio.sleep(2.5 * (attempt + 1))
                    continue
                raise RuntimeError(last_error) from exc

    if not data:
        raise RuntimeError(last_error)

    channels = data.get("results", {}).get("channels", [])
    alt = (
        channels[0]["alternatives"][0]
        if channels and channels[0].get("alternatives")
        else {}
    )
    detected = _normalize_lang(
        (channels[0].get("detected_language") if channels else None) or language
    )
    raw_words = alt.get("words") or []
    words = [
        WordItem(
            word=w.get("punctuated_word") or w.get("word", ""),
            start=float(w.get("start", 0.0)),
            end=float(w.get("end", 0.0)),
        )
        for w in raw_words
        if (w.get("punctuated_word") or w.get("word", "")).strip()
    ]
    if not words:
        return [], detected
    return [
        SegmentItem(
            text=alt.get("transcript", ""),
            start=words[0].start,
            end=words[-1].end,
            words=words,
        )
    ], detected


async def transcribe_audio(
    audio_path: str, language: str | None = None
) -> tuple[list[SegmentItem], str]:
    """Transcribe audio using configured backend with resilient fallback."""
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        raise RuntimeError("Extracted audio file is empty. Please try another media file.")

    if ASR_BACKEND == "local":
        return await asyncio.to_thread(_transcribe_local_sync, audio_path, language)
    if ASR_BACKEND == "deepgram":
        if DEEPGRAM_API_KEY:
            try:
                return await _transcribe_deepgram(audio_path, language)
            except Exception:
                if GROQ_API_KEY:
                    return await _transcribe_groq(audio_path, language)
                raise
        if GROQ_API_KEY:
            return await _transcribe_groq(audio_path, language)
        return await _transcribe_deepgram(audio_path, language)

    # Default: groq, with runtime fallback to deepgram if both keys are configured
    if GROQ_API_KEY:
        try:
            return await _transcribe_groq(audio_path, language)
        except Exception:
            if DEEPGRAM_API_KEY:
                return await _transcribe_deepgram(audio_path, language)
            raise
    if DEEPGRAM_API_KEY:
        return await _transcribe_deepgram(audio_path, language)
    return await _transcribe_groq(audio_path, language)
