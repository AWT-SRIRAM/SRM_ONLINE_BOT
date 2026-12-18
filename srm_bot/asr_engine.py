"""Cloud (Groq Whisper / Deepgram) and optional local (faster-whisper) ASR engine."""

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import aiohttp

from .config import (
    ASR_BACKEND,
    ASR_PROVIDER_ORDER,
    CACHE_DIR,
    DEEPGRAM_API_KEY,
    DEEPGRAM_MODEL,
    ENABLE_LOCAL_WHISPER,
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
_last_asr_status = ""
_last_deepgram_arch = "latest"
_last_deepgram_spk = 0
_last_deepgram_turns = 0


def _record_deepgram_minutes(duration_sec: float) -> float:
    """Track cumulative Deepgram audio minutes processed to monitor $200 credit runway."""
    if duration_sec <= 0:
        return 0.0
    try:
        cache_root = Path(CACHE_DIR)
        cache_root.mkdir(parents=True, exist_ok=True)
        meter_path = cache_root / "deepgram_minutes.json"
        total_min = 0.0
        if meter_path.exists():
            total_min = float(json.loads(meter_path.read_text(encoding="utf-8")).get("total_minutes", 0.0))
        total_min += duration_sec / 60.0
        meter_path.write_text(json.dumps({"total_minutes": round(total_min, 2)}), encoding="utf-8")
        if total_min >= 25000.0:
            logging.getLogger(__name__).warning(
                "Deepgram cumulative usage reached %.1f mins (~$157+ of $200 credit).", total_min
            )
        return round(total_min, 1)
    except Exception:
        return 0.0


def _summarize_diarization(words: list[WordItem]) -> tuple[int, int]:
    """Return (unique_speaker_count, speaker_turn_count) from parsed WordItems."""
    speakers = {w.speaker for w in words if w.speaker is not None}
    turns = 0
    prev_spk = None
    for w in words:
        if w.speaker is None:
            continue
        if prev_spk is not None and w.speaker != prev_spk:
            turns += 1
        prev_spk = w.speaker
    return len(speakers), turns


def get_last_asr_status() -> str:
    """Return human-readable status of the most recent transcribe_audio() call."""
    return _last_asr_status or f"ASR: {ASR_BACKEND}"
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
        "diarize_model": "latest",
    }
    if language:
        params["language"] = "en-US" if language.lower() == "en" else language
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
            speaker=w.get("speaker"),
        )
        for w in raw_words
        if (w.get("punctuated_word") or w.get("word", "")).strip()
    ]
    global _last_deepgram_arch, _last_deepgram_spk, _last_deepgram_turns
    _last_deepgram_arch = (
        data.get("metadata", {}).get("diarize_info", {}).get("arch")
        or "latest"
    )
    _last_deepgram_spk, _last_deepgram_turns = _summarize_diarization(words)
    dg_dur = float(data.get("metadata", {}).get("duration") or (words[-1].end if words else 0.0))
    _record_deepgram_minutes(dg_dur)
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


def _build_speech_mask_8k(pcm_bytes: bytes) -> list[bool]:
    frame_samples = 160  # 20 ms at 8000 Hz
    total_samples = len(pcm_bytes) // 2
    num_frames = total_samples // frame_samples
    if num_frames < 10:
        return []
    frame_rms: list[float] = []
    for f in range(num_frames):
        base = f * frame_samples * 2
        samples = struct.unpack_from(f"<{frame_samples}h", pcm_bytes, base)
        sum_sq = sum((s / 32768.0) ** 2 for s in samples)
        frame_rms.append(math.sqrt(sum_sq / frame_samples))
    non_zero = sorted(v for v in frame_rms if v > 0.0001)
    noise_floor = non_zero[min(len(non_zero) - 1, int(len(non_zero) * 0.20))] if non_zero else 0.0
    threshold = max(noise_floor * 1.65, 0.0045)
    raw = [v >= threshold for v in frame_rms]
    bridged = list(raw)
    for i in range(1, num_frames - 1):
        if not raw[i] and raw[i - 1] and raw[i + 1]:
            bridged[i] = True
    mask = [False] * num_frames
    for i, active in enumerate(bridged):
        if active:
            for j in range(max(0, i - 1), min(num_frames, i + 7)):
                mask[j] = True
    return mask


def _extract_vad_mask_sync(audio_path: str) -> list[bool]:
    fd, pcm_path = tempfile.mkstemp(suffix=".pcm")
    os.close(fd)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                audio_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "8000",
                "-af",
                "highpass=f=300,lowpass=f=3400",
                "-f",
                "s16le",
                pcm_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=45,
            check=False,
        )
        if os.path.exists(pcm_path) and os.path.getsize(pcm_path) > 0:
            with open(pcm_path, "rb") as f:
                return _build_speech_mask_8k(f.read())
    except Exception:
        pass
    finally:
        if os.path.exists(pcm_path):
            try:
                os.remove(pcm_path)
            except OSError:
                pass
    return []


def align_segments_with_vad(segments: list[SegmentItem], mask: list[bool]) -> list[SegmentItem]:
    if not mask or not segments:
        return segments
    frame_sec = 0.020
    last_idx = len(mask) - 1
    out: list[SegmentItem] = []
    for seg in segments:
        if not seg.words:
            out.append(seg)
            continue
        words = [WordItem(w.word, w.start, w.end) for w in seg.words]
        # Pass 1: Collapse linear-split / stretched-silence runs
        idx = 0
        while idx < len(words):
            d0 = words[idx].end - words[idx].start
            f0 = min(last_idx, max(0, int(words[idx].start / frame_sec)))
            is_linear = (
                idx + 1 < len(words)
                and d0 > 1.2
                and (words[idx + 1].end - words[idx + 1].start) > 1.2
                and (words[idx + 1].start - words[idx].end) <= 0.35
            )
            is_stretched = d0 > 1.5 and not mask[f0]
            if not is_linear and not is_stretched:
                idx += 1
                continue
            end_run = idx
            while end_run + 1 < len(words):
                nxt = words[end_run + 1]
                f_nxt = min(last_idx, max(0, int(nxt.start / frame_sec)))
                if (nxt.start - words[end_run].end) <= 0.35 and ((nxt.end - nxt.start) > 1.2 or not mask[f_nxt]):
                    end_run += 1
                else:
                    break
            span_start = words[idx].start
            span_end = words[end_run].end
            count = end_run - idx + 1
            f_from = min(last_idx, max(0, int(span_start / frame_sec)))
            f_to = min(last_idx, max(f_from, int(span_end / frame_sec)))
            last_speech = next((f for f in range(f_to, f_from - 1, -1) if mask[f]), -1)
            if last_speech >= 0:
                first_speech = last_speech
                silent_run = 0
                for f in range(last_speech, f_from - 1, -1):
                    if mask[f]:
                        first_speech = f
                        silent_run = 0
                    else:
                        silent_run += 1
                        if silent_run > 15:
                            break
                b_start = max(span_start, first_speech * frame_sec)
                b_end = max(b_start + 0.25 * count, min(span_end, last_speech * frame_sec + 0.12))
            else:
                b_end = span_end
                b_start = max(span_start, b_end - min(span_end - span_start, count * 0.38))
            word_dur = max(0.18, min(0.42, (b_end - b_start) / count))
            packed_start = max(span_start, b_end - count * word_dur)
            for k in range(idx, end_run + 1):
                s = packed_start + (k - idx) * word_dur
                words[k] = WordItem(words[k].word, s, s + word_dur)
            idx = end_run + 1

        # Pass 2: Onset & trailing-silence alignment
        for i, w in enumerate(words):
            prev_end = words[i - 1].end if i > 0 else 0.0
            is_onset = i == 0 or (w.start - prev_end) > 0.22
            new_start = w.start
            if is_onset:
                f_start = min(last_idx, max(0, int(w.start / frame_sec)))
                if not mask[f_start]:
                    f_limit = min(last_idx, max(f_start, int(min(w.end - 0.06, w.start + 2.00) / frame_sec)))
                    found = next((f for f in range(f_start, f_limit + 1) if mask[f]), -1)
                    if found >= 0:
                        new_start = max(prev_end + 0.02, found * frame_sec)
            next_start = words[i + 1].start if i + 1 < len(words) else float("inf")
            is_end = i + 1 == len(words) or (next_start - w.end) > 0.30
            new_end = w.end
            if is_end and (w.end - new_start) > 0.25:
                f_end = min(last_idx, max(0, int(w.end / frame_sec)))
                f_min = min(f_end, max(0, int((new_start + 0.08) / frame_sec)))
                last_active = next((f for f in range(f_end, f_min - 1, -1) if mask[f]), -1)
                if last_active >= 0 and (w.end - last_active * frame_sec) > 0.25:
                    new_end = min(w.end, last_active * frame_sec + 0.12)
            words[i] = WordItem(w.word, new_start, max(new_end, new_start + 0.06))

        out.append(SegmentItem(text=seg.text, start=words[0].start, end=words[-1].end, words=words))
    return out


async def transcribe_audio(
    audio_path: str, language: str | None = None
) -> tuple[list[SegmentItem], str]:
    """Transcribe audio using configured backend with resilient fallback and VAD alignment."""
    global _last_asr_status
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        raise RuntimeError("Extracted audio file is empty. Please try another media file.")

    failures: list[str] = []
    segments: list[SegmentItem] = []
    detected = language or "en"
    chosen_tag = ""

    for provider in ASR_PROVIDER_ORDER:
        try:
            if provider == "deepgram":
                if not DEEPGRAM_API_KEY:
                    raise RuntimeError("no DEEPGRAM_API_KEY")
                segments, detected = await _transcribe_deepgram(audio_path, language)
                chosen_tag = (
                    f"deepgram (diarize={_last_deepgram_arch}, "
                    f"spk={_last_deepgram_spk}, turns={_last_deepgram_turns})"
                )
            elif provider == "groq":
                if not GROQ_API_KEY:
                    raise RuntimeError("no GROQ_API_KEY")
                segments, detected = await _transcribe_groq(audio_path, language)
                chosen_tag = "groq"
            elif provider == "local" and ENABLE_LOCAL_WHISPER:
                segments, detected = await asyncio.to_thread(_transcribe_local_sync, audio_path, language)
                chosen_tag = f"local-whisper ({LOCAL_WHISPER_MODEL}-int8)"
            else:
                continue

            if segments:
                break
            raise RuntimeError("returned 0 segments")
        except Exception as exc:
            short_err = str(exc).replace("\n", " ")[:90]
            failures.append(f"{provider}={short_err}")
            segments = []

    if not segments:
        raise RuntimeError(f"All ASR providers failed: {' | '.join(failures)}")

    _last_asr_status = (
        f"ASR: {chosen_tag} [fallback: {'; '.join(failures)}]"
        if failures
        else f"ASR: {chosen_tag}"
    )

    vad_mask = await asyncio.to_thread(_extract_vad_mask_sync, audio_path)
    if vad_mask and segments:
        segments = align_segments_with_vad(segments, vad_mask)
    return segments, detected
