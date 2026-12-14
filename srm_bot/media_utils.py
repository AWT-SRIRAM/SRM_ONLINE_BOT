"""Async FFmpeg / FFprobe media extraction and chunking utilities."""

import asyncio
import json
import os


async def _run_subprocess(*args: str) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    return proc.returncode or 0, stdout, stderr


async def _probe_streams(input_file: str, stream_type: str) -> list[dict]:
    code, stdout, _ = await _run_subprocess(
        "ffprobe",
        "-v", "error",
        "-select_streams", stream_type,
        "-show_entries", "stream=index,codec_name:stream_tags=language,title",
        "-of", "json",
        input_file,
    )
    if code != 0 or not stdout:
        return []
    try:
        return json.loads(stdout.decode("utf-8", errors="replace")).get("streams", [])
    except Exception:
        return []


async def extract_embedded_subtitle_smart(input_file: str, output_srt: str) -> bool:
    """Scan embedded subtitle streams and extract an English text track (>100 lines)."""
    streams = await _probe_streams(input_file, "s")
    if not streams:
        return False

    bitmap_codecs = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"}
    candidates = []
    for pos, s in enumerate(streams):
        if s.get("codec_name", "") in bitmap_codecs:
            continue
        tags = {k.lower(): str(v).lower() for k, v in (s.get("tags") or {}).items()}
        lang = tags.get("language", "")
        title = tags.get("title", "")
        is_eng = lang in {"eng", "en", "english"} or "eng" in title
        candidates.append((0 if is_eng else 1, pos))

    candidates.sort()
    for _, pos in candidates:
        temp_srt = f"{output_srt}.{pos}.tmp.srt"
        code, _, _ = await _run_subprocess(
            "ffmpeg", "-y", "-i", input_file, "-map", f"0:s:{pos}", temp_srt
        )
        if code == 0 and os.path.exists(temp_srt):
            try:
                with open(temp_srt, "r", encoding="utf-8-sig", errors="replace") as f:
                    lines = [ln for ln in f.read().splitlines() if ln.strip()]
                if len(lines) > 100:
                    os.replace(temp_srt, output_srt)
                    return True
            finally:
                if os.path.exists(temp_srt):
                    os.remove(temp_srt)
    return False


async def extract_best_audio_track(
    input_file: str,
    output_path: str,
    prefer_english: bool = True,
    as_mp3: bool = True,
) -> str:
    """Extract best audio track as 16kHz mono MP3 (small for API) or PCM WAV."""
    streams = await _probe_streams(input_file, "a")
    map_spec = "0:a:0"
    if streams and prefer_english:
        for pos, s in enumerate(streams):
            tags = {k.lower(): str(v).lower() for k, v in (s.get("tags") or {}).items()}
            lang = tags.get("language", "")
            title = tags.get("title", "")
            if lang in {"eng", "en", "english"} or "english" in title:
                map_spec = f"0:a:{pos}"
                break

    cmd = [
        "ffmpeg", "-y", "-i", input_file,
        "-map", map_spec,
        "-vn",
        "-af", "volume=2.5",
        "-ar", "16000",
        "-ac", "1",
    ]
    if as_mp3:
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "48k", output_path])
    else:
        cmd.extend(["-c:a", "pcm_s16le", output_path])

    code, _, stderr = await _run_subprocess(*cmd)
    if code != 0 or not os.path.exists(output_path):
        raise RuntimeError(
            f"FFmpeg audio extraction failed: {stderr.decode('utf-8', errors='replace')[-400:]}"
        )
    return output_path


async def get_audio_duration(audio_path: str) -> float:
    """Return audio duration in seconds via ffprobe."""
    code, stdout, _ = await _run_subprocess(
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
    )
    if code == 0 and stdout:
        try:
            return float(stdout.decode().strip())
        except ValueError:
            pass
    return 0.0


async def split_audio_if_needed(
    audio_path: str, max_bytes: int = 24 * 1024 * 1024, chunk_seconds: int = 2400
) -> list[tuple[str, float]]:
    """Split audio into chunks if file exceeds max_bytes. Returns [(path, offset_sec), ...]."""
    if os.path.getsize(audio_path) <= max_bytes:
        return [(audio_path, 0.0)]

    base, ext = os.path.splitext(audio_path)
    pattern = f"{base}_part_%03d{ext}"
    code, _, stderr = await _run_subprocess(
        "ffmpeg", "-y", "-i", audio_path,
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-c", "copy",
        pattern,
    )
    if code != 0:
        raise RuntimeError(
            f"FFmpeg audio split failed: {stderr.decode('utf-8', errors='replace')[-400:]}"
        )

    chunks = []
    idx = 0
    offset = 0.0
    while True:
        part_path = f"{base}_part_{idx:03d}{ext}"
        if not os.path.exists(part_path):
            break
        dur = await get_audio_duration(part_path)
        chunks.append((part_path, offset))
        offset += dur
        idx += 1

    if not chunks:
        return [(audio_path, 0.0)]
    return chunks
