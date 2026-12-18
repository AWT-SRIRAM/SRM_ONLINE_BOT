"""Async FFmpeg / FFprobe media extraction and chunking utilities."""

import asyncio
import json
import os
import re
import shutil
import time

from .config import SUBPROCESS_TIMEOUT
from .subtitle_utils import parse_srt


async def detect_scene_cuts(video_path: str) -> list[float]:
    """Detect hard camera shot-cut timestamps (seconds) via FFmpeg scene filter."""
    if not is_ffmpeg_available() or not os.path.exists(video_path):
        return []
    try:
        _, _, stderr = await _run_subprocess(
            "ffmpeg",
            "-hide_banner",
            "-i",
            video_path,
            "-an",
            "-vf",
            "scale=160:-1,select='gt(scene,0.35)',showinfo",
            "-f",
            "null",
            "-",
            timeout=25,
        )
    except Exception:
        return []
    cuts: list[float] = []
    for line in stderr.decode("utf-8", errors="replace").splitlines():
        m = re.search(r"pts_time:([0-9]+(?:\.[0-9]+)?)", line)
        if m:
            sec = float(m.group(1))
            if sec > 0.1:
                cuts.append(sec)
    return cuts


_rapidocr_engine = None


def _detect_bottom_text_sync(
    video_path: str,
    shot_cuts: list[float],
    blocks: list[tuple[float, float, str]] | None = None,
) -> list[tuple[float, float]]:
    """Sample 1 frame 0.5s after dialogue-bearing shot cuts and run detection-only RapidOCR on bottom 22%."""
    global _rapidocr_engine
    t0 = time.monotonic()
    try:
        import cv2
        from rapidocr import RapidOCR
    except ImportError:
        return []

    if _rapidocr_engine is None:
        try:
            _rapidocr_engine = RapidOCR()
        except Exception:
            return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    raw_intervals: list[tuple[float, float]] = []
    if shot_cuts:
        if shot_cuts[0] >= 1.2:
            raw_intervals.append((0.0, shot_cuts[0]))
        for i in range(len(shot_cuts) - 1):
            if shot_cuts[i + 1] - shot_cuts[i] >= 1.2:
                raw_intervals.append((shot_cuts[i], shot_cuts[i + 1]))
        raw_intervals.append((shot_cuts[-1], shot_cuts[-1] + 90.0))

    # Only scan scenes that actually overlap a dialogue cue (and cap at 60 keyframes)
    if blocks:
        intervals = [
            (s_i, e_i)
            for s_i, e_i in raw_intervals
            if any(bs < e_i and be > s_i for bs, be, _ in blocks)
        ]
    else:
        intervals = raw_intervals
    if len(intervals) > 60:
        step = len(intervals) / 60.0
        intervals = [intervals[int(i * step)] for i in range(60)]

    occupied: list[tuple[float, float]] = []
    try:
        for start_s, end_s in intervals:
            if time.monotonic() - t0 > 25.0:
                break
            cap.set(cv2.CAP_PROP_POS_MSEC, (start_s + 0.5) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            bottom_strip = frame[int(h * 0.78):, :]
            if w > 640:
                scale = 640.0 / w
                bottom_strip = cv2.resize(
                    bottom_strip, (640, max(32, int(bottom_strip.shape[0] * scale)))
                )
            out = _rapidocr_engine(bottom_strip, use_det=True, use_cls=False, use_rec=False)
            boxes = getattr(out, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            scores = getattr(out, "scores", None)
            if scores is not None and len(scores) > 0:
                if not any(float(sc) >= 0.65 for sc in scores):
                    continue
            # Require horizontal text-line geometry (width >= 2.2 * height and height >= 12px)
            # or >=2 distinct boxes so glowing bokeh/firefly particles don't trigger {\an8}
            try:
                text_boxes = 0
                has_wide_line = False
                for b in boxes:
                    xs = [pt[0] for pt in b]
                    ys = [pt[1] for pt in b]
                    bw = max(xs) - min(xs)
                    bh = max(ys) - min(ys)
                    if bh >= 12.0 and bw >= 24.0:
                        text_boxes += 1
                        if bw >= 2.2 * bh:
                            has_wide_line = True
                if not has_wide_line and text_boxes < 2:
                    continue
            except Exception:
                pass
            occupied.append((start_s, end_s))
    except Exception:
        return occupied
    finally:
        cap.release()
    return occupied


async def detect_bottom_text_intervals(
    video_path: str,
    shot_cuts: list[float],
    blocks: list[tuple[float, float, str]] | None = None,
) -> list[tuple[float, float]]:
    """Run detection-only RapidOCR across scene keyframes with a 35s hard timeout."""
    if not shot_cuts or not os.path.exists(video_path):
        return []
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_detect_bottom_text_sync, video_path, shot_cuts, blocks),
            timeout=35.0,
        )
    except Exception:
        return []


def is_ffmpeg_available() -> bool:
    """Return True if both ffmpeg and ffprobe are installed on PATH."""
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


async def _run_subprocess(
    *args: str, timeout: int | None = SUBPROCESS_TIMEOUT
) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.communicate()
        except Exception:
            pass
        raise RuntimeError(
            f"Media processing timed out after {timeout}s. Try a shorter clip or smaller file."
        )
    return proc.returncode or 0, stdout, stderr


async def _probe_streams(input_file: str, stream_type: str) -> list[dict]:
    code, stdout, _ = await _run_subprocess(
        "ffprobe",
        "-v", "error",
        "-select_streams", stream_type,
        "-show_entries", "stream=index,codec_name:stream_tags=language,title",
        "-of", "json",
        input_file,
        timeout=30,
    )
    if code != 0 or not stdout:
        return []
    try:
        return json.loads(stdout.decode("utf-8", errors="replace")).get("streams", [])
    except Exception:
        return []


async def extract_embedded_subtitle_smart(input_file: str, output_srt: str) -> bool:
    """Scan embedded subtitle streams and extract the best full English text track."""
    streams = await _probe_streams(input_file, "s")
    if not streams:
        return False

    bitmap_codecs = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"}
    candidates: list[tuple[int, int, int]] = []
    for pos, s in enumerate(streams):
        if s.get("codec_name", "").lower() in bitmap_codecs:
            continue
        tags = {k.lower(): str(v).lower() for k, v in (s.get("tags") or {}).items()}
        lang = tags.get("language", "")
        title = tags.get("title", "")
        is_eng = lang in {"eng", "en", "english"} or "eng" in title
        is_signs_or_forced = any(
            kw in title for kw in ("sign", "song", "forced", "commentary")
        )
        # Prioritize full English dialogue tracks over signs/forced or other languages
        priority = (0 if is_eng else 2) + (1 if is_signs_or_forced else 0)
        candidates.append((priority, pos, 0))

    candidates.sort()
    duration = await get_audio_duration(input_file)
    # Require enough cues relative to media length so short clips still fast-track
    min_cues = 3 if duration <= 120 else 15

    for _, pos, _ in candidates:
        temp_srt = f"{output_srt}.{pos}.tmp.srt"
        code, _, _ = await _run_subprocess(
            "ffmpeg", "-y", "-i", input_file, "-map", f"0:s:{pos}", temp_srt,
            timeout=120,
        )
        if code == 0 and os.path.exists(temp_srt):
            try:
                cues = parse_srt(temp_srt)
                if len(cues) >= min_cues:
                    os.replace(temp_srt, output_srt)
                    return True
            finally:
                if os.path.exists(temp_srt):
                    try:
                        os.remove(temp_srt)
                    except OSError:
                        pass
    return False


async def extract_best_audio_track(
    input_file: str,
    output_path: str,
    prefer_english: bool = True,
    as_mp3: bool = True,
) -> str:
    """Extract best audio track as 16kHz mono MP3 (small for API) or PCM WAV."""
    if not is_ffmpeg_available():
        raise RuntimeError(
            "FFmpeg is not installed on this server. Audio/video extraction requires FFmpeg."
        )

    streams = await _probe_streams(input_file, "a")
    if not streams:
        raise RuntimeError(
            "No audio track found in this file. Please upload a file with audio or a subtitle file (.srt/.ass/.vtt)."
        )

    map_spec = "0:a:0"
    if prefer_english:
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
        "-af", "volume=2.0,alimiter=limit=0.95",
        "-ar", "16000",
        "-ac", "1",
    ]
    if as_mp3:
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "48k", output_path])
    else:
        cmd.extend(["-c:a", "pcm_s16le", output_path])

    code, _, stderr = await _run_subprocess(*cmd)
    if code != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        err_tail = stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise RuntimeError(f"Audio extraction failed: {err_tail or 'corrupt or unsupported media'}")
    return output_path


async def get_audio_duration(audio_path: str) -> float:
    """Return media duration in seconds via ffprobe."""
    code, stdout, _ = await _run_subprocess(
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
        timeout=30,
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
            f"Audio splitting failed: {stderr.decode('utf-8', errors='replace')[-300:]}"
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
