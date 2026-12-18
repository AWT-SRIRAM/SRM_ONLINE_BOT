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


def has_lower_third_text(
    det_output,
    min_score: float = 0.72,
    min_height_px: int = 16,
    min_aspect_ratio: float = 2.0,
) -> bool:
    """Return True only when RapidOCR detection boxes look like real horizontal text strips."""
    boxes = getattr(det_output, "boxes", None)
    scores = getattr(det_output, "scores", None)
    if boxes is None or len(boxes) == 0:
        return False
    for idx, poly in enumerate(boxes):
        score = float(scores[idx]) if scores is not None and idx < len(scores) else 1.0
        if score < min_score:
            continue
        try:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            width = max(xs) - min(xs)
            height = max(ys) - min(ys)
            if height >= min_height_px and width >= (height * min_aspect_ratio):
                return True
        except Exception:
            continue
    return False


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
            if not has_lower_third_text(out):
                continue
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


_CJK_SIGN_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def is_valid_sign_frame(boxes: list, frame_h: int, max_boxes: int = 4) -> bool:
    """Reject dense OP/ED staff credit walls (>max_boxes) and tiny noise before running OCR rec."""
    if boxes is None or len(boxes) == 0 or len(boxes) > max_boxes:
        return False
    valid_boxes = 0
    for poly in boxes:
        try:
            ys = [float(pt[1]) for pt in poly]
            xs = [float(pt[0]) for pt in poly]
            h = max(ys) - min(ys)
            w = max(xs) - min(xs)
            if h >= max(16.0, frame_h * 0.04) and (w / max(1.0, h)) >= 1.2:
                valid_boxes += 1
        except Exception:
            continue
    return 0 < valid_boxes <= max_boxes


def _boxes_overlap_significantly(boxes_a, boxes_b, min_iou: float = 0.5) -> list[tuple[int, int, int, int]]:
    """Keep only static text boxes present across both frames (kills motion & flash SFX)."""
    stable: list[tuple[int, int, int, int]] = []
    if boxes_a is None or boxes_b is None:
        return stable

    def _to_xyxy(poly):
        xs = [float(pt[0]) for pt in poly]
        ys = [float(pt[1]) for pt in poly]
        return min(xs), min(ys), max(xs), max(ys)

    for pa in boxes_a:
        try:
            ax1, ay1, ax2, ay2 = _to_xyxy(pa)
        except Exception:
            continue
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        for pb in boxes_b:
            try:
                bx1, by1, bx2, by2 = _to_xyxy(pb)
            except Exception:
                continue
            inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
            inter = inter_w * inter_h
            union = area_a + max(1.0, (bx2 - bx1) * (by2 - by1)) - inter
            if (inter / max(1.0, union)) >= min_iou:
                stable.append((max(0, int(ax1)), max(0, int(ay1)), int(ax2), int(ay2)))
                break
    return stable


def get_sign_scan_timestamps(shot_cuts: list[float], video_dur: float = 1500.0) -> list[tuple[float, float, int]]:
    """Combine FFmpeg shot cuts (skipping 0-85s OP credits on full episodes) with a 2.0s post-OP sweep."""
    intervals: list[tuple[float, float, int]] = []
    min_cut_start = 85.0 if video_dur >= 180.0 else 0.0
    for i in range(len(shot_cuts) - 1):
        if shot_cuts[i] >= min_cut_start and (shot_cuts[i + 1] - shot_cuts[i]) >= 1.5:
            intervals.append((shot_cuts[i], shot_cuts[i + 1], 4))
    if len(intervals) > 35:
        step = len(intervals) / 35.0
        intervals = [intervals[int(i * step)] for i in range(35)]

    win_start, win_end = 90.0, min(140.0, video_dur)
    t = win_start
    while t + 2.0 <= win_end:
        intervals.append((t, t + 2.0, 6))
        t += 2.0
    intervals.sort(key=lambda x: x[0])
    return intervals


def _extract_static_signs_sync(
    video_path: str, shot_cuts: list[float], max_budget_sec: float = 25.0
) -> list[tuple[float, float, str]]:
    """Two-Stage Cascade: fast 640px det-only stability check -> targeted rec on cropped signs."""
    global _rapidocr_engine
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

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frame_cnt = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    video_dur = (frame_cnt / fps) if (fps > 0 and frame_cnt > 0) else 1500.0
    scenes = get_sign_scan_timestamps(shot_cuts, video_dur)

    deadline = time.monotonic() + max_budget_sec
    events: list[tuple[float, float, str]] = []
    try:
        for s_i, e_i, max_b in scenes:
            if time.monotonic() > deadline:
                break
            frames = []
            for offset in (0.4, 1.1):
                cap.set(cv2.CAP_PROP_POS_MSEC, (s_i + offset) * 1000.0)
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                h, w = frm.shape[:2]
                scale = 640.0 / max(1, w)
                resized = cv2.resize(frm, (640, max(64, int(h * scale))))
                frames.append(resized[: int(resized.shape[0] * 0.78), :])
            if len(frames) != 2:
                continue

            det_a = _rapidocr_engine(frames[0], use_det=True, use_cls=False, use_rec=False)
            boxes_a = getattr(det_a, "boxes", None)
            if not is_valid_sign_frame(boxes_a, frames[0].shape[0], max_boxes=max_b):
                continue
            det_b = _rapidocr_engine(frames[1], use_det=True, use_cls=False, use_rec=False)
            boxes_b = getattr(det_b, "boxes", None)
            if not is_valid_sign_frame(boxes_b, frames[1].shape[0], max_boxes=max_b):
                continue

            stable_boxes = _boxes_overlap_significantly(boxes_a, boxes_b, min_iou=0.5)
            if not stable_boxes:
                continue

            kept: list[str] = []
            for x1, y1, x2, y2 in stable_boxes:
                if (y2 - y1) < 18:
                    continue
                crop = frames[0][y1:y2, x1:x2]
                rec_out = _rapidocr_engine(crop, use_det=False, use_cls=False, use_rec=True)
                txts = getattr(rec_out, "txts", None) or []
                scores = getattr(rec_out, "scores", None) or []
                for idx_t, txt in enumerate(txts):
                    sc = float(scores[idx_t]) if idx_t < len(scores) else 1.0
                    cleaned = str(txt).strip()
                    if sc >= 0.75 and _CJK_SIGN_RE.search(cleaned):
                        kept.append(cleaned)
            if not kept:
                continue
            merged = " ".join(kept)
            if events and events[-1][2] == merged and (s_i - events[-1][1]) <= 0.5:
                events[-1] = (events[-1][0], e_i, merged)
            else:
                events.append((s_i, e_i, merged))
    except Exception:
        return events
    finally:
        cap.release()
    return events


async def extract_static_sign_events(
    video_path: str, shot_cuts: list[float]
) -> list[tuple[float, float, str]]:
    """Run Two-Stage Cascade RapidOCR sign extraction with a 30s hard timeout."""
    if not shot_cuts or not os.path.exists(video_path):
        return []
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_extract_static_signs_sync, video_path, shot_cuts, 25.0),
            timeout=30.0,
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
