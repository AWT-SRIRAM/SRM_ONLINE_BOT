"""Subtitle formatting, timing, parsing, and ASS/SRT/VTT generation utilities."""

from dataclasses import dataclass
import re

try:
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
except ImportError:
    detect = None

from .config import (
    ASS_HEADER,
    CPS_EXTENSION_LIMIT,
    END_PADDING,
    FRAME_GAP,
    MAX_CHARS_PER_LINE,
    MAX_CPS,
    MAX_DURATION,
    MAX_SILENCE_GAP,
    MIN_DURATION,
    SUBTITLE_OFFSET,
)


@dataclass
class WordItem:
    """Normalized word-level timestamp item."""

    word: str
    start: float
    end: float


@dataclass
class SegmentItem:
    """Normalized segment item compatible with create_balanced_blocks."""

    text: str
    start: float
    end: float
    words: list[WordItem]


def format_ass_timestamp(seconds: float) -> str:
    """Convert seconds to ASS timestamp H:MM:SS.cc with centisecond rounding."""
    total_centiseconds = max(0, int(round(seconds * 100)))
    centiseconds = total_centiseconds % 100
    total_seconds = total_centiseconds // 100
    secs = total_seconds % 60
    total_minutes = total_seconds // 60
    minutes = total_minutes % 60
    hours = total_minutes // 60
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp HH:MM:SS,mmm with millisecond rounding."""
    total_millis = max(0, int(round(seconds * 1000)))
    millis = total_millis % 1000
    total_seconds = total_millis // 1000
    secs = total_seconds % 60
    total_minutes = total_seconds // 60
    minutes = total_minutes % 60
    hours = total_minutes // 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Convert seconds to WebVTT timestamp HH:MM:SS.mmm."""
    return format_srt_timestamp(seconds).replace(",", ".")


_ASS_DRAWING_PREFIX_RE = re.compile(
    r"^m\s+-?\d+(?:\.\d+)?\s+-?\d+(?:\.\d+)?(?:\s+(?:[lbcspmn]|-?\d+(?:\.\d+)?)){3,}\s*",
    re.I,
)


def clean_text(text: str) -> str:
    """Strip ASS/HTML tags and normalize whitespace; drop ASS vector drawings."""
    if re.search(r"\{\\[^}]*\\p[1-9]", text):
        return ""
    text = re.sub(r"\{[^}]*\}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    cleaned = " ".join(text.split())
    cleaned = _ASS_DRAWING_PREFIX_RE.sub("", cleaned).strip()
    return cleaned


def is_japanese(text: str) -> bool:
    """Check if text contains Hiragana, Katakana, or CJK Kanji characters."""
    return bool(re.search(r"[\u3040-\u309f\u30a0-\u30ff]", text))


def detect_subtitle_language(text_sample: str) -> str:
    """Detect ISO language code from subtitle text sample deterministically."""
    sample = text_sample.strip()
    if not sample:
        return "en"

    # High-confidence Unicode script detection first
    if re.search(r"[\u0b80-\u0bff]", sample):
        return "ta"
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", sample):
        return "ja"
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff]", sample):
        return "ko"
    if re.search(r"[\u4e00-\u9faf]", sample):
        return "zh"
    if re.search(r"[\u0900-\u097f]", sample):
        return "hi"
    if re.search(r"[\u0c00-\u0c7f]", sample):
        return "te"
    if re.search(r"[\u0d00-\u0d7f]", sample):
        return "ml"
    if re.search(r"[\u0c80-\u0cff]", sample):
        return "kn"
    if re.search(r"[\u0600-\u06ff]", sample):
        return "ar"
    if re.search(r"[\u0400-\u04ff]", sample):
        return "ru"

    if detect is not None:
        try:
            return detect(sample)
        except Exception:
            return "en"
    return "en"


_TIME_RE = re.compile(
    r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2})(?:[.,](\d{1,3}))?\s*$"
)


def _parse_flexible_time(ts: str) -> float:
    """Parse SRT/VTT/ASS timestamps (HH:MM:SS,mmm | HH:MM:SS.mmm | MM:SS.mmm)."""
    m = _TIME_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Invalid timestamp: {ts!r}")
    hours = int(m.group(1) or 0)
    minutes = int(m.group(2))
    seconds = int(m.group(3))
    frac_str = m.group(4) or "0"
    millis = int(frac_str.ljust(3, "0")[:3])
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _srt_time_to_sec(ts: str) -> float:
    return _parse_flexible_time(ts)


def _ass_time_to_sec(ts: str) -> float:
    parts = ts.strip().split(":")
    if len(parts) != 3:
        return _parse_flexible_time(ts)
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def parse_srt_text(content: str) -> list[tuple[float, float, str]]:
    """Parse SRT or WebVTT text content into [(start, end, text), ...]."""
    cleaned = content.lstrip("\ufeff").strip()
    if cleaned.upper().startswith("WEBVTT"):
        # Drop WEBVTT header line and optional metadata
        parts = re.split(r"\r?\n\s*\r?\n", cleaned, maxsplit=1)
        cleaned = parts[1] if len(parts) > 1 else ""

    blocks: list[tuple[float, float, str]] = []
    for raw in re.split(r"\r?\n\s*\r?\n", cleaned):
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        if lines[0].upper().startswith(("NOTE", "STYLE", "REGION")):
            continue
        time_line = None
        text_start_idx = 0
        for idx, line in enumerate(lines):
            if "-->" in line:
                time_line = line
                text_start_idx = idx + 1
                break
        if not time_line or text_start_idx >= len(lines):
            continue
        try:
            start_str, end_str = time_line.split("-->", 1)
            start = _parse_flexible_time(start_str)
            end = _parse_flexible_time(end_str.strip().split()[0])
            if end <= start:
                end = start + 0.5
            text = clean_text(" ".join(lines[text_start_idx:]))
            if text:
                blocks.append((start, end, text))
        except Exception:
            continue
    return blocks


def parse_srt(path: str) -> list[tuple[float, float, str]]:
    """Parse an .srt file into [(start, end, text), ...]."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return parse_srt_text(f.read())


def parse_vtt(path: str) -> list[tuple[float, float, str]]:
    """Parse a WebVTT (.vtt) file into [(start, end, text), ...]."""
    return parse_srt(path)


def parse_ass_text(content: str) -> list[tuple[float, float, str]]:
    """Parse ASS/SSA content into [(start, end, text), ...]."""
    blocks: list[tuple[float, float, str]] = []
    for line in content.lstrip("\ufeff").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        try:
            start = _ass_time_to_sec(parts[1])
            end = _ass_time_to_sec(parts[2])
            if end <= start:
                end = start + 0.5
            text = clean_text(parts[9])
            if text:
                blocks.append((start, end, text))
        except Exception:
            continue
    return blocks


def parse_ass(path: str) -> list[tuple[float, float, str]]:
    """Parse an .ass/.ssa file into [(start, end, text), ...]."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return parse_ass_text(f.read())


def parse_subtitle_file(path: str, ext: str | None = None) -> list[tuple[float, float, str]]:
    """Auto-dispatch subtitle parser for .srt, .vtt, .ass, and .ssa files."""
    resolved = (ext or path.rsplit(".", 1)[-1]).lower().lstrip(".")
    if resolved in {"ass", "ssa"}:
        return parse_ass(path)
    if resolved == "vtt":
        return parse_vtt(path)
    return parse_srt(path)


def _find_best_split(words: list[str], cpl: int = MAX_CHARS_PER_LINE) -> tuple[str, str]:
    """Split words into 2 balanced lines using 5-tier linguistic priority."""
    full_text = " ".join(words)
    if len(full_text) <= cpl:
        return full_text, ""

    valid_splits = []
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        if len(l1) <= cpl and len(l2) <= cpl:
            valid_splits.append((i, l1, l2))

    if not valid_splits:
        best_i = 1
        for i in range(1, len(words)):
            if len(" ".join(words[:i])) <= cpl:
                best_i = i
            else:
                break
        return " ".join(words[:best_i]), " ".join(words[best_i:])

    # Priority 1: sentence-ending punctuation
    p1 = [s for s in valid_splits if s[1][-1] in ".!?"]
    if p1:
        best = min(p1, key=lambda x: abs(len(x[1]) - len(x[2])))
        return best[1], best[2]

    # Priority 2: comma or semicolon
    p2 = [s for s in valid_splits if s[1][-1] in ",;"]
    if p2:
        best = min(p2, key=lambda x: abs(len(x[1]) - len(x[2])))
        return best[1], best[2]

    # Priority 3: conjunctions/prepositions at start of line 2
    conjunctions = {
        "and", "but", "or", "because", "so", "that", "which", "who",
        "when", "while", "if", "for", "to", "in", "on", "at", "with",
    }
    p3 = [s for s in valid_splits if words[s[0]].lower() in conjunctions]
    if p3:
        best = min(p3, key=lambda x: abs(len(x[1]) - len(x[2])))
        return best[1], best[2]

    # Priority 4: avoid weak trailing words on line 1
    weak_words = {
        "a", "an", "the", "my", "your", "his", "her", "to", "of",
        "in", "on", "at", "for", "is", "are", "was", "were", "and", "but", "or",
    }
    p4 = [s for s in valid_splits if words[s[0] - 1].lower() not in weak_words]
    if p4:
        best = min(p4, key=lambda x: abs(len(x[1]) - len(x[2])))
        return best[1], best[2]

    # Priority 5: balanced length
    best = min(valid_splits, key=lambda x: abs(len(x[1]) - len(x[2])))
    return best[1], best[2]


def _split_oversized_word(
    word: str, word_start: float, word_end: float, max_len: int
) -> list[tuple[str, float, float]]:
    """Split a word exceeding max_len into hyphenated chunks with proportional timing."""
    if len(word) <= max_len:
        return [(word, word_start, word_end)]

    chunk_width = max(1, max_len - 1)
    pieces = []
    remaining = word
    while len(remaining) > max_len:
        pieces.append(remaining[:chunk_width] + "-")
        remaining = remaining[chunk_width:]
    if remaining:
        pieces.append(remaining)

    total_chars = sum(len(p) for p in pieces)
    duration = max(0.0, word_end - word_start)
    result = []
    cursor = word_start
    for idx, piece in enumerate(pieces):
        if idx == len(pieces) - 1:
            piece_end = word_end
        else:
            frac = len(piece) / total_chars if total_chars else 1.0 / len(pieces)
            piece_end = cursor + duration * frac
        result.append((piece, cursor, piece_end))
        cursor = piece_end
    return result


def create_balanced_blocks(
    segments: list[SegmentItem], max_chars_per_line: int = MAX_CHARS_PER_LINE
) -> list[tuple[float, float, str]]:
    """Group word-level segments into mobile-optimized 2-line subtitle blocks."""
    all_words: list[WordItem] = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                word_str = w.word.strip()
                if not word_str:
                    continue
                if len(word_str) > max_chars_per_line:
                    for part, p_start, p_end in _split_oversized_word(
                        word_str, w.start, w.end, max_chars_per_line
                    ):
                        all_words.append(WordItem(part, p_start, p_end))
                else:
                    all_words.append(WordItem(word_str, w.start, w.end))
        elif seg.text.strip():
            raw_words = seg.text.strip().split()
            dur = max(0.1, seg.end - seg.start)
            per_word = dur / max(1, len(raw_words))
            for idx, rw in enumerate(raw_words):
                ws = seg.start + idx * per_word
                we = ws + per_word
                if len(rw) > max_chars_per_line:
                    for part, p_start, p_end in _split_oversized_word(
                        rw, ws, we, max_chars_per_line
                    ):
                        all_words.append(WordItem(part, p_start, p_end))
                else:
                    all_words.append(WordItem(rw, ws, we))

    if not all_words:
        return []

    blocks: list[tuple[float, float, str]] = []
    cur_words: list[str] = []
    cur_start: float | None = None
    cur_end: float | None = None

    for w in all_words:
        if cur_start is None:
            cur_words = [w.word]
            cur_start = w.start
            cur_end = w.end
            continue

        silence_gap = w.start - (cur_end or w.start)
        candidate = cur_words + [w.word]
        l1, l2 = _find_best_split(candidate, max_chars_per_line)
        fits_two_lines = len(l1) <= max_chars_per_line and len(l2) <= max_chars_per_line
        prev_ended_sentence = cur_words[-1][-1] in ".!?"
        duration_ok = (w.end - cur_start) <= MAX_DURATION

        if (
            silence_gap > MAX_SILENCE_GAP
            or not fits_two_lines
            or not duration_ok
            or (prev_ended_sentence and len(" ".join(cur_words)) > 15)
        ):
            fl1, fl2 = _find_best_split(cur_words, max_chars_per_line)
            block_text = f"{fl1}\\N{fl2}" if fl2 else fl1
            blocks.append((cur_start, cur_end or cur_start, block_text))
            cur_words = [w.word]
            cur_start = w.start
            cur_end = w.end
        else:
            cur_words.append(w.word)
            cur_end = w.end

    if cur_words and cur_start is not None:
        fl1, fl2 = _find_best_split(cur_words, max_chars_per_line)
        block_text = f"{fl1}\\N{fl2}" if fl2 else fl1
        blocks.append((cur_start, cur_end or cur_start, block_text))

    return blocks


def apply_timing_rules(
    blocks: list[tuple[float, float, str]],
    offset: float = SUBTITLE_OFFSET,
    max_cps: float = MAX_CPS,
) -> list[tuple[float, float, str]]:
    """Apply offset, end padding, CPS extension, min/max duration, and non-overlapping frame gaps."""
    if not blocks:
        return []

    adjusted = []
    for start, end, text in blocks:
        s = max(0.0, start + offset)
        e = max(s + 0.1, end + offset + END_PADDING)
        adjusted.append([s, e, text])

    # Sort chronologically just in case input cues were out of order
    adjusted.sort(key=lambda item: item[0])

    for i in range(len(adjusted)):
        s, e, text = adjusted[i]
        plain = text.replace("\\N", " ")
        char_count = len(plain)
        next_start = adjusted[i + 1][0] if i + 1 < len(adjusted) else None

        # Extend for reading speed if needed
        dur = e - s
        if dur > 0 and max_cps > 0 and (char_count / dur) > max_cps:
            needed = char_count / max_cps
            extra = min(CPS_EXTENSION_LIMIT, needed - dur)
            e += max(0.0, extra)

        # Enforce minimum duration
        if (e - s) < MIN_DURATION:
            e = s + MIN_DURATION

        # Enforce maximum duration
        if (e - s) > MAX_DURATION:
            e = s + MAX_DURATION

        # Enforce inter-block frame gap without overlapping the next block
        if next_start is not None:
            max_end = next_start - FRAME_GAP
            if e > max_end:
                if max_end > s + 0.15:
                    e = max_end
                elif next_start > s + 0.05:
                    e = next_start - 0.02
                else:
                    e = s + 0.1

        adjusted[i][1] = e

    return [(s, e, text) for s, e, text in adjusted]


def write_ass_file(blocks: list[tuple[float, float, str]], output_path: str) -> None:
    """Write styled ASS subtitle file."""
    lines = []
    for start, end, text in blocks:
        clean = text.strip()
        if not clean:
            continue
        formatted = clean[0].upper() + clean[1:] if len(clean) > 1 else clean.upper()
        sanitized = formatted.replace("{", "(").replace("}", ")")
        lines.append(
            f"Dialogue: 0,{format_ass_timestamp(start)},{format_ass_timestamp(end)},Default,,0,0,0,,{sanitized}"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(ASS_HEADER)
        if lines:
            f.write("\n".join(lines) + "\n")


def write_srt_file(
    blocks: list[tuple[float, float, str]],
    output_path: str,
    watermark: bool = True,
) -> None:
    """Write UTF-8 BOM encoded SRT file compatible with VLC and MX Player."""
    valid_blocks = [(s, e, t.strip()) for s, e, t in blocks if t and t.strip()]
    with open(output_path, "w", encoding="utf-8-sig") as f:
        idx = 1
        if watermark:
            f.write(f"{idx}\n00:00:00,010 --> 00:00:03,000\nThe_Shadow_Society\n\n")
            idx += 1

        for start, end, clean in valid_blocks:
            sanitized = clean.replace("{", "(").replace("}", ")")
            final_text = "\n".join(sanitized.split("\\N"))
            f.write(
                f"{idx}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{final_text}\n\n"
            )
            idx += 1

        if watermark:
            last_end = valid_blocks[-1][1] if valid_blocks else 3.0
            end_start = max(3.01, last_end + 0.1)
            end_stop = end_start + 3.0
            f.write(
                f"{idx}\n{format_srt_timestamp(end_start)} --> {format_srt_timestamp(end_stop)}\nSRIRAM007\n\n"
            )


def write_vtt_file(blocks: list[tuple[float, float, str]], output_path: str) -> None:
    """Write WebVTT (.vtt) subtitle file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for start, end, text in blocks:
            clean = text.strip()
            if not clean:
                continue
            sanitized = clean.replace("{", "(").replace("}", ")")
            final_text = "\n".join(sanitized.split("\\N"))
            f.write(
                f"{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}\n{final_text}\n\n"
            )
