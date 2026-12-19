"""Subtitle formatting, timing, parsing, and ASS/SRT/VTT generation utilities."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import os
import re
import aiohttp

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
    MAX_CONTINUOUS_DURATION,
    MAX_CPS,
    MAX_DURATION,
    MAX_SILENCE_GAP,
    MIN_DURATION,
    SUBTITLE_OFFSET,
)

_HALLUCINATION_PATTERNS = [
    re.compile(r"^(?:the end\.?\s*)+$", re.I),
    re.compile(r"^thank you for watching\.?$", re.I),
    re.compile(r"^thanks for watching\.?$", re.I),
    re.compile(r"^subscribe\.?$", re.I),
    re.compile(r"^[A-Za-z]*([A-Za-z])\1{3,}[!?]*$"),
    re.compile(r"ご\s*視\s*聴\s*あ\s*り\s*が\s*と\s*う\s*ご\s*ざ\s*い\s*ま\s*し\s*た"),
    re.compile(
        r"^(?:ah|oh|ha|uh|eh|hm|gah|ugh|agh|nngh)[!?.…,\s]*(?:\b(?:ah|oh|ha|uh|eh|hm|gah|ugh|agh|nngh)[!?.…,\s]*){2,}$",
        re.I,
    ),
    re.compile(r"^[.,!?\-\s]+$"),
]
_REPETITION_LOOP_RE = re.compile(r"\b(\w+(?:\s+\w+){0,3})\b(?:\s+\1){2,}", re.I)


_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


def is_hallucinated_text(text: str) -> bool:
    """Return True for Whisper decoder loops, outro hallucinations, and scream repeats."""
    cleaned = text.strip()
    if not cleaned:
        return True
    if _REPETITION_LOOP_RE.search(cleaned):
        return True
    return any(p.search(cleaned) for p in _HALLUCINATION_PATTERNS)


@dataclass
class WordItem:
    """Normalized word-level timestamp item."""

    word: str
    start: float
    end: float
    speaker: int | None = None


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
    deduped: list[tuple[float, float, str]] = []
    seen_keys: set[tuple[int, int, str]] = set()
    for s, e, t in blocks:
        key = (int(round(s * 50)), int(round(e * 50)), " ".join(t.split()).lower())
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append((s, e, t))
    return deduped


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
    deduped: list[tuple[float, float, str]] = []
    seen_keys: set[tuple[int, int, str]] = set()
    for s, e, t in blocks:
        key = (int(round(s * 50)), int(round(e * 50)), " ".join(t.split()).lower())
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append((s, e, t))
    return deduped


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

    def _pick(cands):
        # Bottom-heavy pyramid preference (l1 <= l2) on ties
        return min(cands, key=lambda x: (abs(len(x[1]) - len(x[2])), 0 if len(x[1]) <= len(x[2]) else 1))

    # Priority 1: sentence-ending punctuation
    p1 = [s for s in valid_splits if s[1][-1] in ".!?"]
    if p1:
        best = _pick(p1)
        return best[1], best[2]

    # Priority 2: comma or semicolon
    p2 = [s for s in valid_splits if s[1][-1] in ",;"]
    if p2:
        best = _pick(p2)
        return best[1], best[2]

    # Priority 3: conjunctions/prepositions at start of line 2
    conjunctions = {
        "and", "but", "or", "because", "so", "that", "which", "who",
        "when", "while", "if", "for", "to", "in", "on", "at", "with",
    }
    p3 = [s for s in valid_splits if words[s[0]].lower() in conjunctions]
    if p3:
        best = _pick(p3)
        return best[1], best[2]

    # Priority 4: avoid weak trailing words on line 1
    weak_words = {
        "a", "an", "the", "my", "your", "his", "her", "to", "of",
        "in", "on", "at", "for", "is", "are", "was", "were", "and", "but", "or",
    }
    p4 = [s for s in valid_splits if words[s[0] - 1].lower() not in weak_words]
    if p4:
        best = _pick(p4)
        return best[1], best[2]

    # Priority 5: balanced length
    best = _pick(valid_splits)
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


_NO_SPLIT_AFTER = {"mr.", "ms.", "mrs.", "dr.", "miss", "master", "sir", "st."}


def protect_cue_boundaries(blocks: list[list[WordItem]]) -> list[list[WordItem]]:
    """Shift boundary words so honorifics ('Ms. Palm') and 'Shut up' never split across cues."""
    for i in range(len(blocks) - 1):
        curr, nxt = blocks[i], blocks[i + 1]
        if not curr or not nxt:
            continue
        last_tok = curr[-1].word.lower()
        first_tok = nxt[0].word.lower()
        pair_clean = (re.sub(r"[^\w]", "", last_tok), re.sub(r"[^\w]", "", first_tok))
        if last_tok in _NO_SPLIT_AFTER or pair_clean in {("shut", "up"), ("come", "on")}:
            if len(curr) > 1:
                nxt.insert(0, curr.pop())
            else:
                curr.append(nxt.pop(0))
    return [b for b in blocks if b]


def format_speaker_turns(
    block: list[WordItem],
    hard_split_pause: float = 0.35,
    max_line_chars: int = MAX_CHARS_PER_LINE,
) -> list[tuple[float, float, str]]:
    """Convert word-level speaker transitions into separate cues or Netflix '- ' dual-speaker cues."""
    if not block:
        return []
    turns: list[list[WordItem]] = []
    for w in block:
        if (
            not turns
            or (w.speaker is not None and turns[-1][-1].speaker is not None and w.speaker != turns[-1][-1].speaker)
        ):
            turns.append([w])
        else:
            turns[-1].append(w)

    if len(turns) == 1:
        words_list = [w.word for w in block]
        fl1, fl2 = _find_best_split(words_list, max_line_chars)
        txt = f"{fl1}\\N{fl2}" if fl2 else fl1
        return [(block[0].start, block[-1].end, txt)]

    cues: list[tuple[float, float, str]] = []
    idx = 0
    while idx < len(turns):
        t1 = turns[idx]
        if idx + 1 < len(turns):
            t2 = turns[idx + 1]
            pause = t2[0].start - t1[-1].end
            line1 = " ".join(w.word for w in t1).strip()
            line2 = " ".join(w.word for w in t2).strip()
            if pause < hard_split_pause and len(line1) <= (max_line_chars - 2) and len(line2) <= (max_line_chars - 2):
                cues.append((t1[0].start, t2[-1].end, f"- {line1}\\N- {line2}"))
                idx += 2
                continue
        words_list = [w.word for w in t1]
        fl1, fl2 = _find_best_split(words_list, max_line_chars)
        txt = f"{fl1}\\N{fl2}" if fl2 else fl1
        cues.append((t1[0].start, t1[-1].end, txt))
        idx += 1
    return cues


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
                        all_words.append(WordItem(part, p_start, p_end, w.speaker))
                else:
                    all_words.append(WordItem(word_str, w.start, w.end, w.speaker))
        elif seg.text.strip():
            raw_words = seg.text.strip().split()
            dur = max(0.1, seg.end - seg.start)
            per_word = min(0.42, max(0.18, dur / max(1, len(raw_words))))
            base_start = max(seg.start, seg.end - len(raw_words) * per_word)
            for idx, rw in enumerate(raw_words):
                ws = base_start + idx * per_word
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

    word_blocks: list[list[WordItem]] = []
    cur_items: list[WordItem] = []
    cur_words: list[str] = []
    cur_start: float | None = None
    cur_end: float | None = None

    for w in all_words:
        if cur_start is None:
            cur_items = [w]
            cur_words = [w.word]
            cur_start = w.start
            cur_end = w.end
            continue

        silence_gap = w.start - (cur_end or w.start)
        candidate = cur_words + [w.word]
        joined_cur = " ".join(cur_words)
        joined_cand = " ".join(candidate)
        l1, l2 = _find_best_split(candidate, max_chars_per_line)
        fits_two_lines = len(joined_cand) <= min(72, max_chars_per_line * 2) and len(l1) <= max_chars_per_line and len(l2) <= max_chars_per_line
        prev_ended_sentence = cur_words[-1][-1] in ".!?"
        duration_ok = (w.end - cur_start) <= MAX_CONTINUOUS_DURATION
        soft_clause_split = len(joined_cur) >= 38 and (
            cur_words[-1].endswith((",", ";"))
            or w.word.lower() in {"and", "but", "or", "so", "because", "when", "while", "if"}
        )

        if (
            silence_gap > 1.2
            or (silence_gap > MAX_SILENCE_GAP and len(joined_cur) >= 12)
            or not fits_two_lines
            or not duration_ok
            or soft_clause_split
            or (prev_ended_sentence and len(joined_cur) >= 20)
        ):
            word_blocks.append(cur_items)
            cur_items = [w]
            cur_words = [w.word]
            cur_start = w.start
            cur_end = w.end
        else:
            cur_items.append(w)
            cur_words.append(w.word)
            cur_end = w.end

    if cur_items and cur_start is not None:
        word_blocks.append(cur_items)

    protected = protect_cue_boundaries(word_blocks)
    blocks: list[tuple[float, float, str]] = []
    for wb in protected:
        for s_b, e_b, txt_b in format_speaker_turns(wb, hard_split_pause=0.35, max_line_chars=max_chars_per_line):
            if not is_hallucinated_text(txt_b.replace("\\N", " ")):
                blocks.append((s_b, e_b, txt_b))

    deduped: list[tuple[float, float, str]] = []
    seen_keys: set[tuple[int, int, str]] = set()
    for s, e, t in blocks:
        key = (int(round(s * 50)), int(round(e * 50)), " ".join(t.split()).lower())
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append((s, e, t))
    return deduped


_SHORT_FILLER_RE = re.compile(r"^(?:h+m+|u+h+|u+m+|a+h+|e+h+|o+h+|m+h+m+)[.!?…]*$", re.I)


def _normalize_dual_speaker(text: str, cpl: int = MAX_CHARS_PER_LINE) -> str | None:
    """Convert inline or newline dual-speaker turns into `- Line 1\\N- Line 2` when each fits cpl."""
    norm = text.replace("\n", "\\N").strip()
    if "\\N- " in norm:
        parts = [p.strip() for p in norm.split("\\N", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            l1 = parts[0] if parts[0].startswith("- ") else f"- {parts[0].lstrip('- ')}"
            l2 = parts[1] if parts[1].startswith("- ") else f"- {parts[1].lstrip('- ')}"
            if len(l1) <= cpl and len(l2) <= cpl:
                return f"{l1}\\N{l2}"
    m = re.search(r"([.!?…\"'])\s+-\s*(.+)$", norm)
    if m:
        split_at = m.start(1) + 1
        p1 = norm[:split_at].strip()
        p2 = m.group(2).strip()
        if p1 and p2:
            l1 = p1 if p1.startswith("- ") else f"- {p1.lstrip('- ')}"
            l2 = p2 if p2.startswith("- ") else f"- {p2.lstrip('- ')}"
            if len(l1) <= cpl and len(l2) <= cpl:
                return f"{l1}\\N{l2}"
    return None


def apply_timing_rules(
    blocks: list[tuple[float, float, str]],
    offset: float = SUBTITLE_OFFSET,
    max_cps: float = MAX_CPS,
) -> list[tuple[float, float, str]]:
    """Apply offset, end padding, CPS extension, min/max duration, and non-overlapping frame gaps."""
    if not blocks:
        return []

    prepared = []
    for start, end, text in blocks:
        raw_text = text.strip()
        if not raw_text or is_hallucinated_text(raw_text.replace("\\N", " ")):
            continue
        dual = _normalize_dual_speaker(raw_text, MAX_CHARS_PER_LINE)
        if dual is not None:
            raw_text = dual
        else:
            single = " ".join(raw_text.replace("\\N", " ").replace("\n", " ").split())
            if len(single) > MAX_CHARS_PER_LINE:
                l1, l2 = _find_best_split(single.split(), MAX_CHARS_PER_LINE)
                raw_text = f"{l1}\\N{l2}" if l2 else l1
            else:
                raw_text = single
        s = max(0.0, start + offset)
        e = max(s + 0.1, end + offset + END_PADDING)
        prepared.append([s, e, raw_text])

    # Sort chronologically just in case input cues were out of order
    prepared.sort(key=lambda item: item[0])

    # Deduplicate adjacent identical cues
    adjusted = []
    for item in prepared:
        if adjusted:
            prev_norm = " ".join(adjusted[-1][2].replace("\\N", " ").split()).lower()
            cur_norm = " ".join(item[2].replace("\\N", " ").split()).lower()
            if prev_norm == cur_norm and (item[0] - adjusted[-1][1]) <= 2.5:
                adjusted[-1][1] = min(adjusted[-1][0] + MAX_DURATION, max(adjusted[-1][1], item[1]))
                continue
        adjusted.append(item)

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

        # Enforce minimum duration & clamp orphan non-CJK short cues (<3 words hanging >2.5s)
        if not _CJK_RE.search(plain) and len(plain.split()) < 3 and (e - s) > 2.5:
            e = s + 1.5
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

    return [
        (s, e, text)
        for s, e, text in adjusted
        if not ((e - s) < 0.5 and _SHORT_FILLER_RE.match(text.replace("\\N", " ").strip()))
    ]


def snap_blocks_to_scene_cuts(
    blocks: list[tuple[float, float, str]], cuts: list[float]
) -> list[tuple[float, float, str]]:
    """Snap cue boundaries within 180ms of a shot cut to maintain 83ms (2-frame) clearance."""
    if not blocks or not cuts:
        return blocks
    clearance = 0.083
    window = 0.18
    snapped: list[tuple[float, float, str]] = []
    for s, e, text in blocks:
        ns, ne = s, e
        for cut in cuts:
            if abs(ns - cut) <= window and ns < cut + clearance:
                cand = cut + clearance
                if ne - cand >= MIN_DURATION:
                    ns = cand
            if abs(ne - cut) <= window and ne > cut - clearance:
                cand = cut - clearance
                if cand - ns >= MIN_DURATION:
                    ne = cand
        snapped.append((ns, max(ne, ns + 0.1), text))
    return snapped


def extend_cps_into_silence(
    blocks: list[tuple[float, float, str]], cuts: list[float] | None = None
) -> list[tuple[float, float, str]]:
    """Borrow up to +0.50s of trailing silence to bring >20 CPS cues into compliance."""
    if not blocks:
        return blocks
    extended: list[tuple[float, float, str]] = []
    for i, (s, e, text) in enumerate(blocks):
        plain_len = len(re.sub(r"\{[^}]*\}", "", text).replace("\\N", " "))
        needed_dur = plain_len / MAX_CPS if MAX_CPS > 0 else 0.0
        cur_dur = e - s
        if needed_dur > cur_dur:
            next_cue_cap = (blocks[i + 1][0] - FRAME_GAP) if i + 1 < len(blocks) else (e + 0.50)
            shot_cap = (
                min((c - FRAME_GAP for c in cuts if c > e), default=e + 0.50)
                if cuts
                else (e + 0.50)
            )
            hard_cap = min(e + 0.50, s + MAX_DURATION, next_cue_cap, shot_cap)
            if hard_cap > e:
                e = min(s + needed_dur, hard_cap)
        extended.append((s, e, text))
    return extended


def repair_orphan_splits(
    blocks: list[tuple[float, float, str]], max_chars_per_line: int = MAX_CHARS_PER_LINE
) -> list[tuple[float, float, str]]:
    """Merge <=0.6s orphan splits into next lowercase continuation; add '...' for 0.6s-1.5s pauses."""
    if len(blocks) < 2:
        return blocks
    out: list[tuple[float, float, str]] = []
    i = 0
    while i < len(blocks):
        s, e, text = blocks[i]
        plain = text.replace("\\N", " ").strip()
        words = plain.split()
        is_hanging = (
            not _CJK_RE.search(plain)
            and 1 <= len(words) <= 2
            and not plain.endswith((".", "!", "?", "...", "…", "-"))
            and not plain.startswith("- ")
        )
        if is_hanging and i + 1 < len(blocks):
            ns, ne, ntext = blocks[i + 1]
            nplain = ntext.replace("\\N", " ").strip()
            gap = ns - e
            if nplain and nplain[0].islower():
                if gap <= 0.6 and (ne - s) <= MAX_DURATION:
                    merged = f"{plain} {nplain}"
                    if len(merged) <= min(72, max_chars_per_line * 2):
                        l1, l2 = _find_best_split(merged.split(), max_chars_per_line)
                        out.append((s, ne, f"{l1}\\N{l2}" if l2 else l1))
                        i += 2
                        continue
                elif 0.6 < gap <= 1.5 or (len(words) == 1 and gap > 1.5):
                    text = f"{text.rstrip()}..."
        out.append((s, e, text))
        i += 1
    return out


def borrow_lead_in_and_snap_starts(
    blocks: list[tuple[float, float, str]],
    cuts: list[float] | None = None,
    max_lead_in: float = 0.12,
) -> list[tuple[float, float, str]]:
    """Borrow up to 0.12s leading silence for >20 CPS cues and snap near-cut starts (<=0.25s) onto cuts."""
    if not blocks:
        return blocks
    cuts = cuts or []
    res: list[tuple[float, float, str]] = []
    for i, (s, e, text) in enumerate(blocks):
        prev_end = res[-1][1] if res else 0.0
        plain = re.sub(r"\{[^}]*\}", "", text).replace("\\N", " ")
        dur = e - s
        cps = len(plain) / dur if dur > 0 else 999.0

        if cps > MAX_CPS:
            needed = (len(plain) / MAX_CPS) - dur
            prior_cuts = [c for c in cuts if c <= s]
            floor_s = max(prev_end + FRAME_GAP, prior_cuts[-1] if prior_cuts else 0.0)
            available = max(0.0, s - floor_s)
            shift = min(needed, max_lead_in, available)
            if shift > 0.0:
                s = round(s - shift, 2)

        for cut in cuts:
            delta = cut - s
            if 0.0 < delta <= 0.25:
                new_dur = e - cut
                new_cps = len(plain) / new_dur if new_dur > 0 else 999.0
                if new_dur >= MIN_DURATION and new_cps <= MAX_CPS:
                    s = round(cut, 2)
                break

        res.append((s, e, text))
    return res


def apply_top_positioning(
    blocks: list[tuple[float, float, str]], occupied: list[tuple[float, float]]
) -> list[tuple[float, float, str]]:
    """Prepend {\\an8} to dialogue cues overlapping bottom-third occupied intervals."""
    if not blocks or not occupied:
        return blocks
    out: list[tuple[float, float, str]] = []
    for s, e, text in blocks:
        if any(s < occ_e and e > occ_s for occ_s, occ_e in occupied):
            out.append((s, e, text if text.startswith("{\\an8}") else "{\\an8}" + text))
        else:
            out.append((s, e, text))
    return out


_ASS_ALLOWED_TAG_RE = re.compile(r"(\{\\(?:an8|i1|i0)\})")
_STRAY_OVERRIDE_TAG_RE = re.compile(r"(?:\{|\\?\(\s*)\\q\d+(?:\}|\s*\))", re.I)


def _sanitize_ass_text(text: str) -> str:
    """Escape stray braces while preserving {\\an8}, {\\i1}, and {\\i0}, stripping (\\q1)/{\\q1} & fixing unclosed italics."""
    text = _STRAY_OVERRIDE_TAG_RE.sub("", text)
    parts = _ASS_ALLOWED_TAG_RE.split(text)
    cleaned = "".join(
        p if _ASS_ALLOWED_TAG_RE.fullmatch(p) else p.replace("{", "(").replace("}", ")")
        for p in parts
    )
    # Fix duplicate {\i1} used as closing tag (e.g. {\i1}Lock your doors.{\i1} -> ...{\i0})
    if cleaned.count("{\\i1}") >= 2 and cleaned.endswith("{\\i1}"):
        cleaned = cleaned[:-5] + "{\\i0}"
    if cleaned.count("{\\i1}") > cleaned.count("{\\i0}"):
        cleaned = cleaned + "{\\i0}"
    return cleaned


_DEFAULT_STYLE_LINE = (
    "Style: Default,Montserrat,68,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,"
    "-1,0,0,0,100,100,0,0,1,3,1,2,40,40,45,1"
)
_SIGNS_STYLE_LINE = (
    "Style: Signs,Montserrat,52,&H00FFFFFF,&H000000FF,&H00000000,&H96000000,"
    "-1,0,0,0,100,100,0,0,3,6,0,8,40,40,35,1"
)
_VOWELS_RE = re.compile(r"[aeiouy]", re.I)


def build_ass_styles(include_signs: bool = False) -> list[str]:
    """Return [V4+ Styles] entries, omitting Style: Signs unless signs are actually present."""
    styles = [_DEFAULT_STYLE_LINE]
    if include_signs:
        styles.append(_SIGNS_STYLE_LINE)
    return styles


def _consonant_skeleton(token: str) -> str:
    """Keep leading letter + deduplicated non-vowel consonants for phonetic similarity checks."""
    cleaned = re.sub(r"[^a-z]", "", token.lower())
    if not cleaned:
        return ""
    out = [cleaned[0]]
    for ch in cleaned[1:]:
        if ch in "aeiouy":
            continue
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def guard_proper_noun_edits(
    asr_text: str, edited_text: str, min_sim: float = 0.50
) -> str:
    """Revert mid-sentence capitalized proper nouns (>=4 chars) that drift far from raw ASR phonetics."""
    asr_tokens = re.findall(r"[A-Za-z][A-Za-z']*", asr_text)
    if not asr_tokens or not edited_text:
        return edited_text
    asr_lower_set = {t.lower() for t in asr_tokens}
    asr_skels = {t: _consonant_skeleton(t) for t in asr_tokens}

    # Find word tokens in edited_text with their positions
    parts = list(re.finditer(r"[A-Za-z][A-Za-z']*", edited_text))
    if not parts:
        return edited_text

    replacements: list[tuple[int, int, str]] = []
    for idx, m in enumerate(parts):
        tok = m.group(0)
        if len(tok) < 4 or not tok[0].isupper():
            continue
        if tok.lower() in asr_lower_set:
            continue
        # Skip sentence-initial capitalized words
        prefix = edited_text[: m.start()].rstrip()
        if not prefix or prefix.endswith((".", "!", "?", "\n", "\\N", "- ")):
            continue
        # Skip ALL-CAPS acronyms
        if tok.isupper():
            continue

        tok_low = tok.lower()
        tok_skel = _consonant_skeleton(tok)
        matched = False
        for atok in asr_tokens:
            raw_r = SequenceMatcher(None, atok.lower(), tok_low).ratio()
            skel_r = SequenceMatcher(None, asr_skels[atok], tok_skel).ratio() if tok_skel and asr_skels[atok] else 0.0
            if raw_r >= min_sim or skel_r >= max(0.60, min_sim):
                matched = True
                break

        if not matched:
            if len(asr_tokens) == len(parts) and idx < len(asr_tokens) and len(asr_tokens[idx]) >= 3:
                fallback = asr_tokens[idx]
            else:
                fallback = min(
                    (t for t in asr_tokens if len(t) >= 3) or asr_tokens,
                    key=lambda t: (abs(len(t) - len(tok)), 0 if t[0].isupper() else 1),
                )
            if fallback.lower() != tok_low:
                replacements.append((m.start(), m.end(), fallback))

    if not replacements:
        return edited_text
    out = edited_text
    for start, end, repl in reversed(replacements):
        out = out[:start] + repl + out[end:]
    return out


def write_ass_file(
    blocks: list[tuple[float, float, str]],
    output_path: str,
    status_comment: str | None = None,
    sign_blocks: list[tuple[float, float, str]] | None = None,
) -> None:
    """Write styled ASS subtitle file (Layer 0 dialogue + optional Layer 1 Signs)."""
    lines = []
    prev_ended_sentence = True
    for start, end, text in blocks:
        clean = text.strip()
        if not clean:
            continue
        if prev_ended_sentence and clean[0].islower():
            formatted = clean[0].upper() + clean[1:] if len(clean) > 1 else clean.upper()
        else:
            formatted = clean
        plain_for_end = re.sub(r"\{[^}]*\}", "", clean).replace("\\N", " ").rstrip("\"'")
        prev_ended_sentence = plain_for_end.endswith((".", "!", "?"))
        sanitized = _sanitize_ass_text(formatted)
        lines.append(
            f"Dialogue: 0,{format_ass_timestamp(start)},{format_ass_timestamp(end)},Default,,0,0,0,,{sanitized}"
        )

    valid_signs = [(s, e, t.strip()) for s, e, t in (sign_blocks or []) if t and t.strip()]
    for s_start, s_end, s_clean in valid_signs:
        lines.append(
            f"Dialogue: 1,{format_ass_timestamp(s_start)},{format_ass_timestamp(s_end)},Signs,,0,0,0,,{_sanitize_ass_text(s_clean)}"
        )

    styles_block = "\n".join(build_ass_styles(include_signs=len(valid_signs) > 0))
    header = ASS_HEADER.replace(
        f"{_DEFAULT_STYLE_LINE}\n{_SIGNS_STYLE_LINE}", styles_block
    )
    if header == ASS_HEADER and len(valid_signs) == 0:
        header = header.replace(f"\n{_SIGNS_STYLE_LINE}", "")
    if status_comment:
        header = header.replace(
            "; Generated by SRM ONLINE SUBTITLE BOT",
            f"; Generated by SRM ONLINE SUBTITLE BOT\n; {status_comment}",
        )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header)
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


async def _generate_episode_glossary(
    blocks: list[tuple[float, float, str]],
    media_context: str,
    keys: list[str],
    models: list[str],
    session: aiohttp.ClientSession,
) -> str:
    """1-call dynamic episode glossary from filename + first 30 cues (returns '' on low confidence)."""
    sample = " | ".join(b[2].replace("\\N", " ") for b in blocks[:30])[:1600]
    prompt = (
        f"Filename: {media_context or 'unknown'}. First cues: {sample}\n"
        'Identify the show/episode if confident and return ONLY JSON: '
        '{"show": string|null, "terms": [string], "next_episode_title": string|null}. '
        'If unsure of the show/episode, return {"show": null, "terms": [], "next_episode_title": null}.'
    )
    for key in keys[:1]:
        for model_name in models[:2]:
            gen_cfg: dict = {"responseMimeType": "application/json"}
            if model_name.startswith("gemini-2.5"):
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
            try:
                async with session.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                ) as resp:
                    if 200 <= resp.status < 300:
                        data = await resp.json()
                        raw = (
                            data.get("candidates", [{}])[0]
                            .get("content", {})
                            .get("parts", [{}])[0]
                            .get("text", "")
                            .strip()
                        )
                        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.I).strip()
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict) and parsed.get("show"):
                            terms = [str(t).strip() for t in (parsed.get("terms") or []) if str(t).strip()][:20]
                            nxt = parsed.get("next_episode_title")
                            parts = [f"Show: {parsed['show']}"]
                            if terms:
                                parts.append(f"Glossary: {', '.join(terms)}")
                            if nxt:
                                parts.append(f"Next episode title: {nxt}")
                            return ". ".join(parts), terms
            except Exception:
                continue
    return "", []


def is_echo_duplicate(prev_text: str, curr_text: str, threshold: float = 0.60) -> bool:
    """Reject 2nd-pass CPS rewrites that copy >=60% of an adjacent cue's words."""
    clean = lambda s: set(re.findall(r"[a-z0-9']+", re.sub(r"\{[^}]*\}", "", s).lower()))
    a, b = clean(prev_text), clean(curr_text)
    if not a or not b:
        return False
    return (len(a & b) / min(len(a), len(b))) >= threshold


def sanitize_after_gemini(
    blocks: list[tuple[float, float, str]],
    glossary_terms: list[str] | None = None,
    max_chars_per_line: int = MAX_CHARS_PER_LINE,
) -> list[tuple[float, float, str]]:
    """Deterministically enforce italic tag closure, inline hyphens, and glossary casing."""
    glossary_patterns = [
        (re.compile(rf"\b{re.escape(term.strip())}\b", re.IGNORECASE), term.strip())
        for term in (glossary_terms or [])
        if len(term.strip()) >= 3
    ]
    out: list[tuple[float, float, str]] = []
    for s, e, text in blocks:
        t = _sanitize_ass_text(text)
        dual = _normalize_dual_speaker(t, max_chars_per_line)
        if dual is not None:
            t = dual
        for pat, canonical in glossary_patterns:
            t = pat.sub(canonical, t)
        out.append((s, e, t))
    return out


async def condense_over_cps_with_gemini(
    blocks: list[tuple[float, float, str]],
    cps_fails: list[tuple[int, float, int]],
    max_chars_per_line: int = MAX_CHARS_PER_LINE,
) -> list[tuple[float, float, str]]:
    """Micro 2nd-pass Gemini condense ONLY on cues still >20.05 CPS with explicit max_chars."""
    if not blocks or not cps_fails:
        return blocks
    raw_keys = os.getenv("GEMINI_API_KEY", "").strip()
    keys = [k.strip() for k in re.split(r"[,;\s]+", raw_keys) if k.strip()]
    if not keys:
        return blocks

    models = [
        os.getenv("GEMINI_MODEL", "").strip(),
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
    ]
    models = [m for i, m in enumerate(models) if m and m not in models[:i]]
    items = [
        {
            "id": idx,
            "text": re.sub(r"\{[^}]*\}", "", blocks[idx][2]).replace("\\N", " "),
            "max_chars": max_c,
        }
        for idx, _, max_c in cps_fails
        if 0 <= idx < len(blocks)
    ]
    if not items:
        return blocks

    prompt = (
        "Condense each subtitle cue strictly to <= max_chars characters while keeping core meaning and grammar. "
        "Do NOT invent or add new context not present in text. "
        'Return ONLY a JSON array of {"id": number, "text": string}.\n'
        f"Cues:\n{json.dumps(items)}"
    )
    out = list(blocks)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as session:
        for key in keys[:2]:
            for model_name in models:
                gen_cfg: dict = {"responseMimeType": "application/json"}
                if model_name.startswith("gemini-2.5"):
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
                try:
                    async with session.post(
                        url,
                        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                    ) as resp:
                        if 200 <= resp.status < 300:
                            data = await resp.json()
                            raw = (
                                data.get("candidates", [{}])[0]
                                .get("content", {})
                                .get("parts", [{}])[0]
                                .get("text", "")
                                .strip()
                            )
                            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.I).strip()
                            parsed = json.loads(raw)
                            if isinstance(parsed, dict):
                                parsed = parsed.get("cues") or parsed.get("items") or []
                            if isinstance(parsed, list):
                                for item in parsed:
                                    if not isinstance(item, dict):
                                        continue
                                    cid = item.get("id")
                                    nt = str(item.get("text", "")).strip()
                                    if isinstance(cid, int) and 0 <= cid < len(out) and nt:
                                        orig_plain = re.sub(r"\{[^}]*\}", "", out[cid][2]).replace("\\N", " ")
                                        if len(re.sub(r"\{[^}]*\}", "", nt)) >= len(orig_plain):
                                            continue
                                        has_top = out[cid][2].startswith("{\\an8}")
                                        has_italic = "{\\i1}" in out[cid][2]
                                        dual = _normalize_dual_speaker(nt, max_chars_per_line)
                                        if dual is not None:
                                            formatted = dual
                                        else:
                                            single = " ".join(nt.replace("\n", " ").replace("\\N", " ").split())
                                            if len(single) > max_chars_per_line:
                                                l1, l2 = _find_best_split(single.split(), max_chars_per_line)
                                                formatted = f"{l1}\\N{l2}" if l2 else l1
                                            else:
                                                formatted = single
                                        if has_italic and "{\\i1}" not in formatted:
                                            formatted = f"{{\\i1}}{formatted}{{\\i0}}"
                                        out[cid] = (out[cid][0], out[cid][1], ("{\\an8}" + formatted) if has_top else formatted)
                                return out
                except Exception:
                    continue
    return out


_CREDIT_SIGN_RE = re.compile(
    r"^(?:Animation Production|Creative Producer|Executive Producer|Producer|Director|Series Composition|"
    r"Character Design|Music|Original Work|Cast|Screenplay|Art Director|Sound Director|Storyboard|Episode Director)\s*:",
    re.I,
)


async def translate_sign_events_with_gemini(
    sign_events: list[tuple[float, float, str]],
    media_context: str = "",
) -> list[tuple[float, float, str]]:
    """Batch-translate unique Japanese on-screen sign strings into concise English in 1 Gemini call."""
    if not sign_events:
        return []
    raw_keys = os.getenv("GEMINI_API_KEY", "").strip()
    keys = [k.strip() for k in re.split(r"[,;\s]+", raw_keys) if k.strip()]
    if not keys:
        return []
    unique_raw = list(dict.fromkeys(txt for _, _, txt in sign_events if txt.strip()))
    if not unique_raw:
        return []
    models = [
        os.getenv("GEMINI_MODEL", "").strip(),
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
    ]
    models = [m for i, m in enumerate(models) if m and m not in models[:i]]
    payload_items = [{"id": i, "text": t} for i, t in enumerate(unique_raw)]
    prompt = (
        f"Translate these Japanese anime on-screen signs/title cards into concise English (<= 42 chars). "
        f"{f'Media: {media_context}. ' if media_context else ''}"
        'Set text to "" for opening/ending staff credits (e.g. Director, Producer, Animation Production, Music, Original Work, Cast) or noise; '
        'translate ONLY episode title cards, location signs, and story text. '
        'Return ONLY a JSON array of {"id": number, "text": string}.\n'
        f"Signs:\n{json.dumps(payload_items, ensure_ascii=False)}"
    )
    trans_map: dict[int, str] = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
        for key in keys[:2]:
            for model_name in models:
                gen_cfg: dict = {"responseMimeType": "application/json"}
                if model_name.startswith("gemini-2.5"):
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
                try:
                    async with session.post(
                        url,
                        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                    ) as resp:
                        if 200 <= resp.status < 300:
                            data = await resp.json()
                            raw = (
                                data.get("candidates", [{}])[0]
                                .get("content", {})
                                .get("parts", [{}])[0]
                                .get("text", "")
                                .strip()
                            )
                            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.I).strip()
                            parsed = json.loads(raw)
                            if isinstance(parsed, dict):
                                parsed = parsed.get("signs") or parsed.get("items") or []
                            if isinstance(parsed, list):
                                for item in parsed:
                                    if isinstance(item, dict) and isinstance(item.get("id"), int):
                                        trans_map[item["id"]] = str(item.get("text", "")).strip()
                                break
                except Exception:
                    continue
            if trans_map:
                break
    if not trans_map:
        return []
    out: list[tuple[float, float, str]] = []
    for s, e, raw_txt in sign_events:
        idx = unique_raw.index(raw_txt) if raw_txt in unique_raw else -1
        en = trans_map.get(idx, "").strip()
        if not en or _CREDIT_SIGN_RE.match(en):
            continue
        if out and out[-1][2] == en and (s - out[-1][1]) <= 0.5:
            out[-1] = (out[-1][0], max(out[-1][1], e), en)
        else:
            out.append((s, e, en))
    return out


async def refine_blocks_with_gemini(
    blocks: list[tuple[float, float, str]],
    media_context: str = "",
    max_chars_per_line: int = MAX_CHARS_PER_LINE,
) -> tuple[list[tuple[float, float, str]], str]:
    """ID-locked 70-cue Gemini editorial polish pass; returns (polished_blocks, status_comment)."""
    if not blocks:
        return blocks, "Gemini: SKIPPED (no cues)"
    raw_keys = os.getenv("GEMINI_API_KEY", "").strip()
    keys = [k.strip() for k in re.split(r"[,;\s]+", raw_keys) if k.strip()]
    if not keys:
        return blocks, "Gemini: SKIPPED (no GEMINI_API_KEY)"

    refined = list(blocks)
    batch_size = 70
    overlap = 5
    applied_batches = 0
    total_batches = 0
    used_model = ""
    last_err = ""
    models = [
        os.getenv("GEMINI_MODEL", "").strip(),
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
        "gemini-2.5-flash",
    ]
    models = [m for i, m in enumerate(models) if m and m not in models[:i]]

    import asyncio

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=45)) as session:
        glossary_note, glossary_terms = await _generate_episode_glossary(refined, media_context, keys, models, session)
        ctx_prefix = " | ".join(x for x in (f"Media context: {media_context}" if media_context else "", glossary_note) if x)
        async def _process_range(s_idx: int, e_idx: int) -> None:
            nonlocal applied_batches, total_batches, used_model, last_err
            ctx_start = max(0, s_idx - overlap)
            ctx_cues = [
                {"id": i, "text": refined[i][2].replace("\\N", " ")}
                for i in range(ctx_start, s_idx)
            ]
            edit_cues = []
            for i in range(s_idx, e_idx):
                txt_clean = refined[i][2].replace("\\N", " ")
                dur_i = max(0.1, refined[i][1] - refined[i][0])
                obj = {"id": i, "text": txt_clean}
                if (len(txt_clean) / dur_i) > 20.0:
                    obj["condense"] = True
                edit_cues.append(obj)
            prompt = (
                f"You are a senior Netflix subtitle editor. "
                f"{f'{ctx_prefix}. ' if ctx_prefix else ''}"
                "Fix ASR errors, US English spelling/capitalization (e.g. Chimera Ant(s), Master Knov, Killua, Gon Freecss, Grudge and Dread), and punctuation in the edit cues. "
                "DEEPGRAM RULES: Deepgram never outputs exclamation marks (!), so restore natural '!' on shouted, angry, urgent, or excited anime dialogue (e.g. 'Protect Gon!', 'Run away!', 'Shut up!', 'Why, you!', 'You brat!'). "
                "Add trailing '...' on incomplete cut-off clauses (e.g. 'I will...', 'Because...', 'So how...', 'Wait right there, you...'). "
                "PHONETIC RULE: Only replace a misspelled proper noun or lore word with one that sounds phonetically similar to the ASR word "
                "(e.g. Lumi->Illumi, Kewa->Killua, Kinoa->Killua, God->Gon, Home->Palm, hand->ant, No again->Knov again, Not that->Not bad, Phaeton->Feitan, Finks->Phinks); "
                "NEVER replace a word that is already a valid character name (e.g. Gon, Killua, Kite, Palm, Knov) with a different character's name, and never map Kinoa->Gon. "
                'STRICTLY 1-to-1 per ID: NEVER fold words from cue N+1 into cue N and clear N+1. '
                "Never delete a separate speaker's reaction/question inside a cue (e.g. preserve 'Did he say precious?') and never drop a sentence subject like 'I'. "
                'If two speakers exchange rapid Q&A/interruption lines in one cue (e.g. "Are you sure? Yeah. It\'s worth a lot.", "That\'s what. Well, knock it off.", "something happen? Not really."), format as "- Line 1\\n- Line 2", and ALWAYS preserve existing leading "- " speaker prefixes verbatim. '
                'NETFLIX ITALICS: Wrap off-screen narration, episode recaps, inner thoughts, and phone/radio voices in {\\i1}...{\\i0}. '
                'Set text to "" ONLY for pure ASR hallucinations, untranslated foreign song noise, or exact duplicates. '
                f"Keep normal cues verbatim; for cues with condense:true, MUST trim filler/redundant words to stay <=20 CPS, but NEVER delete trailing words that connect grammatically to the next ID (e.g. before 'to normal.'). Keep each cue <= {min(72, max_chars_per_line * 2)} chars. "
                'Return ONLY a JSON array of {"id": number, "text": string}.\n'
                + (f"Read-only context:\n{json.dumps(ctx_cues)}\n" if ctx_cues else "")
                + f"Edit these cues:\n{json.dumps(edit_cues)}"
            )

            updated_map: dict[int, str] | None = None
            for key in keys:
                for model_name in models:
                    gen_cfg: dict = {"responseMimeType": "application/json"}
                    if model_name.startswith("gemini-2.5"):
                        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                    payload = {
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": gen_cfg,
                    }
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
                    for attempt in range(2):
                        try:
                            async with session.post(url, json=payload) as resp:
                                if 200 <= resp.status < 300:
                                    data = await resp.json()
                                    raw_txt = (
                                        data.get("candidates", [{}])[0]
                                        .get("content", {})
                                        .get("parts", [{}])[0]
                                        .get("text", "")
                                        .strip()
                                    )
                                    raw_txt = re.sub(r"^```(?:json)?|```$", "", raw_txt, flags=re.I).strip()
                                    parsed = json.loads(raw_txt)
                                    if isinstance(parsed, dict):
                                        parsed = parsed.get("cues") or parsed.get("items") or parsed.get("results") or []
                                    if isinstance(parsed, list):
                                        mp = {}
                                        for item in parsed:
                                            if not isinstance(item, dict):
                                                continue
                                            try:
                                                cid = int(item.get("id", -1))
                                            except (TypeError, ValueError):
                                                continue
                                            if s_idx <= cid < e_idx:
                                                mp[cid] = str(item.get("text", "")).strip()
                                        if mp:
                                            updated_map = mp
                                            used_model = model_name
                                            break
                                else:
                                    err_txt = await resp.text()
                                    try:
                                        err_msg = json.loads(err_txt).get("error", {}).get("message", "")
                                    except Exception:
                                        err_msg = err_txt[:100]
                                    last_err = f"HTTP {resp.status} ({model_name}): {err_msg[:90]}"
                                    if resp.status in (429, 503) and attempt == 0:
                                        await asyncio.sleep(1.5)
                                        continue
                                    break
                        except Exception as exc:
                            last_err = f"{type(exc).__name__}: {str(exc)[:80]}"
                            break
                    if updated_map is not None:
                        break
                if updated_map is not None:
                    break

            if updated_map is not None:
                total_batches += 1
                applied_batches += 1
                for i in range(s_idx, e_idx):
                    if i not in updated_map:
                        continue
                    nt = guard_proper_noun_edits(blocks[i][2].replace("\\N", " "), updated_map[i])
                    dual = _normalize_dual_speaker(nt, max_chars_per_line)
                    if not nt or is_hallucinated_text(nt):
                        refined[i] = (refined[i][0], refined[i][1], "")
                    elif dual is not None:
                        refined[i] = (refined[i][0], refined[i][1], dual)
                    else:
                        single = " ".join(nt.replace("\n", " ").replace("\\N", " ").split())
                        is_ital = single.startswith("{\\i1}") and single.endswith("{\\i0}")
                        core_txt = single[5:-5].strip() if is_ital else single
                        if len(core_txt) > max_chars_per_line:
                            l1, l2 = _find_best_split(core_txt.split(), max_chars_per_line)
                            nt = f"{l1}\\N{l2}" if l2 else l1
                        else:
                            nt = core_txt
                        if is_ital and nt:
                            nt = f"{{\\i1}}{nt}{{\\i0}}"
                        refined[i] = (refined[i][0], refined[i][1], nt)
                # Preserve end timestamp if Gemini folded cue i+1 into cue i
                for i in range(s_idx, e_idx - 1):
                    if (
                        refined[i][2].strip()
                        and not refined[i + 1][2].strip()
                        and (refined[i + 1][0] - refined[i][1]) <= 1.5
                        and len(refined[i][2]) > len(blocks[i][2]) + 8
                    ):
                        refined[i] = (refined[i][0], max(refined[i][1], refined[i + 1][1]), refined[i][2])
            elif (e_idx - s_idx) > 25:
                mid = (s_idx + e_idx) // 2
                await _process_range(s_idx, mid)
                await _process_range(mid, e_idx)
            else:
                total_batches += 1

        for start_idx in range(0, len(refined), batch_size):
            end_idx = min(start_idx + batch_size, len(refined))
            await _process_range(start_idx, end_idx)

    out = sanitize_after_gemini([(s, e, t) for s, e, t in refined if t.strip()], glossary_terms, max_chars_per_line)
    status = (
        f"Gemini: OK ({used_model}, {applied_batches}/{total_batches} batches)"
        if applied_batches > 0
        else f"Gemini: SKIPPED ({last_err or 'no response'})"
    )
    return out, status
