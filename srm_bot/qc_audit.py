"""Deterministic Netflix TTSG quality-control validator."""

import re

_TAG_RE = re.compile(r"\{[^}]*\}")
_INLINE_DASH_RE = re.compile(r"[.!?…\"']\s+-\s+")


def audit_ass_cues(blocks: list[tuple[float, float, str]]) -> dict:
    """Compute exact Layout, Duration, Gap, and CPS pass rates for subtitle blocks."""
    total = len(blocks)
    if total == 0:
        return {
            "total": 0,
            "layout_pct": 100.0,
            "dur_pct": 100.0,
            "gap_pct": 100.0,
            "cps_pct": 100.0,
            "cps_fails": [],
            "inline_dash_fails": [],
        }

    line_fails: list[int] = []
    dur_fails: list[int] = []
    gap_fails: list[int] = []
    cps_fails: list[tuple[int, float, int]] = []
    inline_dash_fails: list[int] = []

    for i, (s, e, text) in enumerate(blocks):
        clean = _TAG_RE.sub("", text.replace("\n", "\\N"))
        lines = clean.split("\\N")
        dur = e - s
        plain = clean.replace("\\N", " ")
        cps = len(plain) / dur if dur > 0 else 999.0

        if len(lines) > 2 or max((len(l) for l in lines), default=0) > 42:
            line_fails.append(i)
        if not (0.833 <= dur <= 7.0):
            dur_fails.append(i)
        if cps > 20.05:
            cps_fails.append((i, round(cps, 2), max(8, int(dur * 20.0))))
        if i > 0 and (s - blocks[i - 1][1]) < 0.079:
            gap_fails.append(i)
        if _INLINE_DASH_RE.search(clean):
            inline_dash_fails.append(i)

    return {
        "total": total,
        "layout_pct": round((total - len(line_fails)) / total * 100.0, 1),
        "dur_pct": round((total - len(dur_fails)) / total * 100.0, 1),
        "gap_pct": round((max(0, total - 1) - len(gap_fails)) / max(1, total - 1) * 100.0, 1),
        "cps_pct": round((total - len(cps_fails)) / total * 100.0, 1),
        "cps_fails": cps_fails,
        "inline_dash_fails": inline_dash_fails,
    }


def format_audit_comment(audit: dict) -> str:
    """Format a compact one-line QC summary for the ASS [Script Info] header."""
    return (
        f"QC: Layout {audit['layout_pct']}% | Dur {audit['dur_pct']}% | "
        f"Gap {audit['gap_pct']}% | CPS {audit['cps_pct']}%"
    )
