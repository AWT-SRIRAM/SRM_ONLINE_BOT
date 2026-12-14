"""Cloud Tamil translation engine (Google Translate + Groq LLM + HF NLLB + MyMemory fallback)."""

import asyncio
import html
import json
import re
from typing import Awaitable, Callable
import aiohttp

try:
    from deep_translator import GoogleTranslator
except ImportError:
    GoogleTranslator = None

from .config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_LLM_MODEL,
    HF_NLLB_MODEL,
    HF_TOKEN,
    TRANSLATE_BACKEND,
)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_GENERATE_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)
HF_INFERENCE_URL = f"https://router.huggingface.co/hf-inference/models/{HF_NLLB_MODEL}"
MYMEMORY_URL = "https://api.mymemory.translated.net/get"
GOOGLE_MOBILE_URL = "https://translate.google.com/m"

LANG_TO_NLLB = {
    "en": "eng_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
    "te": "tel_Telu",
    "ml": "mal_Mlym",
    "kn": "kan_Knda",
    "ta": "tam_Taml",
}

_GOOGLE_LANG_MAP = {
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
    "he": "iw",
    "nb": "no",
    "fil": "tl",
}


def _normalize_google_lang(lang: str | None) -> str:
    if not lang:
        return "auto"
    low = lang.strip().lower()
    if low in _GOOGLE_LANG_MAP:
        return _GOOGLE_LANG_MAP[low]
    if len(low) == 2 and low.isalpha():
        return low
    return "auto"


def _normalize_mymemory_lang(lang: str | None) -> str:
    low = (lang or "en").strip().lower()
    if not low or low == "auto":
        return "en"
    if low.startswith("zh"):
        return "zh-CN"
    return low if len(low) == 2 and low.isalpha() else "en"


def _chunk_by_budget(
    texts: list[str], max_items: int = 30, max_chars: int = 3600
) -> list[list[str]]:
    """Split texts into batches respecting both line count and character limit."""
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_chars = 0
    for item in texts:
        item_len = len(item) + 4
        if cur and (len(cur) >= max_items or cur_chars + item_len > max_chars):
            batches.append(cur)
            cur = []
            cur_chars = 0
        cur.append(item)
        cur_chars += item_len
    if cur:
        batches.append(cur)
    return batches


_RESULT_CONTAINER_RE = re.compile(
    r'<div[^>]*class=["\']result-container["\'][^>]*>(.*?)</div>', re.S
)


async def _google_mobile_request(
    session: aiohttp.ClientSession, text: str, sl: str
) -> str | None:
    params = {"sl": sl, "tl": "ta", "q": text}
    headers = {"User-Agent": "Mozilla/5.0"}
    async with session.get(GOOGLE_MOBILE_URL, params=params, headers=headers) as resp:
        if resp.status != 200:
            return None
        body = await resp.text()
        match = _RESULT_CONTAINER_RE.search(body)
        if not match:
            return None
        return html.unescape(match.group(1)).strip()


async def _translate_google_chunk(
    session: aiohttp.ClientSession, chunk: list[str], src_lang: str
) -> list[str] | None:
    google_src = _normalize_google_lang(src_lang)
    # Encode internal newlines so each subtitle entry occupies exactly one line
    single_lines = [line.replace("\n", " [[NL]] ") for line in chunk]
    joined = "\n".join(single_lines)

    translated_joined = await _google_mobile_request(session, joined, google_src)
    if translated_joined is None and google_src != "auto":
        translated_joined = await _google_mobile_request(session, joined, "auto")

    if translated_joined is not None:
        split_lines = translated_joined.splitlines()
        if len(split_lines) == len(chunk):
            return [
                (ln.replace("[[NL]]", "\n").strip() or orig)
                for ln, orig in zip(split_lines, chunk)
            ]

    # Fallback: concurrent per-line async calls for this chunk only
    sem = asyncio.Semaphore(6)

    async def _one(line: str) -> str:
        async with sem:
            res = await _google_mobile_request(session, line, google_src)
            return res.strip() if res else ""

    per_line = await asyncio.gather(*(_one(line) for line in chunk))
    if all(not r for r in per_line):
        return None
    return [r if r else orig for r, orig in zip(per_line, chunk)]


async def _translate_mymemory_chunk(
    session: aiohttp.ClientSession, chunk: list[str], src_lang: str
) -> list[str]:
    sl = _normalize_mymemory_lang(src_lang)
    sem = asyncio.Semaphore(5)

    async def _one(line: str) -> str:
        if len(line) > 480:
            return line
        async with sem:
            try:
                async with session.get(
                    MYMEMORY_URL,
                    params={"q": line, "langpair": f"{sl}|ta"},
                    headers={"User-Agent": "SRMSubtitleBot/2.0"},
                    timeout=aiohttp.ClientTimeout(total=6),
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        txt = (
                            (data.get("responseData") or {})
                            .get("translatedText", "")
                            .strip()
                        )
                        upper = txt.upper()
                        if (
                            txt
                            and "MYMEMORY WARNING" not in upper
                            and "QUERY LENGTH LIMIT" not in upper
                        ):
                            return txt
            except Exception:
                pass
            return line

    return list(await asyncio.gather(*(_one(line) for line in chunk)))


def _extract_json_object(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S)
    return json.loads(cleaned)


async def _translate_groq_chunk(
    session: aiohttp.ClientSession, chunk: list[str], src_lang: str
) -> list[str] | None:
    numbered = {str(idx): text for idx, text in enumerate(chunk)}
    prompt = (
        f"Translate the following subtitle lines from '{src_lang}' to natural, "
        "conversational Tamil suitable for movies and anime. "
        "Preserve line breaks (\\N) if present. "
        "Return ONLY a JSON object mapping the exact same string indices to Tamil strings.\n\n"
        + json.dumps(numbered, ensure_ascii=False)
    )
    payload = {
        "model": GROQ_LLM_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are an expert Tamil subtitle translator. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(2):
        async with session.post(GROQ_CHAT_URL, json=payload, headers=headers) as resp:
            if resp.status == 429 and attempt == 0:
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 3.0
                await asyncio.sleep(min(delay, 6.0))
                continue
            if resp.status != 200:
                return None
            data = await resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = _extract_json_object(content)
            out = [str(parsed.get(str(idx), "")).strip() for idx in range(len(chunk))]
            missing = [i for i, item in enumerate(out) if not item]
            if missing and len(missing) < len(chunk):
                fb = await _translate_mymemory_chunk(
                    session, [chunk[i] for i in missing], src_lang
                )
                for i, val in zip(missing, fb):
                    out[i] = val
            elif len(missing) == len(chunk):
                return None
            return out
    return None


_GEMINI_SAFETY = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


async def _translate_gemini_chunk(
    session: aiohttp.ClientSession,
    chunk: list[str],
    src_lang: str,
    _allow_split: bool = True,
) -> list[str] | None:
    numbered = {str(idx): text for idx, text in enumerate(chunk)}
    prompt = (
        f"Translate the following subtitle lines from '{src_lang}' to natural, "
        "conversational Tamil suitable for movies and anime. "
        "Preserve line breaks (\\N) if present. "
        "Return ONLY a JSON object mapping the exact same string indices to Tamil strings.\n\n"
        + json.dumps(numbered, ensure_ascii=False)
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "safetySettings": _GEMINI_SAFETY,
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(4):
        async with session.post(
            GEMINI_GENERATE_URL, params={"key": GEMINI_API_KEY}, json=payload
        ) as resp:
            if resp.status == 429 and attempt < 3:
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else (12.0 * (attempt + 1))
                await asyncio.sleep(min(delay, 35.0))
                continue
            if resp.status != 200:
                return None
            data = await resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                break
            parts = (candidates[0].get("content") or {}).get("parts") or []
            content = "".join(p.get("text", "") for p in parts)
            try:
                parsed = _extract_json_object(content)
            except Exception:
                break
            out = [str(parsed.get(str(idx), "")).strip() for idx in range(len(chunk))]
            missing = [i for i, item in enumerate(out) if not item]
            if len(missing) == len(chunk):
                break
            if missing:
                for i in missing:
                    out[i] = chunk[i]
            return out

    if _allow_split and len(chunk) > 10:
        mid = len(chunk) // 2
        left = await _translate_gemini_chunk(session, chunk[:mid], src_lang, _allow_split=False)
        right = await _translate_gemini_chunk(session, chunk[mid:], src_lang, _allow_split=False)
        if left is not None and right is not None:
            return left + right
    return None


async def _translate_nllb_chunk(
    session: aiohttp.ClientSession, chunk: list[str], src_lang: str
) -> list[str] | None:
    src_nllb = LANG_TO_NLLB.get(src_lang, "eng_Latn")
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "inputs": chunk,
        "parameters": {"src_lang": src_nllb, "tgt_lang": "tam_Taml"},
        "options": {"wait_for_model": True},
    }
    async with session.post(HF_INFERENCE_URL, json=payload, headers=headers) as resp:
        if resp.status != 200:
            return None
        data = await resp.json()
        if isinstance(data, list) and len(data) == len(chunk):
            return [
                item.get("translation_text", "") or orig
                for item, orig in zip(data, chunk)
            ]
    return None


async def translate_to_tamil(
    texts: list[str],
    src_lang: str = "auto",
    progress_cb: Callable[[int], Awaitable[None]] | None = None,
) -> list[str]:
    """Translate subtitle lines to Tamil with multi-tier fallback."""
    if not texts:
        return texts

    if (src_lang or "").strip().lower() == "ta":
        if progress_cb:
            await progress_cb(100)
        return list(texts)

    non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
    if not non_empty_indices:
        return texts

    filtered = [texts[i].replace("\\N", " \n ") for i in non_empty_indices]
    unique_texts = list(dict.fromkeys(filtered))
    use_gemini = TRANSLATE_BACKEND == "gemini" and bool(GEMINI_API_KEY)
    batches = _chunk_by_budget(
        unique_texts,
        max_items=60 if use_gemini else 20,
        max_chars=4500 if use_gemini else 1800,
    )
    total = len(unique_texts)
    done = 0
    results_by_idx: list[list[str] | None] = [None] * len(batches)
    google_blocked = False
    sem = asyncio.Semaphore(3 if use_gemini else (2 if len(batches) > 8 else 3))
    timeout = aiohttp.ClientTimeout(total=120)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def _process_batch(idx: int, batch: list[str]) -> None:
            nonlocal done, google_blocked
            async with sem:
                batch_out: list[str] | None = None

                # Tier 1: Configured primary backend
                try:
                    if use_gemini:
                        batch_out = await _translate_gemini_chunk(session, batch, src_lang)
                    elif TRANSLATE_BACKEND == "groq" and GROQ_API_KEY:
                        batch_out = await _translate_groq_chunk(session, batch, src_lang)
                    elif TRANSLATE_BACKEND == "nllb" and HF_TOKEN:
                        batch_out = await _translate_nllb_chunk(session, batch, src_lang)
                    elif not google_blocked:
                        batch_out = await _translate_google_chunk(session, batch, src_lang)
                        if batch_out is None:
                            google_blocked = True
                except Exception:
                    if TRANSLATE_BACKEND == "google":
                        google_blocked = True
                    batch_out = None

                # Tier 2: Gemini automatic fallback when available
                if batch_out is None and GEMINI_API_KEY and not use_gemini:
                    try:
                        batch_out = await _translate_gemini_chunk(session, batch, src_lang)
                    except Exception:
                        batch_out = None

                # Tier 3: Groq LLM automatic fallback (skip if Groq was already Tier 1)
                if batch_out is None and GROQ_API_KEY and TRANSLATE_BACKEND != "groq":
                    try:
                        batch_out = await _translate_groq_chunk(session, batch, src_lang)
                    except Exception:
                        batch_out = None

                # Tier 4: Cloud-safe MyMemory free fallback
                if batch_out is None:
                    batch_out = await _translate_mymemory_chunk(session, batch, src_lang)

                results_by_idx[idx] = batch_out
                done += len(batch)
                if progress_cb:
                    percent = min(100, done * 100 // total)
                    await progress_cb(percent)

        await asyncio.gather(*(_process_batch(i, b) for i, b in enumerate(batches)))

    translated_unique = [
        line for part in results_by_idx if part for line in part
    ]
    translation_map = dict(zip(unique_texts, translated_unique))
    translated_filtered = [translation_map.get(t, t) for t in filtered]

    result = list(texts)
    for idx, trans in zip(non_empty_indices, translated_filtered):
        result[idx] = trans.replace("\n", "\\N").strip()
    return result
