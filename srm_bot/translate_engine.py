"""Cloud Tamil translation engine (Google Translate + Groq LLM + HF NLLB + MyMemory fallback)."""

import asyncio
import json
import re
from typing import Awaitable, Callable
import aiohttp

try:
    from deep_translator import GoogleTranslator
except ImportError:
    GoogleTranslator = None

from .config import (
    GROQ_API_KEY,
    GROQ_LLM_MODEL,
    HF_NLLB_MODEL,
    HF_TOKEN,
    TRANSLATE_BACKEND,
)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
HF_INFERENCE_URL = f"https://router.huggingface.co/hf-inference/models/{HF_NLLB_MODEL}"
MYMEMORY_URL = "https://api.mymemory.translated.net/get"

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


def _translate_google_batch_sync(texts: list[str], src_lang: str) -> list[str]:
    if GoogleTranslator is None:
        raise RuntimeError("deep_translator not installed")
    google_src = _normalize_google_lang(src_lang)
    try:
        translator = GoogleTranslator(source=google_src, target="ta")
        results = translator.translate_batch(texts)
    except Exception:
        translator = GoogleTranslator(source="auto", target="ta")
        results = translator.translate_batch(texts)
    if not results or all(not r for r in results):
        raise RuntimeError("Google Translate returned empty batch")
    return [r if r else orig for r, orig in zip(results, texts)]


async def _translate_mymemory_chunk(
    session: aiohttp.ClientSession, chunk: list[str], src_lang: str
) -> list[str]:
    sl = _normalize_mymemory_lang(src_lang)
    out: list[str] = []
    for line in chunk:
        try:
            async with session.get(
                MYMEMORY_URL,
                params={"q": line, "langpair": f"{sl}|ta"},
                headers={"User-Agent": "SRMSubtitleBot/2.0"},
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    txt = (data.get("responseData") or {}).get("translatedText", "").strip()
                    if txt and "MYMEMORY WARNING" not in txt.upper():
                        out.append(txt)
                        continue
        except Exception:
            pass
        out.append(line)
    return out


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
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    for attempt in range(2):
        async with session.post(GROQ_CHAT_URL, json=payload, headers=headers) as resp:
            if resp.status == 429 and attempt == 0:
                await asyncio.sleep(2.5)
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
    batches = _chunk_by_budget(filtered, max_items=30, max_chars=3200)
    total = len(filtered)
    done = 0
    translated_filtered: list[str] = []
    google_blocked = False
    timeout = aiohttp.ClientTimeout(total=120)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for batch in batches:
            batch_out: list[str] | None = None

            # Tier 1: Configured primary backend
            try:
                if TRANSLATE_BACKEND == "groq" and GROQ_API_KEY:
                    batch_out = await _translate_groq_chunk(session, batch, src_lang)
                elif TRANSLATE_BACKEND == "nllb" and HF_TOKEN:
                    batch_out = await _translate_nllb_chunk(session, batch, src_lang)
                elif not google_blocked:
                    batch_out = await asyncio.to_thread(
                        _translate_google_batch_sync, batch, src_lang
                    )
            except Exception:
                if TRANSLATE_BACKEND == "google":
                    google_blocked = True
                batch_out = None

            # Tier 2: Groq LLM automatic fallback when available
            if batch_out is None and GROQ_API_KEY:
                try:
                    batch_out = await _translate_groq_chunk(session, batch, src_lang)
                except Exception:
                    batch_out = None

            # Tier 3: Cloud-safe MyMemory free fallback
            if batch_out is None:
                batch_out = await _translate_mymemory_chunk(session, batch, src_lang)

            translated_filtered.extend(batch_out)
            done += len(batch)
            if progress_cb:
                percent = min(100, done * 100 // total)
                await progress_cb(percent)

    result = list(texts)
    for idx, trans in zip(non_empty_indices, translated_filtered):
        result[idx] = trans.replace("\n", "\\N").strip()
    return result
