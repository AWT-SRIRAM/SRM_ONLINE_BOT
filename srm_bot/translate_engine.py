"""Cloud Tamil translation engine (Google Translate free + optional Groq LLM)."""

import asyncio
import json
from typing import Awaitable, Callable
import aiohttp
from deep_translator import GoogleTranslator

from .config import (
    GROQ_API_KEY,
    GROQ_LLM_MODEL,
    HF_NLLB_MODEL,
    HF_TOKEN,
    TRANSLATE_BACKEND,
)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
HF_INFERENCE_URL = f"https://router.huggingface.co/hf-inference/models/{HF_NLLB_MODEL}"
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
    "ta": "tam_Taml",
}


def _translate_google_batch_sync(texts: list[str], src_lang: str) -> list[str]:
    translator = GoogleTranslator(source=src_lang or "auto", target="ta")
    # deep-translator supports translate_batch and handles empty strings safely
    results = translator.translate_batch(texts)
    return [r if r else orig for r, orig in zip(results, texts)]


async def _translate_google(
    texts: list[str],
    src_lang: str,
    progress_cb: Callable[[int], Awaitable[None]] | None = None,
) -> list[str]:
    chunk_size = 40
    total = len(texts)
    translated: list[str] = []

    for i in range(0, total, chunk_size):
        chunk = texts[i : i + chunk_size]
        try:
            batch_out = await asyncio.to_thread(
                _translate_google_batch_sync, chunk, src_lang
            )
            translated.extend(batch_out)
        except Exception:
            # Fallback line-by-line if a batch fails
            for line in chunk:
                try:
                    single = await asyncio.to_thread(
                        GoogleTranslator(source=src_lang or "auto", target="ta").translate,
                        line,
                    )
                    translated.append(single or line)
                except Exception:
                    translated.append(line)

        if progress_cb:
            percent = min(100, (i + len(chunk)) * 100 // total)
            await progress_cb(percent)

    return translated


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
                "content": "You are an expert subtitle translator. Output valid JSON only.",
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
    async with session.post(GROQ_CHAT_URL, json=payload, headers=headers) as resp:
        if resp.status != 200:
            return None
        data = await resp.json()
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        out = [str(parsed.get(str(idx), "")) for idx in range(len(chunk))]
        if any(not item.strip() for item in out):
            return None
        return out


async def _translate_groq(
    texts: list[str],
    src_lang: str,
    progress_cb: Callable[[int], Awaitable[None]] | None = None,
) -> list[str]:
    chunk_size = 35
    total = len(texts)
    translated: list[str] = []
    timeout = aiohttp.ClientTimeout(total=120)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for i in range(0, total, chunk_size):
            chunk = texts[i : i + chunk_size]
            batch_out = None
            try:
                batch_out = await _translate_groq_chunk(session, chunk, src_lang)
            except Exception:
                batch_out = None

            if batch_out is None:
                # Seamless fallback to free Google Translate for this chunk
                batch_out = await asyncio.to_thread(
                    _translate_google_batch_sync, chunk, src_lang
                )

            translated.extend(batch_out)
            if progress_cb:
                percent = min(100, (i + len(chunk)) * 100 // total)
                await progress_cb(percent)

    return translated


async def _translate_nllb_hf(
    texts: list[str],
    src_lang: str,
    progress_cb: Callable[[int], Awaitable[None]] | None = None,
) -> list[str]:
    src_nllb = LANG_TO_NLLB.get(src_lang, "eng_Latn")
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    chunk_size = 20
    total = len(texts)
    translated: list[str] = []
    timeout = aiohttp.ClientTimeout(total=120)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for i in range(0, total, chunk_size):
            chunk = texts[i : i + chunk_size]
            batch_out = None
            try:
                payload = {
                    "inputs": chunk,
                    "parameters": {"src_lang": src_nllb, "tgt_lang": "tam_Taml"},
                    "options": {"wait_for_model": True},
                }
                async with session.post(
                    HF_INFERENCE_URL, json=payload, headers=headers
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if isinstance(data, list) and len(data) == len(chunk):
                            batch_out = [
                                item.get("translation_text", "") or orig
                                for item, orig in zip(data, chunk)
                            ]
            except Exception:
                batch_out = None

            if batch_out is None:
                batch_out = await asyncio.to_thread(
                    _translate_google_batch_sync, chunk, src_lang
                )

            translated.extend(batch_out)
            if progress_cb:
                percent = min(100, (i + len(chunk)) * 100 // total)
                await progress_cb(percent)

    return translated


async def translate_to_tamil(
    texts: list[str],
    src_lang: str = "auto",
    progress_cb: Callable[[int], Awaitable[None]] | None = None,
) -> list[str]:
    """Translate subtitle lines to Tamil while preserving empty/blank lines."""
    if not texts:
        return texts

    non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
    if not non_empty_indices:
        return texts

    filtered = [texts[i].replace("\\N", " \n ") for i in non_empty_indices]

    if TRANSLATE_BACKEND == "groq" and GROQ_API_KEY:
        translated_filtered = await _translate_groq(filtered, src_lang, progress_cb)
    elif TRANSLATE_BACKEND == "nllb" and HF_TOKEN:
        translated_filtered = await _translate_nllb_hf(filtered, src_lang, progress_cb)
    else:
        translated_filtered = await _translate_google(filtered, src_lang, progress_cb)

    result = list(texts)
    for idx, trans in zip(non_empty_indices, translated_filtered):
        result[idx] = trans.replace("\n", "\\N").strip()
    return result
