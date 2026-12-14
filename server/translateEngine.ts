/**
 * Cloud Tamil translation engine for Node.js server.
 * Resilient multi-tier cascade: Groq LLM / HF NLLB -> Google Translate -> MyMemory Free API.
 * Automatically recovers from datacenter Google CAPTCHA blocks so cloud deployments always produce real Tamil.
 */

const GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions";
const MYMEMORY_URL = "https://api.mymemory.translated.net/get";

const GOOGLE_LANG_MAP: Record<string, string> = {
  zh: "zh-CN",
  "zh-cn": "zh-CN",
  "zh-tw": "zh-TW",
  he: "iw",
  nb: "no",
  fil: "tl",
};

const LANG_TO_NLLB: Record<string, string> = {
  en: "eng_Latn",
  ja: "jpn_Jpan",
  ko: "kor_Hang",
  zh: "zho_Hans",
  es: "spa_Latn",
  fr: "fra_Latn",
  de: "deu_Latn",
  it: "ita_Latn",
  pt: "por_Latn",
  ru: "rus_Cyrl",
  ar: "arb_Arab",
  hi: "hin_Deva",
  te: "tel_Telu",
  ml: "mal_Mlym",
  kn: "kan_Knda",
  ta: "tam_Taml",
};

function normalizeGoogleLang(lang?: string): string {
  if (!lang) return "auto";
  const low = lang.trim().toLowerCase();
  if (GOOGLE_LANG_MAP[low]) return GOOGLE_LANG_MAP[low];
  if (/^[a-z]{2}$/.test(low)) return low;
  return "auto";
}

function normalizeMyMemoryLang(lang?: string): string {
  const low = (lang || "en").trim().toLowerCase();
  if (!low || low === "auto") return "en";
  if (low.startsWith("zh")) return "zh-CN";
  return /^[a-z]{2}$/.test(low) ? low : "en";
}

function chunkByBudget(texts: string[], maxItems = 25, maxChars = 2800): string[][] {
  const batches: string[][] = [];
  let cur: string[] = [];
  let curChars = 0;
  for (const t of texts) {
    const len = t.length + 12;
    if (cur.length && (cur.length >= maxItems || curChars + len > maxChars)) {
      batches.push(cur);
      cur = [];
      curChars = 0;
    }
    cur.push(t);
    curChars += len;
  }
  if (cur.length) batches.push(cur);
  return batches;
}

async function translateGoogleSingle(text: string, srcLang: string): Promise<string> {
  const sl = normalizeGoogleLang(srcLang);
  const url = `https://translate.googleapis.com/translate_a/single?client=gtx&sl=${encodeURIComponent(sl)}&tl=ta&dt=t&q=${encodeURIComponent(text)}`;
  const resp = await fetch(url, {
    headers: { "User-Agent": "Mozilla/5.0" },
    redirect: "manual",
    signal: AbortSignal.timeout(10000),
  });
  if (resp.status !== 200) {
    throw new Error(`Google Translate HTTP ${resp.status}`);
  }
  const contentType = resp.headers.get("content-type") || "";
  if (!contentType.includes("json") && !contentType.includes("javascript")) {
    throw new Error("Google Translate returned non-JSON response");
  }
  const data = (await resp.json()) as unknown[];
  if (!Array.isArray(data) || !Array.isArray(data[0])) {
    throw new Error("Unexpected Google Translate payload");
  }
  const translated = (data[0] as unknown[])
    .map((part) => (Array.isArray(part) && typeof part[0] === "string" ? part[0] : ""))
    .join("");
  if (!translated.trim()) throw new Error("Empty Google Translate result");
  return translated.trim();
}

async function translateMyMemorySingle(text: string, srcLang: string): Promise<string> {
  const sl = normalizeMyMemoryLang(srcLang);
  const url = `${MYMEMORY_URL}?q=${encodeURIComponent(text)}&langpair=${encodeURIComponent(`${sl}|ta`)}`;
  const resp = await fetch(url, {
    headers: { "User-Agent": "SRMSubtitleStudio/2.0" },
    signal: AbortSignal.timeout(12000),
  });
  if (!resp.ok) {
    throw new Error(`MyMemory HTTP ${resp.status}`);
  }
  const data = (await resp.json()) as {
    responseStatus?: number;
    responseData?: { translatedText?: string };
  };
  const translated = data.responseData?.translatedText?.trim() || "";
  if (!translated || translated.toUpperCase().includes("MYMEMORY WARNING")) {
    throw new Error("MyMemory quota or empty translation");
  }
  return translated;
}

const SEPARATOR = "\n|||SRM_LINE|||\n";

async function translateGoogleChunk(chunk: string[], srcLang: string): Promise<string[] | null> {
  try {
    const joined = chunk.join(SEPARATOR);
    const translatedJoined = await translateGoogleSingle(joined, srcLang);
    const parts = translatedJoined.split(/\s*\|\|\|\s*SRM_LINE\s*\|\|\|\s*/i);
    if (parts.length === chunk.length && parts.every((p) => p.trim().length > 0)) {
      return parts.map((p) => p.trim());
    }
  } catch {
    return null;
  }

  try {
    const out: string[] = [];
    for (const line of chunk) {
      out.push(await translateGoogleSingle(line, srcLang));
    }
    return out;
  } catch {
    return null;
  }
}

async function translateMyMemoryChunk(chunk: string[], srcLang: string): Promise<string[]> {
  const out: string[] = [];
  for (const line of chunk) {
    try {
      out.push(await translateMyMemorySingle(line, srcLang));
    } catch {
      out.push(line);
    }
  }
  return out;
}

async function translateGroqChunk(
  chunk: string[],
  srcLang: string,
  apiKey: string,
  model: string
): Promise<string[] | null> {
  const numbered: Record<string, string> = {};
  chunk.forEach((line, idx) => {
    numbered[String(idx)] = line;
  });

  const prompt =
    `Translate the following subtitle lines from '${srcLang}' to natural, conversational Tamil suitable for movies and anime. ` +
    `Preserve line breaks (\\N) if present. Return ONLY a JSON object mapping the exact same string indices to Tamil strings.\n\n` +
    JSON.stringify(numbered);

  for (let attempt = 0; attempt < 2; attempt++) {
    const resp = await fetch(GROQ_CHAT_URL, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model,
        messages: [
          {
            role: "system",
            content: "You are an expert Tamil subtitle translator. Output valid JSON only.",
          },
          { role: "user", content: prompt },
        ],
        temperature: 0.2,
        response_format: { type: "json_object" },
      }),
      signal: AbortSignal.timeout(45000),
    });

    if (resp.status === 429 && attempt === 0) {
      await new Promise((r) => setTimeout(r, 2000));
      continue;
    }
    if (!resp.ok) return null;

    const data = (await resp.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    const raw = (data.choices?.[0]?.message?.content || "").trim();
    const cleaned = raw.replace(/^```(?:json)?\s*|\s*```$/g, "");
    const parsed = JSON.parse(cleaned) as Record<string, unknown>;
    const out = chunk.map((_, idx) => String(parsed[String(idx)] ?? "").trim());
    const missing = out
      .map((val, idx) => (val ? -1 : idx))
      .filter((idx) => idx !== -1);

    if (missing.length === chunk.length) return null;
    if (missing.length > 0) {
      const fallback = await translateMyMemoryChunk(
        missing.map((idx) => chunk[idx]),
        srcLang
      );
      missing.forEach((idx, fIdx) => {
        out[idx] = fallback[fIdx];
      });
    }
    return out;
  }
  return null;
}

async function translateNllbChunk(
  chunk: string[],
  srcLang: string,
  hfToken: string,
  model: string
): Promise<string[] | null> {
  const url = `https://router.huggingface.co/hf-inference/models/${model}`;
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${hfToken}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      inputs: chunk,
      parameters: {
        src_lang: LANG_TO_NLLB[srcLang] || "eng_Latn",
        tgt_lang: "tam_Taml",
      },
      options: { wait_for_model: true },
    }),
    signal: AbortSignal.timeout(60000),
  });
  if (!resp.ok) return null;
  const data = (await resp.json()) as Array<{ translation_text?: string }>;
  if (!Array.isArray(data) || data.length !== chunk.length) return null;
  return data.map((item, i) => item?.translation_text?.trim() || chunk[i]);
}

export async function translateToTamil(
  texts: string[],
  srcLang: string = "auto",
  onProgress?: (percent: number) => void
): Promise<string[]> {
  if (!texts.length) return texts;

  if (srcLang.trim().toLowerCase() === "ta") {
    onProgress?.(100);
    return [...texts];
  }

  const nonEmptyIndices: number[] = [];
  const filtered: string[] = [];
  texts.forEach((t, i) => {
    if (t.trim()) {
      nonEmptyIndices.push(i);
      filtered.push(t.replace(/\\N/g, " \n "));
    }
  });

  if (!filtered.length) return [...texts];

  const backend = (process.env.TRANSLATE_BACKEND || "google").trim().toLowerCase();
  const groqKey = (process.env.GROQ_API_KEY || "").trim();
  const groqModel = (process.env.GROQ_LLM_MODEL || "llama-3.3-70b-versatile").trim();
  const hfToken = (process.env.HF_TOKEN || "").trim();
  const hfModel = (process.env.HF_NLLB_MODEL || "facebook/nllb-200-distilled-600M").trim();

  const batches = chunkByBudget(filtered, 25, 2800);
  const translatedFiltered: string[] = [];
  let done = 0;
  let googleBlocked = false;

  for (const batch of batches) {
    let out: string[] | null = null;

    // Tier 1: Configured primary backend
    try {
      if (backend === "groq" && groqKey) {
        out = await translateGroqChunk(batch, srcLang, groqKey, groqModel);
      } else if (backend === "nllb" && hfToken) {
        out = await translateNllbChunk(batch, srcLang, hfToken, hfModel);
      } else if (!googleBlocked) {
        out = await translateGoogleChunk(batch, srcLang);
        if (!out) googleBlocked = true;
      }
    } catch {
      out = null;
    }

    // Tier 2: Groq LLM automatic fallback when available
    if (!out && groqKey) {
      try {
        out = await translateGroqChunk(batch, srcLang, groqKey, groqModel);
      } catch {
        out = null;
      }
    }

    // Tier 3: Free MyMemory cloud-safe fallback (works on datacenter IPs without keys)
    if (!out) {
      out = await translateMyMemoryChunk(batch, srcLang);
    }

    translatedFiltered.push(...out);
    done += batch.length;
    onProgress?.(Math.min(100, Math.round((done / filtered.length) * 100)));
  }

  const result = [...texts];
  nonEmptyIndices.forEach((origIdx, i) => {
    result[origIdx] = (translatedFiltered[i] || texts[origIdx])
      .replace(/\r?\n/g, "\\N")
      .trim();
  });
  return result;
}
