/**
 * Cloud ASR engine for Node.js server (Groq Whisper large-v3-turbo & Deepgram nova-2).
 */

import fs from "node:fs/promises";
import path from "node:path";
import { splitAudioIfNeeded } from "./mediaUtils.ts";
import type { SegmentItem, WordItem } from "./subtitleEngine.ts";

const GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions";
const DEEPGRAM_LISTEN_URL = "https://api.deepgram.com/v1/listen";

const LANG_NAME_TO_CODE: Record<string, string> = {
  english: "en",
  japanese: "ja",
  korean: "ko",
  chinese: "zh",
  mandarin: "zh",
  spanish: "es",
  french: "fr",
  german: "de",
  italian: "it",
  portuguese: "pt",
  russian: "ru",
  arabic: "ar",
  hindi: "hi",
  tamil: "ta",
  telugu: "te",
  malayalam: "ml",
  kannada: "kn",
};

const RETRYABLE_STATUSES = new Set([429, 500, 502, 503, 504]);

function normalizeLang(lang?: string | null): string {
  if (!lang) return "en";
  const low = lang.trim().toLowerCase();
  if (low.length === 2) return low;
  return LANG_NAME_TO_CODE[low] || low.slice(0, 2);
}

interface GroqVerboseResponse {
  language?: string;
  text?: string;
  words?: Array<{ word?: string; start?: number; end?: number }>;
  segments?: Array<{ text?: string; start?: number; end?: number }>;
}

async function transcribeGroqChunk(
  chunkPath: string,
  offset: number,
  language: string | null,
  apiKey: string,
  model: string
): Promise<{ segments: SegmentItem[]; detected: string }> {
  const bytes = await fs.readFile(chunkPath);
  let data: GroqVerboseResponse | null = null;

  let lastError = "Groq transcription failed";

  for (let attempt = 0; attempt < 3; attempt++) {
    const form = new FormData();
    form.append("model", model);
    form.append("response_format", "verbose_json");
    form.append("timestamp_granularities[]", "word");
    form.append("timestamp_granularities[]", "segment");
    form.append("temperature", "0");
    if (language) form.append("language", language);
    form.append(
      "file",
      new Blob([bytes], { type: "audio/mpeg" }),
      path.basename(chunkPath)
    );

    try {
      const resp = await fetch(GROQ_TRANSCRIBE_URL, {
        method: "POST",
        headers: { Authorization: `Bearer ${apiKey}` },
        body: form,
        signal: AbortSignal.timeout(180000),
      });

      if (resp.ok) {
        data = (await resp.json()) as GroqVerboseResponse;
        break;
      }

      const body = await resp.text();
      lastError = `Groq API error (${resp.status}): ${body.slice(0, 240)}`;
      if (RETRYABLE_STATUSES.has(resp.status) && attempt < 2) {
        const retryAfter = Number(resp.headers.get("retry-after"));
        const delayMs =
          Number.isFinite(retryAfter) && retryAfter > 0
            ? Math.min(retryAfter, 20) * 1000
            : 2500 * (attempt + 1);
        await new Promise((r) => setTimeout(r, delayMs));
        continue;
      }
      throw new Error(lastError);
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 2500 * (attempt + 1)));
        continue;
      }
      throw new Error(lastError);
    }
  }

  if (!data) throw new Error(lastError);

  const detected = normalizeLang(data.language || language);
  const rawWords = data.words || [];
  if (rawWords.length > 0) {
    const words: WordItem[] = rawWords
      .filter((w) => (w.word || "").trim().length > 0)
      .map((w) => ({
        word: w.word || "",
        start: Number(w.start || 0) + offset,
        end: Number(w.end || 0) + offset,
      }));
    if (words.length > 0) {
      return {
        segments: [
          {
            text: data.text || "",
            start: words[0].start,
            end: words[words.length - 1].end,
            words,
          },
        ],
        detected,
      };
    }
  }

  const segments: SegmentItem[] = (data.segments || [])
    .filter((s) => (s.text || "").trim().length > 0)
    .map((s) => ({
      text: (s.text || "").trim(),
      start: Number(s.start || 0) + offset,
      end: Number(s.end || 0) + offset,
      words: [],
    }));
  return { segments, detected };
}

async function transcribeDeepgram(
  audioPath: string,
  language: string | null,
  apiKey: string,
  model: string
): Promise<{ segments: SegmentItem[]; detected: string }> {
  const params = new URLSearchParams({
    model,
    smart_format: "true",
    punctuate: "true",
    utterances: "true",
  });
  if (language) params.set("language", language);
  else params.set("detect_language", "true");

  const audioBytes = await fs.readFile(audioPath);
  const resp = await fetch(`${DEEPGRAM_LISTEN_URL}?${params.toString()}`, {
    method: "POST",
    headers: {
      Authorization: `Token ${apiKey}`,
      "Content-Type": "audio/mpeg",
    },
    body: audioBytes,
    signal: AbortSignal.timeout(180000),
  });

  if (!resp.ok) {
    const body = await resp.text();
    throw new Error(`Deepgram API error (${resp.status}): ${body.slice(0, 240)}`);
  }

  const data = (await resp.json()) as {
    results?: {
      channels?: Array<{
        detected_language?: string;
        alternatives?: Array<{
          transcript?: string;
          words?: Array<{ word?: string; punctuated_word?: string; start?: number; end?: number }>;
        }>;
      }>;
    };
  };

  const channel = data.results?.channels?.[0];
  const alt = channel?.alternatives?.[0];
  const detected = normalizeLang(channel?.detected_language || language);
  const words: WordItem[] = (alt?.words || [])
    .map((w) => ({
      word: (w.punctuated_word || w.word || "").trim(),
      start: Number(w.start || 0),
      end: Number(w.end || 0),
    }))
    .filter((w) => w.word.length > 0);

  if (!words.length) return { segments: [], detected };
  return {
    segments: [
      {
        text: alt?.transcript || "",
        start: words[0].start,
        end: words[words.length - 1].end,
        words,
      },
    ],
    detected,
  };
}

export async function transcribeAudio(
  audioPath: string,
  language: string | null = null
): Promise<{ segments: SegmentItem[]; detectedLang: string }> {
  const backend = (process.env.ASR_BACKEND || "groq").trim().toLowerCase();
  const groqKey = (process.env.GROQ_API_KEY || "").trim();
  const groqModel = (process.env.GROQ_WHISPER_MODEL || "whisper-large-v3-turbo").trim();
  const deepgramKey = (process.env.DEEPGRAM_API_KEY || "").trim();
  const deepgramModel = (process.env.DEEPGRAM_MODEL || "nova-2").trim();

  if (backend === "deepgram" && deepgramKey) {
    const res = await transcribeDeepgram(audioPath, language, deepgramKey, deepgramModel);
    return { segments: res.segments, detectedLang: res.detected };
  }

  if (groqKey) {
    const chunks = await splitAudioIfNeeded(audioPath);
    const allSegments: SegmentItem[] = [];
    let detectedLang = language || "en";
    try {
      for (let idx = 0; idx < chunks.length; idx++) {
        const { chunkPath, offset } = chunks[idx];
        const res = await transcribeGroqChunk(
          chunkPath,
          offset,
          language,
          groqKey,
          groqModel
        );
        allSegments.push(...res.segments);
        if (idx === 0 && res.detected) detectedLang = res.detected;
      }
    } finally {
      for (const { chunkPath } of chunks) {
        if (chunkPath !== audioPath) {
          await fs.unlink(chunkPath).catch(() => {});
        }
      }
    }
    return { segments: allSegments, detectedLang };
  }

  if (deepgramKey) {
    const res = await transcribeDeepgram(audioPath, language, deepgramKey, deepgramModel);
    return { segments: res.segments, detectedLang: res.detected };
  }

  throw new Error(
    "Audio/video speech transcription requires GROQ_API_KEY (free at console.groq.com) or DEEPGRAM_API_KEY in server environment variables. Subtitle files (.srt, .ass, .vtt) and embedded-subtitle videos work immediately without any API key."
  );
}
