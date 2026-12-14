/**
 * SRM Subtitle Studio — Full-Stack Express + Vite Server (Port 3000)
 * Provides live subtitle conversion jobs, FFmpeg media extraction, Tamil translation,
 * interactive ASS/SRT/VTT export, and serves the React Studio UI.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import express from "express";
import multer from "multer";
import { transcribeAudio } from "./server/asrEngine.ts";
import {
  extractBestAudioTrack,
  extractEmbeddedSubtitleSmart,
  isFfmpegAvailable,
} from "./server/mediaUtils.ts";
import {
  applyTimingRules,
  buildAssContent,
  buildSrtContent,
  buildVttContent,
  createBalancedBlocks,
  detectSubtitleLanguage,
  findBestSplit,
  parseSubtitleContent,
  SUBTITLE_DEFAULTS,
  type AssPreset,
  type SubtitleBlock,
} from "./server/subtitleEngine.ts";
import { translateToTamil } from "./server/translateEngine.ts";

const PORT = Number(process.env.PORT || 3000);
const MAX_UPLOAD_MB = Number(process.env.MAX_UPLOAD_MB || 200);
const DOWNLOAD_DIR = path.join(os.tmpdir(), "srm_subtitle_studio_jobs");
fs.mkdirSync(DOWNLOAD_DIR, { recursive: true });

const ALLOWED_EXTS = new Set([
  "mp3", "wav", "m4a", "ogg", "flac", "aac",
  "mp4", "mkv", "avi", "mov", "webm",
  "srt", "ass", "ssa", "vtt",
]);
const SUB_EXTS = new Set(["srt", "ass", "ssa", "vtt"]);
const VIDEO_EXTS = new Set(["mp4", "mkv", "avi", "mov", "webm"]);

const START_TIME = Date.now();

interface CueDTO {
  index: number;
  start: number;
  end: number;
  sourceText: string;
  text: string;
}

interface JobRecord {
  id: string;
  status: "processing" | "completed" | "failed";
  stage: string;
  progress: number;
  mode: "tamil" | "ass" | "srt";
  preset: AssPreset;
  watermark: boolean;
  filename: string;
  outName: string;
  outPath: string | null;
  detectedLang: string;
  sourceMethod: string;
  cues: CueDTO[];
  error: string | null;
  createdAt: number;
  updatedAt: number;
}

const JOBS = new Map<string, JobRecord>();
const JOB_TTL_MS = 30 * 60 * 1000;

const SAMPLES: Record<string, { filename: string; content: string }> = {
  english: {
    filename: "SRM_Cinema_Sample.srt",
    content: `1
00:00:06,200 --> 00:00:08,800
Welcome to SRM Subtitle Studio.

2
00:00:09,150 --> 00:00:12,450
Every line is split using five-tier linguistic priority for mobile readability.

3
00:00:12,900 --> 00:00:16,200
Timestamps use centisecond rounding for ASS and millisecond precision for SRT.

4
00:00:16,650 --> 00:00:20,100
You can edit any translated line, shift sync offsets, and export in one click.

5
00:00:20,550 --> 00:00:24,000
Built from SRM_AUTOSUB_BOT and SRM_TAMIL_SUB for 24/7 cloud workflows.
`,
  },
  anime: {
    filename: "Anime_Episode_01.srt",
    content: `1
00:00:06,500 --> 00:00:09,200
We finally made it to the summit before sunrise.

2
00:00:09,600 --> 00:00:12,800
Look at the clouds breaking over the valley below us!

3
00:00:13,300 --> 00:00:16,500
Don't forget why we trained so hard for this moment.

4
00:00:17,000 --> 00:00:20,200
No matter what happens next, we face it together.
`,
  },
};

function sanitizeStem(name: string): string {
  const base = path.parse(path.basename(name || "subtitle")).name;
  const cleaned = base.replace(/[^\w\s.-]/g, "_").replace(/^[ ._]+|[ ._]+$/g, "");
  return (cleaned || "subtitle").slice(0, 80);
}

function cleanupExpiredJobs(): void {
  const now = Date.now();
  for (const [id, job] of JOBS.entries()) {
    if (now - job.updatedAt > JOB_TTL_MS) {
      JOBS.delete(id);
      if (job.outPath) {
        fsp.unlink(job.outPath).catch(() => {});
      }
    }
  }
}

function serializeJob(job: JobRecord) {
  return {
    id: job.id,
    status: job.status,
    stage: job.stage,
    progress: job.progress,
    mode: job.mode,
    preset: job.preset,
    watermark: job.watermark,
    filename: job.filename,
    out_name: job.outName,
    detected_lang: job.detectedLang,
    source_method: job.sourceMethod,
    cue_count: job.cues.length,
    cues: job.cues,
    error: job.error,
    created_at: job.createdAt,
  };
}

async function runConversionJob(params: {
  jobId: string;
  inPath: string;
  uploadName: string;
  mode: "tamil" | "ass" | "srt";
  preset: AssPreset;
  watermark: boolean;
  offsetSec: number;
  maxCps: number;
  maxCpl: number;
  sourceLangOverride?: string;
}): Promise<void> {
  const job = JOBS.get(params.jobId);
  if (!job) return;

  let audioPath: string | null = null;
  let extractedSrt: string | null = null;

  try {
    const ext = params.uploadName.includes(".")
      ? params.uploadName.split(".").pop()!.toLowerCase()
      : "mp4";

    let blocks: SubtitleBlock[] = [];
    let detectedLang = params.sourceLangOverride && params.sourceLangOverride !== "auto"
      ? params.sourceLangOverride
      : "en";
    let sourceMethod = "transcribed";

    if (SUB_EXTS.has(ext)) {
      job.stage = `Parsing ${ext.toUpperCase()} subtitle file...`;
      job.progress = 28;
      job.updatedAt = Date.now();
      const rawContent = await fsp.readFile(params.inPath, "utf-8");
      blocks = parseSubtitleContent(rawContent, ext);
      if (blocks.length > 0) {
        if (Math.abs(params.offsetSec) > 1e-6) {
          blocks = blocks.map((b) => ({
            start: Math.max(0, b.start + params.offsetSec),
            end: Math.max(0.1, b.end + params.offsetSec),
            text: b.text,
          }));
        }
        const sample = blocks
          .slice(0, 25)
          .map((b) => b.text)
          .join(" ");
        if (!params.sourceLangOverride || params.sourceLangOverride === "auto") {
          detectedLang = detectSubtitleLanguage(sample);
        }
      }
      sourceMethod = `parsed ${ext.toUpperCase()}`;
    } else {
      if (params.mode === "tamil" && VIDEO_EXTS.has(ext)) {
        job.stage = "Scanning embedded subtitle tracks...";
        job.progress = 20;
        job.updatedAt = Date.now();
        extractedSrt = path.join(DOWNLOAD_DIR, `job_${params.jobId}_ext.srt`);
        const found = await extractEmbeddedSubtitleSmart(params.inPath, extractedSrt);
        if (found) {
          const extRaw = await fsp.readFile(extractedSrt, "utf-8");
          blocks = parseSubtitleContent(extRaw, "srt");
          const sample = blocks
            .slice(0, 25)
            .map((b) => b.text)
            .join(" ");
          if (!params.sourceLangOverride || params.sourceLangOverride === "auto") {
            detectedLang = detectSubtitleLanguage(sample);
          }
          sourceMethod = "embedded track";
        }
      }

      if (blocks.length === 0) {
        job.stage = "Extracting & enhancing audio track...";
        job.progress = 34;
        job.updatedAt = Date.now();
        audioPath = path.join(DOWNLOAD_DIR, `job_${params.jobId}_audio.mp3`);
        await extractBestAudioTrack(params.inPath, audioPath, params.mode === "ass");

        job.stage = "Transcribing speech via cloud ASR...";
        job.progress = 54;
        job.updatedAt = Date.now();
        const langHint =
          params.sourceLangOverride && params.sourceLangOverride !== "auto"
            ? params.sourceLangOverride
            : params.mode === "ass"
              ? "en"
              : null;
        const { segments, detectedLang: asrLang } = await transcribeAudio(
          audioPath,
          langHint
        );
        detectedLang = asrLang;

        job.stage = "Balancing lines & applying SRM timing rules...";
        job.progress = 72;
        job.updatedAt = Date.now();
        const balanced = createBalancedBlocks(segments, params.maxCpl);
        blocks = applyTimingRules(balanced, params.offsetSec, params.maxCps);
      }
    }

    if (blocks.length === 0) {
      throw new Error(
        "No speech or subtitle cues were detected. Make sure the file contains audible dialogue or valid subtitle timestamps."
      );
    }

    // Re-balance subtitle lines to maxCharsPerLine when outputting ASS or clean SRT
    const sourceBlocks = blocks.map((b) => ({ ...b }));
    let finalBlocks: SubtitleBlock[];
    const stem = sanitizeStem(params.uploadName);
    let outName: string;
    let outContent: string;

    if (params.mode === "ass") {
      finalBlocks = blocks.map((b) => {
        const words = b.text.replace(/\\N|\n/g, " ").trim().split(/\s+/).filter(Boolean);
        const split = findBestSplit(words, params.maxCpl);
        return {
          ...b,
          text: split.line2 ? `${split.line1}\\N${split.line2}` : split.line1,
        };
      });
      outName = `${stem}.ass`;
      outContent = buildAssContent(finalBlocks, params.preset);
    } else if (params.mode === "srt") {
      finalBlocks = blocks.map((b) => {
        const words = b.text.replace(/\\N|\n/g, " ").trim().split(/\s+/).filter(Boolean);
        const split = findBestSplit(words, params.maxCpl);
        return {
          ...b,
          text: split.line2 ? `${split.line1}\\N${split.line2}` : split.line1,
        };
      });
      outName = `${stem}.srt`;
      outContent = buildSrtContent(finalBlocks, false);
    } else {
      job.stage = `Translating to Tamil (${detectedLang.toUpperCase()} -> TA)...`;
      job.progress = 76;
      job.updatedAt = Date.now();
      const texts = blocks.map((b) => b.text);
      const translated = await translateToTamil(texts, detectedLang, (pct) => {
        job.progress = 76 + Math.round(pct * 0.22);
        job.updatedAt = Date.now();
      });
      finalBlocks = blocks.map((b, i) => ({
        start: b.start,
        end: b.end,
        text: translated[i] || b.text,
      }));
      outName = `${stem}_Tamil.srt`;
      outContent = buildSrtContent(finalBlocks, params.watermark);
    }

    const outPath = path.join(DOWNLOAD_DIR, `out_${params.jobId}_${sanitizeStem(outName)}${path.extname(outName)}`);
    await fsp.writeFile(outPath, outContent, "utf-8");

    job.cues = finalBlocks.map((b, idx) => ({
      index: idx + 1,
      start: Number(b.start.toFixed(3)),
      end: Number(b.end.toFixed(3)),
      sourceText: sourceBlocks[idx].text.replace(/\\N/g, "\n"),
      text: b.text.replace(/\\N/g, "\n"),
    }));
    job.outName = outName;
    job.outPath = outPath;
    job.detectedLang = detectedLang;
    job.sourceMethod = sourceMethod;
    job.stage = "Ready";
    job.progress = 100;
    job.status = "completed";
    job.updatedAt = Date.now();
  } catch (err) {
    job.status = "failed";
    job.stage = "Failed";
    job.error = err instanceof Error ? err.message.slice(0, 380) : "Conversion failed.";
    job.updatedAt = Date.now();
  } finally {
    await fsp.unlink(params.inPath).catch(() => {});
    if (audioPath) await fsp.unlink(audioPath).catch(() => {});
    if (extractedSrt) await fsp.unlink(extractedSrt).catch(() => {});
  }
}

const upload = multer({
  dest: DOWNLOAD_DIR,
  limits: { fileSize: MAX_UPLOAD_MB * 1024 * 1024 },
});

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "10mb" }));

  const healthHandler: express.RequestHandler = async (_req, res) => {
    cleanupExpiredJobs();
    const asrBackend = (process.env.ASR_BACKEND || "groq").trim().toLowerCase();
    const translateBackend = (process.env.TRANSLATE_BACKEND || "google").trim().toLowerCase();
    const asrConfigured = Boolean(
      (process.env.GROQ_API_KEY || "").trim() ||
        (process.env.DEEPGRAM_API_KEY || "").trim()
    );
    const botConfigured = Boolean(
      (process.env.BOT_TOKEN || "").trim() &&
        (process.env.API_ID || "").trim() &&
        (process.env.API_HASH || "").trim()
    );

    res.json({
      status: "ok",
      service: "srm-subtitle-studio",
      uptime_seconds: Math.floor((Date.now() - START_TIME) / 1000),
      asr_backend: asrBackend,
      asr_configured: asrConfigured,
      translate_backend: translateBackend,
      bot_configured: botConfigured,
      ffmpeg_available: await isFfmpegAvailable(),
      max_upload_mb: MAX_UPLOAD_MB,
    });
  };

  app.get("/health", healthHandler);
  app.get("/api/health", healthHandler);

  // Live 5-tier linguistic splitter preview for the Formatting Rules playground
  app.post("/api/split-preview", (req, res) => {
    const text = String(req.body?.text || "").trim();
    const cpl = Math.max(20, Math.min(60, Number(req.body?.maxCharsPerLine) || 38));
    if (!text) {
      res.json({ line1: "", line2: "", tier: 0, charCount: 0 });
      return;
    }
    const words = text.split(/\s+/).filter(Boolean);
    const split = findBestSplit(words, cpl);
    res.json({
      ...split,
      charCount: text.length,
    });
  });

  // Start async conversion job (file upload OR pasted subtitle JSON)
  app.post("/api/jobs", (req, res, next) => {
    if (req.is("multipart/form-data")) {
      upload.single("file")(req, res, (err) => {
        if (err) {
          const message =
            err instanceof multer.MulterError && err.code === "LIMIT_FILE_SIZE"
              ? `File exceeds the ${MAX_UPLOAD_MB} MB upload limit.`
              : err.message || "File upload failed.";
          res.status(400).json({ error: message });
          return;
        }
        next();
      });
    } else {
      next();
    }
  }, async (req, res) => {
    cleanupExpiredJobs();
    try {
      const modeRaw = String(req.body?.mode || "tamil").trim().toLowerCase();
      const mode: "tamil" | "ass" | "srt" =
        modeRaw === "ass" || modeRaw === "srt" ? modeRaw : "tamil";
      const presetRaw = String(req.body?.preset || "srm_classic").trim();
      const preset: AssPreset =
        presetRaw === "mobile_contrast" || presetRaw === "cinema_clean"
          ? presetRaw
          : "srm_classic";
      const watermark =
        req.body?.watermark === undefined
          ? true
          : String(req.body.watermark).toLowerCase() !== "false";
      const offsetSec = Number.isFinite(Number(req.body?.offsetSec))
        ? Number(req.body.offsetSec)
        : 0;
      const maxCps = Math.max(
        8,
        Math.min(35, Number(req.body?.maxCps) || SUBTITLE_DEFAULTS.MAX_CPS)
      );
      const maxCpl = Math.max(
        20,
        Math.min(60, Number(req.body?.maxCharsPerLine) || SUBTITLE_DEFAULTS.MAX_CHARS_PER_LINE)
      );
      const sourceLangOverride = String(req.body?.sourceLang || "auto").trim().toLowerCase();

      const jobId = crypto.randomBytes(6).toString("hex");
      let inPath: string;
      let uploadName: string;

      if (req.file) {
        uploadName = path.basename(req.file.originalname || "media.mp4");
        const ext = uploadName.includes(".")
          ? uploadName.split(".").pop()!.toLowerCase()
          : "";
        if (!ALLOWED_EXTS.has(ext)) {
          await fsp.unlink(req.file.path).catch(() => {});
          res.status(400).json({
            error: `Unsupported file extension ".${ext || "unknown"}". Supported: mp4, mkv, avi, mov, webm, mp3, wav, m4a, ogg, flac, aac, srt, ass, ssa, vtt.`,
          });
          return;
        }
        if (req.file.size === 0) {
          await fsp.unlink(req.file.path).catch(() => {});
          res.status(400).json({ error: "Uploaded file is empty." });
          return;
        }
        inPath = req.file.path;
      } else if (typeof req.body?.text === "string" && req.body.text.trim()) {
        uploadName = String(req.body.filename || "pasted_subtitle.srt").trim();
        const ext = uploadName.includes(".")
          ? uploadName.split(".").pop()!.toLowerCase()
          : "srt";
        const safeExt = SUB_EXTS.has(ext) ? ext : "srt";
        if (!SUB_EXTS.has(ext)) uploadName = `${sanitizeStem(uploadName)}.${safeExt}`;
        inPath = path.join(DOWNLOAD_DIR, `pasted_${jobId}.${safeExt}`);
        await fsp.writeFile(inPath, req.body.text, "utf-8");
      } else {
        res.status(400).json({ error: "Please upload a file or paste subtitle text." });
        return;
      }

      const now = Date.now();
      const job: JobRecord = {
        id: jobId,
        status: "processing",
        stage: "Queued...",
        progress: 10,
        mode,
        preset,
        watermark,
        filename: uploadName,
        outName: "",
        outPath: null,
        detectedLang: "en",
        sourceMethod: "",
        cues: [],
        error: null,
        createdAt: now,
        updatedAt: now,
      };
      JOBS.set(jobId, job);

      void runConversionJob({
        jobId,
        inPath,
        uploadName,
        mode,
        preset,
        watermark,
        offsetSec,
        maxCps,
        maxCpl,
        sourceLangOverride,
      });

      res.status(202).json(serializeJob(job));
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : "Failed to start conversion job.",
      });
    }
  });

  // One-click real sample conversion so users can test immediately
  app.post("/api/sample", async (req, res) => {
    cleanupExpiredJobs();
    const sampleKey = req.body?.sample === "anime" ? "anime" : "english";
    const sample = SAMPLES[sampleKey];
    const modeRaw = String(req.body?.mode || "tamil").trim().toLowerCase();
    const mode: "tamil" | "ass" | "srt" =
      modeRaw === "ass" || modeRaw === "srt" ? modeRaw : "tamil";
    const presetRaw = String(req.body?.preset || "srm_classic").trim();
    const preset: AssPreset =
      presetRaw === "mobile_contrast" || presetRaw === "cinema_clean"
        ? presetRaw
        : "srm_classic";
    const watermark = req.body?.watermark !== false;

    const jobId = crypto.randomBytes(6).toString("hex");
    const inPath = path.join(DOWNLOAD_DIR, `sample_${jobId}.srt`);
    await fsp.writeFile(inPath, sample.content, "utf-8");

    const now = Date.now();
    const job: JobRecord = {
      id: jobId,
      status: "processing",
      stage: "Loading sample...",
      progress: 15,
      mode,
      preset,
      watermark,
      filename: sample.filename,
      outName: "",
      outPath: null,
      detectedLang: "en",
      sourceMethod: "sample",
      cues: [],
      error: null,
      createdAt: now,
      updatedAt: now,
    };
    JOBS.set(jobId, job);

    await runConversionJob({
      jobId,
      inPath,
      uploadName: sample.filename,
      mode,
      preset,
      watermark,
      offsetSec: 0,
      maxCps: SUBTITLE_DEFAULTS.MAX_CPS,
      maxCpl: SUBTITLE_DEFAULTS.MAX_CHARS_PER_LINE,
    });

    res.json(serializeJob(job));
  });

  app.get("/api/jobs/:id", (req, res) => {
    const job = JOBS.get(req.params.id);
    if (!job) {
      res.status(404).json({ error: "Job not found or expired." });
      return;
    }
    res.json(serializeJob(job));
  });

  app.get("/api/jobs/:id/download", async (req, res) => {
    const job = JOBS.get(req.params.id);
    if (!job || job.status !== "completed" || !job.outPath) {
      res.status(404).json({ error: "Converted file is not ready." });
      return;
    }
    try {
      const data = await fsp.readFile(job.outPath);
      const safeName = job.outName.replace(/["\r\n]/g, "_");
      res.setHeader("Content-Disposition", `attachment; filename="${safeName}"`);
      res.setHeader("Content-Type", "application/octet-stream");
      res.send(data);
    } catch {
      res.status(404).json({ error: "Output file expired." });
    }
  });

  // Export edited or timing-shifted cues to SRT, ASS, or VTT
  app.post("/api/export", (req, res) => {
    try {
      const rawCues = Array.isArray(req.body?.cues) ? req.body.cues : [];
      const fmt = String(req.body?.format || "srt").trim().toLowerCase();
      const watermark = Boolean(req.body?.watermark);
      const presetRaw = String(req.body?.preset || "srm_classic").trim();
      const preset: AssPreset =
        presetRaw === "mobile_contrast" || presetRaw === "cinema_clean"
          ? presetRaw
          : "srm_classic";
      const stem = sanitizeStem(String(req.body?.filename || "subtitle"));

      const blocks: SubtitleBlock[] = rawCues
        .map((c: { start?: number; end?: number; text?: string }) => ({
          start: Math.max(0, Number(c.start || 0)),
          end: Math.max(0.1, Number(c.end || 0.5)),
          text: String(c.text || "").replace(/\r?\n/g, "\\N").trim(),
        }))
        .filter((b: SubtitleBlock) => b.text.length > 0);

      if (!blocks.length) {
        res.status(400).json({ error: "No subtitle cues to export." });
        return;
      }

      let content: string;
      let outName: string;
      if (fmt === "ass") {
        content = buildAssContent(blocks, preset);
        outName = `${stem}.ass`;
      } else if (fmt === "vtt") {
        content = buildVttContent(blocks);
        outName = `${stem}.vtt`;
      } else {
        content = buildSrtContent(blocks, watermark);
        outName = `${stem}.srt`;
      }

      const safeName = outName.replace(/["\r\n]/g, "_");
      res.setHeader("Content-Disposition", `attachment; filename="${safeName}"`);
      res.setHeader("Content-Type", "application/octet-stream");
      res.send(Buffer.from(content, "utf-8"));
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : "Export failed.",
      });
    }
  });

  // Backwards-compatible synchronous conversion route (/api/convert)
  app.post("/api/convert", upload.single("file"), async (req, res) => {
    if (!req.file) {
      res.status(400).json({ error: "No file uploaded." });
      return;
    }
    const modeRaw = String(req.body?.mode || "tamil").trim().toLowerCase();
    const mode: "tamil" | "ass" | "srt" =
      modeRaw === "ass" || modeRaw === "srt" ? modeRaw : "tamil";
    const jobId = crypto.randomBytes(6).toString("hex");
    const uploadName = path.basename(req.file.originalname || "media.mp4");
    const now = Date.now();
    const job: JobRecord = {
      id: jobId,
      status: "processing",
      stage: "Processing...",
      progress: 10,
      mode,
      preset: "srm_classic",
      watermark: true,
      filename: uploadName,
      outName: "",
      outPath: null,
      detectedLang: "en",
      sourceMethod: "",
      cues: [],
      error: null,
      createdAt: now,
      updatedAt: now,
    };
    JOBS.set(jobId, job);

    await runConversionJob({
      jobId,
      inPath: req.file.path,
      uploadName,
      mode,
      preset: "srm_classic",
      watermark: true,
      offsetSec: SUBTITLE_DEFAULTS.SUBTITLE_OFFSET,
      maxCps: SUBTITLE_DEFAULTS.MAX_CPS,
      maxCpl: SUBTITLE_DEFAULTS.MAX_CHARS_PER_LINE,
    });

    JOBS.delete(jobId);
    if (job.status !== "completed" || !job.outPath) {
      res.status(500).json({ error: job.error || "Conversion failed." });
      return;
    }

    try {
      const data = await fsp.readFile(job.outPath);
      const safeName = job.outName.replace(/["\r\n]/g, "_");
      res.setHeader("Content-Disposition", `attachment; filename="${safeName}"`);
      res.setHeader("Content-Type", "application/octet-stream");
      res.send(data);
    } finally {
      await fsp.unlink(job.outPath).catch(() => {});
    }
  });

  // Mount Vite dev middleware in development, or serve built dist/ in production
  const isProd = process.env.NODE_ENV === "production";
  if (!isProd) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`SRM Subtitle Studio listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
