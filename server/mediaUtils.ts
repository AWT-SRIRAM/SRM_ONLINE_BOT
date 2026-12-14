/**
 * FFmpeg / FFprobe media extraction and audio chunking utilities for Node.js server.
 */

import { execFile } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { parseSrtOrVttText } from "./subtitleEngine.ts";

const execFileAsync = promisify(execFile);

const SUBPROCESS_TIMEOUT_MS = Number(process.env.SUBPROCESS_TIMEOUT || 300) * 1000;

interface StreamInfo {
  index?: number;
  codec_name?: string;
  tags?: Record<string, string>;
}

let cachedFfmpegStatus: boolean | null = null;

export async function isFfmpegAvailable(): Promise<boolean> {
  if (cachedFfmpegStatus !== null) return cachedFfmpegStatus;
  try {
    await execFileAsync("ffmpeg", ["-version"], { timeout: 5000 });
    await execFileAsync("ffprobe", ["-version"], { timeout: 5000 });
    cachedFfmpegStatus = true;
  } catch {
    cachedFfmpegStatus = false;
  }
  return cachedFfmpegStatus;
}

async function probeStreams(inputFile: string, streamType: "a" | "s"): Promise<StreamInfo[]> {
  try {
    const { stdout } = await execFileAsync(
      "ffprobe",
      [
        "-v", "error",
        "-select_streams", streamType,
        "-show_entries", "stream=index,codec_name:stream_tags=language,title",
        "-of", "json",
        inputFile,
      ],
      { timeout: 30000, maxBuffer: 4 * 1024 * 1024 }
    );
    const parsed = JSON.parse(stdout || "{}");
    return Array.isArray(parsed.streams) ? parsed.streams : [];
  } catch {
    return [];
  }
}

export async function getMediaDuration(filePath: string): Promise<number> {
  try {
    const { stdout } = await execFileAsync(
      "ffprobe",
      [
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        filePath,
      ],
      { timeout: 30000 }
    );
    const val = Number.parseFloat((stdout || "").trim());
    return Number.isFinite(val) ? val : 0;
  } catch {
    return 0;
  }
}

export async function extractEmbeddedSubtitleSmart(
  inputFile: string,
  outputSrt: string
): Promise<boolean> {
  if (!(await isFfmpegAvailable())) return false;
  const streams = await probeStreams(inputFile, "s");
  if (!streams.length) return false;

  const bitmapCodecs = new Set([
    "hdmv_pgs_subtitle",
    "dvd_subtitle",
    "dvb_subtitle",
    "xsub",
  ]);
  const candidates: Array<{ priority: number; pos: number }> = [];

  streams.forEach((s, pos) => {
    if (bitmapCodecs.has((s.codec_name || "").toLowerCase())) return;
    const tags: Record<string, string> = {};
    for (const [k, v] of Object.entries(s.tags || {})) {
      tags[k.toLowerCase()] = String(v).toLowerCase();
    }
    const lang = tags.language || "";
    const title = tags.title || "";
    const isEng = ["eng", "en", "english"].includes(lang) || title.includes("eng");
    const isSignsOrForced = /(sign|song|forced|commentary)/.test(title);
    const priority = (isEng ? 0 : 2) + (isSignsOrForced ? 1 : 0);
    candidates.push({ priority, pos });
  });

  candidates.sort((a, b) => a.priority - b.priority || a.pos - b.pos);
  const duration = await getMediaDuration(inputFile);
  const minCues = duration <= 120 ? 3 : 15;

  for (const { pos } of candidates) {
    const tempSrt = `${outputSrt}.${pos}.tmp.srt`;
    try {
      await execFileAsync(
        "ffmpeg",
        ["-y", "-i", inputFile, "-map", `0:s:${pos}`, tempSrt],
        { timeout: 120000 }
      );
      const raw = await fs.readFile(tempSrt, "utf-8");
      const cues = parseSrtOrVttText(raw);
      if (cues.length >= minCues) {
        await fs.rename(tempSrt, outputSrt);
        return true;
      }
    } catch {
      // Ignore failed candidate track and try next
    } finally {
      await fs.unlink(tempSrt).catch(() => {});
    }
  }
  return false;
}

export async function extractBestAudioTrack(
  inputFile: string,
  outputPath: string,
  preferEnglish: boolean = true
): Promise<string> {
  if (!(await isFfmpegAvailable())) {
    throw new Error("FFmpeg is not installed on this server.");
  }

  const streams = await probeStreams(inputFile, "a");
  if (!streams.length) {
    throw new Error(
      "No audio track found in this file. Please upload media with audio or a subtitle file (.srt/.ass/.vtt)."
    );
  }

  let mapSpec = "0:a:0";
  if (preferEnglish) {
    for (let pos = 0; pos < streams.length; pos++) {
      const tags: Record<string, string> = {};
      for (const [k, v] of Object.entries(streams[pos].tags || {})) {
        tags[k.toLowerCase()] = String(v).toLowerCase();
      }
      const lang = tags.language || "";
      const title = tags.title || "";
      if (["eng", "en", "english"].includes(lang) || title.includes("english")) {
        mapSpec = `0:a:${pos}`;
        break;
      }
    }
  }

  try {
    await execFileAsync(
      "ffmpeg",
      [
        "-y",
        "-i", inputFile,
        "-map", mapSpec,
        "-vn",
        "-af", "volume=2.0,alimiter=limit=0.95",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "libmp3lame",
        "-b:a", "48k",
        outputPath,
      ],
      { timeout: SUBPROCESS_TIMEOUT_MS, maxBuffer: 4 * 1024 * 1024 }
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Audio extraction failed: ${msg.slice(-260)}`);
  }

  const stat = await fs.stat(outputPath).catch(() => null);
  if (!stat || stat.size === 0) {
    throw new Error("Extracted audio track was empty or unreadable.");
  }
  return outputPath;
}

export async function splitAudioIfNeeded(
  audioPath: string,
  maxBytes: number = 24 * 1024 * 1024,
  chunkSeconds: number = 2400
): Promise<Array<{ chunkPath: string; offset: number }>> {
  const stat = await fs.stat(audioPath);
  if (stat.size <= maxBytes) {
    return [{ chunkPath: audioPath, offset: 0 }];
  }

  const parsed = path.parse(audioPath);
  const pattern = path.join(parsed.dir, `${parsed.name}_part_%03d${parsed.ext}`);

  await execFileAsync(
    "ffmpeg",
    [
      "-y",
      "-i", audioPath,
      "-f", "segment",
      "-segment_time", String(chunkSeconds),
      "-c", "copy",
      pattern,
    ],
    { timeout: SUBPROCESS_TIMEOUT_MS }
  );

  const chunks: Array<{ chunkPath: string; offset: number }> = [];
  let idx = 0;
  let offset = 0;
  while (true) {
    const partPath = path.join(
      parsed.dir,
      `${parsed.name}_part_${String(idx).padStart(3, "0")}${parsed.ext}`
    );
    const exists = await fs.stat(partPath).catch(() => null);
    if (!exists) break;
    const dur = await getMediaDuration(partPath);
    chunks.push({ chunkPath: partPath, offset });
    offset += dur;
    idx++;
  }

  return chunks.length ? chunks : [{ chunkPath: audioPath, offset: 0 }];
}
