import type { AssPreset, SubtitleCue } from "../types";

export function formatShortTime(seconds: number): string {
  const safe = Math.max(0, seconds);
  const mins = Math.floor(safe / 60);
  const secs = (safe % 60).toFixed(2).padStart(5, "0");
  return `${String(mins).padStart(2, "0")}:${secs}`;
}

export function formatSrtTime(seconds: number): string {
  const totalMillis = Math.max(0, Math.round(seconds * 1000));
  const ms = totalMillis % 1000;
  const totalSecs = Math.floor(totalMillis / 1000);
  const secs = totalSecs % 60;
  const totalMins = Math.floor(totalSecs / 60);
  const mins = totalMins % 60;
  const hours = Math.floor(totalMins / 60);
  return `${String(hours).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

export function computeCps(cue: SubtitleCue): number {
  const dur = Math.max(0.1, cue.end - cue.start);
  const chars = cue.text.replace(/\r?\n/g, " ").trim().length;
  return chars / dur;
}

export function maxLineLength(text: string): number {
  const lines = text.split(/\r?\n/);
  return lines.reduce((max, line) => Math.max(max, line.length), 0);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function langLabel(code: string): string {
  const map: Record<string, string> = {
    en: "English",
    ta: "Tamil",
    ja: "Japanese",
    ko: "Korean",
    zh: "Chinese",
    hi: "Hindi",
    te: "Telugu",
    ml: "Malayalam",
    kn: "Kannada",
    es: "Spanish",
    fr: "French",
    de: "German",
    ar: "Arabic",
    ru: "Russian",
  };
  return map[code.toLowerCase()] || code.toUpperCase();
}

export async function exportSubtitleFile(params: {
  cues: SubtitleCue[];
  format: "srt" | "ass" | "vtt";
  filename: string;
  watermark: boolean;
  preset: AssPreset;
}): Promise<void> {
  const resp = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ error: "Export failed" }));
    throw new Error(err.error || "Export failed");
  }
  const blob = await resp.blob();
  const disp = resp.headers.get("Content-Disposition") || "";
  const match = disp.match(/filename="([^"]+)"/);
  const baseName = params.filename.replace(/\.[^.]+$/, "");
  const outName = match ? match[1] : `${baseName}.${params.format}`;

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = outName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
