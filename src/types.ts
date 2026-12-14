export type OutputMode = "tamil" | "ass" | "srt";
export type AssPreset = "srm_classic" | "mobile_contrast" | "cinema_clean";
export type StudioTab = "converter" | "editor" | "bot" | "rules";

export interface SubtitleCue {
  index: number;
  start: number;
  end: number;
  sourceText: string;
  text: string;
}

export interface JobResponse {
  id: string;
  status: "processing" | "completed" | "failed";
  stage: string;
  progress: number;
  mode: OutputMode;
  preset: AssPreset;
  watermark: boolean;
  filename: string;
  out_name: string;
  detected_lang: string;
  source_method: string;
  cue_count: number;
  cues: SubtitleCue[];
  error: string | null;
  created_at: number;
}

export interface HealthInfo {
  status: string;
  service: string;
  uptime_seconds: number;
  asr_backend: string;
  asr_configured: boolean;
  translate_backend: string;
  bot_configured: boolean;
  ffmpeg_available: boolean;
  max_upload_mb: number;
}

export interface HistoryEntry {
  id: string;
  filename: string;
  out_name: string;
  mode: OutputMode;
  preset: AssPreset;
  watermark: boolean;
  detected_lang: string;
  source_method: string;
  cue_count: number;
  cues: SubtitleCue[];
  created_at: number;
}
