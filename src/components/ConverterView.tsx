import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  FileAudio,
  FileText,
  Film,
  Pause,
  Pencil,
  Play,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type {
  AssPreset,
  HealthInfo,
  HistoryEntry,
  JobResponse,
  OutputMode,
} from "../types";
import {
  computeCps,
  exportSubtitleFile,
  formatBytes,
  formatShortTime,
  langLabel,
} from "../utils/subtitleFormat";

interface ConverterViewProps {
  health: HealthInfo | null;
  activeJob: JobResponse | null;
  history: HistoryEntry[];
  onJobCompleted: (job: JobResponse) => void;
  onSelectHistory: (entry: HistoryEntry) => void;
  onClearHistory: () => void;
  onOpenEditor: () => void;
  onRunSample: (sample: "english" | "anime", mode: OutputMode) => Promise<void>;
  sampleBusy: boolean;
}

const ACCEPTED_EXTENSIONS =
  ".mp3,.wav,.m4a,.ogg,.flac,.aac,.mp4,.mkv,.avi,.mov,.webm,.srt,.ass,.ssa,.vtt";

const ALLOWED_EXT_SET = new Set([
  "mp3", "wav", "m4a", "ogg", "flac", "aac",
  "mp4", "mkv", "avi", "mov", "webm",
  "srt", "ass", "ssa", "vtt",
]);

const PASTE_PLACEHOLDER = `1
00:00:06,200 --> 00:00:09,000
Paste any .srt, .vtt, or .ass subtitle text here.

2
00:00:09,400 --> 00:00:12,800
Click Convert to translate to Tamil or format into styled ASS.`;

export const ConverterView: React.FC<ConverterViewProps> = ({
  health,
  activeJob,
  history,
  onJobCompleted,
  onSelectHistory,
  onClearHistory,
  onOpenEditor,
  onRunSample,
  sampleBusy,
}) => {
  const [inputTab, setInputTab] = useState<"file" | "paste">("file");
  const [mode, setMode] = useState<OutputMode>("tamil");
  const [preset, setPreset] = useState<AssPreset>("srm_classic");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedText, setPastedText] = useState("");
  const [pastedFilename, setPastedFilename] = useState("pasted_subtitle.srt");
  const [dragOver, setDragOver] = useState(false);

  // Advanced formatting rules
  const [showOptions, setShowOptions] = useState(false);
  const [sourceLang, setSourceLang] = useState("auto");
  const [watermark, setWatermark] = useState(true);
  const [offsetSec, setOffsetSec] = useState("0.00");
  const [maxCharsPerLine, setMaxCharsPerLine] = useState("38");
  const [maxCps, setMaxCps] = useState("20");

  // Live conversion job state
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState("");
  const [progress, setProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Preview stage state
  const [activeCueIdx, setActiveCueIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [copied, setCopied] = useState(false);
  const [exportErr, setExportErr] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  useEffect(() => {
    setActiveCueIdx(0);
    setIsPlaying(false);
    setExportErr(null);
  }, [activeJob?.id]);

  // Real-time preview playback stepping through cues
  useEffect(() => {
    if (!isPlaying || !activeJob || activeJob.cues.length === 0) return;
    const current = activeJob.cues[activeCueIdx];
    if (!current) {
      setIsPlaying(false);
      return;
    }
    const durationMs = Math.max(900, Math.min(4500, (current.end - current.start) * 1000));
    const timer = window.setTimeout(() => {
      if (activeCueIdx + 1 < activeJob.cues.length) {
        setActiveCueIdx((prev) => prev + 1);
      } else {
        setIsPlaying(false);
      }
    }, durationMs);
    return () => window.clearTimeout(timer);
  }, [isPlaying, activeCueIdx, activeJob]);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current) window.clearTimeout(pollTimerRef.current);
    };
  }, []);

  const validateAndSetFile = (file: File | null) => {
    setErrorMsg(null);
    if (!file) {
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }
    const ext = file.name.includes(".") ? file.name.split(".").pop()!.toLowerCase() : "";
    if (!ALLOWED_EXT_SET.has(ext)) {
      setErrorMsg(
        `Unsupported file ".${ext || "unknown"}". Please choose an audio, video, or subtitle (.srt, .ass, .vtt) file.`
      );
      return;
    }
    const maxMb = health?.max_upload_mb || 200;
    if (file.size > maxMb * 1024 * 1024) {
      setErrorMsg(`File is ${formatBytes(file.size)}, exceeding the ${maxMb} MB server limit.`);
      return;
    }
    if (file.size === 0) {
      setErrorMsg("The selected file is empty (0 bytes).");
      return;
    }
    setSelectedFile(file);
  };

  const pollJob = async (jobId: string) => {
    try {
      const resp = await fetch(`/api/jobs/${jobId}`);
      const data = (await resp.json()) as JobResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(data.error || "Failed to read job status.");
      }
      setStage(data.stage || "Processing...");
      setProgress(data.progress || 0);

      if (data.status === "completed") {
        setBusy(false);
        onJobCompleted(data);
        return;
      }
      if (data.status === "failed") {
        setBusy(false);
        setErrorMsg(data.error || "Conversion failed.");
        return;
      }
      pollTimerRef.current = window.setTimeout(() => void pollJob(jobId), 650);
    } catch (err) {
      setBusy(false);
      setErrorMsg(err instanceof Error ? err.message : "Lost connection to server.");
    }
  };

  const handleConvert = async () => {
    setErrorMsg(null);
    setBusy(true);
    setStage(inputTab === "file" ? "Uploading file..." : "Submitting subtitle text...");
    setProgress(8);

    try {
      let resp: Response;
      if (inputTab === "file") {
        if (!selectedFile) {
          setBusy(false);
          return;
        }
        const form = new FormData();
        form.append("file", selectedFile);
        form.append("mode", mode);
        form.append("preset", preset);
        form.append("watermark", String(watermark));
        form.append("offsetSec", offsetSec);
        form.append("maxCharsPerLine", maxCharsPerLine);
        form.append("maxCps", maxCps);
        form.append("sourceLang", sourceLang);
        resp = await fetch("/api/jobs", { method: "POST", body: form });
      } else {
        if (!pastedText.trim()) {
          setBusy(false);
          setErrorMsg("Please paste valid .srt, .vtt, or .ass subtitle content first.");
          return;
        }
        resp = await fetch("/api/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text: pastedText,
            filename: pastedFilename || "pasted_subtitle.srt",
            mode,
            preset,
            watermark,
            offsetSec: Number(offsetSec) || 0,
            maxCharsPerLine: Number(maxCharsPerLine) || 38,
            maxCps: Number(maxCps) || 20,
            sourceLang,
          }),
        });
      }

      const data = (await resp.json()) as JobResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(data.error || "Could not start conversion.");
      }
      setStage(data.stage || "Processing...");
      setProgress(data.progress || 15);
      await pollJob(data.id);
    } catch (err) {
      setBusy(false);
      setErrorMsg(err instanceof Error ? err.message : "Conversion failed.");
    }
  };

  const handleExport = async (fmt: "srt" | "ass" | "vtt") => {
    if (!activeJob || !activeJob.cues.length) return;
    setExportErr(null);
    try {
      await exportSubtitleFile({
        cues: activeJob.cues,
        format: fmt,
        filename: activeJob.out_name || activeJob.filename,
        watermark: fmt === "srt" ? activeJob.watermark : false,
        preset: activeJob.preset || preset,
      });
    } catch (err) {
      setExportErr(err instanceof Error ? err.message : "Export failed.");
    }
  };

  const handleCopyAll = async () => {
    if (!activeJob || !activeJob.cues.length) return;
    const text = activeJob.cues
      .map((c) => `${c.index}\n${formatShortTime(c.start)} --> ${formatShortTime(c.end)}\n${c.text}`)
      .join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setExportErr("Clipboard access is unavailable in this browser context.");
    }
  };

  const isSelectedMediaFile = Boolean(
    selectedFile && !/\.(srt|ass|ssa|vtt)$/i.test(selectedFile.name)
  );
  const currentCue = activeJob?.cues[activeCueIdx] || null;
  const previewPreset = activeJob?.preset || preset;
  const isAssPreview = activeJob ? activeJob.mode === "ass" : mode === "ass";

  return (
    <div className="space-y-8">
      {/* Main 2-column balanced studio split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left Column: Input & Conversion Controls */}
        <section className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="mb-5">
              <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50 text-balance">
                Subtitle Conversion Workbench
              </h1>
              <p className="text-sm text-slate-600 dark:text-slate-400 mt-1.5 leading-relaxed">
                Convert audio, video, or subtitle files into balanced Tamil (.srt) or English styled (.ass) tracks.
              </p>
            </div>

            {/* Output Format Segmented Control */}
            <div className="mb-5">
              <div className="text-xs font-medium text-slate-500 dark:text-slate-400 mb-2">
                Output format
              </div>
              <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 dark:bg-slate-800/80 rounded-lg">
                {(
                  [
                    { id: "tamil", label: "Tamil (.srt)" },
                    { id: "ass", label: "English (.ass)" },
                    { id: "srt", label: "Clean (.srt)" },
                  ] as const
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setMode(item.id)}
                    className={`px-3 py-2 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      mode === item.id
                        ? "bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-50 shadow-xs"
                        : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100"
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Input Source Switcher */}
            <div className="flex items-center gap-5 border-b border-slate-200 dark:border-slate-800 mb-4">
              <button
                type="button"
                onClick={() => {
                  setInputTab("file");
                  setErrorMsg(null);
                }}
                className={`pb-2.5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                  inputTab === "file"
                    ? "border-blue-700 dark:border-blue-500 text-slate-900 dark:text-slate-50"
                    : "border-transparent text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200"
                }`}
              >
                Upload File
              </button>
              <button
                type="button"
                onClick={() => {
                  setInputTab("paste");
                  setErrorMsg(null);
                }}
                className={`pb-2.5 text-sm font-medium border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                  inputTab === "paste"
                    ? "border-blue-700 dark:border-blue-500 text-slate-900 dark:text-slate-50"
                    : "border-transparent text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200"
                }`}
              >
                Paste Subtitle Text
              </button>
            </div>

            {inputTab === "file" ? (
              <div className="mb-5">
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    if (e.dataTransfer.files.length > 0) {
                      validateAndSetFile(e.dataTransfer.files[0]);
                    }
                  }}
                  className={`border-2 border-dashed rounded-xl px-5 py-8 text-center cursor-pointer transition-colors ${
                    dragOver
                      ? "border-blue-600 bg-blue-50/70 dark:bg-blue-950/30"
                      : "border-slate-300 dark:border-slate-700 hover:border-blue-500 dark:hover:border-blue-500 bg-slate-50/60 dark:bg-slate-950/40"
                  }`}
                >
                  <Upload className="w-6 h-6 mx-auto mb-2.5 text-slate-500 dark:text-slate-400" />
                  <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                    Drop media or subtitle file, or click to browse
                  </p>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-1.5">
                    Video (.mp4, .mkv, .webm) · Audio (.mp3, .wav, .m4a, .ogg) · Subtitles (.srt, .ass, .vtt)
                  </p>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept={ACCEPTED_EXTENSIONS}
                    className="hidden"
                    onChange={(e) => validateAndSetFile(e.target.files?.[0] || null)}
                  />
                </div>

                {selectedFile && (
                  <div className="mt-3 flex items-center justify-between gap-3 px-3.5 py-2.5 rounded-lg bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">
                    <div className="flex items-center gap-2.5 min-w-0">
                      {/\.(srt|ass|ssa|vtt)$/i.test(selectedFile.name) ? (
                        <FileText className="w-4 h-4 text-blue-700 dark:text-blue-400 shrink-0" />
                      ) : /\.(mp3|wav|m4a|ogg|flac|aac)$/i.test(selectedFile.name) ? (
                        <FileAudio className="w-4 h-4 text-blue-700 dark:text-blue-400 shrink-0" />
                      ) : (
                        <Film className="w-4 h-4 text-blue-700 dark:text-blue-400 shrink-0" />
                      )}
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-slate-900 dark:text-slate-100 truncate">
                          {selectedFile.name}
                        </p>
                        <p className="text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
                          {formatBytes(selectedFile.size)}
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => validateAndSetFile(null)}
                      aria-label="Remove file"
                      className="p-1.5 text-slate-500 hover:text-red-600 dark:text-slate-400 dark:hover:text-red-400 rounded-md cursor-pointer"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                )}

                {isSelectedMediaFile && health && !health.asr_configured && (
                  <p className="mt-2.5 text-xs text-amber-700 dark:text-amber-400 leading-relaxed">
                    Note: Embedded English subtitles in videos extract automatically without keys. For speech-to-text transcription of raw audio, set <code className="font-mono">GROQ_API_KEY</code> or <code className="font-mono">DEEPGRAM_API_KEY</code>.
                  </p>
                )}
              </div>
            ) : (
              <div className="mb-5 space-y-3">
                <div>
                  <label
                    htmlFor="pastedName"
                    className="block text-xs font-medium text-slate-500 dark:text-slate-400 mb-1"
                  >
                    Output filename
                  </label>
                  <input
                    id="pastedName"
                    type="text"
                    value={pastedFilename}
                    onChange={(e) => setPastedFilename(e.target.value)}
                    className="w-full px-3 py-2 text-sm rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-600"
                  />
                </div>
                <div>
                  <label
                    htmlFor="pastedSub"
                    className="block text-xs font-medium text-slate-500 dark:text-slate-400 mb-1"
                  >
                    Raw SRT, WebVTT, or ASS content
                  </label>
                  <textarea
                    id="pastedSub"
                    rows={6}
                    value={pastedText}
                    onChange={(e) => setPastedText(e.target.value)}
                    placeholder={PASTE_PLACEHOLDER}
                    className="w-full px-3 py-2.5 text-xs font-mono rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-600 resize-y"
                  />
                </div>
              </div>
            )}

            {/* Collapsible Formatting & Timing Controls */}
            <div className="border-t border-slate-200 dark:border-slate-800 pt-4 mb-5">
              <button
                type="button"
                onClick={() => setShowOptions((v) => !v)}
                className="w-full flex items-center justify-between text-xs font-semibold text-slate-700 dark:text-slate-300 cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <SlidersHorizontal className="w-3.5 h-3.5" />
                  Formatting, Timing & Style Options
                </span>
                {showOptions ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>

              {showOptions && (
                <div className="mt-4 space-y-3.5">
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label
                        htmlFor="srcLangSelect"
                        className="block text-xs text-slate-500 dark:text-slate-400 mb-1"
                      >
                        Source language
                      </label>
                      <select
                        id="srcLangSelect"
                        value={sourceLang}
                        onChange={(e) => setSourceLang(e.target.value)}
                        className="w-full px-2.5 py-2 text-xs rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
                      >
                        <option value="auto">Auto-detect</option>
                        <option value="en">English</option>
                        <option value="ja">Japanese</option>
                        <option value="ko">Korean</option>
                        <option value="hi">Hindi</option>
                        <option value="zh">Chinese</option>
                        <option value="es">Spanish</option>
                        <option value="fr">French</option>
                        <option value="de">German</option>
                      </select>
                    </div>
                    <div>
                      <label
                        htmlFor="assPresetSelect"
                        className="block text-xs text-slate-500 dark:text-slate-400 mb-1"
                      >
                        ASS visual preset
                      </label>
                      <select
                        id="assPresetSelect"
                        value={preset}
                        onChange={(e) => setPreset(e.target.value as AssPreset)}
                        className="w-full px-2.5 py-2 text-xs rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
                      >
                        <option value="srm_classic">SRM Classic Bold (23pt)</option>
                        <option value="mobile_contrast">Mobile High-Contrast (25pt)</option>
                        <option value="cinema_clean">Cinema Clean (21pt)</option>
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-3">
                    <div>
                      <label
                        htmlFor="offsetInput"
                        className="block text-xs text-slate-500 dark:text-slate-400 mb-1"
                      >
                        Offset (s)
                      </label>
                      <input
                        id="offsetInput"
                        type="number"
                        step="0.05"
                        value={offsetSec}
                        onChange={(e) => setOffsetSec(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="cplInput"
                        className="block text-xs text-slate-500 dark:text-slate-400 mb-1"
                      >
                        Max chars/line
                      </label>
                      <input
                        id="cplInput"
                        type="number"
                        min={20}
                        max={60}
                        value={maxCharsPerLine}
                        onChange={(e) => setMaxCharsPerLine(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="cpsInput"
                        className="block text-xs text-slate-500 dark:text-slate-400 mb-1"
                      >
                        Max CPS
                      </label>
                      <input
                        id="cpsInput"
                        type="number"
                        min={10}
                        max={30}
                        value={maxCps}
                        onChange={(e) => setMaxCps(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
                      />
                    </div>
                  </div>

                  <label className="flex items-center gap-2.5 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={watermark}
                      onChange={(e) => setWatermark(e.target.checked)}
                      className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                    />
                    Include @SRIRAM007 intro credit when intro space allows (non-overlapping)
                  </label>
                </div>
              )}
            </div>
          </div>

          {/* Submit Action, Live Progress & Error Feedback */}
          <div>
            <button
              type="button"
              disabled={busy || (inputTab === "file" ? !selectedFile : !pastedText.trim())}
              onClick={() => void handleConvert()}
              className="w-full py-2.5 px-4 rounded-lg bg-blue-700 hover:bg-blue-800 disabled:opacity-50 disabled:cursor-not-allowed text-white text-sm font-semibold transition-colors whitespace-nowrap cursor-pointer"
            >
              {busy
                ? "Converting..."
                : mode === "tamil"
                  ? "Convert to Tamil (.srt)"
                  : mode === "ass"
                    ? "Convert to English Styled (.ass)"
                    : "Format Clean Subtitles (.srt)"}
            </button>

            {busy && (
              <div className="mt-4">
                <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-400 mb-1.5">
                  <span>{stage}</span>
                  <span className="font-mono tabular-nums font-medium">{progress}%</span>
                </div>
                <div className="h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-blue-700 dark:bg-blue-500 transition-[width] duration-200"
                    style={{ width: `${Math.max(5, progress)}%` }}
                  />
                </div>
              </div>
            )}

            {errorMsg && (
              <div
                role="alert"
                className="mt-4 p-3.5 rounded-lg bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900/70 text-xs text-red-800 dark:text-red-300 flex items-start gap-2.5"
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="font-semibold">Conversion error</p>
                  <p className="leading-relaxed">{errorMsg}</p>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Right Column: Live 16:9 Cinema Preview & Cue Inspector */}
        <section className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
              <h2 className="text-base font-bold text-slate-900 dark:text-slate-50">
                Subtitle Preview & Output
              </h2>
              {activeJob ? (
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
                  <span className="text-slate-900 dark:text-slate-200 font-medium font-sans">
                    {activeJob.out_name}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>{activeJob.cue_count} cues</span>
                  <span aria-hidden="true">·</span>
                  <span>{langLabel(activeJob.detected_lang)}</span>
                  <span aria-hidden="true">·</span>
                  <span>{activeJob.source_method}</span>
                </div>
              ) : (
                <span className="text-xs text-slate-500 dark:text-slate-400">
                  Ready for preview
                </span>
              )}
            </div>

            {/* 16:9 Dark Cinema Stage */}
            <div className="relative aspect-video rounded-lg bg-slate-950 overflow-hidden flex flex-col justify-between p-5 mb-4 border border-slate-800">
              <div className="flex items-center justify-between text-xs text-slate-400 font-mono tabular-nums">
                <span>
                  {isAssPreview
                    ? `ASS · ${previewPreset === "mobile_contrast" ? "Mobile High-Contrast" : previewPreset === "cinema_clean" ? "Cinema Clean" : "SRM Classic Bold 23pt"}`
                    : "SRT · UTF-8 BOM (VLC & MX Player)"}
                </span>
                <span>
                  {currentCue
                    ? `${formatShortTime(currentCue.start)} → ${formatShortTime(currentCue.end)}`
                    : "00:00.00 → 00:00.00"}
                </span>
              </div>

              <div className="flex-1 flex items-end justify-center pb-3">
                {currentCue ? (
                  <p
                    className={`text-center max-w-[92%] whitespace-pre-line leading-snug ass-outline-text font-tamil ${
                      isAssPreview && previewPreset === "mobile_contrast"
                        ? "text-amber-300 text-lg sm:text-xl font-bold"
                        : isAssPreview && previewPreset === "cinema_clean"
                          ? "text-slate-100 text-base sm:text-lg font-medium"
                          : "text-white text-lg sm:text-xl font-bold"
                    }`}
                  >
                    {currentCue.text}
                  </p>
                ) : (
                  <div className="text-center max-w-md my-auto space-y-3">
                    <p className="text-sm text-slate-300">
                      Upload a media or subtitle file, or run an instant sample to inspect Tamil & styled ASS output here.
                    </p>
                    <div className="flex items-center justify-center gap-2.5">
                      <button
                        type="button"
                        disabled={sampleBusy}
                        onClick={() => void onRunSample("english", mode)}
                        className="px-3.5 py-1.5 text-xs font-semibold rounded-md bg-blue-700 hover:bg-blue-600 text-white transition-colors whitespace-nowrap cursor-pointer disabled:opacity-50"
                      >
                        {sampleBusy ? "Loading..." : "Load Cinema Sample"}
                      </button>
                      <button
                        type="button"
                        disabled={sampleBusy}
                        onClick={() => void onRunSample("anime", mode)}
                        className="px-3.5 py-1.5 text-xs font-semibold rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors whitespace-nowrap cursor-pointer disabled:opacity-50"
                      >
                        Load Anime Sample
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* Playback scrubber bar */}
              {activeJob && activeJob.cues.length > 0 && (
                <div className="flex items-center gap-3 pt-2 border-t border-slate-800/80">
                  <button
                    type="button"
                    onClick={() => setIsPlaying((p) => !p)}
                    aria-label={isPlaying ? "Pause preview" : "Play preview"}
                    className="flex items-center gap-1.5 text-xs font-medium text-slate-200 hover:text-white whitespace-nowrap cursor-pointer"
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                    {isPlaying ? "Pause" : "Preview"}
                  </button>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, activeJob.cues.length - 1)}
                    value={activeCueIdx}
                    onChange={(e) => {
                      setIsPlaying(false);
                      setActiveCueIdx(Number(e.target.value));
                    }}
                    aria-label="Subtitle cue position"
                    className="flex-1 accent-blue-600 cursor-pointer"
                  />
                  <span className="text-xs font-mono tabular-nums text-slate-400">
                    {activeCueIdx + 1} / {activeJob.cues.length}
                  </span>
                </div>
              )}
            </div>

            {/* Cue List Inspector */}
            <div className="border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
              <div className="max-h-56 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800/80">
                {activeJob && activeJob.cues.length > 0 ? (
                  activeJob.cues.map((cue, idx) => {
                    const cps = computeCps(cue);
                    const highCps = cps > 20;
                    const active = idx === activeCueIdx;
                    return (
                      <button
                        key={`${cue.index}-${idx}`}
                        type="button"
                        onClick={() => {
                          setIsPlaying(false);
                          setActiveCueIdx(idx);
                        }}
                        className={`w-full text-left px-3.5 py-2.5 grid grid-cols-12 gap-2 items-start transition-colors cursor-pointer ${
                          active
                            ? "bg-blue-50/90 dark:bg-blue-950/35"
                            : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                        }`}
                      >
                        <span className="col-span-3 font-mono tabular-nums text-xs text-slate-500 dark:text-slate-400 pt-0.5">
                          {formatShortTime(cue.start)}
                        </span>
                        <span className="col-span-7 text-sm text-slate-900 dark:text-slate-100 font-tamil whitespace-pre-line leading-snug">
                          {cue.text}
                        </span>
                        <span
                          className={`col-span-2 text-right font-mono tabular-nums text-xs pt-0.5 ${
                            highCps
                              ? "text-amber-700 dark:text-amber-400 font-semibold"
                              : "text-slate-500 dark:text-slate-400"
                          }`}
                        >
                          {cps.toFixed(1)} CPS
                        </span>
                      </button>
                    );
                  })
                ) : (
                  <div className="px-4 py-8 text-center text-xs text-slate-500 dark:text-slate-400">
                    Converted subtitle cues will appear here with timestamps and reading-speed metrics.
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Output Action Row */}
          {activeJob && activeJob.cues.length > 0 && (
            <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() =>
                      void handleExport(activeJob.mode === "ass" ? "ass" : "srt")
                    }
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold transition-colors whitespace-nowrap cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download {activeJob.mode === "ass" ? ".ass" : ".srt"}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      void handleExport(activeJob.mode === "ass" ? "srt" : "ass")
                    }
                    className="px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer"
                  >
                    Export {activeJob.mode === "ass" ? ".srt" : ".ass"}
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleExport("vtt")}
                    className="px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-200 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer"
                  >
                    Export .vtt
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleCopyAll()}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap cursor-pointer"
                  >
                    {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                    {copied ? "Copied" : "Copy"}
                  </button>
                  <button
                    type="button"
                    onClick={onOpenEditor}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap cursor-pointer"
                  >
                    <Pencil className="w-3.5 h-3.5" />
                    Open in Editor
                  </button>
                </div>
              </div>
              {exportErr && (
                <p className="text-xs text-red-700 dark:text-red-400">{exportErr}</p>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Recent Session History */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
        <div className="flex items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-base font-bold text-slate-900 dark:text-slate-50">
              Recent Conversions
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Saved locally in your browser so you can reopen, edit, or re-export without re-uploading.
            </p>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={onClearHistory}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-red-600 dark:text-slate-400 dark:hover:text-red-400 whitespace-nowrap cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear History
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <p className="text-sm text-slate-500 dark:text-slate-400 py-4">
            No conversions yet. Upload a file or click Try Sample above to start your first project.
          </p>
        ) : (
          <div className="divide-y divide-slate-100 dark:divide-slate-800">
            {history.map((item) => (
              <div
                key={item.id}
                className="py-3 flex flex-wrap items-center justify-between gap-3"
              >
                <div className="min-w-0">
                  <p className="text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
                    {item.out_name}
                  </p>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400 mt-0.5 font-mono tabular-nums">
                    <span className="font-sans">{item.mode === "tamil" ? "Tamil SRT" : item.mode === "ass" ? "English ASS" : "Clean SRT"}</span>
                    <span aria-hidden="true">·</span>
                    <span>{item.cue_count} cues</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-sans">{langLabel(item.detected_lang)}</span>
                    <span aria-hidden="true">·</span>
                    <span>{new Date(item.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onSelectHistory(item)}
                  className="px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap cursor-pointer"
                >
                  Open Project
                </button>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
};
