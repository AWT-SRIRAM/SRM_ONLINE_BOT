import React, { useMemo, useState } from "react";
import {
  Clock,
  Download,
  Plus,
  Search,
  Trash2,
  Wand2,
} from "lucide-react";
import type { AssPreset, JobResponse, OutputMode, SubtitleCue } from "../types";
import {
  computeCps,
  exportSubtitleFile,
  formatSrtTime,
  maxLineLength,
} from "../utils/subtitleFormat";

interface EditorViewProps {
  activeJob: JobResponse | null;
  onUpdateCues: (cues: SubtitleCue[]) => void;
  onRunSample: (sample: "english" | "anime", mode: OutputMode) => Promise<void>;
  sampleBusy: boolean;
}

type CueFilter = "all" | "high_cps" | "long_line";

export const EditorView: React.FC<EditorViewProps> = ({
  activeJob,
  onUpdateCues,
  onRunSample,
  sampleBusy,
}) => {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<CueFilter>("all");
  const [customShiftMs, setCustomShiftMs] = useState("250");
  const [preset, setPreset] = useState<AssPreset>(activeJob?.preset || "srm_classic");
  const [watermark, setWatermark] = useState(activeJob?.watermark ?? true);
  const [notice, setNotice] = useState<string | null>(null);

  const cues = activeJob?.cues || [];

  const stats = useMemo(() => {
    const highCps = cues.filter((c) => computeCps(c) > 20).length;
    const longLines = cues.filter((c) => maxLineLength(c.text) > 38).length;
    const totalDur = cues.length ? cues[cues.length - 1].end : 0;
    return { highCps, longLines, totalDur };
  }, [cues]);

  const filteredCues = useMemo(() => {
    const q = search.trim().toLowerCase();
    return cues
      .map((cue, idx) => ({ cue, idx }))
      .filter(({ cue }) => {
        if (filter === "high_cps" && computeCps(cue) <= 20) return false;
        if (filter === "long_line" && maxLineLength(cue.text) <= 38) return false;
        if (
          q &&
          !cue.text.toLowerCase().includes(q) &&
          !cue.sourceText.toLowerCase().includes(q)
        ) {
          return false;
        }
        return true;
      });
  }, [cues, search, filter]);

  const showTempNotice = (msg: string) => {
    setNotice(msg);
    window.setTimeout(() => setNotice(null), 2600);
  };

  const shiftAllTimings = (deltaMs: number) => {
    if (!cues.length || !Number.isFinite(deltaMs) || deltaMs === 0) return;
    const deltaSec = deltaMs / 1000;
    const shifted = cues.map((c) => {
      const start = Math.max(0, Number((c.start + deltaSec).toFixed(3)));
      const end = Math.max(start + 0.1, Number((c.end + deltaSec).toFixed(3)));
      return { ...c, start, end };
    });
    onUpdateCues(shifted);
    showTempNotice(
      `Shifted ${cues.length} cues by ${deltaMs > 0 ? "+" : ""}${deltaMs}ms.`
    );
  };

  const applySrmTimingFix = () => {
    if (!cues.length) return;
    const sorted = [...cues]
      .sort((a, b) => a.start - b.start)
      .map((c, i) => ({ ...c, index: i + 1 }));

    for (let i = 0; i < sorted.length; i++) {
      const cur = sorted[i];
      const next = sorted[i + 1];
      let end = Math.max(cur.start + 0.1, cur.end);
      const chars = cur.text.replace(/\r?\n/g, " ").trim().length;
      const dur = end - cur.start;
      if (dur > 0 && chars / dur > 20) {
        const extra = Math.min(1.5, chars / 20 - dur);
        end += Math.max(0, extra);
      }
      if (end - cur.start < 1.0) end = cur.start + 1.0;
      if (end - cur.start > 7.0) end = cur.start + 7.0;
      if (next) {
        const maxEnd = next.start - 0.08;
        if (end > maxEnd) {
          end = maxEnd > cur.start + 0.15 ? maxEnd : Math.max(cur.start + 0.1, next.start - 0.02);
        }
      }
      cur.end = Number(end.toFixed(3));
    }
    onUpdateCues(sorted);
    showTempNotice("Applied SRM timing rules (1.0s–7.0s bounds, 20 CPS cap, 80ms frame gap).");
  };

  const handleFieldChange = (
    idx: number,
    field: "start" | "end" | "text",
    value: string
  ) => {
    const next = [...cues];
    const target = { ...next[idx] };
    if (field === "text") {
      target.text = value;
    } else {
      const parsed = Number.parseFloat(value);
      if (!Number.isFinite(parsed) || parsed < 0) return;
      target[field] = Number(parsed.toFixed(3));
      if (target.end <= target.start) {
        target.end = Number((target.start + 0.5).toFixed(3));
      }
    }
    next[idx] = target;
    onUpdateCues(next);
  };

  const handleDeleteCue = (idx: number) => {
    const next = cues
      .filter((_, i) => i !== idx)
      .map((c, i) => ({ ...c, index: i + 1 }));
    onUpdateCues(next);
  };

  const handleAddCue = () => {
    const last = cues[cues.length - 1];
    const start = last ? Number((last.end + 0.25).toFixed(3)) : 6.2;
    const end = Number((start + 2.5).toFixed(3));
    onUpdateCues([
      ...cues,
      {
        index: cues.length + 1,
        start,
        end,
        sourceText: "",
        text: "New subtitle line",
      },
    ]);
  };

  const handleExport = async (fmt: "srt" | "ass" | "vtt") => {
    if (!activeJob || !cues.length) return;
    try {
      await exportSubtitleFile({
        cues,
        format: fmt,
        filename: activeJob.out_name || activeJob.filename,
        watermark: fmt === "srt" ? watermark : false,
        preset,
      });
      showTempNotice(`Exported ${fmt.toUpperCase()} file.`);
    } catch (err) {
      showTempNotice(err instanceof Error ? err.message : "Export failed.");
    }
  };

  if (!activeJob || cues.length === 0) {
    return (
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-12 text-center max-w-2xl mx-auto">
        <h1 className="text-xl font-bold text-slate-900 dark:text-slate-50">
          No active subtitle project
        </h1>
        <p className="text-sm text-slate-600 dark:text-slate-400 mt-2 mb-6 leading-relaxed">
          Convert an audio, video, or subtitle file in the Converter tab, or load a sample project to test live editing, timing shifts, and CPS validation.
        </p>
        <button
          type="button"
          disabled={sampleBusy}
          onClick={() => void onRunSample("english", "tamil")}
          className="px-4 py-2.5 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-sm font-semibold transition-colors whitespace-nowrap cursor-pointer disabled:opacity-50"
        >
          {sampleBusy ? "Loading Sample..." : "Load Tamil Sample Project"}
        </button>
      </section>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Metrics Strip */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
        <div className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-slate-200 dark:border-slate-800">
          <div>
            <h1 className="text-xl font-bold text-slate-900 dark:text-slate-50">
              Subtitle Editor & Timing Sync
            </h1>
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400 mt-1 font-mono tabular-nums">
              <span className="font-sans font-medium text-slate-800 dark:text-slate-200">
                {activeJob.out_name}
              </span>
              <span aria-hidden="true">·</span>
              <span>{cues.length} cues</span>
              <span aria-hidden="true">·</span>
              <span>Duration {formatSrtTime(stats.totalDur).slice(0, 8)}</span>
              <span aria-hidden="true">·</span>
              <span className={stats.highCps > 0 ? "text-amber-700 dark:text-amber-400 font-semibold" : ""}>
                {stats.highCps} high-CPS
              </span>
              <span aria-hidden="true">·</span>
              <span>{stats.longLines} over 38 chars</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleExport("srt")}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-blue-700 hover:bg-blue-800 text-white text-xs font-semibold whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Export .srt
            </button>
            <button
              type="button"
              onClick={() => void handleExport("ass")}
              className="px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap cursor-pointer"
            >
              Export .ass
            </button>
            <button
              type="button"
              onClick={() => void handleExport("vtt")}
              className="px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap cursor-pointer"
            >
              Export .vtt
            </button>
          </div>
        </div>

        {/* Timing Shifter & Filter Toolbar */}
        <div className="pt-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-700 dark:text-slate-300 mr-1">
              <Clock className="w-3.5 h-3.5" />
              Shift all:
            </span>
            {[-500, -100, 100, 500].map((ms) => (
              <button
                key={ms}
                type="button"
                onClick={() => shiftAllTimings(ms)}
                className="px-2.5 py-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-xs font-mono tabular-nums text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
              >
                {ms > 0 ? `+${ms}ms` : `${ms}ms`}
              </button>
            ))}
            <div className="flex items-center gap-1 ml-1">
              <input
                type="number"
                value={customShiftMs}
                onChange={(e) => setCustomShiftMs(e.target.value)}
                aria-label="Custom shift milliseconds"
                className="w-20 px-2 py-1.5 text-xs font-mono tabular-nums rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
              />
              <button
                type="button"
                onClick={() => shiftAllTimings(Number(customShiftMs) || 0)}
                className="px-2.5 py-1.5 rounded-md bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 text-xs font-medium whitespace-nowrap cursor-pointer"
              >
                Shift ms
              </button>
            </div>
            <button
              type="button"
              onClick={applySrmTimingFix}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap cursor-pointer"
            >
              <Wand2 className="w-3.5 h-3.5" />
              Fix Timing & Gaps
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <select
              value={preset}
              onChange={(e) => setPreset(e.target.value as AssPreset)}
              aria-label="ASS Export Style"
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-700 dark:text-slate-200"
            >
              <option value="srm_classic">ASS: SRM Classic Bold</option>
              <option value="mobile_contrast">ASS: Mobile High-Contrast</option>
              <option value="cinema_clean">ASS: Cinema Clean</option>
            </select>
            <label className="flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-300 cursor-pointer whitespace-nowrap">
              <input
                type="checkbox"
                checked={watermark}
                onChange={(e) => setWatermark(e.target.checked)}
              />
              SRT Intro Credit
            </label>
          </div>
        </div>

        {/* Search & Filter Row */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="relative flex-1 min-w-[220px] max-w-sm">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search source or translated lines..."
              className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
          </div>

          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800/80 rounded-lg">
              {(
                [
                  { id: "all", label: `All (${cues.length})` },
                  { id: "high_cps", label: `High CPS (${stats.highCps})` },
                  { id: "long_line", label: `>38 Chars (${stats.longLines})` },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setFilter(item.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md whitespace-nowrap cursor-pointer transition-colors ${
                    filter === item.id
                      ? "bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-50 shadow-xs"
                      : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100"
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={handleAddCue}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 whitespace-nowrap cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              Add Cue
            </button>
          </div>
        </div>

        {notice && (
          <p className="mt-3 text-xs font-medium text-emerald-700 dark:text-emerald-400">
            {notice}
          </p>
        )}
      </section>

      {/* High-Density Editable Cue Table */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 text-xs font-semibold text-slate-500 dark:text-slate-400">
                <th className="py-2.5 px-3 w-12">#</th>
                <th className="py-2.5 px-3 w-28">Start (s)</th>
                <th className="py-2.5 px-3 w-28">End (s)</th>
                <th className="py-2.5 px-3 w-28 text-right">Speed</th>
                <th className="py-2.5 px-3 w-1/4">Original</th>
                <th className="py-2.5 px-3">Subtitle Output (Editable)</th>
                <th className="py-2.5 px-3 w-12"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 text-sm">
              {filteredCues.map(({ cue, idx }) => {
                const cps = computeCps(cue);
                const dur = Math.max(0, cue.end - cue.start);
                const overCps = cps > 20;
                return (
                  <tr
                    key={`${cue.index}-${idx}`}
                    className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30 align-top"
                  >
                    <td className="py-2.5 px-3 font-mono tabular-nums text-xs text-slate-500 dark:text-slate-400 pt-3.5">
                      {cue.index}
                    </td>
                    <td className="py-2.5 px-3">
                      <input
                        type="number"
                        step="0.05"
                        min={0}
                        value={cue.start}
                        onChange={(e) => handleFieldChange(idx, "start", e.target.value)}
                        aria-label={`Cue ${cue.index} start time`}
                        className="w-24 px-2 py-1 text-xs font-mono tabular-nums rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
                      />
                    </td>
                    <td className="py-2.5 px-3">
                      <input
                        type="number"
                        step="0.05"
                        min={0.1}
                        value={cue.end}
                        onChange={(e) => handleFieldChange(idx, "end", e.target.value)}
                        aria-label={`Cue ${cue.index} end time`}
                        className="w-24 px-2 py-1 text-xs font-mono tabular-nums rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100"
                      />
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs pt-3">
                      <div
                        className={
                          overCps
                            ? "text-amber-700 dark:text-amber-400 font-semibold"
                            : "text-slate-700 dark:text-slate-300"
                        }
                      >
                        {cps.toFixed(1)} CPS
                      </div>
                      <div className="text-slate-400">{dur.toFixed(2)}s</div>
                    </td>
                    <td className="py-2.5 px-3 text-xs text-slate-500 dark:text-slate-400 pt-3 whitespace-pre-line leading-relaxed">
                      {cue.sourceText || "—"}
                    </td>
                    <td className="py-2.5 px-3">
                      <textarea
                        rows={2}
                        value={cue.text}
                        onChange={(e) => handleFieldChange(idx, "text", e.target.value)}
                        aria-label={`Cue ${cue.index} subtitle text`}
                        className="w-full px-2.5 py-1.5 text-sm font-tamil rounded border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-600 resize-y"
                      />
                    </td>
                    <td className="py-2.5 px-3 pt-3">
                      <button
                        type="button"
                        onClick={() => handleDeleteCue(idx)}
                        aria-label={`Delete cue ${cue.index}`}
                        className="p-1.5 text-slate-400 hover:text-red-600 dark:hover:text-red-400 rounded cursor-pointer"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </td>
                  </tr>
                );
              })}
              {filteredCues.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-xs text-slate-500 dark:text-slate-400">
                    No cues match the current search or filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
