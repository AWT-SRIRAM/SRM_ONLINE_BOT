import React, { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { BotHubView } from "./components/BotHubView";
import { ConverterView } from "./components/ConverterView";
import { EditorView } from "./components/EditorView";
import { RulesView } from "./components/RulesView";
import type {
  HealthInfo,
  HistoryEntry,
  JobResponse,
  OutputMode,
  StudioTab,
  SubtitleCue,
} from "./types";

const HISTORY_KEY = "srm_subtitle_studio_history_v1";
const THEME_KEY = "srm_subtitle_studio_theme";

function loadHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 12) : [];
  } catch {
    return [];
  }
}

export function App() {
  const [tab, setTab] = useState<StudioTab>("converter");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [activeJob, setActiveJob] = useState<JobResponse | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>(loadHistory);
  const [sampleBusy, setSampleBusy] = useState(false);
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem(THEME_KEY) === "dark";
    } catch {
      return false;
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    try {
      localStorage.setItem(THEME_KEY, darkMode ? "dark" : "light");
    } catch {
      // Ignore storage error
    }
  }, [darkMode]);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((d: HealthInfo) => setHealth(d))
      .catch(() => {});
  }, []);

  const persistHistory = (next: HistoryEntry[]) => {
    setHistory(next);
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(next.slice(0, 12)));
    } catch {
      // Ignore quota errors
    }
  };

  const handleJobCompleted = (job: JobResponse) => {
    setActiveJob(job);
    const entry: HistoryEntry = {
      id: job.id,
      filename: job.filename,
      out_name: job.out_name,
      mode: job.mode,
      preset: job.preset,
      watermark: job.watermark,
      detected_lang: job.detected_lang,
      source_method: job.source_method,
      cue_count: job.cue_count,
      cues: job.cues,
      created_at: job.created_at,
    };
    persistHistory([entry, ...history.filter((h) => h.id !== entry.id)].slice(0, 12));
  };

  const handleSelectHistory = (entry: HistoryEntry) => {
    setActiveJob({
      ...entry,
      status: "completed",
      stage: "Ready",
      progress: 100,
      error: null,
    });
    setTab("converter");
  };

  const handleUpdateCues = (cues: SubtitleCue[]) => {
    if (!activeJob) return;
    const updated: JobResponse = {
      ...activeJob,
      cues,
      cue_count: cues.length,
    };
    setActiveJob(updated);
    persistHistory(
      history.map((h) =>
        h.id === updated.id ? { ...h, cues, cue_count: cues.length } : h
      )
    );
  };

  const handleRunSample = async (
    sample: "english" | "anime" = "english",
    mode: OutputMode = "tamil"
  ) => {
    setSampleBusy(true);
    try {
      const resp = await fetch("/api/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample, mode }),
      });
      const data = (await resp.json()) as JobResponse;
      if (resp.ok && data.status === "completed") {
        handleJobCompleted(data);
        setTab("converter");
      }
    } finally {
      setSampleBusy(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-[#0B1120] text-slate-900 dark:text-slate-100">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-20 bg-white/95 dark:bg-slate-900/95 backdrop-blur-xs border-b border-slate-200 dark:border-slate-800">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setTab("converter")}
            className="text-base font-bold tracking-tight text-slate-900 dark:text-slate-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            SRM Subtitle Studio
          </button>

          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-6 text-sm font-medium"
          >
            {(
              [
                { id: "converter", label: "Converter" },
                { id: "editor", label: "Subtitle Editor" },
                { id: "bot", label: "Telegram Bot" },
                { id: "rules", label: "Timing Rules" },
              ] as const
            ).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  tab === item.id
                    ? "border-blue-700 dark:border-blue-500 text-slate-900 dark:text-slate-50"
                    : "border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              disabled={sampleBusy}
              onClick={() => void handleRunSample("english", "tamil")}
              className="px-4 py-2 rounded-lg bg-blue-700 hover:bg-blue-800 disabled:opacity-50 text-white text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {sampleBusy ? "Loading..." : "Try Sample"}
            </button>
          </div>
        </div>

        {/* Mobile Nav Strip */}
        <div className="md:hidden border-t border-slate-200 dark:border-slate-800 px-4 py-2 flex items-center gap-4 overflow-x-auto text-xs font-medium">
          {(
            [
              { id: "converter", label: "Converter" },
              { id: "editor", label: "Subtitle Editor" },
              { id: "bot", label: "Telegram Bot" },
              { id: "rules", label: "Timing Rules" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className={`whitespace-nowrap shrink-0 cursor-pointer ${
                tab === item.id
                  ? "text-blue-700 dark:text-blue-400 font-semibold"
                  : "text-slate-600 dark:text-slate-400"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </header>

      {/* Main Content Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        {tab === "converter" && (
          <ConverterView
            health={health}
            activeJob={activeJob}
            history={history}
            onJobCompleted={handleJobCompleted}
            onSelectHistory={handleSelectHistory}
            onClearHistory={() => persistHistory([])}
            onOpenEditor={() => setTab("editor")}
            onRunSample={handleRunSample}
            sampleBusy={sampleBusy}
          />
        )}
        {tab === "editor" && (
          <EditorView
            activeJob={activeJob}
            onUpdateCues={handleUpdateCues}
            onRunSample={handleRunSample}
            sampleBusy={sampleBusy}
          />
        )}
        {tab === "bot" && <BotHubView health={health} />}
        {tab === "rules" && <RulesView />}
      </main>

      {/* Quiet Footer with Theme Switch */}
      <footer className="border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900">
        <div className="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500 dark:text-slate-400">
          <div className="flex flex-wrap items-center gap-2">
            <span>SRM Subtitle Studio</span>
            <span aria-hidden="true">·</span>
            <span>Built on SRM_AUTOSUB_BOT &amp; SRM_TAMIL_SUB</span>
            <span aria-hidden="true">·</span>
            <span>Original Developer: SRIRAM S</span>
          </div>
          <button
            type="button"
            onClick={() => setDarkMode((d) => !d)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-slate-100 whitespace-nowrap cursor-pointer"
          >
            {darkMode ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
            {darkMode ? "Light Theme" : "Dark Theme"}
          </button>
        </div>
      </footer>
    </div>
  );
}

export default App;
