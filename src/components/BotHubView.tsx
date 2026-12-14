import React, { useState } from "react";
import { Check, Copy, Send } from "lucide-react";
import type { HealthInfo } from "../types";

interface BotHubViewProps {
  health: HealthInfo | null;
}

type SimScreen =
  | "start"
  | "speed"
  | "settings"
  | "status"
  | "help"
  | "about"
  | "upload_video"
  | "upload_srt"
  | "done_tamil"
  | "done_ass";

const ENV_TEMPLATE = `API_ID=12345678
API_HASH=your_telegram_api_hash
BOT_TOKEN=your_botfather_token
GROQ_API_KEY=your_free_groq_key
ASR_BACKEND=groq
TRANSLATE_BACKEND=google
DEFAULT_MODE=tamil
DEFAULT_WATERMARK=true
ALLOWED_USERS=`;

export const BotHubView: React.FC<BotHubViewProps> = ({ health }) => {
  const [screen, setScreen] = useState<SimScreen>("start");
  const [defaultMode, setDefaultMode] = useState<"tamil" | "ass" | "ask">("tamil");
  const [watermarkOn, setWatermarkOn] = useState(true);
  const [copiedEnv, setCopiedEnv] = useState(false);

  const cycleMode = () => {
    setDefaultMode((prev) =>
      prev === "tamil" ? "ass" : prev === "ass" ? "ask" : "tamil"
    );
  };

  const handleCopyEnv = async () => {
    try {
      await navigator.clipboard.writeText(ENV_TEMPLATE);
      setCopiedEnv(true);
      window.setTimeout(() => setCopiedEnv(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  const renderBotCard = () => {
    switch (screen) {
      case "start":
        return {
          title: "Welcome to SRM Online Subtitle Bot",
          body: `Unified 24/7 Cloud Edition combining SRM_AUTOSUB_BOT + SRM_TAMIL_SUB.\n\nDefault Mode: ${
            defaultMode === "tamil"
              ? "Tamil Subtitles (.srt) — Extract/Transcribe + Translate to Tamil"
              : defaultMode === "ass"
                ? "English Styled Subtitles (.ass) — Transcribe English + SRM ASS Styling"
                : "Ask Every File — Choose Tamil .srt or English .ass per upload"
          }\n\nSend any video, audio, voice note, or .srt / .ass / .vtt file to begin.`,
          buttons: [
            [
              {
                label:
                  defaultMode === "tamil"
                    ? "Default: Tamil (.srt)"
                    : defaultMode === "ass"
                      ? "Default: English (.ass)"
                      : "Default: Ask Every File",
                action: cycleMode,
              },
            ],
            [
              { label: "Speed & Engine", action: () => setScreen("speed") },
              { label: "Settings", action: () => setScreen("settings") },
            ],
            [
              { label: "Bot Status", action: () => setScreen("status") },
              { label: "How to Use", action: () => setScreen("help") },
            ],
            [{ label: "About", action: () => setScreen("about") }],
          ],
        };
      case "speed":
        return {
          title: "Cloud Engine & Speed",
          body: `Hosting: 24/7 Online Mode\nASR Engine: ${(health?.asr_backend || "groq").toUpperCase()} Cloud (whisper-large-v3-turbo)\nTamil Translator: ${(health?.translate_backend || "google").toUpperCase()} (Free, auto-fallback)\nFFmpeg Ready: ${health?.ffmpeg_available ? "Yes" : "Checking..."}\nSmart Fast-Track: Automatically extracts embedded English subtitles before calling ASR.`,
          buttons: [[{ label: "Back to Main Menu", action: () => setScreen("start") }]],
        };
      case "settings":
        return {
          title: "Subtitle Formatting & Rules",
          body: `Max Chars/Line: 38\nMax Lines/Block: 2 lines (5-tier linguistic split)\nReading Speed: 20.0 CPS\nDuration Range: 1.0s – 7.0s\nEnglish Style: Default 23pt Bold, #FFFFFF, Outline 2, Shadow 2 (.ass)\nTamil Output: UTF-8 BOM (.srt) for VLC & MX Player\nIntro Credit: ${watermarkOn ? "Enabled (@SRIRAM007 when intro allows)" : "Disabled"}`,
          buttons: [
            [
              {
                label: watermarkOn ? "Intro Credit: ON (Tap to Disable)" : "Intro Credit: OFF (Tap to Enable)",
                action: () => setWatermarkOn((w) => !w),
              },
            ],
            [{ label: "Back to Main Menu", action: () => setScreen("start") }],
          ],
        };
      case "status":
        return {
          title: "Bot Status",
          body: `State: Idle & ready\nActive Queue: 0 job(s)\nError Handling: Preserves error details on screen (never auto-deletes)\nFloodWait Protection: Active with exponential retry`,
          buttons: [[{ label: "Back to Main Menu", action: () => setScreen("start") }]],
        };
      case "help":
        return {
          title: "How to Use SRM Subtitle Bot",
          body: `1. Send any video (.mp4, .mkv, .webm, .mov, .avi), audio (.mp3, .m4a, .wav, .ogg, .flac), voice note, or subtitle (.srt, .ass, .vtt).\n2. Tap Tamil (.srt) or English Styled (.ass).\n3. Follow live download/translation progress and receive a cleanly named subtitle file.`,
          buttons: [[{ label: "Back to Main Menu", action: () => setScreen("start") }]],
        };
      case "about":
        return {
          title: "About SRM Online Subtitle Bot",
          body: `Unified 24/7 cloud edition built on:\n• SRM_AUTOSUB_BOT — English Speech-to-Text + Styled .ass\n• SRM_TAMIL_SUB — Smart Embedded Extraction + Multi-language to Tamil .srt\n\nOriginal Developer: SRIRAM S (@SRIRAM007)`,
          buttons: [[{ label: "Back to Main Menu", action: () => setScreen("start") }]],
        };
      case "upload_video":
        return {
          title: "Media received: Movie_Clip_1080p.mkv",
          body: "What subtitle format do you want?",
          buttons: [
            [{ label: "Translated Tamil Sub (.srt)", action: () => setScreen("done_tamil") }],
            [{ label: "English Styled Sub (.ass)", action: () => setScreen("done_ass") }],
            [{ label: "Cancel", action: () => setScreen("start") }],
          ],
        };
      case "upload_srt":
        return {
          title: "Subtitle received: Episode_01.vtt",
          body: "WebVTT / SRT / ASS files can be translated to Tamil or formatted into SRM Styled English (.ass).",
          buttons: [
            [{ label: "Translate to Tamil (.srt)", action: () => setScreen("done_tamil") }],
            [{ label: "Convert to Styled English (.ass)", action: () => setScreen("done_ass") }],
            [{ label: "Cancel", action: () => setScreen("start") }],
          ],
        };
      case "done_tamil":
        return {
          title: "Movie_Clip_1080p_Tamil.srt",
          body: `Tamil Subtitles (EN → TA, embedded track) · 142 lines · 4.2s\nUTF-8 BOM encoded for VLC & MX Player${watermarkOn ? " · Includes non-overlapping @SRIRAM007 intro credit" : " · Intro credit disabled"}.`,
          buttons: [[{ label: "Back to Main Menu", action: () => setScreen("start") }]],
        };
      case "done_ass":
        return {
          title: "Movie_Clip_1080p.ass",
          body: "English Styled ASS · 142 lines · 6.8s\nDefault 23pt Bold #FFFFFF with 2px black outline & shadow, 38-char balanced lines.",
          buttons: [[{ label: "Back to Main Menu", action: () => setScreen("start") }]],
        };
    }
  };

  const card = renderBotCard();

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left: Interactive Telegram Bot Flow Simulator */}
        <section className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <h1 className="text-xl font-bold text-slate-900 dark:text-slate-50">
              Telegram Bot Interactive Preview
            </h1>
            <p className="text-sm text-slate-600 dark:text-slate-400 mt-1 mb-5 leading-relaxed">
              Test every command and inline menu flow implemented in <code className="font-mono text-xs">srm_bot/bot.py</code>. All menu buttons now edit in-place with double-click and FloodWait protection.
            </p>

            {/* Quick Command Bar */}
            <div className="flex flex-wrap gap-1.5 mb-4">
              {(
                [
                  { cmd: "/start", target: "start" },
                  { cmd: "/mode", target: "start", cycle: true },
                  { cmd: "/settings", target: "settings" },
                  { cmd: "/speed", target: "speed" },
                  { cmd: "/status", target: "status" },
                  { cmd: "/help", target: "help" },
                  { cmd: "/about", target: "about" },
                ] as Array<{ cmd: string; target: SimScreen; cycle?: boolean }>
              ).map((item) => (
                <button
                  key={item.cmd}
                  type="button"
                  onClick={() => {
                    if (item.cycle) cycleMode();
                    setScreen(item.target);
                  }}
                  className="px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 hover:bg-slate-100 dark:hover:bg-slate-800 text-xs font-mono text-slate-700 dark:text-slate-300 cursor-pointer"
                >
                  {item.cmd}
                </button>
              ))}
            </div>

            {/* Simulated Chat Window */}
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 p-4">
              <div className="max-w-md bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-4 shadow-xs">
                <p className="text-sm font-bold text-slate-900 dark:text-slate-50 mb-2">
                  {card.title}
                </p>
                <p className="text-xs text-slate-700 dark:text-slate-300 whitespace-pre-line leading-relaxed">
                  {card.body}
                </p>

                <div className="mt-4 space-y-1.5">
                  {card.buttons.map((row, rIdx) => (
                    <div
                      key={rIdx}
                      className="grid gap-1.5"
                      style={{ gridTemplateColumns: `repeat(${row.length}, minmax(0, 1fr))` }}
                    >
                      {row.map((btn) => (
                        <button
                          key={btn.label}
                          type="button"
                          onClick={btn.action}
                          className="px-3 py-2 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-blue-50 dark:hover:bg-blue-950/60 hover:text-blue-800 dark:hover:text-blue-300 text-xs font-semibold text-slate-800 dark:text-slate-200 transition-colors cursor-pointer"
                        >
                          {btn.label}
                        </button>
                      ))}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center gap-2">
            <span className="text-xs text-slate-500 dark:text-slate-400 mr-1">
              Simulate user upload:
            </span>
            <button
              type="button"
              onClick={() => setScreen("upload_video")}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
            >
              <Send className="w-3 h-3" />
              Send .mkv Video
            </button>
            <button
              type="button"
              onClick={() => setScreen("upload_srt")}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
            >
              <Send className="w-3 h-3" />
              Send .vtt Subtitle
            </button>
          </div>
        </section>

        {/* Right: Server Readiness & 24/7 Cloud Deployment Guide */}
        <section className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-col justify-between space-y-6">
          <div>
            <h2 className="text-lg font-bold text-slate-900 dark:text-slate-50">
              Runtime Readiness & Cloud Setup
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 mb-4">
              Live capabilities reported by this server and environment setup for 24/7 Docker hosting on Render, Koyeb, or Hugging Face Spaces.
            </p>

            <div className="border border-slate-200 dark:border-slate-800 rounded-lg divide-y divide-slate-100 dark:divide-slate-800 text-xs">
              <div className="px-3.5 py-2.5 flex items-center justify-between">
                <span className="text-slate-600 dark:text-slate-400">FFmpeg / FFprobe Media Engine</span>
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                  {health ? (health.ffmpeg_available ? "Installed" : "Not found") : "Checking..."}
                </span>
              </div>
              <div className="px-3.5 py-2.5 flex items-center justify-between">
                <span className="text-slate-600 dark:text-slate-400">Tamil Translation Engine</span>
                <span className="font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                  {(health?.translate_backend || "google").toUpperCase()} (Ready)
                </span>
              </div>
              <div className="px-3.5 py-2.5 flex items-center justify-between">
                <span className="text-slate-600 dark:text-slate-400">Cloud Speech ASR</span>
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                  {health?.asr_configured
                    ? `${health.asr_backend.toUpperCase()} (Key Configured)`
                    : `${(health?.asr_backend || "groq").toUpperCase()} (Needs GROQ_API_KEY)`}
                </span>
              </div>
              <div className="px-3.5 py-2.5 flex items-center justify-between">
                <span className="text-slate-600 dark:text-slate-400">Telegram Bot Credentials</span>
                <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                  {health?.bot_configured ? "Configured" : "Set API_ID, API_HASH, BOT_TOKEN"}
                </span>
              </div>
              <div className="px-3.5 py-2.5 flex items-center justify-between">
                <span className="text-slate-600 dark:text-slate-400">Max Web Upload Size</span>
                <span className="font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                  {health?.max_upload_mb || 200} MB
                </span>
              </div>
            </div>

            <div className="mt-5">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Environment Variables (.env)
                </span>
                <button
                  type="button"
                  onClick={() => void handleCopyEnv()}
                  className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 dark:text-blue-400 hover:underline cursor-pointer"
                >
                  {copiedEnv ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedEnv ? "Copied" : "Copy Template"}
                </button>
              </div>
              <pre className="p-3.5 rounded-lg bg-slate-950 text-slate-200 text-xs font-mono overflow-x-auto leading-relaxed">
                {ENV_TEMPLATE}
              </pre>
            </div>
          </div>

          <div className="pt-4 border-t border-slate-200 dark:border-slate-800 text-xs text-slate-600 dark:text-slate-400 space-y-1.5">
            <p className="font-semibold text-slate-900 dark:text-slate-100">
              Key Reliability Improvements Applied to srm_bot/
            </p>
            <p>
              Fixed empty-env crash on API_ID/PORT, preserved error messages in Telegram instead of auto-deleting them, added in-place menu navigation, WebVTT parsing, FloodWait & 429 retry backoff, non-clipping audio limiter, and non-overlapping watermarks.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
};
