import React, { useEffect, useState } from "react";

interface SplitResult {
  line1: string;
  line2: string;
  tier: number;
  charCount: number;
}

const TIER_LABELS: Record<number, string> = {
  0: "Fits on a single line (no split required)",
  1: "Tier 1 · Split after sentence-ending punctuation (. ! ?)",
  2: "Tier 2 · Split after clause punctuation (, ;)",
  3: "Tier 3 · Split cleanly before conjunction or preposition",
  4: "Tier 4 · Avoided dangling weak word at end of line 1",
  5: "Tier 5 · Balanced character length across both lines",
};

const PRESET_SENTENCES = [
  "We waited all night at the harbor, because the ferry only leaves at dawn.",
  "Stop right there! Don't move another inch until the signal turns green.",
  "This subtitle formatter ensures every mobile viewer can read comfortably without clutter.",
];

export const RulesView: React.FC = () => {
  const [sampleText, setSampleText] = useState(PRESET_SENTENCES[0]);
  const [cpl, setCpl] = useState(38);
  const [result, setResult] = useState<SplitResult>({
    line1: "We waited all night at the harbor,",
    line2: "because the ferry only leaves at dawn.",
    tier: 2,
    charCount: 73,
  });

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/split-preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: sampleText, maxCharsPerLine: cpl }),
      signal: controller.signal,
    })
      .then((r) => r.json())
      .then((data: SplitResult) => setResult(data))
      .catch(() => {});
    return () => controller.abort();
  }, [sampleText, cpl]);

  return (
    <div className="space-y-6">
      {/* Live 5-Tier Linguistic Line Splitter Playground */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
        <div className="mb-5">
          <h1 className="text-xl font-bold text-slate-900 dark:text-slate-50">
            SRM 5-Tier Linguistic Line Splitter
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Type any dialogue sentence below to preview how SRM balances 2-line mobile subtitles from <code className="font-mono text-xs">SRM_AUTOSUB_BOT</code> & <code className="font-mono text-xs">SRM_TAMIL_SUB</code>.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-6 space-y-4">
            <div>
              <label
                htmlFor="splitInput"
                className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1.5"
              >
                Dialogue line to test
              </label>
              <textarea
                id="splitInput"
                rows={3}
                value={sampleText}
                onChange={(e) => setSampleText(e.target.value)}
                className="w-full px-3 py-2 text-sm rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-400 mb-1.5">
                <label htmlFor="cplSlider">Max characters per line</label>
                <span className="font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                  {cpl} chars
                </span>
              </div>
              <input
                id="cplSlider"
                type="range"
                min={24}
                max={54}
                value={cpl}
                onChange={(e) => setCpl(Number(e.target.value))}
                className="w-full accent-blue-700 cursor-pointer"
              />
            </div>

            <div className="flex flex-wrap gap-2">
              {PRESET_SENTENCES.map((s, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setSampleText(s)}
                  className="px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-700 text-xs text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer"
                >
                  Example {i + 1}
                </button>
              ))}
            </div>
          </div>

          <div className="lg:col-span-6 space-y-3">
            <div className="rounded-lg bg-slate-950 border border-slate-800 px-6 py-10 flex flex-col items-center justify-center min-h-[170px]">
              <p className="text-white text-lg font-bold text-center ass-outline-text leading-snug">
                {result.line1 || "Enter text to preview split"}
              </p>
              {result.line2 && (
                <p className="text-white text-lg font-bold text-center ass-outline-text leading-snug mt-0.5">
                  {result.line2}
                </p>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-400">
              <span className="font-medium text-slate-900 dark:text-slate-200">
                {TIER_LABELS[result.tier] || TIER_LABELS[5]}
              </span>
              <span className="font-mono tabular-nums">
                L1: {result.line1.length}ch · L2: {result.line2.length}ch
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Unified Engineering Rules Table */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
        <h2 className="text-base font-bold text-slate-900 dark:text-slate-50 mb-4">
          Unified Timing & Formatting Specification
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-xs font-semibold text-slate-500 dark:text-slate-400">
                <th className="py-2.5 pr-4">Parameter</th>
                <th className="py-2.5 px-4">Default Value</th>
                <th className="py-2.5 pl-4">Purpose</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 text-xs">
              {[
                ["MAX_CHARS_PER_LINE", "38 characters", "Mobile-first readability with automatic hyphenation for oversized words"],
                ["MAX_CPS & Extension", "20.0 CPS (+1.5s max)", "Extends fast dialogue cues up to 1.5s when space exists before next cue"],
                ["Duration Bounds", "1.0s min · 7.0s max", "Prevents flicker cues and overly stale lines on screen"],
                ["FRAME_GAP", "80 ms (0.08s)", "Guarantees zero overlapping timestamps between consecutive cues"],
                ["Timestamp Precision", "Centiseconds (.ass) / ms (.srt)", "Uses round() math to eliminate floating-point drift on 2+ hour movies"],
                ["Audio Enhancement", "16kHz Mono + Vol 2.0 + Limiter", "Boosts quiet dialogue like SRM_AUTOSUB_BOT while preventing harsh clipping"],
                ["SRT Encoding & Credit", "UTF-8 BOM + Smart Credit", "Ensures crisp Tamil glyphs in VLC/MX Player; skips credit if intro dialogue starts early"],
              ].map(([param, val, desc]) => (
                <tr key={param}>
                  <td className="py-3 pr-4 font-mono font-semibold text-slate-900 dark:text-slate-100 whitespace-nowrap">
                    {param}
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-blue-700 dark:text-blue-400 whitespace-nowrap">
                    {val}
                  </td>
                  <td className="py-3 pl-4 text-slate-600 dark:text-slate-400 leading-relaxed">
                    {desc}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
