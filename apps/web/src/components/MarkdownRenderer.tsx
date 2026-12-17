"use client";

import React, { useEffect, useId, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import {
  BookMarked,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  HelpCircle,
  LayoutGrid,
  Lightbulb,
  Maximize2,
  SquareStack,
  X,
} from "lucide-react";

import { GLOSSARY_BY_ALIAS, GLOSSARY_REGEX, type GlossaryEntry } from "@/lib/glossary";

function adaptMermaidForViewport(rawChart: string, isMobile: boolean): string {
  if (!isMobile) return rawChart;
  // Convert horizontal LR/RL flowcharts into vertical TD infographics on narrow mobile screens
  return rawChart
    .replace(/^(\s*flowchart\s+)(LR|RL)\b/m, "$1TD")
    .replace(/^(\s*graph\s+)(LR|RL)\b/m, "$1TD");
}

function MermaidBlock({ chart }: { chart: string }) {
  const uniqueId = useId().replace(/:/g, "");
  const [svg, setSvg] = useState<string>("");
  const [failed, setFailed] = useState(false);
  const [isMobile, setIsMobile] = useState(false);
  const [zoomOpen, setZoomOpen] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const check = () => setIsMobile(window.innerWidth < 768);
    check();
    window.addEventListener("resize", check);
    return () => window.removeEventListener("resize", check);
  }, []);

  const adaptedChart = useMemo(() => adaptMermaidForViewport(chart, isMobile), [chart, isMobile]);

  useEffect(() => {
    let active = true;
    setFailed(false);
    import("mermaid")
      .then(async (m) => {
        const mermaid = m.default;
        const isDark = document.documentElement.classList.contains("dark");
        mermaid.initialize({
          startOnLoad: false,
          theme: isDark ? "dark" : "neutral",
          securityLevel: "strict",
          fontFamily: "Pretendard Variable, Inter, sans-serif",
          themeVariables: {
            fontSize: isMobile ? "16px" : "14px",
            primaryColor: isDark ? "#064e3b" : "#ecfdf5",
            primaryTextColor: isDark ? "#ecfdf5" : "#064e3b",
            primaryBorderColor: "#10b981",
            lineColor: isDark ? "#34d399" : "#059669",
          },
          flowchart: {
            useMaxWidth: true,
            htmlLabels: true,
            curve: "basis",
            nodeSpacing: isMobile ? 28 : 36,
            rankSpacing: isMobile ? 38 : 44,
            padding: isMobile ? 16 : 12,
            wrappingWidth: isMobile ? 220 : 260,
          },
        });
        const renderId = `mmd_${uniqueId}_${isMobile ? "m" : "d"}`;
        const { svg: rendered } = await mermaid.render(renderId, adaptedChart);
        if (active) setSvg(rendered);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
    };
  }, [adaptedChart, isMobile, uniqueId]);

  if (failed) {
    return (
      <pre className="p-3 my-4 rounded-xl bg-zinc-900 border border-zinc-800 text-xs overflow-x-auto text-zinc-300">
        {chart}
      </pre>
    );
  }

  return (
    <>
      <div className="my-3 rounded-2xl bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 p-3.5 sm:p-4">
        <div className="flex items-center justify-between gap-2 mb-2">
          <span className="text-[11px] font-semibold text-zinc-500">
            {isMobile ? "모바일 세로 맞춤 도식" : "흐름도 다이어그램"}
          </span>
          <button
            type="button"
            onClick={() => setZoomOpen(true)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-700 hover:border-emerald-500 text-zinc-700 dark:text-zinc-200"
          >
            <Maximize2 className="w-3.5 h-3.5 text-emerald-500" /> 크게 보기
          </button>
        </div>
        <div
          className="w-full overflow-x-auto flex justify-center [&_svg]:max-w-full [&_svg]:h-auto [&_.nodeLabel]:!text-[15px] [&_.nodeLabel]:!leading-snug [&_.edgeLabel]:!text-[13px]"
          dangerouslySetInnerHTML={{
            __html: svg || '<div class="text-sm text-zinc-500 py-6">그림 다이어그램 그리는 중...</div>',
          }}
        />
      </div>

      {/* Fullscreen Zoom Modal for Detailed Inspection */}
      {zoomOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex flex-col p-3 sm:p-6"
          onClick={() => setZoomOpen(false)}
        >
          <div
            className="flex-1 rounded-2xl bg-white dark:bg-zinc-950 border border-zinc-700 flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="p-3.5 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-between">
              <span className="text-sm font-bold">🖼️ 그림 확대 보기 (좌우·상하 스크롤 가능)</span>
              <button
                type="button"
                onClick={() => setZoomOpen(false)}
                className="p-2 rounded-xl bg-zinc-100 dark:bg-zinc-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="flex-1 overflow-auto p-4 flex items-start justify-center">
              <div
                className="min-w-[320px] sm:min-w-[600px] [&_svg]:w-full [&_svg]:h-auto"
                dangerouslySetInnerHTML={{ __html: svg }}
              />
            </div>
          </div>
        </div>
      )}
    </>
  );
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);
  const handleCopy = () => {
    navigator.clipboard?.writeText(code).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="my-4 rounded-xl overflow-hidden border border-zinc-200 dark:border-zinc-800 bg-zinc-950 text-zinc-100">
      <div className="flex items-center justify-between px-3.5 py-2 bg-zinc-900 border-b border-zinc-800 text-xs text-zinc-400 font-mono">
        <span>{lang || "code"}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="flex items-center gap-1 text-zinc-300 hover:text-emerald-300 transition-colors"
        >
          {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
          {copied ? "복사됨" : "복사"}
        </button>
      </div>
      <pre className="p-3.5 overflow-x-auto text-[13px] leading-relaxed font-mono">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function highlightGlossaryInNode(
  node: React.ReactNode,
  onSelectTerm: (entry: GlossaryEntry) => void,
  keyPrefix = "g"
): React.ReactNode {
  if (typeof node === "string") {
    const parts = node.split(GLOSSARY_REGEX);
    if (parts.length <= 1) return node;
    return parts.map((part, idx) => {
      const entry = GLOSSARY_BY_ALIAS[part.toLowerCase()];
      if (!entry) return <React.Fragment key={`${keyPrefix}-${idx}`}>{part}</React.Fragment>;
      return (
        <button
          key={`${keyPrefix}-${idx}`}
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onSelectTerm(entry);
          }}
          title={`${entry.label}: 터치하여 쉬운 뜻 보기`}
          className="inline items-center mx-0.5 px-1.5 py-0.5 rounded-md bg-emerald-500/15 hover:bg-emerald-500/25 active:bg-emerald-500/30 text-emerald-700 dark:text-emerald-300 border-b-2 border-dotted border-emerald-500/80 font-semibold cursor-pointer transition-colors"
        >
          {part}
        </button>
      );
    });
  }
  if (Array.isArray(node)) {
    return node.map((child, idx) => (
      <React.Fragment key={`${keyPrefix}-a-${idx}`}>
        {highlightGlossaryInNode(child, onSelectTerm, `${keyPrefix}-${idx}`)}
      </React.Fragment>
    ));
  }
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    if (node.type === "code" || node.type === "pre" || node.type === "a") {
      return node;
    }
    if (node.props && node.props.children !== undefined) {
      return React.cloneElement(
        node,
        undefined,
        highlightGlossaryInNode(node.props.children, onSelectTerm, `${keyPrefix}-el`)
      );
    }
  }
  return node;
}

/**
 * Extracts table headers & body cells from ReactMarkdown's `table` children
 * so mobile screens render zero-scroll vertical comparison cards while desktop keeps clean tables.
 */
function extractTableData(children: React.ReactNode): {
  headers: React.ReactNode[];
  rows: React.ReactNode[][];
} | null {
  const headers: React.ReactNode[] = [];
  const rows: React.ReactNode[][] = [];

  React.Children.forEach(children, (section, sectionIdx) => {
    if (!React.isValidElement<{ children?: React.ReactNode }>(section)) return;
    const tag = typeof section.type === "string" ? section.type : "";
    if (tag === "thead" || (tag === "" && sectionIdx === 0)) {
      React.Children.forEach(section.props.children, (tr) => {
        if (!React.isValidElement<{ children?: React.ReactNode }>(tr)) return;
        React.Children.forEach(tr.props.children, (th) => {
          if (React.isValidElement<{ children?: React.ReactNode }>(th)) {
            headers.push(th.props.children);
          }
        });
      });
    } else if (tag === "tbody" || (tag === "" && sectionIdx === 1)) {
      React.Children.forEach(section.props.children, (tr) => {
        if (!React.isValidElement<{ children?: React.ReactNode }>(tr)) return;
        const rowCells: React.ReactNode[] = [];
        React.Children.forEach(tr.props.children, (td) => {
          if (React.isValidElement<{ children?: React.ReactNode }>(td)) {
            rowCells.push(td.props.children);
          }
        });
        if (rowCells.length > 0) rows.push(rowCells);
      });
    }
  });

  if (headers.length < 2 || rows.length === 0) return null;
  return { headers, rows };
}

function ResponsiveComparisonTable({
  children,
  enableGlossary,
  onSelectTerm,
}: {
  children: React.ReactNode;
  enableGlossary: boolean;
  onSelectTerm: (entry: GlossaryEntry) => void;
}) {
  const parsed = extractTableData(children);

  if (!parsed) {
    return (
      <div className="my-4 overflow-x-auto">
        <table className="w-full border-collapse text-sm">{children}</table>
      </div>
    );
  }

  return (
    <div className="my-3">
      {/* Mobile (<768px): Zero-Horizontal-Scroll Stacked Comparison Cards */}
      <div className="md:hidden space-y-3">
        {parsed.rows.map((cells, rIdx) => {
          const titleCell = cells[0];
          const detailCells = cells.slice(1);
          return (
            <div
              key={rIdx}
              className="rounded-2xl bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 overflow-hidden shadow-sm"
            >
              {/* Row Topic Title */}
              <div className="px-4 py-2.5 bg-zinc-100/90 dark:bg-zinc-900 border-b border-zinc-200 dark:border-zinc-800 text-[15px] font-bold text-zinc-900 dark:text-zinc-50 leading-snug">
                {enableGlossary ? highlightGlossaryInNode(titleCell, onSelectTerm, `mt-${rIdx}`) : titleCell}
              </div>
              {/* Stacked Column Comparisons */}
              <div className="divide-y divide-zinc-200/70 dark:divide-zinc-800/80">
                {detailCells.map((cell, cIdx) => {
                  const colHeader = parsed.headers[cIdx + 1];
                  const isHighlightCol = cIdx === detailCells.length - 1;
                  return (
                    <div
                      key={cIdx}
                      className={`px-4 py-3 space-y-1 ${
                        isHighlightCol ? "bg-emerald-500/[0.06]" : ""
                      }`}
                    >
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`text-xs font-bold px-2 py-0.5 rounded-md ${
                            isHighlightCol
                              ? "bg-emerald-500/20 text-emerald-700 dark:text-emerald-300"
                              : "bg-zinc-200/80 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-300"
                          }`}
                        >
                          {colHeader}
                        </span>
                      </div>
                      <div className="text-[15px] leading-relaxed text-zinc-800 dark:text-zinc-200">
                        {enableGlossary
                          ? highlightGlossaryInNode(cell, onSelectTerm, `mc-${rIdx}-${cIdx}`)
                          : cell}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>

      {/* Desktop (>=768px): Clean Full Table */}
      <div className="hidden md:block overflow-x-auto rounded-xl border border-zinc-200 dark:border-zinc-800">
        <table className="w-full border-collapse text-sm !my-0 !block md:!table">{children}</table>
      </div>
    </div>
  );
}

interface ParsedSection {
  heading: string;
  body: string;
  cardTone: string;
}

function splitVisualCardSections(markdown: string): ParsedSection[] | null {
  if (!markdown.includes("## 🎯") && !markdown.includes("## 💡")) {
    return null;
  }
  const rawParts = markdown.split(/\n(?=##\s+)/);
  const sections: ParsedSection[] = [];
  for (const part of rawParts) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const lines = trimmed.split("\n");
    const firstLine = lines[0] || "";
    if (!firstLine.startsWith("## ")) {
      sections.push({
        heading: "",
        body: trimmed,
        cardTone: "bg-zinc-50 dark:bg-zinc-950/70 border-zinc-200 dark:border-zinc-800",
      });
      continue;
    }
    const heading = firstLine.replace(/^##\s+/, "").trim();
    const body = lines.slice(1).join("\n").trim();
    let cardTone = "bg-zinc-50 dark:bg-zinc-950/70 border-zinc-200 dark:border-zinc-800";
    if (heading.includes("🎯")) {
      cardTone = "bg-emerald-500/10 border-emerald-500/35";
    } else if (heading.includes("💡")) {
      cardTone = "bg-sky-500/10 border-sky-500/30";
    } else if (heading.includes("🖼️")) {
      cardTone = "bg-indigo-500/10 border-indigo-500/30";
    } else if (heading.includes("⚡")) {
      cardTone = "bg-violet-500/10 border-violet-500/30";
    } else if (heading.includes("🆚")) {
      cardTone = "bg-zinc-100/90 dark:bg-zinc-900/90 border-zinc-300 dark:border-zinc-700";
    } else if (heading.includes("📖")) {
      cardTone = "bg-amber-500/10 border-amber-500/30";
    }
    sections.push({ heading, body, cardTone });
  }
  return sections.length >= 2 ? sections : null;
}

export default function MarkdownRenderer({
  content,
  enableGlossary = true,
  visualCards = false,
}: {
  content: string;
  enableGlossary?: boolean;
  visualCards?: boolean;
}) {
  const [activeTerm, setActiveTerm] = useState<GlossaryEntry | null>(null);
  const [stepMode, setStepMode] = useState(false);
  const [cardIndex, setCardIndex] = useState(0);

  const cardSections = useMemo(
    () => (visualCards ? splitVisualCardSections(content) : null),
    [content, visualCards]
  );

  useEffect(() => {
    if (visualCards && typeof window !== "undefined") {
      setStepMode(window.innerWidth < 768);
      setCardIndex(0);
    }
  }, [content, visualCards]);

  const renderMarkdownBlock = (md: string) => (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex]}
      components={{
        p({ children }) {
          return <p>{enableGlossary ? highlightGlossaryInNode(children, setActiveTerm, "p") : children}</p>;
        },
        li({ children }) {
          return <li>{enableGlossary ? highlightGlossaryInNode(children, setActiveTerm, "li") : children}</li>;
        },
        table({ children }) {
          return (
            <ResponsiveComparisonTable enableGlossary={enableGlossary} onSelectTerm={setActiveTerm}>
              {children}
            </ResponsiveComparisonTable>
          );
        },
        td({ children }) {
          return <td>{enableGlossary ? highlightGlossaryInNode(children, setActiveTerm, "td") : children}</td>;
        },
        blockquote({ children }) {
          return (
            <blockquote className="not-italic border-l-4 border-emerald-500 pl-4 py-2 my-2 font-medium text-zinc-900 dark:text-zinc-50">
              {enableGlossary ? highlightGlossaryInNode(children, setActiveTerm, "bq") : children}
            </blockquote>
          );
        },
        code({ className, children, ...props }) {
          const match = /language-(\w+)/.exec(className || "");
          const raw = String(children).replace(/\n$/, "");
          if (match?.[1] === "mermaid") {
            return <MermaidBlock chart={raw} />;
          }
          if (match || raw.includes("\n")) {
            return <CodeBlock lang={match?.[1] || "text"} code={raw} />;
          }
          return (
            <code className={className} {...props}>
              {children}
            </code>
          );
        },
        a({ href, children }) {
          return (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="text-emerald-600 dark:text-emerald-400 underline underline-offset-2 hover:text-emerald-300"
            >
              {children}
            </a>
          );
        },
      }}
    >
      {md}
    </ReactMarkdown>
  );

  const safeIndex = cardSections ? Math.min(cardIndex, cardSections.length - 1) : 0;

  return (
    <div className="relative">
      {enableGlossary && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-500 dark:text-zinc-400">
          <div className="flex items-center gap-1.5">
            <HelpCircle className="w-4 h-4 text-emerald-500 shrink-0" />
            <span>
              <strong className="text-emerald-600 dark:text-emerald-300">초록 점선 단어</strong>를 터치하면 쉬운 뜻이 뜹니다
            </span>
          </div>

          {cardSections && (
            <div className="inline-flex rounded-xl bg-zinc-100 dark:bg-zinc-900 p-0.5 border border-zinc-200 dark:border-zinc-800">
              <button
                type="button"
                onClick={() => setStepMode(true)}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                  stepMode
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-zinc-600 dark:text-zinc-400"
                }`}
              >
                <SquareStack className="w-3.5 h-3.5" /> 한 카드씩
              </button>
              <button
                type="button"
                onClick={() => setStepMode(false)}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                  !stepMode
                    ? "bg-emerald-500 text-zinc-950"
                    : "text-zinc-600 dark:text-zinc-400"
                }`}
              >
                <LayoutGrid className="w-3.5 h-3.5" /> 전체 보기
              </button>
            </div>
          )}
        </div>
      )}

      {cardSections ? (
        stepMode ? (
          <div className="space-y-4">
            {/* Step Progress Dots */}
            <div className="flex items-center gap-1.5">
              {cardSections.map((sec, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setCardIndex(idx)}
                  aria-label={`${idx + 1}번 카드: ${sec.heading}`}
                  className={`h-2 flex-1 rounded-full transition-all ${
                    idx === safeIndex
                      ? "bg-emerald-500"
                      : idx < safeIndex
                      ? "bg-emerald-500/40"
                      : "bg-zinc-200 dark:bg-zinc-800"
                  }`}
                />
              ))}
            </div>

            {/* Active Single Focused Card */}
            <div className={`p-4 sm:p-6 rounded-2xl border min-h-[240px] flex flex-col justify-between ${cardSections[safeIndex].cardTone}`}>
              <div>
                <div className="flex items-center justify-between gap-2 mb-3">
                  <h3 className="text-base sm:text-lg font-bold tracking-tight text-zinc-900 dark:text-zinc-50">
                    {cardSections[safeIndex].heading}
                  </h3>
                  <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-black/10 dark:bg-white/10 shrink-0">
                    {safeIndex + 1} / {cardSections.length}
                  </span>
                </div>
                <div className="atlas-prose max-w-none">
                  {renderMarkdownBlock(cardSections[safeIndex].body)}
                </div>
              </div>
            </div>

            {/* Large Thumb-Friendly Prev / Next Bar */}
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                disabled={safeIndex === 0}
                onClick={() => setCardIndex((i) => Math.max(0, i - 1))}
                className="min-h-[48px] inline-flex items-center justify-center gap-1.5 rounded-2xl text-sm font-bold bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 disabled:opacity-35 active:scale-[0.98] transition"
              >
                <ChevronLeft className="w-4 h-4" /> 이전 카드
              </button>
              <button
                type="button"
                disabled={safeIndex === cardSections.length - 1}
                onClick={() => setCardIndex((i) => Math.min(cardSections.length - 1, i + 1))}
                className="min-h-[48px] inline-flex items-center justify-center gap-1.5 rounded-2xl text-sm font-bold bg-emerald-500 text-zinc-950 hover:bg-emerald-400 disabled:opacity-35 active:scale-[0.98] transition"
              >
                {safeIndex === cardSections.length - 1 ? "이 단원 완료 ✓" : "다음 카드"}
                {safeIndex < cardSections.length - 1 && <ChevronRight className="w-4 h-4" />}
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {cardSections.map((sec, idx) => (
              <div key={idx} className={`p-4 sm:p-5 rounded-2xl border ${sec.cardTone}`}>
                {sec.heading && (
                  <h3 className="text-base sm:text-lg font-bold mb-2.5 tracking-tight text-zinc-900 dark:text-zinc-50">
                    {sec.heading}
                  </h3>
                )}
                <div className="atlas-prose max-w-none">{renderMarkdownBlock(sec.body)}</div>
              </div>
            ))}
          </div>
        )
      ) : (
        <div className="atlas-prose max-w-none">{renderMarkdownBlock(content)}</div>
      )}

      {/* Mobile Bottom-Sheet Friendly Plain-Korean Term Explanation Card */}
      {activeTerm && (
        <div
          className="fixed bottom-20 lg:bottom-6 left-3 right-3 sm:left-auto sm:right-6 sm:w-[420px] z-50 p-5 rounded-2xl bg-white dark:bg-zinc-900 border-2 border-emerald-500 shadow-2xl space-y-3"
          role="dialog"
          aria-label={activeTerm.label}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2">
              <BookMarked className="w-5 h-5 text-emerald-500 shrink-0" />
              <span className="text-sm font-bold text-emerald-700 dark:text-emerald-300">
                {activeTerm.label}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setActiveTerm(null)}
              aria-label="닫기"
              className="p-2 -mr-1 -mt-1 rounded-xl hover:bg-zinc-200 dark:hover:bg-zinc-800 text-zinc-500"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
          <p className="text-[15px] leading-relaxed text-zinc-800 dark:text-zinc-100 font-medium">
            {activeTerm.shortKo}
          </p>
          <div className="p-3 rounded-xl bg-sky-500/10 border border-sky-500/25 text-sm leading-relaxed text-sky-900 dark:text-sky-200 flex items-start gap-2">
            <Lightbulb className="w-4 h-4 text-sky-500 shrink-0 mt-1" />
            <span>
              <strong>쉬운 비유:</strong> {activeTerm.analogyKo}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
