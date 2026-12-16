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
  SquareStack,
  X,
} from "lucide-react";

import { GLOSSARY_BY_ALIAS, GLOSSARY_REGEX, type GlossaryEntry } from "@/lib/glossary";

function MermaidBlock({ chart }: { chart: string }) {
  const uniqueId = useId().replace(/:/g, "");
  const [svg, setSvg] = useState<string>("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    import("mermaid")
      .then(async (m) => {
        const mermaid = m.default;
        const isDark = document.documentElement.classList.contains("dark");
        mermaid.initialize({
          startOnLoad: false,
          theme: isDark ? "dark" : "neutral",
          securityLevel: "strict",
          fontFamily: "Pretendard Variable, Inter, sans-serif",
          flowchart: {
            useMaxWidth: true,
            htmlLabels: true,
            curve: "basis",
          },
        });
        const { svg: rendered } = await mermaid.render(`mmd_${uniqueId}`, chart);
        if (active) setSvg(rendered);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
    };
  }, [chart, uniqueId]);

  if (failed) {
    return (
      <pre className="p-3 my-4 rounded-xl bg-zinc-900 border border-zinc-800 text-xs overflow-x-auto text-zinc-300">
        {chart}
      </pre>
    );
  }
  return (
    <div className="my-3 rounded-2xl bg-white/95 dark:bg-zinc-950/95 border border-zinc-200 dark:border-zinc-800 p-3 sm:p-4 overflow-x-auto">
      <div
        className="flex justify-center min-w-[260px]"
        dangerouslySetInnerHTML={{
          __html: svg || '<div class="text-sm text-zinc-500 py-4">그림 다이어그램 그리는 중...</div>',
        }}
      />
      <div className="text-[11px] text-zinc-400 text-center mt-2 sm:hidden">
        ← 그림이 넓으면 좌우로 밀어 보세요 →
      </div>
    </div>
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

  // Default to comfortable 1-card-at-a-time focus mode on narrow mobile screens (<768px)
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

            {/* Active Single Focused Card (ideal 1-screen mobile reading density!) */}
            <div className={`p-5 sm:p-6 rounded-2xl border min-h-[240px] flex flex-col justify-between ${cardSections[safeIndex].cardTone}`}>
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
              <div key={idx} className={`p-5 rounded-2xl border ${sec.cardTone}`}>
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
