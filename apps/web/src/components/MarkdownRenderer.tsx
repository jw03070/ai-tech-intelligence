"use client";

import React, { useEffect, useId, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { BookMarked, Check, Copy, HelpCircle, Lightbulb, X } from "lucide-react";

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
      <pre className="p-3 my-4 rounded-lg bg-zinc-900 border border-zinc-800 text-xs overflow-x-auto text-zinc-300">
        {chart}
      </pre>
    );
  }
  return (
    <div
      className="my-3 p-4 rounded-xl bg-white/90 dark:bg-zinc-950/90 border border-zinc-200 dark:border-zinc-800 overflow-x-auto flex justify-center"
      dangerouslySetInnerHTML={{ __html: svg || '<div class="text-xs text-zinc-500">그림 다이어그램 그리는 중...</div>' }}
    />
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
      <div className="flex items-center justify-between px-3.5 py-1.5 bg-zinc-900 border-b border-zinc-800 text-[11px] text-zinc-400 font-mono">
        <span>{lang || "code"}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="flex items-center gap-1 text-zinc-400 hover:text-emerald-300 transition-colors"
        >
          {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
          {copied ? "복사됨" : "복사"}
        </button>
      </div>
      <pre className="p-3.5 overflow-x-auto text-[12.5px] leading-relaxed font-mono">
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
          title={`${entry.label}: 클릭하여 쉬운 뜻 보기`}
          className="inline items-center mx-0.5 px-1 py-0 rounded bg-emerald-500/10 hover:bg-emerald-500/25 text-emerald-700 dark:text-emerald-300 border-b border-dotted border-emerald-500/70 font-medium cursor-pointer transition-colors"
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
    // Do not rewrite code, pre, or anchor tags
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
        cardTone: "bg-zinc-50 dark:bg-zinc-950/60 border-zinc-200 dark:border-zinc-800",
      });
      continue;
    }
    const heading = firstLine.replace(/^##\s+/, "").trim();
    const body = lines.slice(1).join("\n").trim();
    let cardTone = "bg-zinc-50 dark:bg-zinc-950/60 border-zinc-200 dark:border-zinc-800";
    if (heading.includes("🎯")) {
      cardTone = "bg-emerald-500/10 border-emerald-500/35";
    } else if (heading.includes("💡")) {
      cardTone = "bg-sky-500/10 border-sky-500/30";
    } else if (heading.includes("🖼️")) {
      cardTone = "bg-indigo-500/10 border-indigo-500/30";
    } else if (heading.includes("⚡")) {
      cardTone = "bg-violet-500/10 border-violet-500/30";
    } else if (heading.includes("🆚")) {
      cardTone = "bg-zinc-100/80 dark:bg-zinc-900/90 border-zinc-300 dark:border-zinc-700";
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

  const cardSections = useMemo(
    () => (visualCards ? splitVisualCardSections(content) : null),
    [content, visualCards]
  );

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
            <blockquote className="not-italic border-l-4 border-emerald-500 pl-3.5 py-1 my-2 text-sm font-medium text-zinc-800 dark:text-zinc-100">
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

  return (
    <div className="relative">
      {enableGlossary && (
        <div className="mb-3 flex items-center gap-1.5 text-[11px] text-zinc-500 dark:text-zinc-400">
          <HelpCircle className="w-3.5 h-3.5 text-emerald-500 shrink-0" />
          <span>
            초록색 점선으로 표시된 어려운 용어를{" "}
            <strong className="text-emerald-600 dark:text-emerald-300">터치/클릭</strong>하면 쉬운 뜻과 비유가 바로 뜹니다.
          </span>
        </div>
      )}

      {cardSections ? (
        <div className="space-y-3.5">
          {cardSections.map((sec, idx) => (
            <div key={idx} className={`p-4 rounded-2xl border ${sec.cardTone}`}>
              {sec.heading && (
                <h3 className="text-sm font-bold mb-2 tracking-tight text-zinc-900 dark:text-zinc-100">
                  {sec.heading}
                </h3>
              )}
              <div className="atlas-prose max-w-none text-[13.5px] leading-relaxed">
                {renderMarkdownBlock(sec.body)}
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="atlas-prose max-w-none">{renderMarkdownBlock(content)}</div>
      )}

      {/* Floating Mobile & Desktop Friendly Plain-Korean Term Explanation Card */}
      {activeTerm && (
        <div
          className="fixed bottom-20 lg:bottom-6 left-4 right-4 sm:left-auto sm:right-6 sm:w-[400px] z-50 p-4 rounded-2xl bg-white dark:bg-zinc-900 border-2 border-emerald-500 shadow-2xl space-y-2.5 animate-in fade-in slide-in-from-bottom-2"
          role="dialog"
          aria-label={activeTerm.label}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <BookMarked className="w-4 h-4 text-emerald-500 shrink-0" />
              <span className="text-xs font-bold text-emerald-700 dark:text-emerald-300">
                쉬운 용어 풀이 · {activeTerm.label}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setActiveTerm(null)}
              aria-label="닫기"
              className="p-1 rounded-lg hover:bg-zinc-200 dark:hover:bg-zinc-800 text-zinc-500"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <p className="text-xs leading-relaxed text-zinc-800 dark:text-zinc-100 font-medium">
            {activeTerm.shortKo}
          </p>
          <div className="p-2.5 rounded-xl bg-sky-500/10 border border-sky-500/25 text-xs text-sky-900 dark:text-sky-200 flex items-start gap-2">
            <Lightbulb className="w-4 h-4 text-sky-500 shrink-0 mt-0.5" />
            <span>
              <strong>쉬운 비유:</strong> {activeTerm.analogyKo}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
