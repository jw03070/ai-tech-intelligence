"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Award,
  Bookmark,
  BookMarked,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  ClipboardCheck,
  Code2,
  Cpu,
  Database,
  ExternalLink,
  FileDiff,
  Filter,
  GitBranch,
  HardDrive,
  Home,
  Layers,
  Lightbulb,
  Menu,
  Mic,
  MicOff,
  Moon,
  Play,
  PlusCircle,
  Radar,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  Server,
  ShieldCheck,
  Sigma,
  Sparkles,
  Sun,
  Terminal,
  Trash2,
  Type,
  Users,
  Volume2,
  X,
  Youtube,
  Zap,
} from "lucide-react";

import AddToHomeScreenButton from "@/components/AddToHomeScreenButton";
import CommuteAudioBar, { type AudioTrackItem } from "@/components/CommuteAudioBar";
import MarkdownRenderer from "@/components/MarkdownRenderer";
import { AI_GLOSSARY } from "@/lib/glossary";
import {
  enqueueOfflineEvent,
  flushOfflineOutboxToServer,
  hashOfflineChoice,
  listOfflineOutbox,
  loadCommutePackOffline,
  registerAtlasServiceWorker,
  saveCommutePackOffline,
} from "@/lib/offlineDb";
import type {
  ClassBDraft,
  CommutePack,
  RadarItem,
  StudyDocumentPayload,
  TopicSummary,
} from "@/lib/types";

type TabId = "home" | "radar" | "study" | "review" | "insights" | "portfolio";

const EVIDENCE_BADGE_STYLES: Record<string, { label: string; cls: string }> = {
  verified_fact: {
    label: "Verified Fact",
    cls: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30",
  },
  author_claim: {
    label: "Author Claim / Preprint",
    cls: "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30",
  },
  community_report: {
    label: "Community Report",
    cls: "bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border-indigo-500/30",
  },
  ai_interpretation: {
    label: "AI Interpretation",
    cls: "bg-purple-500/15 text-purple-700 dark:text-purple-300 border-purple-500/30",
  },
  verification_failed: {
    label: "Disputed / Failed",
    cls: "bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/30",
  },
};

const MASTERY_BADGE_STYLES: Record<string, string> = {
  unstarted: "bg-zinc-500/15 text-zinc-600 dark:text-zinc-400 border-zinc-500/30",
  studying: "bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/30",
  concept_understood: "bg-teal-500/15 text-teal-700 dark:text-teal-300 border-teal-500/30",
  principle_explainable: "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30",
  applicable: "bg-blue-500/15 text-blue-700 dark:text-blue-300 border-blue-500/30",
  research_ready: "bg-violet-500/15 text-violet-700 dark:text-violet-300 border-violet-500/30",
  review_needed: "bg-amber-500/20 text-amber-700 dark:text-amber-300 border-amber-500/40",
};

function EvidenceBadge({ badge }: { badge: string }) {
  const cfg = EVIDENCE_BADGE_STYLES[badge] || EVIDENCE_BADGE_STYLES.author_claim;
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border ${cfg.cls}`}>
      {cfg.label}
    </span>
  );
}

interface DashboardData {
  counts: {
    radar_items: number;
    study_documents: number;
    questions: number;
    pending_class_b_drafts: number;
  };
  mastery_distribution: Record<string, number>;
  llm_budget: {
    hard_cost_cap_usd: number;
    used_5h: number;
    limit_5h: number;
    used_24h: number;
    limit_24h: number;
    workspace_queue_pending: number;
    provider_status?: {
      gemini_cli_installed: boolean;
      codex_cli_installed: boolean;
      gemini_free_api_configured: boolean;
      has_live_provider: boolean;
      primary_active_provider: string;
      hard_cost_cap_usd: number;
    };
  };
  latest_briefing: {
    id: number;
    slug: string;
    title: string;
    audio_url: string;
    spoken_preview: string;
  };
  top_radar: RadarItem[];
  due_reviews: Array<{
    id: number;
    trigger_reason: string;
    due_at: string;
    topic_slug: string;
    topic_name_ko: string;
  }>;
}

interface QuizSessionState {
  assessment_id: number;
  topic_slug: string;
  topic_name_ko: string;
  target_level: number;
  mode: string;
  questions: Array<{
    id: number;
    level: number;
    question_type: string;
    prompt_ko: string;
    options: string[];
  }>;
}

interface GradedResult {
  assessment_id: number;
  total_score: number;
  passed: boolean;
  attempts: Array<{
    attempt_id: number;
    question_id: number;
    score: number;
    confidence: number;
    checkpoints: Array<{ id: string; concept: string; weight: number; passed: boolean }>;
    misconceptions: string[];
    feedback_ko: string;
    correct_answer: string;
  }>;
  skill_state: {
    current_state: string;
    current_state_ko: string;
    peak_state: string;
    next_review_in_days: number;
    weak_prerequisite_slugs: string[];
  };
}

interface CodingChallengeItem {
  slug: string;
  topic_slug: string;
  title_ko: string;
  difficulty_level: number;
  description_ko: string;
  starter_code: string;
}

interface CodingRunResult {
  challenge_slug: string;
  topic_slug: string;
  passed: boolean;
  passed_count: number;
  total_tests: number;
  elapsed_ms: number;
  security_check: { allowed: boolean; reason: string };
  test_results: Array<{ name: string; passed: boolean; detail: string }>;
  error?: string | null;
  mastery_update?: { current_state?: string; current_state_ko?: string } | null;
}

interface TopicGraphPayload {
  mermaid: string;
  summary: {
    total_topics: number;
    wave1_topics: number;
    wave2_topics: number;
    topics_with_docs: number;
    total_relations: number;
  };
}

interface FrontierModelItem {
  slug: string;
  model_name: string;
  lab: string;
  release_window: string;
  weights_type: string;
  params_summary: string;
  context_length: string;
  evidence_label: string;
  report_url: string;
  secondary_url: string;
  architecture_highlights_ko: string;
  post_training_ko: string;
  key_takeaway_ko: string;
  techniques: Array<{
    label: string;
    topic_slug: string;
    module_code: string;
    topic_name_ko: string;
    mastery_state: string;
  }>;
}

interface TrackedAuthorItem {
  id: number;
  name: string;
  affiliation: string;
  openalex_author_id: string;
  orcid: string;
  works_count: number;
  cited_by_count: number;
  focus_tags: string[];
  notes_ko: string;
  last_synced_at?: string | null;
}

interface AuthorCandidate {
  openalex_author_id: string;
  name: string;
  affiliation: string;
  orcid: string;
  works_count: number;
  cited_by_count: number;
  focus_tags: string[];
}

interface DeskQueueItem {
  id: number;
  topic_slug: string;
  topic_name_ko: string;
  module_code: string;
  level: number;
  note_ko: string;
  created_at: string;
}

interface GithubTrendItem {
  rank: number;
  full_name: string;
  html_url: string;
  stars: number;
  language: string;
  description: string;
}

const LEVEL_LABELS_KO: Record<number, string> = {
  1: "Lv.1 그림",
  2: "Lv.2 개념",
  3: "Lv.3 심화",
  4: "Lv.4 실전",
  5: "Lv.5 연구",
};

const HOME_SECTORS = [
  {
    id: "LLM_Basic",
    icon: Zap,
    title: "LLM Basic",
    sub: "역전파 · 토크나이저 · 기초",
    codes: ["LLM_Basic"],
    color: "#F472B6",
    pillBg: "bg-[#FCE7F3] text-[#DB2777] dark:bg-pink-500/20 dark:text-pink-300",
  },
  {
    id: "Foundations",
    icon: Sigma,
    title: "LLM 수학·기초",
    sub: "SVD · KL · Muon · RL",
    codes: ["Foundations"],
    color: "#60A5FA",
    pillBg: "bg-[#E0F2FE] text-[#0284C7] dark:bg-sky-500/20 dark:text-sky-300",
  },
  {
    id: "LLM_Core",
    icon: Cpu,
    title: "LLM Core",
    sub: "MLA · GRPO · LoRA",
    codes: ["LLM_Core"],
    color: "#7C6BF0",
    pillBg: "bg-[#EDE9FE] text-[#6355E8] dark:bg-emerald-500/20 dark:text-emerald-300",
  },
  {
    id: "LLM_Applications",
    icon: Layers,
    title: "LLM Apps",
    sub: "RAG · 에이전트 · MCP",
    codes: ["LLM_Applications"],
    color: "#34D399",
    pillBg: "bg-[#D1FAE5] text-[#059669] dark:bg-teal-500/20 dark:text-teal-300",
  },
  {
    id: "AI_Systems",
    icon: Server,
    title: "AI Systems",
    sub: "Flash · vLLM · 분산학습",
    codes: ["AI_Systems"],
    color: "#FBBF24",
    pillBg: "bg-[#FEF3C7] text-[#D97706] dark:bg-amber-500/20 dark:text-amber-300",
  },
  {
    id: "AI_Hardware",
    icon: HardDrive,
    title: "AI Hardware",
    sub: "GPU/TPU · HBM4 · NVLink",
    codes: ["AI_Hardware"],
    color: "#A78BFA",
    pillBg: "bg-[#E0E7FF] text-[#4F46E5] dark:bg-indigo-500/20 dark:text-indigo-300",
  },
] as const;

export default function AtlasWorkspace() {
  const [tab, setTab] = useState<TabId>("home");
  const [darkMode, setDarkMode] = useState(false);
  const [isOffline, setIsOffline] = useState(false);
  const [toast, setToast] = useState<string>("");

  // Core Data States
  const [dashboard, setDashboard] = useState<DashboardData | null>(null);
  const [radarItems, setRadarItems] = useState<RadarItem[]>([]);
  const [radarQuery, setRadarQuery] = useState("");
  const [radarTypeFilter, setRadarTypeFilter] = useState("");
  const [clipOpen, setClipOpen] = useState(false);
  const [clipForm, setClipForm] = useState({ url: "", title: "", notes: "" });

  const [topics, setTopics] = useState<TopicSummary[]>([]);
  const [selectedTopicSlug, setSelectedTopicSlug] = useState("dl-neural-net-backpropagation");
  const [selectedLevel, setSelectedLevel] = useState(1);
  const [studyPayload, setStudyPayload] = useState<StudyDocumentPayload | null>(null);

  const [insights, setInsights] = useState<{ latest_daily?: any; latest_weekly?: any }>({});
  const [pendingDrafts, setPendingDrafts] = useState<ClassBDraft[]>([]);

  // Commute Pack & Audio Player State
  const [commutePack, setCommutePack] = useState<CommutePack | null>(null);
  const [syncingPack, setSyncingPack] = useState(false);
  const [pendingOutboxCount, setPendingOutboxCount] = useState(0);
  const [audioTracks, setAudioTracks] = useState<AudioTrackItem[]>([]);
  const [activeTrackIdx, setActiveTrackIdx] = useState(0);
  const [audioAutoPlaySignal, setAudioAutoPlaySignal] = useState(0);

  // Assessment & Oral STT State
  const [quizSession, setQuizSession] = useState<QuizSessionState | null>(null);
  const [loadingQuiz, setLoadingQuiz] = useState(false);
  const [quizFocusMode, setQuizFocusMode] = useState(true);
  const [quizStepIdx, setQuizStepIdx] = useState(0);
  const [quizAnswers, setQuizAnswers] = useState<Record<number, string>>({});
  const [buildingMirror, setBuildingMirror] = useState(false);
  const [gradedResult, setGradedResult] = useState<GradedResult | null>(null);
  const [recordingQId, setRecordingQId] = useState<number | null>(null);
  const [offlineQuizFeedback, setOfflineQuizFeedback] = useState<Record<number, string>>({});

  // Portfolio Class C State
  const [portfolioCommentary, setPortfolioCommentary] = useState("");
  const [humanVerifiedCheck, setHumanVerifiedCheck] = useState(false);
  const [reproducedCheck, setReproducedCheck] = useState(false);
  const [notionExportOutput, setNotionExportOutput] = useState("");

  const [catchingUp, setCatchingUp] = useState(false);
  const [enrichingTier2, setEnrichingTier2] = useState(false);
  const [masteryWaveFilter, setMasteryWaveFilter] = useState<"all" | "0" | "1" | "2">("all");
  const [topicGraph, setTopicGraph] = useState<TopicGraphPayload | null>(null);
  const [showDagGraph, setShowDagGraph] = useState(false);
  const [showCodingLab, setShowCodingLab] = useState(false);
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const [glossaryQuery, setGlossaryQuery] = useState("");
  const [fontScale, setFontScale] = useState<"base" | "lg" | "xl">("base");
  const [mobileTopicPickerOpen, setMobileTopicPickerOpen] = useState(false);
  const [mobileTopicSearch, setMobileTopicSearch] = useState("");
  const [mobileBriefingExpanded, setMobileBriefingExpanded] = useState(false);
  const [mobileStudyExtrasOpen, setMobileStudyExtrasOpen] = useState(false);
  const [homeSectorId, setHomeSectorId] = useState<string>("LLM_Basic");
  const [homeQuickSearch, setHomeQuickSearch] = useState("");
  const [mobileMoreOpen, setMobileMoreOpen] = useState(false);

  // Group A States: Frontier Tracker, Author Tracker, Saved for Desk, Notion API
  const [frontierModels, setFrontierModels] = useState<FrontierModelItem[]>([]);
  const [trackedAuthors, setTrackedAuthors] = useState<TrackedAuthorItem[]>([]);
  const [authorPanelOpen, setAuthorPanelOpen] = useState(false);
  const [authorSearchQuery, setAuthorSearchQuery] = useState("");
  const [authorCandidates, setAuthorCandidates] = useState<AuthorCandidate[]>([]);
  const [searchingAuthors, setSearchingAuthors] = useState(false);
  const [syncingAuthorId, setSyncingAuthorId] = useState<number | null>(null);
  const [deskQueue, setDeskQueue] = useState<DeskQueueItem[]>([]);
  const [githubTrends, setGithubTrends] = useState<GithubTrendItem[]>([]);
  const [publishingNotion, setPublishingNotion] = useState(false);
  const [analyzingRadarId, setAnalyzingRadarId] = useState<number | null>(null);
  const [drainingTier2, setDrainingTier2] = useState(false);
  const [expandedRadarIds, setExpandedRadarIds] = useState<Record<number, boolean>>({});

  // Sandboxed Coding Challenge Lab State (Phase 7)
  const [challenges, setChallenges] = useState<CodingChallengeItem[]>([]);
  const [selectedChallengeSlug, setSelectedChallengeSlug] = useState("online_softmax");
  const [challengeCodeMap, setChallengeCodeMap] = useState<Record<string, string>>({});
  const [runningCode, setRunningCode] = useState(false);
  const [codeRunResult, setCodeRunResult] = useState<CodingRunResult | null>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(""), 3500);
  }, []);

  // Theme & Mobile Font Scale Toggle
  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  useEffect(() => {
    document.documentElement.classList.toggle("atlas-text-lg", fontScale === "lg");
    document.documentElement.classList.toggle("atlas-text-xl", fontScale === "xl");
  }, [fontScale]);

  const cycleFontScale = () => {
    setFontScale((prev) => (prev === "base" ? "lg" : prev === "lg" ? "xl" : "base"));
  };

  const loadStudy = useCallback(async (slug: string, lv: number) => {
    try {
      const res = await fetch(`/api/v1/study/${slug}?level=${lv}`);
      if (!res.ok) throw new Error("offline");
      const data = (await res.json()) as StudyDocumentPayload;
      setStudyPayload(data);
      if (data.document) {
        setSelectedLevel(data.document.level);
      }
    } catch {
      const cached = await loadCommutePackOffline();
      const match = cached?.recommended_lessons.find((l) => l.topic_slug === slug);
      if (match) {
        setStudyPayload({
          topic: {
            id: 0,
            slug: match.topic_slug,
            name_en: match.topic_slug,
            name_ko: match.topic_name_ko,
            domain_code: match.domain_label,
            domain_label: match.domain_label,
            module_code: "OFFLINE",
            module_name: "Cached Commute Lesson",
            seed_wave: 1,
            is_flagship: 1,
            summary_ko: "",
            key_question_ko: match.key_question_ko,
            common_misconception_ko: "",
            mastery_state: match.mastery_state,
            mastery_state_ko: match.mastery_state,
            peak_state: match.mastery_state,
            sample_questions_count: 0,
            available_levels: [match.level],
            questions_count: 0,
            linked_radar_count: 0,
          },
          available_levels: [match.level],
          document: {
            id: match.document_id,
            level: match.level,
            title: match.title,
            version_id: 0,
            version_num: 1,
            body_markdown: match.body_markdown,
            spoken_script_ko: match.spoken_script_ko,
            human_verified: 0,
            reproduced: 0,
            visibility: "personal",
            gates_passed: 1,
            gate_checks: {},
            generated_by: "offline_cache",
          },
          evidences: [],
          versions: [],
          prerequisites: [],
          downstream: [],
          linked_radar: [],
          skill_state: null,
        });
      }
    }
  }, []);

  const refreshAllOnline = useCallback(async () => {
    try {
      const [dashRes, topicsRes, radarRes, insRes, draftRes, graphRes, chalRes, frontierRes, authorsRes, deskRes, ghTrendRes] =
        await Promise.all([
          fetch("/api/v1/dashboard"),
          fetch("/api/v1/topics"),
          fetch("/api/v1/radar?limit=100"),
          fetch("/api/v1/insights"),
          fetch("/api/v1/study/drafts/pending"),
          fetch("/api/v1/topics/graph"),
          fetch("/api/v1/coding-challenges"),
          fetch("/api/v1/frontier-models"),
          fetch("/api/v1/authors"),
          fetch("/api/v1/learning/desk-queue"),
          fetch("/api/v1/github/trending?limit=5"),
        ]);
      if (!dashRes.ok) throw new Error("API unavailable");
      const dash = (await dashRes.json()) as DashboardData;
      const topData = await topicsRes.json();
      const radData = await radarRes.json();
      const insData = await insRes.json();
      const drData = await draftRes.json();
      const graphData = graphRes.ok ? ((await graphRes.json()) as TopicGraphPayload) : null;
      const chalData = chalRes.ok ? await chalRes.json() : { challenges: [] };
      const frontierData = frontierRes.ok ? await frontierRes.json() : { models: [] };
      const authorsData = authorsRes.ok ? await authorsRes.json() : { authors: [] };
      const deskData = deskRes.ok ? await deskRes.json() : { items: [] };
      const ghTrendData = ghTrendRes.ok ? await ghTrendRes.json() : { items: [] };

      setIsOffline(false);
      setDashboard(dash);
      setTopics(topData.topics || []);
      setRadarItems(radData.items || []);
      setInsights(insData);
      setPendingDrafts(drData.drafts || []);
      setFrontierModels(frontierData.models || []);
      setTrackedAuthors(authorsData.authors || []);
      setDeskQueue(deskData.items || []);
      setGithubTrends(ghTrendData.items || []);
      if (graphData) setTopicGraph(graphData);
      if (chalData.challenges && chalData.challenges.length > 0) {
        setChallenges(chalData.challenges);
        setChallengeCodeMap((prev) => {
          const next = { ...prev };
          for (const c of chalData.challenges as CodingChallengeItem[]) {
            if (!next[c.slug]) next[c.slug] = c.starter_code;
          }
          return next;
        });
      }

      if (insData.latest_daily) {
        setAudioTracks([
          {
            id: insData.latest_daily.slug,
            title: insData.latest_daily.title,
            subtitle: "Daily AI Tech Briefing · $0 Neural Audio",
            audioUrl: insData.latest_daily.audio_rel_path || undefined,
            spokenScriptKo: insData.latest_daily.spoken_script_ko || "",
          },
        ]);
      }

      // Flush any offline commute events automatically on reconnect (ADR-0001)
      const outbox = await listOfflineOutbox();
      if (outbox.length > 0) {
        const flushed = await flushOfflineOutboxToServer();
        setPendingOutboxCount(flushed.remaining);
        if (flushed.synced > 0) {
          showToast(`오프라인 출퇴근 학습 기록 ${flushed.synced}건이 자동 동기화되었습니다!`);
        }
      }
    } catch {
      setIsOffline(true);
      const cached = await loadCommutePackOffline();
      const outbox = await listOfflineOutbox();
      setPendingOutboxCount(outbox.length);
      if (cached) {
        setCommutePack(cached);
        setRadarItems(cached.radar_snapshot || []);
        setAudioTracks([
          {
            id: cached.briefing.slug,
            title: `${cached.briefing.title} (오프라인 팩)`,
            subtitle: `캐시 시각: ${cached.generated_at.slice(0, 16)}`,
            audioUrl: cached.briefing.audio_url || undefined,
            spokenScriptKo: cached.briefing.spoken_script_ko,
          },
          ...cached.recommended_lessons.map((l) => ({
            id: `${l.topic_slug}-${l.level}`,
            title: `${l.title} (Lv.${l.level})`,
            subtitle: l.domain_label,
            spokenScriptKo: l.spoken_script_ko,
          })),
        ]);
      }
    }
  }, [showToast]);

  useEffect(() => {
    registerAtlasServiceWorker();
    loadCommutePackOffline().then((p) => {
      if (p) setCommutePack(p);
    });
    listOfflineOutbox().then((o) => setPendingOutboxCount(o.length));
    refreshAllOnline();
    loadStudy("dl-neural-net-backpropagation", 1);
  }, [refreshAllOnline, loadStudy]);

  const handleSyncCommutePack = async () => {
    setSyncingPack(true);
    try {
      const res = await fetch("/api/v1/commute/pack?minutes=15&synthesize_audio=true");
      if (!res.ok) throw new Error("서버 연결 필요");
      const pack = (await res.json()) as CommutePack;
      await saveCommutePackOffline(pack);
      setCommutePack(pack);
      setAudioTracks([
        {
          id: pack.briefing.slug,
          title: pack.briefing.title,
          subtitle: `오프라인 출퇴근 팩 준비 완료 (${pack.recommended_lessons.length}개 교재 · ${pack.offline_quizzes.length}문항)`,
          audioUrl: pack.briefing.audio_url || undefined,
          spokenScriptKo: pack.briefing.spoken_script_ko,
        },
        ...pack.recommended_lessons.map((l) => ({
          id: `${l.topic_slug}-${l.level}`,
          title: `${l.title} (Lv.${l.level})`,
          subtitle: l.domain_label,
          spokenScriptKo: l.spoken_script_ko,
        })),
      ]);
      setActiveTrackIdx(0);
      showToast("출퇴근 오프라인 팩(오디오+교재+퀴즈)이 브라우저에 저장되었습니다!");
    } catch {
      showToast("집 PC 서버가 꺼져 있어 새 팩을 받을 수 없습니다. 기존 오프라인 팩을 사용합니다.");
    } finally {
      setSyncingPack(false);
    }
  };

  const handleManualCatchup = async () => {
    setCatchingUp(true);
    try {
      await fetch("/api/v1/admin/jobs/catchup?force_all=true", { method: "POST" });
      await refreshAllOnline();
      showToast("Tier 1 공식 소스 증분 Catch-up 수집이 완료되었습니다 (LLM 비용 $0).");
    } catch {
      showToast("수집 실행 실패: 로컬 API 서버 상태를 확인하세요.");
    } finally {
      setCatchingUp(false);
    }
  };

  const handleTier2Enrich = async () => {
    setEnrichingTier2(true);
    try {
      const res = await fetch("/api/v1/admin/jobs/enrich?include_collect=true&enrich_limit=10", {
        method: "POST",
      });
      if (!res.ok) throw new Error("enrich_failed");
      const data = await res.json();
      await refreshAllOnline();
      const addedCit = data?.enrichment?.total_citations_added ?? 0;
      const upgraded = data?.enrichment?.upgraded_to_peer_reviewed ?? 0;
      const oaInserted = data?.openalex?.inserted_radar ?? 0;
      showToast(
        `Tier 2 보강 완료 ($0): OpenAlex +${oaInserted}건, 인용 +${addedCit}, 학회 채택 승격 ${upgraded}건`
      );
    } catch {
      showToast("Tier 2 인용 보강 실패: 로컬 API 서버 상태를 확인하세요.");
    } finally {
      setEnrichingTier2(false);
    }
  };

  const handleRunCodingChallenge = async () => {
    const code = challengeCodeMap[selectedChallengeSlug] || "";
    if (!code.trim()) return;
    setRunningCode(true);
    setCodeRunResult(null);
    try {
      const res = await fetch(`/api/v1/coding-challenges/${selectedChallengeSlug}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ code, promote_mastery: true }),
      });
      if (!res.ok) throw new Error("code_run_failed");
      const result = (await res.json()) as CodingRunResult;
      setCodeRunResult(result);
      if (result.passed) {
        await refreshAllOnline();
        const stLabel = result.mastery_update?.current_state_ko || "Lv.4 검증 기록";
        showToast(`코딩 챌린지 100% 통과 (${result.elapsed_ms}ms)! 숙련도 반영: ${stLabel}`);
      } else {
        showToast(result.error || `단위 테스트 ${result.passed_count}/${result.total_tests} 통과 — 보완이 필요합니다.`);
      }
    } catch {
      showToast("샌드박스 실행 실패: 로컬 API 서버 연결을 확인하세요.");
    } finally {
      setRunningCode(false);
    }
  };

  const handleQuickClip = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!clipForm.url || !clipForm.title) return;
    const res = await fetch("/api/v1/radar/clip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(clipForm),
    });
    if (res.ok) {
      setClipForm({ url: "", title: "", notes: "" });
      setClipOpen(false);
      await refreshAllOnline();
      showToast("Quick Clip 항목이 Radar에 등록되었습니다.");
    }
  };

  const handleProposeDiffFromRadar = async (radarId: number) => {
    const res = await fetch("/api/v1/study/drafts/propose-from-radar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ radar_item_id: radarId }),
    });
    if (res.ok) {
      await refreshAllOnline();
      setTab("insights");
      showToast("Class B 문서 수정 Diff 초안이 생성되었습니다. Insights 탭에서 1-Click 승인할 수 있습니다.");
    } else {
      const err = await res.json();
      showToast(err.detail || "연결된 Study 문서가 없습니다.");
    }
  };

  const handleApproveDraft = async (draftId: number) => {
    const res = await fetch(`/api/v1/study/drafts/${draftId}/approve`, { method: "POST" });
    if (res.ok) {
      await refreshAllOnline();
      await loadStudy(selectedTopicSlug, selectedLevel);
      showToast("Class B 수정안이 승인되어 정식 Study 버전에 반영되었습니다.");
    }
  };

  const handleRevertDoc = async (documentId: number) => {
    const res = await fetch(`/api/v1/study/documents/${documentId}/revert`, { method: "POST" });
    if (res.ok) {
      await loadStudy(selectedTopicSlug, selectedLevel);
      showToast("이전 승인 버전으로 안전하게 롤백되었습니다.");
    }
  };

  const handleMarkStudying = async (slug: string) => {
    const evId = `read-${slug}-${Date.now()}`;
    if (isOffline) {
      await enqueueOfflineEvent({
        client_event_id: evId,
        event_type: "study_read",
        topic_slug: slug,
        duration_minutes: 15,
        summary_ko: "오프라인 Study 문서 정독",
        created_at: new Date().toISOString(),
      });
      setPendingOutboxCount((c) => c + 1);
      showToast("오프라인 학습 이력이 대기열에 저장되었습니다 (재연결 시 자동 동기화).");
      return;
    }
    const res = await fetch("/api/v1/learning/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic_slug: slug,
        mode: "desk",
        duration_minutes: 15,
        summary_ko: "Study 문서 정독 완료",
        user_confirmed: true,
        client_event_id: evId,
      }),
    });
    if (res.ok) {
      await refreshAllOnline();
      await loadStudy(slug, selectedLevel);
      showToast("학습 중 상태로 기록되었습니다. (개념 이해 이상 승급은 단원 평가 통과 필요)");
    }
  };

  const handleStartQuiz = async (slug: string, level: number, mode = "desk") => {
    setGradedResult(null);
    setQuizAnswers({});
    setQuizSession(null);
    setQuizStepIdx(0);
    setLoadingQuiz(true);
    setTab("review");
    if (typeof window !== "undefined") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
    try {
      const res = await fetch("/api/v1/assessments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic_slug: slug, target_level: level, mode }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(
          typeof errBody?.detail === "string"
            ? errBody.detail
            : `퀴즈 불러오기 실패 (HTTP ${res.status})`,
        );
      }
      const data = (await res.json()) as QuizSessionState;
      setQuizSession(data);
    } catch (err) {
      if (isOffline) {
        showToast("오프라인 모드에서는 아래 오프라인 퀴즈 덱을 사용하세요.");
      } else {
        showToast(err instanceof Error ? err.message : "퀴즈를 불러오지 못했습니다.");
      }
    } finally {
      setLoadingQuiz(false);
    }
  };

  const handleSubmitQuiz = async () => {
    if (!quizSession) return;
    const payload = {
      answers: quizSession.questions.map((q) => ({
        question_id: q.id,
        answer: quizAnswers[q.id] || "",
      })),
      user_confirmed: true,
    };
    const res = await fetch(`/api/v1/assessments/${quizSession.assessment_id}/answers`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const data = (await res.json()) as GradedResult;
      setGradedResult(data);
      setQuizSession(null);
      if (typeof window !== "undefined") {
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
      await refreshAllOnline();
      await loadStudy(selectedTopicSlug, selectedLevel);
      showToast(`채점 완료: ${data.total_score}점 (${data.skill_state.current_state_ko})`);
    } else {
      const errBody = await res.json().catch(() => ({}));
      showToast(typeof errBody?.detail === "string" ? errBody.detail : `채점 실패 (HTTP ${res.status})`);
    }
  };

  const handleOverrideScore = async (attemptId: number) => {
    const res = await fetch(`/api/v1/attempts/${attemptId}/override`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        new_score: 90,
        reason: "핵심 개념을 동의어/수식으로 충분히 설명함 (사용자 수동 정정)",
      }),
    });
    if (res.ok) {
      const updated = await res.json();
      await refreshAllOnline();
      showToast(`점수 이의 정정 완료 → 재계산 총점 ${updated.updated_total_score}점`);
    }
  };

  const startSpeechDictation = (questionId: number) => {
    const SpeechRec =
      (window as unknown as Record<string, any>).SpeechRecognition ||
      (window as unknown as Record<string, any>).webkitSpeechRecognition;
    if (!SpeechRec) {
      showToast("현재 브라우저는 Web Speech 음성 인식을 지원하지 않습니다.");
      return;
    }
    const rec = new SpeechRec();
    rec.lang = "ko-KR";
    rec.interimResults = false;
    rec.onstart = () => setRecordingQId(questionId);
    rec.onend = () => setRecordingQId(null);
    rec.onresult = (event: any) => {
      const transcript = event.results?.[0]?.[0]?.transcript || "";
      setQuizAnswers((prev) => ({
        ...prev,
        [questionId]: ((prev[questionId] || "") + " " + transcript).trim(),
      }));
    };
    rec.start();
  };

  const handleOfflineQuizCheck = async (
    q: CommutePack["offline_quizzes"][number],
    choiceLetter: string
  ) => {
    const hashed = await hashOfflineChoice(q.question_id, choiceLetter);
    const correct = q.offline_choice_hash && hashed === q.offline_choice_hash;
    setOfflineQuizFeedback((prev) => ({
      ...prev,
      [q.question_id]: correct
        ? `정답! ${q.explanation_after_attempt_ko}`
        : `오답 선택(${choiceLetter}). 해설: ${q.explanation_after_attempt_ko}`,
    }));
    await enqueueOfflineEvent({
      client_event_id: `offq-${q.question_id}-${Date.now()}`,
      event_type: "offline_quiz_submit",
      topic_slug: q.topic_slug,
      target_level: q.level,
      answers: [{ question_id: q.question_id, answer: choiceLetter }],
      created_at: new Date().toISOString(),
    });
    setPendingOutboxCount((c) => c + 1);
  };

  const handleExportNotion = async () => {
    if (!studyPayload?.document) return;
    const res = await fetch("/api/v1/portfolio/export-notion", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_id: studyPayload.document.id,
        personal_commentary: portfolioCommentary,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      setNotionExportOutput(data.notion_markdown);
      showToast("Notion 호환 Markdown 번들이 생성되었습니다.");
    }
  };

  const handlePromoteClassC = async () => {
    if (!studyPayload?.document) return;
    const res = await fetch("/api/v1/portfolio/promote-public", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_id: studyPayload.document.id,
        personal_commentary: portfolioCommentary,
        human_verified_confirmed: humanVerifiedCheck,
        reproduced_experiment: reproducedCheck,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      await loadStudy(selectedTopicSlug, selectedLevel);
      showToast(`Class C 공개 승격 완료: ${data.public_file}`);
    } else {
      const err = await res.json();
      showToast(err.detail || "Class C 승격 조건(직접 검증 체크 + 10자 이상 검증 노트)을 확인하세요.");
    }
  };

  const handlePublishNotionApi = async () => {
    if (!studyPayload?.document) return;
    setPublishingNotion(true);
    try {
      const res = await fetch("/api/v1/portfolio/publish-notion", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: studyPayload.document.id,
          personal_commentary: portfolioCommentary,
          human_verified_confirmed: humanVerifiedCheck,
          reproduced_experiment: reproducedCheck,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        showToast(`Notion API 발행 완료 (${data.blocks_published || 0}블록)!`);
      } else {
        showToast(data.detail || "Notion API 발행 조건 또는 .env 토큰 설정을 확인하세요.");
      }
    } finally {
      setPublishingNotion(false);
    }
  };

  const handleSearchAuthors = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!authorSearchQuery.trim()) return;
    setSearchingAuthors(true);
    try {
      const res = await fetch(`/api/v1/authors/search?q=${encodeURIComponent(authorSearchQuery.trim())}`);
      if (res.ok) {
        const data = await res.json();
        setAuthorCandidates(data.candidates || []);
      }
    } finally {
      setSearchingAuthors(false);
    }
  };

  const handleTrackAuthor = async (cand: AuthorCandidate) => {
    const res = await fetch("/api/v1/authors", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...cand, notes_ko: "" }),
    });
    if (res.ok) {
      setAuthorCandidates([]);
      setAuthorSearchQuery("");
      await refreshAllOnline();
      showToast(`연구자 추적 등록: ${cand.name} (${cand.openalex_author_id})`);
    }
  };

  const handleSyncAuthor = async (authorId: number) => {
    setSyncingAuthorId(authorId);
    try {
      const res = await fetch(`/api/v1/authors/${authorId}/sync`, { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        await refreshAllOnline();
        showToast(`${data.author_name}: 논문 ${data.fetched}편 조회 (신규 ${data.inserted_radar}편 반영)`);
      }
    } finally {
      setSyncingAuthorId(null);
    }
  };

  const handleDeleteAuthor = async (authorId: number) => {
    const res = await fetch(`/api/v1/authors/${authorId}`, { method: "DELETE" });
    if (res.ok) {
      await refreshAllOnline();
      showToast("연구자 추적을 해제했습니다.");
    }
  };

  const handleSaveForDesk = async (slug: string, level: number) => {
    if (isOffline) {
      showToast("오프라인에서는 온라인 재연결 후 데스크 보관함을 사용할 수 있습니다.");
      return;
    }
    const res = await fetch("/api/v1/learning/desk-queue", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic_slug: slug,
        level,
        note_ko: `모바일 출퇴근 중 저장 · Lv.${level} 수식/코드 집중 복습`,
      }),
    });
    if (res.ok) {
      await refreshAllOnline();
      showToast("데스크톱 복습함에 저장했습니다! PC에서 이어서 보세요.");
    }
  };

  const handleBuildStaticMirror = async () => {
    setBuildingMirror(true);
    try {
      const res = await fetch("/api/v1/portfolio/build-static-mirror", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        showToast(
          `정적 클라우드 미러 생성 완료 (${data.topics_count}토픽 · ${data.documents_count}문서 → data/static_mirror/)`,
        );
      }
    } finally {
      setBuildingMirror(false);
    }
  };

  const handleCompleteDeskTask = async (taskId: number) => {
    const res = await fetch(`/api/v1/learning/desk-queue/${taskId}/done`, { method: "POST" });
    if (res.ok) {
      await refreshAllOnline();
      showToast("데스크톱 복습 항목을 완료 처리했습니다.");
    }
  };

  const handleAnalyzeRadarItem = async (radarId: number) => {
    if (analyzingRadarId !== null || drainingTier2) return;
    setAnalyzingRadarId(radarId);
    showToast("ChatGPT Plus (codex_cli) AI 심층 분석을 시작했습니다... (약 20~30초 소요)");
    try {
      const res = await fetch(`/api/v1/admin/jobs/analyze-radar/${radarId}`, { method: "POST" });
      if (!res.ok) throw new Error("분석 요청 실패");
      const data = await res.json();
      await refreshAllOnline();
      if (data.status === "succeeded") {
        setExpandedRadarIds((prev) => ({ ...prev, [radarId]: true }));
        showToast(`AI 심층 분석 완료! (${data.provider_used})`);
      } else {
        showToast(`대기 큐 저장됨: ${data.fallback_reason || data.provider_used}`);
      }
    } catch {
      showToast("AI 심층 분석 중 오류가 발생했습니다.");
    } finally {
      setAnalyzingRadarId(null);
    }
  };

  const handleDrainTier2One = async () => {
    if (drainingTier2 || analyzingRadarId !== null) return;
    setDrainingTier2(true);
    showToast("상위 중요도 논문 1건에 대해 AI 심층 분석을 실행 중입니다... (약 20~30초)");
    try {
      const res = await fetch("/api/v1/admin/jobs/drain-tier2?max_items=1", { method: "POST" });
      if (!res.ok) throw new Error("실행 실패");
      const data = await res.json();
      await refreshAllOnline();
      const firstItem = data.items?.[0];
      if (data.analyzed > 0 && firstItem) {
        setExpandedRadarIds((prev) => ({ ...prev, [firstItem.radar_id]: true }));
        setRadarTypeFilter("analyzed");
        showToast(`AI 심층 분석 완료: ${firstItem.title}`);
      } else if (data.reason === "no_queued_items") {
        showToast("대기 중인 미분석 항목이 없습니다. 개별 카드의 'AI 분석' 버튼을 눌러보세요.");
      } else {
        showToast(firstItem?.fallback_reason || "한도 도달 또는 대기 큐로 이동되었습니다.");
      }
    } catch {
      showToast("자동 AI 분석 실행 중 오류가 발생했습니다.");
    } finally {
      setDrainingTier2(false);
    }
  };

  const analyzedRadarCount = useMemo(
    () => radarItems.filter((it) => it.analysis_state === "analyzed").length,
    [radarItems],
  );

  const filteredRadar = useMemo(() => {
    return radarItems.filter((it) => {
      if (radarTypeFilter === "analyzed") {
        if (it.analysis_state !== "analyzed") return false;
      } else if (radarTypeFilter === "conference_accepted") {
        if (it.publication_status !== "accepted" && it.publication_status !== "published") return false;
      } else if (radarTypeFilter === "release") {
        // GitHub Trending TOP 5 is rendered in its dedicated clean leaderboard card above
        return false;
      } else if (radarTypeFilter && it.item_type !== radarTypeFilter) {
        return false;
      } else if (!radarTypeFilter && it.item_type === "release") {
        // Keep main '전체' feed clean: hide noisy raw GitHub release dumps (shown concisely in GitHub TOP 5 card)
        return false;
      }
      if (radarQuery.trim()) {
        const q = radarQuery.toLowerCase();
        return (
          it.title.toLowerCase().includes(q) ||
          it.summary_ko.toLowerCase().includes(q) ||
          it.core_mechanism.toLowerCase().includes(q) ||
          (it.venue || "").toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [radarItems, radarTypeFilter, radarQuery]);

  const domainsGrouped = useMemo(() => {
    const groups: Record<string, TopicSummary[]> = {};
    for (const t of topics) {
      if (!groups[t.domain_label]) groups[t.domain_label] = [];
      groups[t.domain_label].push(t);
    }
    return groups;
  }, [topics]);

  const activeHomeSector = useMemo(
    () => HOME_SECTORS.find((s) => s.id === homeSectorId) || HOME_SECTORS[0],
    [homeSectorId],
  );

  const sectorTopics = useMemo(() => {
    const codes: readonly string[] = activeHomeSector.codes;
    return topics.filter((t) => codes.includes(t.domain_code));
  }, [topics, activeHomeSector]);

  const homeSearchResults = useMemo(() => {
    const q = homeQuickSearch.trim().toLowerCase();
    if (!q) return null;
    const matchedTopics = topics
      .filter(
        (t) =>
          t.name_ko.toLowerCase().includes(q) ||
          t.name_en.toLowerCase().includes(q) ||
          t.slug.toLowerCase().includes(q) ||
          t.module_code.toLowerCase().includes(q),
      )
      .slice(0, 8);
    const matchedGlossary = AI_GLOSSARY.filter(
      (g) =>
        g.label.toLowerCase().includes(q) ||
        g.shortKo.toLowerCase().includes(q) ||
        g.aliases.some((a) => a.toLowerCase().includes(q)),
    ).slice(0, 5);
    const matchedRadar = radarItems
      .filter(
        (r) =>
          r.title.toLowerCase().includes(q) ||
          r.summary_ko.toLowerCase().includes(q) ||
          (r.venue || "").toLowerCase().includes(q),
      )
      .slice(0, 5);
    return { matchedTopics, matchedGlossary, matchedRadar };
  }, [homeQuickSearch, topics, radarItems]);

  const oneTapPrompt =
    commutePack?.briefing.one_tap_voice_prompt ||
    insights.latest_daily?.one_tap_voice_prompt ||
    "출퇴근 팩을 동기화하면 맞춤형 음성 튜터 프롬프트가 자동 생성됩니다.";

  const playStudyAudio = () => {
    if (!studyPayload?.document) return;
    const newTrack: AudioTrackItem = {
      id: `study-${studyPayload.topic.slug}-lv${studyPayload.document.level}`,
      title: `${studyPayload.document.title} (Lv.${studyPayload.document.level})`,
      subtitle: `${studyPayload.topic.domain_label} · Supertone 3 스튜디오 음성`,
      spokenScriptKo: studyPayload.document.spoken_script_ko,
    };
    setAudioTracks((prev) => [newTrack, ...prev.filter((p) => p.id !== newTrack.id)]);
    setActiveTrackIdx(0);
    setAudioAutoPlaySignal((n) => n + 1);
    showToast("수퍼톤 3 자연스러운 AI 성우 음성을 준비해 바로 재생합니다!");
  };

  return (
    <div className="min-h-screen flex flex-col pb-36 lg:pb-8">
      {/* Persistent Commute Audio Mini-Player (Bottom Mini-Bar on Mobile, Top on Desktop) */}
      <CommuteAudioBar
        tracks={audioTracks}
        activeIndex={activeTrackIdx}
        onSelectIndex={setActiveTrackIdx}
        oneTapVoicePrompt={oneTapPrompt}
        isOfflineMode={isOffline}
        offlinePackTimestamp={commutePack?.generated_at || null}
        pendingOutboxCount={pendingOutboxCount}
        syncingPack={syncingPack}
        onSyncCommutePack={handleSyncCommutePack}
        autoPlaySignal={audioAutoPlaySignal}
      />

      {/* Clean Airy Top App Header (MoneyFlow Light-First Style + Mobile Safe-Area Inset) */}
      <header className="sticky top-0 lg:static z-20 atlas-safe-top border-b border-zinc-200/70 dark:border-zinc-800 bg-[#f5f6fa]/95 dark:bg-zinc-950/95 backdrop-blur-sm">
        <div className="max-w-[1600px] mx-auto px-3 sm:px-4 min-h-[56px] py-2 flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setTab("home")}
            className="flex items-center gap-2 text-left shrink-0"
          >
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-[#7868f8] to-[#5244e0] flex items-center justify-center text-white font-black text-sm shadow-[0_3px_10px_rgba(99,85,232,0.28)] shrink-0">
              A
            </div>
            <span className="text-[16px] sm:text-[17px] font-extrabold tracking-tight text-[#191f28] dark:text-white whitespace-nowrap">
              AI Atlas
            </span>
          </button>

          <nav className="hidden lg:flex items-center gap-1">
            {(
              [
                ["home", "홈 · 입문", Home],
                ["study", "쉬운 학습실", BookOpen],
                ["radar", "최신 AI 뉴스", Radar],
                ["review", "퀴즈 · 복습", Award],
                ["insights", "주간 정리", FileDiff],
                ["portfolio", "내 노트 공개", ShieldCheck],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  tab === id
                    ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950"
                    : "text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200/70 dark:hover:bg-zinc-900"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
                {id === "insights" && pendingDrafts.length > 0 && (
                  <span className="ml-0.5 px-1.5 py-0.2 rounded-full bg-amber-500 text-zinc-950 text-[10px] font-bold">
                    {pendingDrafts.length}
                  </span>
                )}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-1.5 sm:gap-2">
            <AddToHomeScreenButton variant="header" onToast={showToast} />
            <button
              type="button"
              onClick={cycleFontScale}
              aria-label="글씨 크기 조절"
              title="글씨 크기 조절 (보통 → 크게 → 아주 크게)"
              className="inline-flex items-center gap-1 px-2.5 py-2 min-h-[40px] rounded-xl text-xs font-bold bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50"
            >
              <Type className="w-3.5 h-3.5 text-emerald-500" />
              <span>{fontScale === "base" ? "가" : fontScale === "lg" ? "가+" : "가++"}</span>
            </button>
            <button
              type="button"
              onClick={() => setGlossaryOpen(true)}
              aria-label="쉬운 용어 사전"
              className="inline-flex items-center gap-1 px-2.5 py-2 min-h-[40px] rounded-xl text-xs font-semibold bg-zinc-100 dark:bg-zinc-900 text-zinc-700 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50"
            >
              <BookMarked className="w-4 h-4 text-emerald-500" />
              <span className="hidden sm:inline">용어</span>
            </button>
            <button
              type="button"
              onClick={handleTier2Enrich}
              disabled={enrichingTier2 || isOffline}
              className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:border-sky-500/50 disabled:opacity-40"
            >
              <Database className={`w-3.5 h-3.5 ${enrichingTier2 ? "animate-pulse text-sky-400" : ""}`} />
              <span className="hidden md:inline">인용 보강</span>
            </button>
            <button
              type="button"
              onClick={handleManualCatchup}
              disabled={catchingUp || isOffline}
              className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50 disabled:opacity-40"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${catchingUp ? "animate-spin text-emerald-400" : ""}`} />
              <span className="hidden md:inline">최신 뉴스 수집</span>
            </button>
            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label="테마 전환"
              className="p-2 rounded-lg bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800"
            >
              {darkMode ? <Sun className="w-4 h-4 text-amber-300" /> : <Moon className="w-4 h-4 text-zinc-700" />}
            </button>
          </div>
        </div>
      </header>

      {toast && (
        <div className="fixed bottom-32 lg:bottom-6 right-4 z-50 max-w-md px-4 py-2.5 rounded-xl bg-emerald-600 text-white text-xs font-medium shadow-xl">
          {toast}
        </div>
      )}

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto px-3 sm:px-4 py-4">
        {/* ================= HOME HUB (MoneyFlow Clean Fintech Mobile App Style) ================= */}
        {tab === "home" && (
          <div className="max-w-2xl mx-auto space-y-4">
            {/* 1. Friendly Greeting + Clean White Search Pill */}
            <div className="space-y-3 pt-1">
              <div className="flex items-end justify-between gap-2 px-0.5">
                <div>
                  <h1 className="text-[20px] sm:text-[22px] font-extrabold tracking-tight leading-snug text-[#191f28] dark:text-white">
                    오늘도 AI 한 걸음씩
                    <br className="sm:hidden" /> 잘 쌓아가고 있어요
                  </h1>
                </div>
                <span className="text-[11px] font-mono font-semibold text-zinc-400 tabular-nums shrink-0 pb-1">
                  {topics.length} 토픽 · {dashboard?.counts.radar_items ?? radarItems.length} 뉴스
                </span>
              </div>

              <div className="relative">
                <Search className="w-4 h-4 text-zinc-400 absolute left-4 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={homeQuickSearch}
                  onChange={(e) => setHomeQuickSearch(e.target.value)}
                  placeholder="토픽 · 학회 논문 · AI 용어 검색"
                  className="w-full h-11 pl-10 pr-10 rounded-2xl text-sm bg-white dark:bg-zinc-900 border border-zinc-200/70 dark:border-zinc-800 shadow-[0_2px_10px_rgba(15,23,42,0.03)] focus:outline-none focus:border-emerald-500"
                />
                {homeQuickSearch && (
                  <button
                    type="button"
                    onClick={() => setHomeQuickSearch("")}
                    aria-label="검색어 지우기"
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1.5 rounded-lg text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                  >
                    <X className="w-4 h-4" />
                  </button>
                )}
              </div>
            </div>

            {/* Instant Search Results (shown only while searching) */}
            {homeSearchResults ? (
              <div className="space-y-3">
                <div className="rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200/70 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] overflow-hidden">
                  <div className="px-4 py-2.5 text-xs font-bold text-zinc-500 border-b border-zinc-100 dark:border-zinc-800">
                    학습 토픽 ({homeSearchResults.matchedTopics.length})
                  </div>
                  {homeSearchResults.matchedTopics.length === 0 ? (
                    <div className="px-4 py-3 text-xs text-zinc-500">일치하는 토픽이 없습니다.</div>
                  ) : (
                    <div className="divide-y divide-zinc-100 dark:divide-zinc-800/80">
                      {homeSearchResults.matchedTopics.map((t) => (
                        <button
                          key={t.slug}
                          type="button"
                          onClick={() => {
                            setSelectedTopicSlug(t.slug);
                            setSelectedLevel(1);
                            loadStudy(t.slug, 1);
                            setHomeQuickSearch("");
                            setTab("study");
                          }}
                          className="w-full px-4 py-3 flex items-center justify-between gap-2 text-left hover:bg-zinc-50 dark:hover:bg-zinc-800/60"
                        >
                          <div className="min-w-0 flex items-center gap-2">
                            <span className="shrink-0 text-[11px] font-mono font-bold px-2 py-0.5 rounded-lg bg-emerald-50 dark:bg-emerald-500/20 text-emerald-600 dark:text-emerald-300">
                              {t.module_code}
                            </span>
                            <span className="text-sm font-semibold truncate">{t.name_ko}</span>
                          </div>
                          <ChevronRight className="w-4 h-4 text-zinc-400 shrink-0" />
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {homeSearchResults.matchedRadar.length > 0 && (
                  <div className="rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200/70 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] overflow-hidden">
                    <div className="px-4 py-2.5 text-xs font-bold text-zinc-500 border-b border-zinc-100 dark:border-zinc-800">
                      논문 · 학회 동향 ({homeSearchResults.matchedRadar.length})
                    </div>
                    <div className="divide-y divide-zinc-100 dark:divide-zinc-800/80">
                      {homeSearchResults.matchedRadar.map((r) => (
                        <a
                          key={r.id}
                          href={r.primary_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="px-4 py-3 flex items-center justify-between gap-2 hover:bg-zinc-50 dark:hover:bg-zinc-800/60"
                        >
                          <div className="min-w-0">
                            {r.venue && r.venue.toLowerCase() !== "arxiv" && (
                              <span className="text-[10px] font-mono font-bold text-emerald-600 dark:text-emerald-400 mr-1.5">
                                [{r.venue}]
                              </span>
                            )}
                            <span className="text-xs font-semibold line-clamp-1">{r.title}</span>
                          </div>
                          <ExternalLink className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
                        </a>
                      ))}
                    </div>
                  </div>
                )}

                {homeSearchResults.matchedGlossary.length > 0 && (
                  <div className="rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200/70 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] overflow-hidden">
                    <div className="px-4 py-2.5 text-xs font-bold text-zinc-500 border-b border-zinc-100 dark:border-zinc-800">
                      쉬운 용어 ({homeSearchResults.matchedGlossary.length})
                    </div>
                    <div className="divide-y divide-zinc-100 dark:divide-zinc-800/80">
                      {homeSearchResults.matchedGlossary.map((g) => (
                        <div key={g.key} className="px-4 py-3 space-y-0.5">
                          <div className="text-xs font-bold text-emerald-600 dark:text-emerald-400">{g.label}</div>
                          <div className="text-xs text-zinc-600 dark:text-zinc-300">{g.shortKo}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              (() => {
                const studiedCount = topics.filter((t) => t.mastery_state !== "unstarted").length;
                const progressPct = topics.length > 0 ? Math.round((studiedCount / topics.length) * 100) : 0;
                const acceptedCount = radarItems.filter(
                  (it) => it.publication_status === "accepted" || it.publication_status === "published",
                ).length;
                const dueCount = (dashboard?.due_reviews?.length ?? 0) + deskQueue.length;

                return (
                  <>
                    {/* 2. Signature Royal Indigo Hero Progress Card */}
                    <div className="rounded-3xl bg-gradient-to-br from-[#7666f7] via-[#6355e8] to-[#5042d4] p-5 text-white shadow-[0_12px_28px_rgba(99,85,232,0.28)] space-y-4">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="text-xs font-medium text-white/80">나의 AI 마스터리 현황</div>
                          <div className="text-[28px] font-extrabold tracking-tight tabular-nums leading-tight mt-1">
                            {studiedCount} <span className="text-lg font-semibold text-white/75">/ {topics.length} 토픽</span>
                          </div>
                          <div className="text-xs text-white/80 mt-1">
                            전체 진도율 {progressPct}% · 교재 {dashboard?.counts.study_documents ?? 108}편 완비
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => setTab("study")}
                          aria-label="이어서 학습"
                          className="w-10 h-10 rounded-2xl bg-white/20 hover:bg-white/30 flex items-center justify-center transition-colors shrink-0"
                        >
                          <BookOpen className="w-5 h-5 text-white" />
                        </button>
                      </div>
                      <div className="space-y-1.5">
                        <div className="h-2.5 w-full rounded-full bg-white/25 overflow-hidden">
                          <div
                            className="h-full rounded-full bg-white transition-all duration-500"
                            style={{ width: `${Math.max(8, progressPct)}%` }}
                          />
                        </div>
                        <div className="flex items-center justify-between text-[11px] text-white/80 font-mono tabular-nums">
                          <span>학회 채택 {acceptedCount}편 · 퀴즈 {dashboard?.counts.questions ?? 182}문항</span>
                          <span>{progressPct}%</span>
                        </div>
                      </div>
                    </div>

                    {/* 3. 4-Column White Quick Action Row */}
                    <div className="grid grid-cols-4 gap-2.5">
                      {[
                        {
                          label: "학습실",
                          icon: BookOpen,
                          iconCls: "text-[#6355e8]",
                          onClick: () => setTab("study"),
                        },
                        {
                          label: "학회 뉴스",
                          icon: Radar,
                          iconCls: "text-[#3b82f6]",
                          onClick: () => {
                            setRadarTypeFilter("conference_accepted");
                            setTab("radar");
                          },
                        },
                        {
                          label: "퀴즈",
                          icon: Award,
                          iconCls: "text-[#10b981]",
                          onClick: () => setTab("review"),
                        },
                        {
                          label: "모델 리포트",
                          icon: FileDiff,
                          iconCls: "text-[#ec4899]",
                          onClick: () => setTab("insights"),
                        },
                      ].map((act) => {
                        const ActIcon = act.icon;
                        return (
                          <button
                            key={act.label}
                            type="button"
                            onClick={act.onClick}
                            className="py-3.5 px-2 rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200/60 dark:border-zinc-800 shadow-[0_2px_10px_rgba(15,23,42,0.04)] flex flex-col items-center justify-center gap-1.5 active:scale-[0.97] transition-transform"
                          >
                            <ActIcon className={`w-5 h-5 ${act.iconCls}`} />
                            <span className="text-[12px] font-bold text-[#333d4b] dark:text-zinc-200">{act.label}</span>
                          </button>
                        );
                      })}
                    </div>

                    {/* 4. "오늘 한눈에 보기" White Summary Card */}
                    <div className="rounded-3xl bg-white dark:bg-zinc-900 border border-zinc-200/60 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] p-4 space-y-3">
                      <button
                        type="button"
                        onClick={() => setTab("radar")}
                        className="w-full flex items-center justify-between text-left"
                      >
                        <h2 className="text-[15px] font-extrabold text-[#191f28] dark:text-white">오늘 한눈에 보기</h2>
                        <ChevronRight className="w-4 h-4 text-zinc-400" />
                      </button>

                      <div className="space-y-2.5">
                        <button
                          type="button"
                          onClick={() => {
                            setRadarTypeFilter("conference_accepted");
                            setTab("radar");
                          }}
                          className="w-full flex items-center justify-between py-1 text-left"
                        >
                          <span className="inline-flex items-center gap-3">
                            <span className="w-9 h-9 rounded-xl bg-[#e8faf3] dark:bg-teal-500/15 text-[#059669] dark:text-teal-300 flex items-center justify-center">
                              <Radar className="w-4 h-4" />
                            </span>
                            <span className="text-[14px] font-semibold text-[#333d4b] dark:text-zinc-200">Top 학회 채택 논문</span>
                          </span>
                          <span className="text-[15px] font-extrabold tabular-nums text-[#059669] dark:text-teal-300">
                            {acceptedCount}편
                          </span>
                        </button>

                        <button
                          type="button"
                          onClick={() => setTab("review")}
                          className="w-full flex items-center justify-between py-1 text-left"
                        >
                          <span className="inline-flex items-center gap-3">
                            <span className="w-9 h-9 rounded-xl bg-[#fce7f3] dark:bg-rose-500/15 text-[#db2777] dark:text-rose-300 flex items-center justify-center">
                              <Bookmark className="w-4 h-4" />
                            </span>
                            <span className="text-[14px] font-semibold text-[#333d4b] dark:text-zinc-200">복습 · 데스크 보관</span>
                          </span>
                          <span className="text-[15px] font-extrabold tabular-nums text-[#191f28] dark:text-white">
                            {dueCount}건
                          </span>
                        </button>

                        <button
                          type="button"
                          onClick={() => setTab("insights")}
                          className="w-full flex items-center justify-between py-1 text-left"
                        >
                          <span className="inline-flex items-center gap-3">
                            <span className="w-9 h-9 rounded-xl bg-[#ede9fe] dark:bg-emerald-500/15 text-[#6355e8] dark:text-emerald-300 flex items-center justify-center">
                              <Sparkles className="w-4 h-4" />
                            </span>
                            <span className="text-[14px] font-semibold text-[#333d4b] dark:text-zinc-200">프론티어 모델 · Diff</span>
                          </span>
                          <span className="text-[15px] font-extrabold tabular-nums text-[#5446d9] dark:text-emerald-300">
                            {frontierModels.length || 5}모델{pendingDrafts.length > 0 ? ` · ${pendingDrafts.length}대기` : ""}
                          </span>
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setRadarTypeFilter("analyzed");
                            setTab("radar");
                          }}
                          className="w-full py-3 flex items-center justify-between text-left"
                        >
                          <span className="inline-flex items-center gap-3">
                            <span className="w-9 h-9 rounded-xl bg-[#f1efff] dark:bg-emerald-500/20 text-[#6355e8] dark:text-emerald-300 flex items-center justify-center">
                              <Sparkles className="w-4 h-4" />
                            </span>
                            <span className="text-[14px] font-semibold text-[#333d4b] dark:text-zinc-200">AI 심층 분석 완료</span>
                          </span>
                          <span className="text-[15px] font-extrabold tabular-nums text-[#6355e8] dark:text-emerald-300">
                            {analyzedRadarCount}건 · 오늘 {dashboard?.llm_budget.used_24h ?? 0}/{dashboard?.llm_budget.limit_24h ?? 11}
                          </span>
                        </button>
                      </div>
                    </div>

                    {/* 5. Soft Lavender Insight Callout Banner */}
                    <div className="rounded-3xl bg-[#f1efff] dark:bg-[#1a2240] border border-[#e3dfff] dark:border-zinc-800 overflow-hidden">
                      <button
                        type="button"
                        onClick={() => setMobileBriefingExpanded((v) => !v)}
                        className="w-full p-4 flex items-center justify-between gap-3 text-left"
                      >
                        <div className="min-w-0">
                          <div className="inline-flex items-center gap-1.5 text-[13px] font-extrabold text-[#5446d9] dark:text-emerald-300">
                            <Sparkles className="w-4 h-4 shrink-0" />
                            오늘의 AI 핵심 브리핑
                          </div>
                          <div className="text-[13px] text-[#4e5968] dark:text-zinc-300 mt-1 line-clamp-1">
                            {radarItems[0]
                              ? `주요 이슈: ${radarItems[0].title}`
                              : "최신 AI 논문과 오픈소스 핵심 동향을 확인하세요."}
                          </div>
                        </div>
                        {mobileBriefingExpanded ? (
                          <ChevronUp className="w-4 h-4 text-[#6355e8] shrink-0" />
                        ) : (
                          <ChevronRight className="w-4 h-4 text-[#6355e8] shrink-0" />
                        )}
                      </button>
                      {mobileBriefingExpanded && (
                        <div className="px-4 pb-4 pt-2 border-t border-[#e3dfff] dark:border-zinc-800 bg-white dark:bg-zinc-900 space-y-2">
                          <MarkdownRenderer
                            content={
                              insights.latest_daily?.body_markdown ||
                              commutePack?.briefing.body_markdown ||
                              "브리핑을 불러오는 중입니다..."
                            }
                          />
                        </div>
                      )}
                    </div>

                    {/* 6. "분야별 학습 현황" White Progress Card */}
                    <div className="rounded-3xl bg-white dark:bg-zinc-900 border border-zinc-200/60 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] p-4 space-y-3">
                      <div className="flex items-center justify-between">
                        <h2 className="text-[15px] font-extrabold text-[#191f28] dark:text-white">분야별 학습 현황</h2>
                        <button
                          type="button"
                          onClick={() => setTab("study")}
                          className="text-xs font-bold text-[#6355e8] dark:text-emerald-300"
                        >
                          전체 학습실 →
                        </button>
                      </div>

                      <div className="space-y-3">
                        {HOME_SECTORS.map((sec) => {
                          const secCodes: readonly string[] = sec.codes;
                          const secItems = topics.filter((t) => secCodes.includes(t.domain_code));
                          const secDone = secItems.filter((t) => t.mastery_state !== "unstarted").length;
                          const secPct = secItems.length > 0 ? Math.round((secDone / secItems.length) * 100) : 0;
                          const active = homeSectorId === sec.id;
                          const SecIcon = sec.icon;
                          return (
                            <div key={sec.id} className="space-y-2">
                              <button
                                type="button"
                                onClick={() => setHomeSectorId(active ? "" : sec.id)}
                                className="w-full flex items-center gap-3 text-left py-1 active:scale-[0.99] transition-transform"
                              >
                                <span className={`w-10 h-10 rounded-2xl flex items-center justify-center shrink-0 ${sec.pillBg}`}>
                                  <SecIcon className="w-5 h-5" />
                                </span>
                                <div className="min-w-0 flex-1 space-y-1.5">
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="text-[14px] font-bold text-[#191f28] dark:text-zinc-100">{sec.title}</span>
                                    <span className="text-xs font-mono tabular-nums text-zinc-500">
                                      {secDone}/{secItems.length}토픽 · <strong style={{ color: sec.color }}>{secPct}%</strong>
                                    </span>
                                  </div>
                                  <div className="h-1.5 w-full rounded-full bg-zinc-100 dark:bg-zinc-800 overflow-hidden">
                                    <div
                                      className="h-full rounded-full transition-all duration-300"
                                      style={{
                                        width: `${Math.max(12, secPct)}%`,
                                        backgroundColor: sec.color,
                                      }}
                                    />
                                  </div>
                                </div>
                                {active ? (
                                  <ChevronUp className="w-4 h-4 text-zinc-400 shrink-0" />
                                ) : (
                                  <ChevronRight className="w-4 h-4 text-zinc-400 shrink-0" />
                                )}
                              </button>

                              {active && secItems.length > 0 && (
                                <div className="ml-2 pl-3 border-l-2 border-zinc-200 dark:border-zinc-800 space-y-1 pb-1">
                                  {secItems.map((t) => (
                                    <button
                                      key={t.slug}
                                      type="button"
                                      onClick={() => {
                                        setSelectedTopicSlug(t.slug);
                                        const bestLv = t.available_levels.includes(1) ? 1 : t.available_levels[0] || 1;
                                        setSelectedLevel(bestLv);
                                        loadStudy(t.slug, bestLv);
                                        setTab("study");
                                        window.scrollTo({ top: 0, behavior: "smooth" });
                                      }}
                                      className="w-full px-3 py-2.5 rounded-xl bg-[#f5f6fa] dark:bg-zinc-950/70 hover:bg-[#ede9fe] dark:hover:bg-zinc-800 flex items-center justify-between gap-2 text-left transition-colors"
                                    >
                                      <div className="min-w-0 flex items-center gap-2">
                                        <span className="shrink-0 text-[11px] font-mono font-bold text-[#6355e8] dark:text-emerald-300">
                                          {t.module_code}
                                        </span>
                                        <span className="text-[13px] font-semibold truncate text-[#333d4b] dark:text-zinc-200">
                                          {t.name_ko}
                                        </span>
                                      </div>
                                      <ChevronRight className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
                                    </button>
                                  ))}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    {/* 7. Compact Collapsible 36-Topic Map */}
                    {topicGraph && (
                      <div className="rounded-3xl bg-white dark:bg-zinc-900 border border-zinc-200/60 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] overflow-hidden">
                        <button
                          type="button"
                          onClick={() => setShowDagGraph((v) => !v)}
                          className="w-full px-4 py-3.5 flex items-center justify-between text-left"
                        >
                          <span className="inline-flex items-center gap-2 text-xs font-bold text-[#333d4b] dark:text-zinc-200">
                            <GitBranch className="w-4 h-4 text-[#6355e8]" />
                            전체 학습 지도 ({topicGraph.summary.total_topics}토픽)
                          </span>
                          {showDagGraph ? (
                            <ChevronUp className="w-4 h-4 text-zinc-400" />
                          ) : (
                            <ChevronDown className="w-4 h-4 text-zinc-400" />
                          )}
                        </button>
                        {showDagGraph && (
                          <div className="px-3 pb-4 border-t border-zinc-100 dark:border-zinc-800 pt-3">
                            <MarkdownRenderer content={`\`\`\`mermaid\n${topicGraph.mermaid}\n\`\`\``} />
                          </div>
                        )}
                      </div>
                    )}
                  </>
                );
              })()
            )}
          </div>
        )}

        {/* ================= RADAR TAB ================= */}
        {tab === "radar" && (
          <div className="space-y-3.5 max-w-4xl mx-auto">
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative flex-1 min-w-[200px]">
                <Search className="w-4 h-4 text-zinc-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={radarQuery}
                  onChange={(e) => setRadarQuery(e.target.value)}
                  placeholder="논문 · 오픈소스 검색..."
                  className="w-full h-10 pl-9 pr-3 rounded-xl text-xs bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800"
                />
              </div>
              <button
                type="button"
                onClick={() => setAuthorPanelOpen((o) => !o)}
                className="inline-flex items-center gap-1 px-3 h-10 rounded-xl text-xs font-bold bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50"
              >
                <Users className="w-4 h-4 text-emerald-500" /> 연구자 ({trackedAuthors.length})
              </button>
              <button
                type="button"
                onClick={() => setClipOpen((o) => !o)}
                className="inline-flex items-center gap-1 px-3 h-10 rounded-xl text-xs font-bold bg-emerald-500 text-white hover:bg-emerald-400"
              >
                <PlusCircle className="w-4 h-4" /> 등록
              </button>
            </div>

            {authorPanelOpen && (
              <div className="p-3.5 rounded-2xl bg-white dark:bg-zinc-900 border border-emerald-500/35 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold inline-flex items-center gap-1.5">
                    <Users className="w-4 h-4 text-emerald-500" /> 관심 연구자 · 연구그룹 추적 (OpenAlex ID / ORCID)
                  </span>
                  <button
                    type="button"
                    onClick={() => setAuthorPanelOpen(false)}
                    className="p-1 rounded-lg hover:bg-zinc-100 dark:hover:bg-zinc-800"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <form onSubmit={handleSearchAuthors} className="flex gap-2">
                  <input
                    value={authorSearchQuery}
                    onChange={(e) => setAuthorSearchQuery(e.target.value)}
                    placeholder="연구자 영문명 검색 (예: Tri Dao, Noam Shazeer, Ilya Sutskever...)"
                    className="flex-1 h-10 px-3 rounded-xl text-xs bg-zinc-100 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800"
                  />
                  <button
                    type="submit"
                    disabled={searchingAuthors || isOffline}
                    className="px-3.5 h-10 rounded-xl text-xs font-bold bg-emerald-500 text-white disabled:opacity-40"
                  >
                    {searchingAuthors ? "검색 중..." : "ORCID 조회"}
                  </button>
                </form>

                {authorCandidates.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-[11px] text-zinc-500">동명이인 구분 결과 (소속 · OpenAlex ID · ORCID 확인 후 등록):</div>
                    {authorCandidates.map((c) => (
                      <div
                        key={c.openalex_author_id}
                        className="p-2.5 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 flex items-center justify-between gap-2"
                      >
                        <div className="min-w-0">
                          <div className="text-xs font-bold truncate">
                            {c.name} <span className="font-mono text-[10px] text-emerald-500">({c.openalex_author_id})</span>
                          </div>
                          <div className="text-[11px] text-zinc-500 truncate">
                            {c.affiliation} · 논문 {c.works_count} · 인용 {c.cited_by_count.toLocaleString()}
                            {c.orcid ? ` · ORCID ${c.orcid}` : ""}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleTrackAuthor(c)}
                          className="shrink-0 px-2.5 py-1.5 rounded-lg text-xs font-bold bg-emerald-500 text-white"
                        >
                          추적
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                {trackedAuthors.length > 0 ? (
                  <div className="divide-y divide-zinc-100 dark:divide-zinc-800 border-t border-zinc-100 dark:border-zinc-800 pt-2">
                    {trackedAuthors.map((a) => (
                      <div key={a.id} className="py-2 flex items-center justify-between gap-2">
                        <div className="min-w-0">
                          <div className="text-xs font-bold truncate">
                            {a.name} <span className="font-mono text-[10px] text-zinc-400">{a.openalex_author_id}</span>
                          </div>
                          <div className="text-[11px] text-zinc-500 truncate">
                            {a.affiliation} · 인용 {a.cited_by_count.toLocaleString()}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <button
                            type="button"
                            disabled={syncingAuthorId === a.id || isOffline}
                            onClick={() => handleSyncAuthor(a.id)}
                            className="px-2.5 py-1 rounded-lg text-[11px] font-bold bg-emerald-500/15 text-emerald-600 dark:text-emerald-300"
                          >
                            {syncingAuthorId === a.id ? "동기화..." : "논문 동기화"}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDeleteAuthor(a.id)}
                            aria-label="연구자 삭제"
                            className="p-1.5 rounded-lg text-zinc-400 hover:text-rose-500"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-xs text-zinc-500">아직 등록된 연구자가 없습니다. 위 검색창에서 연구자를 조회해 추가하세요.</div>
                )}
              </div>
            )}
            {/* Tier-2 $0 AI Deep Analysis Control Banner */}
            <div className="p-3.5 sm:p-4 rounded-2xl bg-[#f1efff] dark:bg-[#1a2240] border border-[#e3dfff] dark:border-zinc-800 flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0 space-y-0.5">
                <div className="inline-flex items-center gap-1.5 text-xs font-extrabold text-[#5446d9] dark:text-emerald-300">
                  <Sparkles className="w-4 h-4 shrink-0" />
                  $0 AI 심층 분석 엔진 (
                  {dashboard?.llm_budget.provider_status?.primary_active_provider === "codex_cli"
                    ? "ChatGPT Plus · codex_cli"
                    : dashboard?.llm_budget.provider_status?.primary_active_provider || "codex_cli"}
                  )
                </div>
                <p className="text-[11px] text-[#4e5968] dark:text-zinc-300">
                  분석 완료 <strong className="text-[#191f28] dark:text-white">{analyzedRadarCount}건</strong> · 오늘 자동 예산{" "}
                  <strong className="font-mono">
                    {dashboard?.llm_budget.used_24h ?? 0}/{dashboard?.llm_budget.limit_24h ?? 11}
                  </strong>{" "}
                  · 각 카드의 <strong>AI 분석</strong> 버튼으로 원하는 논문을 바로 분석할 수 있습니다.
                </p>
              </div>
              <button
                type="button"
                disabled={drainingTier2 || analyzingRadarId !== null || isOffline}
                onClick={handleDrainTier2One}
                className="shrink-0 inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold bg-emerald-500 text-white hover:bg-emerald-600 disabled:opacity-50 shadow-sm"
              >
                <Sparkles className={`w-3.5 h-3.5 ${drainingTier2 ? "animate-spin" : ""}`} />
                {drainingTier2 ? "AI 분석 중..." : "상위 1건 AI 분석 실행"}
              </button>
            </div>

            <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-0.5">
              {[
                ["", "전체"],
                ["analyzed", `AI 분석 완료 (${analyzedRadarCount})`],
                ["conference_accepted", "학회 채택"],
                ["paper", "논문"],
                ["release", "GitHub TOP 5"],
                ["tech_report", "리포트"],
                ["community", "커뮤니티"],
              ].map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  onClick={() => setRadarTypeFilter(val)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap ${
                    radarTypeFilter === val
                      ? "bg-emerald-500 text-white"
                      : "bg-white dark:bg-zinc-900 text-zinc-600 dark:text-zinc-400 border border-zinc-200 dark:border-zinc-800"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* Clean Compact GitHub AI Trend TOP 5 Card (replaces verbose release changelog dumps) */}
            {(radarTypeFilter === "" || radarTypeFilter === "release") && githubTrends.length > 0 && (
              <div className="p-4 rounded-3xl bg-white dark:bg-zinc-900 border border-zinc-200/70 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="inline-flex items-center gap-2">
                    <span className="w-7 h-7 rounded-xl bg-[#f1efff] dark:bg-emerald-500/20 text-[#6355e8] dark:text-emerald-300 flex items-center justify-center text-xs font-black">
                      GH
                    </span>
                    <div>
                      <h3 className="text-[14px] font-extrabold text-[#191f28] dark:text-white leading-tight">
                        GitHub AI 트렌드 TOP 5
                      </h3>
                      <p className="text-[11px] text-zinc-400">최근 30일 급상승 오픈소스 1~5위</p>
                    </div>
                  </div>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-zinc-100 dark:bg-zinc-800 text-zinc-500">
                    TOP 5
                  </span>
                </div>

                <div className="divide-y divide-zinc-100 dark:divide-zinc-800">
                  {githubTrends.slice(0, 5).map((gh) => (
                    <a
                      key={gh.full_name}
                      href={gh.html_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="py-2.5 flex items-start justify-between gap-3 group"
                    >
                      <div className="flex items-start gap-2.5 min-w-0">
                        <span
                          className={`shrink-0 w-6 h-6 rounded-lg text-[11px] font-extrabold flex items-center justify-center mt-0.5 tabular-nums ${
                            gh.rank === 1
                              ? "bg-[#6355e8] text-white"
                              : gh.rank <= 3
                              ? "bg-[#f1efff] text-[#5446d9] dark:bg-emerald-500/20 dark:text-emerald-300"
                              : "bg-zinc-100 text-zinc-500 dark:bg-zinc-800 dark:text-zinc-400"
                          }`}
                        >
                          {gh.rank}
                        </span>
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5 flex-wrap">
                            <span className="text-[13px] font-bold text-[#191f28] dark:text-white group-hover:text-[#6355e8] truncate">
                              {gh.full_name}
                            </span>
                            {gh.language && (
                              <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-500">
                                {gh.language}
                              </span>
                            )}
                          </div>
                          <p className="text-[12px] text-zinc-500 dark:text-zinc-400 line-clamp-1 mt-0.5">
                            {gh.description}
                          </p>
                        </div>
                      </div>
                      <div className="shrink-0 flex items-center gap-1 text-[12px] font-mono font-bold text-[#5446d9] dark:text-emerald-300 tabular-nums pt-0.5">
                        {gh.stars > 0 && (
                          <span>
                            ★ {gh.stars >= 1000 ? `${(gh.stars / 1000).toFixed(1)}k` : gh.stars}
                          </span>
                        )}
                        <ExternalLink className="w-3.5 h-3.5 text-zinc-400 group-hover:text-[#6355e8]" />
                      </div>
                    </a>
                  ))}
                </div>
              </div>
            )}

            {clipOpen && (
              <form
                onSubmit={handleQuickClip}
                className="p-3.5 rounded-2xl bg-white dark:bg-zinc-900 border border-emerald-500/40 grid sm:grid-cols-3 gap-2.5"
              >
                <input
                  required
                  placeholder="URL"
                  value={clipForm.url}
                  onChange={(e) => setClipForm({ ...clipForm, url: e.target.value })}
                  className="px-3 py-2 rounded-xl text-xs bg-zinc-100 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-800"
                />
                <input
                  required
                  placeholder="제목"
                  value={clipForm.title}
                  onChange={(e) => setClipForm({ ...clipForm, title: e.target.value })}
                  className="px-3 py-2 rounded-xl text-xs bg-zinc-100 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-800"
                />
                <div className="flex gap-2">
                  <input
                    placeholder="메모 (선택)"
                    value={clipForm.notes}
                    onChange={(e) => setClipForm({ ...clipForm, notes: e.target.value })}
                    className="flex-1 px-3 py-2 rounded-xl text-xs bg-zinc-100 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-800"
                  />
                  <button type="submit" className="px-4 py-2 rounded-xl text-xs font-bold bg-emerald-500 text-white">
                    저장
                  </button>
                </div>
              </form>
            )}

            <div className="grid md:grid-cols-2 gap-3">
              {filteredRadar.map((item) => {
                const isAnalyzed = item.analysis_state === "analyzed";
                const isExpanded = !!expandedRadarIds[item.id];
                const isAnalyzingThis = analyzingRadarId === item.id;
                return (
                  <article
                    key={item.id}
                    className={`p-3.5 sm:p-4 rounded-2xl bg-white dark:bg-zinc-900/80 border flex flex-col justify-between gap-2.5 ${
                      isAnalyzed
                        ? "border-emerald-500/45 shadow-[0_2px_14px_rgba(99,85,232,0.08)]"
                        : "border-zinc-200 dark:border-zinc-800"
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2 mb-1.5">
                        <div className="flex flex-wrap items-center gap-1.5">
                          {isAnalyzed && (
                            <span className="inline-flex items-center gap-1 text-[10px] font-bold px-2 py-0.5 rounded-full bg-[#f1efff] dark:bg-emerald-500/20 text-[#5446d9] dark:text-emerald-300 border border-[#d9d2ff] dark:border-emerald-500/40">
                              <Sparkles className="w-3 h-3" /> AI 심층 분석
                            </span>
                          )}
                          {item.venue && item.venue.toLowerCase() !== "arxiv" && (
                            <span className="text-[10px] font-semibold px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                              {item.venue}
                            </span>
                          )}
                          <EvidenceBadge badge={item.verification_badge} />
                          <span className="text-[11px] text-zinc-500 font-mono">{item.published_at.slice(0, 10)}</span>
                        </div>
                        <span className="text-[11px] font-mono text-emerald-500 font-bold shrink-0">★ {item.importance_score}</span>
                      </div>
                      <a
                        href={item.primary_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-[15px] font-bold leading-snug hover:text-emerald-500 inline-flex items-start gap-1"
                      >
                        <span className="line-clamp-2">{item.title}</span>
                        <ExternalLink className="w-3.5 h-3.5 shrink-0 mt-1 opacity-50" />
                      </a>
                      <p
                        className={`text-xs text-zinc-600 dark:text-zinc-300 mt-1.5 leading-relaxed ${
                          isExpanded ? "" : "line-clamp-3"
                        }`}
                      >
                        {item.summary_ko}
                      </p>

                      {isExpanded && (
                        <div className="mt-3 p-3 rounded-xl bg-[#f7f6ff] dark:bg-zinc-950 border border-[#e3dfff] dark:border-zinc-800 space-y-2 text-[12px] leading-relaxed">
                          {item.problem_solved && (
                            <div>
                              <div className="text-[11px] font-bold text-[#5446d9] dark:text-emerald-300">해결하려는 문제</div>
                              <p className="text-zinc-700 dark:text-zinc-300">{item.problem_solved}</p>
                            </div>
                          )}
                          {item.core_mechanism && (
                            <div>
                              <div className="text-[11px] font-bold text-[#5446d9] dark:text-emerald-300">핵심 메커니즘</div>
                              <p className="text-zinc-700 dark:text-zinc-300">{item.core_mechanism}</p>
                            </div>
                          )}
                          {item.experiment_conditions && (
                            <div>
                              <div className="text-[11px] font-bold text-[#5446d9] dark:text-emerald-300">실험 조건</div>
                              <p className="text-zinc-700 dark:text-zinc-300">{item.experiment_conditions}</p>
                            </div>
                          )}
                          {item.limitations && (
                            <div>
                              <div className="text-[11px] font-bold text-rose-600 dark:text-rose-400">한계점 및 주의</div>
                              <p className="text-zinc-700 dark:text-zinc-300">{item.limitations}</p>
                            </div>
                          )}
                        </div>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-zinc-100 dark:border-zinc-800">
                      <div className="flex flex-wrap gap-1">
                        {item.topic_tags.slice(0, 2).map((tag) => (
                          <button
                            key={tag}
                            type="button"
                            onClick={() => {
                              setSelectedTopicSlug(tag);
                              setSelectedLevel(1);
                              loadStudy(tag, 1);
                              setTab("study");
                            }}
                            className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-zinc-100 dark:bg-zinc-800 text-emerald-600 dark:text-emerald-300"
                          >
                            #{tag}
                          </button>
                        ))}
                      </div>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => setExpandedRadarIds((prev) => ({ ...prev, [item.id]: !prev[item.id] }))}
                          className="text-[11px] px-2.5 py-1 rounded-lg bg-[#f1efff] dark:bg-zinc-800 text-[#5446d9] dark:text-emerald-300 font-semibold"
                        >
                          {isExpanded ? "분석 접기" : isAnalyzed ? "AI 리포트 보기" : "상세 보기"}
                        </button>
                        {!isAnalyzed && (
                          <button
                            type="button"
                            disabled={isOffline || isAnalyzingThis || drainingTier2}
                            onClick={() => handleAnalyzeRadarItem(item.id)}
                            className="inline-flex items-center gap-1 text-[11px] px-2.5 py-1 rounded-lg bg-emerald-500 text-white font-bold disabled:opacity-50"
                          >
                            <Sparkles className={`w-3 h-3 ${isAnalyzingThis ? "animate-spin" : ""}`} />
                            {isAnalyzingThis ? "분석 중..." : "AI 분석"}
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={isOffline}
                          onClick={() => handleProposeDiffFromRadar(item.id)}
                          className="text-[11px] px-2.5 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-300 disabled:opacity-40"
                        >
                          반영 제안
                        </button>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          </div>
        )}

        {/* ================= STUDY 3-PANEL DESK TAB (Mobile-First Reader Top!) ================= */}
        {tab === "study" && (
          <div className="space-y-4">
            {/* Mobile Current-Topic Selector Bar (Compact 1-Line Wiki Header) */}
            <div className="lg:hidden flex items-center justify-between gap-2 px-3 py-2.5 rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 shadow-sm">
              <div className="min-w-0 flex items-center gap-2 flex-1">
                <span className="shrink-0 text-[11px] font-mono font-bold px-2 py-0.5 rounded-lg bg-emerald-500/15 text-emerald-600 dark:text-emerald-300">
                  {studyPayload?.topic.module_code || "AI"}
                </span>
                <div className="text-sm font-bold truncate">
                  {studyPayload?.topic.name_ko || "주제 선택"}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setMobileTopicPickerOpen(true)}
                className="shrink-0 inline-flex items-center gap-1 px-3 py-2 min-h-[40px] rounded-xl text-xs font-bold bg-emerald-500 text-white hover:bg-emerald-400"
              >
                목록 <ChevronDown className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="grid lg:grid-cols-12 gap-5 items-start">
            {/* Left Panel: Desktop Only 5-Domain Taxonomy Tree (Mobile uses Bottom Sheet!) */}
            <aside className="hidden lg:block lg:col-span-3 space-y-4 max-h-[82vh] overflow-y-auto pr-1">
              {Object.entries(domainsGrouped).map(([domain, domainTopics]) => (
                <div
                  key={domain}
                  className="p-3 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800"
                >
                  <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-zinc-500 mb-2">
                    <Layers className="w-3.5 h-3.5 text-emerald-500" />
                    {domain}
                  </div>
                  <div className="space-y-1">
                    {domainTopics.map((t) => {
                      const active = t.slug === selectedTopicSlug;
                      return (
                        <button
                          key={t.slug}
                          type="button"
                          onClick={() => {
                            setSelectedTopicSlug(t.slug);
                            const bestLv = t.available_levels.includes(1)
                              ? 1
                              : t.available_levels[0] || 1;
                            setSelectedLevel(bestLv);
                            loadStudy(t.slug, bestLv);
                          }}
                          className={`w-full text-left p-2 rounded-xl text-xs transition-colors border ${
                            active
                              ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-700 dark:text-emerald-200"
                              : "border-transparent hover:bg-zinc-100 dark:hover:bg-zinc-800/70"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="font-mono text-[10px] text-zinc-500">
                              {t.module_code} {t.is_flagship ? "★" : ""}
                            </span>
                            <span
                              className={`text-[9px] px-1.5 py-0.2 rounded-full border ${
                                MASTERY_BADGE_STYLES[t.mastery_state] || MASTERY_BADGE_STYLES.unstarted
                              }`}
                            >
                              {t.mastery_state_ko}
                            </span>
                          </div>
                          <div className="font-medium mt-0.5 leading-snug">{t.name_ko}</div>
                          <div className="text-[10px] text-zinc-500 mt-0.5 font-mono">
                            {t.available_levels.length > 0
                              ? `Lv.${t.available_levels.join(",")} · ${t.questions_count}문항`
                              : "Wave 2 확장 예정"}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </aside>

            {/* Center Panel: Mobile-First Visual Card Study Reader */}
            <section className="lg:col-span-6 p-4 sm:p-6 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800 min-w-0">
              {studyPayload ? (
                <>
                  <div className="space-y-3 pb-4 mb-4 border-b border-zinc-200 dark:border-zinc-800">
                    {/* Horizontal Scrollable Level Pills (never wraps awkwardly on mobile!) */}
                    <div className="flex overflow-x-auto no-scrollbar items-center gap-2 pb-0.5">
                      {[1, 2, 3, 4, 5].map((lv) => {
                        const hasLv = studyPayload.available_levels.includes(lv);
                        return (
                          <button
                            key={lv}
                            type="button"
                            disabled={!hasLv}
                            onClick={() => {
                              setSelectedLevel(lv);
                              loadStudy(studyPayload.topic.slug, lv);
                            }}
                            className={`shrink-0 whitespace-nowrap px-3.5 py-2 min-h-[40px] rounded-xl text-xs font-bold transition-colors ${
                              studyPayload.document?.level === lv
                                ? "bg-emerald-500 text-white shadow-sm"
                                : hasLv
                                ? "bg-zinc-100 dark:bg-zinc-800 hover:bg-zinc-200 dark:hover:bg-zinc-700"
                                : "opacity-30 cursor-not-allowed bg-zinc-100 dark:bg-zinc-900"
                            }`}
                          >
                            {LEVEL_LABELS_KO[lv]}
                          </button>
                        );
                      })}
                    </div>

                    {studyPayload.document && studyPayload.document.level >= 3 && studyPayload.available_levels.includes(1) && (
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedLevel(1);
                          loadStudy(studyPayload.topic.slug, 1);
                        }}
                        className="w-full sm:w-auto inline-flex items-center justify-center gap-1.5 text-xs px-3.5 py-2 min-h-[40px] rounded-xl bg-sky-500/15 text-sky-600 dark:text-sky-300 border border-sky-500/35 hover:bg-sky-500/25 font-bold"
                      >
                        <Lightbulb className="w-4 h-4" /> 어려우신가요? 쉬운 그림(Lv.1)으로 돌아가기
                      </button>
                    )}
                  </div>

                  {studyPayload.document ? (
                    <>
                      <h1 className="text-lg sm:text-xl font-bold leading-snug mb-3.5">
                        {studyPayload.document.title}
                      </h1>
                      <div className="grid grid-cols-4 sm:flex sm:flex-wrap items-center gap-1.5 sm:gap-2 mb-5">
                        <button
                          type="button"
                          onClick={playStudyAudio}
                          className="inline-flex items-center justify-center gap-1 px-2 sm:px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25"
                        >
                          <Volume2 className="w-4 h-4 shrink-0" />
                          <span>음성</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleMarkStudying(studyPayload.topic.slug)}
                          className="inline-flex items-center justify-center gap-1 px-2 sm:px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-semibold bg-zinc-100 dark:bg-zinc-800/90 text-zinc-700 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-700 hover:border-emerald-500/50"
                        >
                          <CheckCircle2 className="w-4 h-4 shrink-0 text-zinc-400" />
                          <span>읽음</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(studyPayload.topic.slug, Math.max(2, studyPayload.document!.level))}
                          className="inline-flex items-center justify-center gap-1 px-2 sm:px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-bold bg-emerald-500 text-white hover:bg-emerald-400"
                        >
                          <ClipboardCheck className="w-4 h-4 shrink-0" />
                          <span>퀴즈</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleSaveForDesk(studyPayload.topic.slug, Math.max(3, studyPayload.document!.level))}
                          title="출퇴근 중 저장 → PC에서 집중 복습"
                          className="inline-flex items-center justify-center gap-1 px-2 sm:px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-semibold bg-zinc-100 dark:bg-zinc-800/90 text-zinc-700 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-700 hover:border-emerald-500/50"
                        >
                          <Bookmark className="w-4 h-4 shrink-0 text-zinc-400" />
                          <span>보관</span>
                        </button>
                      </div>

                      <MarkdownRenderer
                        content={studyPayload.document.body_markdown}
                        enableGlossary={true}
                        visualCards={studyPayload.document.level === 1}
                      />

                      {/* Recommended Educational YouTube Videos (Restrained Midnight Navy Rows) */}
                      {studyPayload.recommended_videos && studyPayload.recommended_videos.length > 0 && (
                        <div className="mt-5 p-3.5 rounded-2xl bg-zinc-50 dark:bg-zinc-950/60 border border-zinc-200 dark:border-zinc-800 space-y-2.5">
                          <div className="flex items-center gap-2">
                            <Youtube className="w-4 h-4 text-rose-400 shrink-0" />
                            <h3 className="text-sm font-bold">추천 유튜브</h3>
                          </div>
                          <div className="space-y-2">
                            {studyPayload.recommended_videos.map((vid) => (
                              <a
                                key={vid.url}
                                href={vid.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="flex items-center justify-between gap-2.5 p-3 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50 active:scale-[0.99] transition-all"
                              >
                                <div className="min-w-0 flex-1">
                                  <div className="flex items-center gap-1.5 text-[11px]">
                                    <span
                                      className={`font-semibold px-1.5 py-0.5 rounded ${
                                        vid.language === "ko"
                                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                          : "bg-zinc-200/80 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-300"
                                      }`}
                                    >
                                      {vid.language === "ko" ? "한글" : "ENG"}
                                    </span>
                                    <span className="text-zinc-500 truncate">{vid.channel}</span>
                                  </div>
                                  <div className="text-sm font-semibold leading-snug mt-1 line-clamp-2">
                                    {vid.title}
                                  </div>
                                </div>
                                <div
                                  className={`shrink-0 w-9 h-9 rounded-xl flex items-center justify-center ${
                                    vid.is_search_link
                                      ? "bg-zinc-100 dark:bg-zinc-800 text-zinc-500 dark:text-zinc-300"
                                      : "bg-zinc-100 dark:bg-zinc-800 text-rose-400"
                                  }`}
                                >
                                  {vid.is_search_link ? (
                                    <Search className="w-4 h-4" />
                                  ) : (
                                    <Play className="w-4 h-4 ml-0.5 fill-current" />
                                  )}
                                </div>
                              </a>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Compact 1-Line Optional Deep-Dive Button */}
                      {studyPayload.document.level < 3 && studyPayload.available_levels.includes(3) && (
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedLevel(3);
                            loadStudy(studyPayload.topic.slug, 3);
                          }}
                          className="mt-5 w-full px-4 py-3.5 rounded-2xl bg-zinc-50 dark:bg-zinc-950/70 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/60 flex items-center justify-between text-left"
                        >
                          <span className="text-xs sm:text-sm font-bold text-emerald-700 dark:text-emerald-300">
                            심화 교재 (Lv.3 수식 · 코드) 보기
                          </span>
                          <ChevronRight className="w-4 h-4 text-emerald-400" />
                        </button>
                      )}
                    </>
                  ) : (
                    <div className="p-6 text-center rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800">
                      <h3 className="text-base font-bold">{studyPayload.topic.name_ko}</h3>
                      <p className="text-xs text-zinc-500 mt-2">{studyPayload.topic.summary_ko}</p>
                      <div className="mt-4 p-3 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-xs text-left">
                        <div className="font-semibold text-emerald-400">핵심 학습 질문</div>
                        <p className="mt-1">{studyPayload.topic.key_question_ko}</p>
                      </div>
                      <p className="text-[11px] text-zinc-500 mt-4">
                        Wave 2 확장 커리큘럼 토픽입니다. 좌측에서 Wave 1(9개 정예 토픽, 33개 교재)을 바로 학습하실 수 있습니다.
                      </p>
                    </div>
                  )}
                </>
              ) : (
                <div className="text-xs text-zinc-500">Study 문서를 불러오는 중...</div>
              )}
            </section>

            {/* Mobile Accordion Toggle for Right Panel Extras */}
            <div className="lg:hidden">
              <button
                type="button"
                onClick={() => setMobileStudyExtrasOpen((v) => !v)}
                className="w-full min-h-[48px] px-4 rounded-2xl bg-white dark:bg-zinc-900/80 border border-zinc-200 dark:border-zinc-800 flex items-center justify-between text-sm font-bold"
              >
                <span>선수·후속 주제 및 원문 근거 ({studyPayload?.evidences.length ?? 0}건)</span>
                {mobileStudyExtrasOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
            </div>

            {/* Right Panel: Always visible on desktop, expandable on mobile */}
            <aside className={`${mobileStudyExtrasOpen ? "block" : "hidden"} lg:block lg:col-span-3 space-y-4`}>
              {studyPayload && (
                <>
                  {/* Prerequisite & Downstream Graph */}
                  <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                    <div className="flex items-center gap-1.5 text-xs font-bold mb-2">
                      <GitBranch className="w-3.5 h-3.5 text-emerald-400" /> 선수·후속 지식 그래프
                    </div>
                    {studyPayload.prerequisites.length > 0 && (
                      <div className="mb-3">
                        <div className="text-[10px] uppercase text-zinc-500 mb-1">선수 지식 (Prerequisites)</div>
                        <div className="space-y-1.5">
                          {studyPayload.prerequisites.map((p) => (
                            <button
                              key={`${p.slug}-${p.relation_type}`}
                              type="button"
                              onClick={() => {
                                setSelectedTopicSlug(p.slug);
                                setSelectedLevel(1);
                                loadStudy(p.slug, 1);
                              }}
                              className="w-full text-left p-2 rounded-lg bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50 text-[11px]"
                            >
                              <div className="font-semibold text-emerald-500">← {p.name_ko}</div>
                              <div className="text-[10px] text-zinc-500 mt-0.5">{p.rationale_ko}</div>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                    {studyPayload.downstream.length > 0 && (
                      <div>
                        <div className="text-[10px] uppercase text-zinc-500 mb-1">후속·응용 연결 (Downstream)</div>
                        <div className="space-y-1.5">
                          {studyPayload.downstream.map((d) => (
                            <button
                              key={`${d.slug}-${d.relation_type}`}
                              type="button"
                              onClick={() => {
                                setSelectedTopicSlug(d.slug);
                                setSelectedLevel(1);
                                loadStudy(d.slug, 1);
                              }}
                              className="w-full text-left p-2 rounded-lg bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 hover:border-sky-500/50 text-[11px]"
                            >
                              <div className="font-semibold text-sky-400">→ {d.name_ko}</div>
                              <div className="text-[10px] text-zinc-500 mt-0.5">{d.rationale_ko}</div>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Anchor Evidences */}
                  <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                    <div className="text-xs font-bold mb-2">원전 논문·근거 (Anchor Evidence)</div>
                    <div className="space-y-2.5">
                      {studyPayload.evidences.map((ev) => (
                        <div key={ev.id} className="p-2.5 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-[11px]">
                          <div className="flex items-center justify-between gap-1 mb-1">
                            <EvidenceBadge badge={ev.evidence_label} />
                            <a
                              href={ev.source_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-emerald-400 hover:underline inline-flex items-center gap-0.5"
                            >
                              원문 <ExternalLink className="w-3 h-3" />
                            </a>
                          </div>
                          <div className="font-mono text-[10px] text-zinc-400">{ev.source_locator}</div>
                          <p className="text-zinc-600 dark:text-zinc-300 mt-1">{ev.claim_text}</p>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Linked Recent Radar (Class A Auto-links) */}
                  {studyPayload.linked_radar.length > 0 && (
                    <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                      <div className="text-xs font-bold mb-2">최근 연결된 Radar 연구 (Class A)</div>
                      <div className="space-y-2">
                        {studyPayload.linked_radar.map((lr) => (
                          <a
                            key={lr.id}
                            href={lr.primary_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="block p-2 rounded-lg bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/40 text-[11px]"
                          >
                            <div className="font-medium line-clamp-2">{lr.title}</div>
                            <div className="text-[10px] text-zinc-500 mt-0.5 font-mono">
                              {lr.published_at.slice(0, 10)} · score {lr.importance_score}
                            </div>
                          </a>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Version History & 1-Click Rollback */}
                  {studyPayload.document && studyPayload.versions.length > 1 && (
                    <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-xs font-bold">버전 이력</span>
                        <button
                          type="button"
                          onClick={() => handleRevertDoc(studyPayload.document!.id)}
                          className="inline-flex items-center gap-1 text-[11px] text-rose-400 hover:underline"
                        >
                          <RotateCcw className="w-3 h-3" /> 이전 버전 롤백
                        </button>
                      </div>
                      <div className="space-y-1 text-[11px]">
                        {studyPayload.versions.map((v) => (
                          <div key={v.id} className="flex items-center justify-between font-mono text-zinc-500">
                            <span>v{v.version_num} ({v.change_type})</span>
                            <span>{v.approval_status}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </aside>
            </div>
          </div>
        )}

        {/* ================= ASSESSMENT & MASTERY TAB ================= */}
        {tab === "review" && (
          <div className="space-y-4 max-w-4xl mx-auto">
            {loadingQuiz && (
              <div className="p-6 rounded-2xl bg-white dark:bg-zinc-900 border border-emerald-500/40 text-center text-sm font-semibold text-emerald-500 animate-pulse">
                퀴즈 문항을 불러오는 중입니다...
              </div>
            )}

            {/* Active Online Quiz / Oral Exam Runner (C-2: Mobile 1-Question Stepper UX) */}
            {quizSession && (() => {
              const totalQ = quizSession.questions.length;
              const safeIdx = Math.min(quizStepIdx, Math.max(0, totalQ - 1));
              const answeredCount = quizSession.questions.filter((q) => Boolean((quizAnswers[q.id] || "").trim())).length;
              const visibleQuestions =
                quizFocusMode && totalQ > 1
                  ? [{ q: quizSession.questions[safeIdx], idx: safeIdx }]
                  : quizSession.questions.map((q, idx) => ({ q, idx }));
              const pct = Math.round(((safeIdx + 1) / Math.max(1, totalQ)) * 100);

              return (
                <div className="p-4 sm:p-5 rounded-2xl bg-white dark:bg-zinc-900 border-2 border-emerald-500/40 space-y-4">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <span className="text-[11px] font-mono text-emerald-500">
                        Lv.{quizSession.target_level} · 응답 {answeredCount}/{totalQ}
                      </span>
                      <h2 className="text-base font-bold leading-snug">{quizSession.topic_name_ko}</h2>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {totalQ > 1 && (
                        <button
                          type="button"
                          onClick={() => setQuizFocusMode((v) => !v)}
                          className="px-2.5 py-1.5 rounded-xl text-[11px] font-bold bg-zinc-100 dark:bg-zinc-800"
                        >
                          {quizFocusMode ? "전체 보기" : "한 문제씩"}
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setQuizSession(null)}
                        className="px-2.5 py-1.5 rounded-xl text-xs text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
                      >
                        닫기
                      </button>
                    </div>
                  </div>

                  {quizFocusMode && totalQ > 1 && (
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs font-mono text-zinc-500">
                        <span>문제 {safeIdx + 1} / {totalQ}</span>
                        <span>{pct}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-zinc-200 dark:bg-zinc-800 overflow-hidden">
                        <div
                          className="h-full bg-emerald-500 transition-all duration-300"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  )}

                  {visibleQuestions.map(({ q, idx }) => (
                    <div
                      key={q.id}
                      className="p-4 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 space-y-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-mono text-emerald-500 font-bold">
                          Q{idx + 1} · Lv.{q.level} · {q.question_type.toUpperCase()}
                        </span>
                        {(q.question_type === "oral" || q.question_type === "essay" || q.question_type === "calculation") && (
                          <button
                            type="button"
                            onClick={() => startSpeechDictation(q.id)}
                            className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] font-bold ${
                              recordingQId === q.id
                                ? "bg-rose-500 text-white animate-pulse"
                                : "bg-zinc-200 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-200"
                            }`}
                          >
                            {recordingQId === q.id ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                            {recordingQId === q.id ? "듣는 중..." : "음성 답변"}
                          </button>
                        )}
                      </div>
                      <p className="text-[16px] font-bold leading-relaxed">{q.prompt_ko}</p>

                      {q.options && q.options.length > 0 ? (
                        <div className="grid sm:grid-cols-2 gap-2.5">
                          {q.options.map((opt) => {
                            const selected = quizAnswers[q.id] === opt;
                            return (
                              <button
                                key={opt}
                                type="button"
                                onClick={() => setQuizAnswers((p) => ({ ...p, [q.id]: opt }))}
                                className={`text-left p-3.5 min-h-[52px] rounded-xl text-[15px] leading-snug border transition-colors ${
                                  selected
                                    ? "bg-emerald-500/20 border-emerald-500 text-emerald-700 dark:text-emerald-200 font-bold"
                                    : "bg-white dark:bg-zinc-900 border-zinc-200 dark:border-zinc-800 hover:border-zinc-500"
                                }`}
                              >
                                {opt}
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <textarea
                          rows={4}
                          value={quizAnswers[q.id] || ""}
                          onChange={(e) => setQuizAnswers((p) => ({ ...p, [q.id]: e.target.value }))}
                          placeholder="핵심 원리를 간단히 적거나 위 음성 버튼으로 말로 답하세요..."
                          className="w-full p-3.5 rounded-xl text-[15px] leading-relaxed bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-800"
                        />
                      )}
                    </div>
                  ))}

                  {quizFocusMode && totalQ > 1 ? (
                    <div className="grid grid-cols-2 gap-2.5 pt-1">
                      <button
                        type="button"
                        disabled={safeIdx === 0}
                        onClick={() => setQuizStepIdx((i) => Math.max(0, i - 1))}
                        className="min-h-[48px] rounded-xl text-sm font-bold bg-zinc-100 dark:bg-zinc-800 disabled:opacity-35"
                      >
                        ← 이전 문제
                      </button>
                      {safeIdx < totalQ - 1 ? (
                        <button
                          type="button"
                          onClick={() => setQuizStepIdx((i) => Math.min(totalQ - 1, i + 1))}
                          className="min-h-[48px] rounded-xl text-sm font-bold bg-emerald-500 text-white hover:bg-emerald-400"
                        >
                          다음 문제 →
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={handleSubmitQuiz}
                          className="min-h-[48px] inline-flex items-center justify-center gap-1.5 rounded-xl text-sm font-bold bg-emerald-500 text-white hover:bg-emerald-400"
                        >
                          <Send className="w-4 h-4" /> 채점하기
                        </button>
                      )}
                    </div>
                  ) : (
                    <div className="flex justify-end">
                      <button
                        type="button"
                        onClick={handleSubmitQuiz}
                        className="w-full sm:w-auto min-h-[48px] inline-flex items-center justify-center gap-1.5 px-5 py-2.5 rounded-xl text-sm font-bold bg-emerald-500 text-white hover:bg-emerald-400"
                      >
                        <Send className="w-4 h-4" /> 답안 제출 및 루브릭 채점
                      </button>
                    </div>
                  )}
                </div>
              );
            })()}

            {/* Graded Rubric Result with Dispute/Override */}
            {gradedResult && (
              <div className="p-5 rounded-2xl bg-white dark:bg-zinc-900 border border-emerald-500/40 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-base font-bold">
                      평가 결과: {gradedResult.total_score}점 ({gradedResult.passed ? "통과 ≥80%" : "보완 필요"})
                    </h3>
                    <p className="text-xs text-zinc-500">
                      현재 숙련도: <strong className="text-emerald-600 dark:text-emerald-400">{gradedResult.skill_state.current_state_ko}</strong> · 다음 간격 반복 복습:{" "}
                      <strong>{gradedResult.skill_state.next_review_in_days}일 후</strong>
                    </p>
                  </div>
                </div>
                <div className="space-y-3">
                  {gradedResult.attempts.map((a, i) => (
                    <div key={a.attempt_id} className="p-3.5 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-xs space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-bold">
                          문항 #{i + 1} · {a.score}점 (채점 신뢰도 {Math.round(a.confidence * 100)}%)
                        </span>
                        {a.score < 85 && (
                          <button
                            type="button"
                            onClick={() => handleOverrideScore(a.attempt_id)}
                            className="text-[11px] px-2.5 py-1 rounded-lg bg-amber-500/15 text-amber-400 border border-amber-500/30 hover:bg-amber-500/25"
                          >
                            채점 이의 제기 / 수동 점수 정정
                          </button>
                        )}
                      </div>
                      <p className="text-zinc-600 dark:text-zinc-300">{a.feedback_ko}</p>
                      {a.checkpoints.length > 0 && (
                        <div className="grid sm:grid-cols-2 gap-1.5 pt-1">
                          {a.checkpoints.map((cp) => (
                            <div
                              key={cp.id}
                              className={`px-2.5 py-1.5 rounded-lg border text-[11px] ${
                                cp.passed
                                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300"
                                  : "bg-rose-500/10 border-rose-500/30 text-rose-700 dark:text-rose-300"
                              }`}
                            >
                              {cp.passed ? "✓" : "✗"} {cp.concept} ({cp.weight}점)
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Offline Commute Quiz Deck (works with zero server connection) */}
            {isOffline && commutePack && commutePack.offline_quizzes.length > 0 && (
              <div className="p-5 rounded-2xl bg-white dark:bg-zinc-900 border border-amber-500/40 space-y-3">
                <h3 className="text-sm font-bold text-amber-400">오프라인 출퇴근 퀴즈 덱 (PC 재연결 시 자동 동기화)</h3>
                {commutePack.offline_quizzes.slice(0, 6).map((oq) => (
                  <div key={oq.question_id} className="p-3 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 space-y-2 text-xs">
                    <div className="text-[10px] font-mono text-zinc-500 dark:text-zinc-400">
                      {oq.topic_name_ko} · Lv.{oq.level}
                    </div>
                    <p className="font-medium">{oq.prompt_ko}</p>
                    <div className="flex flex-wrap gap-1.5">
                      {oq.options.map((opt) => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => handleOfflineQuizCheck(oq, opt.slice(0, 1))}
                          className="px-2.5 py-1.5 rounded-lg bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-700 hover:border-emerald-500 text-left"
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                    {offlineQuizFeedback[oq.question_id] && (
                      <div className="p-2 rounded bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 text-[11px]">
                        {offlineQuizFeedback[oq.question_id]}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Collapsible Sandboxed Python Coding Challenge Lab (Compact 1-Line Bar) */}
            {challenges.length > 0 && (
              <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/80 border border-zinc-200 dark:border-zinc-800 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Terminal className="w-4 h-4 text-emerald-500" />
                    <h2 className="text-sm font-bold">Python 코딩 랩 ({challenges.length})</h2>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowCodingLab((v) => !v)}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl text-xs font-semibold bg-zinc-100 dark:bg-zinc-800"
                  >
                    {showCodingLab ? (
                      <>
                        <ChevronUp className="w-3.5 h-3.5" /> 접기
                      </>
                    ) : (
                      <>
                        <ChevronDown className="w-3.5 h-3.5" /> 열기
                      </>
                    )}
                  </button>
                </div>

                {showCodingLab && (
                  <>
                    <div className="flex flex-wrap gap-1.5">
                  {challenges.map((c) => {
                    const active = c.slug === selectedChallengeSlug;
                    return (
                      <button
                        key={c.slug}
                        type="button"
                        onClick={() => {
                          setSelectedChallengeSlug(c.slug);
                          setCodeRunResult(null);
                        }}
                        className={`px-3 py-1.5 rounded-xl text-xs font-medium border transition-colors ${
                          active
                            ? "bg-emerald-500 text-white border-emerald-400 font-bold"
                            : "bg-zinc-100 dark:bg-zinc-950 border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/50"
                        }`}
                      >
                        <Code2 className="w-3.5 h-3.5 inline mr-1 -mt-0.5" />
                        {c.slug}
                      </button>
                    );
                  })}
                </div>

                {(() => {
                  const activeChal = challenges.find((c) => c.slug === selectedChallengeSlug) || challenges[0];
                  if (!activeChal) return null;
                  return (
                    <div className="grid lg:grid-cols-12 gap-4">
                      <div className="lg:col-span-7 space-y-2.5">
                        <div className="p-3 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-bold">{activeChal.title_ko}</span>
                            <button
                              type="button"
                              onClick={() => {
                                setSelectedTopicSlug(activeChal.topic_slug);
                                loadStudy(activeChal.topic_slug, 3);
                                setTab("study");
                              }}
                              className="text-[10px] font-mono text-emerald-400 hover:underline"
                            >
                              #{activeChal.topic_slug} 교재 보기 →
                            </button>
                          </div>
                          <p className="text-xs text-zinc-600 dark:text-zinc-300 mt-1.5 leading-relaxed">
                            {activeChal.description_ko}
                          </p>
                        </div>

                        <textarea
                          rows={12}
                          spellCheck={false}
                          value={challengeCodeMap[activeChal.slug] ?? activeChal.starter_code}
                          onChange={(e) =>
                            setChallengeCodeMap((prev) => ({ ...prev, [activeChal.slug]: e.target.value }))
                          }
                          className="w-full p-3.5 rounded-xl font-mono text-xs bg-zinc-950 text-emerald-100 border border-zinc-800 focus:outline-none focus:border-emerald-500 leading-relaxed"
                        />

                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <button
                            type="button"
                            onClick={() =>
                              setChallengeCodeMap((prev) => ({ ...prev, [activeChal.slug]: activeChal.starter_code }))
                            }
                            className="px-3 py-1.5 rounded-lg text-xs bg-zinc-100 dark:bg-zinc-800 hover:bg-zinc-200 dark:hover:bg-zinc-700"
                          >
                            초기 템플릿 복원
                          </button>
                          <button
                            type="button"
                            disabled={runningCode || isOffline}
                            onClick={handleRunCodingChallenge}
                            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-bold bg-emerald-500 text-white hover:bg-emerald-400 disabled:opacity-40"
                          >
                            <Play className="w-3.5 h-3.5" />
                            {runningCode ? "샌드박스 채점 중..." : "샌드박스 단위 테스트 실행"}
                          </button>
                        </div>
                      </div>

                      <div className="lg:col-span-5 p-4 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold">샌드박스 실행 결과</span>
                          {codeRunResult && (
                            <span
                              className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
                                codeRunResult.passed
                                  ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-500/30"
                                  : "bg-rose-500/15 text-rose-700 dark:text-rose-400 border-rose-500/30"
                              }`}
                            >
                              {codeRunResult.passed ? "ALL PASSED" : "FAILED"} · {codeRunResult.elapsed_ms}ms
                            </span>
                          )}
                        </div>

                        {!codeRunResult ? (
                          <div className="text-xs text-zinc-500 py-8 text-center">
                            왼쪽 에디터에서 알고리즘을 구현한 뒤 &apos;샌드박스 단위 테스트 실행&apos;을 누르세요.
                          </div>
                        ) : (
                          <div className="space-y-2.5 text-xs">
                            <div
                              className={`p-2.5 rounded-lg border text-[11px] font-mono ${
                                codeRunResult.security_check.allowed
                                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300"
                                  : "bg-rose-500/10 border-rose-500/30 text-rose-700 dark:text-rose-300"
                              }`}
                            >
                              AST 보안 검사: {codeRunResult.security_check.reason}
                            </div>

                            {codeRunResult.error && (
                              <div className="p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300 font-mono text-[11px]">
                                {codeRunResult.error}
                              </div>
                            )}

                            <div className="space-y-1.5">
                              {codeRunResult.test_results.map((tr) => (
                                <div
                                  key={tr.name}
                                  className={`p-2 rounded-lg border text-[11px] ${
                                    tr.passed
                                      ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-200"
                                      : "bg-rose-500/10 border-rose-500/30 text-rose-700 dark:text-rose-200"
                                  }`}
                                >
                                  <div className="font-mono font-semibold">
                                    {tr.passed ? "✓" : "✗"} {tr.name}
                                  </div>
                                  <div className="text-[10px] opacity-80 font-mono mt-0.5 break-all">{tr.detail}</div>
                                </div>
                              ))}
                            </div>

                            {codeRunResult.mastery_update && (
                              <div className="p-2.5 rounded-lg bg-blue-500/15 border border-blue-500/30 text-blue-300 text-[11px]">
                                ADR-0004 숙련도 갱신 완료: <strong>{codeRunResult.mastery_update.current_state_ko || codeRunResult.mastery_update.current_state}</strong>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })()}
                  </>
                )}
              </div>
            )}

            {/* A-5: Saved for Desk Queue (Commute -> Desktop deep study handoff) */}
            {deskQueue.length > 0 && (
              <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/80 border border-amber-500/30 space-y-2.5">
                <div className="flex items-center gap-2">
                  <Bookmark className="w-4 h-4 text-amber-500" />
                  <h2 className="text-sm font-bold">데스크톱 복습함 ({deskQueue.length})</h2>
                </div>
                <div className="divide-y divide-zinc-100 dark:divide-zinc-800">
                  {deskQueue.map((item) => (
                    <div key={item.id} className="py-2.5 flex items-center justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-xs font-bold truncate">
                          <span className="font-mono text-amber-500 mr-1.5">{item.module_code}</span>
                          {item.topic_name_ko}
                        </div>
                        <div className="text-[11px] text-zinc-500 truncate">{item.note_ko}</div>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedTopicSlug(item.topic_slug);
                            setSelectedLevel(item.level);
                            loadStudy(item.topic_slug, item.level);
                            setTab("study");
                          }}
                          className="px-2.5 py-1 rounded-lg text-xs font-bold bg-emerald-500/15 text-emerald-600 dark:text-emerald-300"
                        >
                          열기
                        </button>
                        <button
                          type="button"
                          onClick={() => handleCompleteDeskTask(item.id)}
                          className="px-2.5 py-1 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-300"
                        >
                          완료
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Screen-2 Style SVG Donut Analytics Card (Curriculum Breakdown) */}
            {topics.length > 0 && (() => {
              const total = topics.length;
              const slices = HOME_SECTORS.map((sec) => {
                const secCodes: readonly string[] = sec.codes;
                const count = topics.filter((t) => secCodes.includes(t.domain_code)).length;
                return { ...sec, count, pct: Math.round((count / total) * 100) };
              });
              const r = 52;
              const circ = 2 * Math.PI * r;
              let offset = 0;
              return (
                <div className="rounded-3xl bg-white dark:bg-zinc-900 border border-zinc-200/60 dark:border-zinc-800 shadow-[0_2px_12px_rgba(15,23,42,0.04)] p-4 sm:p-5">
                  <div className="flex items-center justify-between mb-3">
                    <h2 className="text-[15px] font-extrabold text-[#191f28] dark:text-white">분야별 커리큘럼 분석</h2>
                    <span className="text-xs font-mono text-zinc-400 tabular-nums">{total}토픽 · {dashboard?.counts.questions ?? 182}문항</span>
                  </div>
                  <div className="flex flex-col sm:flex-row items-center gap-5">
                    <div className="relative w-36 h-36 shrink-0 flex items-center justify-center">
                      <svg viewBox="0 0 140 140" className="w-full h-full -rotate-90">
                        <circle cx="70" cy="70" r={r} fill="none" stroke="currentColor" strokeWidth="18" className="text-zinc-100 dark:text-zinc-800" />
                        {slices.map((s) => {
                          const segLen = (s.count / total) * circ;
                          const curOffset = offset;
                          offset += segLen;
                          return (
                            <circle
                              key={s.id}
                              cx="70"
                              cy="70"
                              r={r}
                              fill="none"
                              stroke={s.color}
                              strokeWidth="18"
                              strokeDasharray={`${Math.max(0, segLen - 1.5)} ${circ}`}
                              strokeDashoffset={-curOffset}
                            />
                          );
                        })}
                      </svg>
                      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
                        <span className="text-[11px] text-zinc-400">전체</span>
                        <span className="text-base font-extrabold tabular-nums text-[#191f28] dark:text-white">{total}토픽</span>
                      </div>
                    </div>
                    <div className="flex-1 w-full space-y-2">
                      {slices.map((s) => (
                        <div key={s.id} className="flex items-center justify-between text-xs">
                          <span className="inline-flex items-center gap-2 font-semibold text-[#333d4b] dark:text-zinc-200">
                            <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: s.color }} />
                            {s.title}
                          </span>
                          <span className="font-mono font-bold tabular-nums text-[#191f28] dark:text-zinc-100">
                            {s.pct}% <span className="text-zinc-400 font-normal">({s.count})</span>
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })()}

            {/* Compact Mastery & Quiz List */}
            <div className="rounded-2xl bg-white dark:bg-zinc-900/80 border border-zinc-200 dark:border-zinc-800 overflow-hidden">
              <div className="p-3.5 border-b border-zinc-100 dark:border-zinc-800 flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-bold">퀴즈 · 숙련도 ({topics.length})</h2>
                <div className="flex items-center gap-1 overflow-x-auto no-scrollbar">
                  {(
                    [
                      ["all", "전체"],
                      ["0", "Basic"],
                      ["1", "핵심"],
                      ["2", "확장"],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => setMasteryWaveFilter(val)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-semibold ${
                        masteryWaveFilter === val
                          ? "bg-emerald-500 text-white"
                          : "bg-zinc-100 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-zinc-500"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="divide-y divide-zinc-100 dark:divide-zinc-800/80">
                {topics
                  .filter((t) => masteryWaveFilter === "all" || String(t.seed_wave) === masteryWaveFilter)
                  .map((t) => (
                    <div
                      key={t.slug}
                      className="px-3.5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                    >
                      <div className="min-w-0 flex items-center gap-2">
                        <span className="shrink-0 w-8 text-center text-[11px] font-mono font-bold py-0.5 rounded-lg bg-zinc-100 dark:bg-zinc-800 text-emerald-600 dark:text-emerald-300">
                          {t.module_code}
                        </span>
                        <span className="text-sm font-semibold truncate">{t.name_ko}</span>
                        <span
                          className={`shrink-0 text-[10px] px-1.5 py-0.5 rounded-full border ${
                            MASTERY_BADGE_STYLES[t.mastery_state] || MASTERY_BADGE_STYLES.unstarted
                          }`}
                        >
                          {t.mastery_state_ko}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0 pl-10 sm:pl-0">
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(t.slug, 2)}
                          className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25"
                        >
                          퀴즈
                        </button>
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(t.slug, 3, "oral")}
                          className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-700"
                        >
                          구술
                        </button>
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(t.slug, 4)}
                          className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-700"
                        >
                          실전
                        </button>
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        )}

        {/* ================= INSIGHTS, FRONTIER TRACKER & CLASS B DIFFS TAB ================= */}
        {tab === "insights" && (
          <div className="space-y-5 max-w-6xl mx-auto">
            {/* A-2: Frontier Model Technical Report Tracker (Bidirectional Study Links) */}
            {frontierModels.length > 0 && (
              <div className="p-4 sm:p-5 rounded-2xl bg-white dark:bg-zinc-900/80 border border-zinc-200 dark:border-zinc-800 space-y-3.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-emerald-500" />
                    <h2 className="text-sm sm:text-base font-bold">프론티어 모델 기술 보고서 비교 ({frontierModels.length})</h2>
                  </div>
                  <span className="text-[11px] text-zinc-500">기법 클릭 → Study 교재 직행</span>
                </div>
                <div className="grid md:grid-cols-2 gap-3">
                  {frontierModels.map((fm) => (
                    <div
                      key={fm.slug}
                      className="p-3.5 rounded-2xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 space-y-2.5"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="flex flex-wrap items-center gap-1.5 mb-1">
                            <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-600 dark:text-emerald-300">
                              {fm.lab}
                            </span>
                            <EvidenceBadge badge={fm.evidence_label} />
                            <span className="text-[10px] font-mono text-zinc-500">{fm.release_window}</span>
                          </div>
                          <a
                            href={fm.report_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="text-sm font-extrabold hover:text-emerald-400 inline-flex items-center gap-1"
                          >
                            {fm.model_name} <ExternalLink className="w-3.5 h-3.5 opacity-60" />
                          </a>
                          <div className="text-[11px] font-mono text-zinc-500 mt-0.5">
                            {fm.params_summary} · {fm.context_length}
                          </div>
                        </div>
                      </div>
                      <p className="text-xs text-zinc-700 dark:text-zinc-300 leading-relaxed">
                        {fm.architecture_highlights_ko}
                      </p>
                      <p className="text-[11px] text-zinc-500 dark:text-zinc-400 leading-relaxed">
                        <strong className="text-zinc-700 dark:text-zinc-200">사후학습:</strong> {fm.post_training_ko}
                      </p>
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {fm.techniques.map((tech) => (
                          <button
                            key={`${fm.slug}-${tech.topic_slug}`}
                            type="button"
                            onClick={() => {
                              setSelectedTopicSlug(tech.topic_slug);
                              setSelectedLevel(1);
                              loadStudy(tech.topic_slug, 1);
                              setTab("study");
                              window.scrollTo({ top: 0, behavior: "smooth" });
                            }}
                            className="text-[11px] font-semibold px-2.5 py-1 rounded-lg bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-700 hover:border-emerald-500 text-emerald-600 dark:text-emerald-300"
                          >
                            {tech.module_code ? `${tech.module_code} · ` : ""}{tech.label} →
                          </button>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="grid lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 p-5 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
              <h2 className="text-sm font-bold mb-3">Weekly Research Digest (정규화 비교 리포트)</h2>
              <MarkdownRenderer content={insights.latest_weekly?.body_markdown || "주간 리포트 준비 중..."} />
            </div>

            <div className="lg:col-span-5 p-5 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800 space-y-4">
              <div>
                <h2 className="text-sm font-bold">Class B Living Knowledge 승인 대기 Diff</h2>
                <p className="text-xs text-zinc-500">
                  신규 Radar 논문으로 제안된 Study 문서 수정안은 Diff 검토 후 1-Click 승인해야 본문에 반영됩니다.
                </p>
              </div>
              {pendingDrafts.length === 0 ? (
                <div className="p-4 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-xs text-zinc-500">
                  현재 대기 중인 Class B Diff가 없습니다. Radar 탭에서 항목의 &apos;반영 제안&apos; 버튼을 눌러 생성해 볼 수 있습니다.
                </div>
              ) : (
                pendingDrafts.map((d) => (
                  <div key={d.draft_version_id} className="p-3.5 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-amber-500/30 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold">
                        {d.topic_name_ko} (Lv.{d.level} · v{d.version_num})
                      </span>
                      <button
                        type="button"
                        onClick={() => handleApproveDraft(d.draft_version_id)}
                        className="px-3 py-1 rounded-lg text-xs font-bold bg-emerald-500 text-white hover:bg-emerald-400"
                      >
                        1-Click 승인
                      </button>
                    </div>
                    <div className="text-[11px] text-zinc-400">{d.change_reason}</div>
                    <pre className="p-2.5 rounded-lg bg-zinc-900 text-[11px] font-mono overflow-x-auto max-h-48 text-emerald-300">
                      {d.diff_unified}
                    </pre>
                  </div>
                ))
              )}
            </div>
            </div>
          </div>
        )}

        {/* ================= PORTFOLIO CLASS C TAB ================= */}
        {tab === "portfolio" && (
          <div className="max-w-3xl mx-auto p-6 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800 space-y-5">
            <div>
              <span className="text-[11px] font-mono text-emerald-400">ADR-0004 & ADR-0005 · Class C Governance</span>
              <h2 className="text-lg font-bold mt-0.5">Public GitHub & Notion 포트폴리오 발행 센터</h2>
              <p className="text-xs text-zinc-500 mt-1">
                미검토 AI 초안(`knowledge/drafts/`)은 Git에서 원천 차단됩니다. 본인이 수식·코드·실험을 직접 검토하고 검증 코멘트를 작성한 문서만 `knowledge/public/`으로 승격하거나 Notion Markdown으로 내보낼 수 있습니다.
              </p>
            </div>

            <div className="p-3.5 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-xs">
              현재 선택된 문서:{" "}
              <strong>
                {studyPayload?.document
                  ? `${studyPayload.document.title} (Lv.${studyPayload.document.level})`
                  : "Study 탭에서 문서를 선택하세요"}
              </strong>
            </div>

            <div className="space-y-2">
              <label className="text-xs font-semibold block">나의 직접 검증 코멘트 및 실무 관찰 (Class C 필수, 10자 이상)</label>
              <textarea
                rows={4}
                value={portfolioCommentary}
                onChange={(e) => setPortfolioCommentary(e.target.value)}
                placeholder="예: DeepSeek-V2 Section 2.1.2 행렬 흡수 수식을 직접 PyTorch로 검증해 MHA 대비 KV 메모리 98% 절감을 재확인함..."
                className="w-full p-3 rounded-xl text-xs bg-zinc-50 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-800"
              />
            </div>

            <div className="space-y-2 text-xs">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={humanVerifiedCheck}
                  onChange={(e) => setHumanVerifiedCheck(e.target.checked)}
                />
                <span>본 문서의 수식·코드·원문 근거를 직접 검토했으며 Public 저장소(`knowledge/public/`) 공개에 동의합니다.</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={reproducedCheck}
                  onChange={(e) => setReproducedCheck(e.target.checked)}
                />
                <span>본 기법의 코드/실험을 로컬에서 직접 실행·재현했습니다 (`experiment_reproduced: true`).</span>
              </label>
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={handleExportNotion}
                className="px-4 py-2.5 rounded-xl text-xs font-semibold bg-zinc-200 dark:bg-zinc-800 hover:bg-zinc-300 dark:hover:bg-zinc-700"
              >
                Notion Markdown 복사
              </button>
              <button
                type="button"
                disabled={publishingNotion || isOffline}
                onClick={handlePublishNotionApi}
                className="px-4 py-2.5 rounded-xl text-xs font-bold bg-sky-500 text-white hover:bg-sky-600 disabled:opacity-40"
              >
                {publishingNotion ? "Notion 발행 중..." : "Notion API 직접 발행"}
              </button>
              <button
                type="button"
                onClick={handlePromoteClassC}
                className="px-4 py-2.5 rounded-xl text-xs font-bold bg-emerald-500 text-white hover:bg-emerald-400"
              >
                Class C → knowledge/public/ 승격
              </button>
              <button
                type="button"
                disabled={buildingMirror || isOffline}
                onClick={handleBuildStaticMirror}
                className="px-4 py-2.5 rounded-xl text-xs font-semibold bg-violet-500/15 text-violet-600 dark:text-violet-300 border border-violet-500/30 disabled:opacity-40"
              >
                {buildingMirror ? "미러 생성 중..." : "정적 클라우드 미러 생성 (PC OFF용)"}
              </button>
            </div>

            {notionExportOutput && (
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs font-semibold">
                  <span>Notion-Ready Markdown Bundle</span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(notionExportOutput);
                      showToast("Notion Markdown이 클립보드에 복사되었습니다!");
                    }}
                    className="text-emerald-400 hover:underline"
                  >
                    전체 복사
                  </button>
                </div>
                <textarea
                  readOnly
                  rows={10}
                  value={notionExportOutput}
                  className="w-full p-3 rounded-xl text-[11px] font-mono bg-zinc-950 text-zinc-200 border border-zinc-800"
                />
              </div>
            )}
          </div>
        )}
      </main>

      {/* Mobile Bottom-Sheet 24-Topic Picker Modal */}
      {mobileTopicPickerOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-end justify-center lg:hidden"
          onClick={() => setMobileTopicPickerOpen(false)}
        >
          <div
            className="w-full max-h-[85vh] rounded-t-3xl bg-white dark:bg-zinc-950 border-t border-zinc-200 dark:border-zinc-800 flex flex-col overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="p-4 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Layers className="w-5 h-5 text-emerald-500" />
                <h2 className="text-base font-bold">학습 주제 선택 ({topics.length}개)</h2>
              </div>
              <button
                type="button"
                onClick={() => setMobileTopicPickerOpen(false)}
                className="p-2 rounded-xl hover:bg-zinc-200 dark:hover:bg-zinc-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-3 border-b border-zinc-200 dark:border-zinc-800">
              <div className="relative">
                <Search className="w-4 h-4 text-zinc-400 absolute left-3.5 top-3.5" />
                <input
                  type="text"
                  value={mobileTopicSearch}
                  onChange={(e) => setMobileTopicSearch(e.target.value)}
                  placeholder="주제 검색 (예: RAG, 양자화, 메모리, 보안, GPU...)"
                  className="w-full pl-10 pr-3 py-2.5 min-h-[44px] rounded-xl text-sm bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800"
                />
              </div>
            </div>
            <div className="p-4 overflow-y-auto space-y-5 pb-8">
              {Object.entries(domainsGrouped).map(([domain, domainTopics]) => {
                const filtered = domainTopics.filter((t) => {
                  if (!mobileTopicSearch.trim()) return true;
                  const q = mobileTopicSearch.toLowerCase();
                  return t.name_ko.toLowerCase().includes(q) || t.slug.toLowerCase().includes(q);
                });
                if (filtered.length === 0) return null;
                return (
                  <div key={domain} className="space-y-2">
                    <div className="text-xs font-bold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
                      {domain}
                    </div>
                    <div className="space-y-2">
                      {filtered.map((t) => {
                        const active = t.slug === selectedTopicSlug;
                        return (
                          <button
                            key={t.slug}
                            type="button"
                            onClick={() => {
                              setSelectedTopicSlug(t.slug);
                              const bestLv = t.available_levels.includes(1) ? 1 : t.available_levels[0] || 1;
                              setSelectedLevel(bestLv);
                              loadStudy(t.slug, bestLv);
                              setMobileTopicPickerOpen(false);
                              window.scrollTo({ top: 0, behavior: "smooth" });
                            }}
                            className={`w-full text-left p-3.5 min-h-[56px] rounded-2xl border transition-colors ${
                              active
                                ? "bg-emerald-500/15 border-emerald-500 text-emerald-700 dark:text-emerald-200"
                                : "bg-zinc-50 dark:bg-zinc-900 border-zinc-200 dark:border-zinc-800"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-mono text-zinc-500">
                                {t.module_code} {t.is_flagship ? "★ 추천" : ""}
                              </span>
                              <span
                                className={`text-xs px-2 py-0.5 rounded-full border ${
                                  MASTERY_BADGE_STYLES[t.mastery_state] || MASTERY_BADGE_STYLES.unstarted
                                }`}
                              >
                                {t.mastery_state_ko}
                              </span>
                            </div>
                            <div className="text-[15px] font-bold mt-1 leading-snug">{t.name_ko}</div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Searchable Plain-Korean AI Glossary Modal Drawer */}
      {glossaryOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-end sm:items-center justify-center p-0 sm:p-4"
          onClick={() => setGlossaryOpen(false)}
        >
          <div
            className="w-full sm:max-w-2xl max-h-[82vh] rounded-t-3xl sm:rounded-2xl bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 flex flex-col overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="p-4 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <BookMarked className="w-4 h-4 text-emerald-500" />
                <h2 className="text-sm font-bold">쉬운 AI 용어 사전 ({AI_GLOSSARY.length}개 핵심 단어)</h2>
              </div>
              <button
                type="button"
                onClick={() => setGlossaryOpen(false)}
                className="p-1.5 rounded-lg hover:bg-zinc-200 dark:hover:bg-zinc-800"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-3 border-b border-zinc-200 dark:border-zinc-800">
              <div className="relative">
                <Search className="w-4 h-4 text-zinc-400 absolute left-3 top-2.5" />
                <input
                  type="text"
                  value={glossaryQuery}
                  onChange={(e) => setGlossaryQuery(e.target.value)}
                  placeholder="모르는 단어 검색 (예: KV 캐시, RAG, LoRA, 양자화, MCP...)"
                  className="w-full pl-9 pr-3 py-2 rounded-xl text-xs bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800"
                />
              </div>
            </div>
            <div className="p-4 overflow-y-auto space-y-2.5">
              {AI_GLOSSARY.filter((g) => {
                if (!glossaryQuery.trim()) return true;
                const q = glossaryQuery.toLowerCase();
                return (
                  g.label.toLowerCase().includes(q) ||
                  g.shortKo.toLowerCase().includes(q) ||
                  g.aliases.some((a) => a.toLowerCase().includes(q))
                );
              }).map((g) => (
                <div
                  key={g.key}
                  className="p-3 rounded-xl bg-zinc-50 dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800 space-y-1.5"
                >
                  <div className="text-xs font-bold text-emerald-600 dark:text-emerald-400">{g.label}</div>
                  <p className="text-xs text-zinc-700 dark:text-zinc-200 leading-relaxed">{g.shortKo}</p>
                  <div className="text-[11px] text-sky-700 dark:text-sky-300 bg-sky-500/10 px-2.5 py-1.5 rounded-lg">
                    💡 <strong>쉬운 비유:</strong> {g.analogyKo}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* A-1: Mobile More Menu Sheet (Direct Access to Insights/Frontier/Diffs/Portfolio/Desk/Authors) */}
      {mobileMoreOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-end justify-center lg:hidden"
          onClick={() => setMobileMoreOpen(false)}
        >
          <div
            className="w-full rounded-t-3xl bg-white dark:bg-zinc-950 border-t border-zinc-200 dark:border-zinc-800 p-4 pb-8 space-y-2.5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-1 pb-1">
              <span className="text-sm font-extrabold">전체 메뉴</span>
              <button
                type="button"
                onClick={() => setMobileMoreOpen(false)}
                className="p-1.5 rounded-xl hover:bg-zinc-200 dark:hover:bg-zinc-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            {[
              {
                label: "프론티어 모델 비교 & 주간 정리",
                badge: pendingDrafts.length > 0 ? `Diff ${pendingDrafts.length}` : `${frontierModels.length}모델`,
                icon: FileDiff,
                action: () => setTab("insights"),
              },
              {
                label: "내 노트 공개 (GitHub · Notion API)",
                badge: "Class C",
                icon: ShieldCheck,
                action: () => setTab("portfolio"),
              },
              {
                label: "데스크톱 복습함 (Saved for Desk)",
                badge: `${deskQueue.length}건`,
                icon: Bookmark,
                action: () => setTab("review"),
              },
              {
                label: "관심 연구자 추적 (ORCID / OpenAlex)",
                badge: `${trackedAuthors.length}명`,
                icon: Users,
                action: () => {
                  setAuthorPanelOpen(true);
                  setTab("radar");
                },
              },
              {
                label: "쉬운 AI 용어 사전",
                badge: `${AI_GLOSSARY.length}개`,
                icon: BookMarked,
                action: () => setGlossaryOpen(true),
              },
            ].map((row) => {
              const RowIcon = row.icon;
              return (
                <button
                  key={row.label}
                  type="button"
                  onClick={() => {
                    setMobileMoreOpen(false);
                    row.action();
                    window.scrollTo({ top: 0, behavior: "smooth" });
                  }}
                  className="w-full px-3.5 py-3.5 min-h-[52px] rounded-2xl bg-zinc-50 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 flex items-center justify-between text-left active:scale-[0.99]"
                >
                  <span className="inline-flex items-center gap-2.5 text-sm font-bold">
                    <RowIcon className="w-4 h-4 text-emerald-500" />
                    {row.label}
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-xs font-mono text-zinc-500">
                    {row.badge}
                    <ChevronRight className="w-4 h-4" />
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Mobile Bottom 5-Tab Bar (Clean Fintech Light-First Surface + Safe Area) */}
      <nav className="lg:hidden fixed bottom-0 inset-x-0 z-40 atlas-safe-bottom border-t border-zinc-200/70 dark:border-zinc-800 bg-white/95 dark:bg-zinc-950/95 backdrop-blur-md shadow-[0_-4px_20px_rgba(15,23,42,0.04)] grid grid-cols-5">
        {(
          [
            ["home", "홈", Home],
            ["study", "학습", BookOpen],
            ["radar", "뉴스", Radar],
            ["review", "퀴즈", Award],
          ] as const
        ).map(([id, label, Icon]) => {
          const active = tab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`relative flex flex-col items-center justify-center py-2.5 text-[11px] font-semibold transition-colors ${
                active ? "text-emerald-600 dark:text-emerald-400" : "text-zinc-500 dark:text-zinc-400"
              }`}
            >
              {active && <span className="absolute top-0 inset-x-3 h-[2px] rounded-full bg-emerald-500" />}
              <Icon className="w-5 h-5 mb-0.5" />
              {label}
            </button>
          );
        })}
        <button
          type="button"
          onClick={() => setMobileMoreOpen(true)}
          className={`relative flex flex-col items-center justify-center py-2.5 text-[11px] font-semibold transition-colors ${
            tab === "insights" || tab === "portfolio" || mobileMoreOpen
              ? "text-emerald-600 dark:text-emerald-400"
              : "text-zinc-500 dark:text-zinc-400"
          }`}
        >
          {(tab === "insights" || tab === "portfolio" || mobileMoreOpen) && (
            <span className="absolute top-0 inset-x-3 h-[2px] rounded-full bg-emerald-500" />
          )}
          <Menu className="w-5 h-5 mb-0.5" />
          더보기
          {pendingDrafts.length > 0 && (
            <span className="absolute top-1.5 right-3 w-2 h-2 rounded-full bg-emerald-500" />
          )}
        </button>
      </nav>
    </div>
  );
}
