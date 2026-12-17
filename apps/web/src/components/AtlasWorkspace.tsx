"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Award,
  BookMarked,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardCheck,
  Code2,
  Database,
  ExternalLink,
  FileDiff,
  Filter,
  GitBranch,
  Home,
  Layers,
  Lightbulb,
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
  ShieldCheck,
  Sparkles,
  Sun,
  Terminal,
  Type,
  Volume2,
  X,
  Youtube,
} from "lucide-react";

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

const LEVEL_LABELS_KO: Record<number, string> = {
  1: "Lv.1 쉬운 그림·비유",
  2: "Lv.2 핵심 개념",
  3: "Lv.3 심화(수식·코드)",
  4: "Lv.4 실전 설계",
  5: "Lv.5 연구·논문",
};

export default function AtlasWorkspace() {
  const [tab, setTab] = useState<TabId>("home");
  const [darkMode, setDarkMode] = useState(true);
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
  const [quizAnswers, setQuizAnswers] = useState<Record<number, string>>({});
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
      const [dashRes, topicsRes, radarRes, insRes, draftRes, graphRes, chalRes] = await Promise.all([
        fetch("/api/v1/dashboard"),
        fetch("/api/v1/topics"),
        fetch("/api/v1/radar?limit=60"),
        fetch("/api/v1/insights"),
        fetch("/api/v1/study/drafts/pending"),
        fetch("/api/v1/topics/graph"),
        fetch("/api/v1/coding-challenges"),
      ]);
      if (!dashRes.ok) throw new Error("API unavailable");
      const dash = (await dashRes.json()) as DashboardData;
      const topData = await topicsRes.json();
      const radData = await radarRes.json();
      const insData = await insRes.json();
      const drData = await draftRes.json();
      const graphData = graphRes.ok ? ((await graphRes.json()) as TopicGraphPayload) : null;
      const chalData = chalRes.ok ? await chalRes.json() : { challenges: [] };

      setIsOffline(false);
      setDashboard(dash);
      setTopics(topData.topics || []);
      setRadarItems(radData.items || []);
      setInsights(insData);
      setPendingDrafts(drData.drafts || []);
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
    setTab("review");
    try {
      const res = await fetch("/api/v1/assessments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic_slug: slug, target_level: level, mode }),
      });
      if (!res.ok) throw new Error("quiz_err");
      const data = (await res.json()) as QuizSessionState;
      setQuizSession(data);
    } catch {
      showToast("오프라인 모드에서는 아래 오프라인 퀴즈 덱을 사용하세요.");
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
      await refreshAllOnline();
      await loadStudy(selectedTopicSlug, selectedLevel);
      showToast(`채점 완료: ${data.total_score}점 (${data.skill_state.current_state_ko})`);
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

  const filteredRadar = useMemo(() => {
    return radarItems.filter((it) => {
      if (radarTypeFilter && it.item_type !== radarTypeFilter) return false;
      if (radarQuery.trim()) {
        const q = radarQuery.toLowerCase();
        return (
          it.title.toLowerCase().includes(q) ||
          it.summary_ko.toLowerCase().includes(q) ||
          it.core_mechanism.toLowerCase().includes(q)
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
    <div className="min-h-screen flex flex-col pb-24 lg:pb-8">
      {/* Persistent Commute Audio Mini-Player */}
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

      {/* Desktop Top Navigation Header */}
      <header className="border-b border-zinc-200 dark:border-zinc-800/80 bg-stone-50/80 dark:bg-zinc-950/80">
        <div className="max-w-[1600px] mx-auto px-4 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-emerald-500 to-teal-600 flex items-center justify-center text-zinc-950 font-bold text-sm">
              AT
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight">AI Tech Atlas</h1>
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                  $0.00 Cap
                </span>
              </div>
              <p className="text-[11px] text-zinc-500 hidden sm:block">
                Living LLM Encyclopedia · Research Radar · Dual-Mode Voice Tutor
              </p>
            </div>
          </div>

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
              className="inline-flex items-center gap-1.5 px-2.5 py-2 min-h-[40px] rounded-xl text-xs font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/35 hover:bg-emerald-500/25"
            >
              <BookMarked className="w-4 h-4" />
              <span>용어 사전</span>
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
        <div className="fixed bottom-20 lg:bottom-6 right-4 z-50 max-w-md px-4 py-2.5 rounded-xl bg-emerald-600 text-white text-xs font-medium shadow-xl">
          {toast}
        </div>
      )}

      {/* Main Content Container */}
      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 py-5">
        {/* ================= HOME & BRIEFING TAB ================= */}
        {tab === "home" && (
          <div className="space-y-6">
            {/* Beginner-First 1-Minute Visual Start Hero (Horizontal Snap Carousel on Mobile) */}
            <div className="p-4 sm:p-5 rounded-2xl bg-gradient-to-br from-emerald-500/15 via-sky-500/10 to-indigo-500/10 border border-emerald-500/35 space-y-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base sm:text-lg font-bold leading-snug">
                    👋 1분 그림·비유로 시작하는 AI 핵심 입문
                  </h2>
                  <p className="text-sm text-zinc-600 dark:text-zinc-300 mt-1 leading-relaxed">
                    카드를 옆으로 밀어 골라 보세요. 쉬운 비유로 먼저 읽고 원할 때만 심화를 펼칩니다.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setTab("study")}
                  className="px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs sm:text-sm font-bold bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
                >
                  30개 전체 교재 →
                </button>
              </div>
              <div className="flex overflow-x-auto snap-x snap-mandatory no-scrollbar gap-3 pb-1 -mx-1 px-1 sm:grid sm:grid-cols-2 lg:grid-cols-4 sm:overflow-visible">
                {[
                  {
                    slug: "dl-neural-net-backpropagation",
                    emoji: "⚡",
                    title: "B1. 신경망과 오차역전파",
                    desc: "딥러닝이 오차를 거꾸로 추적해 스스로 배우는 원리",
                  },
                  {
                    slug: "word-embedding-tokenization-basics",
                    emoji: "🧩",
                    title: "B2. 토크나이징 & 임베딩",
                    desc: "BPE·WordPiece·Unigram 분할과 단어 의미 좌표",
                  },
                  {
                    slug: "rnn-lstm-seq2seq-attention",
                    emoji: "💡",
                    title: "B3. Seq2Seq와 어텐션 탄생",
                    desc: "RNN 한계를 깨뜨린 어텐션의 등장 배경",
                  },
                  {
                    slug: "transformer-architecture-basics",
                    emoji: "🤖",
                    title: "B4. 트랜스포머 완전 기초",
                    desc: "Self-Attention Q·K·V와 BERT vs GPT 구조",
                  },
                ].map((card) => (
                  <button
                    key={card.slug}
                    type="button"
                    onClick={() => {
                      setSelectedTopicSlug(card.slug);
                      setSelectedLevel(1);
                      loadStudy(card.slug, 1);
                      setTab("study");
                    }}
                    className="snap-start shrink-0 w-[78vw] max-w-[300px] sm:w-auto sm:max-w-none text-left p-4 rounded-2xl bg-white/95 dark:bg-zinc-950/90 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500 transition-all shadow-sm"
                  >
                    <div className="text-2xl mb-1.5">{card.emoji}</div>
                    <div className="text-[15px] font-bold leading-snug">{card.title}</div>
                    <div className="text-sm text-zinc-500 dark:text-zinc-400 mt-1 leading-relaxed">
                      {card.desc}
                    </div>
                    <div className="text-xs font-bold text-emerald-600 dark:text-emerald-400 mt-3">
                      Lv.1 그림 가이드 열기 →
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              {[
                { label: "최신 AI 논문·뉴스", value: dashboard?.counts.radar_items ?? radarItems.length, sub: "자동 수집 · 무료 $0" },
                { label: "입문+심화 교재", value: dashboard?.counts.study_documents ?? 96, sub: "Basic 포함 30토픽 완비" },
                { label: "복습 퀴즈 문항", value: dashboard?.counts.questions ?? 158, sub: "객관식·단답·구술" },
                { label: "대기 수정안", value: dashboard?.counts.pending_class_b_drafts ?? pendingDrafts.length, sub: "1-Click 검토 반영" },
              ].map((stat) => (
                <div
                  key={stat.label}
                  className="p-4 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800"
                >
                  <div className="text-xs sm:text-sm text-zinc-500">{stat.label}</div>
                  <div className="text-2xl font-bold mt-1 font-mono">{stat.value}</div>
                  <div className="text-xs text-emerald-600 dark:text-emerald-400 mt-1">{stat.sub}</div>
                </div>
              ))}
            </div>

            <div className="grid lg:grid-cols-3 gap-5">
              {/* Daily Briefing Main Column (Compact Expandable on Mobile) */}
              <div className="lg:col-span-2 p-4 sm:p-5 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-emerald-400 shrink-0" />
                    <h2 className="text-base font-bold">오늘의 AI 핵심 브리핑</h2>
                  </div>
                  <button
                    type="button"
                    onClick={() => setTab("radar")}
                    className="text-xs font-semibold text-emerald-500 hover:underline shrink-0"
                  >
                    전체 뉴스 →
                  </button>
                </div>
                <div className={!mobileBriefingExpanded ? "max-h-[260px] lg:max-h-none overflow-hidden relative" : ""}>
                  <MarkdownRenderer
                    content={
                      insights.latest_daily?.body_markdown ||
                      commutePack?.briefing.body_markdown ||
                      "브리핑 데이터를 불러오는 중입니다..."
                    }
                  />
                  {!mobileBriefingExpanded && (
                    <div className="lg:hidden absolute inset-x-0 bottom-0 h-20 bg-gradient-to-t from-white dark:from-zinc-900 to-transparent pointer-events-none" />
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => setMobileBriefingExpanded((v) => !v)}
                  className="lg:hidden mt-3 w-full min-h-[44px] rounded-xl text-sm font-bold bg-zinc-100 dark:bg-zinc-800 hover:bg-emerald-500/20"
                >
                  {mobileBriefingExpanded ? "브리핑 접기 ▲" : "오늘 브리핑 전체 펼쳐 읽기 ▼"}
                </button>
              </div>

              {/* Right Column: Flagship Study Jump & Due Reviews */}
              <div className="space-y-4">
                <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-500 mb-3">
                    인기 핵심 주제 (기초 → Core)
                  </h3>
                  <div className="space-y-2">
                    {[
                      { slug: "transformer-scaling-laws-basics", title: "B6. 트랜스포머 스케일링 법칙 (Kaplan·Chinchilla)", tag: "LLM Basic" },
                      { slug: "attention-gqa-mla-rope", title: "AI가 긴 글을 기억하는 비법 (MLA·RoPE)", tag: "LLM Core" },
                      { slug: "hybrid-agentic-rag-graphrag", title: "최신 자료 찾아 답하는 AI (RAG)", tag: "실무 활용" },
                    ].map((f) => (
                      <button
                        key={f.slug}
                        type="button"
                        onClick={() => {
                          setSelectedTopicSlug(f.slug);
                          setSelectedLevel(1);
                          loadStudy(f.slug, 1);
                          setTab("study");
                        }}
                        className="w-full text-left p-3 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 hover:border-emerald-500/60 transition-colors"
                      >
                        <div className="text-[10px] font-mono text-emerald-500">{f.tag} · Lv.1 그림 → Lv.5</div>
                        <div className="text-xs font-semibold mt-0.5">{f.title}</div>
                      </button>
                    ))}
                  </div>
                </div>

                <div className="p-4 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-zinc-500 mb-2">
                    오늘의 복습 & 구술 점검
                  </h3>
                  {dashboard?.due_reviews && dashboard.due_reviews.length > 0 ? (
                    <div className="space-y-2">
                      {dashboard.due_reviews.map((r) => (
                        <div
                          key={r.id}
                          className="flex items-center justify-between p-2.5 rounded-lg bg-amber-500/10 border border-amber-500/20 text-xs"
                        >
                          <div>
                            <div className="font-medium">{r.topic_name_ko}</div>
                            <div className="text-[10px] text-amber-400">{r.trigger_reason}</div>
                          </div>
                          <button
                            type="button"
                            onClick={() => handleStartQuiz(r.topic_slug, 2)}
                            className="px-2.5 py-1 rounded-md bg-amber-500 text-zinc-950 font-semibold text-[11px]"
                          >
                            복습
                          </button>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="text-xs text-zinc-500 py-2">
                      예정된 지연 복습이 없습니다. Wave 1 토픽의 Lv.2 퀴즈나 Lv.3 구술시험을 시작해 숙련도를 올려보세요!
                    </div>
                  )}
                </div>
              </div>
            </div>
            {/* 24-Topic Prerequisite & Mastery DAG Visualization */}
            {topicGraph && (
              <div className="p-5 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <GitBranch className="w-4 h-4 text-emerald-400" />
                      <h2 className="text-sm font-bold">
                        30-Topic LLM 풀스택 선수지식 DAG ({topicGraph.summary.topics_with_docs}/
                        {topicGraph.summary.total_topics} 토픽 완비 · {topicGraph.summary.total_relations}개 관계)
                      </h2>
                    </div>
                    <p className="text-[11px] text-zinc-500 mt-0.5">
                      실선(--&gt;)은 필수 선수지식, 점선(-.-&gt;)은 진화·병목 해소 연결입니다. 숙련도 승급 시 노드 색상이 실시간 갱신됩니다.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowDagGraph((v) => !v)}
                    className="px-2.5 py-1 rounded-lg text-xs bg-zinc-100 dark:bg-zinc-800 hover:bg-emerald-500/20"
                  >
                    {showDagGraph ? "그래프 접기" : "DAG 펼치기"}
                  </button>
                </div>
                {showDagGraph && (
                  <div className="overflow-x-auto">
                    <MarkdownRenderer content={`\`\`\`mermaid\n${topicGraph.mermaid}\n\`\`\``} />
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* ================= RADAR TAB ================= */}
        {tab === "radar" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 flex-1 min-w-[240px]">
                <div className="relative flex-1 max-w-md">
                  <Search className="w-4 h-4 text-zinc-400 absolute left-3 top-2.5" />
                  <input
                    type="text"
                    value={radarQuery}
                    onChange={(e) => setRadarQuery(e.target.value)}
                    placeholder="논문 제목, MLA, vLLM, GRPO, GraphRAG 검색..."
                    className="w-full pl-9 pr-3 py-2 rounded-xl text-xs bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800"
                  />
                </div>
                <div className="flex items-center gap-1 overflow-x-auto">
                  {[
                    ["", "전체"],
                    ["paper", "논문"],
                    ["release", "오픈소스 릴리스"],
                    ["tech_report", "연구소 리포트"],
                    ["community", "커뮤니티"],
                  ].map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => setRadarTypeFilter(val)}
                      className={`px-2.5 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap ${
                        radarTypeFilter === val
                          ? "bg-emerald-500 text-zinc-950"
                          : "bg-zinc-100 dark:bg-zinc-900 text-zinc-600 dark:text-zinc-400 border border-zinc-200 dark:border-zinc-800"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setClipOpen((o) => !o)}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
              >
                <PlusCircle className="w-4 h-4" /> Quick Clip 수동 등록
              </button>
            </div>

            {clipOpen && (
              <form
                onSubmit={handleQuickClip}
                className="p-4 rounded-2xl bg-white dark:bg-zinc-900 border border-emerald-500/40 grid sm:grid-cols-3 gap-3"
              >
                <input
                  required
                  placeholder="원문 URL (arXiv, GitHub, 블로그 등)"
                  value={clipForm.url}
                  onChange={(e) => setClipForm({ ...clipForm, url: e.target.value })}
                  className="px-3 py-2 rounded-lg text-xs bg-zinc-100 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-800"
                />
                <input
                  required
                  placeholder="제목"
                  value={clipForm.title}
                  onChange={(e) => setClipForm({ ...clipForm, title: e.target.value })}
                  className="px-3 py-2 rounded-lg text-xs bg-zinc-100 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-800"
                />
                <div className="flex gap-2">
                  <input
                    placeholder="핵심 메모 (선택)"
                    value={clipForm.notes}
                    onChange={(e) => setClipForm({ ...clipForm, notes: e.target.value })}
                    className="flex-1 px-3 py-2 rounded-lg text-xs bg-zinc-100 dark:bg-zinc-950 border border-zinc-300 dark:border-zinc-800"
                  />
                  <button type="submit" className="px-4 py-2 rounded-lg text-xs font-bold bg-emerald-500 text-zinc-950">
                    저장
                  </button>
                </div>
              </form>
            )}

            <div className="grid md:grid-cols-2 gap-3.5">
              {filteredRadar.map((item) => (
                <article
                  key={item.id}
                  className="p-4 sm:p-5 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800 flex flex-col justify-between gap-3"
                >
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs font-mono uppercase px-2 py-0.5 rounded bg-zinc-200 dark:bg-zinc-800">
                          {item.item_type}
                        </span>
                        <EvidenceBadge badge={item.verification_badge} />
                        <span className="text-xs text-zinc-500 font-mono">{item.published_at.slice(0, 10)}</span>
                      </div>
                      <div className="flex items-center gap-2 text-xs font-mono">
                        <span className="text-emerald-500 font-bold">중요도 {item.importance_score}</span>
                      </div>
                    </div>
                    <a
                      href={item.primary_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-base font-bold leading-snug hover:text-emerald-400 inline-flex items-start gap-1.5"
                    >
                      <span>{item.title}</span>
                      <ExternalLink className="w-4 h-4 shrink-0 mt-1 opacity-60" />
                    </a>
                    <div className="text-xs text-zinc-500 mt-1">{item.authors_or_org}</div>
                    <p className="text-sm text-zinc-700 dark:text-zinc-300 mt-2.5 leading-relaxed line-clamp-3">
                      {item.summary_ko}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-zinc-200/70 dark:border-zinc-800/80">
                    <div className="flex flex-wrap gap-1">
                      {item.topic_tags.slice(0, 3).map((tag) => (
                        <button
                          key={tag}
                          type="button"
                          onClick={() => {
                            setSelectedTopicSlug(tag);
                            setSelectedLevel(1);
                            loadStudy(tag, 1);
                            setTab("study");
                          }}
                          className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-zinc-100 dark:bg-zinc-800 text-emerald-600 dark:text-emerald-300 hover:bg-emerald-500/20"
                        >
                          #{tag}
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      disabled={isOffline}
                      onClick={() => handleProposeDiffFromRadar(item.id)}
                      className="text-[11px] px-2.5 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 hover:bg-emerald-500/20 text-zinc-700 dark:text-zinc-300 disabled:opacity-40"
                    >
                      Class B Study 갱신 제안
                    </button>
                  </div>
                </article>
              ))}
            </div>
          </div>
        )}

        {/* ================= STUDY 3-PANEL DESK TAB (Mobile-First Reader Top!) ================= */}
        {tab === "study" && (
          <div className="space-y-4">
            {/* Mobile Current-Topic Selector Bar (Replaces 24-card sidebar above content!) */}
            <div className="lg:hidden flex items-center justify-between gap-2 p-3 rounded-2xl bg-white dark:bg-zinc-900 border border-emerald-500/35 shadow-sm">
              <div className="min-w-0 flex-1">
                <div className="text-xs text-emerald-600 dark:text-emerald-400 font-semibold">
                  {studyPayload?.topic.domain_label || "AI 핵심 학습"} · 현재 학습 주제
                </div>
                <div className="text-sm font-bold truncate mt-0.5">
                  {studyPayload?.topic.name_ko || "주제를 선택하세요"}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setMobileTopicPickerOpen(true)}
                className="shrink-0 inline-flex items-center gap-1 px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-bold bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
              >
                주제 변경 ({topics.length}) <ChevronDown className="w-4 h-4" />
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
                                ? "bg-emerald-500 text-zinc-950 shadow-sm"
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
                      <div className="grid grid-cols-3 sm:flex sm:flex-wrap items-center gap-2 mb-5">
                        <button
                          type="button"
                          onClick={playStudyAudio}
                          className="inline-flex items-center justify-center gap-1.5 px-2.5 sm:px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-bold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25"
                        >
                          <Volume2 className="w-4 h-4 shrink-0" />
                          <span>음성 듣기</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleMarkStudying(studyPayload.topic.slug)}
                          className="inline-flex items-center justify-center gap-1.5 px-2.5 sm:px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-bold bg-sky-500/15 text-sky-700 dark:text-sky-300 border border-sky-500/30 hover:bg-sky-500/25"
                        >
                          <CheckCircle2 className="w-4 h-4 shrink-0" />
                          <span>읽음 표시</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(studyPayload.topic.slug, Math.max(2, studyPayload.document!.level))}
                          className="inline-flex items-center justify-center gap-1.5 px-2.5 sm:px-3.5 py-2.5 min-h-[44px] rounded-xl text-xs font-bold bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950"
                        >
                          <ClipboardCheck className="w-4 h-4 shrink-0" />
                          <span>퀴즈 풀기</span>
                        </button>
                      </div>

                      <MarkdownRenderer
                        content={studyPayload.document.body_markdown}
                        enableGlossary={true}
                        visualCards={studyPayload.document.level === 1}
                      />

                      {/* Recommended Educational YouTube Videos (Mobile-First Cards) */}
                      {studyPayload.recommended_videos && studyPayload.recommended_videos.length > 0 && (
                        <div className="mt-6 p-4 sm:p-5 rounded-2xl bg-rose-500/5 border border-rose-500/25 space-y-3">
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <Youtube className="w-5 h-5 text-rose-500 shrink-0" />
                              <div>
                                <h3 className="text-sm sm:text-base font-bold leading-snug">
                                  영상으로 더 쉽게 이해하기 (추천 교육 유튜브)
                                </h3>
                                <p className="text-xs text-zinc-500 dark:text-zinc-400">
                                  터치하면 유튜브 앱에서 바로 열립니다. 영어 영상은 설정에서 한국어 자동 자막을 켜 보세요.
                                </p>
                              </div>
                            </div>
                          </div>
                          <div className="space-y-2.5">
                            {studyPayload.recommended_videos.map((vid) => (
                              <a
                                key={vid.url}
                                href={vid.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="block p-3.5 sm:p-4 rounded-xl bg-white dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 hover:border-rose-500/60 active:scale-[0.99] transition-all"
                              >
                                <div className="flex items-start justify-between gap-2.5">
                                  <div className="min-w-0 flex-1 space-y-1.5">
                                    <div className="flex flex-wrap items-center gap-1.5">
                                      <span
                                        className={`text-xs font-bold px-2 py-0.5 rounded-full ${
                                          vid.language === "ko"
                                            ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                                            : "bg-sky-500/15 text-sky-700 dark:text-sky-300"
                                        }`}
                                      >
                                        {vid.language === "ko" ? "한국어" : "영어 · 자막 지원"}
                                      </span>
                                      <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-600 dark:text-rose-300">
                                        {vid.level_hint}
                                      </span>
                                      <span className="text-xs text-zinc-500 font-medium">{vid.channel}</span>
                                    </div>
                                    <div className="text-[15px] font-bold leading-snug text-zinc-900 dark:text-zinc-100">
                                      {vid.title}
                                    </div>
                                    <p className="text-xs sm:text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                                      {vid.why_ko}
                                    </p>
                                  </div>
                                  <div
                                    className={`shrink-0 w-10 h-10 rounded-xl flex items-center justify-center mt-0.5 ${
                                      vid.is_search_link
                                        ? "bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-300"
                                        : "bg-rose-500 text-white shadow-sm"
                                    }`}
                                  >
                                    {vid.is_search_link ? (
                                      <Search className="w-4 h-4" />
                                    ) : (
                                      <Play className="w-4 h-4 ml-0.5 fill-current" />
                                    )}
                                  </div>
                                </div>
                              </a>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Friendly Optional Deep-Dive Expansion CTA at bottom of Lv.1/Lv.2 */}
                      {studyPayload.document.level < 3 && studyPayload.available_levels.includes(3) && (
                        <div className="mt-6 p-4 rounded-2xl bg-gradient-to-r from-indigo-500/10 to-emerald-500/10 border border-indigo-500/30 flex flex-wrap items-center justify-between gap-3">
                          <div>
                            <div className="text-xs font-bold">
                              ✨ 쉬운 그림으로 감이 잡히셨나요?
                            </div>
                            <p className="text-[11px] text-zinc-600 dark:text-zinc-300 mt-0.5">
                              원하실 때만 버튼을 눌러 실제 수식·코드·엔지니어링 심화(Lv.3)를 펼쳐 보실 수 있습니다.
                            </p>
                          </div>
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedLevel(3);
                              loadStudy(studyPayload.topic.slug, 3);
                            }}
                            className="px-3.5 py-2 rounded-xl text-xs font-bold bg-indigo-500 text-white hover:bg-indigo-400"
                          >
                            심화 설명(수식·코드) 펼쳐 보기 →
                          </button>
                        </div>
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
                <span>📎 선수·후속 주제 및 원문 근거 ({studyPayload?.evidences.length ?? 0}건)</span>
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
          <div className="space-y-6">
            {/* Active Online Quiz / Oral Exam Runner */}
            {quizSession && (
              <div className="p-5 rounded-2xl bg-white dark:bg-zinc-900 border-2 border-emerald-500/40 space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-[11px] font-mono text-emerald-400">
                      Lv.{quizSession.target_level} 평가 세션 #{quizSession.assessment_id}
                    </span>
                    <h2 className="text-base font-bold">{quizSession.topic_name_ko}</h2>
                  </div>
                  <button
                    type="button"
                    onClick={() => setQuizSession(null)}
                    className="text-xs text-zinc-500 hover:text-zinc-300"
                  >
                    취소
                  </button>
                </div>

                {quizSession.questions.map((q, idx) => (
                  <div
                    key={q.id}
                    className="p-4 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 space-y-2.5"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-mono text-emerald-500">
                        Q{idx + 1} · Lv.{q.level} · {q.question_type.toUpperCase()}
                      </span>
                      {(q.question_type === "oral" || q.question_type === "essay" || q.question_type === "calculation") && (
                        <button
                          type="button"
                          onClick={() => startSpeechDictation(q.id)}
                          className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-medium ${
                            recordingQId === q.id
                              ? "bg-rose-500 text-white animate-pulse"
                              : "bg-zinc-200 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-200"
                          }`}
                        >
                          {recordingQId === q.id ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                          {recordingQId === q.id ? "음성 듣는 중..." : "음성으로 답변 (STT)"}
                        </button>
                      )}
                    </div>
                    <p className="text-base font-bold leading-relaxed">{q.prompt_ko}</p>

                    {q.options && q.options.length > 0 ? (
                      <div className="grid sm:grid-cols-2 gap-2.5">
                        {q.options.map((opt) => {
                          const selected = quizAnswers[q.id] === opt;
                          return (
                            <button
                              key={opt}
                              type="button"
                              onClick={() => setQuizAnswers((p) => ({ ...p, [q.id]: opt }))}
                              className={`text-left p-3.5 min-h-[48px] rounded-xl text-[15px] leading-snug border transition-colors ${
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
                        placeholder="핵심 원리나 생각을 편하게 적거나 위 음성 버튼을 눌러 말로 답하세요..."
                        className="w-full p-3.5 rounded-xl text-[15px] leading-relaxed bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-800"
                      />
                    )}
                  </div>
                ))}

                <div className="flex justify-end">
                  <button
                    type="button"
                    onClick={handleSubmitQuiz}
                    className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-xl text-xs font-bold bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
                  >
                    <Send className="w-4 h-4" /> 답안 제출 및 루브릭 채점
                  </button>
                </div>
              </div>
            )}

            {/* Graded Rubric Result with Dispute/Override */}
            {gradedResult && (
              <div className="p-5 rounded-2xl bg-white dark:bg-zinc-900 border border-emerald-500/40 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-base font-bold">
                      평가 결과: {gradedResult.total_score}점 ({gradedResult.passed ? "통과 ≥80%" : "보완 필요"})
                    </h3>
                    <p className="text-xs text-zinc-500">
                      현재 숙련도: <strong className="text-emerald-400">{gradedResult.skill_state.current_state_ko}</strong> · 다음 간격 반복 복습:{" "}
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
                                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                                  : "bg-rose-500/10 border-rose-500/30 text-rose-300"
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
                  <div key={oq.question_id} className="p-3 rounded-xl bg-zinc-950 border border-zinc-800 space-y-2 text-xs">
                    <div className="text-[10px] font-mono text-zinc-400">
                      {oq.topic_name_ko} · Lv.{oq.level}
                    </div>
                    <p className="font-medium">{oq.prompt_ko}</p>
                    <div className="flex flex-wrap gap-1.5">
                      {oq.options.map((opt) => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => handleOfflineQuizCheck(oq, opt.slice(0, 1))}
                          className="px-2.5 py-1.5 rounded-lg bg-zinc-900 border border-zinc-700 hover:border-emerald-500 text-left"
                        >
                          {opt}
                        </button>
                      ))}
                    </div>
                    {offlineQuizFeedback[oq.question_id] && (
                      <div className="p-2 rounded bg-emerald-500/10 text-emerald-300 text-[11px]">
                        {offlineQuizFeedback[oq.question_id]}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Collapsible Sandboxed Python Coding Challenge Lab (Optional Advanced Practice) */}
            {challenges.length > 0 && (
              <div className="p-5 rounded-2xl bg-white dark:bg-zinc-900/70 border border-emerald-500/30 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <Terminal className="w-4 h-4 text-emerald-400" />
                      <h2 className="text-sm font-bold">
                        (선택 심화) Python 알고리즘 코딩 챌린지 랩
                      </h2>
                    </div>
                    <p className="text-xs text-zinc-500 mt-0.5">
                      개념에 익숙해진 뒤 직접 코드를 짜고 테스트해 보고 싶을 때 펼쳐서 사용하세요.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowCodingLab((v) => !v)}
                    className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 hover:bg-emerald-500/20"
                  >
                    {showCodingLab ? (
                      <>
                        <ChevronUp className="w-3.5 h-3.5" /> 코딩 랩 접기
                      </>
                    ) : (
                      <>
                        <ChevronDown className="w-3.5 h-3.5" /> 심화 코딩 랩 펼치기 (5문제)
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
                            ? "bg-emerald-500 text-zinc-950 border-emerald-400 font-bold"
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
                            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-bold bg-emerald-500 text-zinc-950 hover:bg-emerald-400 disabled:opacity-40"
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
                                  ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
                                  : "bg-rose-500/15 text-rose-400 border-rose-500/30"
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
                                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                                  : "bg-rose-500/10 border-rose-500/30 text-rose-300"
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
                                      ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-200"
                                      : "bg-rose-500/10 border-rose-500/30 text-rose-200"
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

            {/* 7-State Mastery Matrix (All 24 Topics: Wave 1 + Wave 2) */}
            <div className="p-5 rounded-2xl bg-white dark:bg-zinc-900/70 border border-zinc-200 dark:border-zinc-800">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <div>
                  <h2 className="text-sm font-bold">7단계 결정론적 숙련도 현황 (전체 {topics.length}토픽 · Basic → Core → Apps)</h2>
                  <p className="text-xs text-zinc-500">
                    열람만으로는 &apos;학습 중&apos;까지만 기록되며, 각 난이도 평가(80%+) 또는 Lv.4 코딩 챌린지 통과 시 승급됩니다.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-1">
                  {(
                    [
                      ["all", `전체 (${topics.length})`],
                      ["0", "LLM Basic (6)"],
                      ["1", "Core/Apps 핵심 (9)"],
                      ["2", "심화 확장 (15)"],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => setMasteryWaveFilter(val)}
                      className={`px-2.5 py-1 rounded-lg text-xs font-medium ${
                        masteryWaveFilter === val
                          ? "bg-emerald-500 text-zinc-950 font-bold"
                          : "bg-zinc-100 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 text-zinc-500"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-3">
                {topics
                  .filter((t) => masteryWaveFilter === "all" || String(t.seed_wave) === masteryWaveFilter)
                  .map((t) => (
                    <div
                      key={t.slug}
                      className="p-3.5 rounded-xl bg-zinc-50 dark:bg-zinc-950 border border-zinc-200 dark:border-zinc-800 flex flex-col justify-between gap-2.5"
                    >
                      <div>
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[10px] font-mono text-zinc-500">
                            {t.domain_label} · {t.module_code}
                          </span>
                          <span
                            className={`text-[10px] px-2 py-0.5 rounded-full border font-medium ${
                              MASTERY_BADGE_STYLES[t.mastery_state] || MASTERY_BADGE_STYLES.unstarted
                            }`}
                          >
                            {t.mastery_state_ko}
                          </span>
                        </div>
                        <div className="text-xs font-bold mt-1">{t.name_ko}</div>
                        <div className="text-[11px] text-zinc-500 mt-1 font-mono">
                          표본: {t.sample_questions_count > 0 ? `${t.sample_questions_count}문항 검증` : "미평가"} · 문제은행 {t.questions_count}문항
                        </div>
                      </div>
                      <div className="flex flex-wrap gap-1.5 pt-2 border-t border-zinc-200/70 dark:border-zinc-800">
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(t.slug, 2)}
                          className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30"
                        >
                          Lv.1~2 퀴즈
                        </button>
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(t.slug, 3, "oral")}
                          className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-sky-500/15 text-sky-700 dark:text-sky-300 border border-sky-500/30"
                        >
                          Lv.3 계산·구술
                        </button>
                        <button
                          type="button"
                          onClick={() => handleStartQuiz(t.slug, 4)}
                          className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-purple-500/15 text-purple-700 dark:text-purple-300 border border-purple-500/30"
                        >
                          Lv.4 시나리오
                        </button>
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        )}

        {/* ================= INSIGHTS & CLASS B DIFFS TAB ================= */}
        {tab === "insights" && (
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
                  현재 대기 중인 Class B Diff가 없습니다. Radar 탭에서 항목의 &apos;Class B Study 갱신 제안&apos; 버튼을 눌러 생성해 볼 수 있습니다.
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
                        className="px-3 py-1 rounded-lg text-xs font-bold bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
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
                className="px-4 py-2 rounded-xl text-xs font-semibold bg-zinc-200 dark:bg-zinc-800 hover:bg-zinc-300 dark:hover:bg-zinc-700"
              >
                Notion 호환 Markdown 내보내기
              </button>
              <button
                type="button"
                onClick={handlePromoteClassC}
                className="px-4 py-2 rounded-xl text-xs font-bold bg-emerald-500 text-zinc-950 hover:bg-emerald-400"
              >
                Class C 직접 검증 완료 → knowledge/public/ 승격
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

      {/* Mobile Bottom 4-Tab Bar (< 1024px) */}
      <nav className="lg:hidden fixed bottom-0 inset-x-0 z-40 border-t border-zinc-200 dark:border-zinc-800 bg-white/95 dark:bg-zinc-950/95 backdrop-blur-md grid grid-cols-4">
        {(
          [
            ["home", "홈·입문", Home],
            ["study", "쉬운 학습", BookOpen],
            ["radar", "AI 뉴스", Radar],
            ["review", "퀴즈", Award],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`flex flex-col items-center justify-center py-2.5 text-[11px] font-medium ${
              tab === id ? "text-emerald-500" : "text-zinc-500"
            }`}
          >
            <Icon className="w-5 h-5 mb-0.5" />
            {label}
          </button>
        ))}
      </nav>
    </div>
  );
}
