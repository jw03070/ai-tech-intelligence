export interface RadarItem {
  id: number;
  canonical_key: string;
  item_type: string;
  title: string;
  primary_url: string;
  authors_or_org: string;
  published_at: string;
  updated_at: string;
  collected_at: string;
  publication_status: string;
  verification_badge: string;
  rule_score: number;
  importance_score: number;
  reliability_score: number;
  popularity_signal: number;
  summary_ko: string;
  problem_solved: string;
  core_mechanism: string;
  experiment_conditions: string;
  limitations: string;
  code_url: string;
  model_url: string;
  topic_tags: string[];
  user_status: string;
  analysis_state: string;
  venue?: string;
  citation_count?: number;
  linked_sources_count?: number;
}

export interface TopicSummary {
  id: number;
  slug: string;
  name_en: string;
  name_ko: string;
  domain_code: string;
  domain_label: string;
  module_code: string;
  module_name: string;
  seed_wave: number;
  is_flagship: number;
  summary_ko: string;
  key_question_ko: string;
  common_misconception_ko: string;
  mastery_state: string;
  mastery_state_ko: string;
  peak_state: string;
  sample_questions_count: number;
  available_levels: number[];
  questions_count: number;
  linked_radar_count: number;
}

export interface StudyDocumentPayload {
  topic: TopicSummary;
  available_levels: number[];
  document: {
    id: number;
    level: number;
    title: string;
    version_id: number;
    version_num: number;
    body_markdown: string;
    spoken_script_ko: string;
    human_verified: number;
    reproduced: number;
    visibility: string;
    gates_passed: number;
    gate_checks: Record<string, unknown>;
    generated_by: string;
  } | null;
  evidences: Array<{
    id: number;
    evidence_label: string;
    claim_text: string;
    source_url: string;
    source_locator: string;
    experiment_setup: string;
  }>;
  versions: Array<{
    id: number;
    version_num: number;
    change_type: string;
    change_reason: string;
    approval_status: string;
    created_at: string;
  }>;
  prerequisites: Array<{ slug: string; name_ko: string; relation_type: string; rationale_ko: string }>;
  downstream: Array<{ slug: string; name_ko: string; relation_type: string; rationale_ko: string }>;
  linked_radar: Array<{
    id: number;
    title: string;
    primary_url: string;
    item_type: string;
    published_at: string;
    verification_badge: string;
    importance_score: number;
  }>;
  skill_state: {
    current_state: string;
    current_state_ko: string;
    peak_state: string;
    sample_assessments_count: number;
    sample_questions_count: number;
    last_score: number | null;
    due_at: string | null;
  } | null;
  recommended_videos?: Array<{
    title: string;
    channel: string;
    url: string;
    language: "ko" | "en_sub" | "en" | string;
    level_hint: string;
    why_ko: string;
    is_search_link?: boolean;
  }>;
}

export interface CommutePack {
  pack_version: string;
  generated_at: string;
  briefing: {
    id: number;
    slug: string;
    title: string;
    body_markdown: string;
    spoken_script_ko: string;
    one_tap_voice_prompt: string;
    audio_url: string;
    tts_status: string;
  };
  recommended_lessons: Array<{
    document_id: number;
    level: number;
    title: string;
    topic_slug: string;
    topic_name_ko: string;
    domain_label: string;
    key_question_ko: string;
    mastery_state: string;
    body_markdown: string;
    spoken_script_ko: string;
  }>;
  due_reviews: Array<{
    id: number;
    trigger_reason: string;
    due_at: string;
    topic_slug: string;
    topic_name_ko: string;
  }>;
  offline_quizzes: Array<{
    question_id: number;
    topic_slug: string;
    topic_name_ko: string;
    level: number;
    question_type: string;
    prompt_ko: string;
    options: string[];
    offline_choice_hash: string;
    explanation_after_attempt_ko: string;
  }>;
  radar_snapshot: RadarItem[];
}

export interface OutboxEvent {
  client_event_id: string;
  event_type: "study_read" | "audio_listened" | "oral_session" | "offline_quiz_submit";
  topic_slug: string;
  target_level?: number;
  duration_minutes?: number;
  summary_ko?: string;
  answers?: Array<{ question_id: number; answer: string }>;
  created_at: string;
}

export interface ClassBDraft {
  draft_version_id: number;
  document_id: number;
  version_num: number;
  change_type: string;
  change_reason: string;
  diff_unified: string;
  gates_passed: number;
  level: number;
  title: string;
  topic_slug: string;
  topic_name_ko: string;
  created_at: string;
}
