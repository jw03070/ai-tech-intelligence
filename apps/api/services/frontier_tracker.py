"""A-2: Frontier Model Technical Report Collection & Bidirectional Study Technique Tracker (concept-v0.2 §3.2 & §5)."""

from __future__ import annotations

import sqlite3
from typing import Any

FRONTIER_MODEL_REPORTS: list[dict[str, Any]] = [
    {
        "slug": "deepseek-v3-r1",
        "model_name": "DeepSeek-V3 & DeepSeek-R1",
        "lab": "DeepSeek-AI",
        "release_window": "2024.12 – 2025.01",
        "weights_type": "Open-Weight (MIT)",
        "params_summary": "671B Total / 37B Active (Fine-Grained MoE)",
        "context_length": "128K (YaRN)",
        "evidence_label": "verified_fact",
        "report_url": "https://arxiv.org/abs/2412.19437",
        "secondary_url": "https://arxiv.org/abs/2501.12948",
        "architecture_highlights_ko": "MLA(잠재 KV 93% 압축 + 추론 행렬 흡수), Auxiliary-Loss-Free MoE 라우팅, Multi-Token Prediction(MTP), 네이티브 FP8 혼합정밀 사전학습",
        "post_training_ko": "DeepSeek-R1-Zero(SFT 없이 순수 RLVR + GRPO만으로 긴 자기검증 CoT 창발) → R1(콜드스타트 SFT + 2단계 GRPO) → 1.5B~70B Reasoning Trace 증류",
        "key_takeaway_ko": "아키텍처(MLA/MoE)·저정밀(FP8)·추론 RL(GRPO/RLVR)을 단일 파이프라인으로 결합해 프론티어 추론 비용 곡선을 한 단계 낮춘 대표 레퍼런스.",
        "techniques": [
            {"label": "MLA & RoPE", "topic_slug": "attention-gqa-mla-rope"},
            {"label": "Loss-Free MoE", "topic_slug": "sparse-moe-hybrid-ssm"},
            {"label": "MTP 디코딩", "topic_slug": "decoding-sampling-mtp-dllm"},
            {"label": "GRPO & RLVR", "topic_slug": "alignment-dpo-grpo-rlvr"},
            {"label": "FP8 학습", "topic_slug": "quantization-algorithms-fp8-spinquant"},
            {"label": "Reasoning 증류", "topic_slug": "peft-distillation-model-merging"},
        ],
    },
    {
        "slug": "qwen3-series",
        "model_name": "Qwen3 (0.6B–235B-A22B)",
        "lab": "Alibaba Qwen",
        "release_window": "2025.04 – 2025.05",
        "weights_type": "Open-Weight (Apache-2.0)",
        "params_summary": "Dense 0.6B–32B & MoE 30B-A3B / 235B-A22B",
        "context_length": "128K",
        "evidence_label": "verified_fact",
        "report_url": "https://arxiv.org/abs/2505.09388",
        "secondary_url": "https://qwenlm.github.io/blog/qwen3/",
        "architecture_highlights_ko": "GQA + QK-Norm(대규모 학습 안정화), 128 Fine-Grained MoE(Top-8, Shared Expert 미사용), 36T 다국어·STEM·코드 3단계 사전학습(Base → Reasoning Mid-training → Long-Context)",
        "post_training_ko": "단일 모델 내 Thinking(`<think>`) vs Non-Thinking 하이브리드 모드 통합, Thinking Budget 제어, 소형 모델 Strong-to-Weak On-Policy 증류",
        "key_takeaway_ko": "단일 체크포인트에서 즉답과 심층 추론 예산을 동적으로 전환하고, 소형 Dense/MoE에 On-Policy 증류를 적용한 실무 표준 오픈웨이트 패밀리.",
        "techniques": [
            {"label": "3단계 Mid-training", "topic_slug": "pretraining-midtraining-scaling"},
            {"label": "Sparse MoE", "topic_slug": "sparse-moe-hybrid-ssm"},
            {"label": "On-Policy 증류", "topic_slug": "peft-distillation-model-merging"},
            {"label": "토크나이저·임베딩", "topic_slug": "tokenization-embeddings-rerankers"},
            {"label": "Thinking RL", "topic_slug": "alignment-dpo-grpo-rlvr"},
        ],
    },
    {
        "slug": "llama-4-scout-maverick",
        "model_name": "Llama 4 (Scout & Maverick)",
        "lab": "Meta AI",
        "release_window": "2025.04",
        "weights_type": "Open-Weight (Llama 4 License)",
        "params_summary": "Scout 109B (17B Active, 16E) · Maverick 400B (17B Active, 128E)",
        "context_length": "Scout 10M / Maverick 1M",
        "evidence_label": "author_claim",
        "report_url": "https://ai.meta.com/blog/llama-4-multimodal-intelligence/",
        "secondary_url": "https://github.com/meta-llama/llama-models",
        "architecture_highlights_ko": "Early-Fusion 네이티브 멀티모달, iRoPE(Interleaved NoPE + RoPE + 추론 시 Temperature Scaling으로 최대 10M 문맥 확장), Shared+Routed MoE, FP8 학습",
        "post_training_ko": "대형 교사 모델(Behemoth) 기반 온라인 증류 + 경량 SFT → 대규모 Online RL(고난도 프롬프트 필터링) → 경량 DPO 파이프라인",
        "key_takeaway_ko": "초장문 컨텍스트(iRoPE)와 Early-Fusion 멀티모달, 그리고 거대 MoE 교사로부터의 코-증류(Co-distillation) 전략을 제시.",
        "techniques": [
            {"label": "Early-Fusion 멀티모달", "topic_slug": "multimodal-rigorous-eval-interpretability"},
            {"label": "RoPE 장문 확장", "topic_slug": "attention-gqa-mla-rope"},
            {"label": "Sparse MoE", "topic_slug": "sparse-moe-hybrid-ssm"},
            {"label": "4D 분산 학습", "topic_slug": "distributed-training-4d-parallelism"},
        ],
    },
    {
        "slug": "gemma-3-series",
        "model_name": "Gemma 3 (1B / 4B / 12B / 27B)",
        "lab": "Google DeepMind",
        "release_window": "2025.03",
        "weights_type": "Open-Weight (Gemma Terms)",
        "params_summary": "Dense 1B–27B (단일 GPU/온디바이스 최적화)",
        "context_length": "128K (4B+)",
        "evidence_label": "verified_fact",
        "report_url": "https://arxiv.org/abs/2503.19786",
        "secondary_url": "https://blog.google/technology/developers/gemma-3/",
        "architecture_highlights_ko": "5:1 Local Sliding-Window(1024) + Global Attention 인터리빙으로 장문 KV 캐시 메모리 대폭 절감, QK-Norm, SigLIP Pan-and-Scan 동적 해상도 비전 인코더, QAT(양자화 인식 학습) 공식 체크포인트",
        "post_training_ko": "대형 교사 Logit 증류(Knowledge Distillation) + 수학·코드·다국어 특화 RLHF/보상 혼합 학습",
        "key_takeaway_ko": "단일 소비자 GPU(INT4 QAT)에서도 128K 장문과 멀티모달을 돌릴 수 있게 KV 캐시와 양자화를 설계 단계부터 통합한 경량 모델 교본.",
        "techniques": [
            {"label": "KV 캐시 최적화", "topic_slug": "kv-cache-flash-paged-attention"},
            {"label": "QAT & 양자화", "topic_slug": "quantization-algorithms-fp8-spinquant"},
            {"label": "멀티모달 VLM", "topic_slug": "multimodal-rigorous-eval-interpretability"},
            {"label": "스케일링 & 증류", "topic_slug": "transformer-scaling-laws-basics"},
        ],
    },
    {
        "slug": "frontier-reasoning-agents-2025-2026",
        "model_name": "Frontier Reasoning & Agentic Models (o3 / Gemini 2.5+ / Claude 3.7–4)",
        "lab": "OpenAI · Google DeepMind · Anthropic",
        "release_window": "2025 – 2026",
        "weights_type": "API / Technical Cards",
        "params_summary": "비공개 프론티어 모델 (Test-Time Compute + Tool-Integrated RL)",
        "context_length": "200K – 2M",
        "evidence_label": "author_claim",
        "report_url": "https://openai.com/index/introducing-o3-and-o4-mini/",
        "secondary_url": "https://www.anthropic.com/research/building-effective-agents",
        "architecture_highlights_ko": "사전학습 스케일링에 더해 추론 시 사고 토큰·도구 실행(코드 샌드박스·웹/파일 검색)을 RL로 end-to-end 최적화하는 Test-Time Scaling 및 Agentic RL 패러다임",
        "post_training_ko": "실행 검증 보상(RLVR: 코드 테스트 통과, 수학 정답, 브라우저/도구 검증) + Prefix-Cache 친화 컨텍스트 압축 + Prompt Injection 방어 계층(Instruction Hierarchy)",
        "key_takeaway_ko": "모델 학습(RLVR)과 앱 엔지니어링(MCP·CodeAct·Context Compaction·Guardrails)의 경계가 허물어지며 '에이전트-네이티브 모델'로 진화 중.",
        "techniques": [
            {"label": "Test-Time Scaling", "topic_slug": "transformer-scaling-laws-basics"},
            {"label": "MCP & CodeAct", "topic_slug": "workflows-agents-mcp-codeact"},
            {"label": "Context Compaction", "topic_slug": "context-compaction-agent-memory"},
            {"label": "Injection 방어", "topic_slug": "indirect-prompt-injection-guardrails"},
            {"label": "Trajectory 평가", "topic_slug": "llm-app-trajectory-evals"},
        ],
    },
]


def get_frontier_model_tracker(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return Frontier Model technical report cards enriched with live Study topic titles & mastery state."""
    topic_rows = conn.execute(
        """
        SELECT tt.slug, tt.name_ko, tt.module_code,
               COALESCE(ss.current_state, 'unstarted') AS mastery_state
        FROM tech_topics tt
        LEFT JOIN skill_states ss ON ss.topic_id = tt.id AND ss.user_id = 'owner'
        """
    ).fetchall()
    topic_map = {str(r["slug"]): dict(r) for r in topic_rows}

    enriched: list[dict[str, Any]] = []
    for rep in FRONTIER_MODEL_REPORTS:
        linked_techs = []
        for tech in rep["techniques"]:
            tinfo = topic_map.get(tech["topic_slug"])
            linked_techs.append(
                {
                    "label": tech["label"],
                    "topic_slug": tech["topic_slug"],
                    "module_code": tinfo["module_code"] if tinfo else "",
                    "topic_name_ko": tinfo["name_ko"] if tinfo else tech["topic_slug"],
                    "mastery_state": tinfo["mastery_state"] if tinfo else "unstarted",
                }
            )
        enriched.append({**rep, "techniques": linked_techs})

    return {
        "total": len(enriched),
        "models": enriched,
    }
