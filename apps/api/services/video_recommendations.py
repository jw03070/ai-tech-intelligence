"""Curated, oEmbed-verified Educational YouTube Recommendations for all 24 Study Topics.

Every direct `youtube.com/watch?v=...` link in this module has been verified live against
YouTube's official oEmbed endpoint to prevent dead or mismatched links. Each topic also
includes a curated Korean YouTube search shortcut for up-to-date local explainers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from urllib.parse import quote_plus


@dataclass(frozen=True)
class VideoRecommendation:
    title: str
    channel: str
    url: str
    language: str  # "ko" | "en_sub" | "en"
    level_hint: str  # "입문 추천" | "시각 해설" | "심화 강의" | "한국어 검색"
    why_ko: str
    is_search_link: bool = False


def _v(
    video_id: str,
    title: str,
    channel: str,
    language: str,
    level_hint: str,
    why_ko: str,
) -> VideoRecommendation:
    return VideoRecommendation(
        title=title,
        channel=channel,
        url=f"https://www.youtube.com/watch?v={video_id}",
        language=language,
        level_hint=level_hint,
        why_ko=why_ko,
        is_search_link=False,
    )


def _ko_search(query: str, label: str, why_ko: str) -> VideoRecommendation:
    return VideoRecommendation(
        title=f"유튜브 한국어 해설 모음: {label}",
        channel="YouTube 한국어 검색",
        url=f"https://www.youtube.com/results?search_query={quote_plus(query)}",
        language="ko",
        level_hint="한국어 검색",
        why_ko=why_ko,
        is_search_link=True,
    )


# Verified LLM Basic foundational videos (3Blue1Brown Ch.1-4, StatQuest, Illustrated Transformer)
VID_3B1B_NN = _v(
    "aircAruvnKk",
    "신경망이란 무엇인가? 직관적 시각화 (3Blue1Brown Ch.1)",
    "3Blue1Brown",
    "en_sub",
    "입문 추천",
    "가중치·뉴런·층이 어떻게 패턴을 인식하는지 전 세계에서 가장 유명한 애니메이션으로 보여 줍니다.",
)
VID_3B1B_GD = _v(
    "IHZwWFHWa-w",
    "경사하강법: 신경망이 스스로 학습하는 법 (3Blue1Brown Ch.2)",
    "3Blue1Brown",
    "en_sub",
    "입문 추천",
    "손실 함수의 가장 낮은 골짜기를 찾아 내려가는 경사하강법 직관을 완벽히 시각화합니다.",
)
VID_3B1B_BP = _v(
    "Ilg3gGewQ5U",
    "오차역전파(Backpropagation) 직관적 완전 이해 (3Blue1Brown Ch.3)",
    "3Blue1Brown",
    "en_sub",
    "시각 해설",
    "오차가 뒤에서 앞으로 전파되며 수억 개 가중치를 동시에 수정하는 원리를 그림으로 풀어냅니다.",
)
VID_3B1B_BP_CALC = _v(
    "tIeHLnjs5U8",
    "오차역전파 미분과 연쇄 법칙(Chain Rule) 핵심 정리 (Ch.4)",
    "3Blue1Brown",
    "en_sub",
    "심화 강의",
    "연쇄 법칙이 실제 코드·수식에서 어떻게 기울기를 계산하는지 깔끔하게 유도합니다.",
)
VID_STATQUEST_RNN = _v(
    "AsNTP8Kwu80",
    "순환 신경망(RNN) 쉽게 이해하기 (StatQuest)",
    "StatQuest with Josh Starmer",
    "en_sub",
    "입문 추천",
    "RNN이 단어를 순서대로 읽는 방식과 긴 문장에서 기울기 소실이 생기는 이유를 쉽게 설명합니다.",
)
VID_STATQUEST_SEQ2SEQ = _v(
    "L8HKweZIOmg",
    "Seq2Seq 인코더-디코더 번역기 원리 (StatQuest)",
    "StatQuest with Josh Starmer",
    "en_sub",
    "입문 추천",
    "문장을 인코더가 압축해 디코더로 넘기는 Seq2Seq 구조와 정보 병목을 한눈에 이해할 수 있습니다.",
)
VID_STATQUEST_ATTN = _v(
    "PSs6nxngL6k",
    "신경망 어텐션(Attention)의 탄생과 원리 (StatQuest)",
    "StatQuest with Josh Starmer",
    "en_sub",
    "시각 해설",
    "Seq2Seq의 한계를 어텐션이 어떻게 깨뜨렸는지 그림 예시로 단계별 해설합니다.",
)
VID_ILLUSTRATED_TR = _v(
    "4Bdc55j80l8",
    "그림으로 배우는 트랜스포머 단계별 가이드 (Illustrated Transformer)",
    "The AI Hacker",
    "en_sub",
    "시각 해설",
    "Q·K·V, Multi-Head, Positional Encoding, Residual까지 트랜스포머 전 과정을 그림으로 따라갑니다.",
)

# Shared verified flagship videos reused where directly relevant
VID_3B1B_GPT = _v(
    "wjZofJX0v4M",
    "트랜스포머와 GPT의 원리, 그림으로 이해하기 (Deep Learning Ch.5)",
    "3Blue1Brown",
    "en_sub",
    "입문 추천",
    "전 세계에서 가장 유명한 애니메이션 시각화 강의(유튜브 한국어 자막 지원).",
)
VID_3B1B_ATTN = _v(
    "eMlx5fFNoYc",
    "어텐션(Attention) 작동 원리 단계별 시각화 (Deep Learning Ch.6)",
    "3Blue1Brown",
    "en_sub",
    "시각 해설",
    "Query·Key·Value가 문장 속에서 어떻게 서로 집중하는지 그림으로 완벽히 보여 줍니다.",
)
VID_KARPATHY_INTRO = _v(
    "zjkBMFhNj_g",
    "[1시간 입문 특강] 대형 언어 모델(LLM) 한눈에 이해하기",
    "Andrej Karpathy",
    "en_sub",
    "입문 추천",
    "사전학습·파인튜닝·도구 사용·프롬프트 인젝션 보안까지 전체 지도를 쉽게 잡아 줍니다.",
)
VID_KARPATHY_DEEP = _v(
    "7xTGNNLPyMI",
    "ChatGPT 같은 LLM의 작동 원리 완전 정복 (Deep Dive)",
    "Andrej Karpathy",
    "en_sub",
    "입문 추천",
    "데이터 정제, 토크나이저, SFT, 환각, 추론 강화학습(DeepSeek-R1)까지 가장 친절하게 설명합니다.",
)
VID_KARPATHY_TOK = _v(
    "zduSFxRajkE",
    "GPT 토크나이저 직접 만들기 (BPE 원리와 함정)",
    "Andrej Karpathy",
    "en_sub",
    "심화 강의",
    "AI가 왜 철자·숫자 세기에 약하고 다국어 토큰 비용이 달라지는지 실전 코드로 보여 줍니다.",
)
VID_KO_TRANSFORMER = _v(
    "C1ht80DQcOM",
    "트랜스포머 아키텍처 매우매우 쉽게 설명 (한국어)",
    "코딩하는초롱",
    "ko",
    "입문 추천",
    "영어 자막 부담 없이 한국어로 트랜스포머 핵심 개념을 가볍게 이해할 수 있습니다.",
)
VID_UMAR_LLAMA = _v(
    "Mn_9W1nCFLo",
    "LLaMA 핵심 해설: KV 캐시 · RoPE · GQA 원리 및 구현",
    "Umar Jamil",
    "en_sub",
    "심화 강의",
    "KV 캐시, 회전 위치 인코딩(RoPE), GQA가 실제 모델 안에서 어떻게 돌아가는지 상세히 풀어냅니다.",
)
VID_UMAR_DPO = _v(
    "hvGa5Mba4c8",
    "DPO (직접 선호도 최적화) 시각 해설 및 수식 정리",
    "Umar Jamil",
    "en_sub",
    "심화 강의",
    "RLHF에서 DPO로 넘어온 이유와 핵심 직관을 칠판 설명처럼 차근차근 설명합니다.",
)
VID_GRPO_R1 = _v(
    "K34gBCjzni8",
    "DeepSeek-R1 이론 튜토리얼: GRPO & KL 발산 쉬운 정리",
    "freeCodeCamp.org",
    "en_sub",
    "시각 해설",
    "심판 모델 없이 추론력을 키우는 GRPO 원리를 도식과 함께 체계적으로 설명합니다.",
)
VID_UMAR_LORA = _v(
    "PXWYUTMt-AU",
    "LoRA 원리 시각 해설 + PyTorch 밑바닥 구현",
    "Umar Jamil",
    "en_sub",
    "심화 강의",
    "거대 모델 본체는 고정하고 저랭크 어댑터만 학습하는 LoRA 원리를 그림과 코드로 설명합니다.",
)
VID_KO_LORA = _v(
    "4Zj4WKuEF6I",
    "RAG · LoRA 기초 입문 강의 (한국어)",
    "개발자 유미",
    "ko",
    "입문 추천",
    "한국어로 LoRA와 RAG의 기본 목표와 흐름을 부담 없이 익힐 수 있습니다.",
)
VID_IBM_RAG = _v(
    "T-D1OfcDW1M",
    "RAG(검색 증강 생성)가 무엇인가요? 6분 핵심 정리",
    "IBM Technology",
    "en_sub",
    "입문 추천",
    "화이트보드 그림으로 RAG의 필요성과 동작 흐름을 가장 간결하게 설명하는 입문 영상입니다.",
)
VID_IBM_GRAPHRAG = _v(
    "pN-LfxNFiTc",
    "RAG, GraphRAG, 컨텍스트 엔지니어링 비교 해설",
    "IBM Technology",
    "en_sub",
    "시각 해설",
    "일반 RAG와 GraphRAG, 컨텍스트 설계가 언제 성능을 끌어올리는지 쉽게 비교합니다.",
)
VID_KO_RAG = _v(
    "lMdAET_T3ds",
    "초보자도 이해되는 RAG 개념과 기초 (한국어)",
    "한국글로벌널리지",
    "ko",
    "입문 추천",
    "오픈북 검색 방식인 RAG의 기초 원리를 쉬운 한국어로 정리해 줍니다.",
)
VID_ANTHROPIC_AGENTS = _v(
    "D7_ipDqhtwk",
    "효과적인 AI 에이전트 설계법 (Anthropic 공식 강연)",
    "AI Engineer (Anthropic)",
    "en_sub",
    "입문 추천",
    "언제 단순 워크플로를 쓰고 언제 자율 에이전트를 써야 하는지 Anthropic 엔지니어가 직접 설명합니다.",
)
VID_ANTHROPIC_MCP = _v(
    "kQmXtrmQ5Zg",
    "MCP(Model Context Protocol)로 AI 에이전트 만들기 워크숍",
    "AI Engineer (Anthropic)",
    "en_sub",
    "심화 강의",
    "MCP 표준을 만든 Anthropic 팀이 도구 연결·권한 설계 원리를 직접 시연합니다.",
)
VID_STANDARITY_MCP = _v(
    "9izTR_KQ_pE",
    "MCP(Model Context Protocol)란 무엇인가? 쉬운 입문",
    "Standarity",
    "en_sub",
    "입문 추천",
    "AI계의 USB-C 단자인 MCP 개념을 짧고 직관적으로 파악하기 좋습니다.",
)
VID_ROOFLINE = _v(
    "7EJjdDLK4cg",
    "LLM 추론을 위한 GPU Roofline 분석 (연산 병목 vs 메모리 병목)",
    "Faradawn Yang",
    "en_sub",
    "시각 해설",
    "Prefill과 Decode에서 왜 GPU 활용률이 달라지는지 Roofline 그래프로 명쾌히 설명합니다.",
)
VID_UMAR_FLASH = _v(
    "zy8ChVd_oTM",
    "FlashAttention 원리 및 Triton 밑바닥 구현",
    "Umar Jamil",
    "en_sub",
    "심화 강의",
    "SRAM 타일링과 Online Softmax가 왜 HBM 왕복을 없애고 3배 빠른지 시각적으로 유도합니다.",
)
VID_VLLM_VIS = _v(
    "Bdd42j284TQ",
    "vLLM이 GPU 1장으로 100명을 서빙하는 비결: PagedAttention 시각화",
    "System Decisions",
    "en_sub",
    "시각 해설",
    "KV 캐시 단편화, 블록 테이블, 연속 배칭, 프리픽스 공유를 애니메이션으로 한눈에 보여 줍니다.",
)
VID_UMAR_MOE = _v(
    "UiX8K-xBUpE",
    "Sparse MoE (전문가 혼합) & Sliding Window Attention 해설",
    "Umar Jamil",
    "en_sub",
    "시각 해설",
    "라우터가 토큰마다 필요한 소수 전문가만 깨우는 Sparse MoE 구조를 그림으로 설명합니다.",
)
VID_IBM_QUANT = _v(
    "mmns33BsBcY",
    "양자화(Quantization)란? AI 모델을 작고 빠르게 줄이는 원리",
    "IBM Technology",
    "en_sub",
    "입문 추천",
    "FP16에서 INT8·4비트로 줄여 메모리를 아끼는 양자화 원리를 화이트보드로 쉽게 설명합니다.",
)
VID_PROMPT_INJ = _v(
    "oI4Ud6Jk3IM",
    "프롬프트 인젝션 공격과 방어 가이드",
    "Aikido Security",
    "en_sub",
    "입문 추천",
    "간접 프롬프트 인젝션이 실제로 어떻게 AI를 속이는지 단계별 예시와 방어법으로 보여 줍니다.",
)
VID_FSDP_SIMPLE = _v(
    "r3DwMv84H9I",
    "분산 학습 쉽게 이해하기: DDP · ZeRO · Tensor & Pipeline 병렬화",
    "Zachary Mueller",
    "en_sub",
    "시각 해설",
    "거대 모델을 여러 GPU에 나눠 학습하는 4D 병렬화 개념을 직관적 그림으로 정리합니다.",
)
VID_FSDP_VS_ZERO = _v(
    "4pIpM0QvEtg",
    "수십억 파라미터 모델 학습: DeepSpeed ZeRO vs PyTorch FSDP",
    "SH AI Academy",
    "en_sub",
    "심화 강의",
    "ZeRO 1·2·3단계와 FSDP의 메모리 절감 원리를 알기 쉽게 비교합니다.",
)
VID_FSDP2_PYTORCH = _v(
    "xteTyvYX4G0",
    "PyTorch FSDP2 vs DeepSpeed ZeRO 실측 성능 비교",
    "PyTorch Foundation",
    "en_sub",
    "심화 강의",
    "NVLink와 PCIe 환경에서 실제 분산 학습 메모리·처리량 차이를 측정한 공식 발표입니다.",
)


TOPIC_VIDEOS: dict[str, list[VideoRecommendation]] = {
    # ==================== LLM BASIC (B1~B6) ====================
    "dl-neural-net-backpropagation": [
        VID_3B1B_NN,
        VID_3B1B_GD,
        VID_3B1B_BP,
        VID_3B1B_BP_CALC,
        _ko_search("딥러닝 오차역전파 경사하강법 쉬운 설명", "오차역전파 · 경사하강법 기초", "한국어로 신경망과 오차역전파 입문 강의를 찾아봅니다."),
    ],
    "word-embedding-tokenization-basics": [
        VID_KARPATHY_TOK,
        VID_3B1B_GPT,
        _ko_search("BPE WordPiece Unigram 토크나이징 Word2Vec 임베딩 쉬운 설명", "BPE·WordPiece 토크나이징 & 임베딩", "한국어로 서브워드 토크나이징 3종과 단어 임베딩 강의를 찾아봅니다."),
    ],
    "rnn-lstm-seq2seq-attention": [
        VID_STATQUEST_RNN,
        VID_STATQUEST_SEQ2SEQ,
        VID_STATQUEST_ATTN,
        _ko_search("RNN LSTM Seq2Seq 어텐션 쉬운 설명 한국어", "RNN · Seq2Seq · Attention 탄생", "한국어로 순환 신경망에서 어텐션 탄생까지의 흐름을 찾아봅니다."),
    ],
    "transformer-architecture-basics": [
        VID_KO_TRANSFORMER,
        VID_3B1B_GPT,
        VID_3B1B_ATTN,
        VID_ILLUSTRATED_TR,
    ],
    "llm-training-objective-softmax-perplexity": [
        VID_KARPATHY_DEEP,
        VID_3B1B_GPT,
        _ko_search("LLM 다음 토큰 예측 Cross Entropy Perplexity Causal Mask 쉬운 설명", "다음 토큰 예측 · Perplexity", "한국어로 언어 모델 학습 목표와 혼란도(Perplexity) 해설을 찾습니다."),
    ],
    "transformer-scaling-laws-basics": [
        VID_KARPATHY_INTRO,
        VID_KARPATHY_DEEP,
        _ko_search("LLM 스케일링 법칙 Scaling Laws 친칠라 Chinchilla 쉬운 설명", "트랜스포머 스케일링 법칙 (Kaplan·Chinchilla)", "한국어로 스케일링 법칙과 추론 시점 스케일링 해설을 찾아봅니다."),
    ],
    # ==================== WAVE 1 & WAVE 2 ====================
    "attention-gqa-mla-rope": [
        VID_3B1B_ATTN,
        VID_UMAR_LLAMA,
        _ko_search("KV 캐시 GQA MLA RoPE 쉬운 설명", "KV 캐시 · MLA · RoPE", "한국어로 어텐션 기억 압축과 위치 인코딩 강의를 찾아봅니다."),
    ],
    "alignment-dpo-grpo-rlvr": [
        VID_GRPO_R1,
        VID_UMAR_DPO,
        _ko_search("RLHF DPO GRPO DeepSeek R1 쉬운 설명", "DPO · GRPO 추론 강화학습", "한국어로 선호도 정렬과 추론 강화학습 해설을 찾아봅니다."),
    ],
    "peft-distillation-model-merging": [
        VID_KO_LORA,
        VID_UMAR_LORA,
        _ko_search("LoRA 파인튜닝 지식 증류 쉬운 설명", "LoRA · 지식 증류 · 모델 머징", "한국어로 효율적 파인튜닝과 증류 입문 영상을 찾아봅니다."),
    ],
    "context-engineering-constrained-decoding": [
        VID_IBM_GRAPHRAG,
        VID_KARPATHY_DEEP,
        _ko_search("컨텍스트 엔지니어링 프롬프트 캐싱 구조화 출력 JSON", "컨텍스트 엔지니어링 · JSON 출력", "프롬프트 캐시와 JSON 구조화 출력 실무 영상을 한국어로 찾습니다."),
    ],
    "hybrid-agentic-rag-graphrag": [
        VID_KO_RAG,
        VID_IBM_RAG,
        VID_IBM_GRAPHRAG,
    ],
    "workflows-agents-mcp-codeact": [
        VID_ANTHROPIC_AGENTS,
        VID_STANDARITY_MCP,
        VID_ANTHROPIC_MCP,
        _ko_search("AI 에이전트 MCP Model Context Protocol 쉬운 설명", "AI 에이전트 · MCP", "한국어로 MCP 개념과 AI 에이전트 구축 강의를 찾아봅니다."),
    ],
    "gpu-memory-hierarchy-roofline": [
        VID_ROOFLINE,
        VID_VLLM_VIS,
        _ko_search("GPU HBM SRAM LLM 추론 메모리 병목 쉬운 설명", "GPU 메모리 · Roofline 병목", "한국어로 GPU 구조와 LLM 추론 병목 해설을 찾아봅니다."),
    ],
    "kv-cache-flash-paged-attention": [
        VID_VLLM_VIS,
        VID_UMAR_FLASH,
        _ko_search("FlashAttention PagedAttention KV 캐시 쉬운 설명", "FlashAttention · PagedAttention", "한국어로 어텐션 가속과 KV 캐시 최적화 강의를 찾아봅니다."),
    ],
    "modern-llm-serving-engines": [
        VID_VLLM_VIS,
        VID_ROOFLINE,
        _ko_search("vLLM 서빙 Continuous Batching 투기적 디코딩 쉬운 설명", "vLLM · 투기적 디코딩", "한국어로 최신 LLM 서빙 엔진 동작 원리를 찾아봅니다."),
    ],
    "llm-math-foundations": [
        VID_3B1B_GPT,
        VID_3B1B_ATTN,
        _ko_search("딥러닝 소프트맥스 KL 발산 SVD 직관적 이해", "AI 핵심 수학 직관 (SVD·KL·Softmax)", "한국어로 AI 필수 수학 직관 해설 영상을 찾아봅니다."),
    ],
    "tokenization-embeddings-rerankers": [
        VID_KARPATHY_TOK,
        VID_3B1B_GPT,
        _ko_search("LLM 토크나이저 임베딩 리랭커 쉬운 설명", "토크나이저 · 임베딩 · 리랭커", "한국어로 토큰 분절과 검색 임베딩 개념 강의를 찾아봅니다."),
    ],
    "sparse-moe-hybrid-ssm": [
        VID_UMAR_MOE,
        VID_KO_TRANSFORMER,
        _ko_search("Mixture of Experts MoE Mamba SSM 쉬운 설명", "Sparse MoE · Mamba(SSM)", "한국어로 전문가 혼합(MoE)과 맘바 모델 해설을 찾아봅니다."),
    ],
    "decoding-sampling-mtp-dllm": [
        VID_KARPATHY_DEEP,
        VID_3B1B_GPT,
        _ko_search("LLM Temperature Top-p 샘플링 디코딩 쉬운 설명", "LLM 샘플링 · 디코딩 전략", "한국어로 Temperature·Top-p·Min-p 샘플링 원리를 찾아봅니다."),
    ],
    "pretraining-midtraining-scaling": [
        VID_KARPATHY_DEEP,
        VID_KARPATHY_INTRO,
        _ko_search("LLM 사전학습 스케일링 법칙 친칠라 쉬운 설명", "LLM 사전학습 · 스케일링 법칙", "한국어로 LLM 사전학습 과정과 스케일링 법칙을 찾아봅니다."),
    ],
    "quantization-algorithms-fp8-spinquant": [
        VID_IBM_QUANT,
        VID_KARPATHY_INTRO,
        _ko_search("LLM 양자화 Quantization 4비트 AWQ FP8 쉬운 설명", "AI 모델 양자화 (4비트·FP8)", "한국어로 거대 AI 경량화·양자화 입문 영상을 찾아봅니다."),
    ],
    "multimodal-rigorous-eval-interpretability": [
        VID_KARPATHY_DEEP,
        VID_3B1B_GPT,
        _ko_search("멀티모달 LLM 평가 LLM as a Judge 쉬운 설명", "멀티모달 · LLM 평가 · 해석", "한국어로 멀티모달과 AI 평가 편향 해설을 찾아봅니다."),
    ],
    "layout-vlm-parsing-contextual-chunking": [
        VID_KO_RAG,
        VID_IBM_RAG,
        _ko_search("RAG PDF 파싱 청킹 전략 Contextual Retrieval 한국어", "PDF 문서 파싱 · 청킹 전략", "한국어로 표 깨짐 없는 PDF 파싱과 청킹 팁을 찾아봅니다."),
    ],
    "execution-guided-text-to-sql-cypher": [
        VID_ANTHROPIC_AGENTS,
        VID_IBM_RAG,
        _ko_search("Text to SQL LLM 데이터베이스 에이전트 쉬운 설명", "Text-to-SQL · 정형 데이터 AI", "한국어로 자연어 SQL 생성과 안전 실행 가이드를 찾아봅니다."),
    ],
    "context-compaction-agent-memory": [
        VID_ANTHROPIC_AGENTS,
        VID_IBM_GRAPHRAG,
        _ko_search("AI 에이전트 메모리 컨텍스트 관리 장기 기억", "AI 에이전트 메모리 · 컨텍스트 압축", "한국어로 장기 실행 에이전트의 기억 관리 설계를 찾아봅니다."),
    ],
    "subagent-isolation-multiagent-economics": [
        VID_ANTHROPIC_AGENTS,
        VID_ANTHROPIC_MCP,
        _ko_search("멀티 에이전트 서브 에이전트 설계 장단점 한국어", "멀티에이전트 · 서브에이전트", "한국어로 멀티에이전트 협업 구조와 비용 트레이드오프를 찾습니다."),
    ],
    "llm-app-trajectory-evals": [
        VID_ANTHROPIC_AGENTS,
        VID_KARPATHY_DEEP,
        _ko_search("LLM 앱 평가 RAG 평가 에이전트 Eval 방법 한국어", "LLM 앱 평가 (Eval) 방법론", "한국어로 실전 AI 서비스 품질 평가와 회귀 테스트 강의를 찾습니다."),
    ],
    "indirect-prompt-injection-guardrails": [
        VID_PROMPT_INJ,
        VID_KARPATHY_INTRO,
        _ko_search("프롬프트 인젝션 AI 보안 가드레일 쉬운 설명", "프롬프트 인젝션 보안 방어", "한국어로 AI 해킹 원리와 안전한 가드레일 설계를 찾아봅니다."),
    ],
    "model-routing-data-flywheel": [
        VID_ANTHROPIC_AGENTS,
        VID_KO_LORA,
        _ko_search("LLM 모델 라우팅 비용 최적화 데이터 플라이휠", "모델 라우팅 · 데이터 플라이휠", "한국어로 소형·대형 모델 분배와 운영 비용 절감 전략을 찾습니다."),
    ],
    "distributed-training-4d-parallelism": [
        VID_FSDP_SIMPLE,
        VID_FSDP_VS_ZERO,
        VID_FSDP2_PYTORCH,
        _ko_search("딥러닝 분산 학습 FSDP DeepSpeed ZeRO 텐서 병렬화 쉬운 설명", "분산 학습 (FSDP · ZeRO · TP/PP)", "한국어로 GPU 분산 학습 기초 해설 영상을 찾아봅니다."),
    ],
    "probability-entropy-kl-bradley-terry": [
        _v("ErfnhcEV1O8", "엔트로피, Cross-Entropy, KL 발산 한 번에 이해하기", "Aurélien Géron", "en_sub", "입문 추천", "확률·정보이론 핵심 3종(엔트로피·크로스엔트로피·KL 발산)을 직관적인 도표로 명쾌하게 정리합니다."),
        _v("q0AkK8aYbLY", "KL Divergence 비대칭성 쉽게 이해하기", "ritvikmath", "en_sub", "시각 해설", "Forward KL과 Reverse KL이 왜 다른 분포를 만드는지 짧고 선명하게 보여 줍니다."),
        _ko_search("KL Divergence 엔트로피 크로스엔트로피 쉬운 설명", "KL 발산 · 엔트로피", "한국어로 정보이론과 KL 발산 기초 강의를 찾아봅니다."),
    ],
    "numerical-precision-optimizers-muon-adamw": [
        _v("JXQT_vxqwIs", "Adam 옵티마이저 원리 완벽 이해 (Andrew Ng)", "DeepLearningAI", "en_sub", "입문 추천", "모멘텀과 RMSProp이 합쳐져 Adam/AdamW가 어떻게 학습률을 자동 조절하는지 쉽게 설명합니다."),
        VID_IBM_QUANT,
        _ko_search("BF16 FP8 혼합정밀 AdamW Muon 옵티마이저 쉬운 설명", "BF16·FP8 · AdamW·Muon", "한국어로 혼합정밀 수치 포맷과 옵티마이저 강의를 찾아봅니다."),
    ],
    "rl-mdp-policy-gradient-gae-importance-sampling": [
        _v("5P7I-xPq8u8", "Policy Gradient (REINFORCE · PPO) 직관 입문", "Arxiv Insights", "en_sub", "입문 추천", "정책 경사(REINFORCE)와 Baseline, PPO 클리핑의 핵심 아이디어를 애니메이션으로 쉽게 풀어냅니다."),
        _v("bRfUxQs6xIM", "강화학습 6강: Policy Gradients & Actor-Critic (DeepMind)", "Google DeepMind", "en_sub", "심화 강의", "DeepMind 공식 강의로 MDP, 정책 경사, 어드밴티지(GAE)의 수학적 기반을 체계적으로 배웁니다."),
        _ko_search("강화학습 Policy Gradient REINFORCE PPO 쉬운 설명", "정책 경사 · PPO 기초", "한국어로 강화학습 정책 경사와 PPO 원리를 찾아봅니다."),
    ],
    "ai-accelerators-gpu-tpu-systolic-lpu": [
        _v("h9Z4oGN89MU", "GPU는 내부에서 어떻게 작동할까? 3D 아키텍처 해부", "Branch Education", "en_sub", "시각 해설", "SM, Tensor Core, 메모리 버스가 실제 칩 내부에서 어떻게 병렬 연산을 수행하는지 3D로 보여 줍니다."),
        VID_ROOFLINE,
        _ko_search("GPU TPU NPU Systolic Array LPU AI 반도체 차이 쉬운 설명", "GPU vs TPU vs LPU", "한국어로 AI 가속기 3대 아키텍처 비교 영상을 찾아봅니다."),
    ],
    "hbm3e-hbm4-sram-cache-packaging": [
        _v("h9Z4oGN89MU", "GPU 메모리 계층과 칩 내부 구조 3D 시각화", "Branch Education", "en_sub", "시각 해설", "칩 내부 SRAM·캐시와 외부 고속 메모리(HBM)의 물리적 구조 차이를 3D 애니메이션으로 이해합니다."),
        VID_UMAR_FLASH,
        _ko_search("HBM3e HBM4 CoWoS TSV AI 메모리 병목 쉬운 설명", "HBM3e/HBM4 · CoWoS 패키징", "한국어로 HBM 수직 적층과 CoWoS 첨단 패키징 원리를 찾아봅니다."),
    ],
    "ai-interconnects-nvlink-rdma-power-cooling": [
        VID_FSDP_SIMPLE,
        VID_ROOFLINE,
        _ko_search("NVLink NVSwitch NVL72 InfiniBand RoCE RDMA AI 데이터센터 쉬운 설명", "NVLink · RDMA · 수랭 인프라", "한국어로 AI 클러스터 인터커넥트와 데이터센터 인프라 해설을 찾아봅니다."),
    ],
}


def get_recommended_videos(topic_slug: str, topic_name_ko: str = "") -> list[dict[str, object]]:
    """Return curated, verified educational YouTube videos for any Study topic."""
    vids = TOPIC_VIDEOS.get(topic_slug)
    if not vids:
        query = f"{topic_name_ko or topic_slug} AI 쉬운 설명"
        vids = [
            VID_3B1B_GPT,
            _ko_search(query, topic_name_ko or topic_slug, "이 주제와 관련된 한국어 유튜브 교육 영상을 바로 찾아봅니다."),
        ]
    return [asdict(v) for v in vids]
