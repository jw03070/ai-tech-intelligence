/**
 * Beginner-friendly Plain-Korean AI/LLM Glossary for inline click/tap explanations.
 * Matched automatically inside Study documents and Radar summaries so difficult jargon
 * can be understood instantly without leaving the page.
 */

export interface GlossaryEntry {
  key: string;
  label: string;
  shortKo: string;
  analogyKo: string;
  aliases: string[];
}

export const AI_GLOSSARY: GlossaryEntry[] = [
  {
    key: "backpropagation",
    label: "오차역전파 (Backpropagation)",
    shortKo: "AI가 틀린 오차(Loss)를 출력에서 입력 방향으로 거꾸로 되짚어, 수십억 개 가중치 각각의 책임 비율을 단 1번에 계산하는 핵심 학습 원리입니다.",
    analogyKo: "요리가 너무 짰을 때 조리 과정을 거꾸로 되짚어 '소금 넣는 단계를 줄이자'고 찾아내는 복기 과정과 같아요.",
    aliases: ["Backpropagation", "오차역전파", "역전파"],
  },
  {
    key: "gradient-descent",
    label: "경사하강법 (Gradient Descent)",
    shortKo: "기울기(경사)를 따라 오차가 작아지는 내리막 방향으로 가중치 숫자를 조금씩 수정하며 정답에 가까워지는 최적화 방법입니다.",
    analogyKo: "안개 낀 산에서 발밑 경사만 느끼며 가장 낮은 골짜기(오차 0)로 한 걸음씩 내려가는 것과 같아요.",
    aliases: ["Gradient Descent", "경사하강법", "AdamW"],
  },
  {
    key: "seq2seq",
    label: "Seq2Seq (인코더-디코더)",
    shortKo: "입력 문장을 읽는 인코더와 출력 문장을 쓰는 디코더를 이어 붙여 번역·요약을 수행하는 신경망 구조입니다.",
    analogyKo: "통역사가 영어 문장을 끝까지 들은 뒤(인코더) 한국어로 옮겨 말하는(디코더) 2단계 구조예요.",
    aliases: ["Seq2Seq", "RNN", "LSTM"],
  },
  {
    key: "self-attention",
    label: "Self-Attention (자기 어텐션)",
    shortKo: "문장 속 모든 단어가 순서대로 기다리지 않고 한꺼번에 서로를 바라보며 관련도를 계산해 문맥을 파악하는 트랜스포머의 심장입니다.",
    analogyKo: "원탁 회의에서 모든 참석자가 동시에 눈을 맞추며 '그것'이 누구를 가리키는지 바로 파악하는 것과 같아요.",
    aliases: ["Self-Attention", "Multi-Head Attention", "Positional Encoding", "위치 인코딩"],
  },
  {
    key: "perplexity",
    label: "Perplexity (혼란도) & Causal Mask",
    shortKo: "Perplexity는 AI가 다음 단어를 고를 때 평균 몇 개 후보 사이에서 망설이는지 보여 주는 성적표이고, Causal Mask는 학습 중 미래 정답을 가리는 가림판입니다.",
    analogyKo: "Perplexity가 5라면 평균 5지선다 정도만 고민할 만큼 똑똑하다는 뜻이고, Causal Mask는 문제집 정답을 가리는 종이예요.",
    aliases: ["Perplexity", "Causal Mask", "Cross-Entropy", "Teacher Forcing"],
  },
  {
    key: "scaling-laws",
    label: "스케일링 법칙 (Scaling Laws)",
    shortKo: "모델 크기(N), 데이터 양(D), GPU 연산량(C)을 키울수록 AI 오차가 예측 가능한 거듭제곱 법칙으로 꾸준히 줄어든다는 발견입니다.",
    analogyKo: "공부 시간과 교재 권수를 균형 있게(Chinchilla 1:20) 늘릴수록 모의고사 점수가 공식처럼 꾸준히 오르는 현상이에요.",
    aliases: ["Scaling Laws", "스케일링 법칙", "Chinchilla", "Kaplan"],
  },
  {
    key: "subword-tokenization",
    label: "서브워드 토크나이징 (BPE · WordPiece · Unigram)",
    shortKo: "문장을 단어 통째로도, 글자 1개씩도 아닌 '자주 나오는 글자 조각(서브워드)'으로 잘라 신조어(OOV)를 없애고 문장 길이도 짧게 유지하는 기술입니다.",
    analogyKo: "모든 영어 단어를 통째로 외우는 대신 자주 쓰는 접두사·어근 레고 블록으로 조립해 읽는 방법이에요.",
    aliases: ["WordPiece", "Unigram", "SentencePiece", "OOV", "Word2Vec"],
  },
  {
    key: "kv-cache",
    label: "KV 캐시 (KV Cache)",
    shortKo: "AI가 이미 읽은 대화 내용을 다시 계산하지 않으려고 메모리에 저장해 두는 '대화 메모장'입니다.",
    analogyKo: "시험 볼 때 앞 페이지 내용을 매번 처음부터 다시 읽지 않고 옆에 적어 둔 핵심 메모지와 같아요.",
    aliases: ["KV Cache", "KV 캐시"],
  },
  {
    key: "mla",
    label: "MLA (Multi-head Latent Attention)",
    shortKo: "대화 메모장(KV 캐시)을 핵심 요약본으로 10분의 1 수준까지 꾹 압축해 긴 글을 처리하는 최신 기술입니다.",
    analogyKo: "두꺼운 전공책 10권 대신 A4 요약지 1장만 책상에 올려두고 시험 보는 방식이에요.",
    aliases: ["MLA", "Multi-head Latent Attention"],
  },
  {
    key: "gqa",
    label: "GQA (Grouped-Query Attention)",
    shortKo: "여러 어텐션 담당자가 같은 기억(KV)을 조별로 함께 공유해 메모리를 크게 아끼는 구조입니다.",
    analogyKo: "학생 8명이 교과서를 1권씩 따로 사지 않고 4명씩 짝지어 함께 보는 것과 같아요.",
    aliases: ["GQA", "Grouped-Query Attention"],
  },
  {
    key: "rope",
    label: "RoPE (회전 위치 인코딩)",
    shortKo: "문장 속 단어들이 몇 번째 자리에 있는지 시계 바늘 각도처럼 표시해 순서를 알려 주는 기술입니다.",
    analogyKo: "줄 선 사람들에게 각자 다른 시계 시각을 붙여 두어, 둘 사이의 거리를 각도 차이로 바로 아는 원리예요.",
    aliases: ["RoPE", "YaRN"],
  },
  {
    key: "rag",
    label: "RAG (검색 증강 생성)",
    shortKo: "AI가 기억에만 의존해 지어내지 않고, 사내 문서나 최신 자료를 먼저 검색해서 읽고 답하는 방식입니다.",
    analogyKo: "암기 시험 대신 교과서를 펼쳐 놓고 근거 페이지를 찾아 답을 적는 '오픈북 시험'이에요.",
    aliases: ["RAG", "Hybrid RAG", "Agentic RAG"],
  },
  {
    key: "graphrag",
    label: "GraphRAG",
    shortKo: "문서 속 인물·사건·개념들을 점과 선(관계도)으로 미리 연결해 두고 전체 흐름을 요약해 답하는 검색 방식입니다.",
    analogyKo: "책 색인만 찾는 대신, 등장인물 관계도 지도를 먼저 그려 두고 전체 줄거리를 설명하는 것과 같아요.",
    aliases: ["GraphRAG"],
  },
  {
    key: "reranker",
    label: "리랭커 (Reranker)",
    shortKo: "1차로 빠르게 찾은 후보 문서 50개를 질문과 하나씩 꼼꼼히 대조해 진짜 정답 5개만 골라내는 심사관 모델입니다.",
    analogyKo: "서류 전형(빠른 검색)으로 50명을 뽑은 뒤, 심층 면접(리랭커)으로 최종 5명을 뽑는 과정이에요.",
    aliases: ["Reranker", "리랭커"],
  },
  {
    key: "bm25",
    label: "BM25 (키워드 검색)",
    shortKo: "질문에 들어 있는 정확한 단어·고유명사·에러코드가 문서에 얼마나 잘 일치하는지 점수를 매기는 전통 검색법입니다.",
    analogyKo: "책 맨 뒤 '찾아보기(색인)'에서 정확한 제품 번호나 사람 이름을 바로 찾는 것과 같아요.",
    aliases: ["BM25"],
  },
  {
    key: "lora",
    label: "LoRA / PEFT",
    shortKo: "수천억 원짜리 AI 본체는 건드리지 않고, 1% 크기의 얇은 추가 부품만 학습해 적은 비용으로 맞춤 AI를 만드는 기술입니다.",
    analogyKo: "집 전체를 새로 짓지 않고 벽지(얇은 필름)만 새로 붙여 분위기를 바꾸는 것과 같아요.",
    aliases: ["LoRA", "DoRA", "QLoRA", "PEFT", "Multi-LoRA"],
  },
  {
    key: "dpo",
    label: "DPO (직접 선호도 최적화)",
    shortKo: "복잡한 심판 AI 없이 '사람이 좋아하는 답은 확률을 올리고, 싫어하는 답은 낮추는' 간단한 취향 맞춤 학습법입니다.",
    analogyKo: "두 가지 답안을 나란히 놓고 '이게 더 좋아'라고 골라 주며 말투와 태도를 교정하는 과외예요.",
    aliases: ["DPO"],
  },
  {
    key: "grpo",
    label: "GRPO / RLVR (추론 강화학습)",
    shortKo: "수학·코딩처럼 정답이 확실한 문제를 여러 번 풀어 보고, 정답을 맞힌 풀이 습관을 스스로 강화해 추론력을 키우는 훈련법입니다.",
    analogyKo: "기출문제를 여러 방법으로 풀어 본 뒤, 채점기로 맞힌 풀이법만 집중 복습하며 실력을 키우는 자습이에요.",
    aliases: ["GRPO", "DAPO", "RLVR"],
  },
  {
    key: "sft",
    label: "SFT (지도 미세조정)",
    shortKo: "AI에게 '질문-모범답안' 예시를 수천~수만 쌍 보여 주고 그대로 따라 답하게 가르치는 기초 훈련입니다.",
    analogyKo: "초보 학생이 모범 답안지를 보고 풀이 형식과 대화 예절을 먼저 따라 익히는 단계예요.",
    aliases: ["SFT"],
  },
  {
    key: "moe",
    label: "Sparse MoE (전문가 혼합)",
    shortKo: "AI 뇌를 여러 전문가로 나누고, 질문마다 딱 필요한 소수 전문가(5~15%)만 깨워 속도와 비용을 크게 아끼는 구조입니다.",
    analogyKo: "종합병원에서 감기 환자가 오면 의사 100명 전원이 아니라 내과 의사 2명만 진료하는 방식이에요.",
    aliases: ["Sparse MoE", "MoE"],
  },
  {
    key: "ssm",
    label: "SSM / Mamba",
    shortKo: "글이 아무리 길어져도 메모리 크기가 늘어나지 않고 일정하게 유지되는 초고속 선형 순환 모델 구조입니다.",
    analogyKo: "지금까지 읽은 내용을 한 장짜리 요약 메모로 계속 덮어쓰며 빠르게 읽어 나가는 독서법이에요.",
    aliases: ["SSM", "Mamba", "Mamba-2"],
  },
  {
    key: "flashattention",
    label: "FlashAttention",
    shortKo: "정확도는 100% 똑같이 유지하면서 느린 메모리 왕복만 확 줄여 AI 계산 속도를 3배 이상 높여 주는 필수 최적화 기술입니다.",
    analogyKo: "요리사가 먼 창고를 100번 왕복하는 대신, 재료를 작은 바구니에 담아 도마 위에서 한 번에 끝내는 요령이에요.",
    aliases: ["FlashAttention", "FlashAttention-2", "FlashAttention-3"],
  },
  {
    key: "pagedattention",
    label: "PagedAttention",
    shortKo: "대화 메모리(KV 캐시)를 작은 블록 단위로 쪼개 필요한 만큼만 배정해 메모리 낭비(60%)를 없앤 vLLM의 핵심 기술입니다.",
    analogyKo: "1인 손님에게 10인용 단체룸을 미리 비워 두지 않고 딱 필요한 객실만 실시간 배정하는 호텔 운영과 같아요.",
    aliases: ["PagedAttention"],
  },
  {
    key: "radixattention",
    label: "RadixAttention / 프리픽스 캐시",
    shortKo: "여러 질문이 똑같은 안내문으로 시작할 때, 이미 계산해 둔 앞부분 기억을 버리지 않고 함께 재사용하는 기술입니다.",
    analogyKo: "시험지 맨 앞 공통 안내문을 매번 새로 읽지 않고 한 번 읽은 기억을 모든 문제에 재활용하는 거예요.",
    aliases: ["RadixAttention", "Prefix Caching", "Prefix Cache", "프리픽스 캐시"],
  },
  {
    key: "roofline",
    label: "Roofline 모델 (지붕선 분석)",
    shortKo: "AI 속도가 느린 이유가 'GPU 계산력 부족'인지 '메모리에서 데이터 옮기는 속도 부족'인지 판별하는 분석 모델입니다.",
    analogyKo: "음식이 늦게 나오는 이유가 '요리사 손이 느려서'인지 '창고에서 재료 나르는 복도가 좁아서'인지 진단하는 표예요.",
    aliases: ["Roofline"],
  },
  {
    key: "hbm-sram",
    label: "HBM / SRAM",
    shortKo: "HBM은 GPU의 큰 창고 메모리(80GB)이고, SRAM은 계산기 바로 옆에 붙은 아주 작지만 10배 이상 초고속인 작업 도마(20MB)입니다.",
    analogyKo: "HBM은 넓은 식자재 창고, SRAM은 요리사 바로 앞의 작은 도마라고 생각하시면 됩니다.",
    aliases: ["HBM", "HBM3e", "SRAM"],
  },
  {
    key: "quantization",
    label: "양자화 (Quantization)",
    shortKo: "AI 내부 숫자의 소수점 자리(16비트→4~8비트)를 가볍게 줄여 메모리 사용량을 최대 75% 아끼는 압축 기술입니다.",
    analogyKo: "눈으로는 거의 똑같아 보이지만 용량은 1/4로 줄어든 고효율 사진 압축과 같아요.",
    aliases: ["Quantization", "양자화", "AWQ", "GPTQ", "SpinQuant", "QuaRot", "FP8", "NVFP4", "QAT"],
  },
  {
    key: "vllm",
    label: "vLLM / SGLang",
    shortKo: "수많은 사용자가 동시에 접속해도 AI가 빠르게 답하도록 메모리와 요청 순서를 최적화해 주는 대표 오픈소스 서빙 엔진입니다.",
    analogyKo: "주문이 밀려드는 인기 식당에서 주방 동선과 테이블 회전을 완벽히 정리해 주는 전문 지배인이에요.",
    aliases: ["vLLM", "SGLang"],
  },
  {
    key: "speculative",
    label: "투기적 디코딩 (Speculative Decoding)",
    shortKo: "빠른 작은 AI가 몇 글자를 먼저 예상해 쓰고, 똑똑한 큰 AI가 한 번에 OK/수정 검사를 해서 품질 손실 없이 2배 빨라지는 기술입니다.",
    analogyKo: "보조 작가가 초안을 빠르게 써 놓으면 수석 작가가 한 번에 훑고 승인·수정해서 원고 속도를 2배 높이는 방식이에요.",
    aliases: ["Speculative Decoding", "투기적 디코딩", "MTP"],
  },
  {
    key: "mcp",
    label: "MCP (Model Context Protocol)",
    shortKo: "AI가 달력·노션·DB·파일 같은 외부 프로그램과 안전하게 데이터를 주고받기 위해 만든 통일된 연결 표준입니다.",
    analogyKo: "기기마다 다르던 충전기를 하나로 통일한 'AI계의 USB-C 표준 단자'라고 이해하시면 딱 맞아요.",
    aliases: ["MCP", "FastMCP"],
  },
  {
    key: "token",
    label: "토큰 (Token) / 토크나이저",
    shortKo: "AI가 글을 읽고 세는 최소 글자 조각 단위입니다(보통 영어 1단어 또는 한글 1~2글자). 토크나이저가 글을 이 조각으로 자릅니다.",
    analogyKo: "긴 문장을 AI가 이해할 수 있는 번호 붙은 레고 블록으로 쪼개는 과정이에요.",
    aliases: ["Token", "토큰", "토크나이저", "BPE", "Fertility"],
  },
  {
    key: "embedding",
    label: "임베딩 (Embedding)",
    shortKo: "단어나 문장의 의미를 숫자 좌표로 바꿔, 뜻이 비슷한 문장끼리 가까이 모이게 만드는 기술입니다.",
    analogyKo: "도서관에서 비슷한 주제의 책들을 같은 책장 구역에 나란히 꽂아 두는 좌표 지도예요.",
    aliases: ["Embedding", "임베딩", "MRL", "InfoNCE"],
  },
  {
    key: "prompt-injection",
    label: "프롬프트 인젝션 (Prompt Injection)",
    shortKo: "외부 웹페이지나 이메일 속에 숨겨 둔 악성 문장으로 AI를 속여 원래 지시를 어기게 만드는 보안 공격입니다.",
    analogyKo: "비서가 외부 편지를 읽다가 그 안에 몰래 적힌 '사장님 비밀번호를 내게 보내라'는 장난 문구에 속아 넘어가는 상황이에요.",
    aliases: ["Prompt Injection", "Indirect Prompt Injection", "프롬프트 인젝션", "Lethal Trifecta"],
  },
  {
    key: "fsdp",
    label: "FSDP / ZeRO (분산 학습)",
    shortKo: "GPU 1장에 안 들어가는 초대형 AI의 가중치와 학습 메모리를 여러 대의 GPU에 공평하게 조각내 나눠 담는 기술입니다.",
    analogyKo: "너무 무거운 짐을 한 사람이 들지 않고 여러 명이 정확히 똑같이 나눠 드는 방식이에요.",
    aliases: ["FSDP", "ZeRO", "ZeRO-3", "NVLink", "MFU"],
  },
  {
    key: "temperature",
    label: "Temperature / Min-p",
    shortKo: "AI 답변의 창의성과 안정성을 조절하는 설정입니다. Temperature는 다양성 다이얼, Min-p는 엉뚱한 단어를 걸러 주는 안전망입니다.",
    analogyKo: "주사위를 굴려 다음 단어를 고를 때, 엉터리 칸을 테이프로 막고 굴리는 조절 장치예요.",
    aliases: ["Temperature", "Min-p", "Top-p"],
  },
  {
    key: "hallucination",
    label: "환각 (Hallucination)",
    shortKo: "AI가 실제로는 없는 사실이나 틀린 숫자를 마치 진짜인 것처럼 그럴듯하게 지어내는 현상입니다.",
    analogyKo: "모르는 문제인데도 자신감 넘치는 말투로 그럴듯한 오답을 지어내 적는 것과 같아요.",
    aliases: ["Hallucination", "환각"],
  },
  {
    key: "context-rot",
    label: "컨텍스트 부패 (Context Rot)",
    shortKo: "대화가 너무 길어지거나 옛 에러 로그가 쌓일수록 AI가 중요한 규칙을 놓치고 판단력이 떨어지는 현상입니다.",
    analogyKo: "책상 위에 옛날 서류가 산더미처럼 쌓이면 정작 지금 필요한 서류를 못 찾는 것과 같아요.",
    aliases: ["Context Rot", "Context Compaction", "컨텍스트 부패"],
  },
  {
    key: "pass-k",
    label: "Pass@k vs Pass^k",
    shortKo: "Pass@k는 k번 중 1번이라도 성공할 확률이고, Pass^k는 k번 연속으로 매번 일관되게 성공할 진짜 실무 신뢰도입니다.",
    analogyKo: "자유투를 5번 던져 '1번 넣기'와 '5번 연속 다 넣기'의 차이처럼 실무에서는 일관성이 훨씬 중요해요.",
    aliases: ["Pass@k", "Pass^k", "Pass^3", "Pass^5"],
  },
  {
    key: "sae",
    label: "SAE (희소 오토인코더)",
    shortKo: "복잡하게 뒤엉킨 AI 내부 신호를 사람이 이해할 수 있는 개별 개념 스위치(예: 환각, 안전, 코딩)로 분해해 관찰하는 도구입니다.",
    analogyKo: "AI의 머릿속에서 어떤 생각이 켜지고 꺼지는지 들여다보는 뇌 MRI 촬영기 같아요.",
    aliases: ["SAE", "Sparse Autoencoder"],
  },
];

// Build lookup map & single regex sorted longest-first to avoid partial alias shadowing
export const GLOSSARY_BY_ALIAS: Record<string, GlossaryEntry> = {};
const allAliases: string[] = [];

for (const entry of AI_GLOSSARY) {
  for (const alias of entry.aliases) {
    GLOSSARY_BY_ALIAS[alias.toLowerCase()] = entry;
    allAliases.push(alias);
  }
}

allAliases.sort((a, b) => b.length - a.length);

function escapeRegex(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// Match English acronyms on word boundaries and Korean terms directly
const regexParts = allAliases.map((alias) => {
  const escaped = escapeRegex(alias);
  if (/^[A-Za-z0-9^@_-]+$/.test(alias)) {
    return `(?<![A-Za-z0-9_])${escaped}(?![A-Za-z0-9_])`;
  }
  return escaped;
});

export const GLOSSARY_REGEX = new RegExp(`(${regexParts.join("|")})`, "gi");
