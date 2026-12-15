"""Wave 1 Track B — LLM Applications & Agent Engineering High-Density Curriculum & Question Bank."""

from __future__ import annotations

from apps.api.services.study_service import EvidenceSeed, QuestionSeed, StudyDocSeed

DOCS: list[StudyDocSeed] = [
    # ==================== Topic 4: context-engineering-constrained-decoding (Lv.2-4) ====================
    StudyDocSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=2,
        title="Prefix-Cache 친화적 컨텍스트 설계와 FSM 기반 제약 디코딩 구조",
        body_markdown=r"""# 컨텍스트 엔지니어링 & 제약 디코딩 — Lv.2 핵심 구조와 원리

## 1. 정량적 문제의식
에이전트가 10턴 동안 20,000토큰의 시스템·도구 정의를 매 턴 전송할 때, **Prefix Cache 적중률이 90%**이면 실제 Prefill 연산은 턴당 2,000토큰만 수행해 **입력 비용을 80% 이상, TTFT를 4~8배 절감**합니다. 반대로 시스템 프롬프트 첫 줄에 초 단위 타임스탬프(`current_time: 09:12:41`)나 동적 RAG 청크를 삽입하면 자기회귀 Causal Mask 특성 때문에 **1번 토큰 이후의 모든 KV Cache가 매 턴 100% 무효화**됩니다.
또한 비정형 출력 후 정규식으로 JSON을 파싱하면 복잡한 중첩 스키마에서 **5~18%의 파싱 실패율**이 발생하지만, **Constrained Decoding(FSM/CFG)**은 디코딩 단계에서 문법에 어긋나는 토큰 로짓을 $-\infty$로 마스킹하여 **스키마 준수율 100%**를 보장합니다.

---

## 2. 3단 프롬프트 레이아웃 & 제약 디코딩 흐름

```mermaid
flowchart LR
    P1["1단: 완전 정적 프리픽스 (System + Tool Schema + Fixed Few-Shot)"] --> P2["2단: Append-Only 대화·도구 실행 이력"]
    P2 --> P3["3단: 말미 동적 상태 (현재 시각 · 최신 검색 청크 · 사용자 질의)"]
    P3 --> LLM["LLM Forward -> 로짓 벡터 z ∈ R^V"]
    FSM["JSON Schema / CFG -> 컴파일된 FSM/PDA 허용 토큰 마스크"] --> MASK["불법 토큰 로짓 -inf 마스킹"]
    LLM --> MASK --> OUT["100% 스키마 보장 JSON / Tool Call"]
```

---

## 3. 핵심 오개념 교정 FAQ
- **Q1. "시스템 프롬프트 중간에 10단어만 바뀌었으니 나머지 19,990토큰의 KV Cache는 대부분 재사용된다?"**
  - **교정**: **거짓입니다.** 디코더 Transformer의 Causal Self-Attention에서 $t$번째 토큰의 Key/Value는 $1 \dots t$ 모든 선행 토큰에 의존합니다. 앞쪽 10번째 토큰이 바뀌면 10번 이후의 모든 KV 블록 해시가 달라져 캐시가 전부 깨집니다.
- **Q2. "JSON Schema 제약 디코딩을 걸면 모델의 추론 정확도까지 같이 올라간다?"**
  - **교정**: Tam et al.("Let Me Speak Freely?") 실증처럼, 복잡한 추론 문제에서 추론 과정 없이 즉시 JSON 키-값 출력을 강제하면 정확도가 **10~20% 하락**할 수 있습니다. 반드시 자유 텍스트 `<think>` 또는 `reasoning` 필드를 먼저 생성한 뒤 최종 JSON 필드로 구조화해야 합니다.
""",
        spoken_script_ko=(
            "컨텍스트 엔지니어링과 제약 디코딩 레벨 투 구조 해설입니다. "
            "멀티턴 에이전트에서 프리픽스 캐시 적중률이 구십 퍼센트만 되어도 입력 토큰 비용과 첫 토큰 지연이 수 배 줄어듭니다. "
            "하지만 시스템 프롬프트 맨 앞에 초 단위 현재 시각이나 매번 바뀌는 검색 결과를 넣으면, 자기회귀 어텐션의 인과 구조 때문에 그 뒤의 이만 토큰 캐시가 통째로 무효화됩니다. "
            "따라서 완전 정적인 시스템과 도구 정의를 최상단에 고정하고, 대화 이력은 뒤에만 추가하며, 동적 변수는 맨 마지막에 배치하는 삼단 레이아웃이 필수입니다. "
            "또한 제이슨 스키마를 백 퍼센트 지키기 위해 문법 제약 디코딩을 쓸 때는, 추론을 강제 포맷에 가두지 말고 먼저 자유롭게 추론한 뒤 마지막 결과만 구조화해야 정확도 저하를 막을 수 있습니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="구조화 포맷(JSON/XML)을 사고 과정 없이 직접 강제하면 추론 벤치마크(GSM8K 등) 정확도가 자유 형식 대비 유의미하게 하락하며, 추론 후 2단계 구조화가 이를 회복시킨다.",
                source_url="https://arxiv.org/abs/2408.02442",
                source_locator="Tam et al. (2024, Let Me Speak Freely?), Section 4, Table 1-2",
                experiment_setup="GPT/Claude/Llama 계열에서 자유 형식 vs 제약 JSON 직접 생성 정확도 비교",
            ),
            EvidenceSeed(
                claim_text="XGrammar는 어휘를 컨텍스트 독립적 토큰과 의존적 토큰으로 사전 분할해 CPU 마스킹 오버헤드를 40마이크로초 이하로 낮추어 거의 0에 가까운 지연으로 CFG 제약 디코딩을 수행한다.",
                source_url="https://arxiv.org/abs/2411.15100",
                source_locator="Dong et al. (2024, XGrammar), Section 3-4, Figure 5",
                experiment_setup="Llama-3.1-8B/70B JSON Schema 디코딩에서 Outlines 대비 최대 100배 마스크 생성 가속",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=3,
        title="Prefix Cache 무효화 비용 계산 및 FSM/CFG 로짓 마스킹 구현",
        body_markdown=r"""# 컨텍스트 엔지니어링 & 제약 디코딩 — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
10턴 멀티턴 에이전트에서 고정 시스템·도구 정의 $L_{\text{sys}} = 16,000$ 토큰, 턴당 신규 대화 $\Delta = 1,000$ 토큰일 때 총 누적 입력 토큰은 $\sum_{k=0}^{9}(16000 + 1000k) = 205,000$ 토큰입니다.
- **Prefix Cache 유지 설계**: 실제 신규 Prefill 토큰은 $16,000 + 9 \times 1,000 = 25,000$ 토큰(**캐시 적중률 87.8%**, Prefill FLOPs **8.2배 절감**).
- **상단 동적 변수 삽입(안티패턴)**: 매 턴 1번 블록이 깨져 **205,000 토큰 전량 재계산** → TTFT가 120ms에서 **980ms**로 8배 악화됩니다.
- **Constrained Decoding 오버헤드**: 어휘 크기 $V = 128,256$에서 매 스텝 모든 토큰을 정규식으로 검사하면 15~30ms가 소요되어 Decode 시간(15ms/token)을 2배로 지연시킵니다. **XGrammar / Outlines**는 FSM 상태별 허용 비트마스크를 사전 컴파일하여 마스킹 오버헤드를 **< 0.05 ms(0.3% 미만)**로 줄입니다.

---

## 2. 정밀 수식, State Machine 및 Failure Mode (`Exact Mechanics`)
디코딩 스텝 $t$에서 어휘 로짓 $z_t \in \mathbb{R}^{V}$와 현재 문법 오토마타(FSM/PDA) 상태 $s_t \in \mathcal{S}$가 주어질 때 허용 토큰 집합 $\mathcal{A}(s_t) \subseteq \{1,\dots,V\}$에 대한 마스크 $m(s_t) \in \{0, -\infty\}^V$를 적용합니다:
$$p(y_t = v \mid y_{<t}, s_t) = \frac{\exp\left(z_{t,v} + m_v(s_t)\right)}{\sum_{u \in \mathcal{A}(s_t)} \exp(z_{t,u})}, \quad s_{t+1} = \delta(s_t, y_t)$$
- **JSON Schema / State Machine Failure Mode**:
  1. *Tokenization Boundary Mismatch*: BPE 토큰 `"\": \""`처럼 여러 JSON 구문 문자가 하나의 토큰에 합쳐져 있어 문자 단위 FSM이 아닌 **토큰-경계 확장 FSM 인덱스**가 필요합니다.
  2. *Reasoning Collapse*: `{"answer": 42}`처럼 답 키가 근거 키보다 먼저 오도록 스키마 순서를 정의하면 모델이 추론 전에 답을 확정해 버립니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import hashlib
import math
from dataclasses import dataclass


@dataclass
class PrefixCacheStats:
    total_input_tokens: int
    cached_tokens: int
    computed_prefill_tokens: int
    hit_rate: float


def simulate_prefix_cache_blocks(
    turns_token_blocks: list[list[str]], block_size: int = 16
) -> PrefixCacheStats:
    # Simulates Radix/Block prefix cache matching (exact sequential hash chain).
    cache_hashes: set[str] = set()
    total_tokens = 0
    cached_tokens = 0

    for blocks in turns_token_blocks:
        prev_hash = "ROOT"
        cache_alive = True
        for blk in blocks:
            total_tokens += block_size
            chain_hash = hashlib.sha256(f"{prev_hash}|{blk}".encode()).hexdigest()
            if cache_alive and chain_hash in cache_hashes:
                cached_tokens += block_size
            else:
                cache_alive = False
                cache_hashes.add(chain_hash)
            prev_hash = chain_hash

    computed = total_tokens - cached_tokens
    return PrefixCacheStats(
        total_input_tokens=total_tokens,
        cached_tokens=cached_tokens,
        computed_prefill_tokens=computed,
        hit_rate=round(cached_tokens / max(1, total_tokens), 4),
    )


class FSMConstrainedMasker:
    # Minimal precompiled FSM logit masker guaranteeing 100% grammar compliance.

    def __init__(self, vocab: list[str], transitions: dict[int, dict[str, int]]) -> None:
        self.vocab = vocab
        self.transitions = transitions
        # Precompile allowed token IDs per FSM state (O(1) lookup at decode time)
        self.state_allowed_ids: dict[int, set[int]] = {}
        for state, edge_map in transitions.items():
            self.state_allowed_ids[state] = {
                tid for tid, tok in enumerate(vocab) if tok in edge_map
            }

    def mask_and_sample_greedy(self, state: int, logits: list[float]) -> tuple[int, str, int]:
        allowed = self.state_allowed_ids.get(state, set())
        if not allowed:
            raise ValueError(f"FSM reached dead-end or terminal state {state}")
        masked = [
            logits[i] if i in allowed else -math.inf
            for i in range(len(logits))
        ]
        best_id = max(range(len(masked)), key=lambda i: masked[i])
        token_str = self.vocab[best_id]
        next_state = self.transitions[state][token_str]
        return best_id, token_str, next_state
```

- **Production Mapping**:
  - `vLLM` (`SamplingParams(guided_decoding=GuidedDecodingParams(json=schema, backend="xgrammar"))`) 및 `SGLang` (`response_format` + `Jump-Forward` 다중 결정론적 토큰 점프): JSON 키 문자열처럼 선택지가 1개인 구간을 Forward Pass 없이 한 번에 건너뛰어 디코딩 속도까지 높입니다.
  - `Outlines` / `XGrammar`: Pydantic `BaseModel.model_json_schema()`를 받아 CFG/FSM 비트마스크를 자동 컴파일합니다.

---

## 4. 기법 비교표 & When NOT to Use (안티패턴)

| 기법 | 스키마 준수율 | 디코딩 지연 오버헤드 | 추론 품질 영향 | 특징 |
|---|---|---|---|---|
| **프롬프트 요청 + 정규식 재시도** | 82~95% | 재시도 시 2~3배 폭증 | 영향 없음 | 엣지 케이스 파싱 장애 빈발 |
| **Outlines (Regex/FSM)** | 100% | ~0.2 ms/token | 스키마 순서에 민감 | 정규 문법(Flat/고정 깊이 JSON)에 최적 |
| **XGrammar / SGLang CFG** | 100% | < 0.04 ms/token (Jump-Forward 시 가속) | `<think>` 분리 시 무손실 | 중첩 재귀 JSON·SQL·코드 문법까지 지원 |

### When NOT to Use (안티패턴)
1. **시스템 프롬프트 최상단에 매 요청 변하는 타임스탬프·세션 ID·동적 검색 청크 삽입**: KV Prefix Cache 적중률이 0%로 붕괴해 입력 토큰 비용과 TTFT가 최대 8배 증가합니다.
2. **복잡한 다단계 분석 JSON 스키마에서 `final_verdict` 필드를 `reasoning_steps`보다 앞에 배치**: 자기회귀 모델은 먼저 뱉은 결론을 사후 합리화하므로 반드시 근거 필드(또는 자유 `<think>` 블록)를 결론 앞에 두어야 합니다.
""",
        spoken_script_ko=(
            "컨텍스트 엔지니어링과 제약 디코딩 레벨 쓰리 핵심 원리입니다. "
            "십 턴 멀티턴 에이전트에서 정적 프리픽스 만 육천 토큰을 최상단에 고정하면 캐시 적중률이 팔십팔 퍼센트에 달해 프리필 연산이 여덟 배 이상 줄어듭니다. "
            "제약 디코딩은 매 토큰 생성마다 현재 오토마타 상태에서 허용되지 않는 토큰 로짓을 마이너스 무한대로 가려 스키마 준수율 백 퍼센트를 달성합니다. "
            "엑스그래머와 에스지랭은 허용 비트마스크를 사전 컴파일해 지연을 사십 마이크로초 미만으로 낮추고, 제이슨 키 이름처럼 확정된 문자열은 포워드 패스 없이 점프 포워드로 건너뜁니다. "
            "설계 시 주의할 안티패턴은 제이슨 스키마에서 최종 결론 필드를 추론 근거 필드보다 앞에 두어 모델이 생각하기도 전에 결론을 찍고 사후 합리화하게 만드는 것입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="SGLang의 Compressed FSM(Jump-Forward Decoding)은 단일 결정 경로인 구조화 토큰 구간을 한 번에 삽입해 표준 제약 디코딩 대비 최대 2배 이상 빠른 구조화 생성을 달성한다.",
                source_url="https://arxiv.org/abs/2312.07104",
                source_locator="Zheng et al. (NeurIPS 2024, SGLang), Section 4 (Compressed Finite State Machine)",
                experiment_setup="JSON 추출 벤치마크에서 Outlines 및 Guidance 대비 처리량 비교",
            ),
            EvidenceSeed(
                claim_text="XGrammar는 어휘 사전 분할(Context-independent vs Context-dependent tokens)과 비트셋 캐싱으로 CFG 제약 디코딩 오버헤드를 사실상 제거했다.",
                source_url="https://arxiv.org/abs/2411.15100",
                source_locator="Dong et al. (2024, XGrammar), Section 3.2-3.4, Table 1",
                experiment_setup="Llama-3.1-8B H100 서빙에서 마스크 생성 시간 <40us 실측",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=4,
        title="Context Rot 진단, 장문 정보 배치 전략 및 `<think>`-JSON 2단계 파이프라인",
        body_markdown=r"""# 컨텍스트 엔지니어링 & 제약 디코딩 — Lv.4 Context Rot & 프로덕션 최적화

## 1. 정량적 병목 동기 (`Quantitative Why`)
명목상 128K~1M 컨텍스트를 지원하는 프론티어 모델도 실제 **15~30개 이상의 무관한 방해 문서(Distractor)**가 섞여 문맥이 32K~64K에 도달하면 다단계 추론 정확도가 **25~45% 급락하는 Context Rot(문맥 부패)** 현상을 보입니다.
특히 에이전트가 실패한 도구 실행 로그(스택 트레이스 5,000토큰 × 4회 = 20,000토큰)를 압축 없이 그대로 유지하면 Attention 질량이 오류 로그에 분산되어 다음 스텝 도구 선택 오류가 **2.3배** 증가합니다.

---

## 2. Context Rot 및 2단계 구조화 상태 전이 (`Exact Mechanics`)
유효 컨텍스트 신호 대 잡음비(Signal-to-Noise Ratio)가 떨어질 때의 **Failure Mode**:
1. *Lost-in-the-Middle*: 프롬프트 시작(10%)과 끝(10%)의 어텐션 가중치가 중앙(40~60%) 대비 현저히 높아 핵심 규칙·최근 근거가 중앙에 묻히면 무시됨.
2. *Distractor Interference*: 유사하지만 틀린 과거 버전 문서가 함께 들어가면 모델이 최신 문서를 혼동.
3. *`<think>` + CFG 충돌*: 추론 토큰 내부까지 엄격한 JSON 문법이 걸리면 모델이 자기 교정(`"잠깐, 조건을 다시 보자"`)을 수행하지 못하므로 **State Machine**을 `FREE_THINK_STATE (</think>까지 비제약)` → `GRAMMAR_JSON_STATE (이후 엄격 CFG 적용)`의 2단계로 분리합니다.
$$\text{Mask}(s_t) = \begin{cases} \mathbf{0} \in \mathbb{R}^V & \text{if } s_t = \text{THINKING} \\ m_{\text{CFG}}(s_t) \in \{0, -\infty\}^V & \text{if } s_t = \text{STRUCTURED\_OUTPUT} \end{cases}$$

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
from dataclasses import dataclass


@dataclass
class ContextSegment:
    name: str
    tokens: int
    relevance: float   # 0.0..1.0
    is_static_prefix: bool
    is_critical_constraint: bool = False


def optimize_context_layout(
    segments: list[ContextSegment],
    token_budget: int = 16000,
) -> dict[str, object]:
    # Places static prefix at top (cache hit), drops low-signal distractors, puts high-relevance at ends.
    static_segs = [s for s in segments if s.is_static_prefix]
    dynamic_segs = [s for s in segments if not s.is_static_prefix]

    used = sum(s.tokens for s in static_segs)
    remaining = max(0, token_budget - used)

    # Sort dynamic segments by relevance descending and filter noise (< 0.35)
    kept_dynamic: list[ContextSegment] = []
    dropped: list[str] = []
    for seg in sorted(dynamic_segs, key=lambda x: (x.is_critical_constraint, x.relevance), reverse=True):
        if seg.relevance < 0.35 and not seg.is_critical_constraint:
            dropped.append(seg.name)
            continue
        if seg.tokens <= remaining:
            kept_dynamic.append(seg)
            remaining -= seg.tokens
        else:
            dropped.append(seg.name)

    # Anti Lost-in-the-Middle ordering: highest relevance at very end (recency bias)
    critical_tail = [s for s in kept_dynamic if s.is_critical_constraint]
    normal_dyn = sorted([s for s in kept_dynamic if not s.is_critical_constraint], key=lambda x: x.relevance)
    ordered = static_segs + normal_dyn + critical_tail

    signal_tokens = sum(s.tokens * s.relevance for s in ordered)
    total_used = sum(s.tokens for s in ordered)
    return {
        "ordered_names": [s.name for s in ordered],
        "dropped_distractors": dropped,
        "total_tokens": total_used,
        "effective_snr": round(signal_tokens / max(1, total_used), 3),
    }
```

- **Production Mapping**:
  - `vLLM` / `SGLang` Reasoning Parser (`--enable-reasoning --reasoning-parser deepseek_r1`): `<think>...</think>` 구간은 비제약 샘플링으로 두고 닫는 태그 이후에만 XGrammar JSON 마스크를 자동 활성화합니다.
  - `Transformers` / `FastMCP`: 도구 설명·스키마는 알파벳 순으로 결정론적 직렬화하여 프로세스 재시작 후에도 동일한 Prefix Cache 키가 유지되도록 고정합니다.

---

## 4. 비교 매트릭스 & When NOT to Use (안티패턴)

| 컨텍스트 전략 | 캐시 적중률 | 다단계 추론 정확도 | 구현 복잡도 | 권장 환경 |
|---|---|---|---|---|
| **무필터 전체 투입 (Stuffing)** | 높음(정적 시) | 낮음 (Context Rot) | 매우 낮음 | 1회성 소규모 문서(<8K) |
| **3단 캐시 레이아웃 + 리랭킹 압축** | **>85%** | **높음** | 중간 | 프로덕션 RAG·멀티턴 에이전트 |
| **2단계 `<think>` → CFG 분리 디코딩** | 높음 | **최상** | 중간 | 복잡한 추론 + 엄격한 API JSON 출력 |

### When NOT to Use (안티패턴)
1. **1M 컨텍스트 모델이 있으니 리랭킹·필터링 없이 관련도 낮은 문서 50개를 통째로 넣는 설계**: 비용·지연 증가뿐 아니라 Distractor 간섭(Context Rot)으로 정밀 추론 정확도가 급락합니다.
2. **도구 JSON 딕셔너리 키 순서를 매 요청 `set`으로 무작위 직렬화**: 내용물이 같아도 문자열이 매번 달라져 Prefix Cache가 100% 무효화됩니다.
""",
        spoken_script_ko=(
            "컨텍스트 엔지니어링 레벨 포, 컨텍스트 부패 진단과 이단계 구조화 전략입니다. "
            "모델이 백만 토큰을 지원하더라도 무관한 방해 문서나 실패한 에러 로그가 잔뜩 섞이면 어텐션이 분산되어 추론 정확도가 급락하는 컨텍스트 부패가 발생합니다. "
            "따라서 관련도가 낮은 노이즈는 과감히 버리고, 정적 시스템 프롬프트는 맨 앞에 고정해 캐시를 지키며, 가장 중요한 최신 근거와 제약 조건은 최근성 편향이 강한 맨 뒤에 배치해야 합니다. "
            "또한 추론 모델에서 제이슨 출력이 필요할 때는 씽크 태그가 닫힐 때까지는 자유롭게 사고하게 두고, 그 직후에만 문법 제약 마스크를 켜는 이단계 상태 전이가 추론력과 스키마 무결성을 모두 지킵니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="긴 컨텍스트 입력에서 관련 정보가 시작이나 끝이 아닌 중앙에 위치할 때 LLM의 다중 문서 QA 성능이 U자 형태로 크게 저하된다(Lost in the Middle).",
                source_url="https://arxiv.org/abs/2307.03172",
                source_locator="Liu et al. (TACL 2024, Lost in the Middle), Section 3-4, Figure 1",
                experiment_setup="10~30개 문서 중 정답 문서 위치 변화에 따른 20%+ 정확도 격차 측정",
            ),
            EvidenceSeed(
                claim_text="단순 니들-인-헤이스택(Needle-in-a-Haystack)을 넘어 방해 문서와 다단계 추론이 포함된 장문 평가에서는 명목 최대 길이보다 훨씬 짧은 구간에서 정확도 열화(Context Rot)가 시작된다.",
                source_url="https://arxiv.org/abs/2404.06654",
                source_locator="Hsieh et al. (COLM 2024, RULER), Section 4, Table 3",
                experiment_setup="17개 장문 모델의 유효 컨텍스트 길이 vs 공식 주장 컨텍스트 길이 비교",
            ),
        ],
    ),
    # ==================== Topic 5: hybrid-agentic-rag-graphrag (FLAGSHIP Lv.1-5) ====================
    StudyDocSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=1,
        title="단순 벡터 RAG는 왜 실무에서 실패하는가? — Hybrid, Agentic & GraphRAG 입문",
        body_markdown=r"""# Hybrid/Agentic RAG & GraphRAG — Lv.1 입문

## 1. 한 줄 정의와 정량적 문제의식
**RAG(Retrieval-Augmented Generation)**는 모델 가중치에 없는 최신·사내 지식을 외부 저장소에서 검색해 근거와 함께 답변하게 하는 아키텍처입니다.
그런데 많은 팀이 데모로 만든 **단순 단일 벡터 RAG(청킹 → Dense Embedding Top-5 → LLM)**는 실무 투입 즉시 **30~50%의 검색 실패(Recall 부족)**를 겪습니다. 왜일까요?

1. **정확한 식별자·에러코드 실종**: `"ERR_PNPM_IGNORED_BUILDS"`나 `"DeepSeek-V3 Eq. (14)"` 같은 고유 코드는 의미 벡터 공간에서 뭉개지지만, 전통 어휘 검색(**BM25**)은 100% 정확히 찾습니다.
2. **멀티홉(Multi-hop) 질문 실패**: *"MLA를 도입한 모델이 학습 안정화를 위해 쓴 MoE 로드밸런싱 기법은?"*처럼 두 문서의 징검다리가 필요한 질문은 한 번의 검색으로 절대 두 번째 문서를 찾지 못합니다(**Agentic Iterative Search** 필요).
3. **전역 요약(Global Sensemaking) 실패**: *"최근 6개월간 우리 팀 논문 500편에서 공통적으로 떠오른 핵심 병목 3가지는?"*은 Top-5 청크만 뽑아서는 절대 답할 수 없습니다(**GraphRAG** 커뮤니티 요약 영역).

```mermaid
flowchart LR
    Q["사용자 질문"] --> T1{"질문 성격 분류"}
    T1 -- "고유 용어 · 국소 사실" --> HYB["Hybrid RAG (BM25 + Dense + Reranker)"]
    T1 -- "다단계 연결 추론 (Multi-hop)" --> AG["Agentic Search (분해 -> 검색 -> 충분성 점검 -> 재검색)"]
    T1 -- "코퍼스 전체 전역 요약" --> GR["GraphRAG (지식 그래프 커뮤니티 요약)"]
```

---

## 2. 출퇴근 핵심 직관
검색 파이프라인은 **그물(Recall: BM25 + Dense로 넓게 50~100개 건지기)** → **현미경(Precision: Cross-Encoder / ColBERT로 상위 5~8개 정밀 재순위화)** → **검증 루프(근거가 부족하면 질의를 고쳐 재검색)** 3단계로 이해하면 모든 RAG 변형의 본질이 명쾌해집니다.
""",
        spoken_script_ko=(
            "하이브리드와 에이전틱 라그, 그리고 그래프 라그 레벨 원 입문입니다. "
            "임베딩 벡터 검색 하나만 쓰는 단순 라그가 실무에서 절반 가까이 실패하는 이유는 세 가지입니다. "
            "첫째, 에러 코드나 수식 번호 같은 고유 식별자는 의미 벡터에서 뭉개지므로 비엠이십오 같은 어휘 검색과 결합해야 합니다. "
            "둘째, 두세 개의 문서를 징검다리처럼 연결해야 풀리는 멀티홉 질문은 한 번 검색해서 끝내면 안 되고 에이전트가 부족한 근거를 판단해 다시 검색하는 루프가 필요합니다. "
            "셋째, 문서 수백 편 전체의 공통 추세를 묻는 전역 요약 질문은 상위 몇 조각만 뽑아서는 답할 수 없어 그래프 라그의 커뮤니티 요약이 빛을 발합니다. "
            "핵심 직관은 넓은 그물로 후보를 넉넉히 건진 뒤, 정밀한 리랭커 현미경으로 추려내는 다단계 구조입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="BM25 어휘 검색과 밀집 임베딩을 결합하고 Contextual Retrieval + Reranking을 적용하면 단독 벡터 검색 대비 검색 실패율을 최대 67%까지 줄일 수 있다.",
                source_url="https://www.anthropic.com/news/contextual-retrieval",
                source_locator="Anthropic Engineering (2024, Contextual Retrieval), Benchmark Section",
                experiment_setup="다중 도메인 코퍼스 Top-20 검색 실패율: 기본 5.7% -> Contextual BM25+Embedding+Rerank 1.9%",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=2,
        title="BM25, Dense, ColBERT, Cross-Encoder Reranker와 GraphRAG 구성 요소",
        body_markdown=r"""# Hybrid/Agentic RAG & GraphRAG — Lv.2 핵심 구성 요소

## 1. 정량적 성능·지연 계층 이해
검색 모델은 **인덱싱 시점의 사전 계산량**과 **질의 시점의 상호작용 깊이** 사이에서 트레이드오프를 형성합니다.
- **BM25 / SPLADE (Sparse)**: 역색인 조회 **< 5 ms**, 정확한 고유명사·숫자·코드 매칭에 강함.
- **Dense Bi-Encoder (`HNSW`)**: 문서당 벡터 1개(예: 1024차원 FP16 = **2 KB**), 100만 문서 탐색 **~10 ms**. 단, 1개 벡터로 문단 전체를 압축해 세부 조건이 소실됨.
- **ColBERT (Late Interaction)**: 문서의 **모든 토큰마다 소차원(128D) 벡터**를 저장(문서당 약 20~40 KB), 질의 토큰과 문서 토큰 간 **MaxSim** 연산으로 Bi-Encoder 대비 세밀한 정합성 확보.
- **Cross-Encoder Reranker**: `[Query; Document]`를 통째로 어텐션에 넣어 가장 정확하지만 100만 문서에 직접 돌리면 수 시간이 걸리므로, 앞단에서 추린 **Top-50 ~ Top-100 후보에만 적용(~60~150 ms)**.

```mermaid
flowchart LR
    Q["사용자 질의"] --> BM["BM25 / SPLADE (Top-50)"]
    Q --> DE["Dense HNSW (Top-50)"]
    Q --> CB["ColBERT MaxSim (Top-50)"]
    BM --> RRF["RRF 순위 융합 (후보 60~100개)"]
    DE --> RRF
    CB --> RRF
    RRF --> RR["Cross-Encoder Reranker (Top-8 정밀 선별)"]
    RR --> VER{"근거 충분성 검증 (Agentic)"}
    VER -- "부족" --> RW["질의 재작성 / 하위 질의 분해"] --> BM
    VER -- "충분" --> GEN["인라인 Citation 생성 + Faithfulness 검증"]
```

---

## 2. 핵심 오개념 교정 FAQ
- **Q1. "GraphRAG는 무조건 일반 Hybrid RAG보다 정확하다?"**
  - **교정**: **거짓입니다.** GraphRAG는 코퍼스 전체를 관통하는 테마 요약(Global Query)과 다단계 관계 추론에 강하지만, 문서 1건 속 정확한 수치나 API 규격을 찾는 국소(Local) 질문에서는 엔티티 추출 과정의 정보 손실 때문에 강력한 `Contextual Hybrid RAG + Reranker`보다 정확도가 오히려 떨어질 수 있습니다.
- **Q2. "RRF(Reciprocal Rank Fusion) 대신 BM25 점수와 코사인 유사도를 그냥 더하면 안 되나?"**
  - **교정**: BM25 점수 범위는 $[0, \infty)$이고 코사인 유사도는 $[-1, 1]$로 스케일과 분포가 완전히 다릅니다. RRF는 점수가 아닌 **순위(Rank)** 기반 역수를 합산하므로 별도 튜닝 없이도 안정적으로 융합됩니다.
""",
        spoken_script_ko=(
            "하이브리드와 에이전틱 라그 레벨 투 구성 요소 해설입니다. "
            "검색기는 빠르고 넓은 후보 추출 단계와 정밀한 재순위화 단계로 나뉩니다. "
            "비엠이십오 어휘 검색과 밀집 벡터 검색, 그리고 토큰 단위 정합을 계산하는 콜버트는 각자 수십 밀리초 안에 후보 오십 개씩을 뽑아내고, "
            "서로 다른 점수 스케일을 맞추기 위해 순위 기반의 알알에프 융합으로 후보를 합칩니다. "
            "그다음 크로스 인코더 리랭커가 질문과 문서를 함께 어텐션에 통과시켜 최종 상위 여덟 개를 정밀 선별합니다. "
            "여기에 에이전트가 근거가 충분한지 스스로 검사해 부족하면 질문을 쪼개 재검색하는 루프를 붙이면 멀티홉 질문까지 풀 수 있으며, "
            "그래프 라그는 국소 사실 조회보다 문서 전체의 전역적 패턴을 요약할 때 진가를 발휘합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="ColBERTv2는 잔차 압축(Residual Compression)으로 토큰별 Late Interaction 인덱스 저장 용량을 6~10배 줄이면서 밀집 Bi-Encoder 대비 우수한 Out-of-domain 검색 정확도를 유지한다.",
                source_url="https://arxiv.org/abs/2112.01488",
                source_locator="Santhanam et al. (NAACL 2022, ColBERTv2), Section 3-4, Table 1",
                experiment_setup="BEIR 및 LoTTE 제로샷 벤치마크에서 BM25, SPLADE, Dense Bi-Encoder 대비 nDCG@10 비교",
            ),
            EvidenceSeed(
                claim_text="Microsoft GraphRAG는 문서에서 엔티티-관계 그래프를 추출하고 Leiden 커뮤니티 계층 요약을 구축하여 기존 Vector RAG가 실패하는 전역(Global) 질문의 포괄성과 다양성을 크게 높였다.",
                source_url="https://arxiv.org/abs/2404.16130",
                source_locator="Edge et al. (2024, From Local to Global: GraphRAG), Section 2-3, Figure 1",
                experiment_setup="1M 토큰 규모 팟캐스트·뉴스 코퍼스 전역 질의에서 Vector RAG 대비 승률 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=3,
        title="RRF, ColBERT MaxSim 수식 및 다단계 Hybrid + Iterative Agentic RAG 구현",
        body_markdown=r"""# Hybrid/Agentic RAG & GraphRAG — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
10만 개 청크(평균 256토큰) 코퍼스에서:
- **ColBERT 원본 FP16**: $100,000 \times 256 \times 128 \times 2\text{B} \approx \mathbf{6.55\text{ GB}}$ (ColBERTv2 2-bit 잔차 압축 적용 시 **~0.85 GB**).
- **Cross-Encoder 전수 스캔**: 10만 개 쌍을 300M 리랭커로 통과시키면 H100에서도 **~18,000 ms(18초)**가 걸려 서비스 불가하지만, BM25 + Dense + MaxSim RRF로 **Top-40**만 추린 뒤 리랭킹하면 **~35 ms(500배 가속)**에 Recall@40 **96%+**를 달성합니다.

---

## 2. 정밀 수식, 텐서 Shape 및 Agentic State Machine (`Exact Mechanics`)

### 2.1 Reciprocal Rank Fusion (RRF) & ColBERT MaxSim
검색기 집합 $\mathcal{R}$에 대해 문서 $d$의 RRF 점수와 질의 $Q \in \mathbb{R}^{L_q \times d_e}$, 문서 $D \in \mathbb{R}^{L_d \times d_e}$ 간 **MaxSim** 점수는 다음과 같습니다:
$$\mathrm{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{w_r}{k + \mathrm{rank}_r(d)} \quad (k = 60), \qquad S_{\text{MaxSim}}(Q, D) = \sum_{i=1}^{L_q} \max_{j=1}^{L_d} \left(Q_i \cdot D_j^T\right)$$
- 텐서 shape: 정규화된 토큰 임베딩 행렬곱 $Q D^T \in \mathbb{R}^{L_q \times L_d}$에서 열 방향 최댓값($\max_j$)을 취한 뒤 질의 토큰 축으로 합산합니다. 시간 복잡도는 후보 문서당 $O(L_q L_d d_e)$.

### 2.2 Iterative Agentic Search State Machine & Failure Modes
`PLAN_DECOMPOSE` → `HYBRID_RETRIEVE` → `RERANK` → `SUFFICIENCY_CHECK` → (`SUFFICIENT` → `CITED_SYNTHESIS` | `INSUFFICIENT & iter < max_iter` → `REWRITE_QUERY` | `iter == max_iter` → `ABSTAIN_WITH_PARTIAL`).
- **Failure Mode**: ① 무한 재검색 루프(`max_iter=3` 강제 상한 필요), ② 근거 없는 환각 인용(Claim-level Citation 검증 필수).

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
from collections import Counter
from dataclasses import dataclass


@dataclass
class DocChunk:
    doc_id: str
    text: str
    tokens: list[str]
    token_vecs: list[list[float]]  # shape: [L_d, d_e] (normalized)
    dense_vec: list[float]         # shape: [d_e] (normalized)


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def bm25_rank(query_tokens: list[str], corpus: list[DocChunk], k1: float = 1.5, b: float = 0.75) -> list[str]:
    n = len(corpus)
    avgdl = sum(len(d.tokens) for d in corpus) / max(1, n)
    df = Counter(tok for d in corpus for tok in set(d.tokens))
    scores: list[tuple[float, str]] = []
    for d in corpus:
        tf = Counter(d.tokens)
        dl = len(d.tokens)
        s = 0.0
        for qt in query_tokens:
            if qt not in tf:
                continue
            idf = math.log((n - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            s += idf * (tf[qt] * (k1 + 1.0)) / (tf[qt] + k1 * (1.0 - b + b * dl / avgdl))
        scores.append((s, d.doc_id))
    scores.sort(reverse=True)
    return [doc_id for _, doc_id in scores]


def colbert_maxsim(query_vecs: list[list[float]], doc_vecs: list[list[float]]) -> float:
    return sum(max((dot(qv, dv) for dv in doc_vecs), default=0.0) for qv in query_vecs)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[str]],
    weights: dict[str, float] | None = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    w_map = weights or {name: 1.0 for name in ranked_lists}
    fused: dict[str, float] = {}
    for name, doc_ids in ranked_lists.items():
        w = w_map.get(name, 1.0)
        for rank_idx, doc_id in enumerate(doc_ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank_idx)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def iterative_agentic_rag(
    query_tokens: list[str],
    query_vecs: list[list[float]],
    corpus: list[DocChunk],
    required_keywords: set[str],
    max_iters: int = 3,
) -> dict[str, object]:
    # Minimal Iterative Agentic Search loop with sufficiency check and hard iteration cap.
    doc_map = {d.doc_id: d for d in corpus}
    collected_ids: list[str] = []
    current_q = list(query_tokens)

    for step in range(1, max_iters + 1):
        bm25_ids = bm25_rank(current_q, corpus)
        maxsim_ids = [
            d.doc_id for d in sorted(corpus, key=lambda d: colbert_maxsim(query_vecs, d.token_vecs), reverse=True)
        ]
        fused = reciprocal_rank_fusion({"bm25": bm25_ids, "colbert": maxsim_ids})
        top_ids = [doc_id for doc_id, _ in fused[:3]]
        for did in top_ids:
            if did not in collected_ids:
                collected_ids.append(did)

        evidence_tokens = {tok for did in collected_ids for tok in doc_map[did].tokens}
        missing = required_keywords - evidence_tokens
        if not missing:
            return {"status": "sufficient", "iters": step, "selected_doc_ids": collected_ids}
        # Rewrite query focusing on missing evidence terms
        current_q = list(missing)

    return {"status": "abstain_or_partial", "iters": max_iters, "selected_doc_ids": collected_ids}
```

- **Production Mapping**:
  - `Transformers` / `vLLM` Embedding & Reranker 서빙: `BGE-M3` / `Qwen3-Embedding` + `bge-reranker-v2-m3`를 `vLLM --task score`로 고속 배치 리랭킹합니다.
  - 하이브리드 인덱스: 소규모 개인 앱은 **SQLite FTS5 + 경량 벡터**, 대규모 엔터프라이즈는 `Qdrant`/`Vespa`(BM25 + Dense + ColBERT Multivector 네이티브 지원)를 사용합니다.

---

## 4. 비교 매트릭스 & When NOT to Use (안티패턴)

| 검색 방식 | 고유명사/코드 정확도 | 의미/동의어 매칭 | 지연시간 | 저장 비용 |
|---|---|---|---|---|
| **Dense 단독** | 낮음 | 높음 | ~10 ms | 낮음 (문서당 1벡터) |
| **Hybrid (BM25 + Dense + RRF + Reranker)** | **매우 높음** | **매우 높음** | ~60~120 ms | 낮음 |
| **ColBERT Late Interaction + Reranker** | 높음 | **최상 (세부 토큰 정합)** | ~35~80 ms | 중간 (토큰당 압축 벡터) |

### When NOT to Use (안티패턴)
1. **Reranker 없이 Top-50 청크를 그대로 LLM 컨텍스트에 투입**: Context Rot과 입력 토큰 비용 폭증을 유발하며 오히려 정확도가 떨어집니다.
2. **근거 부족 시 답변 유보(Abstention) 분기 없이 무조건 생성 강제**: 검색 Recall이 실패한 질문에서 모델이 사전학습 기억을 꾸며내 치명적 환각을 반환합니다.
""",
        spoken_script_ko=(
            "하이브리드와 에이전틱 라그 레벨 쓰리 핵심 수식과 구현입니다. "
            "십만 청크에 크로스 인코더 리랭커를 전부 돌리면 십팔 초가 걸리지만, 비엠이십오와 콜버트 맥스심, 그리고 밀집 벡터를 알알에프 순위 융합으로 합쳐 상위 사십 개만 추린 뒤 리랭킹하면 삼십오 밀리초 만에 구십육 퍼센트 이상의 재현율을 얻습니다. "
            "콜버트의 맥스심은 질의의 각 토큰마다 문서 토큰 중 가장 유사도가 높은 최댓값을 찾아 합산하므로, 단일 벡터 압축에서 사라지는 세부 조건을 잘 포착합니다. "
            "에이전틱 검색 루프는 검색 후 근거가 충분한지 검사해 빠진 키워드로 질의를 재작성하되, 무한 루프를 막기 위해 최대 세 번의 반복 상한과 근거 부족 시 답변 유보 분기를 반드시 두어야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Reciprocal Rank Fusion(RRF, k=60)은 이질적인 검색기들의 순위를 점수 정규화 없이 결합해 개별 검색기 및 학습 기반 융합을 일관되게 능가한다.",
                source_url="https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf",
                source_locator="Cormack et al. (SIGIR 2009, RRF), Section 2, Eq. (1)",
                experiment_setup="TREC 다중 검색 트랙에서 CombSUM/CombMNZ 대비 RRF(k=60) MAP 비교",
            ),
            EvidenceSeed(
                claim_text="ColBERT의 토큰 수준 MaxSim 지연 상호작용은 Bi-Encoder 대비 세밀한 의미 정합을 보존하면서 Cross-Encoder 대비 수백 배 빠른 검색을 가능케 한다.",
                source_url="https://arxiv.org/abs/2004.12832",
                source_locator="Khattab & Zaharia (SIGIR 2020, ColBERT), Section 3.1, Eq. (2)",
                experiment_setup="MS MARCO Passage Ranking에서 MRR@10 및 질의 지연시간 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=4,
        title="GraphRAG vs LightRAG vs HippoRAG vs Hybrid Vector RAG 손익분기점 분석",
        body_markdown=r"""# Hybrid/Agentic RAG & GraphRAG — Lv.4 GraphRAG 비용·갱신 손익분기점

## 1. 정량적 병목 동기 (`Quantitative Why`)
1,000만 토큰(기술 문서 약 1만 페이지) 코퍼스를 인덱싱할 때의 정량 비용 격차:
- **Contextual Hybrid RAG (BM25 + Dense + Reranker)**: 임베딩 비용 **약 \$1~3**, 인덱싱 시간 **수 분**, 신규 문서 1건 증분 추가 **< 50 ms**.
- **Microsoft GraphRAG (전수 엔티티·관계 추출 + 계층 커뮤니티 요약)**: LLM 추출·요약 토큰 **~3,500만~5,000만 토큰(10~30배 비용)**, 전역 질의 시 맵-리듀스 LLM 호출로 **지연 8~25초**, 문서 100건 수정 시 커뮤니티 클러스터 재계산 필요.
- **HippoRAG (지식 그래프 + Personalized PageRank)** / **LightRAG (이중 수준 키-값 검색)**: 커뮤니티 전역 요약 대신 그래프 탐색으로 인덱싱·질의 비용을 **GraphRAG 대비 5~15배 절감**하면서도 멀티홉 검색 Recall을 크게 향상시킵니다.

---

## 2. HippoRAG Personalized PageRank 수식 및 의사결정 모델 (`Exact Mechanics`)
질의에서 추출한 시드 엔티티 분포 $p_q \in \mathbb{R}^{|V|}$와 정규화된 지식 그래프 인접 행렬 $P \in \mathbb{R}^{|V| \times |V|}$에 대해 Personalized PageRank(PPR) 정상 상태 벡터 $\pi \in \mathbb{R}^{|V|}$를 계산합니다:
$$\pi^{(t+1)} = (1 - \alpha) P^T \pi^{(t)} + \alpha p_q, \qquad \alpha \in [0.15, 0.5]$$
- 복잡도: 희소 그래프에서 15~20회 전력 반복(Power Iteration)은 $O(k \cdot |E|)$로 **수 밀리초** 만에 다단계(2~4 hop) 연결 문서 점수를 산출하며, 추가 LLM 맵-리듀스 호출이 필요 없습니다.
- **Failure Mode**: 엔티티 동명이인 병합 실패(Entity Resolution 오류)로 무관한 허브 노드에 PPR 점수가 몰리는 현상(노드 차수 역가중치 정규화로 완화).

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
from collections import defaultdict


def hipporag_ppr_retrieval(
    edges: list[tuple[str, str, float]],  # (src_node, dst_node, weight)
    seed_nodes: dict[str, float],
    node_to_docs: dict[str, list[str]],
    alpha: float = 0.3,
    iters: int = 20,
) -> list[tuple[str, float]]:
    # Lightweight Personalized PageRank (HippoRAG-style) multi-hop document scorer.
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    nodes: set[str] = set(seed_nodes.keys())
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
        nodes.add(u)
        nodes.add(v)

    total_seed = sum(seed_nodes.values()) or 1.0
    p_q = {n: seed_nodes.get(n, 0.0) / total_seed for n in nodes}
    pi = dict(p_q)

    for _ in range(iters):
        next_pi = {n: alpha * p_q[n] for n in nodes}
        for u, neighbors in adj.items():
            deg = sum(w for _, w in neighbors) or 1.0
            share = (1.0 - alpha) * pi[u] / deg
            for v, w in neighbors:
                next_pi[v] += share * w
        pi = next_pi

    # Aggregate node PPR scores into linked documents (normalized by node degree to penalize generic hubs)
    doc_scores: dict[str, float] = defaultdict(float)
    for node, score in pi.items():
        docs = node_to_docs.get(node, [])
        if not docs:
            continue
        hub_norm = 1.0 / (len(docs) ** 0.5)
        for doc_id in docs:
            doc_scores[doc_id] += score * hub_norm
    return sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)


def evaluate_rag_architecture_choice(
    corpus_update_freq_per_day: int,
    global_summary_query_ratio: float,
    multi_hop_query_ratio: float,
    p95_latency_budget_ms: int,
) -> str:
    if global_summary_query_ratio >= 0.35 and corpus_update_freq_per_day <= 10 and p95_latency_budget_ms >= 5000:
        return "MS GraphRAG (Hierarchical Community Summaries) + Hybrid Local Index"
    if multi_hop_query_ratio >= 0.30 and p95_latency_budget_ms < 2000:
        return "HippoRAG (Entity Graph + PPR) or Hybrid RAG + Iterative Agentic Search"
    return "Contextual Hybrid RAG (BM25 + Dense + ColBERT + Reranker)"
```

- **Production Mapping**:
  - `Transformers` / `vLLM` + `Qdrant`/`SQLite FTS5`: 80% 이상의 엔터프라이즈 질의는 Hybrid RAG + Agentic Search가 비용·지연·유지보수 면에서 최적입니다.
  - `Neo4j` / `LightRAG` / `HippoRAG`: 관계가 촘촘한 연구 논문 인용 그래프나 기업 계약·규정 교차 참조에서 PPR/하이브리드 그래프 검색을 결합합니다.

---

## 4. 4대 RAG 아키텍처 비교 & When NOT to Use (안티패턴)

| 아키텍처 | 인덱싱 비용 | 증분 문서 갱신 | 질의 지연 | 국소 사실 정확도 | 전역 요약 / 멀티홉 |
|---|---|---|---|---|---|
| **Hybrid + Reranker** | 매우 낮음 (1x) | **즉시 (<50ms)** | **~100 ms** | **최상** | 보통 / 약함 |
| **Agentic Iterative RAG** | 낮음 (1x) | **즉시** | 1~4 s | **최상** | 보통 / **강함** |
| **HippoRAG (KG + PPR)** | 중간 (3~5x) | 쉬움 (간선 추가) | ~150 ms | 높음 | 보통 / **최상** |
| **MS GraphRAG (커뮤니티)** | **매우 높음 (15~30x)** | 어려움 (재클러스터) | 8~25 s | 중간 | **최상** / 강함 |

### When NOT to Use (안티패턴)
1. **분 단위로 문서가 갱신되는 고객 지원·뉴스·이슈 트래커에 MS GraphRAG 전역 커뮤니티 인덱스 적용**: 재클러스터링·요약 비용이 폭증하고 최신 수정 사항 반영이 지연됩니다.
2. **엔티티 정규화(Entity Resolution) 없이 LLM 추출 그래프를 그대로 사용**: `"vLLM"`, `"vLLM engine"`, `"vLLM-project"`가 3개 별개 노드로 쪼개져 그래프가 단절되고 멀티홉 탐색이 실패합니다.
""",
        spoken_script_ko=(
            "그래프 라그 손익분기점 분석 레벨 포입니다. "
            "천만 토큰 규모의 문서를 인덱싱할 때 하이브리드 벡터 라그는 수 분과 수 달러면 끝나고 문서 수정도 즉시 반영됩니다. "
            "반면 마이크로소프트 그래프 라그는 전체 엔티티 추출과 계층 커뮤니티 요약에 수천만 토큰이 들고 전역 질의 지연도 십 초 이상 걸립니다. "
            "따라서 국소 사실 조회와 잦은 문서 갱신이 핵심이라면 하이브리드 라그와 에이전틱 재검색이 압도적으로 유리합니다. "
            "만약 빠른 지연시간을 지키면서 멀티홉 관계 추론을 강화하고 싶다면, 그래프 위에서 수 밀리초 만에 개인화 페이지랭크를 돌리는 히포라그 방식이 비용과 성능의 훌륭한 절충점이 됩니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="HippoRAG는 지식 그래프 위에 Personalized PageRank를 결합해 단일 단계 검색만으로 멀티홉 QA(MuSiQue, 2WikiMultiHopQA)에서 기존 반복 RAG(IRCoT) 대비 10~30배 저렴하고 빠르게 최고 성능을 달성했다.",
                source_url="https://arxiv.org/abs/2405.14831",
                source_locator="Gutierrez et al. (NeurIPS 2024, HippoRAG), Section 3-4, Table 1-2",
                experiment_setup="MuSiQue, 2WikiMultiHopQA, HotpotQA Recall@5 및 질의 비용/지연 비교",
            ),
            EvidenceSeed(
                claim_text="LightRAG는 저수준(엔티티)과 고수준(테마) 이중 검색 키를 결합해 전체 커뮤니티 재요약 없이 증분 문서 업데이트 비용을 대폭 낮췄다.",
                source_url="https://arxiv.org/abs/2410.05779",
                source_locator="Guo et al. (2024, LightRAG), Section 3.2-3.4, Table 2",
                experiment_setup="GraphRAG 대비 질의당 토큰 소모 및 증분 업데이트 오버헤드 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=5,
        title="근거 귀속(Attribution), Faithfulness 검증 및 RL 기반 검색 에이전트 연구 동향",
        body_markdown=r"""# Hybrid/Agentic RAG & GraphRAG — Lv.5 연구·비판·최신 한계

## 1. 정량적 병목 동기 (`Quantitative Why`)
최신 RAG 시스템에서도 **Citation Faithfulness(인용 충실도)** 연구들은 프론티어 LLM조차 인라인 출처 `[1]`을 달고서 실제로는 해당 문서에 없는 수치를 섞어 쓰는 **Unsupported Citation 비율이 15~30%**에 달함을 보고합니다.
또한 프롬프트 기반 Agentic RAG는 검색을 언제 멈춰야 할지 스스로 최적화하지 못해 불필요한 검색 호출을 남발하거나(지연 3배 증가), 1차 검색 실패 시 질의를 거의 동일하게 반복하는 한계를 보입니다.

---

## 2. Claim-Level NLI 검증 수식 및 Search-R1 연구 프레임워크 (`Exact Mechanics`)
생성된 답변 $A$를 원자적 주장 집합 $\{c_1, \dots, c_m\}$으로 분해하고, 각 주장 $c_i$가 인용한 근거 집합 $E(c_i)$에 의해 함의(Entailment)되는지 NLI 분류기 $f_{\text{NLI}}$로 검증합니다:
$$\text{Citation Precision} = \frac{1}{m}\sum_{i=1}^{m} \mathbb{I}\left[f_{\text{NLI}}(E(c_i) \Rightarrow c_i) \ge \tau\right], \quad \text{Abstention Utility} = \text{Acc}_{\text{ans}} - \lambda \cdot \text{HallucinationRate}$$
- **Failure Mode (실험 재현 시 주의)**: 공개 RAG 벤치마크(HotpotQA 등)는 위키피디아 기반이므로 **최신 LLM이 검색 없이도 파라미터 기억으로 답을 맞히는 Parametric Contamination**이 심각합니다. 검색기 자체의 기여를 평가하려면 **FreshQA / 날짜 이동 반사실적(Counterfactual) 테스트셋**으로 반드시 분리 검증해야 합니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import re
from dataclasses import dataclass


@dataclass
class ClaimVerification:
    claim: str
    cited_ids: list[str]
    lexical_grounding_ratio: float
    supported: bool


def split_claims_with_citations(answer_text: str) -> list[tuple[str, list[str]]]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer_text) if s.strip()]
    parsed = []
    for sent in sentences:
        cites = re.findall(r"\[(\d+)\]", sent)
        clean_claim = re.sub(r"\[\d+\]", "", sent).strip()
        parsed.append((clean_claim, cites))
    return parsed


def verify_claim_attribution(
    answer_text: str,
    evidence_map: dict[str, str],
    min_overlap: float = 0.45,
) -> dict[str, object]:
    # Lightweight claim-level citation verifier detecting unsupported or missing citations.
    claims = split_claims_with_citations(answer_text)
    results: list[ClaimVerification] = []
    stop_words = {"the", "is", "are", "of", "to", "in", "and", "a", "for", "은", "는", "이", "가", "을", "를"}

    for claim, cited_ids in claims:
        claim_terms = {
            w.lower() for w in re.findall(r"[A-Za-z0-9가-힣._-]+", claim) if len(w) >= 2 and w.lower() not in stop_words
        }
        if not cited_ids:
            results.append(ClaimVerification(claim, [], 0.0, False))
            continue
        ev_text = " ".join(evidence_map.get(cid, "") for cid in cited_ids).lower()
        ev_terms = set(re.findall(r"[A-Za-z0-9가-힣._-]+", ev_text))
        overlap = len(claim_terms & ev_terms) / max(1, len(claim_terms))
        results.append(ClaimVerification(claim, cited_ids, round(overlap, 3), overlap >= min_overlap))

    supported_cnt = sum(1 for r in results if r.supported)
    precision = round(supported_cnt / max(1, len(results)), 3)
    return {
        "citation_precision": precision,
        "unsupported_claims": [r.claim for r in results if not r.supported],
        "should_abstain_or_rewrite": precision < 0.8,
    }
```

- **Production Mapping**:
  - `Transformers` NLI 교차 검증기(`DeBERTa-v3-NLI` / `MiniCheck` / `AlignScore`) + `vLLM`: 1차 생성 답변의 모든 주장을 병렬 NLI 배치로 50ms 이내 검증해 미지원 문장을 자동 재작성하거나 삭제합니다.
  - `TRL` / `verl` 기반 `Search-R1`: 검색 호출(`<search>...</search>`)과 반환 문서 마스킹을 RLVR로 직접 학습시켜, 프롬프트 튜닝 없이도 모델이 스스로 멀티홉 검색 횟수와 멈춤 시점을 최적화하도록 발전하고 있습니다.

---

## 4. 최신 연구 방향 비교 & When NOT to Use (안티패턴)

| 연구 축 | 핵심 접근 | 해결하는 한계 | 남아 있는 Research Gap |
|---|---|---|---|
| **ALCE / MiniCheck 귀속 검증** | Claim 분해 + NLI 함의 검사 | 허위 인라인 인용(Unsupported Citation) | 복합 표·수치 계산 추론의 NLI 오탐 |
| **RL-Trained Search (Search-R1)** | RLVR + 검색 결과 Loss Masking | 프롬프트 Agentic RAG의 과다/반복 검색 | 동적 사내 DB 스키마 변화에 대한 일반화 |
| **Long-Context vs RAG 하이브리드** | 128K 전체 투입 + 블록 인덱싱 | 청킹 경계 정보 단절 | 1M 문맥의 Context Rot 및 추론 비용 벽 |

### When NOT to Use (안티패턴)
1. **위키피디아 기반 정적 벤치마크 점수 상승만으로 사내 비공개 RAG 파이프라인 성능이 올랐다고 결론짓는 것**: LLM의 사전학습 파라미터 기억(Contamination)과 실제 검색기 성능이 뒤섞여 완전히 왜곡된 의사결정을 초래합니다.
2. **검색 실패를 숨기고 생성 모델 프롬프트만 계속 고치는 것**: `Retrieval Recall@10`이 60%라면 어떤 프론티어 생성 모델과 검증기를 붙여도 상한선이 60%에 갇힙니다.
""",
        spoken_script_ko=(
            "하이브리드와 에이전틱 라그 레벨 파이브 연구와 한계 분석입니다. "
            "프론티어 모델도 인용 번호를 붙여놓고 실제로는 문서에 없는 내용을 섞는 허위 인용 비율이 십오에서 삼십 퍼센트에 달합니다. "
            "이를 막으려면 답변을 문장 단위 주장으로 쪼개어 인용된 원문이 실제로 그 주장을 함의하는지 검증하고, 기준 미달 시 재작성하거나 답변을 유보해야 합니다. "
            "또한 최근에는 프롬프트로 검색을 지시하는 수준을 넘어, 검색 결과 토큰에 로스 마스킹을 걸고 강화학습으로 검색 전략 자체를 학습하는 서치 알원 연구가 빠르게 발전하고 있습니다. "
            "연구 평가에서 절대 잊지 말아야 할 함정은 위키피디아 기반 벤치마크는 모델의 기존 암기력이 섞여 검색 성능을 과대평가하므로, 반드시 최신 비공개 문서로 검색 리콜과 생성 충실도를 분리 측정해야 한다는 점입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="ALCE 벤치마크 평가 결과, 최신 상용 LLM도 긴 형식 QA에서 인용 정밀도(Citation Precision)와 재현율(Recall)이 여전히 큰 개선 여지를 보이며 유창함과 근거 충실도 간 괴리가 존재한다.",
                source_url="https://arxiv.org/abs/2305.14627",
                source_locator="Gao et al. (EMNLP 2023, ALCE), Section 4-5, Table 2",
                experiment_setup="ASQA, QAMPARI, ELI5에서 NLI 기반 Citation Precision/Recall 자동 검증",
            ),
            EvidenceSeed(
                claim_text="Search-R1은 RLVR 학습 시 검색 엔진이 반환한 문서를 손실에서 마스킹하여 다단계 검색 쿼리 생성과 중단 시점을 스스로 최적화했다.",
                source_url="https://arxiv.org/abs/2503.09516",
                source_locator="Jin et al. (2025, Search-R1), Section 3-4, Table 1",
                experiment_setup="7개 멀티홉 QA 데이터셋에서 표준 RAG 및 프롬프트 기반 IRCoT 대비 성능 비교",
            ),
        ],
    ),
    # ==================== Topic 6: workflows-agents-mcp-codeact (Lv.2-4) ====================
    StudyDocSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=2,
        title="Workflow vs Autonomous Agent 경계, MCP 아키텍처 및 CodeAct 구조",
        body_markdown=r"""# 워크플로 vs 에이전트 · MCP · CodeAct — Lv.2 핵심 구조

## 1. 정량적 문제의식
단일 단계 성공률이 $90\%$인 자율 에이전트가 10단계를 직렬로 수행하면 종단 간 성공률은 $0.9^{10} \approx \mathbf{34.9\%}$로 급락하며, 매 턴 누적 대화 이력을 재전송하므로 토큰 비용이 **제곱($O(T^2)$)**으로 증가합니다.
따라서 프로덕션 에이전트 엔지니어링의 제1원칙은 **최소 필요 자율성(Minimum Necessary Autonomy)**입니다. 경로가 예측 가능한 작업은 결정론적 **Workflow(State-Graph)**로 고정하고, 탐색 깊이·도구 조합을 사전에 알 수 없는 문제(코드 디버깅, 심층 리서치)에만 개방형 **Autonomous Agent**를 투입합니다.

```mermaid
flowchart LR
    TASK["작업 진입"] --> DEC{"실행 경로를 사전에 예측 가능?"}
    DEC -- "예 (정형 파이프라인)" --> WF["Workflow: Chaining / Routing / Parallel / Evaluator-Optimizer"]
    DEC -- "아니오 (개방형 탐색)" --> AG["Autonomous Agent Loop (ReAct / CodeAct)"]
    AG <--> MCP["MCP Server (표준 Tool/Resource + Read/Write 권한 분리)"]
    AG --> VER["Generator-Verifier 독립 검증기 & Human Approval Gate"]
```

---

## 2. 핵심 구성 요소: MCP & CodeAct
- **MCP (Model Context Protocol)**: $M$개 AI 앱과 $N$개 외부 도구를 매번 $M \times N$ 맞춤 코드로 묶던 문제를 $M + N$ 표준 프로토콜(`stdio` 로컬 / `streamable-http` 원격)로 통합합니다. 핵심은 **읽기(`read`)와 부작용 쓰기(`write`) 권한의 엄격한 분리**입니다.
- **CodeAct (Code-as-Action)**: JSON 도구 호출을 10번 왕복(10회 LLM 호출)하는 대신, 파이썬 코드 한 블록으로 루프·필터·집계를 조합해 **격리된 샌드박스**에서 실행함으로써 LLM 호출 횟수와 컨텍스트 오염을 3~5배 줄입니다.

---

## 3. 핵심 오개념 교정 FAQ
- **Q1. "도구(MCP Tool)를 100개 한꺼번에 에이전트 시스템 프롬프트에 연결해 두면 알아서 제일 좋은 걸 골라 쓴다?"**
  - **교정**: 도구 스키마 100개만 해도 25,000토큰 이상을 점유해 Prefix 비용이 폭증하고 유사 도구 간 선택 혼동(Tool Confusion)으로 정확도가 급락합니다. 도구가 20~30개를 넘으면 **동적 도구 검색(Tool Retrieval)**이나 계층 라우팅을 적용해야 합니다.
""",
        spoken_script_ko=(
            "워크플로와 에이전트, 엠씨피와 코드액트 레벨 투 핵심 구조입니다. "
            "에이전트 한 단계 성공률이 구십 퍼센트여도 열 단계를 자율적으로 연결하면 전체 성공률은 삼십오 퍼센트 밑으로 떨어지고 토큰 비용은 제곱으로 불어납니다. "
            "그래서 실행 순서를 미리 알 수 있는 업무는 결정론적 워크플로로 고정하고, 코드 디버깅처럼 경로를 예측할 수 없는 문제에만 자율 에이전트를 쓰는 최소 필요 자율성 원칙이 중요합니다. "
            "엠씨피는 다양한 AI 앱과 도구를 표준 인터페이스로 연결하되 읽기와 쓰기 권한을 분리해야 안전하며, "
            "코드액트는 제이슨 도구를 여러 번 왕복하는 대신 격리된 샌드박스에서 짧은 코드 한 번으로 데이터를 조합해 호출 횟수와 문맥 낭비를 크게 줄입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Anthropic 프로덕션 에이전트 분석에 따르면 가장 성공적인 LLM 시스템은 복잡한 자율 프레임워크보다 단순하고 조합 가능한 Workflow 패턴(Routing, Parallelization, Evaluator-Optimizer)에서 시작한다.",
                source_url="https://www.anthropic.com/engineering/building-effective-agents",
                source_locator="Anthropic Engineering (2024, Building Effective Agents), Workflows vs Agents Section",
                experiment_setup="다수 엔터프라이즈 프로덕션 에이전트 구축 사례 기반 아키텍처 패턴 분류",
            ),
            EvidenceSeed(
                claim_text="CodeAct는 JSON/텍스트 도구 호출 대신 실행 가능한 Python 코드를 에이전트 액션 공간으로 통합해 다단계 도구 조합 태스크 성공률을 최대 20% 향상하고 평균 턴 수를 줄였다.",
                source_url="https://arxiv.org/abs/2402.01030",
                source_locator="Wang et al. (ICML 2024, Executable Code Actions / CodeAct), Section 3-4, Table 2",
                experiment_setup="17개 LLM 대상 API-Bank 및 M3ToolEval에서 JSON vs CodeAct 성공률·턴 수 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=3,
        title="Generator-Verifier 신뢰도 수학, 권한 분리 FastMCP 및 State-Graph 구현",
        body_markdown=r"""# 워크플로 vs 에이전트 · MCP · CodeAct — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
1회 생성 정확도가 $p_g = 0.70$인 에이전트에 독립적인 검증기(단위 테스트 또는 별도 컨텍스트 Verifier: 정탐률 $p_{\text{tp}} = 0.92$, 오탐률 $p_{\text{fp}} = 0.08$)를 붙여 최대 $K = 3$회 재시도하는 **Generator-Verifier 루프**를 구성하면, 최종 성공 확률은 단순 1회 생성 **70.0%**에서 약 **95.6%**로 도약합니다.
반면 검증 없이 에이전트 5개가 직렬 핸드오프하면 $0.85^5 \approx \mathbf{44.4\%}$로 추락하고, 턴당 누적 컨텍스트 $C_t = C_0 + t \cdot \Delta$에 의해 $T$턴 총 입력 토큰은 $\sum_{t=0}^{T-1}(C_0 + t\Delta) = T C_0 + \frac{T(T-1)}{2}\Delta = O(T^2)$로 증가합니다.

---

## 2. 정밀 수식, 권한 경계 스키마 및 Failure Mode (`Exact Mechanics`)
독립 검증기 재시도($K$회 상한) 하에서 한 번이라도 올바른 답이 생성되고 검증기를 통과할 확률의 하한은 다음과 같습니다:
$$P_{\text{success}}(K) \ge 1 - \left(1 - p_g \cdot p_{\text{tp}}\right)^K$$
- **MCP Tool Security State Machine**:
  - `READ_SCOPE` 도구(`get_*`, `search_*`): 부작용 없음 → 즉시 실행.
  - `WRITE_SCOPE` 도구(`submit_*`, `publish_*`, `delete_*`): 반드시 `token_scope == 'write' AND user_confirmed == True` 결정론적 게이트를 통과해야 실행되며 `audit_logs`에 기록.
- **Failure Mode**: ① 에러 메시지가 `"500 Error"`처럼 불투명해 에이전트가 똑같은 잘못된 인자로 5번 재시도하는 루프(Poka-yoke 교정 힌트 반환 필수), ② 비신뢰 외부 데이터가 쓰기 도구를 호출하도록 유도하는 Indirect Prompt Injection.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    scope: str  # "read" | "write"
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    required_keys: tuple[str, ...] = ()


class ScopedMCPDispatcher:
    # Minimal read/write privilege-separated tool dispatcher with poka-yoke error recovery.

    def __init__(self, read_token: str, write_token: str) -> None:
        self.read_token = read_token
        self.write_token = write_token
        self.tools: dict[str, ToolSpec] = {}
        self.audit_log: list[dict[str, Any]] = []

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def dispatch(
        self,
        tool_name: str,
        args: dict[str, Any],
        token: str,
        user_confirmed: bool = False,
    ) -> dict[str, Any]:
        if tool_name not in self.tools:
            return {
                "ok": False,
                "error": f"Unknown tool '{tool_name}'. Available tools: {sorted(self.tools.keys())}",
            }
        spec = self.tools[tool_name]
        if spec.scope == "read":
            if token not in (self.read_token, self.write_token):
                return {"ok": False, "error": "Unauthorized: valid read or write token required."}
        else:
            if token != self.write_token or not user_confirmed:
                return {
                    "ok": False,
                    "error": "Blocked by Write Gate: write_token AND user_confirmed=True are mandatory.",
                }
        missing = [k for k in spec.required_keys if k not in args]
        if missing:
            return {
                "ok": False,
                "error": f"Missing required arguments {missing}. Fix arguments and retry.",
            }
        result = spec.handler(args)
        self.audit_log.append({"tool": tool_name, "scope": spec.scope, "ok": True})
        return {"ok": True, "data": result}


def run_generator_verifier_loop(
    generate_fn: Callable[[str | None], str],
    verify_fn: Callable[[str], tuple[bool, str]],
    max_attempts: int = 3,
) -> dict[str, Any]:
    feedback: str | None = None
    history: list[dict[str, Any]] = []
    for attempt in range(1, max_attempts + 1):
        candidate = generate_fn(feedback)
        passed, critique = verify_fn(candidate)
        history.append({"attempt": attempt, "passed": passed, "critique": critique})
        if passed:
            return {"status": "verified", "attempt": attempt, "output": candidate, "history": history}
        feedback = critique
    return {"status": "failed_after_budget", "attempt": max_attempts, "output": None, "history": history}
```

- **Production Mapping**:
  - `FastMCP` / `mcp.server.mcpserver.MCPServer` (`apps/api/mcp_server.py`): 본 플랫폼의 10개 MCP 도구가 정확히 위 `read`/`write` 권한 분리와 `user_confirmed=True` 게이트를 그대로 구현합니다.
  - `LangGraph` / 순수 Python State-Graph: 복잡한 추상화 프레임워크보다 명시적 상태 딕셔너리 + 단위 테스트 가능한 결정론적 전환 함수가 디버깅과 회귀 평가에 훨씬 유리합니다.

---

## 4. 패턴 비교표 & When NOT to Use (안티패턴)

| 패턴 | 종단 간 신뢰도 | 토큰 비용 | 디버깅 용이성 | 최적 적용 영역 |
|---|---|---|---|---|
| **단일 프롬프트** | 낮음 ($p_g$) | **최소 (1x)** | 쉬움 | 단순 분류·포맷 변환 |
| **Generator–Verifier 루프** | **매우 높음 ($1-(1-p_g p_{\text{tp}})^K$)** | 중간 (1.3~2.5x) | **우수** | 코드 생성, SQL/Cypher 검증, 근거 확인 |
| **개방형 자율 멀티에이전트** | 변동 큼 (오류 누적 위험) | **매우 높음 (5~15x)** | 어려움 | 병렬 독립 리서치, 미지 코드베이스 탐색 |

### When NOT to Use (안티패턴)
1. **생성기(Generator)와 검증기(Verifier)에 동일한 대화 이력을 공유시켜 "네 답이 맞는지 스스로 점검해 봐"라고 묻는 것**: 자기 확인 편향(Self-Confirmation Bias) 때문에 오류 검출률이 급락합니다. Verifier는 반드시 **결정론적 실행기(테스트/린터/AST)** 또는 **격리된 새 컨텍스트**로 돌려야 합니다.
2. **샌드박스 격리(네트워크·파일시스템 차단) 없이 LLM이 생성한 CodeAct 파이썬 코드를 호스트 OS에서 `exec()` 실행**: 간접 프롬프트 인젝션 1건으로 로컬 인증 파일과 `.env`가 즉시 탈취됩니다.
""",
        spoken_script_ko=(
            "워크플로와 엠씨피, 생성-검증 루프 레벨 쓰리 핵심 수식과 구현입니다. "
            "일회 성공률이 칠십 퍼센트인 에이전트도 독립적인 검증기를 붙여 최대 세 번 재시도하면 최종 성공률이 구십오 퍼센트 이상으로 뛰어오릅니다. "
            "단, 검증기는 생성기와 같은 대화 맥락을 공유하면 자기 합리화에 빠지므로 반드시 단위 테스트 같은 결정론적 실행기나 완전히 격리된 새 문맥으로 돌려야 합니다. "
            "도구 디스패처에서는 읽기 도구와 쓰기 도구의 토큰 권한을 분리하고, 쓰기 작업은 사용자 명시 동의 플래그와 감사 로그를 코드 레벨에서 강제해야 합니다. "
            "또한 도구 오류가 났을 때 단순 에러 코드 대신 에이전트가 인자를 고쳐 재시도할 수 있는 구체적 힌트를 돌려주는 포카요케 설계가 실전 안정성을 크게 높입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="도구 인터페이스 설계에서 포카요케(Poka-yoke: 실수하기 어렵게 만드는 인자 설계, 예: 상대 경로 대신 절대 경로 요구)는 모델 프롬프트 수정보다 에이전트 오류율을 더 크게 낮춘다.",
                source_url="https://www.anthropic.com/engineering/building-effective-agents",
                source_locator="Anthropic Engineering (2024, Building Effective Agents), Appendix 2 (Prompt Engineering Your Tools)",
                experiment_setup="SWE-bench Verified 에이전트 도구 스키마 개선 전후 오류율 비교",
            ),
            EvidenceSeed(
                claim_text="Model Context Protocol(MCP)은 Host-Client-Server 아키텍처로 도구·리소스·프롬프트를 표준화하며 쓰기/부작용 도구에 대해 사용자 동의 및 최소 권한 경계를 권고한다.",
                source_url="https://modelcontextprotocol.io/specification",
                source_locator="Model Context Protocol Specification (2025), Security & Authorization Principles",
                experiment_setup="MCP stdio 및 Streamable HTTP 전송 계층과 도구 주석/권한 모델 명세",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=4,
        title="동적 도구 검색(Tool Retrieval), 서브에이전트 컨텍스트 격리 및 실전 장애 디버깅",
        body_markdown=r"""# 워크플로 vs 에이전트 · MCP · CodeAct — Lv.4 대규모 도구 & 멀티에이전트 경제학

## 1. 정량적 병목 동기 (`Quantitative Why`)
MCP 서버 8개를 연결해 도구 스키마가 **120개(도구당 평균 280토큰 = 33,600토큰)**에 달하면, 단순 질문 1회에도 매번 33.6K 토큰을 Prefill해야 하며 유사 도구 간 잘못된 선택(Tool Selection Error)이 **12% → 38%**로 급증합니다.
또한 단일 에이전트가 대형 리포지터리 파일 30개를 직접 읽으면 컨텍스트 80,000토큰이 원시 탐색 로그로 오염되지만, **서브에이전트 컨텍스트 격리(Context Isolation)**로 탐색을 위임하고 1,500토큰 요약만 반환받으면 부모 컨텍스트 오염을 **98% 차단**할 수 있습니다.

---

## 2. 도구 선택 복잡도 및 멀티에이전트 토큰 증폭 모델 (`Exact Mechanics`)
- **2단계 동적 도구 검색(Dynamic Tool Retrieval)**: 전체 도구 $N$개 중 질의 임베딩/키워드로 상위 $k \ll N$개(예: $k=8$) 스키마만 주입하면 스키마 프롬프트 복잡도가 $O(N)$에서 $O(k)$로 축소됩니다. 단, Prefix Cache를 깨지 않으려면 자주 쓰는 Core 도구 10개는 정적 프리픽스에 고정하고 확장 도구만 동적 검색 도구(`search_tools`)로 지연 로딩합니다.
- **멀티에이전트 비용 증폭**: 에이전트 $M$명이 평균 $T$턴씩 주고받으며 컨텍스트 $C$를 유지하면 총 비용은 단일 에이전트 대비 $\approx M \cdot \gamma$배($\gamma \in [1.5, 4.0]$ 통신 오버헤드) 증가하므로, **① 병렬 독립 탐색(Fan-out)** 또는 **② 컨텍스트 격리(Context Isolation)**의 명확한 이득이 있을 때만 서브에이전트를 생성해야 합니다.
- **Failure Mode**: *Telephone Game(전달 왜곡)* — 서브에이전트가 원문 파일 경로·수치·에러 라인을 과도하게 요약해 부모 에이전트가 잘못된 코드를 작성하는 문제(구조화 JSON 산출물 스키마로 방어).

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import re
from dataclasses import dataclass


@dataclass
class IndexedTool:
    name: str
    description: str
    tokens_cost: int
    is_core: bool = False


def retrieve_relevant_tools(
    query: str,
    registry: list[IndexedTool],
    top_k_dynamic: int = 5,
) -> dict[str, object]:
    # Keeps core tools fixed in static prefix (preserving KV cache) and retrieves only top-k extended tools.
    core_tools = [t for t in registry if t.is_core]
    extended = [t for t in registry if not t.is_core]
    q_terms = set(re.findall(r"[a-z0-9가-힣_]+", query.lower()))

    scored: list[tuple[int, IndexedTool]] = []
    for tool in extended:
        t_terms = set(re.findall(r"[a-z0-9가-힣_]+", f"{tool.name} {tool.description}".lower()))
        overlap = len(q_terms & t_terms)
        scored.append((overlap, tool))
    scored.sort(key=lambda x: x[0], reverse=True)
    selected_ext = [t for score, t in scored[:top_k_dynamic] if score > 0]

    total_full_tokens = sum(t.tokens_cost for t in registry)
    active_tokens = sum(t.tokens_cost for t in core_tools + selected_ext)
    return {
        "core_static_tools": [t.name for t in core_tools],
        "retrieved_dynamic_tools": [t.name for t in selected_ext],
        "prompt_tokens_saved": total_full_tokens - active_tokens,
        "saving_pct": round((1.0 - active_tokens / max(1, total_full_tokens)) * 100.0, 1),
    }


def estimate_multiagent_roi(
    subtasks: int,
    raw_explore_tokens_per_task: int,
    summary_tokens_per_task: int,
    parallel_workers: int,
) -> dict[str, float]:
    # Quantifies context-window savings and wall-clock speedup from isolated subagents.
    single_agent_peak_ctx = subtasks * raw_explore_tokens_per_task
    coordinator_peak_ctx = subtasks * summary_tokens_per_task
    ctx_reduction_pct = (1.0 - coordinator_peak_ctx / max(1, single_agent_peak_ctx)) * 100.0
    wall_speedup = subtasks / max(1.0, (subtasks / max(1, parallel_workers)) + 0.35)
    return {
        "single_agent_peak_ctx": float(single_agent_peak_ctx),
        "coordinator_peak_ctx": float(coordinator_peak_ctx),
        "context_isolation_saving_pct": round(ctx_reduction_pct, 1),
        "estimated_wall_speedup_x": round(wall_speedup, 2),
    }
```

- **Production Mapping**:
  - `FastMCP` + Tool Search Meta-Tool: 핵심 8~10개 도구만 정적 노출하고 나머지 수백 개 API는 `search_tools(query)` 호출 시점에 스키마를 반환해 캐시 적중률과 도구 선택 정확도를 동시에 지킵니다.
  - `vLLM` / `SGLang` 병렬 서빙 + 서브에이전트: 독립 리서치 서브에이전트들을 동일 시스템 프리픽스로 병렬 Fan-out하면 `RadixAttention` 프리픽스 공유 덕분에 추가 Prefill 비용이 크게 줄어듭니다.

---

## 4. 비교 매트릭스 & When NOT to Use (안티패턴)

| 오케스트레이션 구조 | 부모 컨텍스트 오염 | 벽시계 지연(Latency) | 총 토큰 소비 | 적합 사례 |
|---|---|---|---|---|
| **단일 에이전트 + 워크플로** | 중간 | 보통 | **최소 (1x)** | 긴밀히 결합된 순차 수정·단일 파일 디버깅 |
| **격리 서브에이전트 (Fan-out/Fan-in)** | **극소 (90%+ 격리)** | **매우 빠름 (병렬)** | 중간 (1.5~3x) | 다수 논문·모듈 독립 조사 후 집계 |
| **역할극 대화형 멀티에이전트** | 높음 (대화 누적) | 매우 느림 | **과다 (5~15x)** | 대부분 프로덕션 환경에서 비권장 |

### When NOT to Use (안티패턴)
1. **강하게 결합된 동일 파일 편집 작업을 3개 서브에이전트에게 쪼개서 위임**: 컨텍스트 불일치와 충돌 병합 오류로 단일 에이전트보다 느리고 품질이 떨어집니다.
2. **서브에이전트에게 자유 산문 요약만 받아 의사결정**: 정확한 파일 경로·라인 번호·수치가 누락되는 전달 왜곡(Telephone Game)이 생기므로 반드시 구조화 JSON 반환 스키마를 강제해야 합니다.
""",
        spoken_script_ko=(
            "에이전트 아키텍처 레벨 포, 대규모 도구 검색과 서브에이전트 컨텍스트 격리입니다. "
            "엠씨피 도구가 백 개를 넘어가면 스키마만 삼만 토큰을 차지하고 도구 선택 오류도 급증합니다. "
            "따라서 핵심 도구 열 개만 정적 프리픽스에 고정해 캐시를 지키고, 나머지 확장 도구는 필요할 때 동적 검색으로 불러오는 이단계 구조가 필수입니다. "
            "또한 멀티에이전트의 진짜 공학적 목적은 사람처럼 역할극을 하는 것이 아니라, 거대한 탐색 노이즈로부터 부모 에이전트의 문맥을 보호하는 컨텍스트 격리와 독립 작업의 병렬화에 있습니다. "
            "단, 서브에이전트가 자유 문장으로만 요약하면 핵심 파일 경로와 수치가 빠지는 전달 왜곡이 생기므로 반드시 구조화된 출력 형식을 강제해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Anthropic 멀티에이전트 리서치 시스템 분석에서 오케스트레이터-서브에이전트 구조는 컨텍스트 격리와 병렬 검색으로 복잡한 광역 조사 성능을 크게 높였으나, 단일 에이전트 대비 약 15배의 토큰을 소비하므로 고가치 탐색에만 선별 적용해야 한다.",
                source_url="https://www.anthropic.com/engineering/multi-agent-research-system",
                source_locator="Anthropic Engineering (2025, How we built our multi-agent research system), Architecture & Token Economics",
                experiment_setup="단일 에이전트 vs 병렬 서브에이전트 리서치 정확도(+90.2%) 및 토큰 사용량 비교",
            ),
            EvidenceSeed(
                claim_text="도구 수가 수십~수백 개로 증가할 때 전체 스키마 투입 대비 동적 도구 검색(Tool Retrieval)은 프롬프트 토큰을 80% 이상 절감하면서 도구 호출 F1을 향상시킨다.",
                source_url="https://arxiv.org/abs/2307.16789",
                source_locator="Qin et al. (ICLR 2024, ToolLLM), Section 3.2 (Tool Retriever)",
                experiment_setup="16,000+ REST API 환경에서 검색 기반 도구 선택 정확도 검증",
            ),
        ],
    ),
]


QUESTIONS: list[QuestionSeed] = [
    # ==================== Topic 4: context-engineering-constrained-decoding (8 questions) ====================
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=2,
        question_type="mcq",
        prompt_ko="멀티턴 에이전트에서 KV Prefix Cache 적중률을 극대화하기 위한 3단 프롬프트 배치 순서는?",
        options=[
            "A. 현재 시각·동적 검색 결과 → 시스템 프롬프트 → 대화 이력",
            "B. 완전 정적 시스템/도구 정의 → Append-only 대화 이력 → 말미 동적 변수/질의",
            "C. 매 턴 랜덤 정렬된 도구 스키마 → 사용자 질문 → 시스템 프롬프트",
            "D. 대화 이력 역순 배치 → 동적 타임스탬프 → 정적 예제",
        ],
        correct_answer="B",
        explanation_ko="Causal Mask 특성상 앞쪽 토큰이 하나라도 바뀌면 이후 모든 KV 캐시가 깨지므로, 정적 프리픽스를 최상단에 두고 동적 변수는 맨 뒤에 배치해야 합니다.",
        source_locator="SGLang RadixAttention & Prefix Caching Design",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
    ),
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 복잡한 추론 문제에서 자유 사고 과정(<think> 또는 reasoning 필드) 없이 최종 JSON 정답 키를 첫 필드로 강제하면 추론 정확도가 오히려 하락할 수 있다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 자기회귀 모델이 추론 전에 결론 토큰을 먼저 샘플링하게 되면 정확도가 크게 떨어지므로 사고 구간을 결론 앞에 분리해야 합니다.",
        source_locator="Tam et al. (2024, Let Me Speak Freely?) Section 4",
        prerequisite_topic_slug="decoding-sampling-mtp-dllm",
    ),
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=2,
        question_type="mcq",
        prompt_ko="XGrammar와 Outlines 같은 문법 제약 디코딩(Constrained Decoding) 엔진이 100% JSON 스키마 준수를 보장하는 핵심 원리는?",
        options=[
            "A. 생성이 끝난 뒤 깨진 JSON을 정규식으로 수정한다",
            "B. 각 디코딩 스텝에서 현재 FSM/PDA 문법 상태에 어긋나는 토큰들의 로짓을 -inf로 마스킹한다",
            "C. 모델 가중치를 매 요청마다 JSON 데이터로 미세조정한다",
            "D. Temperature를 0으로 고정한다",
        ],
        correct_answer="B",
        explanation_ko="사전 컴파일된 FSM/CFG 상태별 허용 토큰 마스크를 로짓 벡터에 적용해 문법 위반 토큰의 샘플링 확률을 정확히 0으로 만듭니다.",
        source_locator="XGrammar Section 3",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
    ),
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=2,
        question_type="mcq",
        prompt_ko="명목 128K 컨텍스트 모델에 무관한 방해 문서와 에러 로그를 대량 투입했을 때 추론 정확도가 급락하는 현상을 무엇이라 부르나요?",
        options=[
            "A. Weight Absorption",
            "B. Context Rot (문맥 부패)",
            "C. Linear Mode Connectivity",
            "D. Bank Conflict",
        ],
        correct_answer="B",
        explanation_ko="유효 신호 대 잡음비가 떨어지며 명목 길이보다 훨씬 짧은 구간에서 어텐션이 분산되어 정확도가 하락하는 현상을 Context Rot이라 합니다.",
        source_locator="RULER (COLM 2024) Section 4",
        prerequisite_topic_slug="attention-gqa-mla-rope",
    ),
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=2,
        question_type="ox",
        prompt_ko="O/X: SGLang의 Jump-Forward Decoding은 JSON 키 이름처럼 문법상 가능한 다음 토큰 경로가 하나뿐인 구간을 LLM Forward Pass 없이 건너뛰어 속도를 높인다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 단일 결정 경로 구간을 한 번에 삽입하여 구조화 출력 생성을 가속합니다.",
        source_locator="SGLang Section 4",
        prerequisite_topic_slug="modern-llm-serving-engines",
    ),
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=3,
        question_type="calculation",
        prompt_ko="10턴 에이전트에서 정적 프리픽스 16,000토큰, 매 턴 추가 대화 1,000토큰(총 누적 입력 205,000토큰)일 때, Prefix Cache를 100% 유지한 경우와 상단 타임스탬프 삽입으로 매 턴 캐시가 깨진 경우의 실제 Prefill 계산 토큰 수와 절감 배수를 계산하세요.",
        correct_answer="유지 시 25,000토큰 vs 무효화 시 205,000토큰 (8.2배 절감 / 캐시 적중률 87.8%)",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "캐시 유지 시 신규 계산량 16,000 + 9*1,000 = 25,000토큰", "keywords": ["25000", "25,000", "25k"], "weight": 30},
            {"id": "cp2", "concept": "무효화 시 누적 전량 205,000토큰 재계산", "keywords": ["205000", "205,000", "205k"], "weight": 25},
            {"id": "cp3", "concept": "약 8.2배 절감 / 캐시 적중률 약 87.8%", "keywords": ["8.2", "8배", "87.8", "88"], "weight": 25},
            {"id": "cp4", "concept": "Causal Attention 의존성으로 앞단 변경 시 전체 무효화 설명", "keywords": ["causal", "인과", "앞", "무효화"], "weight": 20},
        ],
        explanation_ko="1턴에 16K, 이후 9턴에 각 1K씩 총 25,000토큰만 계산하면 되므로 전량 재계산(205,000토큰) 대비 8.2배의 Prefill FLOPs와 비용을 절감합니다.",
        source_locator="Prefix Caching Quantitative Analysis",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
    ),
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=3,
        question_type="oral",
        prompt_ko="[구술] 추론 모델(<think>)에서 스키마 100% 보장 JSON 출력과 높은 추론 정확도를 동시에 얻기 위한 2단계 상태 전이 설계를 말로 설명하세요.",
        correct_answer="<think>가 닫힐 때까지는 비제약 자유 추론을 허용하고, </think> 직후에만 CFG/JSON 제약 디코딩 마스크를 활성화하며 JSON 내부에서도 근거 필드를 결론 앞에 둔다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "<think> 추론 구간은 비제약 자유 생성 허용", "keywords": ["think", "자유", "비제약", "추론"], "weight": 30},
            {"id": "cp2", "concept": "</think> 종료 태그 이후 CFG/FSM 마스크 활성화", "keywords": ["이후", "마스크", "cfg", "fsm", "제약"], "weight": 30},
            {"id": "cp3", "concept": "직접 JSON 강제 시 추론 정확도 하락 원인(자기 합리화)", "keywords": ["하락", "합리화", "결론", "먼저"], "weight": 20},
            {"id": "cp4", "concept": "JSON 스키마 내 reasoning 필드 선행 배치", "keywords": ["순서", "근거", "reasoning", "앞"], "weight": 20},
        ],
        explanation_ko="자유 사고 구간과 문법 제약 출력 구간을 상태 기계로 분리해야 추론 품질 저하 없이 100% 스키마를 준수할 수 있습니다.",
        source_locator="Tam et al. (2024) & vLLM Reasoning Parser",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
    ),
    QuestionSeed(
        topic_slug="context-engineering-constrained-decoding",
        level=3,
        question_type="essay",
        prompt_ko="XGrammar가 어휘 크기 128K LLM에서 매 스텝 정규식 검사의 지연 병목을 <40us로 낮춘 사전 분할(Context-independent vs dependent) 아이디어를 설명하세요.",
        correct_answer="어휘 토큰의 대다수는 문맥 독립적이라 오프라인 사전 컴파일된 비트마스크로 O(1) 조회하고, 소수의 문맥 의존(스택) 토큰만 런타임에 평가한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "128K 전체 어휘를 매 스텝 검사할 때의 CPU 지연 병목 지적", "keywords": ["128", "어휘", "지연", "cpu"], "weight": 25},
            {"id": "cp2", "concept": "컨텍스트 독립 토큰의 사전 컴파일 비트마스크 O(1) 조회", "keywords": ["독립", "사전", "컴파일", "비트마스크"], "weight": 35},
            {"id": "cp3", "concept": "소수 컨텍스트 의존(PDA 스택) 토큰만 런타임 검사", "keywords": ["의존", "런타임", "스택", "소수"], "weight": 25},
            {"id": "cp4", "concept": "GPU Decode와 CPU 마스크 계산 오버랩 가능성", "keywords": ["오버랩", "병렬", "지연"], "weight": 15},
        ],
        explanation_ko="대부분의 토큰은 현재 문법 상태만으로 허용 여부가 결정되므로 사전 컴파일된 비트셋을 O(1)로 꺼내고 극소수 문맥 의존 토큰만 런타임에 확인합니다.",
        source_locator="XGrammar Section 3.2",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
        commute_compatible=False,
    ),
    # ==================== Topic 5: hybrid-agentic-rag-graphrag (8 questions) ====================
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=1,
        question_type="mcq",
        prompt_ko="에러 코드, 제품 모델명, 논문 수식 번호 같은 정확한 식별자 질의에서 Dense 벡터 검색 단독보다 Hybrid RAG가 훨씬 강한 이유는?",
        options=[
            "A. BM25/SPLADE 어휘 검색이 정확한 토큰 일치를 놓치지 않고 포착하기 때문",
            "B. Dense 벡터가 영어만 지원하기 때문",
            "C. Hybrid RAG가 LLM 가중치를 실시간 수정하기 때문",
            "D. BM25가 GPU Tensor Core를 사용하기 때문",
        ],
        correct_answer="A",
        explanation_ko="의미 임베딩은 희귀 고유 코드나 수식 번호를 뭉개기 쉬우므로 어휘 검색(BM25/SPLADE)과 결합해야 Recall을 지킬 수 있습니다.",
        source_locator="Contextual Retrieval & Hybrid Search",
        prerequisite_topic_slug="tokenization-embeddings-rerankers",
    ),
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=1,
        question_type="ox",
        prompt_ko="O/X: Cross-Encoder Reranker는 100만 개 전체 문서에 직접 적용하기보다 앞단 Hybrid 검색으로 추린 상위 40~100개 후보에 적용하는 것이 정석이다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. Cross-Encoder는 Query와 문서를 함께 어텐션하므로 전수 스캔은 불가능하지만, Top-50 후보 재순위화에는 수십 밀리초로 압도적 정밀도를 제공합니다.",
        source_locator="Multi-Stage Retrieval Architecture",
        prerequisite_topic_slug="tokenization-embeddings-rerankers",
    ),
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=2,
        question_type="mcq",
        prompt_ko="BM25와 Dense 검색 결과를 결합할 때 RRF(Reciprocal Rank Fusion)가 단순 점수 합산보다 선호되는 이유는?",
        options=[
            "A. 두 검색기의 원본 점수 스케일과 분포가 완전히 달라 순위(Rank) 기반 역수 합산이 별도 정규화 튜닝 없이도 강건하기 때문",
            "B. RRF가 문서 청킹 크기를 자동으로 줄여주기 때문",
            "C. RRF가 Cross-Encoder를 대체하기 때문",
            "D. RRF가 지식 그래프를 자동 생성하기 때문",
        ],
        correct_answer="A",
        explanation_ko="BM25([0, ∞))와 코사인 유사도([-1, 1])는 스케일이 다르므로 순위 기반 RRF(1 / (k + rank))가 안정적으로 융합합니다.",
        source_locator="Cormack et al. SIGIR 2009 RRF Section 2",
        prerequisite_topic_slug="tokenization-embeddings-rerankers",
    ),
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=2,
        question_type="mcq",
        prompt_ko="Microsoft GraphRAG가 일반 Hybrid Vector RAG 대비 확실한 우위를 가지는 대표적 질의 유형은?",
        options=[
            "A. 특정 제품 매뉴얼 1페이지에 적힌 볼트 규격 수치 조회",
            "B. 수백 편 문서 전체를 관통하는 공통 주제와 거시적 추세를 요약하는 전역(Global Sensemaking) 질의",
            "C. 1초마다 갱신되는 실시간 주가 조회",
            "D. 단일 에러 로그 스택 트레이스 검색",
        ],
        correct_answer="B",
        explanation_ko="GraphRAG는 Leiden 커뮤니티 계층 요약을 미리 구축하므로 Top-K 국소 청크로 답할 수 없는 코퍼스 전역 요약 질의에 강합니다.",
        source_locator="Edge et al. GraphRAG Section 2-3",
        prerequisite_topic_slug="tokenization-embeddings-rerankers",
    ),
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 실시간으로 문서가 빈번히 수정되는 사내 FAQ 검색에 전역 커뮤니티 재구축이 필요한 MS GraphRAG를 도입하면 인덱싱 비용과 갱신 지연이 과도해지는 안티패턴이 된다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 국소 사실 질의와 잦은 문서 갱신 환경에서는 Contextual Hybrid RAG + Reranker가 비용·지연·정확도 모두 우월합니다.",
        source_locator="GraphRAG vs Hybrid RAG Trade-offs",
        prerequisite_topic_slug="layout-vlm-parsing-contextual-chunking",
    ),
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=3,
        question_type="calculation",
        prompt_ko="문서 A가 BM25에서 1위, Dense에서 10위이고, 문서 B가 BM25에서 3위, Dense에서 3위일 때 k=60, 가중치 1.0인 RRF 점수를 각각 비교하여 어느 문서가 상위에 오르는지 설명하세요.",
        correct_answer="문서 B (2/63 ≈ 0.03175) > 문서 A (1/61 + 1/70 ≈ 0.03068)",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "문서 A RRF = 1/61 + 1/70 ≈ 0.03068 계산", "keywords": ["61", "70", "0.030", "0.031"], "weight": 30},
            {"id": "cp2", "concept": "문서 B RRF = 1/63 + 1/63 = 2/63 ≈ 0.03175 계산", "keywords": ["63", "0.0317", "0.032"], "weight": 30},
            {"id": "cp3", "concept": "문서 B가 더 높은 순위를 얻는 결론 도출", "keywords": ["b", "문서 b", "높"], "weight": 20},
            {"id": "cp4", "concept": "RRF가 양쪽 검색기 모두에서 일관되게 상위권인 합의를 우대함을 설명", "keywords": ["합의", "모두", "일관", "균형"], "weight": 20},
        ],
        explanation_ko="A = 1/61 + 1/70 ≈ 0.03068, B = 2/63 ≈ 0.03175로 양쪽 검색기 모두 상위권에 오른 B가 A를 앞섭니다. 이것이 RRF의 핵심 합의(Consensus) 특성입니다.",
        source_locator="RRF Eq. (1)",
        prerequisite_topic_slug="tokenization-embeddings-rerankers",
    ),
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=3,
        question_type="oral",
        prompt_ko="[구술] ColBERT의 Late Interaction(MaxSim)이 일반 Dense Bi-Encoder 및 Cross-Encoder와 각각 어떻게 다른지 저장 비용과 정밀도 관점에서 설명하세요.",
        correct_answer="문서당 단일 벡터 대신 토큰별 소차원 벡터를 저장해 질의 토큰별 최대 내적(MaxSim)을 합산함으로써 Bi-Encoder보다 세밀한 정합을 유지하면서 Cross-Encoder보다 수백 배 빠르다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "문서당 단일 벡터가 아닌 토큰별 벡터 저장", "keywords": ["토큰", "다중", "벡터", "저장"], "weight": 25},
            {"id": "cp2", "concept": "질의 각 토큰과 문서 토큰 간 최댓값 내적 합(MaxSim)", "keywords": ["maxsim", "최댓값", "내적", "합"], "weight": 30},
            {"id": "cp3", "concept": "Bi-Encoder 대비 세부 조건 보존 우위", "keywords": ["bi-encoder", "압축", "세밀", "정밀"], "weight": 25},
            {"id": "cp4", "concept": "Cross-Encoder 대비 지연시간 우위 및 ColBERTv2 압축 언급", "keywords": ["cross-encoder", "빠르", "압축", "지연"], "weight": 20},
        ],
        explanation_ko="ColBERT는 인코딩은 오프라인으로 분리하되 토큰 수준 상호작용(MaxSim)만 질의 시점으로 미루어 속도와 세밀한 정밀도의 절충점을 달성합니다.",
        source_locator="ColBERT & ColBERTv2 Section 3",
        prerequisite_topic_slug="tokenization-embeddings-rerankers",
    ),
    QuestionSeed(
        topic_slug="hybrid-agentic-rag-graphrag",
        level=4,
        question_type="essay",
        prompt_ko="HippoRAG(Personalized PageRank)가 MS GraphRAG 대비 멀티홉 검색에서 비용과 지연시간을 크게 줄이면서도 성능을 유지하는 원리와, 그래프 구축 시 Entity Resolution 실패가 미치는 영향을 서술하세요.",
        correct_answer="HippoRAG는 커뮤니티 전역 LLM 요약 대신 시드 엔티티에서 PPR 그래프 전파(수 ms)로 멀티홉 문서를 찾으며, Entity Resolution이 실패하면 동일 개념 노드가 분절되어 그래프 전파가 끊긴다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "전역 커뮤니티 요약/맵-리듀스 LLM 호출 제거로 비용·지연 절감", "keywords": ["요약", "비용", "지연", "맵"], "weight": 25},
            {"id": "cp2", "concept": "시드 엔티티에서 Personalized PageRank로 멀티홉 전파", "keywords": ["ppr", "pagerank", "전파", "멀티홉"], "weight": 30},
            {"id": "cp3", "concept": "Entity Resolution 실패 시 동일 엔티티 분절·경로 단절 위험", "keywords": ["resolution", "분절", "단절", "동일"], "weight": 25},
            {"id": "cp4", "concept": "허브 노드 편향 완화 또는 Hybrid RAG와의 병행 기준", "keywords": ["허브", "차수", "정규화", "hybrid"], "weight": 20},
        ],
        explanation_ko="HippoRAG는 희소 행렬 PPR 반복으로 수 밀리초 만에 다단계 연관 문서를 점수화하지만, 동의어 엔티티가 하나로 병합되지 않으면 다리가 끊겨 성능이 저하됩니다.",
        source_locator="HippoRAG (NeurIPS 2024) Section 3-4",
        prerequisite_topic_slug="tokenization-embeddings-rerankers",
        commute_compatible=False,
    ),
    # ==================== Topic 6: workflows-agents-mcp-codeact (8 questions) ====================
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=2,
        question_type="mcq",
        prompt_ko="실행 단계와 입출력이 명확히 고정된 3단계 문서 처리 파이프라인에 가장 적합한 아키텍처는?",
        options=[
            "A. 결정론적 Workflow (Prompt Chaining / State-Graph)",
            "B. 5명의 페르소나가 자유 토론하는 자율 멀티에이전트",
            "C. 도구 100개를 연결한 개방형 ReAct 루프",
            "D. 강화학습(PPO) 실시간 온라인 탐색기",
        ],
        correct_answer="A",
        explanation_ko="최소 필요 자율성 원칙에 따라 경로가 확정된 작업은 결정론적 Workflow로 구현해야 지연, 비용, 재현성 모두 최선입니다.",
        source_locator="Anthropic Building Effective Agents",
        prerequisite_topic_slug="context-engineering-constrained-decoding",
    ),
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=2,
        question_type="ox",
        prompt_ko="O/X: CodeAct(Code-as-Action)는 다단계 도구 결과를 JSON 왕복 호출 대신 실행 가능한 Python 코드 한 블록으로 조합해 LLM 호출 횟수와 컨텍스트 소모를 줄인다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 단, 반드시 네트워크·파일시스템이 격리된 샌드박스에서 실행해야 안전합니다.",
        source_locator="CodeAct (ICML 2024) Section 3",
        prerequisite_topic_slug="context-engineering-constrained-decoding",
    ),
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=2,
        question_type="mcq",
        prompt_ko="MCP 서버에서 `submit_quiz_answer`나 `publish_document` 같은 쓰기(Write) 도구를 외부 AI 비서에 노출할 때 반드시 적용해야 하는 보안 설계는?",
        options=[
            "A. 읽기 전용 토큰과 동일한 단일 토큰으로 모든 도구 개방",
            "B. 별도의 write-scoped 인증 토큰 + 사용자 명시 동의(user_confirmed=True) + 감사 로그 기록 강제",
            "C. 프롬프트 문장에 '실수하지 마라' 한 줄 추가",
            "D. 에러 발생 시 빈 200 OK 응답 반환",
        ],
        correct_answer="B",
        explanation_ko="간접 프롬프트 인젝션이나 비서 오작동으로 인한 부작용을 막으려면 코드 레벨에서 쓰기 토큰 분리와 사용자 확인 게이트를 강제해야 합니다.",
        source_locator="ADR-0003 & MCP Security Specification",
        prerequisite_topic_slug="indirect-prompt-injection-guardrails",
    ),
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=2,
        question_type="mcq",
        prompt_ko="멀티에이전트 시스템에서 서브에이전트(Subagent)를 도입해야 하는 가장 타당한 공학적 이유는?",
        options=[
            "A. '팀장·대리·신입' 같은 인간 역할극을 시키면 모델 지능이 높아지기 때문",
            "B. 방대한 탐색 로그로부터 부모 에이전트의 컨텍스트 윈도우를 격리(Context Isolation)하고 독립 탐색을 병렬화하기 위해",
            "C. 단일 에이전트보다 항상 토큰 비용이 1/5로 줄기 때문",
            "D. LLM의 최대 출력 길이가 100토큰으로 제한되기 때문",
        ],
        correct_answer="B",
        explanation_ko="서브에이전트는 총 토큰 소비는 늘지만, 탐색 노이즈를 격리해 부모의 추론 품질을 지키고 독립 작업을 병렬 가속할 때 진짜 가치를 냅니다.",
        source_locator="Anthropic Multi-Agent Research System",
        prerequisite_topic_slug="context-engineering-constrained-decoding",
    ),
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 도구 실행 실패 시 LLM에게 구체적 복구 힌트(예: 누락된 필수 인자명과 허용 값 목록)를 반환하면 에이전트의 자가 복구 성공률이 높아진다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 모호한 500 에러 대신 행동 가능한 오류 메시지를 돌려주는 것이 Poka-yoke 도구 설계의 핵심입니다.",
        source_locator="Building Effective Agents Appendix 2",
        prerequisite_topic_slug="context-engineering-constrained-decoding",
    ),
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=3,
        question_type="calculation",
        prompt_ko="1회 생성 정확도가 70%(0.7)인 에이전트에 정탐률 90%(0.9)인 독립 Verifier를 붙여 최대 3회 재시도할 때, 최소 1회 검증 통과할 확률의 하한 1 - (1 - 0.7*0.9)^3 을 계산하고 단순 1회 실행과 비교하세요.",
        correct_answer="약 94.9% (1 - 0.37^3 = 1 - 0.050653 = 0.9493)",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "단일 시도 검증 통과 확률 p = 0.7 * 0.9 = 0.63 계산", "keywords": ["0.63", "63%"], "weight": 25},
            {"id": "cp2", "concept": "3회 연속 미통과 확률 0.37^3 ≈ 0.0507 계산", "keywords": ["0.37", "0.05", "5%"], "weight": 30},
            {"id": "cp3", "concept": "최종 성공 확률 약 94.9% 도출 (70% 대비 +24.9%p 상승)", "keywords": ["94.9", "95%", "94.93"], "weight": 25},
            {"id": "cp4", "concept": "Verifier가 생성기와 독립(실행 테스트 또는 격리 컨텍스트)이어야 성립함 명시", "keywords": ["독립", "격리", "테스트", "편향"], "weight": 20},
        ],
        explanation_ko="단일 통과 확률 0.63, 실패 확률 0.37이므로 3회 시도 성공 확률 하한은 1 - 0.37^3 ≈ 94.93%로 70%에서 극적으로 상승합니다.",
        source_locator="Generator-Verifier Reliability Analysis",
        prerequisite_topic_slug="context-engineering-constrained-decoding",
    ),
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=3,
        question_type="oral",
        prompt_ko="[구술] MCP 도구가 100개 이상으로 늘어난 환경에서 Prefix Cache를 깨뜨리지 않으면서 도구 선택 정확도를 유지하는 2단계 동적 도구 검색 설계를 설명하세요.",
        correct_answer="자주 쓰는 핵심 도구 10개만 정적 프리픽스에 고정해 캐시를 유지하고, 나머지 확장 도구는 search_tools 메타 도구를 통해 필요 시 동적으로 스키마를 조회해 컨텍스트에 주입한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "100개 전체 스키마 투입 시 토큰 낭비·도구 혼동(Confusion) 문제", "keywords": ["혼동", "토큰", "낭비", "선택"], "weight": 25},
            {"id": "cp2", "concept": "핵심 Core 도구만 정적 프리픽스 고정(KV 캐시 보존)", "keywords": ["핵심", "고정", "정적", "캐시"], "weight": 30},
            {"id": "cp3", "concept": "확장 도구는 동적 검색(Tool Retrieval)으로 Top-K 지연 로딩", "keywords": ["동적", "검색", "retrieval", "지연"], "weight": 30},
            {"id": "cp4", "concept": "결정론적 스키마 정렬로 캐시 키 안정성 유지", "keywords": ["정렬", "안정", "프리픽스"], "weight": 15},
        ],
        explanation_ko="정적 Core 도구 + 동적 Tool Retrieval 메타 도구 조합이 Prefix Cache 적중률과 대규모 도구 선택 정밀도를 모두 달성합니다.",
        source_locator="ToolLLM & Prefix Cache Best Practices",
        prerequisite_topic_slug="context-engineering-constrained-decoding",
    ),
    QuestionSeed(
        topic_slug="workflows-agents-mcp-codeact",
        level=4,
        question_type="essay",
        prompt_ko="서브에이전트 위임 시 발생하는 '전달 왜곡(Telephone Game)' 현상의 원인과 해결책, 그리고 CodeAct 에이전트에서 호스트 보안을 지키기 위한 샌드박스 경계 설계를 논하세요.",
        correct_answer="자유 요약만 주고받으면 정확한 파일 경로·수치가 유실되므로 구조화 JSON 스키마를 강제해야 하며, CodeAct는 네트워크·비밀 파일이 차단된 격리 컨테이너/MicroVM에서 최소 권한으로 실행해야 한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "Telephone Game: 요약 과정의 식별자·수치·원문 근거 유실", "keywords": ["유실", "요약", "식별자", "왜곡"], "weight": 25},
            {"id": "cp2", "concept": "구조화 JSON 산출물 및 원문 참조(파일 경로/라인) 강제", "keywords": ["구조화", "json", "스키마", "경로"], "weight": 25},
            {"id": "cp3", "concept": "CodeAct 호스트 exec()의 Indirect Injection 탈취 위험", "keywords": ["인젝션", "탈취", "위험", "호스트"], "weight": 25},
            {"id": "cp4", "concept": "네트워크·파일 격리 샌드박스 및 실행 타임아웃/자원 제한", "keywords": ["샌드박스", "격리", "네트워크", "권한"], "weight": 25},
        ],
        explanation_ko="서브에이전트 간 계약은 구조화 스키마로 고정하고, CodeAct는 반드시 비신뢰 코드 실행 격리 샌드박스 위에서 돌려야 합니다.",
        source_locator="Multi-Agent Research System & CodeAct Security",
        prerequisite_topic_slug="indirect-prompt-injection-guardrails",
        commute_compatible=False,
    ),
]
