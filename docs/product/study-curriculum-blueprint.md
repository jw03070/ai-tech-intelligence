# Study 마스터 커리큘럼 및 콘텐츠 내실화 블루프린트

> **관련 문서**: [concept-v0.2.md](./concept-v0.2.md) 3장 · [ADR-0004](../adr/0004-mastery-state-machine-and-governance.md)
> **목적**: `Study` 영역이 피상적인 블로그 요약이나 키워드 사전으로 전락하지 않도록, **LLM 중심 5대 도메인·21개 모듈의 상세 학습 범위, 선수 지식 DAG 간선, 문서 발행 5대 하드 게이트, 초기 24개 정예 시드(Wave 1/2)의 구체적 집필·구현 명세**를 정의한다.

---

## 1. 커리큘럼 설계 철학

1. **LLM-Centric Full-Stack Alignment**: 기초 수학(`Foundations`)부터 시스템(`Systems`)·반도체(`Hardware`)까지 모든 단원은 *"이 개념이 현대 LLM의 학습·추론·응용 병목과 어떻게 직결되는가?"*에 답해야 한다. LLM과 무관한 범용 교과서 나열은 배제한다.
2. **Mechanism over Buzzwords**: 프레임워크 고수준 래퍼 호출법 대신, 그 아래에서 돌아가는 수식, 텐서 차원(`shape`), 메모리 레이아웃, 상태 기계, 실패 모드(Failure Modes)를 다룬다.
3. **Trade-offs & Anti-patterns Mandatory**: 모든 기술은 만능이 아니다. 경쟁 기법 대비 손익분기점(Break-even Point)과 **"절대 도입하면 안 되는 조건(When NOT to Use)"**을 함께 가르친다.
4. **Core ↔ Systems ↔ Applications 환류**: `LLM Core`의 알고리즘(`MLA`, `GRPO`, `LoRA`), `AI Systems`의 런타임(`PagedAttention`, `Prefix Cache`, `XGrammar`), `LLM Applications`의 엔지니어링(`Hybrid/GraphRAG`, `Text-to-SQL/Cypher`, `MCP/CodeAct`, `Evals`)을 단절시키지 않고 양방향 선수·환류 그래프로 연결한다.

---

## 2. 문서 내실화 5대 하드 게이트 (Substance Standard)

`Lv.3` 이상의 모든 Study 문서(`DocumentVersion`)는 DB 저장 및 `Class B` 승인 요청 전 아래 5개 검증 항목을 모두 충족해야 한다.

| 게이트 ID | 항목 | 필수 충족 조건 | 미충족 예시 (반려 대상) |
|---|---|---|---|
| **G1** | **정량적 병목 동기 (`Quantitative Why`)** | 기존 방식이 실패하거나 병목이 되는 조건을 구체적 수치(GB, TFLOPS, GB/s, 토큰 수, 확률 변화 등)로 계산해 제시 | "기존 MHA는 메모리를 많이 써서 느리다" 수준의 정성적 서술만 있는 경우 |
| **G2** | **정밀 메커니즘 (`Math / Shape / Formal Spec`)** | • Core/Systems/HW: 모든 수식 변수의 텐서 차원(예: $Q \in \mathbb{R}^{B \times H \times S \times d_h}$)과 시간·공간 복잡도 명시<br>• Applications: 입출력 JSON 스키마, 상태 전이 다이어그램, 단계별 실패 모드 명시 | 텐서 shape 없이 수식만 복사하거나, 실패 케이스 없이 해피 패스 그림만 그린 경우 |
| **G3** | **원리 코드 + 프로덕션 매핑 (`From-Scratch to Prod`)** | 외부 블랙박스 래퍼 없이 핵심 메커니즘을 구현한 50~120줄 Python/PyTorch 코드 **+** 실제 프로덕션 오픈소스(`vLLM`, `SGLang`, `Transformers`, `TRL`, `FastMCP` 등)의 해당 모듈·클래스·설정값 매핑 | `pipeline("text-generation")`이나 고수준 API 호출 몇 줄로 대체한 경우 |
| **G4** | **비교표 & 안티패턴 (`Trade-offs & Anti-patterns`)** | 최소 2개 이상의 대안 기법과 정량·정성 비교표를 제공하고, 도입 시 오히려 손해인 **Anti-pattern 최소 2가지** 명시 | 제안 기법의 장점만 나열하고 한계·오버헤드를 생략한 경우 |
| **G5** | **원전 근거 & 구술 대본 (`Evidence & Spoken Script`)** | 원전 논문(Anchor Paper)의 구체적 Section / Equation / Table 번호를 `Evidence`로 연결하고, 출퇴근 오디오용 구어체 요약(`spoken_script_ko`, 수식을 말로 풀어쓴 버전)을 함께 생성 | 출처 URL만 있고 원문 근거 위치가 없거나, 오디오 대본에 원시 LaTeX 기호가 그대로 남은 경우 |

### 난이도별(`Lv.1 ~ Lv.5`) 필수 포함 범위

- **Lv.1 (입문 · 직관)**: `G1`(쉬운 비유 + 핵심 수치 감각), 등장 배경, 출퇴근 청취용 5분 요약 대본, 개념 확인 O/X·객관식 퀴즈 3문항
- **Lv.2 (기초 · 구조)**: 핵심 구성 요소 분해, 시각 아키텍처 다이어그램(Mermaid), 입력→출력 데이터 흐름, 핵심 오개념 교정 FAQ, 객관식·단답 퀴즈 5문항
- **Lv.3 (중급 · 원리·구현)**: **`G1 ~ G5` 전 항목 필수**, 수식 유도 및 텐서 shape 추적 예제, From-scratch 최소 구현 + 프로덕션 매핑, 계산·추론·코드 빈칸 문제
- **Lv.4 (고급 · 병목·설계)**: **`G1 ~ G5` 전 항목 필수**, 하드웨어/트래픽/데이터 규모별 손익분기점 시뮬레이션, 실무 장애·실패 사례 디버깅, 아키텍처 선택 시나리오 서술·구술 평가
- **Lv.5 (연구 · 비판·확장)**: 원논문 실험 설정(베이스라인 공정성·하이퍼파라미터·데이터 오염 가능성) 비판적 분석, 상충 후속 연구 비교, 미해결 한계(Research Gap) 및 실험 재현 가이드

---

## 3. 5대 도메인 · 21개 모듈 상세 명세

### Domain 1. `Foundations for LLMs` (LLM 직결 기초 — 4개 모듈)

| 코드 | 모듈명 | 핵심 세부 토픽 | 연결되는 상위 LLM 핵심 기술 | 흔한 오개념 (평가 포인트) |
|---|---|---|---|---|
| `F1` | **선형대수·부분공간·행렬 분해** | SVD와 최적 Low-rank 근사(Eckart-Young 정리), 고유값·특이값과 스펙트럼 노름, 투영 행렬과 부분공간 간섭, 직교 행렬·하다마드(Hadamard) 변환의 에너지 분산 성질 | `MLA` KV 잠재 압축, `LoRA`/`DoRA`, `KnOTS`/`TIES` 모델 머징, `SpinQuant`/`QuaRot` 이상치 회전 제거 | "Rank가 낮으면 모든 종류의 태스크 학습 능력이 동일 비율로 줄어든다"는 오해 |
| `F2` | **확률·정보이론·분포 발산** | 엔트로피·Cross-Entropy·Perplexity와 토큰화 의존성(Bits-per-Byte 비교 필요성), **Forward KL vs Reverse KL 비대칭성**(Mode-covering vs Mode-seeking), JSD/Skew-KL, Bradley-Terry 쌍대 비교 확률 모델 | 토크나이저 간 공정 비교(`BPB`), `SFT` vs `RLHF`, `On-policy Distillation`, `RM`/`DPO`/Arena Elo | 서로 다른 어휘 크기(Vocab size)를 가진 두 모델의 Perplexity를 직접 비교하는 오류 |
| `F3` | **수치 정밀도·미분·최적화 동역학** | `FP32`/`TF32`/`BF16`/`FP16`/`FP8(E4M3, E5M2)`/`FP4` 가수·지수 비트 구조, **LogSumExp & Online Softmax**(최댓값 갱신 보정), 행렬 역전파 Jacobian, `AdamW` 모멘트·분리된 Weight Decay, Newton-Schulz 직교화 기반 `Muon` 옵티마이저 | `FlashAttention` 타일 누적, 혼합 정밀도 학습·양자화, 대규모 사전학습 옵티마이저 선택 | `FP16`과 `BF16`의 정밀도·동적 범위 차이를 혼동하거나 Online Softmax 재스케일링 항을 누락하는 오류 |
| `F4` | **시퀀스 계보 & LLM 강화학습 기초** | 자기회귀 분해 $P(x_{1:T}) = \prod_t P(x_t \mid x_{<t})$, RNN/Seq2Seq 병목, 토큰 수준 MDP 정식화, **Policy Gradient(`REINFORCE`)**, 분산 감소 Baseline, `GAE`, **Importance Sampling($\pi_\theta / \pi_{\text{old}}$)과 Clipping** | `PPO`, `GRPO`/`RLOO`/`DAPO` 추론 강화학습, Off-policy 롤아웃 재사용 한계 | LLM RL에서 할인율($\gamma$)·보상 희소성과 Importance Sampling 비율 폭발이 미치는 영향을 간과 |

---

### Domain 2. `LLM Core` (프론티어 언어모델 핵심 — 7개 모듈)

| 코드 | 모듈명 | 핵심 세부 토픽 | 대표 원전 / 기준 아키텍처 | 흔한 오개념 (평가 포인트) |
|---|---|---|---|---|
| `C1` | **토크나이저·임베딩·표현 학습** | • Byte-level BPE/Unigram, 정규식 Pre-tokenization(숫자 분할·공백 경계), 한국어/다국어 `Fertility`와 KV·속도 비용, Chat Template·특수 토큰(`<think>`, Tool 태그), Byte-Latent Transformer 기초<br>• 대조 학습(`InfoNCE`, In-batch & Hard Negatives), `Matryoshka(MRL)`, 디코더 양방향 변환 임베딩(`LLM2Vec`/최신 LLM Embedder), Bi-Encoder vs Cross-Encoder vs `ColBERT(MaxSim)` | Sennrich BPE, Tiktoken, `InfoNCE`, `MRL`, `ColBERTv2`, `LLM2Vec` | 생성용 디코더 LLM의 마지막 토큰 히든 벡터를 대조 학습 없이 그대로 코사인 유사도 검색에 쓰면 고품질 임베딩이 된다는 오해 |
| `C2` | **어텐션·장문 컨텍스트·모던 백본** | • `MHA → MQA → GQA → MLA`(Low-rank KV 잠재 압축 $c_t^{KV}$, Decoupled RoPE 키 분리, **추론 시 $W^{UK}, W^{UV}$ 행렬 흡수**)<br>• `RoPE` 복소 회전과 주파수 기저($\theta$), 장문 확장(`NTK`, `YaRN`, `LongRoPE`), Attention Sink, 선형/SSM 하이브리드(`Mamba-2 SSD`, `Gated DeltaNet` + Full Attention 혼합비), 학습형 블록 희소 어텐션(`NSA`, `MoBA`)<br>• `RMSNorm`, `QK-Norm`, `SwiGLU`, **프론티어 MoE**(`Fine-grained + Shared Experts`, **Auxiliary-Loss-Free 동적 바이어스 로드밸런싱**, Dropless 라우팅, Upcycling) | Transformer, `RoPE`, `YaRN`, `GQA`, DeepSeek-V2/V3(`MLA` & Loss-free MoE), `Mamba-2`, `NSA` | `MLA` 추론 시 잠재 벡터를 매번 전체 K, V 텐서로 복원해 HBM에 저장한다고 잘못 이해하는 것(실제로는 행렬 흡수로 압축 상태 유지) |
| `C3` | **디코딩·샘플링·생성 패러다임** | • `Temperature`, `Top-k`, `Top-p`, `Min-p`, 반복 패널티의 분포 절단·재정규화 특성, Beam Search vs 확률 샘플링 vs `MBR`<br>• **Speculative Decoding 확률적 무손실 증명**($\min(1, p(x)/q(x))$ 수락과 잔차 분포 재샘플링), **Multi-Token Prediction(`MTP`)** 헤드(학습 신호 강화 + 투기적 드래프팅), **Masked Diffusion LLM(`dLLM`)** 병렬 디노이징 생성 | Nucleus Sampling, Leviathan et al. Speculative Decoding, DeepSeek-V3 `MTP`, LLaDA/MDLM | Speculative Decoding이 작은 모델을 쓰기 때문에 출력 품질(확률 분포)이 근사적으로 나빠진다는 오해 |
| `C4` | **3단계 사전학습·데이터·스케일링 과학** | • **Base Pre-training → Long-Context 확장 → Mid-Training / Annealing**(LR 감쇠 구간 고순도 수학·코드·추론·합성 데이터 집중 투입) 3단계 공정<br>• 웹/문서 추출, Exact + `MinHash LSH` + 시맨틱 중복 제거, 교육 품질 분류기(`FineWeb-Edu`/`DCLM`), 도메인 혼합(`DoReMi`/`RegMix`), 합성 데이터와 Model Collapse 방지<br>• Chinchilla(`Compute-Optimal`) vs **Inference-Optimal Over-training** vs **Test-Time Compute Scaling**, $\mu\text{P}$ 무탐색 전이, `WSD` 학습률 스케줄 | Chinchilla, Llama-3, FineWeb-Edu, DCLM, MiniCPM(`WSD`), $\mu\text{P}$, Snell et al. Test-Time Scaling | Chinchilla 최적 토큰 수($\approx 20N$)가 서빙 트래픽이 많은 소형 오픈웨이트 모델에도 비용 최적이라고 믿는 오해 |
| `C5` | **사후학습·선호도 정렬·추론 강화학습 (`RLVR`)** | • `SFT` Assistant Loss Masking, 데이터 복잡도·다양성, Rejection Sampling FT(`RFT`), 망각 완화<br>• Bradley-Terry `RM`과 Reward Overoptimization, `PPO`(4-모델 메모리와 GAE) vs **`DPO`**(암묵적 보상 닫힌 해 유도) vs `SimPO`/`KTO`, **Off-policy DPO의 분포 이동·Likelihood Displacement와 Online/Iterative DPO**<br>• **`GRPO` 및 최신 개선(`Dr.GRPO`/`DAPO` — 길이 편향 제거, Clip-Higher, 동적 샘플링)**, 규칙/실행 검증 보상(`RLVR`) vs 신경망 `PRM` 보상 해킹, 긴 사고 사슬(자기 검증·백트래킹) 창발, **Thinking Budget 제어**, **Agentic RL**(멀티턴 검색·도구 호출 RL) | InstructGPT, `DPO`, DeepSeek-R1(`GRPO`/`RLVR`), `Dr.GRPO`, `DAPO`, Search-R1 | `DPO`에서 선호 응답($y_w$) 확률은 무조건 오르고 비선호($y_l$)만 내려간다고 믿는 오해(실제로는 둘 다 하락하며 마진만 커지는 현상 발생 가능) |
| `C6` | **적응(`PEFT`)·증류·모델 머징·양자화 알고리즘** | • `LoRA`(비대칭 초기화, $\alpha/r$, `rsLoRA`, `DoRA`), `QLoRA`(`NF4`), **LoRA vs Full FT 표현력 경계**(대규모 신규 지식 vs 포맷·추론 적응)<br>• White-box Logit KD vs **On-Policy Distillation(`GKD`/`MiniLLM` — Exposure Bias 제거)** vs **Reasoning Trace 증류**(`<think>` SFT + RL)<br>• `SLERP`, `Task Arithmetic`, `TIES`, `DARE`, `KnOTS`(SVD 정렬); 알고리즘 양자화(`GPTQ`, `AWQ`, `SmoothQuant`, **`SpinQuant`/`QuaRot` 하다마드 회전 이상치 제거**, `QAT`, 네이티브 `FP8`/`FP4`) | `LoRA`, `QLoRA`, "LoRA Learns Less and Forgets Less", `GKD`, `TIES`/`KnOTS`, `AWQ`, `SpinQuant` | 교사가 생성한 정적 데이터셋에 Cross-Entropy만 거는 Off-policy KD가 학생의 자기 생성 분포 오류(Exposure Bias)까지 해결해 준다는 오해 |
| `C7` | **멀티모달·엄밀한 평가·내부 해석** | • 동적 해상도 타일링 VLM(`SigLIP` + Adapter) vs **Early-Fusion Native Multimodal**(Any-to-Any 토큰) & 음성 코덱 토큰<br>• 벤치마크 오염 탐지(Decontamination), 실행 기반 코드·에이전트 평가, `LLM-as-a-Judge` 3대 편향(위치·길이·자기선호) 보정 및 Arena Elo 신뢰구간<br>• 환각 메커니즘 분해, Calibration, Instruction Hierarchy, `SAE`(Sparse Autoencoder)와 Activation Steering 기초 | LLaVA/Qwen-VL, Chameleon/Omni류, Chatbot Arena(Bradley-Terry), Anthropic `SAE` | 단일 프롬프트 `LLM-as-a-Judge` 점수 상승이 곧 실제 모델 품질 향상이라고 단정하는 평가 오류(장황함·순서 편향 미통제) |

---

### Domain 3. `LLM Applications` (실전 엔지니어링 & 에이전트 — 6개 모듈)

| 코드 | 모듈명 | 핵심 세부 토픽 | 핵심 엔지니어링 산출물 / 패턴 | 대표 안티패턴 (`When NOT to Use`) |
|---|---|---|---|---|
| `A1` | **컨텍스트 엔지니어링 & 제약 디코딩** | Attention 희석·Lost-in-the-Middle·**Context Rot** 분석, **Prefix-Cache 친화적 3단 프롬프트 레이아웃**(정적 프리픽스 / Append-only 대화 / 동적 말미 주입), `JSON Schema`/`CFG` 기반 FSM/PDA 토큰 마스킹(`XGrammar`/`Outlines`), `<think>` 추론 후 정형 JSON 분리 생성 | 캐시 적중률 `>85%` 프롬프트 템플릿, 무결성 `100%` 제약 디코딩 스키마 | 시스템 프롬프트 첫 줄에 매 요청 변하는 `현재 시각(초 단위)`이나 검색 청크를 넣어 전체 Prefix Cache를 매번 무효화하는 설계 |
| `A2` | **고밀도 그라운딩·하이브리드/에이전틱 RAG & GraphRAG** | Layout-aware VLM 문서(표·수식·다단 PDF) 파싱, Parent-Child 청킹 & **Contextual Retrieval**; `BM25/SPLADE + Dense(HNSW/DiskANN) + ColBERT` → `RRF` → Reranker; 멀티홉 분해 & **Iterative/Corrective Agentic Search**; **GraphRAG(`MS GraphRAG`/`LightRAG`/`HippoRAG`) 손익분기점**; 문장 인용(Attribution)·NLI 충실도 검증·답변 유보(Abstention) | 다단계 하이브리드 검색 + 재순위화 + 근거 검증 파이프라인 | 실시간으로 문서가 자주 바뀌고 단순 국소 사실 질의가 90%인 사내 FAQ에 무거운 전역 커뮤니티 `GraphRAG`를 도입해 인덱싱 비용만 10배 늘리는 것 |
| `A3` | **정형 데이터 추론 & Formal Query (`Text-to-SQL / Cypher`)** | 수백 테이블/노드 **Schema Linking**, 셀 값·Enum 인덱싱(LSH/BM25), **Semantic Layer / Metric Store 추상화**; 관계형 `SQL`(JOIN/Window/NULL) vs 그래프 `Cypher`(가변 경로 `[*1..k]`·방향성); **Execution-Guided Self-Correction**(AST 읽기 전용·비용 검증 → 실행 → 오류/빈 결과 교정 → **의미적 정합성 검증** & 모호성 역질문) | Semantic Layer 결합형 안전 쿼리 생성·실행·검증 루프 | 비즈니스 지표 정의(매출·이탈률 등) 없이 원시 정규화 테이블 수백 개 DDL을 그대로 프롬프트에 던지고 쓰기 권한 계정으로 쿼리를 실행하는 것 |
| `A4` | **워크플로 vs 에이전트·Tool Use·MCP·CodeAct** | 결정론적 **State-Graph Workflow vs 자율 에이전트** 선택 기준(최소 필요 자율성); Poka-yoke 도구 스키마·복구 유도 에러 응답·**동적 도구 검색(Tool Retrieval)**; **MCP 아키텍처**(Resources/Prompts/Tools, `stdio`/`streamable-http`, 최소 권한 격리); **CodeAct(코드 실행 에이전트)**·AST/Repo Map 탐색·격리 샌드박스·브라우저/GUI 에이전트 | 고신뢰 MCP 서버·도구 명세, 샌드박스 CodeAct 실행 루프 | 입출력 단계가 명확히 고정된 3단계 문서 처리 파이프라인에 개방형 자율 ReAct 에이전트를 써서 지연·비용·비결정성만 키우는 것 |
| `A5` | **장기 상태·4계층 메모리·멀티에이전트** | 식별자 유실 없는 **Context Compaction**·외부 계획 파일·체크포인팅(Durable Execution); **Working / Episodic / Semantic / Procedural 4계층 메모리**와 통합·감쇠·모순 해결; **서브에이전트 컨텍스트 격리(Context Isolation)**, **Generator–Verifier** 및 병렬 Map-Reduce, 다단계 오류 누적($p^k$)·토큰 증폭 계산 | 컨텍스트 압축기, 4계층 메모리 스키마, Generator-Verifier 검증 토폴로지 | 컨텍스트 격리나 병렬화 실익이 없는 단일 작업에 "기획자·개발자·팀장" 역할극 멀티에이전트 대화를 돌려 토큰만 5배 소모하는 것 |
| `A6` | **평가 중심 LLMOps·보안 가드레일·데이터 플라이휠** | 에러 분석 기반 Golden Dataset, 컴포넌트(`Recall@K`·도구 정확도) + 종단 간 궤적(Trajectory) 평가, 보정된 `LLM-as-a-Judge`; **Indirect Prompt Injection**·데이터 유출 차단·결정론적 쓰기 승인 게이트; 시맨틱 캐싱·**Model Routing/Cascading** 및 **운영 트레이스 → 자동 프롬프트 최적화(`DSPy`)·`SFT/DPO/GRPO/LoRA` 환류 플라이휠** | 자동 회귀 평가 스위트, 인젝션 방어 게이트, 트레이스→미세조정 데이터 파이프라인 | 자체 실패 케이스 분석셋 없이 공개 범용 벤치마크나 미보정 LLM Judge 점수만 보고 프롬프트·모델을 배포하는 것 |

---

### Domain 4. `AI Systems & LLM Software` (분산 학습 & 고성능 서빙 시스템 — 4개 모듈)

| 코드 | 모듈명 | 핵심 세부 토픽 |
|---|---|---|
| `S1` | **4D 분산 학습 병렬화** | `DP`/`DDP`, `ZeRO Stage 1·2·3` & `PyTorch FSDP`, `Tensor Parallelism(Megatron-LM 행/열 분할)`, `Pipeline Parallelism(1F1B, DualPipe류)`, `Context Parallelism(Ring Attention, DeepSpeed-Ulysses)`, `Expert Parallelism(All-to-All 통신 오버랩)` |
| `S2` | **커널·컴파일러 최적화** | PyTorch Dispatcher·Autograd 메모리 수명주기, `torch.compile(TorchDynamo/Inductor)`, GPU 커널 융합(Operator Fusion), `Triton` 블록 프로그래밍(Tiled GEMM, Fused Softmax/RMSNorm/Cross-Entropy) |
| `S3` | **어텐션·KV 메모리 시스템** | `FlashAttention-1/2/3`(SRAM 타일링, Online Softmax 재스케일링, Warp 특수화·비동기 파이프라이닝), `PagedAttention`(비연속 가상 블록 테이블로 외부·내부 단편화 제거), `RadixAttention / Prefix Caching`, KV Cache `FP8/INT4` 양자화 및 CPU/SSD 오프로딩 |
| `S4` | **모던 LLM 서빙 엔진 아키텍처** | `Continuous(Iteration-level) Batching`, `Chunked Prefill`(TTFT와 ITL/TPOT 간섭 제어), `Speculative Decoding` 시스템 오버헤드 손익분기점, **Prefill / Decode 분리 서빙(Disaggregated Serving)**, `Multi-LoRA(S-LoRA/Punica)` 동적 배칭, `vLLM` vs `SGLang` vs `TensorRT-LLM` 프로파일링 |

---

### Domain 5. `AI Hardware & Infrastructure` (가속기 & 메모리·네트워크 병목 — 4개 모듈)

| 코드 | 모듈명 | 핵심 세부 토픽 |
|---|---|---|
| `H1` | **AI 가속기 마이크로아키텍처** | GPU 계층(`GPC → SM → Warp Scheduler → CUDA Core / Tensor Core / Special Function Unit`), Hopper/Blackwell 세대 핵심 기능(`TMA` 비동기 텐서 복사, Transformer Engine), `TPU` Systolic Array 및 추론 특화 SRAM 중심 가속기 비교 |
| `H2` | **메모리 계층과 대역폭 벽** | `Register → Shared Memory/L1(SRAM) → L2 Cache → HBM3e/HBM4 → Host DRAM`의 용량·대역폭·지연시간 격차, Bank Conflict와 Coalesced Memory Access, 왜 LLM Decode는 철저히 **HBM 대역폭 병목(Memory-Bandwidth Bound)**인가 |
| `H3` | **수치 포맷 & Roofline 병목 모델** | 하드웨어 네이티브 연산 정밀도(`BF16`, `FP8`, `NVFP4/MXFP4`, `INT8`), 산술 강도(Arithmetic Intensity = `FLOPs / Bytes`) 계산, **배치 크기·컨텍스트 길이·GQA/MLA 적용 여부에 따른 Prefill/Decode Roofline 이동 정량 계산** |
| `H4` | **인터커넥트·패키징·인프라** | `PCIe Gen5/6` vs `NVLink / NVSwitch`(노드 내 `TP` 필수 조건) vs `InfiniBand / RoCEv2 RDMA`(노드 간 `EP` All-to-All 지연 병목), `CoWoS` 2.5D/3D 첨단 패키징과 레티클 한계, 대규모 AI 클러스터 전력·냉각·장애 복구 |

---

## 4. 핵심 선수 지식 그래프 간선 명세 (Initial `topic_relations` Seed)

초기 DB 시딩에 사용할 핵심 방향성 간선(`source → target`) 정의이다.

| 출발 모듈/토픽 (`source`) | 관계 유형 | 도착 모듈/토픽 (`target`) | 연결 의미 |
|---|---|---|---|
| `F1` (SVD & 부분공간) | `prerequisite` | `C2` (`MLA` KV 잠재 압축) | 저차원 잠재 투영 및 행렬 흡수의 선형대수 기반 |
| `F1` (SVD & 직교/하다마드 회전) | `prerequisite` | `C6` (`LoRA`, `KnOTS`, `SpinQuant`) | 어댑터 랭크 분해, 부분공간 머징, 활성화 이상치 분산의 수학 원리 |
| `F2` (Forward vs Reverse KL) | `prerequisite` | `C5` (`RLHF`/`DPO`) & `C6` (`On-Policy KD`) | SFT/Off-policy KD와 On-policy RL/GKD의 분포 특성 차이 |
| `F3` (Online Softmax & 부동소수점) | `prerequisite` | `S3` (`FlashAttention-2/3`) | 전체 행을 메모리에 올리지 않고 타일 단위로 정확한 Softmax를 계산하는 전제 |
| `F4` (Policy Gradient & Importance Sampling) | `prerequisite` | `C5` (`PPO` → `GRPO`/`DAPO`) | 클리핑 목적함수와 그룹 상대 어드밴티지의 유도 기반 |
| `H2/H3` (SRAM/HBM & Roofline) | `prerequisite` | `S3` (`KV Cache` · `Flash/PagedAttention`) | HBM I/O 최소화와 메모리 단편화 제거의 물리적 동기 |
| `C2` (`GQA` / `MLA`) | `bottleneck_solved_by` | `S4` (장문·대규모 배치 서빙) | 아키텍처 수준 KV 압축과 시스템 수준 Paged/Radix 캐싱의 결합 |
| `C3` (`Speculative Decoding` & `MTP`) | `evolves_to` | `S4` (`vLLM`/`SGLang` 투기적 서빙) | 이론적 무손실 수락 알고리즘의 실제 배치 서빙 오버헤드 분석 |
| `S3` (`RadixAttention / Prefix Cache`) | `prerequisite` | `A1` (Prefix-Cache 친화적 프롬프트 설계) | 서빙 엔진의 캐시 트리 구조를 알아야 깨지지 않는 프롬프트 계층 설계 가능 |
| `C1` (`InfoNCE` / `MRL` / `ColBERT`) | `prerequisite` | `A2` (다단계 Hybrid & Agentic RAG) | 임베딩·지연 상호작용·리랭커 표현 특성을 바탕으로 검색 파이프라인 설계 |
| `A2` (Hybrid/GraphRAG) + `A1` (제약 디코딩) | `prerequisite` | `A3` (`Execution-Guided Text-to-SQL/Cypher`) | 스키마/값 검색과 문법 제약 생성, 실행 검증 루프의 결합 |
| `A1` + `A3` | `prerequisite` | `A4` (`Workflow vs Agent` · `MCP` · `CodeAct`) | 신뢰할 수 있는 구조화 도구 호출과 코드 실행 에이전트 설계 |
| `A4` + `A5` (메모리·검증 토폴로지) | `prerequisite` | `A6` (`Trajectory Evals` & `Injection 방어`) | 장기 에이전트 궤적의 정량 평가 및 비신뢰 데이터 방어 |
| `A6` (운영 실패 트레이스 & Golden Set) | `flywheel_to` | `C5/C6` (`SFT` / `DPO` / `GRPO` / `LoRA` 증류) | 애플리케이션 운영 데이터를 다시 코어 모델 개선으로 환류 |

---

## 5. 초기 24개 정예 시드 로드맵 (Wave 1 → Wave 2)

### 5.1 Wave 1 — Phase 2 MVP 최우선 구축 (9개 정예 토픽)

대표 시범 토픽 3개(`★`)는 **Lv.1 ~ Lv.5 전 단계**를 완성하고, 나머지 6개는 실전 핵심인 **Lv.2 ~ Lv.4**를 우선 완비한다.

| # | 슬러그 (`topic_slug`) | 도메인/모듈 | 토픽명 | 목표 레벨 | 필수 구현·계산 포인트 (`G1~G4`) |
|---:|---|---|---|---|---|
| 1 | `attention-gqa-mla-rope` ★ | `C2` | **Attention 진화(MHA→GQA→MLA 행렬 흡수) & RoPE 장문 확장** | `Lv.1~5` | 컨텍스트 128K에서 MHA/GQA/MLA별 KV 바이트 수 정량 비교 + MLA 행렬 흡수 PyTorch 구현 + RoPE/YaRN 주파수 스케일링 |
| 2 | `alignment-dpo-grpo-rlvr` | `C5` | **선호도 정렬에서 추론 RL까지 (SFT → PPO/DPO → GRPO/DAPO & RLVR)** | `Lv.2~4` | DPO 닫힌 해 유도 및 Off-policy 한계 + Critic 없는 GRPO/Dr.GRPO 그룹 어드밴티지·길이 편향 보정 구현 |
| 3 | `peft-distillation-model-merging` | `C6` | **PEFT(LoRA/DoRA) 표현력 한계, On-Policy/Reasoning 증류 & 모델 머징(TIES/KnOTS)** | `Lv.2~4` | LoRA 랭크 부분공간 한계 분석 + Off-policy vs On-Policy(GKD) 비교 코드 + TIES/KnOTS 간섭 제거 머징 |
| 4 | `context-engineering-constrained-decoding` | `A1` | **Prefix-Cache 친화적 컨텍스트 아키텍처 & CFG/JSON 제약 디코딩** | `Lv.2~4` | 캐시 무효화 비용 계산 + FSM 기반 JSON 토큰 마스킹 최소 구현 + `<think>` 추론과 JSON 출력 분리 패턴 |
| 5 | `hybrid-agentic-rag-graphrag` ★ | `A2` | **다단계 Hybrid RAG(BM25+Dense+ColBERT+Reranker), Agentic Search & GraphRAG 손익분기점** | `Lv.1~5` | RRF + Cross-Encoder 재순위화 구현 + Iterative Search 상태 루프 + Vector RAG vs GraphRAG 토큰 비용·갱신 손익표 |
| 6 | `workflows-agents-mcp-codeact` | `A4/A5` | **Workflow vs Agent 설계 경계, MCP·CodeAct & Generator-Verifier 루프** | `Lv.2~4` | State-Graph vs 자율 에이전트 의사결정 트리 + 읽기/쓰기 분리 FastMCP 서버 예제 + Generator-Verifier 오류 감소 수식 |
| 7 | `gpu-memory-hierarchy-roofline` | `H1~H3` | **GPU SM/Tensor Core·SRAM/HBM 메모리 계층과 Prefill/Decode Roofline 분석** | `Lv.2~4` | 실제 GPU 스펙(예: H100/B200 급) 기준 산술 강도 계산 및 배치 크기별 Prefill vs Decode 병목 전환점 도출 |
| 8 | `kv-cache-flash-paged-attention` ★ | `S3` | **KV Cache 병목, FlashAttention 타일링 & PagedAttention/RadixAttention** | `Lv.1~5` | Online Softmax 타일링 Python 구현 + Paged 블록 테이블 및 Radix Prefix 트리 시뮬레이터 구현 |
| 9 | `modern-llm-serving-engines` | `S4` | **모던 LLM 서빙 엔진 해부 (Continuous Batching, P/D 분리, Speculative, Multi-LoRA)** | `Lv.2~4` | Chunked Prefill vs P/D 분리 TTFT·TPOT 트레이드오프 계산 + Speculative 수락률 손익분기점 모델링 |

### 5.2 Wave 2 — 연속 핵심 확장 (15개 정예 토픽)

10. `llm-math-foundations` (`F1~F4`): SVD, Forward/Reverse KL, Online Softmax, Policy Gradient & Importance Sampling 통합 기초
11. `tokenization-embeddings-rerankers` (`C1`): 토크나이저 정규식·Fertility 함정과 InfoNCE·MRL·ColBERT 표현 학습
12. `sparse-moe-hybrid-ssm` (`C2`): Fine-grained/Shared MoE, Auxiliary-Loss-Free 라우팅 및 Mamba-2/DeltaNet 하이브리드 백본
13. `decoding-sampling-mtp-dllm` (`C3`): 샘플링 분포 제어, Speculative 무손실 증명, Multi-Token Prediction(`MTP`) & Diffusion LLM
14. `pretraining-midtraining-scaling` (`C4`): 3단계 사전학습(Mid-training Annealing), 데이터 정제·중복 제거·품질 분류기 및 추론 최적 스케일링
15. `quantization-algorithms-fp8-spinquant` (`C6/H3`): `GPTQ`, `AWQ`, `SmoothQuant`, `SpinQuant`/`QuaRot` 하다마드 회전 및 네이티브 `FP8`/`FP4`
16. `multimodal-rigorous-eval-interpretability` (`C7`): Early-Fusion 멀티모달, 벤치마크 오염 탐지, Judge 편향 보정 & `SAE` 기초
17. `layout-vlm-parsing-contextual-chunking` (`A2`): 다단 PDF·표·수식 VLM 문서 파싱과 계층적 Contextual Chunking
18. `execution-guided-text-to-sql-cypher` (`A3`): 대규모 Schema Linking, Semantic Layer 및 Execution-Guided SQL/Cypher 자기교정 루프
19. `context-compaction-agent-memory` (`A5`): 무손실 Context Compaction, Durable Execution 및 4계층 에이전트 메모리 갱신
20. `subagent-isolation-multiagent-economics` (`A5`): 서브에이전트 컨텍스트 격리와 멀티에이전트 토큰 증폭·오류 전파 정량 분석
21. `llm-app-trajectory-evals` (`A6`): 에러 분석 기반 Golden Set 구축 및 컴포넌트·종단 간 Trajectory 자동 평가
22. `indirect-prompt-injection-guardrails` (`A6`): 비신뢰 외부 데이터 간접 프롬프트 인젝션 방어와 결정론적 쓰기 승인 게이트
23. `model-routing-data-flywheel` (`A6/C5`): Model Routing/Cascading 비용 최적화 및 운영 트레이스 → `DSPy`/SFT/DPO 환류 플라이휠
24. `distributed-training-4d-parallelism` (`S1/H4`): `ZeRO/FSDP`, `TP`, `PP`, `CP`, `EP` 4D 병렬화 메모리·통신량 계산과 NVLink/RDMA 병목
