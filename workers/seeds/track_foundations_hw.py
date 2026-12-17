"""Foundations (F2~F4) & AI Hardware (H1, H2, H4) High-Density Curriculum Seeds.

6 New Topics (12 Study Docs: Lv.1 + Lv.3, 24 Questions) expanding `Foundations` (1->4) and `AI_Hardware` (1->4).
"""

from __future__ import annotations

from apps.api.services.study_service import EvidenceSeed, QuestionSeed, StudyDocSeed


def _lv1(
    slug: str,
    title: str,
    one_liner: str,
    analogy_title: str,
    analogy_body: str,
    mermaid: str,
    three_points: tuple[str, str, str],
    compare_rows: list[tuple[str, str, str]],
    easy_words: list[tuple[str, str]],
    spoken_ko: str,
    source_locator: str,
    source_url: str,
) -> StudyDocSeed:
    bullets = "\n".join(f"- {p}" for p in three_points)
    table_lines = [
        "| 비교 항목 | 예전 / 단순 방식 | 핵심 원리 / 현대 방식 |",
        "|---|---|---|",
    ] + [f"| {a} | {b} | {c} |" for a, b, c in compare_rows]
    words_md = "\n".join(f"- **{term}**: {desc}" for term, desc in easy_words)

    body = f"""## 🎯 한 줄 핵심
> **{one_liner}**

## 💡 일상 비유로 1분 이해: {analogy_title}
{analogy_body}

## 🖼️ 그림으로 한눈에 보기
```mermaid
{mermaid.strip()}
```

## ⚡ 핵심 3줄 요약
{bullets}

## 🆚 한눈에 비교하기
{chr(10).join(table_lines)}

## 📖 이 단원에서 꼭 알 쉬운 단어
{words_md}
"""
    return StudyDocSeed(
        topic_slug=slug,
        level=1,
        title=title,
        body_markdown=body.strip(),
        spoken_script_ko=spoken_ko.strip(),
        evidences=[
            EvidenceSeed(
                claim_text=one_liner,
                source_url=source_url,
                source_locator=source_locator,
            )
        ],
    )


def _lv3(
    slug: str,
    title: str,
    body_markdown: str,
    spoken_script_ko: str,
    evidences: list[EvidenceSeed],
) -> StudyDocSeed:
    return StudyDocSeed(
        topic_slug=slug,
        level=3,
        title=title,
        body_markdown=body_markdown.strip(),
        spoken_script_ko=spoken_script_ko.strip(),
        evidences=evidences,
    )


def _q(
    slug: str,
    qtype: str,
    level: int,
    prompt_ko: str,
    correct_answer: str,
    rubric: list[str],
    explanation_ko: str,
    options: list[str] | None = None,
) -> QuestionSeed:
    checkpoints = [
        {
            "criterion": r,
            "weight": round(1.0 / max(1, len(rubric)), 2),
            "keywords": [w for w in r.split() if len(w) >= 2][:4],
        }
        for r in rubric
    ]
    return QuestionSeed(
        topic_slug=slug,
        level=level,
        question_type=qtype,
        prompt_ko=prompt_ko,
        correct_answer=correct_answer,
        explanation_ko=explanation_ko,
        options=options or [],
        rubric_checkpoints=checkpoints,
        commute_compatible=(qtype in ("mcq", "ox", "short_answer")),
    )


DOCS: list[StudyDocSeed] = [
    # =========================================================================
    # F2. Probability & Information Theory: Entropy, Forward/Reverse KL, Bradley-Terry
    # =========================================================================
    _lv1(
        slug="probability-entropy-kl-bradley-terry",
        title="F2. 확률·정보이론: 엔트로피 · Forward vs Reverse KL · Bradley-Terry",
        one_liner="KL 방향 하나만 바뀌어도 AI는 '두루뭉술 평균 답안(Forward KL)'과 '확실한 최고 답안 집중(Reverse KL)'으로 완전히 다르게 학습합니다.",
        analogy_title="두 개의 맛집(한식·일식) 사이에서 식당 자리 잡기",
        analogy_body=(
            "정답 분포에 봉우리가 2개(예: '간결한 코드'와 '상세한 설명') 있다고 상상해 보세요. "
            "**Forward KL(SFT·일반 증류)**은 두 봉우리를 모두 덮으려다 정작 사람이 안 가는 **중간 빈 땅**에 높은 확률을 주어 어중간한 답을 내기 쉽습니다(Mode-Covering). "
            "반면 **Reverse KL(RLHF·GRPO)**은 모델이 실수로 빈 땅에 확률을 주면 페널티가 무한대로 치솟아, **확실한 1개 봉우리**에 정밀하게 집중합니다(Mode-Seeking). "
            "한편 **Bradley-Terry 모델**은 'A 답변이 B 답변보다 낫다'는 사람의 승패 투표만으로 각 답변의 숨은 실력 점수(보상)를 역산하는 체스 Elo 공식과 같습니다."
        ),
        mermaid="""
flowchart TD
    P["정답 분포 P (봉우리 2개: A 스타일 & B 스타일)"] --> F["Forward KL: D_KL(P || Q)<br/>두 봉우리 다 덮기 (평균화 · SFT)"]
    P --> R["Reverse KL: D_KL(Q || P)<br/>1개 봉우리 집중 (날카로움 · RLHF/GRPO)"]
    F --> FR["장점: 다양성 유지 / 단점: 빈 구간(환각) 확률 ↑"]
    R --> RR["장점: 고품질·안전 집중 / 단점: 다양성 축소(Mode Collapse)"]
""",
        three_points=(
            "엔트로피(Entropy)는 AI가 다음 단어를 고를 때 얼마나 헷갈려하는지(불확실성 비트 수)를 뜻합니다.",
            "KL Divergence는 대칭 거리가 아닙니다: Forward KL(P||Q)은 넓게 덮기(SFT), Reverse KL(Q||P)은 한 곳에 집중(RLHF)합니다.",
            "Bradley-Terry 모델은 사람의 A vs B 비교 투표 데이터를 시그모이드 확률로 바꿔 보상 모델(RM)과 DPO의 출발점이 됩니다.",
        ),
        compare_rows=[
            ("목적 방향", "Forward KL: D_KL(P || Q)", "Reverse KL: D_KL(Q || P)"),
            ("분포 성향", "Mode-Covering (모든 정답 넓게 덮음)", "Mode-Seeking (가장 좋은 1개 봉우리 집중)"),
            ("대표 사용처", "사전학습, SFT, 정적 지식 증류", "RLHF(PPO), On-Policy 증류(MiniLLM/GKD)"),
            ("위험 요소", "정답 사이 빈 영역에 확률 할당(애매한 답변)", "엔트로피 붕괴(항상 똑같은 말투만 반복)"),
        ],
        easy_words=[
            ("엔트로피 (Entropy)", "확률 분포의 불확실성 정도. 확률이 골고루 퍼져 있으면 높고, 한 정답에 99% 몰리면 0에 가깝습니다."),
            ("KL 발산 (KL Divergence)", "두 확률 분포 P와 Q가 얼마나 다른지 재는 비대칭 지표. 순서(P||Q vs Q||P)가 다르면 값이 다릅니다."),
            ("Bradley-Terry 모델", "A가 B를 이길 확률을 두 점수 차이의 시그모이드 σ(r_A - r_B)로 표현하는 순위·보상 모델."),
        ],
        spoken_ko=(
            "이번 시간에는 언어 모델 정렬과 증류의 성패를 가르는 확률과 정보이론 핵심 세 가지를 정리합니다. "
            "첫째, 엔트로피는 모델이 다음 단어를 고를 때 얼마나 헷갈리는지를 숫자로 나타낸 불확실성 지표입니다. "
            "둘째, 케이엘 발산은 두 분포의 거리가 아니라 방향성이 있는 비대칭 지표입니다. "
            "정답 분포를 기준 삼는 포워드 케이엘은 여러 정답을 모두 덮으려다 중간 빈 구간에도 확률을 나눠 주는 모드 커버링 성향을 보이고, "
            "모델 분포를 기준 삼는 리버스 케이엘은 확실한 하나의 정답 봉우리에 날카롭게 집중하는 모드 시킹 성향을 보입니다. "
            "셋째, 브래들리 테리 모델은 에이 답변과 비 답변 중 무엇이 더 좋은지 고른 사람의 쌍대 비교 투표만으로 "
            "체스 엘로 레이팅처럼 각 답변의 숨은 보상 점수를 추정해 내는 공식이며, 이는 알엘에이치에프와 디피오의 직접적인 토대가 됩니다."
        ),
        source_locator="Bradley & Terry (1952) Biometrika; Gu et al. (2024) MiniLLM Section 2",
        source_url="https://arxiv.org/abs/2306.08543",
    ),
    _lv3(
        slug="probability-entropy-kl-bradley-terry",
        title="F2. 확률·정보이론 심화: Forward/Reverse KL 비대칭성과 Bradley-Terry 유도 (Lv.3)",
        body_markdown="""## 1. 정량적 병목 동기 (Quantitative Why)
128,000개 어휘($|V|=128,256$)를 다루는 소형 학생 모델(7B)을 671B 대형 교사 모델로부터 증류(Distillation)할 때, 소형 모델은 표현 용량(Capacity) 한계로 교사의 다봉(Multi-modal) 분포 전체를 동시에 모사할 수 없다.
- **Forward KL**($D_{\\text{KL}}(P_{\\text{teacher}} \\| Q_{\\text{student}})$)로 학습하면 교사 확률 $P(y)>0$인 모든 토큰에 $Q(y)>0$를 강제하므로, 두 정답 봉우리 사이의 저품질 구간(교사 확률 $0.001$)에 학생 확률이 $15\\%$ 이상 흩어져 생성 시 환각·반복이 **18~30% 증가**한다.
- 반대로 **Reverse KL**($D_{\\text{KL}}(Q_{\\text{student}} \\| P_{\\text{teacher}})$)은 학생이 고확률로 뽑은 토큰이 교사에게 저확률일 때 $\\log(Q/P) \\to +\\infty$ 페널티를 부과하여, 7B 학생이 핵심 추론 경로에 확률을 집중하게 만든다.

## 2. 핵심 수식 및 텐서 Shape 명세 (Exact Mechanics)
배치 크기 $B$, 시퀀스 길이 $S$, 어휘 크기 $V$에 대해 교사 로짓 $Z_P \\in \\mathbb{R}^{B \\times S \\times V}$, 학생 로짓 $Z_Q \\in \\mathbb{R}^{B \\times S \\times V}$로부터 확률 분포 $P = \\text{softmax}(Z_P)$, $Q = \\text{softmax}(Z_Q) \\in [0,1]^{B \\times S \\times V}$를 얻는다.

$$H(P) = -\\sum_{v=1}^{V} P(v) \\log P(v), \\qquad H(P, Q) = -\\sum_{v=1}^{V} P(v) \\log Q(v) = H(P) + D_{\\text{KL}}(P \\| Q)$$

$$D_{\\text{KL}}(P \\| Q) = \\sum_{v=1}^{V} P(v) \\log \\frac{P(v)}{Q(v)} \\quad \\text{(Forward KL: Mode-Covering)}$$

$$D_{\\text{KL}}(Q \\| P) = \\sum_{v=1}^{V} Q(v) \\log \\frac{Q(v)}{P(v)} \\quad \\text{(Reverse KL: Mode-Seeking)}$$

인간 선호도 쌍 $(x, y_w \\succ y_l)$에 대한 **Bradley-Terry 선호도 모델**과 음의 로그우도 보상 모델 손실은 다음과 같다($r_\\phi(x, y) \\in \\mathbb{R}^{B}$):

$$P_{\\text{BT}}(y_w \\succ y_l \\mid x) = \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big) = \\frac{1}{1 + \\exp\\big(-(r_\\phi(x, y_w) - r_\\phi(x, y_l))\\big)}$$

$$\\mathcal{L}_{\\text{RM}}(\\phi) = -\\mathbb{E}_{(x, y_w, y_l)}\\big[\\log \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big)\\big]$$

- **시간/메모리 복잡도**: 어휘 차원 KL 계산은 $\\mathcal{O}(B \\cdot S \\cdot V)$ FLOPs, 로짓 텐서 저장 메모리 $B \\cdot S \\cdot V \\cdot 2\\text{B}$ (예: $B=4, S=4096, V=128\\text{K} \\Rightarrow 4.2\\text{GB}$).

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (Code-to-Production)
```python
import math
from typing import Sequence


def softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def entropy(p: Sequence[float], eps: float = 1e-12) -> float:
    return -sum(pi * math.log(max(pi, eps)) for pi in p if pi > 0.0)


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    \"\"\"Compute D_KL(P || Q). Swap arguments to get Reverse KL D_KL(Q || P).\"\"\"
    return sum(
        pi * math.log(max(pi, eps) / max(qi, eps))
        for pi, qi in zip(p, q)
        if pi > 0.0
    )


def fit_unimodal_approximation(
    target_p: Sequence[float],
    mode: str = "forward",
    steps: int = 200,
    lr: float = 0.2,
) -> tuple[list[float], float]:
    \"\"\"Fit a capacity-limited single-Gaussian-like distribution q over 5 discrete bins.\"\"\"
    # Parameterize a unimodal bell around center mu with fixed narrow width
    mu = 2.0  # start right between two modes at bins 0 and 4
    sigma = 0.75

    def make_q(center: float) -> list[float]:
        logits = [-0.5 * ((i - center) / sigma) ** 2 for i in range(len(target_p))]
        return softmax(logits)

    def loss_fn(center: float) -> float:
        q = make_q(center)
        return kl_divergence(target_p, q) if mode == "forward" else kl_divergence(q, target_p)

    # Finite-difference gradient descent on scalar center mu
    h = 1e-4
    for _ in range(steps):
        grad = (loss_fn(mu + h) - loss_fn(mu - h)) / (2.0 * h)
        mu -= lr * grad
    return make_q(mu), mu


def bradley_terry_step(
    scores: dict[str, float],
    winner: str,
    loser: str,
    lr: float = 0.1,
) -> float:
    \"\"\"One SGD update on Bradley-Terry pairwise preference loss.\"\"\"
    diff = scores[winner] - scores[loser]
    prob_w = 1.0 / (1.0 + math.exp(-diff))
    loss = -math.log(max(prob_w, 1e-12))
    grad = prob_w - 1.0  # dL/d(r_w) = -(1 - prob_w)
    scores[winner] -= lr * grad
    scores[loser] += lr * grad
    return loss


if __name__ == "__main__":
    # Bimodal target distribution: strong peaks at bin 0 and bin 4, empty valley at bin 2
    p_bimodal = [0.47, 0.03, 0.001, 0.029, 0.47]
    q_fwd, mu_fwd = fit_unimodal_approximation(p_bimodal, mode="forward")
    q_rev, mu_rev = fit_unimodal_approximation(p_bimodal, mode="reverse")
    print(f"Forward KL center={mu_fwd:.2f} (valley!), q_mid={q_fwd[2]:.3f}")
    print(f"Reverse KL center={mu_rev:.2f} (locked onto peak!), q_mid={q_rev[2]:.3f}")
    scores = {"model_A": 0.0, "model_B": 0.0}
    for _ in range(20):
        bradley_terry_step(scores, "model_A", "model_B")
    print("Bradley-Terry scores:", {k: round(v, 3) for k, v in scores.items()})
```
- **프로덕션 오픈소스 매핑**:
  - `torch.nn.functional.kl_div(log_q, p, reduction="batchmean")`: Forward KL (주의: PyTorch 첫 번째 인자가 `log Q`, 두 번째가 `P`!).
  - `trl.GKDTrainer(beta=0.5)`: Forward KL($\\beta=0$) · Reverse KL($\\beta=1$) · Generalized JSD($\\beta=0.5$) 선택.
  - `trl.RewardTrainer`: Bradley-Terry `-F.logsigmoid(r_chosen - r_rejected).mean()` 구현.

## 4. 비교 매트릭스 및 안티패턴 (`When NOT to Use`)
| 목적함수 | 수식 | 분포 행동 | 강점 | 대표 단점 |
|---|---|---|---|---|
| **Forward KL** | $D_{\\text{KL}}(P \\| Q)$ | Mode-Covering | 사전학습·다양성 유지, 안정적 닫힌 그래디언트 | 용량 부족 시 저확률 빈 공간에 확률 낭비 |
| **Reverse KL** | $D_{\\text{KL}}(Q \\| P)$ | Mode-Seeking | 생성 정밀도↑, 환각↓ (RLHF/On-policy KD) | 엔트로피 붕괴(Mode Collapse), 샘플링 분산 큼 |
| **Generalized JSD** | $\\beta D_{\\text{KL}}(P \\| M) + (1-\\beta) D_{\\text{KL}}(Q \\| M)$ | 절충형 | 유계(Bounded) 손실, GKD 안정성 | $\\beta$ 하이퍼파라미터 튜닝 필요 |
| **Bradley-Terry RM** | $-\\log\\sigma(r_w - r_l)$ | 쌍대 상대 순위 | 절대 점수 스케일 불필요, DPO 닫힌 해 유도 | 순환 선호(A>B>C>A)와 길이 편향에 취약 |

- **When NOT to Use**:
  - **순수 Reverse KL 단독 학습 금지**: 초기 정책이 정답 영역에 확률이 거의 없는 상태(Cold Start)에서 Reverse KL만 돌리면 엉뚱한 국소 봉우리에 고착된다 → 반드시 SFT(Forward KL) 워밍업 후 적용한다.
  - **Bradley-Terry를 객관적 정답 문제에 남용 금지**: 수학·코드처럼 실행 검증기(0/1)가 있는 도메인에 시끄러운 인간 선호 RM을 끼우면 Reward Hacking이 발생한다 → RLVR 직접 보상을 사용한다.

## 5. 원전 근거 (Anchor Evidence)
- **Bradley & Terry (1952)**, *Rank Analysis of Incomplete Block Designs*, Biometrika Section 2 — 쌍대 비교 확률 모델 원전.
- **Gu et al. (2024)**, *MiniLLM: Knowledge Distillation of Large Language Models* (ICLR 2024), Section 2.1 & Eq. (2)–(5) — LLM 증류에서 Forward vs Reverse KL 비대칭성 정량 검증.
- **Agarwal et al. (2024)**, *On-Policy Distillation of Language Models (GKD)* (ICLR 2024), Section 3 — Generalized JSD 및 On-policy 학생 롤아웃 결합.
""",
        spoken_script_ko=(
            "심화 단계에서는 포워드 케이엘과 리버스 케이엘의 수학적 비대칭성을 정량적으로 짚어봅니다. "
            "백이십팔 케이 어휘를 쓰는 대형 교사 분포를 소형 모델로 증류할 때, "
            "포워드 케이엘은 교사 확률 피가 영보다 큰 모든 곳에 학생 확률 큐를 강제하므로 두 봉우리 사이의 빈 골짜기에도 십오 퍼센트 이상 확률이 새어 환각이 늘어납니다. "
            "반면 리버스 케이엘은 학생이 선택한 토큰이 교사에게 희박할 때 로그 비율 페널티가 폭발해 하나의 확실한 봉우리에 집중하게 만듭니다. "
            "실전 파이토치에서는 에프 점 케이엘 디브 함수의 첫 번째 인자가 로그 큐라는 점에 유의해야 하며, "
            "초기 워밍업 없이 리버스 케이엘만 돌리면 국소 모드에 갇히므로 반드시 에스에프티 이후에 적용하는 것이 정석입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Forward KL exhibits mode-covering over-estimation in low-probability regions while Reverse KL focuses on high-probability modes during LLM distillation.",
                source_url="https://arxiv.org/abs/2306.08543",
                source_locator="MiniLLM (ICLR 2024), Section 2.1, Eq. (2)-(5)",
            ),
            EvidenceSeed(
                claim_text="Generalized JSD with on-policy student rollouts balances mode-seeking precision and stability.",
                source_url="https://arxiv.org/abs/2306.13649",
                source_locator="GKD (ICLR 2024), Section 3",
            ),
        ],
    ),
    # =========================================================================
    # F3. Numerical Precision (FP32/BF16/FP8/FP4) & Optimizers (AdamW vs Muon)
    # =========================================================================
    _lv1(
        slug="numerical-precision-optimizers-muon-adamw",
        title="F3. 수치 정밀도(BF16·FP8·FP4) & 옵티마이저 진화(AdamW vs Muon)",
        one_liner="AI 학습은 숫자 자릿수(BF16/FP8)를 줄여 속도를 2~4배 끌어올리고, AdamW가 잡아먹는 막대한 메모리를 Muon 같은 행렬 옵티마이저로 혁신합니다.",
        analogy_title="초정밀 저울(FP32) vs 넉넉한 눈금 저울(BF16)과 등산 가이드(AdamW·Muon)",
        analogy_body=(
            "소수점 숫자를 컴퓨터에 저장할 때는 **범위(지수 비트)**와 **세밀함(가수 비트)** 중 어디에 비트를 쓸지 골라야 합니다. "
            "예전 FP16은 세밀함에 욕심을 내다가 숫자가 조금만 커져도 오버플로(NaN)로 터졌지만, **BF16**은 범위를 FP32와 똑같이 넓혀두어 큰 AI 모델도 폭발 없이 안정적으로 학습합니다. "
            "한편 학습 중 GPU 메모리가 부족한 진짜 주범은 모델 가중치가 아니라 **AdamW 옵티마이저**입니다. 파라미터 1개당 가중치(2B)보다 8배 큰 16바이트를 기억해야 하거든요! "
            "최근 주목받는 **Muon** 옵티마이저는 각 숫자 하나하나를 따로 재는 대신, 행렬 전체 방향을 직교화(Newton-Schulz)해 절반의 메모리로 더 빠르게 수렴합니다."
        ),
        mermaid="""
flowchart TD
    W["70B 모델 학습 VRAM 계산"] --> P["가중치 BF16: 140 GB (2B/param)"]
    W --> G["그래디언트 BF16: 140 GB (2B/param)"]
    W --> O["AdamW 상태 FP32 (마스터+1차+2차 모멘트): 840 GB (12B/param)"]
    O --> T["합계: 1,120 GB (가중치만의 8배!)"]
    O --> M["Muon 행렬 직교화: 2차 모멘트 제거 → 상태 메모리 약 50% 절감"]
""",
        three_points=(
            "BF16은 FP32와 지수(8비트) 범위가 같아 Loss Scaling 없이도 70B+ 대형 LLM을 안정적으로 학습할 수 있습니다.",
            "70B 모델 가중치는 140GB지만, AdamW 혼합정밀 학습에는 마스터 가중치·모멘트까지 총 16바이트/파라미터(1.12TB)가 필요합니다.",
            "FP8(E4M3/E5M2)은 메모리·연산 속도를 2배 끌어올리며, Muon 옵티마이저는 행렬 직교화로 메모리와 학습 스텝을 동시에 단축합니다.",
        ),
        compare_rows=[
            ("FP16 (16-bit)", "지수 5비트 (최대 65,504 → 자주 NaN)", "Loss Scaling 필수, 구형 GPU용"),
            ("BF16 (16-bit)", "지수 8비트 (FP32와 동일 범위)", "Loss Scaling 불필요, 현대 LLM 학습 표준"),
            ("FP8 (E4M3/E5M2)", "순전파 E4M3(정밀) + 역전파 E5M2(범위)", "H100/B200 Tensor Core 2배 가속 (DeepSeek-V3)"),
            ("AdamW vs Muon", "AdamW: 파라미터당 1차+2차 모멘트 저장", "Muon: 2D 행렬 직교화(2차 모멘트 제거 · 수렴 가속)"),
        ],
        easy_words=[
            ("지수 (Exponent)", "숫자가 얼마나 크거나 작아질 수 있는지 결정하는 자릿수(범위). 딥러닝 안정성의 핵심입니다."),
            ("가수 (Mantissa)", "소수점 아래를 얼마나 촘촘하게 표현하는지(정밀도). 딥러닝은 정밀도보다 범위에 훨씬 민감합니다."),
            ("AdamW", "각 가중치마다 과거 기울기 평균(1차)과 제곱 평균(2차)을 저장해 보폭을 자동 조절하는 표준 옵티마이저."),
        ],
        spoken_ko=(
            "이번에는 모델 학습 속도와 메모리 한계를 결정하는 수치 정밀도와 옵티마이저를 살펴봅니다. "
            "칠십 비 모델의 가중치만 저장하면 백사십 기가바이트지만, 실제 아담더블유 혼합정밀 학습을 돌리면 "
            "에프피삼십이 마스터 가중치와 일차 이차 모멘트까지 합쳐 파라미터당 십육 바이트, 즉 일 점 일 이 테라바이트의 메모리가 필요합니다. "
            "수치 포맷에서는 비에프십육이 에프피십육보다 소수점 자릿수는 적지만 지수 비트를 여덟 개로 넓혀 폭발을 막았기 때문에 현대 표준이 되었고, "
            "최신 에프피팔 학습은 순전파에 이포엠삼, 역전파에 이파이브엠투를 나눠 써서 연산 속도를 두 배 끌어올립니다. "
            "또한 최근 각광받는 뮤온 옵티마이저는 이차 모멘트를 없애고 행렬 기울기를 직교화해 더 적은 메모리로 빠르게 수렴합니다."
        ),
        source_locator="Micikevicius et al. (2022) FP8 Formats for Deep Learning; Jordan et al. (2024) Muon",
        source_url="https://arxiv.org/abs/2209.05433",
    ),
    _lv3(
        slug="numerical-precision-optimizers-muon-adamw",
        title="F3. 수치 정밀도(BF16·FP8·FP4) & AdamW vs Muon 행렬 최적화 심화 (Lv.3)",
        body_markdown="""## 1. 정량적 병목 동기 (Quantitative Why)
$N = 70\\text{B}$ 파라미터 LLM을 표준 **BF16 혼합정밀 + AdamW**로 학습할 때 정적 메모리(활성화 제외)는 파라미터당 **16 bytes**를 소비한다:
- BF16 가중치 $2\\text{B}$ + BF16 그래디언트 $2\\text{B}$ + FP32 마스터 가중치 $4\\text{B}$ + FP32 1차 모멘트 $m$ ($4\\text{B}$) + FP32 2차 모멘트 $v$ ($4\\text{B}$) $= 16\\text{B/param} \\times 70\\times 10^9 = 1,120\\text{ GB}$ (H100 80GB **14장 이상**이 모델 상태만으로 소진).
- 연산 측면에서 NVIDIA H100의 피크 성능은 BF16 $989\\text{ TFLOPS}$ 대비 **FP8 $1,979\\text{ TFLOPS}$ (2.0x)**, B200에서는 **NVFP4 $9,000\\text{ TFLOPS}$**에 달하므로, 저정밀 포맷과 저메모리 2차/직교 옵티마이저가 대규모 학습 비용을 절반 이하로 좌우한다.

## 2. 핵심 수식 및 텐서 Shape 명세 (Exact Mechanics)
IEEE 부동소수점 $(s, e, m)$의 값은 $(-1)^s \\cdot 2^{e - \\text{bias}} \\cdot (1 + m \\cdot 2^{-M})$이다.
- **FP16 (1-5-10)**: 최대값 $65,504$, 최소 정규수 $6.1 \\times 10^{-5}$ → 그래디언트 언더플로/오버플로 빈발.
- **BF16 (1-8-7)**: 최대값 $3.39 \\times 10^{38}$ (FP32 동일 동적 범위).
- **FP8 E4M3 (1-4-3)**: 최대값 $448$ (순전파 활성화·가중치용) / **FP8 E5M2 (1-5-2)**: 최대값 $57,344$ (역전파 그래디언트용, 블록별 스케일 $s_b \\in \\mathbb{R}^{B_1 \\times B_2}$ 적용).

가중치 행렬 $W_t \\in \\mathbb{R}^{d_{\\text{out}} \\times d_{\\text{in}}}$와 그래디언트 $G_t \\in \\mathbb{R}^{d_{\\text{out}} \\times d_{\\text{in}}}$에 대한 **AdamW** vs **Muon (MomentUm Orthogonalized by Newton-Schulz)**:

$$m_t = \\beta_1 m_{t-1} + (1 - \\beta_1) G_t, \\quad v_t = \\beta_2 v_{t-1} + (1 - \\beta_2) G_t \\odot G_t, \\quad W_{t+1} = (1 - \\eta\\lambda) W_t - \\eta \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\epsilon}$$

$$B_t = \\mu B_{t-1} + G_t, \\quad O_t = \\text{NewtonSchulz}_5\\!\\left(\\frac{B_t}{\\|B_t\\|_F + \\epsilon}\\right) \\approx U V^\\top, \\quad W_{t+1} = (1 - \\eta\\lambda) W_t - \\eta \\sqrt{\\max\\!\\left(1, \\frac{d_{\\text{out}}}{d_{\\text{in}}}\\right)} O_t$$

- **Muon 직교화의 의미**: $B_t = U \\Sigma V^\\top$의 특이값 $\\Sigma$를 모두 $1$로 평탄화($UV^\\top$)해 소수 지배 방향만 커지는 현상을 막고 희소한 하위 특징 방향까지 균등 학습한다. Newton-Schulz 5회 반복은 BF16 행렬곱만으로 동작해 추가 오버헤드가 $< 2\\%$이며, 2차 모멘트 $v_t$가 불필요해 옵티마이저 상태 메모리가 **50% 감소**한다.

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (Code-to-Production)
```python
import math


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m, k, n = len(a), len(a[0]), len(b[0])
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)]
        for i in range(m)
    ]


def transpose(a: list[list[float]]) -> list[list[float]]:
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def frobenius_norm(a: list[list[float]]) -> float:
    return math.sqrt(sum(v * v for row in a for v in row))


def newton_schulz_orthogonalize(
    g: list[list[float]],
    steps: int = 5,
    a_coef: float = 3.4445,
    b_coef: float = -4.7750,
    c_coef: float = 2.0315,
) -> list[list[float]]:
    \"\"\"Approximate Polar Factor U V^T via quintic Newton-Schulz iteration (Muon core).\"\"\"
    rows, cols = len(g), len(g[0])
    transposed = rows > cols
    x = transpose(g) if transposed else [row[:] for row in g]
    norm = frobenius_norm(x) + 1e-7
    x = [[v / norm for v in row] for row in x]

    for _ in range(steps):
        xt = transpose(x)
        a_mat = matmul(x, xt)  # [r, r]
        a2_mat = matmul(a_mat, a_mat)
        # B = b * A + c * A^2
        r = len(a_mat)
        b_mat = [
            [b_coef * a_mat[i][j] + c_coef * a2_mat[i][j] for j in range(r)]
            for i in range(r)
        ]
        bx = matmul(b_mat, x)
        x = [
            [a_coef * x[i][j] + bx[i][j] for j in range(len(x[0]))]
            for i in range(len(x))
        ]
    return transpose(x) if transposed else x


def quantize_fp8_e4m3_block(values: list[float], max_fp8: float = 448.0) -> tuple[list[float], float]:
    \"\"\"Simulate block-wise FP8 E4M3 quantization with per-block absmax scale.\"\"\"
    amax = max((abs(v) for v in values), default=0.0)
    scale = (amax / max_fp8) if amax > 0.0 else 1.0
    # 3-bit mantissa => 8 discrete sub-steps per power-of-two bin
    dequant: list[float] = []
    for v in values:
        scaled = max(-max_fp8, min(max_fp8, v / scale))
        if abs(scaled) < 1e-6:
            dequant.append(0.0)
        else:
            exp = math.floor(math.log2(abs(scaled)))
            step = 2.0 ** (exp - 3)
            q = round(scaled / step) * step
            dequant.append(q * scale)
    return dequant, scale


if __name__ == "__main__":
    grad = [[12.0, 0.2, -0.1], [0.1, 0.05, 0.02]]
    ortho = newton_schulz_orthogonalize(grad, steps=5)
    gram = matmul(ortho, transpose(ortho))
    print("Orthogonalized Gram (approx I_2):", [[round(v, 3) for v in row] for row in gram])
    dq, sc = quantize_fp8_e4m3_block([12.0, -3.7, 0.15, 410.5])
    print(f"FP8 scale={sc:.4f}, dequant={[round(x, 2) for x in dq]}")
```
- **프로덕션 오픈소스 매핑**:
  - **PyTorch**: `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` / `TransformerEngine` (`te.fp8_autocast` E4M3/E5M2) / `DeepSpeed` ZeRO.
  - `DeepSeek-V3`: $1 \\times 128$ 타일 활성화 + $128 \\times 128$ 블록 가중치 세밀 FP8 스케일링 + FP32 마스터 누적.
  - `Moonlight / Kimi K2` & `modded-nanogpt`: 2D 히든 행렬은 `Muon`, 임베딩·LM Head·1D Norm은 `AdamW` 하이브리드 구성.

## 4. 비교 매트릭스 및 안티패턴 (`When NOT to Use`)
| 방식 | 메모리 (파라미터당) | 연산 가속 | 수렴 특성 | 주의점 |
|---|---:|---|---|---|
| **FP32 + AdamW** | 16 B | 1.0x (기준) | 가장 안정 | 대형 LLM 학습에 VRAM·속도 과다 |
| **BF16 + AdamW** | 16 B (마스터 포함) | ~2.0x | 표준 안정성 | 옵티마이저 상태가 VRAM의 75% 점유 |
| **FP8 블록 + AdamW** | 14~16 B | ~3.5x (H100+) | BF16과 거의 동등 | 텐서 전체 단일 스케일 시 Outlier로 붕괴 |
| **BF16/FP8 + Muon** | ~10~12 B | 스텝 1.3~2x 단축 | 2D 행렬 특이값 균등 학습 | 임베딩·LM Head·Norm 1D에는 사용 금지 |

- **When NOT to Use**:
  - **임베딩/LM Head/LayerNorm에 Muon 적용 금지**: 행렬 직교화는 밀집 2D 선형층에만 유효하며, 희소 원-핫 조회인 Embedding/Head에 쓰면 성능이 급락한다 → 해당 파라미터는 반드시 `AdamW`로 분리한다.
  - **텐서 전체 단일 스케일(Per-Tensor) FP8 학습 금지**: LLM 활성화 이상치 1개 때문에 나머지 99.9% 값이 0으로 언더플로된다 → DeepSeek-V3처럼 $1\\times 128$ 블록/채널 스케일링을 강제한다.

## 5. 원전 근거 (Anchor Evidence)
- **Micikevicius et al. (2022)**, *FP8 Formats for Deep Learning* (NVIDIA/ARM/Intel), Section 2–3 & Table 1 — E4M3/E5M2 비트 규격 및 동적 범위.
- **DeepSeek-AI (2024)**, *DeepSeek-V3 Technical Report*, Section 3.3 (FP8 Mixed Precision Framework) — $1\\times 128$ 타일링·FP32 누적 정밀도 분석.
- **Liu et al. (2025)**, *Muon is Scalable for LLM Training* (Moonshot AI), Section 2–3 — Muon Weight Decay·RMS 스케일링 조정 및 16B MoE 2x 연산 효율 검증.
""",
        spoken_script_ko=(
            "심화 단계에서는 칠십 비 모델 혼합정밀 학습의 정확한 메모리 공식과 뮤온 직교화 원리를 정리합니다. "
            "비에프십육 가중치 이 바이트, 그래디언트 이 바이트, 그리고 에프피삼십이 마스터 가중치와 아담더블유 일차 이차 모멘트 십이 바이트를 합치면 "
            "파라미터당 십육 바이트, 총 일 점 일 이 테라바이트가 필요합니다. "
            "에프피팔 학습에서는 이상치 때문에 텐서 전체 단일 스케일을 쓰면 나머지 값이 영으로 뭉개지므로 딥시크 브이삼처럼 백이십팔 크기 블록별 스케일링이 필수입니다. "
            "한편 뮤온 옵티마이저는 뉴턴 슐츠 오 회 반복으로 모멘텀 행렬의 특이값을 일로 평탄화해 "
            "이차 모멘트 메모리를 절반으로 줄이면서도 수렴 속도를 끌어올리지만, 임베딩과 정규화 층에는 반드시 아담더블유를 유지해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="FP8 training splits E4M3 (max 448) for forward activations/weights and E5M2 (max 57,344) for gradients.",
                source_url="https://arxiv.org/abs/2209.05433",
                source_locator="FP8 Formats for Deep Learning (2022), Section 2, Table 1",
            ),
            EvidenceSeed(
                claim_text="Fine-grained 1x128 tile-wise FP8 scaling with FP32 master accumulation matches BF16 training loss within <0.25%.",
                source_url="https://arxiv.org/abs/2412.19437",
                source_locator="DeepSeek-V3 Technical Report (2024), Section 3.3",
            ),
            EvidenceSeed(
                claim_text="Muon with RMS matching and weight decay achieves ~2x computational efficiency over AdamW on LLM pretraining.",
                source_url="https://arxiv.org/abs/2502.16982",
                source_locator="Muon is Scalable for LLM Training (2025), Section 2-3",
            ),
        ],
    ),
    # =========================================================================
    # F4. RL Foundations: Token MDP, REINFORCE, Baseline, GAE, Importance Sampling
    # =========================================================================
    _lv1(
        slug="rl-mdp-policy-gradient-gae-importance-sampling",
        title="F4. LLM 추론 RL 기초: MDP · REINFORCE · Baseline · Importance Sampling",
        one_liner="정답 여부(0/1)는 미분이 안 되지만, '잘 맞힌 답변의 확률 로그를 키우는' 정책 경사(REINFORCE)와 기준선(Baseline) 덕분에 AI가 스스로 추론을 배웁니다.",
        analogy_title="다트 던지기 연습과 '평균 대비 잘했나?(Advantage)' 채점",
        analogy_body=(
            "LLM이 한 단어씩 써 내려가는 것은 보드게임에서 한 수씩 두는 것(**MDP**)과 같습니다. "
            "수학 문제를 다 풀고 나서야 채점기가 '정답(1점) / 오답(0점)'을 알려 주는데, 이 채점기는 미분이 불가능합니다. "
            "그래서 **REINFORCE**는 아주 영리한 꼼수를 씁니다: 채점기를 미분하는 대신, **정답을 맞힌 풀이에 등장한 단어들의 확률(log π)만 통째로 높여 주는 것**입니다! "
            "여기에 **Baseline(평균 점수 빼기)**을 더하면, 80점이 평균인 쉬운 문제에서 75점 받은 풀이는 오히려 마이너스(Advantage < 0)로 깎아 학습 흔들림(분산)을 80% 이상 줄입니다. "
            "그리고 어제 모델이 만든 풀이를 오늘 모델 업데이트에 재활용할 때 너무 급격히 바뀌지 않게 막는 안전벨트가 **Importance Sampling + PPO Clip**이며, 이게 바로 GRPO의 직접 부모입니다."
        ),
        mermaid="""
flowchart TD
    S["현재까지의 문장 (상태 s_t)"] --> A["다음 토큰 선택 (행동 a_t ~ π_θ)"]
    A --> E["풀이 완성 → 검증기 채점 (보상 R = 0 또는 1)"]
    E --> B["기준선 빼기: Advantage A = R - Baseline"]
    B --> PG["정책 경사 업데이트: A > 0 이면 log π_θ ↑, A < 0 이면 ↓"]
    PG --> CLIP["안전벨트: 비율 r_t = π_new / π_old 를 [1-ε, 1+ε]로 클리핑"]
""",
        three_points=(
            "토큰 생성은 '지금까지 쓴 글(상태) → 다음 단어 선택(행동) → 문장 끝 채점(보상)'의 강화학습(MDP) 문제입니다.",
            "Baseline(평균 점수 빼기)은 수학적으로 기댓값 방향을 전혀 왜곡하지 않으면서 그래디언트 흔들림(분산)만 크게 줄여 줍니다.",
            "Importance Sampling 비율과 PPO Clipping은 한 번 생성한 풀이를 여러 번 재학습해도 모델이 망가지지 않게 막아 줍니다.",
        ),
        compare_rows=[
            ("순수 REINFORCE", "보상 R 그대로 곱함 (분산 극심)", "쉬운 문제·어려운 문제 구분 불가"),
            ("+ Baseline (Advantage)", "A = R - b(s) (평균 대비 우수성)", "비편향 유지 + 학습 분산 대폭 감소"),
            ("GAE (PPO)", "별도 Critic 신경망으로 각 토큰 가치 추정", "정밀하지만 대형 Critic 모델 VRAM 2배 부담"),
            ("그룹 Baseline (GRPO)", "같은 문제 G개 풀이 평균을 기준선으로 사용", "Critic 모델 제거 → VRAM 50% 절감"),
        ],
        easy_words=[
            ("MDP (마르코프 결정 과정)", "상태(지금 문장), 행동(다음 토큰), 보상(정답 점수)으로 구성된 순차 의사결정 틀."),
            ("어드밴티지 (Advantage)", "절대 점수가 아니라 '평균(기대치)보다 얼마나 더 잘했는가'를 뜻하는 상대 점수."),
            ("클리핑 (PPO Clip)", "새 정책 확률이 이전 정책보다 너무 갑자기 커지거나 작아지지 않게 ±20% 범위로 제한하는 안전장치."),
        ],
        spoken_ko=(
            "딥시크 알원 같은 추론 모델이 어떻게 스스로 수학을 깨우치는지 이해하려면 강화학습의 정책 경사 기초가 필수입니다. "
            "언어 모델이 토큰을 하나씩 뽑는 과정은 상태와 행동, 그리고 마지막 채점 보상으로 이루어진 엠디피입니다. "
            "정답 여부는 미분할 수 없지만, 레인포스 공식은 로그 확률의 미분에 보상 점수를 곱해 정답 풀이의 확률을 직접 밀어 올립니다. "
            "이때 절대 점수 대신 평균을 뺀 어드밴티지를 쓰면 기댓값은 그대로 유지하면서 학습 흔들림만 크게 줄어듭니다. "
            "마지막으로 피피오는 이전 정책과 새 정책의 확률 비율을 일정 범위로 자르는 임포턴스 샘플링 클리핑으로 안정성을 확보하며, "
            "지알피오는 여기서 무거운 크리틱 신경망 대신 같은 문제의 여러 풀이 평균을 기준선으로 대체해 메모리를 절반으로 줄였습니다."
        ),
        source_locator="Williams (1992) REINFORCE; Schulman et al. (2017) PPO Section 3",
        source_url="https://arxiv.org/abs/1707.06347",
    ),
    _lv3(
        slug="rl-mdp-policy-gradient-gae-importance-sampling",
        title="F4. 시퀀스 RL 심화: Log-Derivative, Baseline 비편향 증명, GAE & Importance Sampling (Lv.3)",
        body_markdown="""## 1. 정량적 병목 동기 (Quantitative Why)
길이 $T = 4,096$ 토큰짜리 사고 사슬(CoT)을 생성해 마지막 토큰에서만 0/1 희소 보상(Sparse Reward)을 받는 추론 RL에서:
- 순수 **REINFORCE**는 모든 $4,096$개 토큰에 동일한 스칼라 $R \\in \\{0, 1\\}$을 곱하므로, 그래디언트 분산이 시퀀스 길이 $T$에 비례($\\text{Var} \\propto T$)하여 배치 64 이하에서는 학습이 거의 발산한다.
- **PPO**는 이를 해결하려 동일 크기(예: 70B)의 **Critic(Value) 모델**을 추가해 토큰별 $V_\\psi(s_t)$와 GAE를 계산하지만, Actor(70B) + Critic(70B) + Reference(70B) + Reward(70B) = **280B(약 2.2TB+ VRAM)**의 막대한 메모리 병목을 만든다.
- **Baseline 비편향 정리**를 이해하면 Critic 없이도 그룹 평균 기준선(GRPO)으로 메모리를 **50% 이상 절감**하면서 왜 수학적으로 유효한지 증명할 수 있다.

## 2. 핵심 수식 및 텐서 Shape 명세 (Exact Mechanics)
배치 $B$, 응답 길이 $T$에 대해 로그 확률 행렬 $\\log \\pi_\\theta(a_t \\mid s_t) \\in \\mathbb{R}^{B \\times T}$, 토큰별 어드밴티지 $A_t \\in \\mathbb{R}^{B \\times T}$로 정의한다.

1. **Log-Derivative 트릭 (REINFORCE)** 및 **Baseline $b(s_t)$ 비편향성**:
$$\\nabla_\\theta J(\\theta) = \\mathbb{E}_{\\tau \\sim \\pi_\\theta}\\!\\left[\\sum_{t=1}^{T} \\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)\\,(R(\\tau) - b(s_t))\\right]$$
$$\\mathbb{E}_{a_t \\sim \\pi_\\theta}[\\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)\\, b(s_t)] = b(s_t) \\sum_{a_t} \\nabla_\\theta \\pi_\\theta(a_t \\mid s_t) = b(s_t) \\nabla_\\theta (1) = 0$$

2. **Generalized Advantage Estimation (GAE, $\\lambda \\in [0,1]$)**:
$$\\delta_t = r_t + \\gamma V(s_{t+1}) - V(s_t), \\qquad \\hat{A}_t^{\\text{GAE}(\\gamma,\\lambda)} = \\sum_{l=0}^{T-t-1} (\\gamma \\lambda)^l \\delta_{t+l}$$

3. **Importance Sampling & PPO Clipped Surrogate** (행동 정책 $\\pi_{\\text{old}}$의 롤아웃을 다회 재사용):
$$\\rho_t(\\theta) = \\frac{\\pi_\\theta(a_t \\mid s_t)}{\\pi_{\\text{old}}(a_t \\mid s_t)} = \\exp\\big(\\log \\pi_\\theta(a_t \\mid s_t) - \\log \\pi_{\\text{old}}(a_t \\mid s_t)\\big) \\in \\mathbb{R}^{B \\times T}$$
$$L^{\\text{CLIP}}(\\theta) = \\mathbb{E}\\!\\left[\\min\\Big(\\rho_t(\\theta) \\hat{A}_t,\\; \\text{clip}\\big(\\rho_t(\\theta), 1 - \\epsilon_{\\text{low}}, 1 + \\epsilon_{\\text{high}}\\big) \\hat{A}_t\\Big)\\right]$$

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (Code-to-Production)
```python
import math
from typing import Sequence


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float = 1.0,
    lam: float = 0.95,
) -> list[float]:
    \"\"\"Backward-pass Generalized Advantage Estimation over token horizon T.\"\"\"
    t_len = len(rewards)
    advantages = [0.0] * t_len
    gae = 0.0
    for t in reversed(range(t_len)):
        next_val = values[t + 1] if t + 1 < t_len else 0.0
        delta = rewards[t] + gamma * next_val - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    return advantages


def group_relative_advantages(group_rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    \"\"\"Critic-free group baseline (GRPO style): zero-mean, unit-std over G rollouts.\"\"\"
    mean_r = sum(group_rewards) / len(group_rewards)
    var_r = sum((r - mean_r) ** 2 for r in group_rewards) / len(group_rewards)
    std_r = math.sqrt(var_r) + eps
    return [(r - mean_r) / std_r for r in group_rewards]


def ppo_clipped_surrogate(
    new_logprobs: Sequence[float],
    old_logprobs: Sequence[float],
    advantages: Sequence[float],
    eps_low: float = 0.2,
    eps_high: float = 0.28,  # DAPO Clip-Higher allows low-prob exploration tokens to rise
) -> tuple[float, float]:
    \"\"\"Compute PPO/DAPO clipped objective and fraction of clipped tokens.\"\"\"
    total = 0.0
    clipped_count = 0
    for lp_new, lp_old, adv in zip(new_logprobs, old_logprobs, advantages):
        ratio = math.exp(max(-20.0, min(20.0, lp_new - lp_old)))
        unclipped = ratio * adv
        clipped_ratio = max(1.0 - eps_low, min(1.0 + eps_high, ratio))
        clipped = clipped_ratio * adv
        if clipped < unclipped:
            clipped_count += 1
        total += min(unclipped, clipped)
    n = max(1, len(advantages))
    return total / n, clipped_count / n


if __name__ == "__main__":
    # 4-token trajectory with sparse terminal reward=1.0
    adv_gae = compute_gae(rewards=[0.0, 0.0, 0.0, 1.0], values=[0.2, 0.4, 0.7, 0.85])
    print("Token GAE:", [round(a, 3) for a in adv_gae])

    # Group of 4 CoT rollouts for the same math problem (2 right, 2 wrong)
    adv_grp = group_relative_advantages([1.0, 0.0, 1.0, 0.0])
    print("Group Advantages:", [round(a, 3) for a in adv_grp])

    obj, clip_frac = ppo_clipped_surrogate(
        new_logprobs=[-0.5, -1.2, -0.3, -2.0],
        old_logprobs=[-0.6, -1.0, -0.8, -1.9],
        advantages=adv_gae,
    )
    print(f"PPO Surrogate={obj:.4f}, clip_fraction={clip_frac:.2%}")
```
- **프로덕션 오픈소스 매핑**:
  - `veRL (ByteDance)` / `OpenRLHF` / `trl.GRPOTrainer`: `compute_gae_advantage_return` 및 `compute_grpo_outcome_advantage`.
  - **DAPO Clip-Higher** (`eps_low=0.2, eps_high=0.28`): 희귀 탐색 토큰의 확률 상승이 일찍 클리핑되어 엔트로피가 붕괴하는 현상을 완화.

## 4. 비교 매트릭스 및 안티패턴 (`When NOT to Use`)
| 알고리즘 | 기준선(Baseline) | 추가 모델 메모리 | 편향 / 분산 | 적합 도메인 |
|---|---|---|---|---|
| **REINFORCE** | 없음 ($b=0$) | 0 GB | 비편향 / 매우 고분산 | 단순 토이 검증만 |
| **RLOO (Leave-One-Out)** | 나머지 $G-1$개 평균 | 0 GB | 비편향 / 중분산 | 경량 RLVR 실험 |
| **PPO + GAE** | 학습된 Critic $V_\\psi(s_t)$ | Actor와 동일 (2x) | 저편향 / 저분산 | 밀집 토큰 보상, 장기 멀티턴 에이전트 |
| **GRPO / DAPO** | 동일 프롬프트 $G$개 그룹 정규화 | 0 GB (Critic 제거) | 저분산 (Outcome 기반) | 수학·코드·검증 가능 추론(RLVR) |

- **When NOT to Use**:
  - **액션($a_t$)에 의존하는 Baseline 사용 금지**: $b(s_t, a_t)$처럼 현재 행동에 의존하는 항을 빼면 $\\sum_{a_t} \\nabla \\pi(a_t) b(s_t, a_t) \\neq 0$이 되어 그래디언트가 편향(Biased)된다.
  - **모두 정답(1) 또는 모두 오답(0)인 그룹을 그대로 학습 금지**: 표준편차가 0이 되어 그래디언트가 0으로 소실되며 배치 연산만 낭비된다 → DAPO의 Dynamic Sampling으로 분산 > 0인 프롬프트만 배치에 채운다.

## 5. 원전 근거 (Anchor Evidence)
- **Williams (1992)**, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning — REINFORCE 및 Baseline 비편향성 원전.
- **Schulman et al. (2016)**, *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (ICLR 2016), Eq. (16) — GAE 유도.
- **Schulman et al. (2017)**, *Proximal Policy Optimization Algorithms*, Section 3 & Eq. (7) — Importance Sampling 및 Clipped Surrogate.
""",
        spoken_script_ko=(
            "심화 단계에서는 시퀀스 강화학습의 핵심 수식 세 가지를 짚습니다. "
            "첫째, 기준선 비편향 증명입니다. 상태에만 의존하는 기준선 비를 어드밴티지에서 빼면, "
            "확률의 합이 일이고 일의 미분은 영이라는 성질 덕분에 기댓값 방향은 전혀 변하지 않으면서 분산만 줄어듭니다. "
            "둘째, 지에이이는 각 토큰의 시간차 오차 델타를 감마 람다로 역방향 가중 합산해 크레딧을 배분하지만 대형 크리틱 모델이 추가로 필요합니다. "
            "셋째, 피피오 클립은 새 정책과 이전 정책의 확률 비율을 일정 구간에 가두어 안정성을 지키며, "
            "다포에서는 상한을 영 점 이팔로 높이는 클립 하이어로 추론 모델의 엔트로피 붕괴를 막습니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="PPO clipped surrogate objective constrains policy ratio within [1-eps, 1+eps] for stable multi-epoch updates.",
                source_url="https://arxiv.org/abs/1707.06347",
                source_locator="PPO (2017), Section 3, Eq. (7)",
            ),
            EvidenceSeed(
                claim_text="Generalized Advantage Estimation trades off bias and variance via exponentially weighted TD residuals.",
                source_url="https://arxiv.org/abs/1506.02438",
                source_locator="GAE (ICLR 2016), Section 3, Eq. (16)",
            ),
        ],
    ),
    # =========================================================================
    # H1. AI Accelerators: GPU SIMT/Tensor Core vs TPU Systolic Array vs LPU
    # =========================================================================
    _lv1(
        slug="ai-accelerators-gpu-tpu-systolic-lpu",
        title="H1. AI 가속기 비교: GPU Tensor Core vs TPU Systolic Array vs 추론칩(LPU)",
        one_liner="GPU는 '만능 병렬 요리사 팀', TPU는 '초대형 컨베이어 벨트(Systolic Array)', LPU는 '창고 없이 주방 안에 재료 다 둔 초고속 칩'입니다.",
        analogy_title="레스토랑 주방 3가지 설계 철학",
        analogy_body=(
            "AI 연산의 90% 이상은 거대한 숫자 표끼리 곱하는 **행렬 곱셈(GEMM)**입니다. "
            "1) **NVIDIA GPU**는 수백 개의 작은 주방(SM)과 명령 스케줄러가 있어 복잡한 조건문·최신 연구 코드(CUDA/Triton)를 자유자재로 돌리는 **만능 칩**입니다. "
            "2) **Google TPU**는 복잡한 지휘관을 과감히 덜어내고 128×128 또는 256×256 격자(**Systolic Array**)에서 숫자가 옆 칸으로 리듬감 있게 흘러가며 곱해지게 만들어, 초대형 행렬 곱셈의 전력 효율이 압도적입니다. "
            "3) **Groq LPU·Cerebras 같은 SRAM 특화 추론칩**은 느린 외부 창고(HBM)를 아예 없애고 초고속 온칩 SRAM만 써서 초당 수백~수천 토큰을 뿜어내지만, 칩당 메모리 용량이 작아 큰 모델을 올리려면 칩을 수백 장 엮어야 하는 단점이 있습니다."
        ),
        mermaid="""
flowchart TD
    G["AI 행렬 연산 (GEMM) 가속기 3대 계열"] --> GPU["NVIDIA GPU (H100 / B200)<br/>SIMT + Tensor Core + HBM3e"]
    G --> TPU["Google TPU (v5p / Trillium / Ironwood)<br/>대형 Systolic Array(MXU) + XLA 컴파일"]
    G --> LPU["온칩 SRAM 추론칩 (Groq LPU 등)<br/>HBM 없음 · 80TB/s SRAM · 결정론적 스케줄"]
    GPU --> GP["강점: CUDA 생태계 · 동적 연구 유연성"]
    TPU --> TP["강점: 초대형 GEMM 전력/달러당 효율"]
    LPU --> LP["강점: 소배치 초저지연(500+ tok/s) / 약점: 칩당 용량↓"]
""",
        three_points=(
            "GPU(Tensor Core)는 강력한 CUDA 소프트웨어 생태계와 동적 워크로드(MoE·조건 분기) 대응력이 최고 강점입니다.",
            "TPU의 Systolic Array(MXU)는 데이터를 옆 PE로 직접 넘겨 재사용하므로 레지스터·제어 회로 낭비가 적어 전력 효율이 뛰어납니다.",
            "SRAM 전용 LPU는 단일 사용자 생성 속도(TPOT)가 압도적이지만, 70B 모델 하나에 수백 MB급 칩이 수백 장 필요해 총비용(TCO) 균형을 따져야 합니다.",
        ),
        compare_rows=[
            ("핵심 연산 구조", "GPU: 다수 SM + 4x4/16x16 Tensor Core", "TPU: 128×128~256×256 Systolic Array"),
            ("메모리 전략", "GPU/TPU: 대용량 HBM3e (80~192GB/칩)", "LPU: 외부 HBM 제거, 초고속 온칩 SRAM(230MB/칩)"),
            ("최적 워크로드", "범용 학습·서빙·신규 커널 연구", "TPU: 초대형 정적 학습 / LPU: 실시간 음성·초저지연 추론"),
            ("프로그래밍 생태계", "CUDA / Triton / PyTorch (최강)", "XLA / JAX / Pallas (정적 그래프 컴파일 강제)"),
        ],
        easy_words=[
            ("Systolic Array (시스톨릭 어레이)", "심장 박동처럼 매 클럭마다 숫자가 옆 연산기(PE)로 리듬감 있게 전달되며 곱해지는 격자형 행렬 엔진."),
            ("SIMT", "단일 명령어로 32개 스레드(Warp)를 동시에 실행하는 GPU 특유의 병렬 실행 방식."),
            ("LPU (Language Processing Unit)", "외부 HBM 대신 칩 내부 초고속 SRAM만 사용해 LLM 토큰 생성 지연을 극단적으로 줄인 전용 칩."),
        ],
        spoken_ko=(
            "에이아이 반도체 가속기는 크게 세 가지 설계 철학으로 나뉩니다. "
            "엔비디아 지피유는 수많은 에스엠과 텐서 코어에 강력한 쿠다 생태계가 결합되어 어떤 최신 논문 코드든 유연하게 돌릴 수 있는 만능 선수입니다. "
            "구글 티피유는 복잡한 제어 회로를 과감히 줄이고 심장 박동처럼 데이터가 격자 칸을 타고 흘러가는 초대형 시스톨릭 어레이를 채택해, "
            "거대한 행렬 곱셈에서 와트당 효율을 극대화했습니다. "
            "마지막으로 그록 엘피유 같은 온칩 에스램 전용 칩은 외부 에이치비엠 병목을 아예 없애 초당 수백 토큰의 초저지연 생성을 달성하지만, "
            "칩 하나에 들어가는 메모리가 수백 메가바이트에 불과해 칠십 비 모델을 올리려면 수백 장의 칩을 엮어야 하는 용량과 비용의 트레이드오프가 있습니다."
        ),
        source_locator="Jouppi et al. (2017/2023) TPU Architecture (ISCA); NVIDIA Blackwell Architecture Whitepaper",
        source_url="https://arxiv.org/abs/1704.04760",
    ),
    _lv3(
        slug="ai-accelerators-gpu-tpu-systolic-lpu",
        title="H1. AI 가속기 아키텍처 심화: SIMT Tensor Core vs Systolic Array(MXU) vs SRAM LPU (Lv.3)",
        body_markdown="""## 1. 정량적 병목 동기 (Quantitative Why)
일반 CPU/스칼라 코어에서 16비트 곱셈-누적(MAC) 1회를 수행하려면 명령어 페치·디코드·레지스터 읽기 비용이 연산 자체 에너지의 **10~20배**를 차지한다(Horowitz 2014: 45nm 기준 FP16 MAC $\\approx 1.1\\text{ pJ}$ vs 32B SRAM 읽기 $\\approx 5\\text{ pJ}$, DRAM 읽기 $\\approx 640\\text{ pJ}$).
- **NVIDIA H100 (Hopper)**: 132 SM × 4 Tensor Core(4세대, WGMMA $64\\times N \\times 16$) + **TMA(Tensor Memory Accelerator)**로 BF16 $989\\text{ TFLOPS}$, HBM3 $3.35\\text{ TB/s}$.
- **Google TPU v5p / v6e (Trillium)**: $128\\times 128$ 또는 **$256\\times 256$ Systolic Array(MXU)**에서 가중치를 PE에 고정(Weight-Stationary)하면, 1회 메모리 읽기로 입력 데이터 1개가 $256$개 연산기를 통과하며 **256배 데이터 재사용**을 달성한다.
- **SRAM 전용 칩 (예: Groq LPU)**: 칩당 SRAM $230\\text{ MB}$ × 대역폭 $80\\text{ TB/s}$ → 단일 칩 대역폭은 H100의 **24배**이지만, 70B FP8($70\\text{ GB}$) 모델을 적재하려면 최소 $\\lceil 70,000 / 230 \\rceil \\approx 305\\text{ 칩}$(실제 KV 캐시 포함 ~500+ 칩)이 필요해 자본비용(CapEx)과 랙 전력 경계가 결정적이다.

## 2. 핵심 수식 및 텐서 Shape 명세 (Exact Mechanics)
행렬 곱셈 $C = A B$ ($A \\in \\mathbb{R}^{M \\times K}$, $B \\in \\mathbb{R}^{K \\times N}$, $C \\in \\mathbb{R}^{M \\times N}$)을 크기 $S \\times S$ Weight-Stationary Systolic Array에서 실행할 때:
- 가중치 타일 $B_{\\text{tile}} \\in \\mathbb{R}^{S \\times S}$ 사전 적재 후, 활성화 행 $A[m, k]$는 좌→우로, 부분합 $P[m, n]$은 상→하로 매 클럭 1칸씩 이동한다.
- 첫 결과 출력까지 파이프라인 채움(Fill) 지연은 $2S - 1$ 사이클이며, $M$개 행을 연속 스트리밍할 때 실효 이용률(Array Utilization)은 다음과 같다:

$$\\text{Utilization}_{\\text{MXU}}(M, S) = \\frac{M}{M + 2S - 1}$$

- **정량 시사점**: $S = 256$ TPU v6e에서 배치 $M = 1$이면 이용률이 $1 / 512 \\approx 0.2\\%$로 바닥을 치지만, $M = 2,048$이면 $2048 / 2559 \\approx 80.0\\%$까지 치솟는다. 이것이 TPU가 대형 정적 배치 학습·프리필에서 압도적이면서도 초소배치·동적 가변 길이에서 패딩 손실을 겪는 물리적 이유다.

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (Code-to-Production)
```python
from typing import Sequence


def simulate_weight_stationary_systolic_array(
    a_mat: Sequence[Sequence[float]],
    b_mat: Sequence[Sequence[float]],
) -> tuple[list[list[float]], dict[str, float]]:
    \"\"\"Cycle-accurate simulation of an SxS Weight-Stationary Systolic Array (TPU MXU).

    A has shape [M, K], B has shape [K, N]. For an SxS array here K=N=S.
    Inputs A[m, k] enter row k at cycle (m + k); partial sums flow downward from row 0 to K-1.
    \"\"\"
    m_rows = len(a_mat)
    k_dim = len(a_mat[0])
    n_cols = len(b_mat[0])
    assert len(b_mat) == k_dim

    # Output C[m, n] collected at the bottom of column n at cycle (m + k_dim + n)
    c_out = [[0.0 for _ in range(n_cols)] for _ in range(m_rows)]
    # Pipeline registers holding partial sum exiting PE(k, n) at current cycle
    psum_down = [[0.0 for _ in range(n_cols)] for _ in range(k_dim)]
    a_right = [[0.0 for _ in range(n_cols)] for _ in range(k_dim)]

    total_cycles = m_rows + k_dim + n_cols - 1
    active_pe_cycles = 0
    total_pe_cycles = total_cycles * k_dim * n_cols

    for cycle in range(total_cycles):
        next_psum = [[0.0 for _ in range(n_cols)] for _ in range(k_dim)]
        next_a = [[0.0 for _ in range(n_cols)] for _ in range(k_dim)]

        for k in range(k_dim):
            for n in range(n_cols):
                # Activation enters from left edge (n==0) skewed by k cycles
                if n == 0:
                    m_idx = cycle - k
                    a_in = a_mat[m_idx][k] if 0 <= m_idx < m_rows else 0.0
                    valid = 0 <= m_idx < m_rows
                else:
                    a_in = a_right[k][n - 1]
                    m_idx = cycle - k - n
                    valid = 0 <= m_idx < m_rows

                p_in = 0.0 if k == 0 else psum_down[k - 1][n]
                p_out = p_in + a_in * b_mat[k][n]
                if valid:
                    active_pe_cycles += 1

                next_a[k][n] = a_in
                next_psum[k][n] = p_out

                # Capture completed dot product exiting bottom row k == k_dim - 1
                if k == k_dim - 1:
                    out_m = cycle - (k_dim - 1) - n
                    if 0 <= out_m < m_rows:
                        c_out[out_m][n] = p_out

        psum_down = next_psum
        a_right = next_a

    stats = {
        "total_cycles": float(total_cycles),
        "pe_utilization_pct": round(100.0 * active_pe_cycles / max(1, total_pe_cycles), 2),
        "weight_reuse_factor": float(m_rows),
    }
    return c_out, stats


if __name__ == "__main__":
    # 4x4 Systolic Array processing M=6 token batch
    a = [[float(i + j + 1) for j in range(4)] for i in range(6)]
    b = [[1.0 if i == j else 0.5 for j in range(4)] for i in range(4)]
    c, st = simulate_weight_stationary_systolic_array(a, b)
    print("Systolic Output Row 0:", c[0])
    print("Cycle Stats:", st)
```
- **프로덕션 오픈소스 매핑**:
  - **NVIDIA GPU**: `CUTLASS` / `Triton` (`tl.dot` → `mma.sync` / Hopper `wgmma.mma_async` + TMA 비동기 복사).
  - **Google TPU**: `JAX + XLA` / `Pallas` (`pl.pallas_call`, MXU $128\\times 128$ / $256\\times 256$ 패딩 정렬 필수).
  - **vLLM / SGLang**: `Torch` CUDA 그래프 캡처로 CPU 커널 런치 오버헤드 제거, TPU 백엔드(`vllm-tpu`)는 정적 Shape 버킷팅 적용.

## 4. 비교 매트릭스 및 안티패턴 (`When NOT to Use`)
| 가속기 계열 | 대표 칩 | 핵심 강점 | 구조적 약점 | 최적 활용처 |
|---|---|---|---|---|
| **GPU (SIMT+TC)** | H100 / B200 / MI325X | 범용 CUDA·Triton, 동적 제어·MoE·신규 커널 | 제어 회로 면적·전력 오버헤드 | R&D, 혼합 워크로드, 고배치 프로덕션 서빙 |
| **TPU (Systolic)** | TPU v5p / v6e (Trillium) | 초대형 GEMM 와트당/달러당 효율, ICI 3D 토러스 | 정적 Shape 컴파일(XLA), 소배치 MXU 패딩 손실 | 대규모 LLM 사전학습, 대배치 오프라인 추론 |
| **SRAM 추론 칩** | Groq LPU / Cerebras | 80TB/s+ 온칩 SRAM, 초저지연(500~1000 tok/s) | 칩당 용량 수백 MB → 대형 모델에 수백 칩 필요 | 실시간 음성 AI, 에이전트 초저지연 스트리밍 |

- **When NOT to Use**:
  - **매 요청마다 길이가 제각각인 동적 모델을 XLA/TPU에 버킷팅 없이 투입 금지**: 매 신규 Shape마다 수십 초의 XLA 재컴파일(Recompilation)이 발생해 처리량이 붕괴한다 → 반드시 2의 거듭제곱 시퀀스 버킷으로 패딩한다.
  - **대배치 오프라인 요약(Throughput 중심)에 SRAM LPU 도입 금지**: 대배치에서는 GPU/TPU가 이미 Compute-bound로 포화되어 달러당 토큰 비용이 훨씬 저렴하다.

## 5. 원전 근거 (Anchor Evidence)
- **Jouppi et al. (2017)**, *In-Datacenter Performance Analysis of a Tensor Processing Unit* (ISCA 2017), Section 2–4 — Systolic Array MXU 구조와 Roofline 비교.
- **Jouppi et al. (2023)**, *TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning* (ISCA 2023), Section 2 — 광스위치(OCS) 기반 초대규모 클러스터.
- **Abts et al. (2020)**, *Think Fast: A Tensor Streaming Processor (TSP) for Accelerating Deep Learning Workloads* (ISCA 2020) — 결정론적 온칩 SRAM 추론 아키텍처.
""",
        spoken_script_ko=(
            "심화 단계에서는 시스톨릭 어레이의 파이프라인 이용률 공식을 짚어봅니다. "
            "이백오십육 곱하기 이백오십육 크기의 티피유 엠엑스유는 가중치를 격자에 고정해 메모리 재사용률을 이백오십육 배까지 끌어올리지만, "
            "배치 크기 엠이 일이면 이용률이 영 점 이 퍼센트로 추락하고 이천사십팔 이상이어야 팔십 퍼센트를 넘깁니다. "
            "따라서 티피유는 정적 버킷팅이 필수이며, 반대로 에스램 전용 추론 칩은 칩당 대역폭이 팔십 테라바이트 퍼 세컨드에 달해 실시간 음성 에이전트처럼 초저지연이 핵심일 때 빛을 발하지만 "
            "대배치 오프라인 처리에서는 지피유와 티피유가 달러당 비용 면에서 훨씬 유리합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Weight-stationary systolic MXU minimizes control/register overhead and achieves high energy efficiency on large GEMMs.",
                source_url="https://arxiv.org/abs/1704.04760",
                source_locator="Jouppi et al. (ISCA 2017), Section 2-4",
            ),
            EvidenceSeed(
                claim_text="Deterministic on-chip SRAM Tensor Streaming Processor eliminates HBM latency spikes for low-batch inference.",
                source_url="https://doi.org/10.1109/ISCA45697.2020.00022",
                source_locator="Abts et al. (ISCA 2020), Section 3",
            ),
        ],
    ),
    # =========================================================================
    # H2. Memory Hierarchy & Advanced Packaging: SRAM, HBM3e/HBM4 & CoWoS
    # =========================================================================
    _lv1(
        slug="hbm3e-hbm4-sram-cache-packaging",
        title="H2. AI 메모리 계층 & 패키징: SRAM · HBM3e/HBM4 · CoWoS 병목",
        one_liner="AI 칩 속도의 진짜 발목은 연산기가 아니라 '메모리 벽(Memory Wall)'이며, HBM 수직 적층(TSV)과 CoWoS 초미세 다리가 이를 뚫는 핵심 기술입니다.",
        analogy_title="초고속 주방(SRAM) vs 아파트처럼 수직으로 쌓은 식자재 창고(HBM)와 1,024차선 다리(CoWoS)",
        analogy_body=(
            "최신 GPU의 연산 속도는 4년마다 10배 넘게 빨라졌지만, 메모리에서 데이터를 퍼 오는 속도는 2배밖에 빨라지지 않았습니다. 이것이 **Memory Wall(메모리 벽)**입니다. "
            "일반 PC 램(DDR/GDDR)은 도로가 좁아(32~384차선) GPU가 98% 시간 동안 재료가 오길 멍하니 기다립니다. "
            "그래서 **HBM3e/HBM4**는 메모리 칩을 아파트처럼 8~16층 수직으로 쌓고 엘리베이터 구멍(**TSV**)을 뚫어, "
            "GPU 바로 옆의 초정밀 실리콘 다리(**CoWoS 인터포저**) 위에 붙여 **1,024~2,048차선 고속도로**를 깔아 버린 것입니다! "
            "그래도 칩 내부 도마(**SRAM**, ~20TB/s)보다는 여전히 3~5배 느리기 때문에, FlashAttention처럼 SRAM 안에서 계산을 끝내는 소프트웨어가 필수입니다."
        ),
        mermaid="""
flowchart TD
    R["레지스터 (Register)<br/>용량 수십 MB · 속도 ~100+ TB/s"] --> S["온칩 SRAM (Shared Mem)<br/>용량 ~50 MB · 속도 ~20–33 TB/s"]
    S --> L2["L2 캐시<br/>용량 50–128 MB · 속도 ~12 TB/s"]
    L2 --> HBM["HBM3e / HBM4 (CoWoS + TSV 적층)<br/>용량 80–288 GB · 속도 3.3–8.0+ TB/s"]
    HBM --> HOST["호스트 CPU DRAM (PCIe/NVLink-C2C)<br/>용량 512GB–2TB · 속도 0.06–0.9 TB/s"]
""",
        three_points=(
            "GPU 내부 SRAM은 HBM보다 5~8배 빠르지만 용량이 50MB 내외라, 큰 모델 가중치와 KV 캐시는 전부 HBM에 보관됩니다.",
            "HBM3e(1024-bit) → HBM4(2048-bit)는 칩을 수직 적층(TSV)하고 GPU와 CoWoS 실리콘 인터포저로 붙여 초당 8TB+ 대역폭을 얻습니다.",
            "AI 칩 공급 부족과 고가의 핵심 원인은 GPU 실리콘 자체가 아니라 TSMC CoWoS 첨단 패키징 생산량과 HBM 적층 수율입니다.",
        ),
        compare_rows=[
            ("GDDR6X (일반 GPU)", "384-bit 버스 · ~1.0 TB/s", "저렴하지만 대형 LLM 서빙엔 대역폭 부족"),
            ("HBM3e (H200/B200)", "스택당 1024-bit · 칩당 최대 8 TB/s", "8~12단 TSV 수직 적층 + CoWoS 필수"),
            ("HBM4 (Rubin 등)", "스택당 2048-bit (도로 폭 2배!)", "베이스 다이 로직 통합 · 대역폭 2배 도약"),
            ("On-chip SRAM", "용량 ~50MB · 속도 20~33 TB/s", "FlashAttention 타일링의 핵심 무대"),
        ],
        easy_words=[
            ("TSV (실리콘 관통 전극)", "수직으로 쌓은 D램 층 사이를 수천 개의 미세 구리 기둥으로 뚫어 전기 신호를 최단 거리로 연결하는 기술."),
            ("CoWoS (Chip-on-Wafer-on-Substrate)", "GPU 칩과 여러 개의 HBM 스택을 초미세 배선이 깔린 실리콘 인터포저 판 위에 나란히 붙이는 첨단 패키징."),
            ("Memory Wall (메모리 벽)", "연산기(FLOPS) 발전 속도를 메모리 대역폭이 못 따라가 연산기가 놀게 되는 구조적 병목."),
        ],
        spoken_ko=(
            "에이아이 반도체의 진짜 병목은 연산기가 아니라 메모리 벽입니다. "
            "지피유 안의 초고속 에스램은 초당 이십에서 삼십 테라바이트로 매우 빠르지만 용량이 오십 메가바이트에 불과해, "
            "수백 기가바이트짜리 모델 가중치와 케이브이 캐시는 모두 외부 에이치비엠에 저장됩니다. "
            "에이치비엠은 디램 칩을 여덟에서 십육 층까지 아파트처럼 쌓고 티에스브이 미세 구멍으로 관통한 뒤, "
            "코워스라는 초정밀 실리콘 인터포저 다리 위에 지피유와 바짝 붙여 천이십사 비트, 나아가 에이치비엠포에서는 이천사십팔 비트 초광폭 도로를 엽니다. "
            "바로 이 코워스 패키징과 에이치비엠 적층 수율이 현대 에이아이 가속기의 가격과 공급량을 결정하는 핵심 병목입니다."
        ),
        source_locator="Gholami et al. (2024) AI and Memory Wall (IEEE Micro); JEDEC HBM4 Specification",
        source_url="https://arxiv.org/abs/2403.14123",
    ),
    _lv3(
        slug="hbm3e-hbm4-sram-cache-packaging",
        title="H2. AI 메모리 계층 & 첨단 패키징 심화: Memory Wall, HBM3e/HBM4 & CoWoS (Lv.3)",
        body_markdown="""## 1. 정량적 병목 동기 (Quantitative Why)
Gholami et al. (2024)의 **AI and Memory Wall** 분석에 따르면 지난 20년간 하드웨어 피크 FLOPS는 **2년마다 3.0배** 증가한 반면 DRAM 대역폭은 **2년마다 1.6배**, 인터커넥트 대역폭은 **1.4배** 증가에 그쳤다.
- NVIDIA B200(단일 패키지, 8스택 HBM3e 192GB, $8.0\\text{ TB/s}$)에서 70B FP8 모델($70\\text{ GB}$)을 배치 1로 1토큰 생성할 때:
  - 최소 메모리 읽기 시간 $t_{\\text{mem}} = \\frac{70\\text{ GB}}{8,000\\text{ GB/s}} = 8.75\\text{ ms}$ (이론 상한 $\\approx 114\\text{ tok/s}$, 실측 효율 75% 적용 시 $\\approx 85\\text{ tok/s}$).
  - 동일 시간 동안 BF16 Tensor Core 피크 연산량($2,250\\text{ TFLOPS}$)은 $2,250 \\times 10^{12} \\times 0.00875 \\approx 19.7\\text{ PFLOP}$를 처리할 수 있으나 실제 1토큰 연산은 $2N = 140\\text{ GFLOP}$에 불과 → **연산기 이용률 $0.7\\%$**!
- 따라서 **HBM3e(1024-bit/stack)** → **HBM4(2048-bit/stack)**와 **CoWoS-L(로컬 실리콘 브리지, 레티클 3.3x+ 확장)**이 LLM 추론 단가를 결정하는 물리적 레버다.

## 2. 핵심 수식 및 물리 계층 명세 (Exact Mechanics)
총 HBM 대역폭 $BW_{\\text{HBM}}$ (GB/s)은 스택 수 $N_{\\text{stack}}$, 스택당 I/O 핀 수 $W_{\\text{pin}}$ (bits), 핀당 데이터율 $R_{\\text{pin}}$ (Gbps)의 곱으로 결정된다:

$$BW_{\\text{HBM}} = N_{\\text{stack}} \\times \\frac{W_{\\text{pin}}}{8} \\times R_{\\text{pin}}$$

- **예시 (B200 HBM3e)**: $N_{\\text{stack}} = 8$, $W_{\\text{pin}} = 1024\\text{ bit}$, $R_{\\text{pin}} = 8.0\\text{ Gbps}$ $\\Rightarrow 8 \\times 128 \\times 8.0 = 8,192\\text{ GB/s}$ ($\\approx 8.0\\text{ TB/s}$).
- **예시 (HBM4 차세대)**: 핀 속도를 무리하게 올려 발열을 키우는 대신 $W_{\\text{pin}} = 2048\\text{ bit}$로 버스 폭을 2배 확장하고, 베이스 다이를 파운드리 로직 공정(4nm/12nm)으로 제작해 전력당 대역폭(pJ/bit)을 개선한다.
- **배치 Decode 지연 모델** (모델 가중치 $M_W$ bytes, 배치 $B$, 시퀀스 길이 $S$, 토큰당 KV 크기 $m_{\\text{kv}}$ bytes, 실효 대역폭 $\\eta \\cdot BW_{\\text{HBM}}$):

$$\\text{TPOT}(B, S) \\ge \\frac{M_W + B \\cdot S \\cdot m_{\\text{kv}}}{\\eta \\cdot BW_{\\text{HBM}}}$$

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (Code-to-Production)
```python
from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryHierarchySpec:
    name: str
    hbm_stacks: int
    bus_width_bits: int
    pin_rate_gbps: float
    hbm_capacity_gb: float
    sram_mb: float
    sram_bw_tbps: float

    @property
    def hbm_bw_gbps(self) -> float:
        return self.hbm_stacks * (self.bus_width_bits / 8.0) * self.pin_rate_gbps


def estimate_decode_tpot_ms(
    hw: MemoryHierarchySpec,
    model_params_b: float,
    weight_bytes: float,
    batch_size: int,
    seq_len: int,
    kv_bytes_per_token: float,
    bw_efficiency: float = 0.75,
) -> dict[str, float]:
    \"\"\"Estimate memory-bound Decode TPOT (ms/token), VRAM usage, and total throughput.\"\"\"
    weight_gb = model_params_b * weight_bytes  # 1e9 * bytes / 1e9
    kv_gb = (batch_size * seq_len * kv_bytes_per_token) / 1e9
    total_vram_gb = weight_gb + kv_gb
    fits = total_vram_gb <= hw.hbm_capacity_gb * 0.92
    eff_bw_gbps = hw.hbm_bw_gbps * bw_efficiency
    tpot_ms = ((weight_gb + kv_gb) / eff_bw_gbps) * 1000.0
    total_tok_s = (batch_size * 1000.0) / tpot_ms
    return {
        "fits_single_chip": 1.0 if fits else 0.0,
        "weight_gb": round(weight_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "hbm_bw_gbps": round(hw.hbm_bw_gbps, 1),
        "tpot_ms": round(tpot_ms, 2),
        "user_tok_s": round(1000.0 / tpot_ms, 1),
        "cluster_tok_s": round(total_tok_s, 1),
    }


if __name__ == "__main__":
    h100 = MemoryHierarchySpec("H100-SXM", 5, 1024, 5.2, 80.0, 50.0, 20.0)
    b200 = MemoryHierarchySpec("B200", 8, 1024, 8.0, 192.0, 64.0, 33.0)
    next_hbm4 = MemoryHierarchySpec("HBM4-8Stack", 8, 2048, 8.0, 288.0, 80.0, 40.0)

    # 70B FP8 model, GQA KV = 327 KB/token, batch=16, context=32K
    for spec in (h100, b200, next_hbm4):
        res = estimate_decode_tpot_ms(spec, 70.0, 1.0, batch_size=16, seq_len=32768, kv_bytes_per_token=327_680)
        print(spec.name, res)
```
- **프로덕션 오픈소스 매핑**:
  - `FlashAttention-2/3` (`Dao-AILab/flash-attention`): HBM 왕복을 $\\mathcal{O}(N^2) \\to \\mathcal{O}(N)$으로 줄여 SRAM 대역폭($20\\sim 33\\text{ TB/s}$)에 연산을 가둠.
  - `vLLM` / `SGLang`: `gpu_memory_utilization=0.90`, `kv_cache_dtype="fp8"`으로 HBM KV 대역폭 소비 절반 절감.
  - `NVIDIA Nsight Compute (ncu)`: `dram__throughput.avg.pct_of_peak_sustained_elapsed` 지표로 실제 HBM 포화율 실측.

## 4. 비교 매트릭스 및 안티패턴 (`When NOT to Use`)
| 메모리/패키징 기술 | 용량(칩당) | 대역폭 | 핵심 물리 기술 | 한계 / 비용 |
|---|---|---|---|---|
| **On-Chip SRAM** | 32–80 MB | 20–33 TB/s | 6T 트랜지스터 (로직 다이 내장) | 면적당 비용 극대, 미세공정 축소 둔화 |
| **HBM3e + CoWoS-S/L** | 80–192 GB | 3.3–8.0 TB/s | 1024-bit/stack, 8~12단 TSV | CoWoS 레티클 면적·수율 병목 |
| **HBM4 + CoWoS-L** | 288 GB+ | 13–16+ TB/s | 2048-bit/stack, 로직 베이스 다이 | 고발열·초미세 본딩(Hybrid Bonding) 난도 |
| **CPU DRAM 오프로딩** | 1–4 TB | 0.1–0.9 TB/s | PCIe Gen5 / NVLink-C2C | 토큰 생성 시 대역폭 10~80배 급락 |

- **When NOT to Use**:
  - **온라인 저지연 Decode에 CPU DRAM 가중치 오프로딩 금지**: PCIe Gen5($64\\text{ GB/s}$ 단방향)는 HBM3e($8,000\\text{ GB/s}$)보다 **125배 느려** 초당 1~2토큰으로 서비스가 마비된다 → 오프로딩은 콜드 Prefix KV 캐시 보관용으로만 제한한다.
  - **SRAM 용량을 무시한 과대 블록 타일링 금지**: SM당 Shared Memory(H100 228KB)를 초과하면 레지스터 스필(Local Memory → HBM)이 발생해 오히려 커널 속도가 3배 느려진다.

## 5. 원전 근거 (Anchor Evidence)
- **Gholami et al. (2024)**, *AI and Memory Wall* (IEEE Micro), Section 2 & Fig. 1–2 — FLOPS vs DRAM/Interconnect 스케일링 격차 정량 분석.
- **Dao et al. (2022/2024)**, *FlashAttention / FlashAttention-3*, Section 2 — SRAM vs HBM 계층 IO 복잡도 모델.
""",
        spoken_script_ko=(
            "심화 단계에서는 에이치비엠 대역폭 공식과 디코드 지연 계산을 다룹니다. "
            "총 에이치비엠 대역폭은 스택 수 곱하기 버스 폭 나누기 팔 곱하기 핀당 전송 속도로 계산됩니다. "
            "비이백처럼 팔 스택 에이치비엠삼이를 쓰면 초당 팔 테라바이트가 나오지만, 칠십 비 에프피팔 모델을 배치 일로 돌리면 "
            "텐서 코어의 구십구 퍼센트 이상이 유휴 상태로 노는 메모리 벽 현상이 벌어집니다. "
            "차세대 에이치비엠포는 핀 속도를 무리하게 올리는 대신 버스 폭을 이천사십팔 비트로 두 배 넓혀 전력당 대역폭을 개선하며, "
            "실무에서는 피씨아이이 오프로딩이 에이치비엠보다 백 배 이상 느리므로 온라인 생성 가중치에는 절대 쓰면 안 됩니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Hardware FLOPS scaled 3.0x/2yr while DRAM bandwidth scaled only 1.6x/2yr over two decades, making memory bandwidth the primary LLM bottleneck.",
                source_url="https://arxiv.org/abs/2403.14123",
                source_locator="Gholami et al. (2024) AI and Memory Wall, Section 2, Fig. 1-2",
            ),
            EvidenceSeed(
                claim_text="HBM IO-aware SRAM tiling reduces attention HBM accesses from O(N^2) to O(N^2 d^2 / M).",
                source_url="https://arxiv.org/abs/2205.14135",
                source_locator="FlashAttention (NeurIPS 2022), Section 2-3",
            ),
        ],
    ),
    # =========================================================================
    # H4. AI Cluster Interconnects & Data Center Physics: NVLink, RDMA, Power/Cooling
    # =========================================================================
    _lv1(
        slug="ai-interconnects-nvlink-rdma-power-cooling",
        title="H4. AI 클러스터 인터커넥트 & 인프라: NVLink · RDMA · 전력/수랭",
        one_liner="GPU 1장이 아니라 수만 장이 하나의 뇌처럼 일하려면, 노드 안 초고속 전용선(NVLink)과 노드 간 네트워크(RDMA), 그리고 120kW 수랭 인프라가 필수입니다.",
        analogy_title="같은 방 책상 옆(NVLink) vs 옆 건물 셔틀(InfiniBand/RoCE)과 거대 주방 냉방기",
        analogy_body=(
            "초대형 AI(671B 모델)는 GPU 1장에 다 안 들어가 수십~수만 장에 쪼개어 올립니다. 이때 GPU끼리 대화하는 통신선 속도가 천지 차이입니다. "
            "1) **PCIe Gen5**: 일반 메인보드 연결선(약 128GB/s 양방향) — 느려서 대형 모델 쪼개기(TP)에 병목이 생깁니다. "
            "2) **NVLink 5 / NVSwitch**: GPU끼리 직접 꽂는 초고속 직통 도로(**1,800GB/s 양방향**, PCIe의 14배!). 최신 **GB200 NVL72**는 아예 랙 1통에 GPU 72장을 NVSwitch로 묶어 거대한 단일 GPU처럼 작동합니다. "
            "3) **InfiniBand / RoCEv2 RDMA**: 랙과 랙(노드 간)을 잇는 초고속 광네트워크(GPU당 100GB/s 양방향)로 CPU를 거치지 않고 GPU 메모리를 직접 복사합니다. "
            "이렇게 GPU 72장을 한 랙에 몰아넣으면 랙 1개 전력이 **120kW(일반 가정 40가구 동시 소비량!)**에 달해 바람(공랭)으로는 식힐 수 없고 **직접 수랭(Liquid Cooling)**이 필수입니다."
        ),
        mermaid="""
flowchart TD
    D1["1단계: 단일 노드/랙 내부 (Scale-Up)<br/>NVLink 5 + NVSwitch (1,800 GB/s 양방향)"] --> U1["적합 병렬화: Tensor Parallel (TP) · MoE All-to-All"]
    D2["2단계: 노드·랙 간 클러스터 (Scale-Out)<br/>InfiniBand NDR/XDR · RoCEv2 RDMA (100–200 GB/s)"] --> U2["적합 병렬화: Data Parallel (FSDP) · Pipeline (PP)"]
    D1 --> P["랙 전력 밀도 120kW+ → 직접 수랭(DLC) 필수"]
""",
        three_points=(
            "NVLink 5(1,800 GB/s)는 노드 간 InfiniBand/RoCE(100 GB/s)보다 약 18배 빨라, 빈번한 Tensor Parallelism은 반드시 NVLink 도메인 안에 가둬야 합니다.",
            "RDMA(InfiniBand/RoCEv2)는 OS 커널과 CPU 복사를 건너뛰고 NIC가 GPU HBM끼리 직접 데이터를 전송해 지연시간을 마이크로초 단위로 줄입니다.",
            "랙당 전력 120kW 이상 시대에 들어서며 AI 데이터센터의 한계는 GPU 수량이 아니라 전력 공급과 수랭(Liquid Cooling) 열 설계입니다.",
        ),
        compare_rows=[
            ("PCIe Gen5 x16", "~128 GB/s (양방향)", "GPU-CPU 연결, 저가 추론 서버"),
            ("NVLink 5 + NVSwitch", "1,800 GB/s / GPU (양방향)", "단일 노드(8GPU) · NVL72(72GPU) TP/EP 전용"),
            ("InfiniBand NDR / RoCEv2", "100 GB/s / GPU (400GbE × 2)", "노드 간 FSDP/ZeRO, Pipeline, 분산 All-Reduce"),
            ("공랭 vs 직접 수랭(DLC)", "공랭 한계: 랙당 ~30–40 kW", "수랭(DLC): 랙당 120 kW+ (GB200 NVL72 필수)"),
        ],
        easy_words=[
            ("Scale-Up vs Scale-Out", "Scale-Up은 NVLink로 한 덩어리 고속 도메인 키우기, Scale-Out은 RDMA 네트워크로 수천 대 노드 확장하기."),
            ("RDMA (Remote Direct Memory Access)", "상대 서버 CPU를 깨우지 않고 네트워크 카드가 GPU 메모리끼리 데이터를 직접 복사하는 초저지연 기술."),
            ("NVL72", "GPU 72개를 하나의 초대형 NVLink/NVSwitch 고속 도메인으로 묶은 랙 단위 AI 슈퍼컴퓨터 구조."),
        ],
        spoken_ko=(
            "에이아이 클러스터는 지피유를 연결하는 두 겹의 도로로 이해하면 쉽습니다. "
            "첫째는 스케일 업 도로인 엔브이링크와 엔브이스위치입니다. 지피유당 초당 천팔백 기가바이트에 달해, "
            "매 레이어마다 통신이 쏟아지는 텐서 병렬화와 엠오이 올투올 통신은 반드시 이 엔브이링크 도메인 안에서 끝내야 합니다. "
            "둘째는 노드와 랙 사이를 잇는 스케일 아웃 도로인 인피니밴드와 로시 알디엠에이입니다. "
            "씨피유를 건너뛰고 지피유 메모리끼리 직접 복사해 데이터 병렬화와 파이프라인 병렬화를 담당합니다. "
            "엔브이엘 칠십이처럼 랙 하나에 칠십이 장의 지피유를 밀집시키면 전력이 백이십 킬로와트를 넘어 바람으로는 감당이 안 되므로 직접 수랭 냉각이 필수입니다."
        ),
        source_locator="NVIDIA GB200 NVL72 Technical Brief; Meta Llama 3 Herd of Models Section 3.3 (RoCE Cluster)",
        source_url="https://arxiv.org/abs/2407.21783",
    ),
    _lv3(
        slug="ai-interconnects-nvlink-rdma-power-cooling",
        title="H4. AI 클러스터 인터커넥트 & 인프라 물리학 심화: NVLink · RDMA · Collective 비용 모델 (Lv.3)",
        body_markdown="""## 1. 정량적 병목 동기 (Quantitative Why)
$70\\text{B}$ 모델($d_{\\text{model}}=8,192$, $L=80$ 레이어)을 배치 토큰 $B\\cdot S = 8,192$, BF16으로 **Tensor Parallelism ($TP=8$)** 학습/프리필할 때 매 레이어당 All-Reduce 2회(Attention + MLP)가 발생한다.
- 1회 Ring All-Reduce 통신량(양방향 링 기준): $2 \\cdot \\frac{P-1}{P} \\cdot (B\\cdot S \\cdot d \\cdot 2\\text{B}) \\approx 1.75 \\times 134.2\\text{ MB} = 235\\text{ MB/layer}$.
- 전체 80레이어 순전파 통신량 $= 80 \\times 2 \\times 235\\text{ MB} \\approx 37.6\\text{ GB}$.
  - **NVLink 5 ($900\\text{ GB/s}$ 단방향)**: 통신 시간 $\\approx 41.8\\text{ ms}$ (연산과 오버랩 가능).
  - **InfiniBand NDR ($50\\text{ GB/s}$ 단방향, 400Gbps)**: 통신 시간 $\\approx 752\\text{ ms}$ (**18배 폭증**, GPU 연산 시간의 3배를 넘겨 MFU가 $50\\% \\to 15\\%$로 붕괴!).
- 이것이 **Meta Llama 3 (24,576 H100 RoCEv2 클러스터)**와 **DeepSeek-V3 (2,048 H800)**가 노드 내 NVLink에만 TP/EP를 배치하고, 노드 간 RDMA에는 PP·DP(FSDP)와 통신-연산 오버랩(DualPipe)을 적용하는 물리적 이유다.

## 2. 핵심 수식 및 통신·전력 모델 (Exact Mechanics)
활성화 텐서 $X \\in \\mathbb{R}^{B \\times S \\times d_{\\text{model}}}$ (`shape: [B, S, d_model]`, 총 $M = 2 B S d_{\\text{model}}$ bytes)를 프로세스 수 $P$, 링크 지연 $\\alpha$ (초), 단방향 대역폭 $B_{\\text{link}}$ (bytes/s)에서 집단 통신할 때의 **Alpha-Beta Collective 통신 복잡도 모델**:

$$T_{\\text{Ring-AllReduce}}(M, P) = 2(P - 1)\\alpha + 2\\frac{P - 1}{P}\\frac{M}{B_{\\text{link}}}$$

$$T_{\\text{AllToAll-MoE}}(M_{\\text{tok}}, k, P) \\approx (P - 1)\\alpha + \\frac{P - 1}{P} \\cdot \\frac{k \\cdot M_{\\text{tok}}}{B_{\\text{link}}}$$

- **데이터센터 전력 & 냉각 물리학**:
  - 칩 TDP: H100 $700\\text{ W}$ → B200 $1,000\\sim 1,200\\text{ W}$, GB200 NVL72 랙 1통 $\\approx 120\\text{ kW}$.
  - 데이터센터 총전력 $P_{\\text{DC}} = \\text{PUE} \\times P_{\\text{IT}}$ (공랭 $\\text{PUE} \\approx 1.35\\sim 1.5$, 직접 수랭 DLC $\\text{PUE} \\approx 1.08\\sim 1.15$).
  - 공랭 한계($\\sim 35\\text{ kW/rack}$)를 초과하면 물의 비열($4.18\\text{ J/g\\cdot K}$, 공기 대비 체적당 열용량 **~3,500배**)을 이용하는 Cold-Plate DLC가 필수다.

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (Code-to-Production)
```python
from dataclasses import dataclass


@dataclass(frozen=True)
class InterconnectLink:
    name: str
    unidirectional_gbps: float  # GB/s per GPU
    latency_us: float  # microseconds


def ring_allreduce_ms(
    tensor_bytes: float,
    world_size: int,
    link: InterconnectLink,
) -> float:
    \"\"\"Alpha-Beta model for Ring All-Reduce latency in milliseconds.\"\"\"
    if world_size <= 1:
        return 0.0
    alpha_ms = (2.0 * (world_size - 1) * link.latency_us) / 1000.0
    bw_bytes_per_ms = link.unidirectional_gbps * 1e6  # GB/s -> bytes/ms
    beta_ms = (2.0 * (world_size - 1) / world_size) * (tensor_bytes / bw_bytes_per_ms)
    return alpha_ms + beta_ms


def analyze_tp_communication_overhead(
    tokens_per_batch: int,
    d_model: int,
    num_layers: int,
    tp_size: int,
    link: InterconnectLink,
    compute_time_ms: float,
) -> dict[str, float]:
    \"\"\"Quantify Tensor Parallelism All-Reduce overhead vs compute time.\"\"\"
    # BF16 activation tensor [tokens, d_model] * 2 bytes; 2 All-Reduces per layer (Attn + MLP)
    act_bytes = tokens_per_batch * d_model * 2.0
    per_op_ms = ring_allreduce_ms(act_bytes, tp_size, link)
    total_comm_ms = per_op_ms * 2.0 * num_layers
    comm_ratio_pct = 100.0 * total_comm_ms / max(1e-6, compute_time_ms + total_comm_ms)
    return {
        "link": link.name,
        "per_allreduce_ms": round(per_op_ms, 3),
        "total_comm_ms": round(total_comm_ms, 1),
        "comm_share_pct": round(comm_ratio_pct, 1),
    }


def datacenter_rack_power_check(
    gpus_per_rack: int,
    gpu_tdp_w: float,
    host_overhead_ratio: float = 0.25,
    pue: float = 1.12,
) -> dict[str, float | str]:
    it_kw = (gpus_per_rack * gpu_tdp_w * (1.0 + host_overhead_ratio)) / 1000.0
    facility_kw = it_kw * pue
    cooling = "Direct Liquid Cooling (DLC) Required" if it_kw > 40.0 else "Air Cooling Feasible"
    return {
        "it_power_kw": round(it_kw, 1),
        "facility_power_kw": round(facility_kw, 1),
        "cooling_mode": cooling,
    }


if __name__ == "__main__":
    nvlink5 = InterconnectLink("NVLink5-NVSwitch", unidirectional_gbps=900.0, latency_us=1.5)
    ib_ndr = InterconnectLink("InfiniBand-NDR-400G", unidirectional_gbps=50.0, latency_us=5.0)
    pcie5 = InterconnectLink("PCIe-Gen5-x16", unidirectional_gbps=64.0, latency_us=3.0)

    for lnk in (nvlink5, pcie5, ib_ndr):
        print(analyze_tp_communication_overhead(8192, 8192, 80, tp_size=8, link=lnk, compute_time_ms=120.0))
    print("NVL72 Power:", datacenter_rack_power_check(72, 1200.0))
```
- **프로덕션 오픈소스 매핑**:
  - **PyTorch Distributed (`torch.distributed.all_reduce`) & NCCL**: `NVLS` (NVSwitch 하드웨어 인-네트워크 리덕션 SHARP), `NCCL_IB_DISABLE=0` (GPUDirect RDMA), **DeepSpeed / Megatron-LM** 4D 병렬 그룹 매핑.
  - `DeepEP` (`deepseek-ai/DeepEP`): NVLink(Intra-node) + RDMA(Inter-node) 비대칭 MoE All-to-All 저지연 통신 커널.
  - `Meta Llama 3`: Arista 7800/Minipack3 기반 24K GPU **RoCEv2** + ECN/PFC 무손실 혼잡 제어 및 동적 라우팅.

## 4. 비교 매트릭스 및 안티패턴 (`When NOT to Use`)
| 인터커넥트 | 단방향 대역폭(GPU당) | 지연시간 | 도달 범위 | 권장 병렬화 |
|---|---:|---:|---|---|
| **PCIe Gen5 x16** | ~64 GB/s | ~2–3 µs | 단일 서버(스위치 경유) | 소규모 추론, CPU-GPU 오프로드 |
| **NVLink 4 (H100)** | 450 GB/s | ~1–2 µs | 8 GPU (HGX 노드) | TP(≤8), Intra-node EP |
| **NVLink 5 (NVL72)** | 900 GB/s | ~1.5 µs | **72 GPU (단일 랙!)** | 대형 TP, 대규모 MoE All-to-All, Disaggregated KV 전송 |
| **InfiniBand NDR / RoCEv2** | 50 GB/s (400Gbps) | ~3–6 µs | 수만 GPU 클러스터 | DP/FSDP, PP, Cross-node CP |

- **When NOT to Use**:
  - **노드 간 RDMA 경계를 넘나드는 Tensor Parallelism (`TP=16` over 8-GPU nodes) 금지**: 단방향 대역폭이 9~18배 급락해 GPU 연산기가 통신 대기로 70% 이상 정지한다 → 노드 내부는 `TP=8`, 노드 간은 `PP` 또는 `FSDP/DP`로 분리한다.
  - **혼잡 제어(ECN/DCQCN) 없는 일반 이더넷에 RoCEv2 강행 금지**: 패킷 드롭 0.1%만 발생해도 All-Reduce 꼬리 지연(Tail Latency)이 10배 이상 튀어 전체 클러스터가 멈춘다.

## 5. 원전 근거 (Anchor Evidence)
- **Dubey et al. / Meta AI (2024)**, *The Llama 3 Herd of Models*, Section 3.3.2 (Networking & RoCEv2 Cluster) — 24K GPU RoCEv2 토폴로지와 집단 통신 부하 분산 실측.
- **DeepSeek-AI (2024)**, *DeepSeek-V3 Technical Report*, Section 3.2 (DualPipe & Cross-Node All-to-All Kernels) — InfiniBand/NVLink 비대칭 대역폭 오버랩.
""",
        spoken_script_ko=(
            "심화 단계에서는 알파 베타 집단 통신 모델로 왜 텐서 병렬화를 노드 밖에 걸면 안 되는지 계산해 봅니다. "
            "칠십 비 모델 팔십 레이어에서 텐서 병렬 팔을 돌릴 때 총 통신량은 약 삼십칠 점 육 기가바이트입니다. "
            "초당 구백 기가바이트 단방향 엔브이링크 오에서는 사십이 밀리초 만에 끝나 연산과 겹칠 수 있지만, "
            "초당 오십 기가바이트 인피니밴드 경계를 넘으면 칠백오십 밀리초로 열여덟 배 폭증해 모델 활용률이 급락합니다. "
            "따라서 엔브이링크 도메인 안에서는 티피와 엠오이 올투올을, 노드 간 알디엠에이에서는 에프에스디피와 파이프라인 병렬을 나누어 배치하는 것이 클러스터 설계의 철칙입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Meta trained Llama 3 405B on 16K H100 GPUs over a 400Gbps RoCEv2 RDMA fabric with ECN-based congestion control while keeping TP within 8-GPU NVLink nodes.",
                source_url="https://arxiv.org/abs/2407.21783",
                source_locator="The Llama 3 Herd of Models (2024), Section 3.3.2",
            ),
            EvidenceSeed(
                claim_text="DeepSeek-V3 overlaps cross-node InfiniBand All-to-All dispatch with intra-node NVLink forwarding via DualPipe and custom Warp-specialized kernels.",
                source_url="https://arxiv.org/abs/2412.19437",
                source_locator="DeepSeek-V3 Technical Report (2024), Section 3.2",
            ),
        ],
    ),
]


QUESTIONS: list[QuestionSeed] = [
    # F2 Questions (4)
    _q(
        slug="probability-entropy-kl-bradley-terry",
        qtype="mcq",
        level=2,
        prompt_ko="용량이 제한된 소형 모델로 다봉(Multi-modal) 교사 분포를 근사할 때, Forward KL과 Reverse KL의 성향 차이로 옳은 것은?",
        correct_answer="A",
        rubric=["Forward KL은 Mode-Covering", "Reverse KL은 Mode-Seeking"],
        explanation_ko="Forward KL D_KL(P||Q)은 정답의 모든 봉우리를 덮으려다 중간 빈 영역에도 확률을 할당하고(Mode-Covering), Reverse KL D_KL(Q||P)은 핵심 봉우리에 집중합니다(Mode-Seeking).",
        options=[
            "A. Forward KL은 넓게 덮는 Mode-Covering, Reverse KL은 핵심 봉우리에 집중하는 Mode-Seeking 성향을 보인다",
            "B. Forward KL과 Reverse KL은 대칭 거리이므로 항상 동일한 분포를 학습한다",
            "C. Reverse KL이 항상 더 높은 다양성(엔트로피)을 유지한다",
            "D. Forward KL은 RLHF에서만, Reverse KL은 사전학습에서만 사용한다",
        ],
    ),
    _q(
        slug="probability-entropy-kl-bradley-terry",
        qtype="mcq",
        level=2,
        prompt_ko="Bradley-Terry 모델이 사람의 선호도 데이터(A > B)로부터 보상 점수 r을 학습하는 방식은?",
        correct_answer="B",
        rubric=["점수 차이 시그모이드", "쌍대 비교 로그우도"],
        explanation_ko="Bradley-Terry 모델은 P(A > B) = sigmoid(r(A) - r(B))로 정의하고 음의 로그우도를 최소화합니다.",
        options=[
            "A. 두 답변의 절대 점수를 0~100점 회귀(MSE)로 맞춘다",
            "B. 두 답변 보상 점수 차이의 시그모이드 σ(r_w - r_l)를 최대화한다",
            "C. 토큰 길이가 긴 답변에 자동으로 가산점을 준다",
            "D. 두 답변의 코사인 유사도를 1로 만든다",
        ],
    ),
    _q(
        slug="probability-entropy-kl-bradley-terry",
        qtype="oral",
        level=3,
        prompt_ko="왜 순수 Reverse KL만으로 Cold-Start 상태의 소형 LLM을 처음부터 증류하면 실패하기 쉬우며, 실무에서는 어떤 순서나 보완책을 쓰나요?",
        correct_answer="초기 정책이 정답 봉우리에 확률이 거의 없으면 Reverse KL이 엉뚱한 국소 모드에 고착(Mode Collapse)되므로 SFT(Forward KL) 워밍업이나 Generalized JSD·On-Policy 혼합을 사용합니다.",
        rubric=["초기 탐색 부족 및 Mode Collapse", "SFT(Forward KL) 선행 워밍업", "JSD 또는 On-Policy 보완"],
        explanation_ko="Reverse KL은 현재 학생이 샘플링하는 영역에서만 교사와 비교하므로, 먼저 Forward KL/SFT로 정답 근처에 분포를 올려놓은 뒤 Reverse KL이나 GKD(JSD)로 다듬어야 합니다.",
    ),
    _q(
        slug="probability-entropy-kl-bradley-terry",
        qtype="essay",
        level=4,
        prompt_ko="수학/코딩처럼 실행 검증기가 있는 도메인에서 Bradley-Terry 기반 보상 모델(RM)보다 RLVR(규칙·실행 검증 보상)을 선호하는 이유를 설명하세요.",
        correct_answer="신경망 Bradley-Terry 보상 모델은 분포 이탈 시 길이 편향이나 말투 과최적화 같은 Reward Hacking에 취약하지만, RLVR은 코드/수학 실행 결과로 검증 가능한 정확한 보상을 제공하기 때문입니다.",
        rubric=["Reward Hacking 및 길이 편향", "실행 검증 가능한 객관적 보상", "분포 외(OOD) 견고성"],
        explanation_ko="객관적 정답 검증이 가능한 영역에서는 신경망 RM 근사 오차를 제거하고 직접 검증기를 보상으로 쓰는 것이 훨씬 안정적입니다.",
    ),
    # F3 Questions (4)
    _q(
        slug="numerical-precision-optimizers-muon-adamw",
        qtype="mcq",
        level=2,
        prompt_ko="BF16이 FP16보다 가수(Mantissa) 비트가 적은데도 대형 LLM 학습에서 훨씬 안정적인 이유는?",
        correct_answer="C",
        rubric=["지수 8비트", "FP32와 동일한 동적 범위"],
        explanation_ko="BF16은 지수(Exponent)가 8비트로 FP32와 표현 범위가 같아, FP16처럼 65,504를 넘어 오버플로(NaN)가 터지지 않습니다.",
        options=[
            "A. BF16은 32비트 포맷이라 메모리를 2배 쓰기 때문이다",
            "B. BF16은 정수 연산만 수행하기 때문이다",
            "C. 지수(Exponent) 비트가 8비트로 FP32와 동일한 넓은 동적 범위를 가져 오버플로/언더플로에 강하기 때문이다",
            "D. BF16은 옵티마이저가 필요 없기 때문이다",
        ],
    ),
    _q(
        slug="numerical-precision-optimizers-muon-adamw",
        qtype="calculation",
        level=3,
        prompt_ko="70B 파라미터 LLM을 표준 BF16 혼합정밀 + AdamW(BF16 가중치·그래디언트 + FP32 마스터·1차·2차 모멘트)로 학습할 때 활성화 메모리를 제외한 최소 정적 모델 상태 메모리는 약 몇 GB인가요?",
        correct_answer="1120 GB (파라미터당 16바이트 × 70B = 1,120GB)",
        rubric=["파라미터당 16바이트 구성(2+2+4+4+4)", "70B × 16B = 1120GB 계산"],
        explanation_ko="BF16 가중치(2B) + BF16 그래디언트(2B) + FP32 마스터(4B) + 1차 모멘트(4B) + 2차 모멘트(4B) = 16B/param × 70B = 1,120GB입니다.",
    ),
    _q(
        slug="numerical-precision-optimizers-muon-adamw",
        qtype="mcq",
        level=2,
        prompt_ko="Muon 옵티마이저를 LLM에 적용할 때 반드시 지켜야 하는 실전 구성 규칙은?",
        correct_answer="A",
        rubric=["2D 선형 행렬에 Muon", "임베딩·LM Head·Norm은 AdamW 유지"],
        explanation_ko="Muon의 Newton-Schulz 행렬 직교화는 밀집 2D 히든 가중치에만 효과적이며, 임베딩·LM Head·1D Norm 파라미터에는 AdamW를 병행해야 합니다.",
        options=[
            "A. 2D 히든 선형층에는 Muon을 쓰고, Embedding·LM Head·1D Norm에는 AdamW를 유지한다",
            "B. 모든 1D Norm과 Embedding에만 Muon을 적용한다",
            "C. Muon은 반드시 FP64에서만 동작한다",
            "D. Muon은 Weight Decay를 절대 사용할 수 없다",
        ],
    ),
    _q(
        slug="numerical-precision-optimizers-muon-adamw",
        qtype="oral",
        level=4,
        prompt_ko="FP8 학습에서 텐서 전체 단일 스케일링(Per-Tensor) 대신 DeepSeek-V3가 1×128 타일·블록별 스케일링을 채택한 이유를 설명하세요.",
        correct_answer="트랜스포머 활성화에는 극단적 이상치(Outlier)가 존재해 텐서 전체를 단일 최대값으로 스케일링하면 나머지 99% 일반 값이 FP8 E4M3(3비트 가수)에서 0으로 언더플로되기 때문에, 128 크기 블록별 세밀 스케일링으로 정밀도를 보존합니다.",
        rubric=["활성화 이상치(Outlier)", "언더플로 및 정밀도 손실", "1x128 블록별 스케일링"],
        explanation_ko="세밀한 블록/타일 단위 스케일링은 이상치의 영향을 해당 128개 원소 블록 안으로 격리해 BF16 수준의 학습 손실을 달성합니다.",
    ),
    # F4 Questions (4)
    _q(
        slug="rl-mdp-policy-gradient-gae-importance-sampling",
        qtype="mcq",
        level=2,
        prompt_ko="REINFORCE 정책 경사 식에서 상태에만 의존하는 기준선(Baseline b(s))을 빼도 수학적으로 문제가 없는 이유는?",
        correct_answer="B",
        rubric=["확률 합=1의 미분은 0", "비편향 유지 + 분산 감소"],
        explanation_ko="E[∇log π(a|s) · b(s)] = b(s) · ∇(∑π(a|s)) = b(s) · ∇(1) = 0이므로 기댓값 편향이 전혀 생기지 않고 분산만 크게 줄어듭니다.",
        options=[
            "A. 보상이 항상 음수가 되도록 만들어 주기 때문이다",
            "B. 확률 합 1의 미분이 0이라 기댓값 편향은 0으로 유지되면서 그래디언트 분산만 줄여 주기 때문이다",
            "C. 로그 확률 계산을 생략할 수 있기 때문이다",
            "D. Critic 모델이 항상 100% 정확하기 때문이다",
        ],
    ),
    _q(
        slug="rl-mdp-policy-gradient-gae-importance-sampling",
        qtype="mcq",
        level=2,
        prompt_ko="PPO에서 Importance Sampling 비율 ρ_t = π_new / π_old 를 [1-ε, 1+ε] 구간으로 클리핑하는 핵심 목적은?",
        correct_answer="A",
        rubric=["과도한 정책 급변 방지", "오프폴리시 재사용 안정화"],
        explanation_ko="이전 정책으로 수집한 롤아웃을 여러 번 재사용할 때 정책이 한 번에 너무 멀리 이탈해 학습이 붕괴하는 것을 방지합니다.",
        options=[
            "A. 이전 정책 롤아웃을 재사용할 때 새 정책이 과도하게 급변해 학습이 붕괴하는 것을 막기 위해",
            "B. 생성 토큰 길이를 무조건 짧게 자르기 위해",
            "C. GPU 메모리를 10배 줄이기 위해",
            "D. 정답 보상을 0으로 만들기 위해",
        ],
    ),
    _q(
        slug="rl-mdp-policy-gradient-gae-importance-sampling",
        qtype="oral",
        level=3,
        prompt_ko="PPO(GAE)와 GRPO가 각각 Baseline(어드밴티지 기준선)을 구하는 방식의 차이와 VRAM 메모리 절감 효과를 설명하세요.",
        correct_answer="PPO는 별도의 대형 Critic(Value) 신경망을 학습해 토큰별 V(s_t)와 GAE를 계산하므로 Actor만큼의 VRAM이 추가되지만, GRPO는 같은 프롬프트에 대해 G개 응답을 생성해 그룹 내 평균·표준편차로 상대 어드밴티지를 계산해 Critic 메모리를 0으로 줄입니다.",
        rubric=["PPO Critic 모델 VRAM 부담", "GRPO 그룹 평균 상대 어드밴티지", "Critic 제거 메모리 절감"],
        explanation_ko="GRPO는 Outcome 검증 보상 환경에서 Critic 신경망 전체를 제거해 대규모 추론 RL의 메모리 병목을 획기적으로 낮춥니다.",
    ),
    _q(
        slug="rl-mdp-policy-gradient-gae-importance-sampling",
        qtype="essay",
        level=4,
        prompt_ko="GRPO/DAPO 학습 시 같은 프롬프트에서 생성한 G개 응답이 모두 정답(1)이거나 모두 오답(0)일 때 발생하는 문제와 해결책(Dynamic Sampling)을 설명하세요.",
        correct_answer="그룹 내 모든 보상이 동일하면 표준편차가 0이고 어드밴티지가 전부 0이 되어 유효 그래디언트가 사라지며 연산이 낭비됩니다. DAPO의 Dynamic Sampling처럼 보상 분산이 0보다 큰(정답·오답이 섞인) 프롬프트만 필터링해 배치를 채워야 합니다.",
        rubric=["어드밴티지 0 소실", "배치 연산 낭비", "Dynamic Sampling 필터링"],
        explanation_ko="분산이 0인 그룹은 학습 신호를 주지 못하므로, 적정 난이도의 샘플을 동적으로 채워 유효 배치 크기를 유지합니다.",
    ),
    # H1 Questions (4)
    _q(
        slug="ai-accelerators-gpu-tpu-systolic-lpu",
        qtype="mcq",
        level=2,
        prompt_ko="Google TPU의 Systolic Array(MXU)가 대형 행렬 곱셈(GEMM)에서 높은 전력 효율을 달성하는 핵심 원리는?",
        correct_answer="B",
        rubric=["인접 PE 간 직접 데이터 전달", "제어 회로 및 레지스터 접근 최소화"],
        explanation_ko="매 연산마다 메모리/레지스터를 다시 읽지 않고 데이터가 인접 PE로 리듬감 있게 직접 흘러가며 수백 회 재사용되므로 제어·메모리 에너지가 극소화됩니다.",
        options=[
            "A. 모든 연산기에 독립적인 CPU 코어와 분기 예측기를 넣기 때문이다",
            "B. 가중치를 격자에 고정하고 입력·부분합을 인접 PE로 직접 흘려보내 메모리 재사용을 극대화하고 제어 오버헤드를 줄이기 때문이다",
            "C. 외부 인터넷에서 결과를 받아오기 때문이다",
            "D. 부동소수점 대신 문자열 연산을 쓰기 때문이다",
        ],
    ),
    _q(
        slug="ai-accelerators-gpu-tpu-systolic-lpu",
        qtype="mcq",
        level=2,
        prompt_ko="온칩 SRAM 전용 추론 칩(예: Groq LPU)이 70B급 대형 모델을 서빙할 때 겪는 가장 큰 구조적 트레이드오프는?",
        correct_answer="C",
        rubric=["칩당 SRAM 용량 수백 MB 한계", "대형 모델 적재에 수백 장 칩 필요"],
        explanation_ko="온칩 SRAM은 초당 80TB로 엄청나게 빠르지만 칩당 용량이 수백 MB 수준이라 70B 모델 하나를 올리기 위해 수백 개의 칩을 연결해야 합니다.",
        options=[
            "A. 단일 사용자 토큰 생성 속도(TPOT)가 GPU보다 10배 느리다",
            "B. 행렬 곱셈을 지원하지 않는다",
            "C. 칩당 온칩 SRAM 용량이 작아 대형 모델 가중치를 담으려면 매우 많은 수의 칩과 랙이 필요하다",
            "D. 전기를 전혀 쓰지 않는다",
        ],
    ),
    _q(
        slug="ai-accelerators-gpu-tpu-systolic-lpu",
        qtype="calculation",
        level=3,
        prompt_ko="256×256 크기(S=256)의 Weight-Stationary Systolic Array에서 배치 행 수 M=256일 때와 M=2048일 때의 파이프라인 이용률 M/(M + 2S - 1)은 각각 약 몇 %인가요?",
        correct_answer="M=256일 때 약 33.4% (256/767), M=2048일 때 약 80.0% (2048/2559)",
        rubric=["2S-1 = 511 계산", "M=256 약 33.4%", "M=2048 약 80.0%"],
        explanation_ko="파이프라인 채움·배출 오버헤드가 2S-1=511 사이클이므로, 배치가 클수록(M >> S) Systolic Array 효율이 급격히 상승합니다.",
    ),
    _q(
        slug="ai-accelerators-gpu-tpu-systolic-lpu",
        qtype="oral",
        level=4,
        prompt_ko="가변 길이 요청이 쏟아지는 실시간 서비스에서 TPU/XLA를 도입할 때 반드시 시퀀스 길이 버킷팅(Bucketing)을 적용해야 하는 이유를 설명하세요.",
        correct_answer="XLA는 정적 텐서 Shape을 기준으로 그래프를 컴파일하므로 요청마다 길이가 달라지면 매번 수십 초의 재컴파일이 발생해 지연시간이 폭증합니다. 따라서 2의 거듭제곱 등 소수의 고정 버킷으로 패딩해 컴파일 캐시를 재사용해야 합니다.",
        rubric=["XLA 정적 Shape 컴파일", "재컴파일 지연 폭증", "고정 버킷 패딩 해결책"],
        explanation_ko="정적 컴파일러 기반 가속기에서는 버킷팅으로 컴파일 횟수를 상수 개로 제한하는 것이 프로덕션 필수 기법입니다.",
    ),
    # H2 Questions (4)
    _q(
        slug="hbm3e-hbm4-sram-cache-packaging",
        qtype="mcq",
        level=2,
        prompt_ko="HBM3e/HBM4가 일반 GDDR 메모리보다 훨씬 높은 대역폭(초당 수 TB)을 달성할 수 있는 물리적 구조는?",
        correct_answer="A",
        rubric=["TSV 수직 적층", "CoWoS 인터포저 초광폭 1024~2048비트 버스"],
        explanation_ko="DRAM 다이를 TSV로 수직 적층하고 CoWoS 실리콘 인터포저로 GPU와 초근접 연결해 스택당 1024~2048비트의 초광폭 병렬 버스를 확보합니다.",
        options=[
            "A. TSV 수직 적층과 CoWoS 실리콘 인터포저를 통한 스택당 1024~2048비트 초광폭 병렬 버스",
            "B. 클럭 속도를 100GHz로 높인 단일 1비트 직렬선",
            "C. SSD 플래시 메모리를 GPU 옆에 붙인 구조",
            "D. 무선 와이파이로 데이터를 전송하는 구조",
        ],
    ),
    _q(
        slug="hbm3e-hbm4-sram-cache-packaging",
        qtype="calculation",
        level=3,
        prompt_ko="8스택 HBM3e(스택당 1024-bit, 핀당 8.0 Gbps)를 탑재한 GPU의 이론 최대 HBM 대역폭(GB/s)은 얼마이며, 70B FP8(70GB) 모델을 배치 1로 읽을 때 최소 1토큰 지연(ms)은 약 얼마인가요?",
        correct_answer="이론 대역폭 8,192 GB/s (약 8 TB/s), 배치 1 최소 지연 70 / 8192 ≈ 8.54 ms",
        rubric=["8 * 128B * 8Gbps = 8192 GB/s", "70GB / 8192GB/s ≈ 8.5~8.8ms"],
        explanation_ko="스택당 1024/8 = 128바이트 × 8.0Gbps = 1,024 GB/s이고, 8스택 합계 8,192 GB/s입니다. 70GB 가중치를 읽는 데 최소 약 8.5ms가 소요됩니다.",
    ),
    _q(
        slug="hbm3e-hbm4-sram-cache-packaging",
        qtype="mcq",
        level=2,
        prompt_ko="실시간 저지연 LLM 토큰 생성(Decode)에서 모델 가중치를 CPU DRAM(PCIe Gen5)에 오프로딩하면 안 되는 이유는?",
        correct_answer="D",
        rubric=["PCIe 64GB/s vs HBM 8000GB/s 격차", "100배 이상 대역폭 급락"],
        explanation_ko="PCIe Gen5 단방향 대역폭(~64 GB/s)은 HBM3e(3,350~8,000 GB/s)보다 50~125배 느려 매 토큰 가중치 전송만으로 초당 1~2토큰 수준으로 느려집니다.",
        options=[
            "A. CPU DRAM은 용량이 1MB 미만이라서",
            "B. Python이 CPU 메모리를 읽지 못해서",
            "C. 오프로딩을 쓰면 정확도가 0%가 되어서",
            "D. PCIe 대역폭이 HBM보다 50~100배 이상 느려 토큰 생성 속도가 치명적으로 떨어지기 때문이다",
        ],
    ),
    _q(
        slug="hbm3e-hbm4-sram-cache-packaging",
        qtype="oral",
        level=4,
        prompt_ko="차세대 HBM4가 핀당 클럭 속도를 무리하게 높이지 않고 버스 폭을 1024-bit에서 2048-bit로 2배 확장하고 로직 베이스 다이를 도입한 공학적 이유를 설명하세요.",
        correct_answer="핀 속도를 과도하게 올리면 신호 무결성 저하와 발열(전력)이 비선형으로 급증하지만, 버스 폭을 2048비트로 2배 넓히면 낮은 클럭에서도 2배 대역폭과 높은 전력 효율(pJ/bit)을 얻을 수 있고, 파운드리 로직 베이스 다이로 커스텀 인터페이스·전력 제어가 가능해집니다.",
        rubric=["고클럭 발열/전력 한계", "2048-bit 병렬 폭 2배 확장", "로직 베이스 다이 전력 효율"],
        explanation_ko="첨단 AI 메모리 진화는 고주파수 경쟁에서 초광폭 병렬화 + 첨단 패키징(CoWoS-L / Hybrid Bonding) 중심으로 이동했습니다.",
    ),
    # H4 Questions (4)
    _q(
        slug="ai-interconnects-nvlink-rdma-power-cooling",
        qtype="mcq",
        level=2,
        prompt_ko="8-GPU 노드 여러 대로 구성된 클러스터에서 매 레이어마다 All-Reduce가 발생하는 Tensor Parallelism(TP)을 노드 내부(TP≤8)로 제한하는 핵심 이유는?",
        correct_answer="A",
        rubric=["NVLink vs InfiniBand/RoCE 10배+ 대역폭 격차", "노드 간 TP 시 통신 병목 폭발"],
        explanation_ko="노드 내 NVLink(450~900 GB/s 단방향) 대비 노드 간 InfiniBand/RoCE(50 GB/s)는 대역폭이 9~18배 낮아, 노드 경계를 넘는 TP는 GPU를 통신 대기로 묶어 버립니다.",
        options=[
            "A. 노드 내 NVLink 대비 노드 간 RDMA 대역폭이 약 9~18배 느려 TP 통신이 연산을 압도하기 때문이다",
            "B. PyTorch가 TP>8을 문법적으로 금지하기 때문이다",
            "C. 노드 간에는 Data Parallelism을 쓸 수 없기 때문이다",
            "D. InfiniBand가 양방향 통신을 지원하지 않기 때문이다",
        ],
    ),
    _q(
        slug="ai-interconnects-nvlink-rdma-power-cooling",
        qtype="mcq",
        level=2,
        prompt_ko="RDMA(InfiniBand / RoCEv2)가 일반 TCP/IP 소켓 통신보다 AI 클러스터 학습에서 압도적으로 유리한 이유는?",
        correct_answer="C",
        rubric=["OS 커널 및 CPU 복사 우회", "GPU HBM 직접 전송 저지연"],
        explanation_ko="GPUDirect RDMA는 OS 커널과 CPU 메모리를 거치지 않고 NIC가 원격 GPU HBM끼리 데이터를 직접 전송해 지연과 CPU 병목을 제거합니다.",
        options=[
            "A. 데이터 압축률이 100배이기 때문이다",
            "B. 무선 안테나를 쓰기 때문이다",
            "C. OS 커널과 CPU 메모리 복사를 우회해 NIC가 GPU 메모리 간 직접 초저지연 전송을 수행하기 때문이다",
            "D. 패킷 손실이 나도 자동으로 정답을 추측하기 때문이다",
        ],
    ),
    _q(
        slug="ai-interconnects-nvlink-rdma-power-cooling",
        qtype="calculation",
        level=3,
        prompt_ko="GB200 NVL72처럼 랙 1개에 1,200W TDP GPU 72개와 호스트/스위치 오버헤드 25%가 들어갈 때 랙 IT 소비전력(kW)은 약 얼마이며, 왜 공랭(Air Cooling)으로 식힐 수 없나요?",
        correct_answer="약 108 kW (72 × 1.2 kW × 1.25 = 108 kW, 랙 전체 ~120 kW). 공랭 한계(약 30~40 kW/랙)의 3배를 초과하므로 체적당 열용량이 공기의 ~3,500배인 직접 수랭(DLC)이 필수입니다.",
        rubric=["72 * 1.2kW * 1.25 = 108kW 계산", "공랭 한계 30~40kW 초과", "직접 수랭(DLC) 필수"],
        explanation_ko="고밀도 NVL72 랙은 100~120kW 이상을 소비하므로 냉각판(Cold Plate) 기반 직접 수랭 인프라가 필수 조건입니다.",
    ),
    _q(
        slug="ai-interconnects-nvlink-rdma-power-cooling",
        qtype="oral",
        level=4,
        prompt_ko="Meta Llama 3 클러스터처럼 RoCEv2 이더넷 기반 대형 AI 클러스터를 운영할 때 ECN/DCQCN 같은 무손실 혼잡 제어가 필수적인 이유를 설명하세요.",
        correct_answer="대규모 All-Reduce 집단 통신은 모든 GPU가 동기화되어 기다리는 배리어 구조이므로, 이더넷에서 미세한 패킷 드롭과 재전송 타임아웃만 생겨도 단일 스트래글러의 꼬리 지연(Tail Latency)이 수만 개 GPU 전체를 정지시키기 때문입니다.",
        rubric=["All-Reduce 동기화 배리어 특성", "패킷 드롭 시 Tail Latency 폭증", "ECN/PFC/DCQCN 무손실 혼잡 제어"],
        explanation_ko="집단 통신에서는 가장 느린 링크 하나가 전체 스텝 시간을 결정하므로 무손실·저꼬리지연 네트워크 튜닝이 MFU를 좌우합니다.",
    ),
]
