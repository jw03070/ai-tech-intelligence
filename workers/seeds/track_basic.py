"""LLM Basic (B1~B6) Curriculum Seeds: 6 Foundational Pre-Core Topics (12 Docs: Lv.1 + Lv.3, 24 Questions).

Topics:
B1. dl-neural-net-backpropagation
B2. word-embedding-tokenization-basics
B3. rnn-lstm-seq2seq-attention
B4. transformer-architecture-basics
B5. llm-training-objective-softmax-perplexity
B6. transformer-scaling-laws-basics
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
    # B1. dl-neural-net-backpropagation (Lv.1 + Lv.3)
    # =========================================================================
    _lv1(
        "dl-neural-net-backpropagation",
        "AI가 스스로 똑똑해지는 원리: 신경망과 오차역전파(Backpropagation)",
        "AI는 수많은 숫자 다이얼(가중치)로 이루어져 있으며, 틀린 오차를 뒤에서부터 거꾸로 추적해(오차역전파) 다이얼을 조금씩 돌려 정답에 가까워집니다.",
        "눈 감고 산 정상에서 가장 낮은 골짜기(오차 0)로 내려가기",
        "요리사가 새 레시피를 만들 때 간이 너무 짜면(오차 발생!), '아까 소금을 너무 많이 넣었구나' 하고 요리 과정을 거꾸로 되짚어 소금 양을 줄입니다. 딥러닝도 똑같습니다! 입력이 여러 층(뉴런)을 거쳐 답을 낸 뒤(순전파), 정답과 얼마나 틀렸는지 오차(Loss)를 계산합니다. 그다음 뒤에서 앞으로 거꾸로 돌아오며 각 숫자 다이얼이 오차에 얼마나 책임이 있는지 계산(오차역전파)해, 오차가 줄어드는 내리막 방향으로 수십억 개 다이얼을 단 1번에 조정합니다(경사하강법).",
        """flowchart LR
  I["입력 데이터"] --> F["1. 순전파: 여러 층을 통과해 예측값 출력"]
  F --> L["2. 오차 계산: 정답과 얼마나 틀렸는지(Loss) 측정"]
  L --> B["3. 오차역전파: 뒤에서 앞으로 책임 비율 계산"]
  B --> U["4. 경사하강법: 오차 줄이는 방향으로 가중치 수정"]
  U -.->|"수백만 번 반복"| F""",
        (
            "순전파는 문제를 푸는 과정이고, 오차역전파는 틀린 원인을 뒤에서 앞으로 추적하는 채점·복기 과정입니다.",
            "경사하강법은 안개 낀 산에서 발밑 경사를 느껴 가장 낮은 골짜기(최소 오차)로 한 걸음씩 내려가는 방법입니다.",
            "층이 100개 이상 깊어지면 신호가 사라지는데(기울기 소실), 지름길 통로(잔차 연결)를 뚫어 해결했습니다.",
        ),
        [
            ("가중치 찾기", "수억 개 숫자를 하나씩 대입 (수천 년 소요)", "오차역전파로 단 1회 역산에 100% 동시 계산"),
            ("활성화 함수", "직선만 겹치면 1층짜리와 똑같음", "ReLU·GELU로 구부려 복잡한 패턴 학습"),
            ("깊은 신경망", "50층 넘으면 앞쪽까지 오차 신호 소실", "잔차 연결(x + F(x)) 지름길로 100층+ 안정 학습"),
        ],
        [
            ("가중치 (Weight)", "신경망 내부의 수많은 조절 다이얼 숫자. 학습이란 이 다이얼을 최적값으로 맞추는 것"),
            ("오차역전파 (Backpropagation)", "최종 오차에 각 가중치가 미친 책임을 뒤에서 앞으로 거꾸로 계산하는 핵심 알고리즘"),
            ("경사하강법 (Gradient Descent)", "기울기(경사)를 보고 오차가 작아지는 내리막 방향으로 가중치를 조금씩 수정하는 최적화 방법"),
            ("활성화 함수 (ReLU/GELU)", "신경망 계산에 비선형 굴곡을 주어 복잡한 언어·그림 패턴을 표현할 수 있게 만드는 스위치"),
        ],
        "딥러닝의 심장인 신경망과 오차역전파를 쉽게 설명해 드립니다. 에이아이 머릿속에는 수십억 개의 숫자 다이얼인 가중치가 들어 있습니다. 먼저 입력을 넣어 답을 예측하고 정답과 얼마나 틀렸는지 오차를 잽니다. 그다음 요리사가 짠맛의 원인을 거꾸로 되짚듯, 뒤에서 앞으로 돌아오며 각 다이얼의 책임을 한 번에 계산하는 것이 오차역전파입니다. 마지막으로 오차가 줄어드는 내리막 방향으로 다이얼을 조금씩 돌리는 경사하강법을 수백만 번 반복하면 에이아이가 스스로 똑똑해집니다.",
        "Rumelhart, Hinton & Williams (Nature 1986) & 3Blue1Brown Deep Learning Ch.1-3",
        "https://www.nature.com/articles/323533a0",
    ),
    _lv3(
        "dl-neural-net-backpropagation",
        "오차역전파(Chain Rule), 기울기 소실, 활성화 함수(GELU/SwiGLU) & AdamW 원리",
        r"""## 1. 정량적 병목 분석: 왜 유한 차분 대신 역전파(Reverse-Mode Autodiff)인가?
파라미터 $P = 10^9$개(1B)인 신경망에서 각 가중치의 기울기를 수치 미분($\frac{\mathcal{L}(w_i+\epsilon)-\mathcal{L}(w_i)}{\epsilon}$)으로 구하려면 순전파를 $P+1$번, 즉 **10억 번** 반복해야 한다. 반면 **오차역전파(Reverse-Mode Automatic Differentiation)**는 순전파 1회 중 중간 활성화(Activation)를 캐싱해 두고 출력 스칼라 손실 $\mathcal{L}$에서 연쇄 법칙을 역방향 1회 적용하므로, 단 **약 2~3배의 순전파 비용($O(1)$ 패스)**으로 10억 개 전체 기울기를 동시에 구한다.

## 2. 연쇄 법칙, 기울기 소실 & 잔차 연결(Residual) 수식
선형 계층 $z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$ (shape: $a^{(l-1)} \in \mathbb{R}^{B \times d_{\text{in}}}$, $W^{(l)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$)와 비선형 활성화 $a^{(l)} = \sigma(z^{(l)})$에 대해 역전파는 다음 연쇄 법칙으로 전파된다.

$$
\delta^{(l)} = \frac{\partial \mathcal{L}}{\partial z^{(l)}} = \left((W^{(l+1)})^\top \delta^{(l+1)}\right) \odot \sigma'(z^{(l)}), \qquad \frac{\partial \mathcal{L}}{\partial W^{(l)}} = (\delta^{(l)})^\top a^{(l-1)}
$$

Sigmoid의 최대 도함수는 $\sigma'(0) = 0.25$이므로 20층만 쌓아도 기울기가 $0.25^{20} \approx 9 \times 10^{-13}$으로 붕괴하는 **Vanishing Gradient Failure Mode**가 발생한다. 이를 해결하기 위해 현대 트랜스포머는 **잔차 연결** $y = x + F(x)$ (역전파 시 $\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}$로 항등 고속도로 확보)와 **GELU / SwiGLU**, 그리고 모멘텀+적응형 스케일+분리된 가중치 감쇠를 결합한 **AdamW**를 사용한다.

## 3. From-Scratch 최소 구현: 순수 Python 스칼라 Autograd + 2층 MLP 역전파
```python
import math


class Value:
    # Minimal reverse-mode autograd engine (Karpathy micrograd style)
    def __init__(self, data: float, _children: tuple["Value", ...] = ()) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)

    def __add__(self, other: "Value") -> "Value":
        out = Value(self.data + other.data, (self, other))
        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other: "Value") -> "Value":
        out = Value(self.data * other.data, (self, other))
        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(max(0.0, self.data), (self,))
        def _backward() -> None:
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad
        out._backward = _backward
        return out

    def backward(self) -> None:
        topo: list[Value] = []
        visited: set[Value] = set()
        def build(v: Value) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


def demo_single_step_adam_vs_sgd(lr: float = 0.05) -> dict[str, float]:
    x, target = Value(2.0), Value(5.0)
    w, b = Value(0.8), Value(0.1)
    pred = (w * x + b).relu()
    diff = pred + Value(-target.data)
    loss = diff * diff
    loss.backward()
    w_updated = w.data - lr * w.grad
    return {"loss": round(loss.data, 4), "w_grad": round(w.grad, 4), "w_new": round(w_updated, 4)}
```
프로덕션에서는 `PyTorch` Autograd(`loss.backward()`, `torch.optim.AdamW`)가 이 연산 그래프를 GPU 텐서 커널로 병렬 실행하며, 대규모 LLM 학습에서는 `DeepSpeed` / FSDP와 결합해 활성화 메모리를 절감한다.

## 4. 활성화 함수 & 옵티마이저 비교표 & When NOT to Use
| 구성 요소 | 핵심 특징 | 장점 | 한계 / Failure Mode |
|---|---|---|---|
| **Sigmoid / Tanh** | 출력 `(0,1)` / `(-1,1)` 포화 | 확률 게이트(LSTM)에 적합 | 깊은 층에서 기울기 소실($0.25^L$) |
| **ReLU** | $\max(0, x)$ | 연산 초고속, 양수 영역 기울기 1 | 음수 영역 영구 사망(Dead ReLU) |
| **GELU / SwiGLU** | 부드러운 확률적 게이팅 | 현대 LLM(Llama/Qwen) 최고 성능 | FFN 파라미터/연산량 소폭 증가 |
| **SGD vs AdamW** | 1차 모멘트 vs 적응형 1·2차 모멘트 | AdamW는 트랜스포머 빠른 수렴 | AdamW 상태 메모리 8 bytes/param |

- **When NOT to Use (안티패턴)**: 깊은 트랜스포머 은닉층에 Sigmoid를 쓰거나 잔차 연결(Residual)을 빼면 10층 이상에서 학습이 완전히 멈춘다. 또한 AdamW에서 `weight_decay`를 Bias나 LayerNorm 파라미터에까지 무분별하게 걸면 학습 안정성이 떨어진다.
""",
        "오차역전파 심화 원리입니다. 파라미터가 십억 개인 신경망을 하나씩 미분하면 십억 번 계산해야 하지만, 역전파는 연쇄 법칙을 뒤에서 앞으로 한 번만 적용해 순전파의 두세 배 비용으로 모든 기울기를 동시에 구합니다. 이때 층이 깊어지면 기울기가 영에 수렴하는 소실 문제가 생기므로, 현대 모델은 렐루나 스와이글루 활성화 함수와 더불어 기울기가 그대로 통과하는 잔차 연결 지름길을 필수로 사용합니다.",
        [
            EvidenceSeed(
                claim_text="오차역전파(Backpropagation)는 출력 손실의 기울기를 연쇄 법칙으로 은닉층 가중치까지 효율적으로 전파하여 다층 신경망 학습을 가능하게 했다.",
                source_url="https://www.nature.com/articles/323533a0",
                source_locator="Rumelhart, Hinton & Williams (Nature 1986), Eq. (5)-(8)",
            ),
            EvidenceSeed(
                claim_text="잔차 연결(y = x + F(x))은 역전파 시 항등 기울기 경로를 보장하여 초심층 신경망의 기울기 소실과 열화 문제를 근본적으로 해결한다.",
                source_url="https://arxiv.org/abs/1512.03385",
                source_locator="He et al. (CVPR 2016, Deep Residual Learning), Section 3.1",
            ),
        ],
    ),
    # =========================================================================
    # B2. word-embedding-tokenization-basics (Lv.1 + Lv.3)
    # =========================================================================
    _lv1(
        "word-embedding-tokenization-basics",
        "글자를 숫자로 바꾸는 기술: 대표적인 토크나이징 5종과 단어 임베딩",
        "AI는 글자를 직접 못 읽으므로 문장을 '자주 나오는 글자 조각(서브워드 토큰)'으로 잘라 번호를 매기고, 뜻이 비슷한 단어끼리 가까운 좌표(임베딩)에 배치합니다.",
        "영어 사전 통째로 외우기 vs '접두사·어근 레고 블록(서브워드)' 조립하기",
        "문장을 숫자로 자르는 방법(토크나이징)은 크게 3세대로 발전했습니다. ① 단어 단위(띄어쓰기)는 신조어가 나오면 바로 '모르는 단어(OOV)' 에러가 납니다. ② 글자 1개씩 자르면 모르는 단어는 없지만 문장이 5배 길어져 느립니다. ③ 그래서 현대 AI는 **서브워드(BPE · WordPiece · Unigram)**를 씁니다! `unhappiness`를 `un` + `happi` + `ness`로 쪼개듯, 자주 붙어 다니는 조각만 사전에 3만~15만 개 담아 신조어도 거뜬히 읽고 문장 길이도 짧게 유지합니다.",
        """flowchart LR
  S["원본 문장: 'ChatGPT를 공부해요'"] --> W["단어 단위: 신조어 나오면 막힘 ❌"]
  S --> C["문자 단위: 문장이 너무 길어짐 ❌"]
  S --> SUB["서브워드 (BPE·WordPiece·Unigram): 자주 쓰는 조각으로 최적 분할 ✅"]
  SUB --> E["단어 임베딩: 뜻이 비슷한 토큰끼리 가까운 숫자 좌표로 배치"]""",
        (
            "BPE(GPT·Llama), WordPiece(BERT), Unigram/SentencePiece(T5·Gemma)가 대표적인 3대 서브워드 토크나이징입니다.",
            "BPE는 가장 자주 같이 붙어 나오는 글자 쌍부터 차근차근 합쳐(Bottom-up) 사전을 만드는 방식입니다.",
            "단어 번호를 단순 번호표(One-Hot)가 아니라 의미 좌표(임베딩)로 바꾸면 '왕 - 남자 + 여자 = 여왕' 같은 의미 계산이 가능해집니다.",
        ),
        [
            ("단어 단위 (Word)", "띄어쓰기로 분할 → 신조어 불가(OOV)", "옛 NLP 방식 (현대 LLM 미사용)"),
            ("BPE (GPT · Llama · Qwen)", "가장 자주 붙는 글자 쌍을 반복 병합", "단순·빠름 · 현대 생성 LLM 표준"),
            ("WordPiece (BERT)", "단순 빈도 대신 '합쳤을 때 문장 확률 상승폭' 기준", "인코더(BERT) 계열 대표"),
            ("Unigram / SentencePiece", "큰 사전에서 불필요한 조각을 확률로 덜어냄(Top-down)", "다국어·띄어쓰기 없는 언어에 강점"),
        ],
        [
            ("토크나이징 (Tokenization)", "사람의 문장을 AI가 처리할 수 있는 작은 조각(토큰)과 고유 ID 번호로 쪼개는 첫 관문"),
            ("OOV (Out-of-Vocabulary)", "사전에 없는 신조어나 오타가 나왔을 때 AI가 인식하지 못하고 `[UNK]`로 뭉개지는 문제"),
            ("BPE (Byte-Pair Encoding)", "데이터에서 가장 자주 연속 등장하는 글자 쌍을 하나씩 합쳐 서브워드 사전을 만드는 대표 기법"),
            ("임베딩 (Word Embedding)", "단어 ID를 수백~수천 차원 숫자 좌표로 바꿔, 비슷한 의미의 단어가 서로 가까워지게 표현한 벡터"),
        ],
        "에이아이가 사람의 글을 숫자로 바꾸는 대표적인 토크나이징 방법과 임베딩 기초입니다. 띄어쓰기 단어 단위는 신조어에 약하고, 한 글자씩 자르면 문장이 너무 길어집니다. 그래서 현대 에이아이는 자주 나오는 조각만 모아 조립하는 서브워드 방식을 씁니다. 가장 자주 붙는 글자 쌍을 합치는 비피이는 지피티와 라마의 표준이고, 확률 상승폭을 보는 워드피스는 버트에, 큰 사전에서 덜어내는 유니그램은 다국어 모델에 널리 쓰입니다. 이렇게 나눈 토큰을 의미 좌표로 바꾼 것이 임베딩입니다.",
        "Sennrich et al. (ACL 2016, BPE) & Mikolov et al. (Word2Vec)",
        "https://arxiv.org/abs/1508.07909",
    ),
    _lv3(
        "word-embedding-tokenization-basics",
        "서브워드 토크나이징 알고리즘(BPE · WordPiece · Unigram) & 밀집 임베딩 행렬 원리",
        r"""## 1. 정량적 병목 분석: 어휘 크기 $V$, 임베딩 메모리 및 OOV 해결
단어 단위 사전을 쓰면 다국어·굴절어(한국어 조사·어미)에서 어휘 크기 $V > 2,000,000$으로 폭증하며, 임베딩 행렬 $E \in \mathbb{R}^{V \times d}$ ($d=4096$, BF16)만으로 **$16\text{ GB}$ 이상**을 소모한다. 반면 문자 단위는 $V \approx 256$이지만 평균 시퀀스 길이 $S$가 4~5배 길어져 어텐션 비용 $O(S^2)$가 **16~25배** 폭증한다. Byte-level BPE($V \approx 32\text{K}\sim 152\text{K}$)는 UTF-8 바이트 256개를 기저로 깔아 **OOV 0%**를 달성하면서 시퀀스 압축률을 극대화한다.

## 2. BPE vs WordPiece 병합 점수 & 임베딩 Lookup 정식화
토큰 ID 시퀀스 $x = (t_1, \dots, t_S)$에 대해 임베딩 층은 원-핫 벡터 $o_i \in \{0,1\}^V$와 행렬 $E \in \mathbb{R}^{V \times d}$의 곱(실제 구현은 $O(1)$ 행 인덱싱)으로 텐서 shape `[B, S, d]`를 출력한다.

$$
\text{Score}_{\text{BPE}}(a, b) = \text{freq}(a, b), \qquad \text{Score}_{\text{WordPiece}}(a, b) = \frac{\text{freq}(a, b)}{\text{freq}(a) \cdot \text{freq}(b)}
$$

Unigram LM은 초기 대형 어휘 집합에서 각 토큰 $x_k$를 제거했을 때 코퍼스 로그 우도 $\sum_s \log P(s)$ 감소량이 가장 작은 하위 10~20% 토큰을 반복 제거하며 Viterbi 알고리즘으로 최적 분할을 찾는다. Failure Mode는 **희귀 유니코드/숫자 분할 불일치**와 **Byte-level 미적용 시 `[UNK]` 손실**이다.

## 3. From-Scratch 최소 구현: Byte-Pair Encoding (BPE) 학습 + 인코더
```python
from collections import Counter


def train_bpe_merges(
    corpus_words: list[str], num_merges: int = 10
) -> list[tuple[str, str]]:
    # Bottom-up BPE merge training on word frequency table
    vocab: dict[tuple[str, ...], int] = Counter(
        tuple(list(w) + ["</w>"]) for w in corpus_words
    )
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for symbols, freq in vocab.items():
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += freq
        if not pair_counts:
            break
        best_pair, best_freq = pair_counts.most_common(1)[0]
        if best_freq < 2:
            break
        merges.append(best_pair)
        new_vocab: dict[tuple[str, ...], int] = {}
        merged_tok = best_pair[0] + best_pair[1]
        for symbols, freq in vocab.items():
            out: list[str] = []
            idx = 0
            while idx < len(symbols):
                if idx < len(symbols) - 1 and (symbols[idx], symbols[idx + 1]) == best_pair:
                    out.append(merged_tok)
                    idx += 2
                else:
                    out.append(symbols[idx])
                    idx += 1
            new_vocab[tuple(out)] = freq
        vocab = new_vocab
    return merges


def encode_with_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        next_sym: list[str] = []
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                next_sym.append(a + b)
                i += 2
            else:
                next_sym.append(symbols[i])
                i += 1
        symbols = next_sym
    return symbols
```
프로덕션에서는 `HuggingFace` `tokenizers`(Rust 초고속 BPE/WordPiece/Unigram), OpenAI `tiktoken`, Google `SentencePiece`를 사용하고, `PyTorch` `nn.Embedding(vocab_size, d_model)`로 학습 가능한 밀집 임베딩 벡터를 매핑한다.

## 4. 토크나이징 기법 비교표 & When NOT to Use
| 기법 | 구축 방향 | 병합/선택 기준 | 대표 모델 | 특징 |
|---|---|---|---|---|
| **Word / Whitespace** | 고정 사전 | 공백 분리 | 초기 통계 NLP | OOV 심각, 한국어 교착어 불가 |
| **Byte-level BPE** | Bottom-up | 쌍 빈도 최대 | GPT-4, Llama-3, Qwen | OOV 0%, 단순·고속 |
| **WordPiece** | Bottom-up | 우도 비율(PMI 유사) | BERT, DistilBERT | 희귀 접사 결합 정교 |
| **Unigram (SentencePiece)** | Top-down | 코퍼스 확률 최대화 | T5, Gemma, XLNet | 공백까지 토큰화, 다국어 강점 |

- **When NOT to Use (안티패턴)**: 한국어·코드 비중이 높은 도메인 모델에 영어 전용 소형 BPE 어휘(32K)를 그대로 쓰면 한국어 토큰 수(Fertility)가 2~3배 늘어 학습·서빙 비용과 지연이 폭증한다.
""",
        "서브워드 토크나이징 심화 원리입니다. 단어 단위는 어휘 크기가 수백만 개로 커져 임베딩 메모리가 폭발하고, 문자 단위는 문장이 다섯 배 길어져 어텐션 연산이 스물다섯 배 늘어납니다. 바이트 레벨 비피이는 이백오십육 개 바이트를 바닥에 깔아 미등록 단어 문제를 완전히 없애면서 자주 나오는 조각을 반복 병합해 최적 압축률을 얻습니다. 워드피스는 단순 빈도 대신 확률 상승 비율로, 유니그램은 큰 사전에서 손실이 적은 조각을 덜어내는 방식으로 동작합니다.",
        [
            EvidenceSeed(
                claim_text="BPE(Byte-Pair Encoding) 기반 서브워드 분할은 고정 어휘 크기 안에서 미등록 단어(OOV)와 희귀 복합어를 효과적으로 번역·표현한다.",
                source_url="https://arxiv.org/abs/1508.07909",
                source_locator="Sennrich et al. (ACL 2016, Neural Machine Translation of Rare Words with Subword Units), Section 3.2",
            ),
            EvidenceSeed(
                claim_text="SentencePiece(Unigram LM)는 언어별 사전 띄어쓰기 규칙 없이 원시 유니코드 스트림을 직접 무손실(Lossless) 서브워드 분할한다.",
                source_url="https://arxiv.org/abs/1808.06226",
                source_locator="Kudo & Richardson (EMNLP 2018, SentencePiece), Section 2-3",
            ),
        ],
    ),
    # =========================================================================
    # B3. rnn-lstm-seq2seq-attention (Lv.1 + Lv.3)
    # =========================================================================
    _lv1(
        "rnn-lstm-seq2seq-attention",
        "트랜스포머의 어머니: RNN · LSTM에서 Seq2Seq와 어텐션(Attention)의 탄생까지",
        "문장을 앞에서부터 한 단어씩 외우던 RNN·Seq2Seq가 긴 문장 앞부분을 까먹는 한계에 부딪히자, 번역할 때마다 원문의 필요한 단어만 콕 집어 다시 보는 '어텐션'이 탄생했습니다.",
        "'고요 속의 외침(RNN)'과 '책 덮고 통번역(Seq2Seq)'에서 '원문 보며 번역(Attention)'으로!",
        "트랜스포머 이전에는 RNN과 LSTM이 글을 읽었습니다. RNN은 문장을 앞에서부터 1단어씩 읽으며 머릿속 메모장(은닉 상태)에 계속 덮어쓰는 방식이라, 문장이 30단어만 넘어가도 맨 앞 주어를 까먹었습니다. 이를 고치려 나온 Seq2Seq 번역기도 원문 전체를 '작은 상자 1개(고정 문맥 벡터)'에 다 구겨 넣은 뒤 번역하게 했더니 긴 문장에서 번역 정확도가 50% 이하로 뚝 떨어졌습니다. 이때 혁명이 일어났습니다! **어텐션(Attention)**은 원문을 덮어 두지 않고, 번역 단어를 하나 쓸 때마다 원문 단어 중 가장 관련 깊은 단어에 스포트라이트(가중치)를 비춰 직접 참고하게 만들었습니다.",
        """flowchart LR
  R["1세대 RNN/LSTM: 1단어씩 순차 읽기 (앞부분 망각 · 병렬 불가)"] --> S["2세대 Seq2Seq: 문장 전체를 작은 상자 1개에 압축 (긴 문장 병목!)"]
  S --> A["3세대 Seq2Seq + Attention: 번역할 때마다 원문 중요 단어에 스포트라이트 💡"]
  A --> T["4세대 Transformer: '순차(RNN) 빼고 어텐션만 쓰자!'"]""",
        (
            "RNN은 1단어씩 순서대로 읽어야 해서 GPU의 병렬 계산 능력을 활용하지 못하고 긴 문장에서 앞부분을 잊습니다.",
            "LSTM은 '기억할 건 남기고 잊을 건 버리는 3개 게이트'로 기억력을 늘렸지만 여전히 순차 처리 한계가 남았습니다.",
            "어텐션(2014년 Bahdanau)은 고정 크기 요약 상자 병목을 깨고, 출력마다 입력의 핵심 위치를 직접 연결해 트랜스포머의 토대가 되었습니다.",
        ),
        [
            ("RNN", "단어 1개씩 순차 처리, 짧은 기억", "10~20단어 넘으면 앞부분 망각(기울기 소실)"),
            ("LSTM / GRU", "망각·입력·출력 게이트로 기억 통로 추가", "중간 길이 문장은 해결, 그러나 여전히 순차라 느림"),
            ("Seq2Seq (고정 벡터)", "인코더 마지막 상태 1개만 디코더에 전달", "문장이 길어질수록 정보 손실 급증"),
            ("Seq2Seq + Attention", "디코더 매 스텝마다 인코더 모든 단어 가중 참조", "긴 문장 번역 BLEU 점수 대폭 향상 → 트랜스포머 직결"),
        ],
        [
            ("RNN (순환 신경망)", "이전 단어의 기억을 다음 단어로 넘기며 문장을 순서대로 읽는 고전 신경망"),
            ("LSTM", "RNN의 건망증을 줄이기 위해 '무엇을 기억하고 잊을지' 조절하는 메모리 게이트를 추가한 구조"),
            ("Seq2Seq", "입력 문장을 읽는 인코더와 출력 문장을 쓰는 디코더를 이어 붙여 번역·요약을 수행하는 구조"),
            ("어텐션 (Attention)", "답을 만들 때 입력 문장의 모든 단어 중 지금 가장 중요한 단어에 높은 가중치를 주어 집중하는 기술"),
        ],
        "트랜스포머가 왜 탄생했는지 알기 위해 꼭 알아야 할 알엔엔, 시퀀스 투 시퀀스, 그리고 어텐션 이야기입니다. 옛날 알엔엔은 글을 한 단어씩 순서대로 읽으며 메모장을 덮어썼기 때문에 문장이 길어지면 앞부분을 금방 까먹고, 지피유로 병렬 학습도 불가능했습니다. 번역기인 시퀀스 투 시퀀스도 긴 문장을 작은 요약 상자 하나에 다 구겨 넣느라 정보 손실이 심했습니다. 이를 깨기 위해 등장한 어텐션은 단어를 번역할 때마다 원문에서 지금 꼭 필요한 단어에 스포트라이트를 비춰 직접 참고하게 했고, 여기서 순차 구조만 빼낸 것이 바로 트랜스포머입니다.",
        "Sutskever et al. (NeurIPS 2014, Seq2Seq) & Bahdanau et al. (ICLR 2015, Attention)",
        "https://arxiv.org/abs/1409.0473",
    ),
    _lv3(
        "rnn-lstm-seq2seq-attention",
        "RNN/LSTM 게이트, Seq2Seq 정보 병목과 Bahdanau/Luong 어텐션 수식·구현",
        r"""## 1. 정량적 병목 분석: 순차 의존성 $O(S)$와 고정 문맥 벡터 붕괴
RNN은 시점 $t$의 은닉 상태 $h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t)$가 $h_{t-1}$에 직렬 의존하므로 시퀀스 길이 $S=2,048$에서 **병렬화 경로 깊이가 $O(S)$**(2,048단계 직렬 대기)에 달해 GPU 활용률이 10% 미만으로 추락한다. 또한 Bahdanau et al.(2015) 실증에서 어텐션 없는 Seq2Seq는 고정 크기 벡터 $c = h_T \in \mathbb{R}^{1000}$의 정보 병목 때문에 문장 길이가 **30단어를 넘어가면 BLEU 번역 점수가 30 → 15 이하로 급락**했다.

## 2. LSTM 셀 상태 및 Bahdanau/Luong 어텐션 정식화
LSTM은 덧셈 경로 셀 상태 $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$로 기울기 소실을 완화한다. Seq2Seq + 어텐션은 인코더 모든 은닉 상태 $H = [h_1, \dots, h_T] \in \mathbb{R}^{B \times T \times d}$에 대해 디코더 상태 $s_i \in \mathbb{R}^{B \times d}$와의 유사도 점수 $e_{ij}$를 계산해 동적 문맥 벡터 $c_i$를 생성한다.

$$
e_{ij} = \begin{cases} v^\top \tanh(W_s s_i + W_h h_j) & \text{(Bahdanau Additive)} \\ s_i^\top W_a h_j & \text{(Luong Multiplicative)} \end{cases}, \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^T \exp(e_{ik})}, \qquad c_i = \sum_{j=1}^T \alpha_{ij} h_j
$$

어텐션은 임의의 입력 위치 $j$와 출력 위치 $i$ 사이의 최단 경로 길이를 $O(T)$에서 **$O(1)$**로 단축시켜 장거리 의존성 소실 Failure Mode를 깨뜨렸다.

## 3. From-Scratch 최소 구현: Seq2Seq Encoder-Decoder + Luong Dot-Product Attention
```python
import math


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(scores: list[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def luong_attention_step(
    decoder_state: list[float],
    encoder_states: list[list[float]],
) -> tuple[list[float], list[float]]:
    # Computes dynamic context vector c_i (shape [d]) and alignment weights alpha (shape [T])
    dim = len(decoder_state)
    scale = math.sqrt(dim)
    raw_scores = [dot(decoder_state, h_j) / scale for h_j in encoder_states]
    alphas = softmax(raw_scores)
    context = [0.0] * dim
    for alpha_j, h_j in zip(alphas, encoder_states):
        for k in range(dim):
            context[k] += alpha_j * h_j[k]
    return context, alphas


def rnn_step_vanishing_demo(steps: int = 30, weight_spectral_norm: float = 0.85) -> dict[str, float]:
    # Demonstrates exponential gradient decay along pure RNN recurrent chain O(T)
    grad_signal = 1.0
    for _ in range(steps):
        grad_signal *= weight_spectral_norm
    return {
        "steps": float(steps),
        "remaining_gradient_ratio": round(grad_signal, 6),
        "attention_direct_path_hops": 1.0,
    }
```
프로덕션에서는 `PyTorch` `nn.LSTM` + `F.scaled_dot_product_attention`으로 구현되며, 여기서 순환층(`nn.LSTM`)을 완전히 제거하고 입력 시퀀스 내부끼리 어텐션을 적용(Self-Attention)한 것이 `Transformers` 아키텍처다.

## 4. 순차 모델 진화 비교표 & When NOT to Use
| 아키텍처 | 병렬 학습 가능 | 장거리 경로 길이 | 추론 메모리 (길이 $N$) | 대표 용도 |
|---|---|---|---|---|
| **Vanilla RNN** | 불가 ($O(N)$ 직렬) | $O(N)$ (심각한 망각) | $O(1)$ | 교육용 기초 |
| **LSTM / GRU** | 불가 ($O(N)$ 직렬) | $O(N)$ (게이트 완화) | $O(1)$ | 저전력 초경량 시계열·센서 |
| **Seq2Seq + Attention** | 불가 (RNN 잔존) | **$O(1)$ (어텐션 단축)** | $O(N)$ | 트랜스포머 직전 과도기 번역 |
| **Transformer** | **완전 병렬 ($O(1)$ 깊이)** | **$O(1)$** | $O(N)$ KV 캐시 | 현대 LLM 표준 |

- **When NOT to Use (안티패턴)**: 대규모 언어 모델 사전학습이나 수천 토큰 문맥 처리에 RNN/LSTM 기반 Seq2Seq를 채택하면 GPU 병렬 학습 속도가 트랜스포머 대비 수십 배 느려져 스케일링이 불가능하다.
""",
        "알엔엔과 시퀀스 투 시퀀스, 어텐션의 심화 원리입니다. 알엔엔은 이전 시점 계산이 끝나야 다음 시점을 계산하는 직렬 의존성 때문에 지피유 병렬화가 불가능하고, 고정 크기 문맥 벡터에 문장 전체를 압축하는 시퀀스 투 시퀀스는 서른 단어 이상에서 번역 품질이 급락했습니다. 바다나우와 루옹 어텐션은 디코더가 매 스텝 인코더의 모든 은닉 상태를 가중합으로 직접 참조하게 하여 장거리 경로 길이를 일 단계로 줄였고, 이것이 트랜스포머 탄생의 결정적 계기가 되었습니다.",
        [
            EvidenceSeed(
                claim_text="Bahdanau Attention은 고정 길이 문맥 벡터 대신 디코더 매 스텝마다 소스 문장의 관련 위치에 동적 가중치를 부여해 30단어 이상 장문 번역 붕괴를 해결했다.",
                source_url="https://arxiv.org/abs/1409.0473",
                source_locator="Bahdanau, Cho & Bengio (ICLR 2015), Section 3.1, Eq. (5)-(6), Fig. 2",
            ),
            EvidenceSeed(
                claim_text="Luong Multiplicative Attention은 가산형 대신 내적(Dot-product) 유사도로 어텐션 계산 효율을 높여 이후 트랜스포머 Scaled Dot-Product의 직접 원형이 되었다.",
                source_url="https://arxiv.org/abs/1508.04025",
                source_locator="Luong et al. (EMNLP 2015, Effective Approaches to Attention-based NMT), Section 3.1",
            ),
        ],
    ),
    # =========================================================================
    # B4. transformer-architecture-basics (Lv.1 + Lv.3)
    # =========================================================================
    _lv1(
        "transformer-architecture-basics",
        "현대 AI의 심장, 트랜스포머(Transformer) 완전 기초: Self-Attention과 Q·K·V",
        "문장 속 모든 단어가 순서대로 기다리지 않고 한꺼번에 서로를 바라보며(Self-Attention) 문맥을 이해하는, ChatGPT·Claude·Gemini의 공통 두뇌 설계도입니다.",
        "도서관 검색(Q·K·V)을 여러 전문가(Multi-Head)가 동시에 수행하는 원탁 회의",
        "2017년 구글 논문 *'Attention Is All You Need'*는 느린 RNN을 과감히 버리고 문장 전체를 한 번에 처리하는 **트랜스포머**를 발표했습니다. 핵심 부품은 **Q·K·V (Self-Attention)**입니다! 도서관에서 책을 찾을 때 ① 내가 찾는 검색어(**Query**), ② 책등의 제목표(**Key**), ③ 책 속의 진짜 내용(**Value**)을 대조하듯, 문장 속 '그것(it)'이라는 단어가 '강아지'인지 '공'인지 모든 단어와 동시에 대조해 뜻을 파악합니다. 이때 여러 시선(문법·의미·감정 등 **Multi-Head**)으로 동시에 보고, 순서 감각(**위치 인코딩**)을 더해 문맥을 완벽히 이해합니다.",
        """flowchart TD
  IN["토큰 + 위치 인코딩 (단어 순서 이름표 부착)"] --> SA["Self-Attention (Q·K·V): 문장 내 모든 단어가 서로 관계 계산"]
  SA --> MH["Multi-Head: 8~128개 시선으로 문법·의미·지시대명사 동시 파악"]
  MH --> RN["잔차 연결(Add) + 정규화(Norm): 안정적 신호 전달"]
  RN --> FFN["FFN(지식 저장고): 각 단어의 깊은 의미 정리 → N층 반복"]""",
        (
            "Self-Attention은 문장 내 모든 단어가 서로를 동시에 참조하므로 GPU로 초고속 병렬 학습이 가능합니다(속도 10배+).",
            "Q(질문)·K(제목표)·V(내용) 3가지 역할로 관련 높은 단어의 정보를 가중합해 문맥을 업데이트합니다.",
            "트랜스포머 자체는 단어 순서를 모르기 때문에 반드시 위치 인코딩(Positional Encoding / RoPE)을 더해 주어야 합니다.",
        ),
        [
            ("인코더 전용 (BERT)", "문장 앞뒤를 양방향으로 모두 봄", "문장 분류, 검색 임베딩, 리랭커에 강점"),
            ("디코더 전용 (GPT·Llama·Claude)", "앞 단어만 보고 다음 단어 생성", "대화·코딩·추론 등 현대 LLM의 주류 표준"),
            ("인코더-디코더 (T5)", "읽는 부분과 쓰는 부분 분리", "번역·요약 등 입력-출력 변환에 특화"),
        ],
        [
            ("Self-Attention", "문장 속 단어들이 자기 문장 안의 다른 모든 단어들과 관련도를 직접 계산해 문맥을 잡는 핵심 메커니즘"),
            ("Q / K / V (Query·Key·Value)", "찾고 싶은 질문(Q), 각 단어의 검색 라벨(K), 실제로 꺼내 올 의미 정보(V) 3가지 벡터"),
            ("Multi-Head Attention", "하나의 시선이 아니라 여러 개의 독립된 어텐션 시선(헤드)으로 문법·주어·뉘앙스를 동시에 관찰하는 구조"),
            ("위치 인코딩", "병렬로 들어오는 단어들에게 '1번째, 2번째, 3번째' 순서 정보를 숫자로 새겨 주는 장치"),
        ],
        "챗지피티와 제미나이 같은 모든 현대 에이아이의 공통 두뇌인 트랜스포머의 기초입니다. 트랜스포머는 느린 알엔엔을 버리고 문장 속 모든 단어가 원탁 회의처럼 서로를 한꺼번에 바라보는 셀프 어텐션을 도입했습니다. 도서관에서 검색어인 쿼리, 책 제목표인 키, 책 내용인 밸류를 대조해 원하는 정보를 꺼내듯, 문장 안의 대명사가 무엇을 가리키는지 여러 시선인 멀티헤드로 동시에 파악하고, 위치 인코딩으로 순서를 알려 주며, 지식 저장고인 에프에프엔 층을 수십 번 쌓아 깊은 지능을 만들어 냅니다.",
        "Vaswani et al. (NeurIPS 2017, Attention Is All You Need) & 3Blue1Brown Ch.5-6",
        "https://arxiv.org/abs/1706.03762",
    ),
    _lv3(
        "transformer-architecture-basics",
        "트랜스포머 내부 구조: Scaled Dot-Product Q/K/V, Multi-Head, Pre-Norm & BERT vs GPT",
        r"""## 1. 정량적 병목 분석: $\frac{1}{\sqrt{d_k}}$ 스케일링의 수학적 필연성 & $O(N^2)$ 복잡도
독립 표준정규분포 $q, k \sim \mathcal{N}(0, 1)^{d_k}$의 내적 $q^\top k = \sum_{i=1}^{d_k} q_i k_i$는 분산이 $\mathrm{Var}(q^\top k) = d_k$로 커진다. 헤드 차원 $d_k = 128$일 때 내적 표준편차가 $\sqrt{128} \approx 11.3$에 달해 Softmax 입력이 포화(Saturation)되고 기울기가 0으로 붕괴한다. 이를 $\sqrt{d_k}$로 나누어 분산을 **1.0**으로 고정한 것이 Scaled Dot-Product Attention이다. 한편 시퀀스 길이 $N$에서 어텐션 행렬 $QK^\top$의 계산·메모리 복잡도는 $O(N^2)$이므로 장문($N=128\text{K}$)에서 다음 단계인 `LLM Core`(GQA/MLA/FlashAttention) 최적화가 필수가 된다.

## 2. Multi-Head Self-Attention & Pre-Norm 트랜스포머 블록 수식
입력 텐서 $X \in \mathbb{R}^{B \times S \times d_{\text{model}}}$을 $H$개 헤드($d_k = d_{\text{model}} / H$)로 투영해 shape `[B, H, S, d_k]`로 병렬 계산한다.

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V, \qquad \text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W^O
$$

현대 LLM은 2017년 원논문의 **Post-Norm**($\text{LN}(x + F(x))$) 대신 역전파 잔차 경로를 방해하지 않는 **Pre-Norm**($x + F(\text{RMSNorm}(x))$)을 채택해 Warmup 민감도와 심층 학습 발산 Failure Mode를 해결했다.

## 3. From-Scratch 최소 구현: Multi-Head Scaled Dot-Product Self-Attention (Pure Python)
```python
import math


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        for k in range(inner):
            aik = a[i][k]
            for j in range(cols):
                out[i][j] += aik * b[k][j]
    return out


def transpose(m: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*m)]


def row_softmax(mat: list[list[float]]) -> list[list[float]]:
    res: list[list[float]] = []
    for row in mat:
        mx = max(row)
        exps = [math.exp(v - mx) for v in row]
        s = sum(exps)
        res.append([e / s for e in exps])
    return res


def scaled_dot_product_attention(
    q: list[list[float]],
    k: list[list[float]],
    v: list[list[float]],
    causal: bool = True,
) -> tuple[list[list[float]], list[list[float]]]:
    # q, k, v shape: [S, d_k]
    seq_len, d_k = len(q), len(q[0])
    scale = math.sqrt(d_k)
    scores = matmul(q, transpose(k))
    for i in range(seq_len):
        for j in range(seq_len):
            scores[i][j] /= scale
            if causal and j > i:
                scores[i][j] = -1e9
    weights = row_softmax(scores)
    output = matmul(weights, v)
    return output, weights
```
프로덕션에서는 `PyTorch` `F.scaled_dot_product_attention(..., is_causal=True)`가 내부적으로 `FlashAttention` 커널을 호출하며, `Transformers` 라이브러리의 Llama/Qwen/Gemma 블록이 `Pre-RMSNorm + MHA/GQA + RoPE + SwiGLU FFN` 조합으로 구현되어 있다.

## 4. 트랜스포머 3대 아키텍처 비교표 & When NOT to Use
| 유형 | 어텐션 마스크 | 대표 모델 | 핵심 강점 |
|---|---|---|---|
| **Encoder-Only** | 양방향(Bidirectional) | BERT, BGE, ColBERT | 분류·임베딩·리랭킹 표현력 최상 |
| **Decoder-Only** | 단방향(Causal Mask) | GPT, Claude, Llama, Qwen | 범용 생성·추론·In-Context Learning 최강 |
| **Encoder-Decoder** | 양방향 인코더 + Causal 디코더 | T5, Whisper | 번역·음성인식 등 고정 시퀀스 변환 |

- **When NOT to Use (안티패턴)**: 문서 검색 임베딩·리랭커처럼 양방향 문맥 집약이 필요한 작업에 대조 학습 없는 순수 Causal Decoder 출력을 그대로 쓰거나, 100층+ 대형 모델에 2017년식 Post-LayerNorm을 쓰면 기울기 불안정으로 학습이 무너진다.
""",
        "트랜스포머 아키텍처 심화 원리입니다. 쿼리와 키의 내적은 헤드 차원이 커질수록 분산이 커져 소프트맥스가 포화되고 기울기가 사라지므로, 반드시 루트 디케이로 나누어 분산을 일로 맞춰 주어야 합니다. 또한 현대 대형 언어 모델은 이천십칠년 원논문의 포스트 노름 대신 잔차 통로를 방해하지 않는 프리 알엠에스노름을 쓰고, 인코더는 검색 임베딩에, 디코더 단독 구조는 범용 생성과 추론의 표준으로 자리 잡았습니다.",
        [
            EvidenceSeed(
                claim_text="Scaled Dot-Product Attention(1/sqrt(d_k))과 Multi-Head Attention만으로 RNN·CNN 없이 번역 SOTA와 압도적 병렬 학습 효율을 달성했다.",
                source_url="https://arxiv.org/abs/1706.03762",
                source_locator="Vaswani et al. (NeurIPS 2017, Attention Is All You Need), Section 3.2, Eq. (1)",
            ),
            EvidenceSeed(
                claim_text="Pre-LayerNorm 트랜스포머는 출력층의 기대 기울기 크기가 잘 제어되어 Post-LN 대비 Warmup 없이도 심층 학습 안정성이 크게 높다.",
                source_url="https://arxiv.org/abs/2002.04745",
                source_locator="Xiong et al. (ICML 2020, On Layer Normalization in the Transformer Architecture), Section 3",
            ),
        ],
    ),
    # =========================================================================
    # B5. llm-training-objective-softmax-perplexity (Lv.1 + Lv.3)
    # =========================================================================
    _lv1(
        "llm-training-objective-softmax-perplexity",
        "AI는 어떻게 '다음 단어 맞히기'만으로 천재가 될까? (Causal Mask · Perplexity)",
        "LLM은 미래 단어를 가림판(Causal Mask)으로 숨긴 채 '다음에 올 단어 1개 맞히기'를 수조 번 연습하며, 그 과정에서 세상의 지식·문법·논리를 스스로 압축해 배웁니다.",
        "정답지 아랫줄을 종이로 가리고 빈칸 맞히기(다음 단어 예측) 1조 번 풀기",
        "놀랍게도 ChatGPT나 Claude의 사전학습 목표는 단 하나, **'지금까지 나온 글 다음에 올 단어 맞히기'**입니다! 예를 들어 `'대한민국의 수도는 ___'` 다음에 `'서울'`을 높은 확률로 맞히려면 지리를 알아야 하고, `'3 + 5 = ___'` 다음에 `'8'`을 맞히려면 산수를 배워야 합니다. 학습할 때는 미래 정답을 컨닝하지 못하게 삼각형 가림판(**Causal Mask**)을 덮어 두고 문장의 모든 위치를 한꺼번에 병렬로 채점합니다. 이때 AI가 얼마나 헷갈리는지 보여 주는 성적표가 바로 **Perplexity(혼란도)**입니다.",
        """flowchart LR
  IN["문장: '오늘 날씨가 정말 좋다'"] --> CM["삼각형 가림판(Causal Mask): 미래 단어 컨닝 차단"]
  CM --> PR["모든 자리에서 동시에 다음 단어 확률 예측 (병렬 학습!)"]
  PR --> CE["Cross-Entropy 채점: 정답 확률이 낮을수록 큰 벌점(Loss)"]
  CE --> PP["Perplexity 성적표: 숫자가 1에 가까울수록 덜 헷갈리는 똑똑한 AI"]""",
        (
            "다음 단어 예측(Next-Token Prediction)을 수조 개 문장에서 완벽히 해내려면 결국 문법·지식·추론까지 다 깨우쳐야 합니다.",
            "학습 시에는 Causal Mask와 Teacher Forcing 덕분에 1,000단어 문장의 1,000개 문제를 1번에 병렬 채점합니다.",
            "Perplexity가 10이라면 AI가 다음 단어를 고를 때 평균 '10개 보기 중 고민하는 수준'이라는 직관적 뜻입니다.",
        ),
        [
            ("학습 시 (Training)", "정답 문장 전체를 넣고 Causal Mask로 가림", "1,000개 자리를 1번에 병렬 채점 (초고속)"),
            ("생성 시 (Inference)", "미래 정답이 없으므로 1글자씩 이어 쓰기", "자기회귀(Autoregressive) 순차 생성"),
            ("Perplexity 점수", "높음(예: 100) → 100개 중 찍는 수준", "낮음(예: 3~5) → 다음 단어를 아주 정확히 예측"),
        ],
        [
            ("다음 토큰 예측 (NTP)", "앞 문맥을 보고 바로 다음에 올 토큰 1개의 확률을 맞히는 LLM의 근본 학습 과제"),
            ("Causal Mask (인과 마스크)", "학습할 때 AI가 뒤쪽에 나오는 미래 정답 단어를 미리 훔쳐보지 못하게 가리는 삼각형 가림판"),
            ("Cross-Entropy 손실", "AI가 진짜 정답 단어에 준 확률이 100%에 가까우면 벌점 0, 낮으면 큰 벌점을 매기는 채점 공식"),
            ("Perplexity (혼란도)", "AI가 다음 단어를 예측할 때 평균 몇 개의 후보 사이에서 망설이는지 보여 주는 핵심 성적표"),
        ],
        "에이아이가 어떻게 단순한 다음 단어 맞히기만으로 천재가 되는지 설명해 드립니다. 대한민국의 수도는 다음에 서울을 맞히려면 지리를 알아야 하고, 코딩 에러 다음 줄을 맞히려면 프로그래밍 논리를 깨우쳐야 합니다. 학습할 때는 미래 단어를 삼각형 가림판인 코절 마스크로 숨겨 컨닝을 막고, 문장의 모든 자리에서 동시에 다음 단어를 채점합니다. 이때 에이아이가 평균 몇 개의 후보 사이에서 헷갈리는지 알려 주는 지표가 바로 퍼플렉시티입니다.",
        "Radford et al. (GPT-1/GPT-2) & Bengio et al. (JMLR 2003, Neural Probabilistic LM)",
        "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf",
    ),
    _lv3(
        "llm-training-objective-softmax-perplexity",
        "자기회귀 우도(CLM), Causal Mask 병렬 Teacher Forcing, Cross-Entropy & Perplexity 수학",
        r"""## 1. 정량적 병목 분석: 왜 학습은 병렬인데 생성(Decode)은 100배 느린가?
시퀀스 길이 $S = 4,096$ 문장을 학습할 때 **Teacher Forcing + 상삼각 Causal Mask**를 적용하면 $S-1 = 4,095$개의 다음 토큰 예측 손실을 단 **1회의 Forward 패스**(행렬곱 연산 집중 → GPU 연산기 50% 활용)로 동시에 계산한다. 반면 추론 시에는 미래 토큰이 없으므로 $y_t$를 샘플링한 뒤에야 $y_{t+1}$을 계산하는 자기회귀(Autoregressive) 루프를 4,095번 직렬 수행해야 하며, 출력 헤드(`lm_head`, shape `[B, S, V]`, $V=128\text{K}$) 로짓 텐서만 FP32 기준 **$2\text{ GB}$ 이상**을 점유한다.

## 2. 조건부 우도 분해, Cross-Entropy 및 Perplexity 정식화
토큰 시퀀스 $x = (x_1, \dots, x_T)$의 결합 확률을 연쇄 법칙으로 자기회귀 분해하고 음의 로그 우도(Cross-Entropy)를 최소화한다.

$$
\mathcal{L}_{\text{CLM}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t}), \qquad \mathrm{PPL}(x) = \exp\!\big(\mathcal{L}_{\text{CLM}}(\theta)\big)
$$

정답 토큰 확률 $p_t = P_\theta(x_t \mid x_{<t})$에 대해 로짓 $z \in \mathbb{R}^V$의 기울기는 $\frac{\partial \mathcal{L}}{\partial z_i} = \text{softmax}(z)_i - \mathbb{I}[i = x_t]$로 극도로 깔끔하다. Failure Mode는 **서로 다른 토크나이저 모델 간 토큰 단위 PPL 직접 비교 오류**(어휘가 큰 토크나이저는 토큰 수가 줄어 PPL 수치 왜곡 → 반드시 **Bits-Per-Byte(BPB)**로 정규화 비교해야 함)이다.

## 3. From-Scratch 최소 구현: Causal Cross-Entropy, Perplexity & 공정 Bits-Per-Byte (BPB)
```python
import math


def log_softmax(logits: list[float]) -> list[float]:
    mx = max(logits)
    shifted = [z - mx for z in logits]
    log_sum = math.log(sum(math.exp(v) for v in shifted))
    return [v - log_sum for v in shifted]


def evaluate_clm_sequence(
    step_logits: list[list[float]],
    target_token_ids: list[int],
    raw_utf8_bytes: int,
) -> dict[str, float]:
    # Computes exact cross-entropy loss, token perplexity, and tokenizer-agnostic BPB
    if not step_logits or len(step_logits) != len(target_token_ids):
        raise ValueError("Logits and target_token_ids lengths must match.")
    nll_sum = 0.0
    for logits, tgt in zip(step_logits, target_token_ids):
        log_probs = log_softmax(logits)
        nll_sum += -log_probs[tgt]
    mean_nll = nll_sum / len(target_token_ids)
    perplexity = math.exp(min(50.0, mean_nll))
    # Bits-Per-Byte converts natural log nats to bits normalized by original UTF-8 byte length
    total_bits = nll_sum / math.log(2.0)
    bpb = total_bits / max(1, raw_utf8_bytes)
    return {
        "mean_cross_entropy_nats": round(mean_nll, 4),
        "token_perplexity": round(perplexity, 3),
        "bits_per_byte": round(bpb, 4),
    }


def causal_mask_matrix(seq_len: int) -> list[list[float]]:
    return [[0.0 if j <= i else float("-inf") for j in range(seq_len)] for i in range(seq_len)]
```
프로덕션에서는 `PyTorch` `F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-100)` 및 메모리 절감용 `Triton` Fused Linear Cross-Entropy(`Liger-Kernel`)를 사용해 `[B, S, V]` 거대 로짓 텐서 HBM 실체화를 생략한다.

## 4. 언어 모델 평가 지표 비교표 & When NOT to Use
| 지표 | 수식 의미 | 토크나이저 독립 비교 | 주 사용처 |
|---|---|---|---|
| **Cross-Entropy (Loss)** | 평균 음의 로그 우도 (nats) | 불가 | 사전학습 수렴·스케일링 곡선 |
| **Perplexity (PPL)** | $\exp(\text{Loss})$ (유효 분기 수) | 불가 | 동일 토크나이저 모델 간 비교 |
| **Bits-Per-Byte (BPB)** | 총 비트 수 / 원문 UTF-8 바이트 | **가능 (공정)** | 서로 다른 토크나이저 모델 비교 |

- **When NOT to Use (안티패턴)**: Llama-3(128K 어휘)와 Mistral(32K 어휘)의 토큰 단위 Perplexity 숫자를 나란히 놓고 우열을 가리는 것은 수학적으로 무효하다. 반드시 원문 바이트당 비트 수(`BPB`) 또는 다운스트림 태스크 점수로 비교해야 한다.
""",
        "다음 토큰 예측과 퍼플렉시티의 심화 원리입니다. 학습 때는 코절 마스크와 티처 포싱 덕분에 문장의 모든 토큰 손실을 단 한 번의 병렬 연산으로 계산하지만, 실제 생성 때는 한 글자씩 순차적으로 뽑아야 해서 메모리 병목이 생깁니다. 또한 크로스 엔트로피의 지수값인 퍼플렉시티는 토크나이저가 다르면 수치가 왜곡되므로, 서로 다른 모델 계열을 공정하게 비교할 때는 반드시 원문 바이트당 비트 수인 비피비 지표를 사용해야 합니다.",
        [
            EvidenceSeed(
                claim_text="GPT-2는 단일 다음 토큰 예측(Unsupervised Multitask Learning) 목적함수만으로 제로샷 번역·요약·질의응답 능력을 창발함을 입증했다.",
                source_url="https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf",
                source_locator="Radford et al. (OpenAI 2019, Language Models are Unsupervised Multitask Learners), Section 2",
            ),
        ],
    ),
    # =========================================================================
    # B6. transformer-scaling-laws-basics (Lv.1 + Lv.3)
    # =========================================================================
    _lv1(
        "transformer-scaling-laws-basics",
        "AI를 키울수록 왜 정확히 똑똑해질까? 트랜스포머 스케일링 법칙 (Scaling Laws)",
        "AI의 두뇌 크기(파라미터), 읽는 책의 양(데이터), 투입한 전기·GPU(연산량)를 키울수록 오차가 놀라울 정도로 매끄러운 직선 법칙(거듭제곱)으로 줄어든다는 발견입니다.",
        "예산 1억 원으로 '큰 머리에 책 1권(Kaplan)' vs '적당한 머리에 책 20권(Chinchilla)'",
        "예전에는 AI 성능을 올리려면 매번 기발한 새 구조를 발명해야 한다고 믿었습니다. 그런데 2020년 OpenAI(Kaplan)가 깜짝 놀랄 법칙을 발견했습니다! **모델 크기(N), 데이터(D), 연산량(C)을 키우면 오차가 수학 공식처럼 정확하게 계속 내려간다**는 것입니다. 이어 2022년 딥마인드(Chinchilla)는 '모델만 너무 크게 키우면 공부량이 부족해 낭비다! **파라미터 1개당 최소 20토큰의 데이터를 먹여야(1:20)** 같은 예산에서 훨씬 똑똑해진다'고 판도를 뒤집었습니다. 요즘은 여기서 더 나아가 추론할 때 생각 시간을 늘리는 **Test-Time Scaling**까지 함께 씁니다.",
        """flowchart LR
  S1["1세대 Kaplan (2020): 모델 크기(N)를 더 빠르게 키워라!"] --> S2["2세대 Chinchilla (2022): N과 데이터(D)를 균형 있게(1:20) 키워라!"]
  S2 --> S3["3세대 Over-training (Llama/Qwen): 작은 모델에 100배 데이터 → 서빙비 절감"]
  S3 --> S4["4세대 Test-Time Scaling (o1/R1): 답하기 전 '생각 시간'을 늘려 지능 확장!"]""",
        (
            "스케일링 법칙 덕분에 수백억 원짜리 초대형 AI를 훈련하기 전에 작은 모델로 최종 성능을 미리 예측할 수 있습니다.",
            "Chinchilla 법칙(파라미터당 20토큰)으로 70B Chinchilla가 4배 큰 280B Gopher를 같은 연산량에서 이겼습니다.",
            "최신 추론 AI는 학습 크기뿐 아니라 질문에 답하기 전 생각하는 토큰을 늘리는 '테스트 타임 스케일링'을 함께 활용합니다.",
        ),
        [
            ("Kaplan 법칙 (2020)", "연산 10배 시 모델 5.5배, 데이터 1.8배", "모델이 너무 크고 데이터 부족(Under-trained)"),
            ("Chinchilla 법칙 (2022)", "모델과 데이터를 1:1 비율(20N 토큰)로 동시 확장", "학습 비용 대비 최고 지능 달성 (70B > 280B)"),
            ("서빙 최적화 (Over-training)", "8B 소형 모델에 15조 토큰(1,800N) 투입", "학습비는 조금 더 써도 수억 번 서빙 비용 9배 절약"),
            ("Test-Time Scaling (2024+)", "추론 시 사고 사슬(CoT)·검증에 연산 투입", "작은 모델도 오래 생각하면 대형 모델 능가"),
        ],
        [
            ("스케일링 법칙 (Scaling Laws)", "모델 크기·데이터 양·GPU 연산량과 AI 성능 사이의 예측 가능한 수학적 거듭제곱 관계"),
            ("파라미터 (Parameter, B)", "AI 뇌 속 숫자 다이얼의 총 개수. 7B는 70억 개, 70B는 700억 개를 뜻함"),
            ("Chinchilla 최적", "학습 예산이 고정되어 있을 때 파라미터 1개당 약 20토큰 데이터를 쓰는 균형 공식"),
            ("Test-Time Scaling", "AI를 더 크게 훈련하는 대신, 질문에 답할 때 더 오래 생각하고 검산하게 해서 정확도를 높이는 전략"),
        ],
        "에이아이를 키울수록 왜 예측 가능하게 똑똑해지는지 알려 주는 트랜스포머 스케일링 법칙입니다. 이천이십년 카플란 논문은 모델 크기와 데이터, 연산량을 키우면 오차가 매끄러운 거듭제곱 법칙으로 계속 줄어든다는 사실을 발견했습니다. 이어 이천이십이년 친칠라 논문은 모델만 너무 크게 키우면 공부량이 부족하므로 파라미터당 이십 토큰의 데이터를 균형 있게 먹여야 같은 예산에서 훨씬 똑똑해진다고 판도를 바꿨고, 최근에는 답하기 전 생각하는 시간을 늘리는 테스트 타임 스케일링까지 발전했습니다.",
        "Kaplan et al. (OpenAI 2020) & Hoffmann et al. (DeepMind 2022, Chinchilla)",
        "https://arxiv.org/abs/2203.15556",
    ),
    _lv3(
        "transformer-scaling-laws-basics",
        "스케일링 법칙 정량 분석: Kaplan vs Chinchilla 거듭제곱 공식, 6ND 근사 & 추론 스케일링",
        r"""## 1. 정량적 병목 분석: 왜 70B Chinchilla가 4배 큰 280B Gopher를 이겼는가?
사전학습 연산량 근사식은 $C \approx 6 N D$ (순전파 $2ND$ + 역전파 $4ND$)이다. 동일한 컴퓨트 예산 $C = 5.76 \times 10^{23}\text{ FLOPs}$에서 Gopher는 $N=280\text{B}, D=300\text{B}$ ($D/N \approx 1.1$)로 심하게 Under-trained 되었던 반면, Chinchilla는 **$N=70\text{B}, D=1.4\text{T}$ ($D/N = 20$)**로 균형 배분해 MMLU 정확도를 **60.0% → 67.5% (+7.5%p)** 끌어올리고 추론 메모리까지 **4배 절감**했다.

## 2. Chinchilla 3항 손실 곡선 & 컴퓨트 최적 지수 정식화
파라미터 $N$, 학습 토큰 $D$에 대한 Cross-Entropy 손실 $L(N, D)$ (차원: 스칼라 nats, 텐서 FLOPs 예산 $C = 6ND$ 제약 하 최적화):

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad N_{\text{opt}}(C) \propto C^{a}, \quad D_{\text{opt}}(C) \propto C^{b}
$$

Hoffmann et al.(2022) 피팅 결과 $E \approx 1.69, A \approx 406.4, B \approx 410.7, \alpha \approx 0.34, \beta \approx 0.28$이며, $a \approx b \approx 0.50$으로 **연산량이 10배 늘면 $N$과 $D$를 각각 $\sqrt{10} \approx 3.16$배씩 균등 확장**하는 것이 학습 최적이다(Kaplan은 고정 학습률 감쇠 오차로 $a=0.73, b=0.27$로 편향 추정하는 Failure Mode를 겪었다).

## 3. From-Scratch 최소 구현: Chinchilla 손실 예측기 + 컴퓨트 예산 최적 배분기
```python
import math


def chinchilla_predicted_loss(
    params_n: float,
    tokens_d: float,
    e_irred: float = 1.69,
    a_coef: float = 406.4,
    b_coef: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
) -> float:
    # Parametric scaling law L(N, D) = E + A / N^alpha + B / D^beta
    return round(e_irred + a_coef / (params_n ** alpha) + b_coef / (tokens_d ** beta), 4)


def allocate_compute_budget(
    compute_flops: float,
    regime: str = "chinchilla",
    tokens_per_param_override: float = 20.0,
) -> dict[str, float | str]:
    # Given fixed FLOPs C = 6*N*D, solve for optimal model size N and tokens D
    if regime == "chinchilla":
        ratio = 20.0
    elif regime == "overtrained_serving":
        ratio = max(100.0, tokens_per_param_override)
    else:
        ratio = 2.0  # Kaplan-like large-N undertrained baseline
    # C = 6 * N * (ratio * N) => N = sqrt(C / (6 * ratio))
    opt_n = math.sqrt(compute_flops / (6.0 * ratio))
    opt_d = ratio * opt_n
    loss = chinchilla_predicted_loss(opt_n, opt_d)
    h100_gpu_hours = compute_flops / (989e12 * 0.45 * 3600.0)
    return {
        "regime": regime,
        "params_billion": round(opt_n / 1e9, 2),
        "tokens_trillion": round(opt_d / 1e12, 3),
        "predicted_loss": loss,
        "est_h100_gpu_hours_mfu45": round(h100_gpu_hours, 1),
    }
```
프로덕션에서는 `PyTorch` + `DeepSpeed` / `Megatron` 환경에서 50M→150M→400M→1B 소형 IsoFLOP 곡선 실험을 먼저 돌려 $(A, B, \alpha, \beta)$를 피팅한 뒤 본 학습($C \ge 10^{23}$ FLOPs)의 아키텍처·데이터 비율을 결정한다.

## 4. 4세대 스케일링 패러다임 비교표 & When NOT to Use
| 패러다임 | 최적화 대상 | 특징 비율 | 한계 |
|---|---|---|---|
| **Kaplan (2020)** | 고정 스텝 손실 | $N \propto C^{0.73}, D \propto C^{0.27}$ | 데이터 과소 투입(Under-trained) |
| **Chinchilla (2022)** | 사전학습 FLOPs 최소 | $D \approx 20 N$ | 추론(서빙) 비용 미반영 |
| **Over-training (Llama3/Qwen3)** | 학습 + 생애 추론 총비용 | $D \approx 500\sim 2000 N$ | 극한 과잉학습 시 4비트 PTQ 열화 |
| **Test-Time Scaling (o1/R1)** | 추론 시 검증·탐색 FLOPs | 사고 토큰 동적 확장 | 추론 지연시간(Latency) 증가 |

- **When NOT to Use (안티패턴)**: 수억 번 서빙할 소형 배포 모델(7B~14B)을 Chinchilla 공식($20N = 140\text{B}$ 토큰)에서 멈추면 모델 잠재력을 절반도 못 끌어내고, 반대로 중복·저품질 웹 데이터로 $D$만 부풀리면 스케일링 지수 $\beta$가 급락해 컴퓨트만 낭비된다.
""",
        "트랜스포머 스케일링 법칙의 심화 원리입니다. 사전학습 연산량은 파라미터와 토큰 수의 곱에 육을 곱해 근사하며, 친칠라 법칙은 같은 연산 예산에서 모델과 데이터를 이십 대 일 비율로 균형 있게 키울 때 손실이 가장 낮아짐을 증명했습니다. 다만 실제 대규모 서비스용 소형 모델은 추론 비용까지 합산해 천 배 이상 과잉 학습하며, 최근에는 사전학습을 넘어 추론 단계에서 생각 시간을 늘리는 테스트 타임 스케일링이 핵심 축으로 자리 잡았습니다.",
        [
            EvidenceSeed(
                claim_text="Kaplan et al.(2020)은 트랜스포머 테스트 손실이 모델 크기·데이터셋·연산량에 대해 수 자릿수에 걸쳐 매끄러운 거듭제곱 법칙을 따름을 최초 규명했다.",
                source_url="https://arxiv.org/abs/2001.08361",
                source_locator="Kaplan et al. (OpenAI 2020, Scaling Laws for Neural Language Models), Section 1-3, Fig. 1",
            ),
            EvidenceSeed(
                claim_text="Chinchilla(70B, 1.4T 토큰)는 동일 컴퓨트 예산에서 Gopher(280B, 300B 토큰)를 전 벤치마크에서 압도하며 파라미터당 ~20토큰의 균형 확장을 제시했다.",
                source_url="https://arxiv.org/abs/2203.15556",
                source_locator="Hoffmann et al. (DeepMind 2022, Training Compute-Optimal LLMs), Section 3, Table 3",
            ),
        ],
    ),
]


QUESTIONS: list[QuestionSeed] = [
    # B1. dl-neural-net-backpropagation (4)
    _q(
        "dl-neural-net-backpropagation",
        "mcq",
        2,
        "딥러닝에서 수십억 개의 가중치 각각이 최종 오차(Loss)에 미친 영향을 단 1회의 역방향 계산으로 구하는 핵심 원리는?",
        "연쇄 법칙(Chain Rule)을 출력에서 입력 방향으로 적용하는 오차역전파(Backpropagation)",
        ["오차역전파와 연쇄 법칙 이해"],
        "역전파는 순전파 때 저장해 둔 중간 활성화 값을 활용해 연쇄 법칙을 역방향 1회만 수행하므로 O(1) 패스로 모든 기울기를 구합니다.",
        options=[
            "연쇄 법칙(Chain Rule)을 출력에서 입력 방향으로 적용하는 오차역전파(Backpropagation)",
            "모든 가중치에 0.001씩 더해 보며 10억 번 순전파를 반복하는 수치 미분",
            "무작위 숫자를 뽑아 정답이 나올 때까지 초기화 반복",
            "활성화 함수를 모두 제거하고 선형 행렬만 100층 쌓기",
        ],
    ),
    _q(
        "dl-neural-net-backpropagation",
        "short_answer",
        2,
        "신경망 층이 50층 이상 깊어질 때 Sigmoid 함수를 쓰면 학습이 멈추는 '기울기 소실(Vanishing Gradient)'이 발생하는 이유와 이를 해결한 지름길 구조는?",
        "Sigmoid 도함수 최댓값이 0.25여서 연쇄 곱셈을 거칠수록 앞쪽 층 기울기가 0에 수렴한다. 이를 해결하기 위해 ReLU/GELU와 잔차 연결(Residual Connection, y = x + F(x))을 도입해 기울기가 직접 통과하는 항등 경로를 확보했다.",
        ["0.25 거듭제곱으로 기울기 0 수렴 설명", "잔차 연결(Residual) 또는 ReLU/GELU 해법 제시"],
        "잔차 연결(x + F(x))의 미분은 1 + F'(x)이므로 기울기가 소실되지 않고 깊은 층까지 전달됩니다.",
    ),
    _q(
        "dl-neural-net-backpropagation",
        "mcq",
        2,
        "신경망에 활성화 함수(ReLU, GELU 등)가 전혀 없고 선형 행렬 곱만 10층 쌓으면 어떤 일이 벌어지는가?",
        "행렬 곱을 아무리 쌓아도 결국 1개의 선형 행렬과 수학적으로 동일해져 복잡한 비선형 패턴을 배우지 못한다",
        ["비선형 활성화 함수의 필요성 이해"],
        "선형 변환의 합성은 여전히 선형 변환이므로, 비선형 활성화 함수가 있어야 깊은 층의 표현력이 생깁니다.",
        options=[
            "행렬 곱을 아무리 쌓아도 결국 1개의 선형 행렬과 수학적으로 동일해져 복잡한 비선형 패턴을 배우지 못한다",
            "학습 속도가 100배 빨라지고 정확도가 항상 100%가 된다",
            "가중치가 자동으로 4비트 양자화된다",
            "오차역전파 없이도 정답을 외운다",
        ],
    ),
    _q(
        "dl-neural-net-backpropagation",
        "essay",
        3,
        "파라미터가 1B(10억 개)인 모델에서 수치 미분 대신 오차역전파(Reverse-Mode Autodiff)를 쓰는 계산 복잡도 차이와, 역전파가 순전파 대비 추가로 메모리를 많이 쓰는 이유를 설명하라.",
        "수치 미분은 10억 회 순전파가 필요하지만 역전파는 순전파 2~3배 연산(1회 패스)으로 모든 기울기를 구한다. 대신 역전파 시 연쇄 법칙에 필요한 각 층의 중간 활성화 텐서(Activation)를 GPU 메모리에 보관해야 하므로 순전파보다 메모리를 훨씬 많이 사용한다.",
        ["수치 미분 O(P) vs 역전파 O(1) 패스 비교", "중간 활성화 텐서 저장으로 인한 메모리 증가 설명"],
        "이 중간 활성화 메모리 폭증을 줄이기 위해 대규모 학습에서 Activation Checkpointing을 사용합니다.",
    ),
    # B2. word-embedding-tokenization-basics (4)
    _q(
        "word-embedding-tokenization-basics",
        "mcq",
        2,
        "GPT·Llama·Qwen 등 현대 LLM에서 가장 널리 쓰이는 Byte-level BPE 토크나이징의 사전 구축 원리는?",
        "UTF-8 바이트 기저 위에서 데이터에 가장 자주 연속 등장하는 토큰 쌍부터 반복 병합(Bottom-up)한다",
        ["BPE Bottom-up 빈도 병합 원리 이해"],
        "BPE는 최빈 쌍을 반복 병합해 자주 쓰이는 단어를 하나의 토큰으로 압축하며, 바이트 기저 덕분에 OOV가 0%입니다.",
        options=[
            "UTF-8 바이트 기저 위에서 데이터에 가장 자주 연속 등장하는 토큰 쌍부터 반복 병합(Bottom-up)한다",
            "국어사전과 영어사전 표제어만 고정 등록하고 신조어는 모두 [UNK] 처리한다",
            "모든 문장을 알파벳·자모 1글자씩만 쪼갠다",
            "초기 큰 사전에서 확률이 낮은 단어를 하나씩 지워 나간다(Unigram)",
        ],
    ),
    _q(
        "word-embedding-tokenization-basics",
        "short_answer",
        2,
        "단어 단위(Word) 토크나이징과 문자 단위(Character) 토크나이징 각각의 치명적 단점을 쓰고, 서브워드(Subword)가 이를 어떻게 절충하는지 설명하라.",
        "단어 단위는 신조어·오타에서 OOV가 발생하고 어휘 크기가 폭증한다. 문자 단위는 OOV는 없지만 시퀀스가 4~5배 길어져 어텐션 연산이 급증한다. 서브워드는 자주 쓰는 단어는 통째로, 희귀어는 조각으로 분할해 OOV 0%와 짧은 시퀀스를 동시에 달성한다.",
        ["단어 단위 OOV/어휘 폭증 명시", "문자 단위 시퀀스 길이 폭증 및 서브워드 절충 설명"],
        "서브워드 토크나이징은 현대 모든 LLM의 필수 전처리 표준입니다.",
    ),
    _q(
        "word-embedding-tokenization-basics",
        "mcq",
        2,
        "단어를 원-핫(One-Hot) 벡터 대신 밀집 임베딩(Dense Embedding) 벡터로 표현할 때 얻는 가장 큰 이점은?",
        "차원 수를 수백~수천으로 압축하면서도 의미가 비슷한 단어들이 벡터 공간에서 가까운 좌표에 모여 유사도 계산이 가능해진다",
        ["밀집 임베딩의 의미 공간 표현력 이해"],
        "원-핫 벡터는 모든 단어 쌍의 내적이 0이라 의미 유사도를 전혀 표현하지 못합니다.",
        options=[
            "차원 수를 수백~수천으로 압축하면서도 의미가 비슷한 단어들이 벡터 공간에서 가까운 좌표에 모여 유사도 계산이 가능해진다",
            "모든 단어의 벡터가 서로 수직(내적 0)이 되어 겹치지 않는다",
            "토크나이저 없이 PDF 이미지를 그대로 읽을 수 있다",
            "모델 파라미터 수가 0이 된다",
        ],
    ),
    _q(
        "word-embedding-tokenization-basics",
        "essay",
        3,
        "BPE, WordPiece, Unigram(SentencePiece) 3대 서브워드 토크나이징 알고리즘의 구축 방향과 선택 기준 차이를 비교 설명하라.",
        "BPE와 WordPiece는 작은 단위에서 합쳐 나가는 Bottom-up 방식이며, BPE는 단순 쌍 빈도 최대화, WordPiece는 결합 시 언어 모델 우도 증가(freq(ab)/(freq(a)freq(b))) 기준을 쓴다. 반면 Unigram은 큰 초기 어휘에서 코퍼스 로그 우도 손실이 가장 적은 토큰을 덜어내는 Top-down 방식이며 SentencePiece와 결합해 다국어에서 강점을 보인다.",
        ["BPE(빈도 Bottom-up) vs WordPiece(우도 비율 Bottom-up)", "Unigram(확률 기반 Top-down) 차이 명시"],
        "세 기법 모두 서브워드 분할을 목표로 하지만 사전 구축 기준이 다릅니다.",
    ),
    # B3. rnn-lstm-seq2seq-attention (4)
    _q(
        "rnn-lstm-seq2seq-attention",
        "mcq",
        2,
        "어텐션(Attention)이 없는 초기 Seq2Seq 번역기가 긴 문장(30단어 이상)에서 번역 품질이 급락한 근본 원인은?",
        "인코더가 원문 전체의 모든 정보를 고정 크기의 마지막 문맥 벡터 1개에 압축하려다 정보 병목이 발생하기 때문",
        ["고정 크기 문맥 벡터 정보 병목 이해"],
        "아무리 긴 문장도 고정 크기 벡터 1개에 다 담을 수 없어 앞부분 정보가 소실됩니다.",
        options=[
            "인코더가 원문 전체의 모든 정보를 고정 크기의 마지막 문맥 벡터 1개에 압축하려다 정보 병목이 발생하기 때문",
            "GPU 메모리가 너무 커서 계산이 빨라졌기 때문",
            "토크나이저가 영어를 지원하지 않았기 때문",
            "단어를 병렬로 한 번에 다 읽어 버렸기 때문",
        ],
    ),
    _q(
        "rnn-lstm-seq2seq-attention",
        "short_answer",
        2,
        "RNN/LSTM이 현대 초대형 LLM 학습에 적합하지 않고 트랜스포머로 대체된 두 가지 결정적 이유를 설명하라.",
        "① 시점 t의 계산이 t-1에 직렬 의존해 시퀀스 병렬 학습이 불가능(GPU 활용률 극저하). ② 멀리 떨어진 두 단어 사이 경로 길이가 O(N)이라 장거리 의존성 보존이 어텐션(O(1))보다 불리하다.",
        ["직렬 순차 의존성으로 인한 GPU 병렬화 불가", "O(N) 경로 길이로 인한 장거리 의존성 한계"],
        "트랜스포머는 순환(RNN)을 제거하고 어텐션만 남겨 완전 병렬화와 O(1) 장거리 연결을 동시에 달성했습니다.",
    ),
    _q(
        "rnn-lstm-seq2seq-attention",
        "mcq",
        2,
        "Bahdanau / Luong 어텐션이 Seq2Seq 디코더에 도입되면서 일어난 가장 핵심적인 변화는?",
        "디코더가 단어를 생성하는 매 스텝마다 인코더의 모든 단어 상태 중 현재 가장 관련 깊은 위치에 동적 가중치를 주어 직접 참조한다",
        ["동적 문맥 벡터 생성 원리 이해"],
        "고정 벡터 1개 대신 매 출력 시점마다 맞춤형 동적 문맥 벡터를 만들어 장문 번역을 혁신했습니다.",
        options=[
            "디코더가 단어를 생성하는 매 스텝마다 인코더의 모든 단어 상태 중 현재 가장 관련 깊은 위치에 동적 가중치를 주어 직접 참조한다",
            "인코더의 앞 5개 단어만 남기고 나머지 단어를 모두 삭제한다",
            "오차역전파 없이 무작위 가중치로 번역한다",
            "모든 단어를 알파벳 순으로 정렬한 뒤 번역한다",
        ],
    ),
    _q(
        "rnn-lstm-seq2seq-attention",
        "essay",
        3,
        "LSTM의 셀 상태(Cell State)가 Vanilla RNN의 기울기 소실 문제를 어떻게 완화하는지, 그리고 그럼에도 어텐션이 왜 필요했는지 비교 설명하라.",
        "LSTM은 덧셈 기반의 셀 상태 통로(c_t = f_t*c_{t-1} + i_t*c_tilde)와 망각 게이트로 기울기가 지수적으로 소멸하지 않고 멀리 전파되게 돕는다. 그러나 여전히 모든 과거 정보를 단일 고정 크기 벡터에 순차적으로 압축해야 하고 GPU 병렬 학습이 불가능하므로, 임의 위치에 O(1)로 직접 접근하는 어텐션이 필수였다.",
        ["LSTM 덧셈 셀 상태/게이트의 기울기 보존 원리", "고정 상태 압축 및 직렬 처리 한계와 어텐션 필요성"],
        "LSTM은 기억을 오래 유지하도록 돕지만, 병렬 처리와 임의 위치 직접 참조(O(1))는 어텐션만이 해결했습니다.",
    ),
    # B4. transformer-architecture-basics (4)
    _q(
        "transformer-architecture-basics",
        "mcq",
        2,
        "트랜스포머의 Self-Attention에서 Query와 Key의 내적 값을 √d_k로 나누어 주는(Scaling) 수학적 이유는?",
        "차원 d_k가 클수록 내적 값의 분산이 커져 Softmax가 극단값(0 또는 1)으로 포화되고 기울기가 소실되는 것을 막기 위해",
        ["분산 d_k 증가로 인한 Softmax 포화·기울기 소실 방지 이해"],
        "√d_k로 나누면 내적 분산이 1로 유지되어 Softmax가 안정적인 기울기를 흘려보냅니다.",
        options=[
            "차원 d_k가 클수록 내적 값의 분산이 커져 Softmax가 극단값(0 또는 1)으로 포화되고 기울기가 소실되는 것을 막기 위해",
            "행렬 곱셈 연산 횟수를 절반으로 줄이기 위해",
            "단어의 순서를 자동으로 기록하기 위해",
            "출력 문장의 길이를 2배 늘리기 위해",
        ],
    ),
    _q(
        "transformer-architecture-basics",
        "short_answer",
        2,
        "트랜스포머에 '위치 인코딩(Positional Encoding)'이 빠져 있다면 문장 '개가 사람을 물었다'와 '사람이 개를 물었다'를 어떻게 처리하게 되며, 그 이유는 무엇인가?",
        "Self-Attention 연산은 입력 토큰 순서가 바뀌어도 동일한 집합으로 취급(순열 불변, Permutation Equivariant)하므로 두 문장의 어순 차이를 구분하지 못한다. 따라서 토큰 임베딩에 위치 정보를 반드시 주입해야 한다.",
        ["Self-Attention의 순서 무관/순열 불변 특성 명시", "위치 인코딩으로 어순 정보 주입 필요성 설명"],
        "트랜스포머는 RNN처럼 순서대로 읽지 않으므로 위치 인코딩(또는 RoPE)이 어순 감각의 전부입니다.",
    ),
    _q(
        "transformer-architecture-basics",
        "mcq",
        2,
        "인코더 전용 모델(BERT)과 디코더 전용 모델(GPT/Llama)의 가장 핵심적인 어텐션 차이는?",
        "BERT는 문장 앞뒤를 모두 보는 양방향 어텐션을 쓰고, GPT는 미래 단어를 가리는 단방향(Causal) 어텐션을 쓴다",
        ["양방향 인코더 vs 단방향 Causal 디코더 구분"],
        "BERT는 분류·임베딩에 강하고, GPT 계열은 자유 생성과 대규모 사전학습 스케일링의 표준이 되었습니다.",
        options=[
            "BERT는 문장 앞뒤를 모두 보는 양방향 어텐션을 쓰고, GPT는 미래 단어를 가리는 단방향(Causal) 어텐션을 쓴다",
            "BERT는 GPU를 쓰지 않고 CPU만 사용한다",
            "GPT에는 Multi-Head Attention이 없고 RNN만 들어 있다",
            "두 모델은 구조가 100% 동일하고 이름만 다르다",
        ],
    ),
    _q(
        "transformer-architecture-basics",
        "essay",
        3,
        "트랜스포머에서 단일 대형 어텐션 1개 대신 Multi-Head Attention(여러 헤드 분할)을 쓰는 이유와, 2017년 원논문 Post-Norm에서 현대 Pre-RMSNorm으로 바뀐 이유를 설명하라.",
        "Multi-Head는 서로 다른 투영 부분공간에서 문법 관계, 지시대명사 참조, 의미 유사도 등 다중 패턴을 동시에 포착한다. Pre-Norm은 정규화를 잔차 분기 안으로 옮겨 주 경로(x + F(Norm(x)))가 방해받지 않게 하므로 심층 트랜스포머 학습 시 기울기 안정성과 수렴성이 크게 개선된다.",
        ["Multi-Head의 다중 부분공간 패턴 동시 포착", "Pre-Norm의 잔차 경로 보존 및 심층 학습 안정성"],
        "이 기초 블록 위에 GQA/MLA, RoPE, SwiGLU가 결합되어 현대 프론티어 LLM이 완성됩니다.",
    ),
    # B5. llm-training-objective-softmax-perplexity (4)
    _q(
        "llm-training-objective-softmax-perplexity",
        "mcq",
        2,
        "GPT 계열 모델을 학습할 때 전체 문장을 한 번에 입력하면서도 AI가 미래 정답 단어를 컨닝하지 못하게 막는 장치는?",
        "어텐션 점수 행렬의 우상단(미래 위치)을 -∞로 채우는 삼각형 Causal Mask",
        ["상삼각 Causal Mask(-∞ 마스킹) 원리 이해"],
        "Softmax(-∞) = 0이 되어 각 토큰이 자신과 앞쪽 과거 토큰만 참조하면서 모든 위치를 병렬 1회 학습합니다.",
        options=[
            "어텐션 점수 행렬의 우상단(미래 위치)을 -∞로 채우는 삼각형 Causal Mask",
            "문장의 뒷부분 절반을 삭제하고 버리는 트렁케이션",
            "Temperature를 100으로 설정하는 샘플링",
            "배치 크기를 1로 고정하는 기법",
        ],
    ),
    _q(
        "llm-training-objective-softmax-perplexity",
        "short_answer",
        2,
        "어느 언어 모델의 테스트 Perplexity(혼란도)가 8.0이라는 수치가 직관적으로 어떤 의미인지 쓰고, 서로 다른 토크나이저를 쓰는 두 모델의 Perplexity를 직접 비교하면 안 되는 이유를 설명하라.",
        "Perplexity 8.0은 모델이 다음 토큰을 예측할 때 평균적으로 동등 확률의 8개 후보 사이에서 고민하는 수준임을 뜻한다. 토크나이저 어휘가 다르면 문장당 토큰 분할 수 자체가 달라져 토큰당 로그 확률이 왜곡되므로, 공정 비교에는 원문 바이트당 비트 수(Bits-Per-Byte, BPB)를 써야 한다.",
        ["평균 8개 후보 중 고민하는 유효 분기 수 직관", "토크나이저 차이로 인한 왜곡 및 BPB 대안 명시"],
        "토크나이저가 다르면 Perplexity 수치만 보고 모델 우열을 판단할 수 없습니다.",
    ),
    _q(
        "llm-training-objective-softmax-perplexity",
        "mcq",
        2,
        "LLM이 학습(Training) 시에는 4,096토큰 전체를 빠르게 병렬 처리하지만, 실제 답변 생성(Inference Decode) 시에는 느린 이유는?",
        "학습 때는 정답 문장이 이미 있어 Teacher Forcing으로 병렬 계산하지만, 생성 때는 이전 토큰이 나와야 다음 토큰을 예측하는 순차 자기회귀 루프가 필요하기 때문",
        ["Teacher Forcing 병렬 학습 vs 자기회귀 순차 생성 차이 이해"],
        "이 구조적 차이 때문에 학습은 Compute-bound, 소배치 생성은 Memory-bandwidth-bound가 됩니다.",
        options=[
            "학습 때는 정답 문장이 이미 있어 Teacher Forcing으로 병렬 계산하지만, 생성 때는 이전 토큰이 나와야 다음 토큰을 예측하는 순차 자기회귀 루프가 필요하기 때문",
            "생성 시에는 GPU 대신 하드디스크로 계산하기 때문",
            "학습 때는 어텐션을 끄고 학습하기 때문",
            "생성 시에는 오차역전파를 매 글자마다 실행하기 때문",
        ],
    ),
    _q(
        "llm-training-objective-softmax-perplexity",
        "essay",
        3,
        "단순히 '다음 토큰 확률 최대화(Cross-Entropy)'라는 단일 비지도 목표만으로 어떻게 번역·요약·산술·코딩 같은 복합 능력이 학습되는지 압축(Compression) 관점에서 설명하라.",
        "수조 개 토큰의 웹·책·코드에서 다음 토큰의 Cross-Entropy(압축 비트 수)를 극한으로 낮추려면 단순 단어 빈도 암기만으로는 한계가 있다. 결국 문장 속 논리 구조, 인과관계, 코드 실행 규칙, 세계 지식을 내부 가중치에 일반화된 세계 모델로 압축해야만 예측 손실을 더 줄일 수 있기 때문이다.",
        ["Cross-Entropy 최소화 = 무손실 압축 원리 연결", "단순 암기를 넘어 논리·지식 일반화 필연성 설명"],
        "예측 손실을 줄이는 압력이 곧 지식을 구조화해 압축하는 원동력입니다.",
    ),
    # B6. transformer-scaling-laws-basics (4)
    _q(
        "transformer-scaling-laws-basics",
        "mcq",
        2,
        "2022년 DeepMind의 Chinchilla 스케일링 법칙이 기존 Kaplan(2020) 대비 AI 업계의 훈련 전략을 바꾼 핵심 결론은?",
        "고정된 학습 연산량에서 모델 크기(N)와 학습 토큰 수(D)를 균형 있게(약 파라미터당 20토큰) 함께 키워야 훨씬 똑똑해진다",
        ["Chinchilla 균형 확장(20N 토큰) 이해"],
        "70B Chinchilla(1.4T 토큰)는 같은 예산에서 4배 큰 280B Gopher(300B 토큰)를 전 벤치마크에서 압도했습니다.",
        options=[
            "고정된 학습 연산량에서 모델 크기(N)와 학습 토큰 수(D)를 균형 있게(약 파라미터당 20토큰) 함께 키워야 훨씬 똑똑해진다",
            "데이터 양은 100만 토큰으로 고정하고 파라미터만 10조 개로 키우는 것이 최적이다",
            "모델 크기를 키워도 성능은 전혀 오르지 않는다",
            "트랜스포머 대신 무조건 RNN을 써야 스케일링이 된다",
        ],
    ),
    _q(
        "transformer-scaling-laws-basics",
        "short_answer",
        2,
        "Llama-3 8B나 Qwen3 8B 같은 최신 배포용 소형 모델들이 Chinchilla 공식(160B 토큰)보다 100배 많은 15T~36T 토큰으로 '과잉 학습(Over-training)'하는 경제적 이유는?",
        "Chinchilla는 사전학습 비용만 최소화하지만, 실제 서비스에서는 수억~수십억 번 서빙되는 추론 비용이 훨씬 크다. 학습 때 데이터를 더 먹여 8B 소형 모델의 지능을 끌어올리면 서빙 GPU 메모리와 추론 비용을 대형 모델 대비 수 배~9배 절감할 수 있다.",
        ["학습 비용 vs 생애 추론(서빙) 총비용 구분", "소형 고성능 모델로 서빙 비용 절감 설명"],
        "이를 추론 인지 스케일링(Inference-Optimal Scaling)이라고 부릅니다.",
    ),
    _q(
        "transformer-scaling-laws-basics",
        "mcq",
        2,
        "사전학습 연산량 근사식 C ≈ 6ND에서 계수 '6'이 나오는 물리적 이유는?",
        "토큰 1개당 파라미터 1개에 대해 순전파 2 FLOPs(곱셈+덧셈)와 역전파 4 FLOPs(입력·가중치 기울기)를 합쳐 총 6 FLOPs가 들기 때문",
        ["순전파 2ND + 역전파 4ND = 6ND 유도 이해"],
        "추론(Forward only)은 2ND, 학습(Forward+Backward)은 6ND라는 공식은 AI 엔지니어의 기본 암산 도구입니다.",
        options=[
            "토큰 1개당 파라미터 1개에 대해 순전파 2 FLOPs(곱셈+덧셈)와 역전파 4 FLOPs(입력·가중치 기울기)를 합쳐 총 6 FLOPs가 들기 때문",
            "트랜스포머 레이어가 항상 6층이기 때문",
            "GPU가 항상 6장씩 묶여 있기 때문",
            "영어 단어 평균 길이가 6글자이기 때문",
        ],
    ),
    _q(
        "transformer-scaling-laws-basics",
        "essay",
        3,
        "사전학습 스케일링(Pre-training Scaling)과 최근 주목받는 추론 시점 스케일링(Test-Time Scaling)의 차이점과 상호 보완 관계를 설명하라.",
        "사전학습 스케일링은 훈련 단계에서 N·D·C를 키워 모델의 기초 지식과 직관을 높이지만 데이터·컴퓨트 한계에 직면한다. Test-Time Scaling은 추론 시점에 긴 사고 사슬(CoT), 자가 검증, Best-of-N 탐색에 연산을 동적 배분해 어려운 수학·코딩 문제에서 모델 크기 한계를 돌파하며 두 축이 상호 보완적으로 지능을 확장한다.",
        ["사전학습(N·D·C) vs 추론 시점(사고·검증 연산) 차이", "난이도별 동적 배분 및 상호 보완 관계 설명"],
        "현대 프론티어 AI는 사전학습 스케일링 + RLVR 사후학습 + Test-Time Scaling 3축을 모두 결합합니다.",
    ),
]
