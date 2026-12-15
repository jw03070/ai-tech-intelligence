"""Wave 2 Track A — Foundations for LLMs & Remaining LLM Core High-Density Curriculum (7 Topics, 14 Docs)."""

from __future__ import annotations

from apps.api.services.study_service import EvidenceSeed, QuestionSeed, StudyDocSeed

DOCS: list[StudyDocSeed] = [
    # ==================== Topic 10: llm-math-foundations (Lv.3, Lv.4) ====================
    StudyDocSeed(
        topic_slug="llm-math-foundations",
        level=3,
        title="SVD 저랭크 근사, Forward vs Reverse KL, Online Softmax & Policy Gradient 수식·구현",
        body_markdown=r"""# LLM 필수 수학 기초 — Lv.3 핵심 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
현대 LLM의 4대 핵심 기법(`LoRA/MLA`, `RLHF/On-Policy KD`, `FlashAttention`, `GRPO`)은 모두 4개의 수학적 도구에서 직접 파생됩니다.
- **SVD 저랭크 근사**: $4096 \times 4096$ 가중치 변화 행렬(67 MB in FP32)의 에너지 95%가 상위 특이값 $r=16 \sim 64$개에 집중되어 파라미터를 **128배 절감**합니다.
- **Naive Softmax 오버플로**: `BF16` 최댓값은 $3.4\times 10^{38}$, `FP16` 최댓값은 $65,504$이므로 로짓 값이 $12$만 넘어도 $\exp(12) \approx 162,754$로 **`FP16`에서 즉시 `NaN`**이 발생합니다. `LogSumExp`와 `Online Softmax`가 이를 0 오차로 방지합니다.
- **Policy Gradient 분산 폭발**: Baseline 없는 `REINFORCE`는 보상 스케일이 $+100$만 이동해도 그래디언트 분산이 **100배 이상 폭증**해 수렴이 깨집니다.

---

## 2. 정밀 수식 및 텐서 Shape (`Exact Mechanics`)
1. **Eckart-Young 최적 저랭크 근사 ($W \in \mathbb{R}^{m \times n}$)**:
   $$W_r = \sum_{i=1}^{r} \sigma_i u_i v_i^T, \qquad \|W - W_r\|_F^2 = \sum_{i=r+1}^{\min(m,n)} \sigma_i^2$$
2. **Forward KL vs Reverse KL 비대칭성 ($p, q \in \Delta^{V-1}$)**:
   $$D_{\text{KL}}(p \| q) = \sum_x p(x)\log\frac{p(x)}{q(x)} \quad (\text{Mode-covering, SFT}), \qquad D_{\text{KL}}(q \| p) = \sum_x q(x)\log\frac{q(x)}{p(x)} \quad (\text{Mode-seeking, RLHF})$$
3. **Online Softmax 상태 갱신 ($x \in \mathbb{R}^{N}$)**:
   $$m_t = \max(m_{t-1}, x_t), \qquad \ell_t = \ell_{t-1} e^{m_{t-1} - m_t} + e^{x_t - m_t}$$
4. **Importance-Sampled Policy Gradient (`PPO/GRPO` 기원)**:
   $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_{\text{old}}}\left[\frac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)} \nabla_\theta \log \pi_\theta(a_t|s_t) \hat{A}_t\right]$$

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
import torch


def svd_low_rank_energy(matrix: torch.Tensor, rank: int) -> dict[str, float]:
    # Compute Eckart-Young truncated SVD approximation & retained Frobenius energy
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    approx = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
    total_energy = (s ** 2).sum().item()
    kept_energy = (s[:rank] ** 2).sum().item()
    rel_err = (torch.norm(matrix - approx) / torch.norm(matrix).clamp_min(1e-8)).item()
    return {
        "rank": float(rank),
        "retained_energy_pct": round((kept_energy / max(1e-8, total_energy)) * 100.0, 2),
        "relative_frobenius_error": round(rel_err, 4),
    }


def compare_forward_reverse_kl(p_target: torch.Tensor, q_model: torch.Tensor) -> dict[str, float]:
    # p_target, q_model: probability distributions [V]
    p = p_target.clamp_min(1e-9)
    q = q_model.clamp_min(1e-9)
    fwd_kl = (p * (p.log() - q.log())).sum().item()
    rev_kl = (q * (q.log() - p.log())).sum().item()
    return {"forward_kl_mode_covering": round(fwd_kl, 4), "reverse_kl_mode_seeking": round(rev_kl, 4)}


def online_softmax_1d(logits: list[float]) -> list[float]:
    # Single-pass numerically stable running max + normalizer (FlashAttention foundation)
    m = -math.inf
    denom = 0.0
    for x in logits:
        m_new = max(m, x)
        denom = denom * math.exp(m - m_new) + math.exp(x - m_new) if m != -math.inf else 1.0
        m = m_new
    return [math.exp(x - m) / denom for x in logits]


def reinforce_with_baseline_variance(rewards: list[float], logps: list[float]) -> dict[str, float]:
    mean_r = sum(rewards) / max(1, len(rewards))
    raw_terms = [r * lp for r, lp in zip(rewards, logps)]
    centered_terms = [(r - mean_r) * lp for r, lp in zip(rewards, logps)]
    var_raw = sum((x - sum(raw_terms) / len(raw_terms)) ** 2 for x in raw_terms) / len(raw_terms)
    var_cen = sum((x - sum(centered_terms) / len(centered_terms)) ** 2 for x in centered_terms) / len(centered_terms)
    return {"raw_grad_variance": round(var_raw, 4), "baseline_grad_variance": round(var_cen, 4)}
```

- **Production Mapping**:
  - `PyTorch` (`torch.nn.functional.kl_div`, `torch.logsumexp`, `torch.linalg.svd`) 및 `Triton` Fused Softmax 커널이 위 수식을 GPU 레지스터 수준에서 구현합니다.
  - `TRL` (`GRPOTrainer`)은 그룹 평균 보상을 Baseline으로 사용해 분산 감소 원리를 구현합니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 수학 도구 | 적용 LLM 영역 | 핵심 성질 | 대표 실패 모드 |
|---|---|---|---|
| **Forward KL ($D_{\text{KL}}(p\|q)$)** | SFT, 표준 Logit KD | 다봉 분포의 모든 모드를 덮으려 평균화 | 소형 모델이 두 모드 사이 저확률 영역에 질량 낭비 |
| **Reverse KL ($D_{\text{KL}}(q\|p)$)** | RLHF, On-Policy KD | 고확률 1개 모드에 집중(선명한 출력) | Mode Collapse(다양성 소실) |
| **SVD / Hadamard 회전** | LoRA, MLA, SpinQuant | 에너지 집중 또는 이상치 균등 분산 | 비선형 활성화 변환 없이 순수 선형 압축 과용 |

### When NOT to Use (안티패턴)
1. **어휘 크기가 다른 두 토크나이저 모델의 Perplexity 직접 비교**: 토큰 길이가 길수록 토큰당 엔트로피는 낮아지므로 반드시 바이트 단위 **Bits-per-Byte (BPB)**로 환산해 비교해야 합니다.
2. **FP16에서 LogSumExp 트릭 없이 직접 `exp(logits)` 합산**: 로짓이 11.1을 넘는 순간 `Inf/NaN`으로 역전파 전체가 오염됩니다.
""",
        spoken_script_ko=(
            "엘엘엠 필수 수학 기초 레벨 쓰리 핵심 정리입니다. "
            "현대 거대 언어모델의 핵심 기술들은 네 가지 수학 도구로 요약됩니다. "
            "첫째, 특이값 분해는 거대한 가중치 변화 행렬의 핵심 정보를 소수 랭크로 압축하는 로라와 엠엘에이의 토대입니다. "
            "둘째, 포워드 케이엘은 정답 분포의 모든 모드를 넓게 덮으려 해 에스에프티에 쓰이지만 소형 모델이 어중간한 출력을 내기 쉽고, "
            "리버스 케이엘은 가장 확실한 모드에 집중해 알엘에이치에프의 선명한 답변을 만들지만 다양성이 줄어드는 트레이드오프가 있습니다. "
            "셋째, 온라인 소프트맥스는 최댓값과 분모를 실시간 보정해 플래시 어텐션의 타일링과 수치 안정성을 보장하며, "
            "넷째, 베이스라인을 뺀 정책 그래디언트가 지알피오 분산 감소의 핵심 원리입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Online normalizer calculation은 3-pass Safe Softmax를 2-pass(최종 FlashAttention 1-pass 타일링)로 줄여 메모리 대역폭을 절감하면서 수치적 정확성을 보존한다.",
                source_url="https://arxiv.org/abs/1805.02867",
                source_locator="Milakov & Gimelshein (2018, Online normalizer calculation for softmax), Section 3, Algorithm 3",
                experiment_setup="NVIDIA GPU에서 표준 3-pass Softmax 대비 Online Softmax 메모리 트래픽 및 속도 비교",
            ),
            EvidenceSeed(
                claim_text="Reverse KL 기반 지식 증류(MiniLLM)는 Forward KL이 소형 학생 모델에 강요하는 과도한 Mode-covering(저품질 환각 영역 확률 부여) 문제를 해소한다.",
                source_url="https://arxiv.org/abs/2306.08543",
                source_locator="Gu et al. (ICLR 2024, MiniLLM), Section 2.2, Figure 1",
                experiment_setup="GPT-2/OPT/LLaMA 증류에서 Forward KL vs Reverse KL 생성 품질 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="llm-math-foundations",
        level=4,
        title="Hadamard 직교 회전, Muon 행렬 옵티마이저 및 Bits-per-Byte 공정 평가",
        body_markdown=r"""# LLM 필수 수학 기초 — Lv.4 직교 회전, Muon 옵티마이저 & BPB 평가

## 1. 정량적 병목 동기 (`Quantitative Why`)
- **활성화 이상치**: Transformer 은닉 벡터 $x \in \mathbb{R}^{4096}$에서 소수 채널(0.1%)의 절댓값이 나머지 채널의 **50~100배**에 달해 4비트 양자화 시 동적 범위의 98%가 낭비됩니다. 직교 **Hadamard 행렬 $H$**를 곱하면 계산 불변성 $(XH)(H^T W) = XW$을 완벽히 유지하면서도 이상치 피크를 **$\sqrt{d}$배 분산**시켜 4비트 양자화 오차를 극적으로 줄입니다.
- **AdamW 메모리 벽**: 70B 모델에서 AdamW의 1·2차 모멘트(`m, v` FP32)만으로 **560 GB(가중치의 4배)**를 점유합니다. `Muon` 옵티마이저는 2D 가중치 행렬 그래디언트를 Newton-Schulz 반복으로 직교화해 2차 모멘트 없이 **수렴 속도를 1.5~2배 가속**합니다.

---

## 2. 정밀 수식 (`Exact Mechanics`)
- **직교 불변성 & Walsh-Hadamard 변환**: $H H^T = I_d$, 복잡도 $O(d \log d)$ (텐서 shape: $X \in \mathbb{R}^{B \times S \times d}$).
- **Muon 직교화 업데이트 ($G_t \in \mathbb{R}^{m \times n}$)**:
  $$O_t = \mathrm{NewtonSchulz}_5(M_t) \approx U V^T \quad (\text{where } M_t = U \Sigma V^T), \qquad W_{t+1} = W_t - \eta O_t$$
- **토크나이저 독립 Bits-per-Byte (BPB)**: $\mathrm{BPB} = \frac{\sum_{t=1}^{T} -\log_2 p(x_t \mid x_{<t})}{\text{UTF-8 Bytes of Text}}$.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
import torch


def fast_walsh_hadamard(x: torch.Tensor) -> torch.Tensor:
    # Orthonormal Walsh-Hadamard transform along last dim (power of 2) in O(d log d)
    d = x.shape[-1]
    assert d > 0 and (d & (d - 1)) == 0, "Last dimension must be a power of 2"
    h = x.clone()
    step = 1
    while step < d:
        h = h.view(*h.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)
        step *= 2
    return h / math.sqrt(d)


def newton_schulz_orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    # Muon optimizer core: approximates polar factor U V^T without full SVD
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transposed else x


def bits_per_byte(total_nll_nats: float, utf8_byte_length: int) -> float:
    return round((total_nll_nats / math.log(2.0)) / max(1, utf8_byte_length), 4)
```

- **Production Mapping**:
  - `PyTorch` / `SpinQuant` / `QuaRot`: `fast_walsh_hadamard`를 CUDA 커널로 융합해 W4A4 추론 시 1% 미만 오버헤드로 활성화 이상치를 제거합니다.
  - `Kimi K2` / `PyTorch Muon`: 2D 행렬 가중치에는 `Muon`, 1D Norm·임베딩·헤드에는 `AdamW`를 혼합 적용합니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 기법 | 메모리/연산 특성 | 주요 효과 | 적용 경계 |
|---|---|---|---|
| **AdamW** | 상태 8B/param (FP32) | 범용 안정성 최상 | 임베딩·Norm·출력 헤드 필수 |
| **Muon (Newton-Schulz)** | 2차 모멘트 제거, 5회 행렬곱 | 2D 행렬 사전학습 수렴 1.5~2x 가속 | 2D 은닉 선형층 전용 |
| **Hadamard 직교 회전** | $O(d \log d)$ | W4A4/FP4 이상치 제거 | 양자화 시 행렬 흡수 가능 구간 |

### When NOT to Use (안티패턴)
1. **임베딩 테이블이나 1D LayerNorm 벡터에 Muon 옵티마이저를 그대로 적용**: 행렬 스펙트럼 직교화 가정이 성립하지 않아 수렴이 망가집니다(반드시 2D hidden weight에만 적용).
2. **Hadamard 회전 후 비선형 활성화(SwiGLU)를 거치는 지점에 역회전 $H^T$를 빼먹는 것**: 직교 불변성은 선형 곱($XH \cdot H^T W$)에서만 성립하므로 비선형 함수 앞에는 온라인 Hadamard 변환이 필요합니다.
""",
        spoken_script_ko=(
            "엘엘엠 필수 수학 레벨 포, 하다마드 회전과 뮤온 옵티마이저입니다. "
            "트랜스포머 활성화 값에는 특정 채널만 백 배씩 튀는 이상치가 있어 사비트 양자화를 망가뜨리는데, "
            "직교 하다마드 행렬을 곱하면 원래 행렬곱 결과는 완벽히 보존하면서도 이상치 에너지를 모든 채널에 골고루 퍼뜨려 사비트 정확도를 지켜줍니다. "
            "또한 차세대 옵티마이저인 뮤온은 뉴턴 슐츠 반복으로 이차원 가중치 그래디언트를 직교화해 아담더블유의 무거운 이차 모멘트 없이도 사전학습 속도를 크게 앞당깁니다. "
            "단, 뮤온은 이차원 은닉 선형층에만 쓰고 임베딩과 노름 층에는 아담더블유를 유지해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="QuaRot은 직교 Hadamard 회전의 계산 불변성을 이용해 Transformer 전체(가중치·활성화·KV)의 이상치를 제거하고 Llama-2/3 70B에서 4비트(W4A4KV4) 손실을 최소화했다.",
                source_url="https://arxiv.org/abs/2404.00456",
                source_locator="Ashkboos et al. (NeurIPS 2024, QuaRot), Section 3, Figure 2",
                experiment_setup="LLaMA-2/3 7B~70B W4A4KV4 Perplexity 및 제로샷 벤치마크 비교",
            ),
            EvidenceSeed(
                claim_text="Muon 옵티마이저는 2D 행렬 모멘텀을 Newton-Schulz 반복으로 직교화하여 대규모 LLM 사전학습에서 AdamW 대비 약 2배의 컴퓨트 효율 향상을 달성했다(Moonlight / Kimi K2 검증).",
                source_url="https://arxiv.org/abs/2502.16982",
                source_locator="Liu et al. (2025, Muon is Scalable for LLM Training), Section 2-3, Figure 1",
                experiment_setup="3B/16B MoE 모델 5.7T 토큰 학습에서 Weight Decay + RMS 스케일링 결합 시 AdamW 대비 2배 효율",
            ),
        ],
    ),
    # ==================== Topic 11: tokenization-embeddings-rerankers (Lv.3, Lv.4) ====================
    StudyDocSeed(
        topic_slug="tokenization-embeddings-rerankers",
        level=3,
        title="BPE 토큰 Fertility 병목과 InfoNCE·Matryoshka(MRL) 임베딩 학습 원리",
        body_markdown=r"""# 토크나이저 & LLM 기반 임베딩/리랭커 — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
동일한 한국어 기술 문서 10,000단어를 영어 중심 32K BPE 토크나이저로 자르면 **Fertility(단어당 토큰 수)가 3.2**에 달하지만, 다국어 150K 어휘 토크나이저는 **1.5**로 절반 이하입니다.
- Fertility가 2배 높으면 ① 실질 컨텍스트 수용량 **50% 축소**, ② Decode 토큰 수 **2배 증가(응답 지연 2배)**, ③ Attention Prefill FLOPs **4배($2^2$) 폭증**이라는 거대한 숨은 세금을 냅니다.
- 또한 검색용 임베딩(1024차원 FP32 = **4 KB/문서**)을 1억 문서에 저장하면 **400 GB RAM**이 필요하지만, **Matryoshka Representation Learning(MRL)**으로 앞 256차원 + INT8 양자화만 잘라 쓰면 **25.6 GB(16배 절감)**로 Recall@10의 98%를 유지합니다.

---

## 2. InfoNCE 대조 손실 & Matryoshka 수식 (`Exact Mechanics`)
배치 크기 $B$의 질의 임베딩 $q_i \in \mathbb{R}^{d}$, 긍정 문서 $d_i^+ \in \mathbb{R}^{d}$, 하드 네거티브 $\{d_{i,j}^-\}$에 대해 온도 $\tau$의 **InfoNCE** 손실과 중첩 차원 집합 $\mathcal{M} = \{128, 256, 512, 1024\}$에 대한 **MRL** 손실은 다음과 같습니다:
$$\mathcal{L}_{\text{InfoNCE}}^{(m)} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(\mathrm{sim}(q_{i,:m}, d_{i,:m}^+)/\tau)}{\sum_{j=1}^{B}\exp(\mathrm{sim}(q_{i,:m}, d_{j,:m}^+)/\tau) + \sum_{k}\exp(\mathrm{sim}(q_{i,:m}, d_{i,k,:m}^-)/\tau)}, \quad \mathcal{L}_{\text{MRL}} = \sum_{m \in \mathcal{M}} w_m \mathcal{L}_{\text{InfoNCE}}^{(m)}$$
- 텐서 shape: 정규화된 유사도 행렬 $S^{(m)} = Q_{:,:m} (D_{:,:m}^+)^T / \tau \in \mathbb{R}^{B \times B}$.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch
import torch.nn.functional as F


def matryoshka_infonce_loss(
    q_emb: torch.Tensor,          # [B, D]
    pos_emb: torch.Tensor,        # [B, D]
    hard_neg_emb: torch.Tensor | None = None,  # [B, K, D]
    mrl_dims: tuple[int, ...] = (64, 128, 256),
    temperature: float = 0.05,
) -> dict[str, float | torch.Tensor]:
    bsz, full_dim = q_emb.shape
    labels = torch.arange(bsz, device=q_emb.device)
    total_loss = torch.tensor(0.0, device=q_emb.device)
    per_dim: dict[str, float] = {}

    for m in mrl_dims:
        if m > full_dim:
            continue
        q_m = F.normalize(q_emb[:, :m], p=2, dim=-1)
        p_m = F.normalize(pos_emb[:, :m], p=2, dim=-1)
        # In-batch negatives similarity matrix: [B, B]
        logits = (q_m @ p_m.T) / temperature
        if hard_neg_emb is not None:
            hn_m = F.normalize(hard_neg_emb[:, :, :m], p=2, dim=-1)  # [B, K, m]
            hn_logits = torch.einsum("bd,bkd->bk", q_m, hn_m) / temperature
            logits = torch.cat([logits, hn_logits], dim=1)  # [B, B + K]
        loss_m = F.cross_entropy(logits, labels)
        total_loss = total_loss + loss_m
        per_dim[f"loss_d{m}"] = round(loss_m.item(), 4)

    return {"loss": total_loss / len(per_dim), **per_dim}


def measure_tokenizer_fertility(token_counts: list[int], word_counts: list[int]) -> dict[str, float]:
    total_toks = sum(token_counts)
    total_words = max(1, sum(word_counts))
    fertility = total_toks / total_words
    return {
        "fertility_tokens_per_word": round(fertility, 3),
        "relative_prefill_flops_vs_1.3": round((fertility / 1.3) ** 2, 2),
    }
```

- **Production Mapping**:
  - `Transformers` / `Sentence-Transformers` (`MatryoshkaLoss`, `MultipleNegativesRankingLoss`): `Qwen3-Embedding`, `BGE-M3`, `E5-Mistral`이 Causal LLM 백본에 Bidirectional/Last-token Pooling + Hard Negative InfoNCE + MRL을 결합해 학습합니다.
  - `vLLM` (`--task embed` / `--task score`): 임베딩과 Cross-Encoder 리랭커를 동일한 서빙 엔진에서 고속 배치 처리합니다.

---

## 4. 표현 모델 비교표 & When NOT to Use (안티패턴)

| 표현 모델 | 어텐션 구조 | 검색 속도 | 세부 문맥 정밀도 | 주요 강점 |
|---|---|---|---|---|
| **Bi-Encoder (Dense + MRL)** | 독립 인코딩 | **~5~10 ms (HNSW)** | 보통 | 저비용 대규모 1차 검색(Recall) |
| **ColBERT (Late Interaction)** | 토큰별 벡터 + MaxSim | ~30 ms | 높음 | Out-of-domain 세밀한 키워드·조건 매칭 |
| **Cross-Encoder Reranker** | `[Q; D]` 조인트 어텐션 | 느림 (Top-50 전용) | **최상** | 최종 상위 5~10개 정밀 재순위화 |

### When NOT to Use (안티패턴)
1. **생성용 디코더 LLM(예: Llama-3-8B-Instruct)의 마지막 토큰 은닉 벡터를 대조 학습 없이 그대로 검색 임베딩으로 사용**: 사전학습 다음 토큰 예측 공간은 의미 유사도와 정렬되어 있지 않아 소형 전용 임베딩 모델보다도 훨씬 낮은 Recall을 보입니다.
2. **하드 네거티브(Hard Negative) 마이닝 없이 랜덤 In-batch Negative만으로 도메인 임베딩 파인튜닝**: 너무 쉬운 오답만 구분하게 되어 실무 유사 문서 간 미세 차이를 전혀 가리지 못합니다.
""",
        spoken_script_ko=(
            "토크나이저와 엘엘엠 기반 임베딩 학습 레벨 쓰리입니다. "
            "한국어 단어당 토큰 수인 퍼틸리티가 두 배 높아지면 컨텍스트 용량은 절반으로 줄고, 디코드 시간은 두 배, 프리필 연산량은 네 배로 폭증합니다. "
            "한편 검색용 임베딩 모델은 생성 모델과 달리 인포엔씨이 대조 손실과 하드 네거티브 마이닝으로 학습해야 하며, "
            "마트료시카 표현 학습을 적용하면 앞 이백오십육 차원만 잘라 써도 메모리 비용을 십육 배 아끼면서 검색 재현율의 구십팔 퍼센트를 유지할 수 있습니다. "
            "주의할 점은 일반 생성 엘엘엠의 은닉 벡터를 대조 학습 없이 그대로 코사인 검색에 쓰면 성능이 매우 떨어진다는 것입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Matryoshka Representation Learning(MRL)은 단일 벡터의 중첩된 앞쪽 차원들에 동시 손실을 부여해 추론 시 저장 용량·지연 예산에 맞춰 최대 14배까지 차원을 무재학습 절단할 수 있게 한다.",
                source_url="https://arxiv.org/abs/2205.13147",
                source_locator="Kusupati et al. (NeurIPS 2022, MRL), Section 3, Eq. (1)",
                experiment_setup="ImageNet 및 대규모 텍스트 검색에서 2048D -> 128D 절단 시 Recall 유지 검증",
            ),
            EvidenceSeed(
                claim_text="LLM2Vec은 디코더 전용 LLM의 Causal Mask를 양방향으로 해제하고 Masked Next Token Prediction과 대조 학습을 거쳐 최상위 텍스트 임베딩 모델로 변환한다.",
                source_url="https://arxiv.org/abs/2404.05961",
                source_locator="BehnamGhader et al. (COLM 2024, LLM2Vec), Section 2-3, Table 1",
                experiment_setup="MTEB 56개 벤치마크에서 Llama-3/Mistral 기반 양방향 임베딩 성능 검증",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="tokenization-embeddings-rerankers",
        level=4,
        title="Pre-tokenization 함정, Byte-Latent 패치 및 다국어 검색 인덱스 양자화",
        body_markdown=r"""# 토크나이저 & LLM 기반 임베딩/리랭커 — Lv.4 실전 함정 & 벡터 양자화

## 1. 정량적 병목 동기 (`Quantitative Why`)
1. **숫자·공백 토크나이저 함정**: 정규식 Pre-tokenizer가 숫자를 3자리씩 끊는 모델에서 `123456`은 `[123, 456]`으로, `12345`는 `[123, 45]`로 자릿수 정렬이 어긋나 산술 오류가 급증합니다(최신 모델은 **1자리 숫자 분할** 채택). 또한 프롬프트 끝에 공백 `" "`을 남기면 다음 토큰이 `" apple"` 대신 `"apple"`로 분절되어 출력 확률이 급변합니다(**Token Healing** 필요).
2. **바이너리 임베딩 양자화**: 1024차원 FP32(4,096 bytes)를 **1-bit Binary Quantization(128 bytes, 32배 절감)**으로 압축해 1차 후보 Top-200을 1ms 안에 추린 뒤 FP16 원본으로 재점수화(Rescoring)하면 **메모리 95% 절감 + 정확도 99% 보존**이 가능합니다.

---

## 2. Binary Rescoring 수식 및 Byte-Latent 패치 구조 (`Exact Mechanics`)
임베딩 $v \in \mathbb{R}^d$의 1비트 양자화 $b(v) = \mathbb{I}[v > 0] \in \{0, 1\}^d$ 간 해밍 거리 $d_H(b(q), b(d)) = \mathrm{popcount}(b(q) \oplus b(d))$는 CPU SIMD 명령 1사이클로 계산됩니다.
- **Byte-Latent Transformer (BLT)**: 고정 BPE 어휘 없이 UTF-8 바이트 스트림의 **엔트로피가 급등하는 지점**에서만 동적으로 패치를 잘라 큰 연산을 할당함으로써 철자·다국어·노이즈 강건성을 확보합니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch


def binary_quantize_and_rescore(
    query: torch.Tensor,      # [D]
    corpus: torch.Tensor,     # [N, D]
    oversample_k: int = 20,
    final_k: int = 5,
) -> dict[str, object]:
    # Step 1: 1-bit sign quantization (32x RAM savings vs FP32)
    q_bin = (query > 0).to(torch.int32)          # [D]
    c_bin = (corpus > 0).to(torch.int32)         # [N, D]
    # Hamming similarity = count of matching sign bits
    hamming_sim = (c_bin == q_bin.unsqueeze(0)).sum(dim=-1)  # [N]
    cand_idx = torch.topk(hamming_sim, k=min(oversample_k, corpus.shape[0])).indices

    # Step 2: Exact cosine rescoring on small oversampled candidate pool
    q_norm = query / query.norm().clamp_min(1e-8)
    c_cand = corpus[cand_idx]
    c_norm = c_cand / c_cand.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    exact_scores = c_norm @ q_norm
    top_local = torch.topk(exact_scores, k=min(final_k, cand_idx.shape[0])).indices
    final_ids = cand_idx[top_local].tolist()
    return {
        "final_doc_indices": final_ids,
        "memory_compression_x": 32.0,
        "oversampled_candidates": int(cand_idx.shape[0]),
    }


def detect_prompt_boundary_pitfalls(prompt: str) -> list[str]:
    issues = []
    if prompt.endswith(" "):
        issues.append("TRAILING_SPACE: Trailing space breaks BPE leading-space token merges.")
    if "\r\n" in prompt:
        issues.append("CRLF_NEWLINES: Normalize to LF to avoid unexpected token splits.")
    return issues
```

- **Production Mapping**:
  - `Qdrant` / `FAISS` (`IndexBinaryFlat`, `ScalarQuantizer`): Binary Quantization + `oversampling=4.0` + `rescore=True` 옵션으로 수억 건 벡터를 저비용 RAM에 수용합니다.
  - `Transformers` / `vLLM` Chat Template: `<|im_start|>`, `<|eot_id|>` 등 특수 토큰 문자열을 일반 텍스트로 잘못 인코딩(`add_special_tokens=False` 누락)하면 모델 지시 추종이 붕괴합니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 벡터 인덱스 압축 | 메모리 절감 | 1차 Recall 손실 | Rescoring 후 Recall |
|---|---|---|---|
| **FP32 원본** | 1x | 0% | 100% |
| **INT8 Scalar Quantization** | 4x | ~0.5% | ~99.8% |
| **1-bit Binary + Oversample Rescore** | **32x** | ~5~12% | **~98.5%** |

### When NOT to Use (안티패턴)
1. **임베딩 차원이 낮은(128D 이하) 모델에 Rescoring 없이 1-bit Binary 단독 사용**: 정보 손실이 과도해 Recall이 20% 이상 하락합니다(512D~1024D + Oversampling Rescoring 조합 필수).
2. **Chat Template을 수동 문자열 이어붙이기로 대충 조합**: 학습 시 쓰인 특수 토큰 ID와 불일치하여 종료 토큰(`<|eot_id|>`)을 못 뱉고 무한 반복합니다.
""",
        spoken_script_ko=(
            "토크나이저 함정과 벡터 양자화 레벨 포입니다. "
            "프롬프트 끝의 공백 하나나 윈도우 줄바꿈 문자가 비피이 토큰 경계를 깨뜨려 생성 품질을 흔들고, 챗 템플릿 특수 토큰이 일반 문자로 잘못 쪼개지면 모델이 멈추지 않고 무한 반복에 빠집니다. "
            "한편 억 단위 문서 검색에서는 임베딩을 일 비트 부호로 양자화해 메모리를 삼십이 배 줄인 뒤, 해밍 거리로 후보를 넉넉히 뽑아 원본 벡터로 재점수화하는 바이너리 리스코어링이 비용과 정확도를 동시에 잡는 표준 해법입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Byte Latent Transformer(BLT)는 고정 어휘 토크나이저 없이 데이터 엔트로피 기반 동적 바이트 패치로 BPE 기반 Llama-3와 동등한 스케일링 성능과 우수한 문자 강건성을 보였다.",
                source_url="https://arxiv.org/abs/2412.09871",
                source_locator="Pagnoni et al. (2024, Meta BLT), Section 3-4, Figure 1",
                experiment_setup="최대 8B 파라미터 4T 바이트 학습에서 BPE Transformer 대비 추론 FLOPs 50% 절감",
            ),
        ],
    ),
    # ==================== Topic 12: sparse-moe-hybrid-ssm (Lv.3, Lv.4) ====================
    StudyDocSeed(
        topic_slug="sparse-moe-hybrid-ssm",
        level=3,
        title="Fine-Grained/Shared MoE, Auxiliary-Loss-Free 라우팅 & Mamba-2/DeltaNet 하이브리드 구현",
        body_markdown=r"""# 프론티어 Sparse MoE & Hybrid SSM — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
Dense 671B 모델은 토큰 1개를 생성할 때 **1.34 TFLOPs**와 **1.34 TB**의 가중치 읽기가 필요해 실시간 서빙이 사실상 불가능합니다.
- **DeepSeek-V3 Fine-Grained + Shared MoE (총 671B, 활성 37B)**: 전체 용량의 **5.5%**만 토큰당 활성화하여 **추론 FLOPs를 18배 절감**하면서도 671B급 지식 용량을 유지합니다.
- 기존 MoE는 라우터 붕괴(모든 토큰이 Expert 1~2개로 몰림)를 막기 위해 **Auxiliary Load-Balancing Loss**를 더했지만, 이 보조 손실이 언어 모델링 본연의 그래디언트를 방해해 Perplexity를 악화시키는 병목이 있었습니다. **Auxiliary-Loss-Free Routing**은 손실 항 대신 라우터 점수에 **동적 바이어스 $b_i$**만 조절해 부하 균형과 모델 품질을 동시에 달성합니다.

---

## 2. Loss-Free MoE 라우팅 및 선형 SSM(DeltaNet) 수식 (`Exact Mechanics`)
토큰 은닉 상태 $u_t \in \mathbb{R}^{d}$, $N_s$개 Shared Expert, $N_r$개 Routed Expert 중심 벡터 $e_i \in \mathbb{R}^{d}$에 대해:
$$s_{i,t} = \sigma(u_t^T e_i), \qquad g'_{i,t} = \begin{cases} s_{i,t} & \text{if } s_{i,t} + b_i \in \mathrm{TopK}(\{s_{j,t} + b_j\}, K) \\ 0 & \text{otherwise} \end{cases}$$
$$h'_t = u_t + \sum_{i=1}^{N_s} \mathrm{FFN}_i^{(s)}(u_t) + \sum_{i=1}^{N_r} \frac{g'_{i,t}}{\sum_j g'_{j,t}} \mathrm{FFN}_i^{(r)}(u_t)$$
- 매 스텝 종료 시 과부하 Expert는 $b_i \leftarrow b_i - \gamma$, 저부하 Expert는 $b_i \leftarrow b_i + \gamma$로 업데이트하되(그래디언트 0!), 실제 가중합 계수 $g'_{i,t}$에는 바이어스 없는 순수 친화도 $s_{i,t}$만 사용합니다.
- **Gated DeltaNet / 선형 어텐션 순환 상태 ($S_t \in \mathbb{R}^{d_k \times d_v}$)**: 컨텍스트 길이 $N$과 무관하게 **고정 크기 $O(1)$ 상태 메모리**를 유지합니다:
$$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^T\right) + \beta_t v_t k_t^T, \qquad o_t = S_t q_t$$

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch
import torch.nn as nn


class LossFreeMoELayer(nn.Module):
    # Fine-grained + Shared Expert MoE with DeepSeek-V3 Auxiliary-Loss-Free bias balancing
    def __init__(self, d_model: int, d_ff: int, num_routed: int = 16, top_k: int = 2, gamma: float = 0.005) -> None:
        super().__init__()
        self.num_routed = num_routed
        self.top_k = top_k
        self.gamma = gamma
        self.router = nn.Linear(d_model, num_routed, bias=False)
        self.register_buffer("routing_bias", torch.zeros(num_routed))
        self.shared_expert = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model)) for _ in range(num_routed)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # x: [B, S, d]
        bsz, seq_len, d = x.shape
        flat = x.reshape(-1, d)  # [T, d]
        scores = torch.sigmoid(self.router(flat))  # [T, E]
        # Bias ONLY affects Top-K selection, never the gating value itself!
        biased_scores = scores + self.routing_bias.unsqueeze(0)
        top_idx = torch.topk(biased_scores, k=self.top_k, dim=-1).indices  # [T, K]
        top_weights = scores.gather(1, top_idx)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        out = self.shared_expert(flat)
        load = torch.zeros(self.num_routed, device=x.device)
        for e_id in range(self.num_routed):
            mask = top_idx == e_id  # [T, K]
            if not mask.any():
                continue
            tok_idx, k_pos = mask.nonzero(as_tuple=True)
            load[e_id] = float(tok_idx.numel())
            expert_out = self.experts[e_id](flat[tok_idx])
            w = top_weights[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, expert_out * w)

        if self.training:
            avg_load = load.mean()
            with torch.no_grad():
                self.routing_bias += self.gamma * torch.sign(avg_load - load)
        return out.reshape(bsz, seq_len, d), load
```

- **Production Mapping**:
  - `vLLM` / `SGLang` (`FusedMoE`, `DeepEP`): Expert 간 토큰 분배를 Python 루프 대신 `Grouped GEMM`과 비동기 All-to-All 커널로 융합 실행합니다.
  - `Transformers` (`DeepseekV3MoE`, `Qwen3Moe`, `Jamba`/`MiniMax-01` Hybrid): 보통 선형/SSM 층 3~7개당 Full Attention 층 1개를 섞는 하이브리드 비율로 장문 기억력과 속도를 동시에 잡습니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 백본 구조 | 토큰당 FLOPs | 장문 KV 메모리 | 정밀 In-Context Recall | 핵심 트레이드오프 |
|---|---|---|---|---|
| **Dense Transformer** | 높음 ($O(P)$) | $O(N)$ | **최상** | 대형화 시 추론 지연·비용 벽 |
| **Sparse MoE (Loss-Free)** | **매우 낮음 ($O(P_{\text{act}})$)** | $O(N)$ | **최상** | 총 HBM 메모리 용량은 전체 $P$만큼 필요 |
| **Hybrid (DeltaNet/Mamba + Attn)** | 낮음 | **극소 (Full Attn 층만 KV)** | 높음 (하이브리드 보완) | 순수 SSM 단독 대비 정밀 복사력 회복 |

### When NOT to Use (안티패턴)
1. **단일 24GB GPU 환경에서 총 파라미터가 80B인 Sparse MoE를 "활성 파라미터가 6B니까 빠르고 가볍다"고 오인해 도입**: 추론 FLOPs는 6B급이지만 **80B 전체 Expert 가중치를 HBM에 올려야 하므로** VRAM 부족으로 CPU 오프로딩 지옥에 빠집니다.
2. **정밀 키-값 복사(예: 10만 토큰 문서에서 특정 UUID 추출)가 핵심인 태스크에 Full Attention이 전혀 없는 순수 선형 SSM 단독 모델 적용**: 고정 크기 상태 행렬 압축 한계로 정밀 복사 정확도가 급락합니다.
""",
        spoken_script_ko=(
            "프론티어 스파스 엠오이와 하이브리드 에스에스엠 레벨 쓰리입니다. "
            "총 육백칠십일 빌리언 모델에서 토큰당 삼십칠 빌리언만 활성화하면 추론 연산량이 열여덟 배 줄어듭니다. "
            "딥시크 브이쓰리의 핵심 혁신인 보조 손실 없는 라우팅은 그래디언트를 방해하는 밸런싱 손실 대신, 과부하 전문가의 선택 바이어스만 미세 조정해 품질 저하 없이 부하를 균등화합니다. "
            "한편 델타넷이나 맘바 같은 선형 순환 층은 고정 크기 상태로 초장문 비용을 줄이되, 정밀한 문맥 복사를 위해 풀 어텐션 층과 하이브리드로 섞어 쓰는 것이 정석입니다. "
            "주의할 안티패턴은 엠오이가 활성 파라미터만 작을 뿐 전체 전문가 가중치가 지피유 메모리에 다 올라가야 한다는 사실을 간과하는 것입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Auxiliary-Loss-Free Load Balancing은 동적 바이어스 항으로만 Top-K 선택을 조정해 기존 Aux Loss 대비 언어 모델링 손실 간섭 없이 더 나은 전문가 부하 균형을 달성했다.",
                source_url="https://arxiv.org/abs/2408.15664",
                source_locator="Wang et al. (2024, Auxiliary-Loss-Free Load Balancing for MoE), Section 3, Eq. (3)-(4)",
                experiment_setup="1B/3B MoE 모델 학습에서 Aux-loss 기반 대비 Perplexity 개선 및 Load Imbalance 감소",
            ),
            EvidenceSeed(
                claim_text="Gated DeltaNet은 지수 감쇠와 Delta Rule 선택적 메모리 덮어쓰기를 결합해 Mamba-2 대비 연관 기억(Associative Recall) 및 하이브리드 장문 성능을 크게 개선했다.",
                source_url="https://arxiv.org/abs/2412.06464",
                source_locator="Yang et al. (ICLR 2025, Gated Delta Networks), Section 3, Eq. (10)",
                experiment_setup="1.3B 스케일 100B 토큰 학습에서 Mamba-2 및 Hybrid Attention 모델 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="sparse-moe-hybrid-ssm",
        level=4,
        title="MoE Router Collapse 진단, Fine-Grained 분할 이득 및 Dense-to-MoE Upcycling",
        body_markdown=r"""# 프론티어 Sparse MoE & Hybrid SSM — Lv.4 장애 진단 & Upcycling

## 1. 정량적 병목 동기 (`Quantitative Why`)
총 FFN 크기를 유지한 채 큰 Expert 8개 중 2개 선택(`8x2`, 조합 수 $\binom{8}{2} = \mathbf{28}$)하는 대신, 크기를 1/4로 쪼개 64개 중 8개 선택(**Fine-Grained MoE**, 조합 수 $\binom{64}{8} \approx \mathbf{4.4\times 10^9}$)하면 **동일한 활성 FLOPs와 메모리에서 조합 표현력이 1억 배 이상** 넓어집니다.
단, Expert 수가 256개로 늘어나면 노드 간 All-to-All 통신에서 특정 Expert에 토큰이 몰리는 **Straggler Imbalance**가 전체 스텝 시간을 2배 지연시키므로, 노드 제한 라우팅(`Top-M nodes` 제한)으로 통신 팬아웃을 통제해야 합니다.

---

## 2. Node-Limited Routing & Upcycling 수학 (`Exact Mechanics`)
- **Node-Limited Routing**: 각 토큰이 최대 $M_{\text{node}} = 4$개 노드 내 Expert로만 라우팅되도록 노드별 상위 친화도 합으로 후보 노드를 먼저 제한하여 통신 복잡도를 $O(N_{\text{nodes}})$에서 $O(M_{\text{node}})$로 상수화합니다.
- **Dense-to-MoE Upcycling**: 기존 Dense 모델의 FFN 가중치 $W_{\text{FFN}} \in \mathbb{R}^{d \times d_{\text{ff}}}$를 $E$개 Expert로 복제(소량 노이즈 섭동 추가)하고 라우터만 신규 초기화하여 **처음부터 학습 대비 40~60% 적은 컴퓨트**로 MoE로 전환합니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math


def diagnose_moe_routing_health(expert_token_counts: list[int]) -> dict[str, object]:
    # Computes routing entropy, max/mean load imbalance, and collapse alerts
    n_experts = len(expert_token_counts)
    total = sum(expert_token_counts)
    if total == 0 or n_experts == 0:
        return {"status": "EMPTY", "imbalance_ratio": 0.0}
    mean_load = total / n_experts
    max_load = max(expert_token_counts)
    dead_experts = sum(1 for c in expert_token_counts if c == 0)
    imbalance = max_load / max(1e-6, mean_load)

    probs = [c / total for c in expert_token_counts if c > 0]
    entropy = -sum(p * math.log(p) for p in probs)
    norm_entropy = entropy / max(1e-6, math.log(n_experts))

    alerts = []
    if imbalance > 2.0:
        alerts.append("LOAD_IMBALANCE: Increase bias update rate gamma or inspect hot-spot tokens.")
    if dead_experts > n_experts * 0.1:
        alerts.append(f"ROUTER_COLLAPSE: {dead_experts}/{n_experts} experts received zero tokens.")
    return {
        "imbalance_ratio": round(imbalance, 2),
        "normalized_entropy": round(norm_entropy, 3),
        "dead_experts": dead_experts,
        "node_fanout_ok": n_experts <= 64 or imbalance <= 1.8,
        "alerts": alerts or ["HEALTHY_ROUTING"],
    }


def upcycle_ffn_weights(ffn_norm: float, num_experts: int) -> dict[str, float]:
    noise_std = 0.01 * ffn_norm
    return {"experts": float(num_experts), "perturb_std": round(noise_std, 5)}
```

- **Production Mapping**:
  - `DeepSpeed` / `Megatron-Core` (`moe_router_topk`, `moe_router_group_topk`): 노드 제한 그룹 라우팅과 Dropless `GroupedGEMM`으로 토큰 손실 없는 MoE 학습을 수행합니다.
  - `vLLM` / `SGLang` (`--enable-expert-parallel`): 대규모 MoE 서빙에서 Expert 가중치를 여러 GPU에 분산 배치해 Decode HBM 대역폭을 확보합니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| MoE 설계 선택 | 표현 조합력 | All-to-All 통신량 | 대표 적용 모델 |
|---|---|---|---|
| **Coarse MoE (`8x2`)** | 낮음 (28조합) | 작음 | Mixtral 8x7B |
| **Fine-Grained + Shared + Node-Limited** | **극대 ($>10^9$조합)** | 노드 상한으로 통제 | DeepSeek-V3, Qwen3-MoE |
| **Dense-to-MoE Upcycling** | 중간 (초기 대칭성 주의) | 중간 | 빠른 도메인/멀티모달 확장 |

### When NOT to Use (안티패턴)
1. **데이터셋이 작은(수십억 토큰 미만) 파인튜닝에 거대 MoE를 처음부터 학습**: Expert별 할당 토큰이 부족해 과적합과 라우터 붕괴가 즉시 발생합니다.
2. **Batch=1 로컬 추론 환경에서 과도하게 잘게 쪼갠 256-Expert MoE를 양자화 없이 실행**: 캐시 지역성 저하와 수많은 소형 GEMM 커널 런치 오버헤드로 Dense 모델보다 느려질 수 있습니다.
""",
        spoken_script_ko=(
            "스파스 엠오이 레벨 포 장애 진단과 업사이클링입니다. "
            "같은 활성 연산량이라도 큰 전문가 여덟 개 대신 잘게 쪼갠 예순네 개 중 여덟 개를 고르는 파인 그레인드 구조는 조합 표현력을 수억 배로 넓혀 줍니다. "
            "다만 전문가가 수백 개로 늘면 특정 노드로 토큰이 몰리는 통신 병목이 생기므로, 노드 제한 라우팅으로 토큰당 방문 노드 수를 상수로 묶고 라우팅 엔트로피와 불균형 지표를 상시 감시해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="DeepSeekMoE는 Fine-grained Expert 분할과 상시 활성 Shared Expert 분리로 기존 Coarse MoE 대비 동일 활성 파라미터에서 높은 전문화 효율을 입증했다.",
                source_url="https://arxiv.org/abs/2401.06066",
                source_locator="Dai et al. (ACL 2024, DeepSeekMoE), Section 3, Figure 2",
                experiment_setup="2B/16B 스케일에서 GShard/Mixtral형 Coarse MoE 대비 동일 컴퓨트 성능 비교",
            ),
        ],
    ),
    # ==================== Topic 13: decoding-sampling-mtp-dllm (Lv.3, Lv.4) ====================
    StudyDocSeed(
        topic_slug="decoding-sampling-mtp-dllm",
        level=3,
        title="Min-p/Nucleus 샘플링, Speculative 무손실 증명, MTP & Diffusion LLM 구현",
        body_markdown=r"""# 디코딩·샘플링·MTP & Diffusion LLM — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
동일한 70B 가중치에서도 디코딩 전략만으로 코드·수학 정확도가 **10~15%p** 달라집니다.
- **High-Temperature Top-p 함정**: 창의적 탐색을 위해 Temperature $T = 1.5$로 높이면 평탄해진 꼬리(Tail) 확률 합이 커져 `Top-p = 0.95`가 **어휘 128K 중 수천 개의 엉뚱한 저확률 노이즈 토큰**까지 통과시켜 문장이 붕괴합니다. **Min-p**는 최댓값 확률 $p_{\max}$에 비례하는 상대 임계치($p_{\text{cut}} = p_{\text{base}} \cdot p_{\max}$)를 적용해 확신이 강할 때는 좁게, 불확실할 때는 넓게 동적 절단합니다.
- **Multi-Token Prediction (`MTP`)**: 다음 1토큰만 예측하는 표준 LM 대신 $t+1, t+2$를 함께 예측하는 경량 헤드를 학습하면 ① 표현력이 높아지고 ② 추론 시 별도 드래프트 모델 없이 **수락률 85~90%의 자체 투기적 디코딩으로 1.8배 가속**됩니다.

---

## 2. Speculative 무손실 증명 & Masked Diffusion 수식 (`Exact Mechanics`)
드래프트 분포 $q(x)$에서 $x \sim q$를 뽑아 확률 $\min(1, p(x)/q(x))$로 수락하고, 거절(확률 $1 - \beta$, 여기서 $\beta = \sum_y \min(p(y), q(y))$) 시 잔차 분포 $p'(x) = \frac{\max(0, p(x) - q(x))}{1 - \beta}$에서 재샘플링하면 최종 확률은 정확히 타깃 분포 $p(x)$와 일치합니다:
$$P(\text{output} = x) = q(x)\min\left(1, \frac{p(x)}{q(x)}\right) + (1 - \beta)\frac{\max(0, p(x) - q(x))}{1 - \beta} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$$
- **Masked Diffusion LLM (`dLLM` / LLaDA)**: 자기회귀 $P(x_t|x_{<t})$ 대신 양방향 어텐션으로 마스크 비율 $t \in (0, 1]$인 시퀀스 $x_t$ (로짓 텐서 shape `[B, S, V]`)의 마스킹 토큰 전체를 병렬 예측하며, 추론 시 신뢰도가 높은 토큰부터 다단계 언마스킹(Remasking)하여 블록 단위로 동시 생성합니다. Failure Mode는 언마스킹 스텝 수가 너무 적을 때 토큰 간 조건부 일관성이 깨지는 현상입니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
import random


def softmax_temp(logits: list[float], temperature: float = 1.0) -> list[float]:
    t = max(1e-5, temperature)
    scaled = [z / t for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def min_p_filter_probs(probs: list[float], min_p: float = 0.05) -> list[float]:
    # Keeps only tokens with prob >= min_p * p_max (adaptive tail truncation)
    p_max = max(probs)
    threshold = min_p * p_max
    filtered = [p if p >= threshold else 0.0 for p in probs]
    total = sum(filtered) or 1.0
    return [p / total for p in filtered]


def speculative_rejection_sample_step(
    p_target: list[float],
    q_draft: list[float],
    rng: random.Random | None = None,
) -> tuple[int, bool]:
    # Exact lossless rejection sampling matching p_target identically
    r = rng or random.Random(42)
    v = len(p_target)
    # 1. Sample candidate from draft q
    u_pick = r.random()
    acc = 0.0
    x = v - 1
    for i, qi in enumerate(q_draft):
        acc += qi
        if u_pick <= acc:
            x = i
            break
    # 2. Accept with probability min(1, p(x) / q(x))
    accept_prob = min(1.0, p_target[x] / max(1e-12, q_draft[x]))
    if r.random() < accept_prob:
        return x, True
    # 3. Reject -> sample from residual distribution norm(max(0, p - q))
    residual = [max(0.0, pi - qi) for pi, qi in zip(p_target, q_draft)]
    res_sum = sum(residual) or 1.0
    u_res = r.random() * res_sum
    acc2 = 0.0
    for i, ri in enumerate(residual):
        acc2 += ri
        if u_res <= acc2:
            return i, False
    return v - 1, False
```

- **Production Mapping**:
  - `vLLM` (`SamplingParams(min_p=0.05, temperature=0.8)`, `--speculative-config '{"method": "deepseek_mtp", "num_speculative_tokens": 2}'`): Min-p 샘플링과 DeepSeek-V3 MTP 네이티브 투기적 디코딩을 바로 지원합니다.
  - `SGLang` / `EAGLE-3`: 타깃 모델의 은닉 피처를 재사용하는 경량 1-layer 드래프트 헤드로 별도 소형 모델 없이 2.5~3.5배 무손실 가속을 구현합니다.

---

## 4. 생성 패러다임 비교표 & When NOT to Use (안티패턴)

| 패러다임 | 분포 보존성 | 병렬 토큰 생성 | KV Cache 재사용 | 주력 적용처 |
|---|---|---|---|---|
| **자기회귀 + Min-p** | 기준 | 1 tok/step | **완벽 (Exact)** | 범용 생성·추론 |
| **MTP / EAGLE Speculative** | **100% Exact** | 2~5 tok/verify | **완벽** | 소배치 초저지연 서빙 |
| **Masked Diffusion LLM (dLLM)** | 근사 (비자기회귀) | 8~64 tok/step | 제한적(블록 캐시 연구 중) | 초고속 코드 인필링·구조 편집 |

### When NOT to Use (안티패턴)
1. **추론·코딩 생성에서 과도한 Repetition Penalty(`> 1.2`) 설정**: 코드의 반복적인 구문(`self.`, `return`, 괄호)과 수학 기호 확률을 억지로 깎아 문법 오류와 논리 붕괴를 유발합니다.
2. **Greedy(`temperature=0`)만 고집해 Pass@K 또는 Best-of-N 탐색 수행**: 모든 샘플이 똑같이 복제되어 Test-Time Compute 확장 이득이 0이 됩니다(`T=0.6~0.8, min_p=0.05` 권장).
""",
        spoken_script_ko=(
            "디코딩과 샘플링, 멀티 토큰 예측 및 디퓨전 엘엘엠 레벨 쓰리입니다. "
            "높은 온도에서 탑 피 샘플링은 확률 꼬리의 수많은 노이즈 토큰을 통과시켜 문장이 무너지기 쉽지만, 민 피 샘플링은 최댓값 확률에 비례해 임계치를 동적으로 조절하므로 확신이 강할 때와 다양성이 필요할 때를 모두 매끄럽게 처리합니다. "
            "투기적 디코딩은 거절 시 타깃과 드래프트 분포의 양수 잔차에서 재샘플링함으로써 최종 확률 분포가 타깃 모델과 수학적으로 백 퍼센트 동일함을 보장합니다. "
            "또한 엠티피 헤드는 별도 드래프트 모델 없이 자체적으로 다음 여러 토큰을 제안해 속도를 높이며, 디퓨전 엘엘엠은 마스크된 여러 토큰을 병렬로 채우는 비자기회귀 대안으로 부상하고 있습니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Min-p 샘플링은 최댓값 토큰 확률에 비례하는 동적 절단 임계치를 적용해 고온도(T>=1.0)에서도 일관성과 창의성의 균형을 Top-p/Top-k 대비 크게 개선했다.",
                source_url="https://arxiv.org/abs/2407.01082",
                source_locator="Nguyen et al. (ICLR 2025, Turning Up the Heat: Min-p Sampling), Section 3, Eq. (2)",
                experiment_setup="GPQA, GSM8K, Creative Writing에서 온도별 Top-p vs Min-p 정확도·품질 비교",
            ),
            EvidenceSeed(
                claim_text="LLaDA(Masked Diffusion LLM, 8B)는 양방향 마스크 예측만으로 자기회귀 Llama-3 8B에 필적하는 성능과 역방향 문맥 추론(Reversal Curse 극복)을 입증했다.",
                source_url="https://arxiv.org/abs/2502.09992",
                source_locator="Nie et al. (2025, Large Language Diffusion Models / LLaDA), Section 3-4, Table 1",
                experiment_setup="2.3T 토큰 사전학습 8B dLLM vs Llama-3-8B 벤치마크 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="decoding-sampling-mtp-dllm",
        level=4,
        title="Minimum Bayes Risk(MBR), Best-of-N 탐색과 Test-Time Compute 최적 배분",
        body_markdown=r"""# 디코딩·샘플링·MTP & Diffusion LLM — Lv.4 Test-Time 탐색 전략

## 1. 정량적 병목 동기 (`Quantitative Why`)
Snell et al.(ICLR 2025)의 Test-Time Scaling 실증에서, 동일 FLOPs 예산일 때 **14배 더 큰 모델을 1번 호출하는 것보다 소형 모델이 16~64개 후보를 샘플링해 검증·집계(Self-Consistency / Best-of-N / MBR)하는 것이 쉬운~중간 난이도 문제에서 더 높은 정확도**를 달성합니다.
반면 검증기가 없는 일반 번역·요약에서는 단순 Majority Voting이 불가능하므로, 후보 $N$개 간 쌍대 유사도 기댓값이 최대인 합의 후보를 고르는 **Minimum Bayes Risk (MBR)** 디코딩이 환각을 줄입니다.

---

## 2. MBR 및 Pass@K 수식 (`Exact Mechanics`)
후보 집합 $\mathcal{Y} = \{y_1, \dots, y_N\} \sim \pi_\theta(\cdot|x)$와 유사도 효용 함수 $u(y, y')$에 대해 MBR 출력과 $n$개 샘플 중 $c$개 정답일 때의 불편 `Pass@k` 추정량:
$$y_{\text{MBR}} = \arg\max_{y \in \mathcal{Y}} \frac{1}{N} \sum_{j=1}^{N} u(y, y_j), \qquad \mathrm{pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}$$
- 복잡도: MBR은 쌍대 비교 $O(N^2)$이므로 $N \le 32$ 구간에서 임베딩 코사인 유사도 행렬곱 $E E^T \in \mathbb{R}^{N \times N}$ 1회로 수 밀리초 만에 계산합니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
import torch


def mbr_select_consensus(candidate_embeddings: torch.Tensor) -> tuple[int, list[float]]:
    # candidate_embeddings: normalized [N, D] -> selects candidate maximizing mean similarity
    sim_matrix = candidate_embeddings @ candidate_embeddings.T  # [N, N]
    mean_utility = sim_matrix.mean(dim=1)  # [N]
    best_idx = int(torch.argmax(mean_utility).item())
    return best_idx, [round(x, 4) for x in mean_utility.tolist()]


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    # Codex / HumanEval exact numerically stable pass@k estimator
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - (k / i)
    return round(1.0 - prod, 4)


def allocate_test_time_budget(
    difficulty_tier: int,
    small_single_acc: float,
    has_verifier: bool,
) -> dict[str, object]:
    # Routes compute between Best-of-N parallel sampling, MBR consensus, and escalation.
    if small_single_acc < 0.03 or difficulty_tier >= 5:
        return {"strategy": "escalate_frontier_model", "num_samples": 1}
    if has_verifier:
        n_samples = 8 if difficulty_tier <= 2 else 32
        return {"strategy": "best_of_n_verifier", "num_samples": n_samples}
    n_samples = 6 if difficulty_tier <= 2 else 16
    return {"strategy": "mbr_consensus", "num_samples": n_samples}
```

- **Production Mapping**:
  - `vLLM` (`SamplingParams(n=16, temperature=0.7, min_p=0.05)`): 프롬프트 Prefix KV를 Copy-on-Write로 16개 병렬 샘플이 공유하므로 16배가 아닌 **~2~3배 비용**으로 Best-of-N / MBR 후보를 생성할 수 있습니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| Test-Time 전략 | 검증기 필요 여부 | 추가 비용 (Prefix 공유 시) | 최적 영역 |
|---|---|---|---|
| **Majority Voting** | 불필요 (최종 답 추출) | ~2~3x | 단답형 수학·객관식 |
| **Best-of-N + Verifier** | 필수 (단위 테스트/RM) | ~2~4x | 코딩, SQL, 형식 증명 |
| **MBR Consensus** | 불필요 (임베딩/BLEURT) | ~2~3x | 번역, 장문 요약, 개방형 QA |

### When NOT to Use (안티패턴)
1. **매우 어려운 문제(단일 시도 정답률 `p < 1%`)에 소형 모델 Best-of-16 적용**: 16번 뽑아도 정답이 0개이므로 이 구간에서는 더 큰 추론 모델로 에스컬레이션해야 합니다.
2. **단위 테스트 검증기가 있는 코딩 문제에 검증 없이 Majority Voting만 사용**: 틀린 인기 코드가 소수의 통과 코드를 투표로 이겨버리는 오류를 범합니다.
""",
        spoken_script_ko=(
            "디코딩 레벨 포, 테스트 타임 컴퓨트 최적 배분입니다. "
            "쉬운 문제나 중간 난이도 문제에서는 거대 모델을 한 번 부르는 것보다 작은 모델로 열여섯 개 후보를 뽑아 프리픽스 캐시를 공유하며 검증하거나 합의하는 편이 훨씬 비용 효율적입니다. "
            "정답 형식이 없는 번역이나 요약에서는 후보 간 평균 유사도가 가장 높은 답을 고르는 엠비알 디코딩이 환각을 줄여 줍니다. "
            "반대로 소형 모델 정답률이 일 퍼센트 미만인 극난도 문제에서는 아무리 여러 번 뽑아도 소용없으므로 상위 추론 모델로 에스컬레이션해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="동일 FLOPs 예산에서 문제 난이도에 따라 최적의 Test-Time Compute(병렬 샘플링 vs 순차 수정)를 동적 배분하면 14배 큰 모델의 1회 추론을 능가할 수 있다.",
                source_url="https://arxiv.org/abs/2408.03314",
                source_locator="Snell et al. (ICLR 2025, Scaling LLM Test-Time Compute Optimally), Section 4-5, Figure 1",
                experiment_setup="MATH 벤치마크 난이도 1~5 구간별 14x 모델 vs Test-Time 최적 배분 비교",
            ),
        ],
    ),
    # ==================== Topic 14: pretraining-midtraining-scaling (Lv.3, Lv.4) ====================
    StudyDocSeed(
        topic_slug="pretraining-midtraining-scaling",
        level=3,
        title="3단계 사전학습(Base→Long-Context→Mid-Training), MinHash 정제 & Inference-Optimal Scaling",
        body_markdown=r"""# 3단계 사전학습 · 데이터 · 스케일링 과학 — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
Chinchilla 법칙은 사전학습 컴퓨트만 최소화할 때 모델 파라미터 $N$당 **약 20토큰**($D = 20N$, 예: 8B 모델에 160B 토큰)이 최적이라고 제시했습니다.
하지만 Llama-3 8B나 Qwen3 8B는 Chinchilla 최적의 **100배에 달하는 15T~36T 토큰으로 Over-training**합니다! 왜일까요?
- 70B 모델을 Chinchilla 최적으로 학습하면 학습비는 같아도 **서빙 요청 10억 건(1조 출력 토큰)에서 추론 비용이 8B 대비 9배 폭증**하기 때문입니다(**Inference-Optimal Scaling**).
- 또한 웹 크롤링 원본(Common Crawl 100T+ 토큰)에는 **30~50%의 근사 중복(Near-duplicate)과 스팸**이 섞여 있어, `MinHash LSH` 중복 제거와 교육 품질 분류기(`FineWeb-Edu`) 필터링만으로 동일 컴퓨트에서 MMLU/GSM8K 성능을 **5~12%p** 끌어올립니다.

---

## 2. Chinchilla vs Inference-Optimal 총비용 수식 & WSD 스케줄 (`Exact Mechanics`)
사전학습 FLOPs $C_{\text{train}} \approx 6 N D$, 배포 생애주기 총 추론 토큰 $D_{\text{inf}}$(FLOPs $\approx 2 N D_{\text{inf}}$)에 대한 총 컴퓨트 최소화:
$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad \min_{N, D} \left(6 N D + 2 N D_{\text{inf}}\right) \quad \text{s.t. } L(N, D) \le L_{\text{target}}$$
- $D_{\text{inf}} \gg D$일수록 최적 $N^*$은 작아지고 $D^*/N^*$ 비율은 20에서 **500~2,000+**로 급격히 상승합니다.
- **3단계 현대 사전학습 & WSD (Warmup-Stable-Decay) 스케줄**:
  1. **Base Pre-training (Stable LR)**: 광범위 정제 웹·코드·책 코퍼스(85~90% 토큰).
  2. **Long-Context Extension**: RoPE 기저 $\theta$ 상향($10^4 \to 10^6$) + 장문 문서·저장소 단위 코드.
  3. **Mid-Training / Annealing (Decay LR)**: 학습률이 급감하는 마지막 5~10% 구간에 초고순도 수학·코드·합성 추론 데이터를 집중 투입 → 손실이 수직 하강하며 SFT 이전 기초 추론력이 도약합니다! (MinHash 중복 제거 복잡도 $O(N \cdot k)$ 및 Failure Mode인 Model Collapse 차단 필수).

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import hashlib
import math


def minhash_signature(text: str, num_perm: int = 32, shingle_k: int = 5) -> list[int]:
    # Lightweight MinHash signature for O(1) near-duplicate web corpus filtering
    words = text.lower().split()
    shingles = {" ".join(words[i : i + shingle_k]) for i in range(max(1, len(words) - shingle_k + 1))}
    sig: list[int] = []
    for seed in range(num_perm):
        min_h = (1 << 64) - 1
        for sh in shingles:
            h = int.from_bytes(hashlib.blake2b(f"{seed}:{sh}".encode(), digest_size=8).digest(), "little")
            if h < min_h:
                min_h = h
        sig.append(min_h)
    return sig


def jaccard_from_minhash(sig_a: list[int], sig_b: list[int]) -> float:
    matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return round(matches / max(1, len(sig_a)), 4)


def wsd_learning_rate(step: int, warmup_steps: int, stable_end: int, total_steps: int, peak_lr: float) -> float:
    # Warmup-Stable-Decay schedule enabling flexible checkpoint branching for Mid-training Annealing
    if step < warmup_steps:
        return peak_lr * (step / max(1, warmup_steps))
    if step < stable_end:
        return peak_lr
    decay_progress = min(1.0, (step - stable_end) / max(1, total_steps - stable_end))
    return peak_lr * (1.0 - math.sqrt(decay_progress))


def estimate_inference_aware_total_flops(
    params_b: float, train_tokens_t: float, lifetime_inf_tokens_t: float
) -> dict[str, float]:
    train_zflops = 6.0 * params_b * train_tokens_t       # 1e21 FLOPs (ZettaFLOPs)
    inf_zflops = 2.0 * params_b * lifetime_inf_tokens_t
    return {
        "train_zflops": round(train_zflops, 2),
        "inference_zflops": round(inf_zflops, 2),
        "tokens_per_param": round((train_tokens_t * 1e12) / (params_b * 1e9), 1),
    }
```

- **Production Mapping**:
  - `HuggingFace` `Datatrove` (FineWeb 파이프라인): URL 필터링 → `MinHash LSH` 중복 제거 → 교육 품질 분류기 스코어링으로 수십 TB 웹 데이터를 분산 정제합니다.
  - `PyTorch` `Torchtitan` / `DeepSpeed` / `Megatron-LM`: `WSD` 스케줄을 쓰면 Cosine 스케줄과 달리 사전에 총 토큰 수를 고정하지 않고, Stable 체크포인트에서 여러 Mid-training 데이터 믹스 Annealing 실험을 자유롭게 분기할 수 있습니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 학습률/스케일링 설계 | 총 토큰 사전 고정 | Mid-training 분기 유연성 | 배포 서빙 총비용 |
|---|---|---|---|
| **Cosine + Chinchilla (`20N`)** | 필수 | 매우 낮음 (재학습 필요) | 높음 (모델 비대화) |
| **WSD + Over-training (`1000N+`)** | **불필요** | **최상 (체크포인트 분기)** | **최저 (소형 고성능)** |

### When NOT to Use (안티패턴)
1. **중복 제거 없는 웹 코퍼스(보일러플레이트·광고 반복)로 학습**: 모델 용량이 동일 문구 암기에 낭비되고, 생성 시 반복 루프와 개인정보 암기 유출 위험이 급증합니다.
2. **생성 모델이 만든 합성 데이터를 원문 검증·실제 데이터 혼합 없이 세대마다 재귀 재학습**: 분포 꼬리가 소멸하며 어휘와 추론이 붕괴하는 **Model Collapse**가 발생합니다.
""",
        spoken_script_ko=(
            "삼단계 사전학습과 데이터 엔지니어링, 스케일링 법칙 레벨 쓰리입니다. "
            "친칠라 법칙은 학습 비용만 따질 때 파라미터당 이십 토큰이 최적이라 했지만, 실제로 수억 번 서빙되는 팔 빌리언 모델은 추론 비용까지 합산해 파라미터당 천 토큰 이상으로 과잉 학습하는 것이 총비용 최적입니다. "
            "현대 사전학습은 베이스 학습, 장문 컨텍스트 확장, 그리고 학습률이 내려가는 마지막 구간에 고순도 수학과 코드 데이터를 집중 투입하는 미드트레이닝 어닐링 삼단계로 나뉩니다. "
            "여기에 코사인 대신 더블유에스디 스케줄을 쓰면 안정 구간 체크포인트에서 다양한 어닐링 데이터 배합을 자유롭게 실험할 수 있으며, 민해시 중복 제거와 품질 분류기가 컴퓨트 효율을 극적으로 높입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="WSD(Warmup-Stable-Decay) 스케줄은 Decay(Annealing) 단계에서 고품질 데이터 투입 시 손실이 급락하며, 총 학습 길이를 사전에 고정하지 않고도 Cosine과 동등 이상의 성능을 낸다.",
                source_url="https://arxiv.org/abs/2404.06395",
                source_locator="Hu et al. (COLM 2024, MiniCPM), Section 2.2 (WSD Learning Rate Scheduler)",
                experiment_setup="1.2B/2.4B 모델 사전학습에서 Cosine vs WSD 손실 곡선 및 어닐링 분기 실험",
            ),
            EvidenceSeed(
                claim_text="FineWeb-Edu 분류기 기반 교육적 품질 필터링과 MinHash 중복 제거는 동일 학습 토큰에서 비필터링 웹 데이터 대비 MMLU/ARC 성능을 대폭 향상시킨다.",
                source_url="https://arxiv.org/abs/2406.17557",
                source_locator="Penedo et al. (NeurIPS 2024 Datasets & Benchmarks, FineWeb), Section 4, Figure 6",
                experiment_setup="15T 토큰 FineWeb 코퍼스 1.8B 모델 소거 실험(Ablation)",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="pretraining-midtraining-scaling",
        level=4,
        title="μP 하이퍼파라미터 무탐색 전이, Loss Spike 진단 및 합성 데이터 Model Collapse 방어",
        body_markdown=r"""# 3단계 사전학습 · 데이터 · 스케일링 과학 — Lv.4 학습 안정성 & $\mu\text{P}$

## 1. 정량적 병목 동기 (`Quantitative Why`)
70B~500B 모델 1회 하이퍼파라미터 튜닝에는 **수백만 달러 상당의 GPU 시간**이 듭니다. 표준 파라미터화(SP)에서는 모델 너비 $d$가 4배 커지면 최적 학습률 $\eta^*$가 4~8배 달라져 매번 다시 탐색해야 하지만, **$\mu\text{P}$ (Maximal Update Parameterization)**는 **40M 소형 프록시 모델에서 찾은 최적 LR을 100B 모델로 오차 없이 그대로(Zero-shot) 전이**시킵니다.
또한 대규모 학습 도중 어텐션 로짓 $QK^T/\sqrt{d}$가 폭주하는 **Loss Spike**는 `QK-Norm`과 `z-loss`($10^{-4} \log^2 Z$)만으로 사전 차단할 수 있습니다.

---

## 2. $\mu\text{P}$ 스케일링 규칙 및 z-loss 수식 (`Exact Mechanics`)
너비 스케일 배수 $m = d_{\text{large}} / d_{\text{proxy}}$에 대해 $\mu\text{P}$(AdamW 기준)는 층 유형별 초기화 분산과 학습률을 다음과 같이 스케일링합니다:
- 입력 임베딩: $\eta \propto 1$, 출력 언임베딩: $\eta \propto m^{-1}$, 은닉 행렬 가중치 $W \in \mathbb{R}^{d \times d}$: $\mathrm{Var}(W_0) \propto m^{-1},\; \eta \propto m^{-1}$.
- **z-loss 안정화**: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_z \cdot \left(\log \sum_v e^{z_v}\right)^2$ ($\lambda_z \approx 10^{-4}$)로 로짓의 절대 오프셋 표류를 억제합니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch
import torch.nn.functional as F


def mup_layer_hyperparams(proxy_width: int, target_width: int, base_lr: float = 1e-3) -> dict[str, dict[str, float]]:
    # Maximal Update Parameterization (muP) scaling rules for AdamW
    m = target_width / float(proxy_width)
    return {
        "embedding": {"lr": base_lr, "init_std_scale": 1.0},
        "hidden_linear": {"lr": base_lr / m, "init_std_scale": 1.0 / (m ** 0.5)},
        "lm_head": {"lr": base_lr / m, "init_std_scale": 1.0 / m, "output_mult": 1.0 / m},
    }


def cross_entropy_with_z_loss(
    logits: torch.Tensor,   # [B*S, V]
    targets: torch.Tensor,  # [B*S]
    z_weight: float = 1e-4,
) -> tuple[torch.Tensor, float]:
    ce = F.cross_entropy(logits, targets)
    log_z = torch.logsumexp(logits, dim=-1)
    z_loss = z_weight * (log_z ** 2).mean()
    return ce + z_loss, round(log_z.abs().mean().item(), 3)


def detect_loss_spike(loss_history: list[float], z_thresh: float = 3.5) -> dict[str, object]:
    # Triggers batch skip or checkpoint rollback when loss jumps far above rolling baseline.
    if len(loss_history) < 6:
        return {"spike": False, "action": "continue"}
    window = loss_history[-6:-1]
    mean_v = sum(window) / len(window)
    var_v = sum((v - mean_v) ** 2 for v in window) / len(window)
    std_v = max(1e-4, var_v ** 0.5)
    z_score = (loss_history[-1] - mean_v) / std_v
    is_spike = z_score > z_thresh
    action = "skip_batch_and_check_qk_norm" if is_spike else "continue"
    return {"spike": is_spike, "z_score": round(z_score, 2), "action": action}
```

- **Production Mapping**:
  - `Transformers` / `Qwen3` / `Gemma-2`: `QK-Norm`(Query/Key에 RMSNorm 적용)과 `Logit Soft-capping`으로 대규모 사전학습 Loss Spike를 원천 억제합니다.
  - `PyTorch` `mup` 라이브러리: 50M 프록시에서 30분 만에 찾은 LR·초기화 설정을 수십 B 본 학습에 그대로 적용합니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 안정화 기법 | 타깃 실패 모드 | 연산 오버헤드 | 실전 채택도 |
|---|---|---|---|
| **QK-Norm** | 어텐션 로짓 폭주 & 엔트로피 붕괴 | `< 0.5%` | **매우 높음 (현대 표준)** |
| **Router/LM z-loss** | Softmax 오프셋 표류 및 FP16/BF16 발산 | `< 0.1%` | 높음 (PaLM, OLMo, MoE) |
| **$\mu\text{P}$ 파라미터화** | 스케일업 시 최적 LR 탐색 실패 | 0% | 높음 (Cerebras, MiniCPM 등) |

### When NOT to Use (안티패턴)
1. **Loss Spike 발생 시 원인(배치 데이터 오염·로짓 발산)을 진단하지 않고 학습률만 1/10로 급격히 낮추어 계속 진행**: 이후 구간에서 수렴 속도가 영구적으로 죽어 Under-trained 모델이 됩니다(문제 배치 스킵 + QK-Norm/체크포인트 롤백이 정석).
2. **합성 데이터만으로 100% Mid-training 구성**: 실제 인간 작성 코드·문서와 검증 필터(단위 테스트·실행 검증)를 혼합하지 않으면 모델 분포 다양성이 붕괴합니다.
""",
        spoken_script_ko=(
            "사전학습 안정성과 뮤피 스케일링 레벨 포입니다. "
            "대형 모델 학습에서 학습률을 매번 새로 찾으면 천문학적인 비용이 들지만, 뮤피 파라미터화를 쓰면 사십 메가 소형 프록시 모델에서 찾은 최적 학습률을 백 빌리언 모델로 오차 없이 그대로 전이할 수 있습니다. "
            "또한 학습 도중 손실이 갑자기 치솟는 로스 스파이크는 어텐션 로짓 폭주가 주원인이므로, 쿼리와 키에 정규화를 거는 큐케이 노름과 로그 분배함수의 제곱을 억제하는 제트 로스를 기본으로 넣어 두어야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Tensor Programs V(μP)는 모델 너비 증가에 따라 은닉층 학습률과 초기화 분산을 비례 축소함으로써 소형 모델에서 튜닝한 하이퍼파라미터를 초대형 모델로 제로샷 전이시킨다.",
                source_url="https://arxiv.org/abs/2203.03466",
                source_locator="Yang et al. (ICML 2022, Tensor Programs V / μP), Section 3, Table 3",
                experiment_setup="40M 프록시 -> 6.7B GPT-3 스케일 하이퍼파라미터 제로샷 전이 검증",
            ),
            EvidenceSeed(
                claim_text="Shumailov et al.(Nature 2024)은 검증 없는 생성 모델 출력으로 재귀 재학습을 반복하면 저확률 꼬리 분포가 소실되어 Model Collapse가 발생함을 증명했다.",
                source_url="https://www.nature.com/articles/s41586-024-07566-y",
                source_locator="Shumailov et al. (Nature 2024, AI models collapse when trained on recursively generated data), Fig. 1-2",
                experiment_setup="다세대 합성 텍스트 재귀 학습에서 Perplexity 발산 및 분포 꼬리 붕괴 측정",
            ),
        ],
    ),
    # ==================== Topic 15: quantization-algorithms-fp8-spinquant (Lv.3, Lv.4) ====================
    StudyDocSeed(
        topic_slug="quantization-algorithms-fp8-spinquant",
        level=3,
        title="GPTQ, AWQ 중요 채널 보호, SmoothQuant & SpinQuant/QuaRot 양자화 알고리즘 구현",
        body_markdown=r"""# 알고리즘 양자화 심화 — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
70B 모델 가중치를 단순 Round-to-Nearest(`RTN`) INT4로 자르면 메모리 크기는 **140 GB → 35 GB(4배 절감)**가 되지만, 특정 입력 채널(상위 1%)에 활성화 이상치가 집중되어 있어 Perplexity가 **5.5 → 18.0+로 붕괴**합니다.
- **AWQ (Activation-Aware Weight Quantization)**: 전체 가중치 중 단 **0.1~1%의 Salient 채널**만 활성화 크기 기반으로 스케일 업($s_j > 1$)해 보호하면, 혼합 정밀도 커널 없이도 4비트 Perplexity 붕괴를 거의 완벽히 막습니다.
- **SmoothQuant (W8A8)**: 활성화 $X$의 뾰족한 이상치 난이도를 가중치 $W$ 쪽으로 수식적으로 이관($Y = (X \mathrm{diag}(s)^{-1})(\mathrm{diag}(s) W)$)해 W8A8 INT8 행렬곱 정확도를 보존합니다.

---

## 2. AWQ·SmoothQuant·GPTQ 수식 및 텐서 Shape (`Exact Mechanics`)
입력 활성화 $X \in \mathbb{R}^{T \times C_{\text{in}}}$, 가중치 $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$에 대해:
1. **SmoothQuant / AWQ 채널 등가 스케일링**:
   $$s_j = \frac{\max(|X_{:,j}|)^\alpha}{\max(|W_{:,j}|)^{1-\alpha}} \in \mathbb{R}^{C_{\text{in}}}, \qquad \hat{Y} = Q(X \cdot \mathrm{diag}(s)^{-1}) \cdot Q(\mathrm{diag}(s) \cdot W^T)$$
2. **GPTQ (Optimal Brain Quantization 근사)**: 헤시안 $H = 2 X^T X \in \mathbb{R}^{C_{\text{in}} \times C_{\text{in}}}$의 역행렬을 이용해 열 $q$의 양자화 오차 $(w_q - \mathrm{quant}(w_q))$를 아직 양자화하지 않은 나머지 열에 보상 업데이트:
   $$\delta_F = -\frac{w_q - \mathrm{quant}(w_q)}{[H^{-1}]_{qq}} \cdot (H^{-1})_{q, F}$$

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch


def groupwise_int4_quant_dequant(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    # Symmetric group-wise 4-bit quantization (range [-7, 7])
    orig_shape = w.shape
    w_grp = w.reshape(-1, group_size)
    scale = (w_grp.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-7)
    q = torch.clamp(torch.round(w_grp / scale), -7.0, 7.0)
    return (q * scale).reshape(orig_shape)


def awq_search_best_scales(
    w: torch.Tensor,          # [C_out, C_in]
    x_calib: torch.Tensor,    # [T, C_in] calibration activations
    group_size: int = 64,
    grid_steps: int = 10,
) -> dict[str, object]:
    # Grid search optimal alpha in [0, 1] minimizing ||X W^T - X diag(s)^-1 Q(diag(s) W^T)||^2
    with torch.no_grad():
        ref_out = x_calib @ w.T
        act_scale = x_calib.abs().mean(dim=0).clamp_min(1e-5)  # [C_in]
        best_alpha = 0.0
        best_mse = float("inf")
        best_s = torch.ones_like(act_scale)

        for i in range(grid_steps + 1):
            alpha = i / float(grid_steps)
            s = act_scale.pow(alpha)
            s = s / (s.max() * s.min()).sqrt().clamp_min(1e-5)
            w_scaled = w * s.unsqueeze(0)
            w_q = groupwise_int4_quant_dequant(w_scaled, group_size=group_size) / s.unsqueeze(0)
            mse = ((ref_out - (x_calib @ w_q.T)) ** 2).mean().item()
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
                best_s = s

        rtn_w = groupwise_int4_quant_dequant(w, group_size=group_size)
        rtn_mse = ((ref_out - (x_calib @ rtn_w.T)) ** 2).mean().item()
    return {
        "best_alpha": best_alpha,
        "rtn_mse": round(rtn_mse, 6),
        "awq_mse": round(best_mse, 6),
        "error_reduction_pct": round((1.0 - best_mse / max(1e-12, rtn_mse)) * 100.0, 1),
    }
```

- **Production Mapping**:
  - `AutoAWQ` / `llm-compressor` + `vLLM` (`--quantization awq_marlin` 또는 `--quantization fp8`): AWQ는 캘리브레이션 데이터에 과적합하지 않아 일반화 성능이 뛰어나며, `FP8`은 H100/B200에서 별도 캘리브레이션 없는 동적 블록 양자화로 표준화되었습니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 양자화 기법 | 대상 비트 | 이상치 해결 원리 | 캘리브레이션 과적합 위험 |
|---|---|---|---|
| **GPTQ** | W4A16 | 2차 헤시안 오차 보상 | 중간 (캘리브레이션 도메인 민감) |
| **AWQ** | W4A16 | 상위 1% 활성 채널 등가 스케일 보호 | **매우 낮음** |
| **SpinQuant / QuaRot** | **W4A4KV4** | 학습형/직교 Hadamard 회전으로 이상치 분산 | 낮음 (초저비트 활성화·KV까지 압축) |

### When NOT to Use (안티패턴)
1. **코딩·한국어 추론 모델을 영어 위키피디아 128문장만으로 GPTQ 캘리브레이션**: 활성화 분포가 다른 한국어·코드 도메인에서 정확도가 급락합니다(다양한 타깃 도메인 캘리브레이션 또는 AWQ/FP8 사용).
2. **추론 모델(R1/o1 계열)의 7B 소형 모델을 무분별하게 2~3비트로 극한 양자화**: 긴 사고 사슬 도중 누적되는 작은 로짓 오차가 최종 정답률을 20~30%p 무너뜨립니다.
""",
        spoken_script_ko=(
            "알고리즘 양자화 심화 레벨 쓰리입니다. "
            "단순 사비트 반올림이 실패하는 이유는 활성화 값의 상위 일 퍼센트 채널에 이상치가 몰려 있기 때문입니다. "
            "에이더블유큐는 활성화가 큰 중요 채널의 가중치만 스케일을 키워 보호하고 입력 쪽에서 역스케일을 곱해 수학적으로 동등하게 상쇄함으로써, 캘리브레이션 과적합 없이 사비트 정확도를 지켜냅니다. "
            "여기에 활성화와 케이브이 캐시까지 사비트로 줄이려면 스핀퀀트나 쿼롯처럼 직교 하다마드 회전으로 이상치를 모든 채널에 골고루 분산시켜야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="AWQ는 가중치가 아닌 활성화 크기 분포를 관찰해 상위 1% Salient 채널만 등가 스케일링으로 보호함으로써 GPTQ 대비 우수한 일반화 및 하드웨어 친화적 W4A16 가속을 달성했다.",
                source_url="https://arxiv.org/abs/2306.00978",
                source_locator="Lin et al. (MLSys 2024 Best Paper, AWQ), Section 3, Figure 2",
                experiment_setup="LLaMA/Vicuna/CodeLlama W4A16 Perplexity 및 TinyChat 커널 속도 비교",
            ),
            EvidenceSeed(
                claim_text="SpinQuant는 직교 회전 행렬 자체를 Cayley SGD로 최적화하여 고정 Hadamard 회전(QuaRot) 대비 W4A4KV4 제로샷 정확도 격차를 절반 이상 추가 축소했다.",
                source_url="https://arxiv.org/abs/2405.16406",
                source_locator="Liu et al. (ICLR 2025, SpinQuant), Section 3-4, Table 1",
                experiment_setup="Llama-3-8B/70B W4A4KV4 8개 제로샷 추론 벤치마크 평가",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="quantization-algorithms-fp8-spinquant",
        level=4,
        title="QAT(Quantization-Aware Training), Blockwise FP8 및 NVFP4 하드웨어 정합성",
        body_markdown=r"""# 알고리즘 양자화 심화 — Lv.4 QAT & 네이티브 FP8/NVFP4

## 1. 정량적 병목 동기 (`Quantitative Why`)
Llama-3-8B처럼 15T 토큰으로 극한 Over-training된 모델은 가중치 엔트로피가 꽉 차 있어 Post-Training Quantization(PTQ)만으로 4비트를 씌우면 이전 세대 모델보다 **2배 이상 큰 정확도 손실**이 발생합니다(**Over-training → Quantization Degradation** 법칙).
이를 극복하기 위해 마지막 1~5% 학습 구간에 Fake Quantization을 넣는 **QAT**와, 텐서 전체가 아닌 **1×128 / 128×128 미세 블록 단위 스케일링 FP8(DeepSeek-V3)** 및 **16원소 블록 NVFP4(Blackwell)**가 프론티어 표준으로 자리 잡았습니다.

---

## 2. Straight-Through Estimator(QAT) & Fine-Grained Block FP8 수식 (`Exact Mechanics`)
- **QAT (Straight-Through Estimator)**: 순전파는 양자화 $\hat{w} = s \cdot \mathrm{clamp}(\mathrm{round}(w/s), -q_{\max}, q_{\max})$를 쓰고, 역전파는 미분 불능 `round`를 항등 함수로 통과시켜($\frac{\partial \hat{w}}{\partial w} \approx 1$) 양자화 오차에 견디는 평탄한 손실 지형으로 가중치를 이동시킵니다.
- **Fine-Grained FP8**: 활성화 $X \in \mathbb{R}^{M \times K}$는 $1 \times 128$ 타일마다, 가중치 $W \in \mathbb{R}^{K \times N}$는 $128 \times 128$ 블록마다 독립 FP32 스케일 팩터를 유지해 이상치가 다른 블록으로 번지는 것을 차단합니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch


class FakeQuantSTE(torch.autograd.Function):
    # Straight-Through Estimator enabling Quantization-Aware Training (QAT)
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, qmax: float) -> torch.Tensor:
        return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None


def blockwise_fp8_quant_error(x: torch.Tensor, block_size: int = 128) -> dict[str, float]:
    # Compares per-tensor FP8 vs DeepSeek-V3 style 1x128 tile FP8 on outlier-heavy activations
    qmax = 448.0  # FP8 E4M3 max normal
    # Per-tensor scale
    s_tensor = x.abs().max().clamp_min(1e-6) / qmax
    q_tensor = torch.clamp(torch.round(x / s_tensor), -qmax, qmax) * s_tensor
    mse_tensor = ((x - q_tensor) ** 2).mean().item()

    # 1x128 block scale
    orig = x.shape
    xb = x.reshape(-1, block_size)
    s_blk = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
    q_blk = (torch.clamp(torch.round(xb / s_blk), -qmax, qmax) * s_blk).reshape(orig)
    mse_blk = ((x - q_blk) ** 2).mean().item()
    return {
        "per_tensor_mse": round(mse_tensor, 6),
        "block_1x128_mse": round(mse_blk, 6),
        "improvement_x": round(mse_tensor / max(1e-12, mse_blk), 2),
    }


def select_quant_recipe(gpu_arch: str, batch_regime: str) -> str:
    if gpu_arch in ("H100", "B200") and batch_regime == "high_batch":
        return "blockwise_fp8_1x128"
    if batch_regime == "low_batch_decode":
        return "w4a16_awq_or_qat_marlin"
    return "w8a8_smoothquant_int8"
```

- **Production Mapping**:
  - `PyTorch torchao` (`Int4WeightOnlyQATQuantizer`, `Float8DynamicActivationFloat8WeightConfig`) 및 `vLLM` / `SGLang` (`DeepGEMM` blockwise FP8): Blackwell/Hopper 세대 하드웨어 블록 스케일링을 네이티브 가속합니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 기법 | Over-trained 모델 4비트 방어 | 학습/변환 비용 | 하드웨어 가속 |
|---|---|---|---|
| **PTQ (AWQ/GPTQ)** | 보통 (8B 과잉학습 시 열화) | 매우 낮음 (수 분) | Marlin W4A16 |
| **QAT (마지막 2% 토큰)** | **매우 높음 (손실 70%+ 회복)** | 중간 | W4A16 / NVFP4 |
| **Blockwise FP8 (1×128)** | **최상 (BF16과 <0.25% 차이)** | **0 (네이티브 학습/추론)** | H100/B200 Tensor Core |

### When NOT to Use (안티패턴)
1. **FP8 Tensor Core가 없는 구세대 GPU(A100/RTX 3090)에 FP8 가중치를 배포해 속도 향상 기대**: 하드웨어 FP8 연산기가 없어 소프트웨어 변환 오버헤드만 발생합니다(A100에서는 W4A16 Marlin 또는 W8A8 INT8 사용).
2. **FP8 GEMM 누적기(Accumulator)를 낮은 정밀도로 방치**: 내부 내적 누적을 FP32로 주기적 승격하지 않으면 긴 $K$ 차원에서 언더플로·편향 오차가 누적됩니다.
""",
        spoken_script_ko=(
            "양자화 레벨 포, 큐에이티와 블록 단위 에프피팔입니다. "
            "십오 조 토큰 이상 과잉 학습된 소형 모델은 가중치 정보가 꽉 차 있어 사후 양자화만으로 사비트를 씌우면 정확도 손실이 크게 커집니다. "
            "따라서 학습 마지막 구간에 스트레이트 스루 추정기로 양자화 오차를 미리 겪게 하는 큐에이티와, 텐서 전체가 아닌 백이십팔 원소 블록마다 독립 스케일을 두는 파인 그레인드 에프피팔이 최신 표준입니다. "
            "단, 에프피팔 가속은 에이치백과 비이백 이상 지피유에서만 유효하며 에이백에서는 마를린 사비트나 인트팔을 써야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Kumar et al.(ICLR 2025)은 모델이 더 많은 토큰으로 과잉 학습(Over-training)될수록 사후 저비트 양자화(PTQ) 시 발생하는 정확도 열화가 커지는 스케일링 법칙을 정량 규명했다.",
                source_url="https://arxiv.org/abs/2411.04330",
                source_locator="Kumar et al. (ICLR 2025, Scaling Laws for Precision), Section 4, Figure 1",
                experiment_setup="465개 사전학습 실행 기반 정밀도·토큰·파라미터 통합 스케일링 법칙",
            ),
        ],
    ),
    # ==================== Topic 16: multimodal-rigorous-eval-interpretability (Lv.3, Lv.4) ====================
    StudyDocSeed(
        topic_slug="multimodal-rigorous-eval-interpretability",
        level=3,
        title="Early-Fusion 멀티모달, LLM-as-a-Judge 3대 편향 보정 & SAE 내부 해석 구현",
        body_markdown=r"""# 멀티모달 · 엄밀한 평가 · 내부 해석 — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
1. **LLM-as-a-Judge 편향 오류**: 단일 순서로 모델 A와 B를 비교시키면 Judge LLM이 **첫 번째(Position A)를 60~70% 더 선호하는 위치 편향(Position Bias)**과, 내용이 빈약해도 2배 길게 쓴 답을 뽑는 **길이 편향(Verbosity Bias)** 때문에 실제 승률이 **±15%p 이상 왜곡**됩니다.
2. **비전 토큰 폭발**: 고해상도 문서(2048×2048)를 패치 14×14로 단순 입력하면 이미지 1장이 **21,000+ 토큰**을 잡아먹으므로, **Dynamic Resolution Tiling + 2×2 Pixel Shuffle 압축**으로 1/4~1/8(약 1,000~2,500토큰)로 줄여야 표·수식 가독성과 추론 속도를 양립할 수 있습니다.

---

## 2. Bradley-Terry Arena Elo, Judge 편향 보정 & SAE 수식 (`Exact Mechanics`)
1. **Bradley-Terry 쌍대 승률 모델 (Chatbot Arena Elo)**:
   $$P(i \succ j) = \sigma(\theta_i - \theta_j) = \frac{1}{1 + 10^{-(R_i - R_j)/400}}$$
   - **위치 편향 제거(Position Swapping)**: `(A, B)`와 `(B, A)`를 둘 다 평가해 양쪽이 일관될 때만 승패를 인정하고 불일치하면 `Tie`로 판정합니다.
2. **Sparse Autoencoder (`SAE`) 다의성(Polysemanticity) 분해**: 잔차 스트림 벡터 $x \in \mathbb{R}^{d}$를 과완전 희소 기저 $f \in \mathbb{R}^{M}$ ($M \gg d$, 예: $M = 16d \sim 64d$)로 분해해 인간이 해석 가능한 단일 개념 특징을 추출합니다:
   $$f = \mathrm{TopK}\left(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}\right), \qquad \hat{x} = W_{\text{dec}} f + b_{\text{dec}}, \qquad \mathcal{L} = \|x - \hat{x}\|_2^2$$

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
import torch
import torch.nn as nn


def position_debiased_judge_verdict(verdict_ab: str, verdict_ba: str) -> str:
    # Eliminates LLM-as-a-Judge position bias via symmetric A/B swap consistency
    # verdict_ab in {"A", "B", "TIE"}; verdict_ba in {"A", "B", "TIE"} (where "A" means original B)
    mapped_ba = {"A": "B", "B": "A", "TIE": "TIE"}.get(verdict_ba, "TIE")
    if verdict_ab == mapped_ba:
        return verdict_ab
    return "TIE"  # Inconsistent swap -> discard position bias as tie


def fit_bradley_terry_elo(
    matches: list[tuple[int, int, float]],  # (model_i, model_j, score_i in {0.0, 0.5, 1.0})
    num_models: int,
    steps: int = 200,
    lr: float = 0.2,
) -> list[float]:
    theta = [0.0] * num_models
    for _ in range(steps):
        grads = [0.0] * num_models
        for i, j, y in matches:
            p = 1.0 / (1.0 + math.exp(-(theta[i] - theta[j])))
            grads[i] += y - p
            grads[j] -= y - p
        for m in range(num_models):
            theta[m] += lr * grads[m] / max(1, len(matches))
    mean_t = sum(theta) / max(1, num_models)
    return [round(1000.0 + (t - mean_t) * (400.0 / math.log(10.0)), 1) for t in theta]


class TopKSparseAutoencoder(nn.Module):
    # Minimal Top-K SAE decomposing polysemantic residual stream activations x in R^d
    def __init__(self, d_model: int, n_features: int, k: int = 32) -> None:
        super().__init__()
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.enc = nn.Linear(d_model, n_features)
        self.dec = nn.Linear(n_features, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = torch.relu(self.enc(x - self.b_dec))  # [B, M]
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        f = torch.zeros_like(pre).scatter_(-1, idx, vals)
        x_hat = self.dec(f) + self.b_dec
        mse = ((x - x_hat) ** 2).mean()
        return x_hat, f, mse
```

- **Production Mapping**:
  - `Chatbot Arena` (`Style-Controlled Bradley-Terry` 회귀): 응답 길이·마크다운 서식을 공변량으로 회귀 분리해 Verbosity Bias를 제거한 공정 Elo를 산출합니다.
  - `Transformers` (`Qwen2.5-VL` Dynamic Resolution Native ViT, `SAELens`): 동적 해상도 비전 토큰화 및 잔차 스트림 특징 스티어링에 직결됩니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 평가 / 멀티모달 기법 | 주요 강점 | 핵심 편향·한계 |
|---|---|---|
| **Late-Fusion VLM (ViT + Projector)** | 텍스트 LLM 재사용, 학습 비용 낮음 | 모달 간 깊은 초기 상호작용·이미지 생성 제한 |
| **Early-Fusion Native Omni** | 텍스트·이미지·오디오 단일 토큰 공간 통합 | 사전학습 안정성(QK-Norm 필수) 및 컴퓨트 요구량 큼 |
| **Position-Swapped + Calibrated Judge** | 인간 평가와 높은 상관관계(Cohen's $\kappa > 0.8$) | 자체 생성 모델(Self-Preference) 교차 심판 필요 |

### When NOT to Use (안티패턴)
1. **단일 방향(Swap 없음) + 동일 계열 모델(Self-Preference)로 `LLM-as-a-Judge` 벤치마크 승률 발표**: 위치 편향과 자기 선호 편향이 겹쳐 실제 인간 선호와 정반대의 결론을 내릴 수 있습니다.
2. **실행 검증(단위 테스트·정답 파서)이 가능한 코딩·수학 문제에 굳이 `LLM-as-a-Judge` 사용**: 결정론적 채점기 대비 비용은 비싸고 오판 위험만 키웁니다.
""",
        spoken_script_ko=(
            "멀티모달과 엄밀한 평가 과학, 그리고 내부 해석 레벨 쓰리입니다. "
            "엘엘엠 저지 평가는 순서에 따른 위치 편향과 긴 답을 좋아하는 길이 편향이 매우 강하므로, 에이와 비의 순서를 바꿔 두 번 평가해 일관될 때만 승패를 인정하고 길이 공변량을 통제해야 공정합니다. "
            "멀티모달에서는 고해상도 문서의 토큰 폭발을 막기 위해 동적 해상도 타일링과 픽셀 셔플 압축을 쓰며, 차세대 옴니 모델은 텍스트와 이미지·음성을 초기 단계부터 단일 토큰 공간으로 통합합니다. "
            "또한 희소 오토인코더는 모델 내부 잔차 벡터를 과완전 희소 특징으로 분해해 환각이나 안전성 개념을 직접 진단하고 제어하는 핵심 도구입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Chatbot Arena(Bradley-Terry) 분석에서 LLM-as-a-Judge는 뚜렷한 위치·장황함·자기선호 편향을 보이며, 위치 스왑과 스타일 공변량 통제가 필수적이다.",
                source_url="https://arxiv.org/abs/2306.05685",
                source_locator="Zheng et al. (NeurIPS 2023, Judging LLM-as-a-Judge / MT-Bench), Section 3, Table 2",
                experiment_setup="GPT-4/Claude Judge의 위치 일관성 및 인간 평가자 일치율 정량 측정",
            ),
            EvidenceSeed(
                claim_text="Top-K Sparse Autoencoder는 잔차 스트림 활성화의 다의성(Superposition)을 해석 가능한 단일 개념 특징들로 분해하고, 스케일 법칙에 따라 재구성 오차가 감소함을 입증했다.",
                source_url="https://arxiv.org/abs/2406.04093",
                source_locator="Gao et al. (ICLR 2025, Scaling and Evaluating Sparse Autoencoders), Section 2-3, Figure 2",
                experiment_setup="GPT-4 잔차 스트림 대상 최대 1,600만 특징 Top-K SAE 학습 및 평가",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="multimodal-rigorous-eval-interpretability",
        level=4,
        title="벤치마크 오염(Decontamination) 탐지, Instruction Hierarchy 및 Calibration",
        body_markdown=r"""# 멀티모달 · 엄밀한 평가 · 내부 해석 — Lv.4 오염 검증 & 신뢰성

## 1. 정량적 병목 동기 (`Quantitative Why`)
공개 정적 벤치마크(GSM8K, MMLU, HumanEval)가 웹 크롤링 사전학습 코퍼스에 유입되면, **숫자나 변수 이름만 살짝 바꾼 변형(GSM-Symbolic)**에서 일부 모델의 정확도가 **15~30%p 급락**합니다.
또한 모델이 오답을 낼 때도 확신도(Confidence) 95%를 외치는 **Overconfidence(ECE > 0.15)**는 모델 라우팅과 답변 유보(Abstention) 시스템을 마비시킵니다.

---

## 2. Expected Calibration Error(ECE) & Instruction Hierarchy (`Exact Mechanics`)
예측 신뢰도 구간 $B_m$ ($m=1,\dots,M$)에 대한 보정 오차:
$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\right|$$
- **Instruction Hierarchy**: 시스템 프롬프트 > 개발자 규칙 > 사용자 입력 > 비신뢰 도구/검색 출력 순으로 명령 우선순위를 명시적으로 사후학습해, 문서 속 악성 명령이 시스템 정책을 덮어쓰는 Failure Mode를 방지합니다(ECE 계산 복잡도 $O(n)$).

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
def compute_ece(confidences: list[float], correct_flags: list[int], num_bins: int = 10) -> float:
    # Expected Calibration Error measuring gap between stated confidence and empirical accuracy
    n = len(confidences)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == num_bins - 1 and c == 1.0)]
        if not idxs:
            continue
        acc = sum(correct_flags[i] for i in idxs) / len(idxs)
        conf = sum(confidences[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return round(ece, 4)


def ngram_contamination_check(train_texts: list[str], eval_question: str, n: int = 10) -> dict[str, object]:
    # Detects exact n-gram overlap between pretraining/SFT corpus and benchmark items
    q_words = eval_question.lower().split()
    q_ngrams = {tuple(q_words[i : i + n]) for i in range(max(0, len(q_words) - n + 1))}
    if not q_ngrams:
        return {"contaminated": False, "overlap_ratio": 0.0}
    matched = set()
    for doc in train_texts:
        d_words = doc.lower().split()
        d_ngrams = {tuple(d_words[i : i + n]) for i in range(max(0, len(d_words) - n + 1))}
        matched |= q_ngrams & d_ngrams
    ratio = len(matched) / len(q_ngrams)
    return {"contaminated": ratio >= 0.25, "overlap_ratio": round(ratio, 3)}
```

- **Production Mapping**:
  - `LiveCodeBench` / `GSM-Symbolic`: 날짜 스탬프가 찍힌 신규 문제나 기호 치환 변형으로 오염 없는 진짜 추론력을 측정합니다.
  - `vLLM` Logprobs + Temperature Scaling Calibration: 라우팅 임계치를 보정된 확률로 설정해 환각 응답을 상위 모델로 안전하게 넘깁니다.

---

## 4. 비교표 & When NOT to Use (안티패턴)

| 검증 기법 | 탐지 대상 | 한계 |
|---|---|---|
| **10~13-gram 문자열 오염 검사** | 원문 그대로 복사된 벤치마크 | 의역(Paraphrase) 오염은 놓침 |
| **기호 치환·날짜 분할 평가 (LiveBench)** | **암기 vs 진짜 추론 분리** | 지속적 신규 문제 큐레이션 필요 |
| **Temperature Scaling / ECE 보정** | 과신(Overconfidence) 교정 | 분포 외(OOD) 입력에서는 별도 탐지 필요 |

### When NOT to Use (안티패턴)
1. **문자열 13-gram 오염 검사 통과만으로 "오염 0%" 선언**: 번역·의역되어 학습 데이터에 섞인 벤치마크 문제는 N-gram으로 잡히지 않으므로 시맨틱 임베딩 근접도 검사와 신규 날짜 분할 테스트를 병행해야 합니다.
2. **RLHF 후 미보정 토큰 확률을 그대로 신뢰도(Confidence)로 신뢰**: RLHF는 모델 확률을 극단적으로 뾰족하게(Sharp/Overconfident) 만들므로 반드시 검증셋으로 Temperature Calibration 후 사용해야 합니다.
""",
        spoken_script_ko=(
            "평가 과학 레벨 포, 벤치마크 오염 탐지와 신뢰도 보정입니다. "
            "공개 벤치마크가 학습 코퍼스에 섞여 들어가면 숫자만 살짝 바꾼 변형 문제에서 점수가 급락하므로, 엔그램 오염 검사와 더불어 최신 날짜 기준 동적 벤치마크로 암기와 진짜 추론을 가려내야 합니다. "
            "또한 알엘에이치에프를 거친 모델은 틀릴 때도 확신도가 지나치게 높아지므로, 이씨이 보정 오차를 측정하고 온도 스케일링으로 확률을 보정해야 모델 라우팅과 답변 유보가 정확히 작동합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="GSM-Symbolic은 기존 GSM8K의 수치·고유명사를 기호 템플릿으로 치환했을 때 주요 LLM들의 성능이 유의미하게 하락하고 분산이 커짐을 실증했다.",
                source_url="https://arxiv.org/abs/2410.05229",
                source_locator="Mirzadeh et al. (ICLR 2025, GSM-Symbolic), Section 3-4, Figure 1",
                experiment_setup="20+ 프론티어·오픈웨이트 모델의 원본 GSM8K vs 기호 치환 및 무관 조건 삽입 성능 비교",
            ),
            EvidenceSeed(
                claim_text="Instruction Hierarchy는 시스템·사용자·도구 출력 간 명시적 권한 서열을 학습해 간접 프롬프트 인젝션 방어력을 크게 끌어올린다.",
                source_url="https://arxiv.org/abs/2404.13208",
                source_locator="Wallace et al. (2024, The Instruction Hierarchy), Section 3, Figure 1",
                experiment_setup="시스템 지시 무시 및 간접 도구 인젝션 공격 방어율 평가",
            ),
        ],
    ),
]


QUESTIONS: list[QuestionSeed] = [
    # Topic 10: llm-math-foundations (4 questions)
    QuestionSeed(
        topic_slug="llm-math-foundations",
        level=2,
        question_type="mcq",
        prompt_ko="다봉(Multi-modal) 타깃 분포에 대해 Reverse KL(D_KL(q || p))을 최소화할 때 모델 분포 q가 보이는 대표적 특성은?",
        options=[
            "A. Mode-covering: 모든 모드를 덮으려다 모드 사이 저확률 영역에도 질량을 뿌린다",
            "B. Mode-seeking: 높은 확률의 주요 모드에 집중해 선명하지만 다양성은 다소 줄어든다",
            "C. 항상 균등 분포로 수렴한다",
            "D. 토크나이저 어휘를 절반으로 줄인다",
        ],
        correct_answer="B",
        explanation_ko="Reverse KL은 p(x)가 0인 곳에 q(x)>0을 두면 무한 페널티를 받으므로 고확률 모드에 집중(Mode-seeking)합니다.",
        source_locator="MiniLLM Section 2.2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="llm-math-foundations",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 서로 다른 어휘 크기(예: 32K vs 150K)를 가진 두 LLM의 언어 모델링 성능을 공정하게 비교하려면 토큰당 Perplexity 대신 Bits-per-Byte(BPB)를 써야 한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 어휘가 작아 텍스트가 더 많은 토큰으로 쪼개지면 토큰당 Perplexity가 인위적으로 낮아지므로 UTF-8 바이트당 비트 수(BPB)로 비교해야 합니다.",
        source_locator="Information Theory for LLMs",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="llm-math-foundations",
        level=3,
        question_type="oral",
        prompt_ko="[구술] 직교 Hadamard 행렬 H가 4비트 양자화(QuaRot/SpinQuant)에서 계산 결과는 바꾸지 않으면서 활성화 이상치 오차를 줄이는 원리를 설명하세요.",
        correct_answer="H H^T = I 직교 불변성으로 (XH)(H^T W) = XW가 그대로 성립하며, Hadamard 변환이 특정 채널의 극단적 이상치 에너지를 모든 채널로 균등 분산시켜 양자화 동적 범위 낭비를 없앤다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "직교 행렬 H H^T = I에 의한 행렬곱 불변성", "keywords": ["직교", "불변", "항등", "h^t"], "weight": 30},
            {"id": "cp2", "concept": "소수 채널의 극단적 활성화 이상치 문제 지적", "keywords": ["이상치", "outlier", "채널", "극단"], "weight": 25},
            {"id": "cp3", "concept": "Hadamard 회전으로 이상치 에너지를 전체 채널에 균등 분산", "keywords": ["분산", "고르", "균등", "회전"], "weight": 30},
            {"id": "cp4", "concept": "Fast Walsh-Hadamard 변환의 O(d log d) 효율성", "keywords": ["log", "빠르", "고속", "비선형"], "weight": 15},
        ],
        explanation_ko="직교 불변성으로 수학적 결과를 보존하면서 뾰족한 이상치를 전 채널에 골고루 퍼뜨려 4비트 양자화 정밀도를 지킵니다.",
        source_locator="QuaRot Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="llm-math-foundations",
        level=4,
        question_type="mcq",
        prompt_ko="Muon 옵티마이저가 2D 은닉 가중치 행렬에서 AdamW 대비 메모리를 절감하고 수렴을 가속하는 핵심 연산은?",
        options=[
            "A. Newton-Schulz 반복을 이용한 모멘텀 행렬 직교화(U V^T 근사)",
            "B. 1비트 부호 반올림",
            "C. 무작위 그래디언트 드롭아웃 90%",
            "D. 학습률을 항상 0으로 고정",
        ],
        correct_answer="A",
        explanation_ko="Muon은 2D 가중치 모멘텀 행렬을 5회 Newton-Schulz 행렬곱으로 직교화하여 2차 모멘트 저장 없이 스펙트럼 조건수를 개선합니다.",
        source_locator="Muon Scaling Paper Section 2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    # Topic 11: tokenization-embeddings-rerankers (4 questions)
    QuestionSeed(
        topic_slug="tokenization-embeddings-rerankers",
        level=2,
        question_type="mcq",
        prompt_ko="Matryoshka Representation Learning(MRL)으로 학습된 1024차원 임베딩의 핵심 장점은?",
        options=[
            "A. 재학습 없이 앞쪽 128/256차원만 잘라 써도 검색 정확도 대부분을 유지하며 저장 메모리와 검색 비용을 크게 줄인다",
            "B. 텍스트를 토큰화하지 않고 곧바로 이미지로 변환한다",
            "C. Cross-Encoder와 동일한 조인트 어텐션을 수행한다",
            "D. 오직 영어 단어만 지원한다",
        ],
        correct_answer="A",
        explanation_ko="MRL은 중첩 차원들에 동시에 대조 손실을 걸어 중요한 의미 정보를 앞쪽 차원에 압축하므로 유연한 차원 절단이 가능합니다.",
        source_locator="MRL (NeurIPS 2022) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="tokenization-embeddings-rerankers",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 한국어 토큰 Fertility가 영어 대비 2배 높으면, 동일 의미의 한국어 문서 Prefill 어텐션 연산량(O(N^2))은 최대 4배까지 증가한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 시퀀스 길이 N이 2배가 되므로 N^2 어텐션 연산은 4배, 디코드 지연은 2배 페널티를 받습니다.",
        source_locator="Tokenizer Fertility Analysis",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="tokenization-embeddings-rerankers",
        level=3,
        question_type="oral",
        prompt_ko="[구술] 1억 건 벡터 검색에서 1-bit Binary Quantization + Oversampling Rescoring이 메모리와 Recall을 동시에 잡는 2단계 동작 방식을 설명하세요.",
        correct_answer="1단계에서 1비트 부호 벡터(32배 압축)의 해밍 거리로 빠르게 상위 4~10배 후보를 넉넉히 추린 뒤, 2단계에서 소수 후보만 디스크/메모리의 원본 FP16 벡터로 정확히 재점수화한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "1비트 부호 양자화로 메모리 32배 절감", "keywords": ["1비트", "부호", "32배", "압축"], "weight": 25},
            {"id": "cp2", "concept": "해밍 거리(XOR+popcount)로 고속 1차 Oversampling 후보 추출", "keywords": ["해밍", "oversampl", "후보", "빠르"], "weight": 30},
            {"id": "cp3", "concept": "소수 후보만 원본 FP16/FP32 벡터로 정밀 Rescoring", "keywords": ["rescor", "재점수", "원본", "정밀"], "weight": 30},
            {"id": "cp4", "concept": "저차원(128D 이하)에서는 Binary 단독 손실이 커 주의 필요", "keywords": ["저차원", "손실", "주의"], "weight": 15},
        ],
        explanation_ko="32배 압축된 1비트 인덱스를 RAM에 올려 초고속 후보 추출을 하고, 상위 소수만 원본 벡터로 정밀 재계산하는 것이 표준입니다.",
        source_locator="Binary Quantization & Rescoring",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="tokenization-embeddings-rerankers",
        level=3,
        question_type="mcq",
        prompt_ko="프롬프트 끝부분에 불필요한 후행 공백(' ')을 남기면 BPE 토크나이저에서 어떤 문제가 발생하나요?",
        options=[
            "A. 다음 생성 토큰의 선행 공백 병합(' apple')이 깨져 분포가 왜곡된다",
            "B. GPU HBM이 즉시 초기화된다",
            "C. RoPE 회전 각도가 0이 된다",
            "D. 아무런 영향도 없다",
        ],
        correct_answer="A",
        explanation_ko="BPE 어휘는 공백이 앞에 붙은 토큰(' apple')을 주로 학습했으므로 후행 공백을 프롬프트에 넣으면 비정상 분절이 일어납니다.",
        source_locator="Token Healing & BPE Pitfalls",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    # Topic 12: sparse-moe-hybrid-ssm (4 questions)
    QuestionSeed(
        topic_slug="sparse-moe-hybrid-ssm",
        level=2,
        question_type="mcq",
        prompt_ko="DeepSeek-V3의 Auxiliary-Loss-Free 로드밸런싱이 기존 MoE의 Auxiliary Loss보다 우수한 이유는?",
        options=[
            "A. 언어 모델링 손실에 충돌하는 보조 그래디언트를 섞지 않고, 라우터 선택 점수에 동적 바이어스 b_i만 미세 조정해 부하와 품질을 동시에 지킨다",
            "B. 모든 토큰을 항상 모든 Expert에 통과시킨다",
            "C. 라우터를 무작위 난수로 고정한다",
            "D. 총 파라미터 크기를 1/10로 줄인다",
        ],
        correct_answer="A",
        explanation_ko="바이어스 항은 Top-K 선택에만 관여하고 실제 가중합 계수나 역전파 손실에는 섞이지 않아 품질 간섭이 없습니다.",
        source_locator="Auxiliary-Loss-Free MoE Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="sparse-moe-hybrid-ssm",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 총 80B, 활성 6B인 Sparse MoE 모델은 추론 시 6B 가중치만 GPU VRAM에 올리면 되므로 16GB GPU 한 장에서 오프로딩 없이 넉넉히 실행된다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="거짓입니다. 토큰마다 어떤 Expert가 선택될지 모르므로 80B 전체 가중치가 메모리에 상주해야 합니다.",
        source_locator="Sparse MoE Memory Footprint",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="sparse-moe-hybrid-ssm",
        level=3,
        question_type="oral",
        prompt_ko="[구술] Mamba-2/Gated DeltaNet 같은 선형 SSM 층 단독 대신 Full Attention 층을 3:1~7:1 비율로 섞는 하이브리드 아키텍처를 채택하는 이유를 설명하세요.",
        correct_answer="선형 SSM은 고정 크기 O(1) 상태로 초장문 속도가 빠르지만 임의 위치의 정밀 In-Context Recall(복사)에 한계가 있으므로, 소수의 Full Attention 층을 섞어 정밀 기억력을 보완한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "선형 SSM의 O(1) 고정 상태 메모리 및 장문 효율성", "keywords": ["고정", "상태", "o(1)", "선형", "빠르"], "weight": 30},
            {"id": "cp2", "concept": "순수 SSM의 정밀 In-Context Recall / 복사 한계", "keywords": ["복사", "recall", "기억", "한계"], "weight": 35},
            {"id": "cp3", "concept": "소수 Full Attention 층 혼합으로 KV 절감 + 정밀도 양립", "keywords": ["하이브리드", "혼합", "full", "보완"], "weight": 35},
        ],
        explanation_ko="하이브리드 구조는 전체 KV Cache를 1/4~1/8로 줄이면서도 Full Attention의 정밀 검색 능력을 유지합니다.",
        source_locator="Gated DeltaNet & Hybrid SSM Analysis",
        prerequisite_topic_slug="attention-gqa-mla-rope",
    ),
    QuestionSeed(
        topic_slug="sparse-moe-hybrid-ssm",
        level=4,
        question_type="mcq",
        prompt_ko="256개 Fine-Grained Expert를 다중 노드에 분산 학습할 때 노드 간 All-to-All 통신 폭발을 막는 DeepSeek-V3 라우팅 제약은?",
        options=[
            "A. 각 토큰이 방문할 수 있는 최대 노드 수 M_node를 상수로 제한(Node-Limited Routing)",
            "B. 노드 간 네트워크를 끄고 독립 학습",
            "C. Expert 수를 2개로 축소",
            "D. FP32 대신 FP64 통신 사용",
        ],
        correct_answer="A",
        explanation_ko="노드 제한 라우팅으로 토큰당 최대 4개 노드만 방문하게 제약하여 통신량을 상수로 통제합니다.",
        source_locator="DeepSeek-V3 Section 2.1.2",
        prerequisite_topic_slug="distributed-training-4d-parallelism",
    ),
    # Topic 13: decoding-sampling-mtp-dllm (4 questions)
    QuestionSeed(
        topic_slug="decoding-sampling-mtp-dllm",
        level=2,
        question_type="mcq",
        prompt_ko="높은 Temperature(예: 1.5)에서 Top-p보다 Min-p 샘플링이 문장 붕괴를 잘 막아주는 이유는?",
        options=[
            "A. 최댓값 확률 p_max에 비례하는 동적 하한(min_p * p_max)으로 희귀 노이즈 꼬리 토큰을 일관되게 잘라내기 때문",
            "B. 항상 1등 토큰만 고르는 Greedy와 동일하기 때문",
            "C. 문장 길이를 10토큰으로 제한하기 때문",
            "D. Beam Search를 100개로 돌리기 때문",
        ],
        correct_answer="A",
        explanation_ko="Min-p는 모델의 확신도(p_max)에 비례해 후보 집합을 동적으로 좁히거나 넓혀 고온도 노이즈 폭발을 막습니다.",
        source_locator="Min-p Sampling (ICLR 2025) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="decoding-sampling-mtp-dllm",
        level=2,
        question_type="ox",
        prompt_ko="O/X: Speculative Decoding은 드래프트 모델이 제안한 토큰을 거절했을 때 잔차 분포 norm(max(0, p - q))에서 재샘플링함으로써 타깃 모델의 원래 확률 분포 p(x)를 수학적으로 100% 보존한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. min(p,q) + max(0, p-q) = p 항등식에 의해 출력 분포가 타깃 모델 단독 샘플링과 정확히 일치합니다.",
        source_locator="Leviathan et al. ICML 2023 Theorem 1",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="decoding-sampling-mtp-dllm",
        level=3,
        question_type="oral",
        prompt_ko="[구술] DeepSeek-V3의 Multi-Token Prediction(MTP) 헤드가 사전학습과 추론 단계에서 각각 제공하는 두 가지 이점을 설명하세요.",
        correct_answer="사전학습 시 다음 여러 토큰을 동시 예측해 더 밀집된 학습 신호와 장기 계획 표현력을 얻고, 추론 시에는 별도 드래프트 모델 없이 높은 수락률의 자체 투기적 디코딩 드래프터로 속도를 높인다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "사전학습 시 밀집된 다중 토큰 신호 및 장기 계획 표현 강화", "keywords": ["학습", "신호", "표현", "계획"], "weight": 40},
            {"id": "cp2", "concept": "추론 시 별도 소형 모델 없이 자체 투기적 디코딩 드래프터 활용", "keywords": ["추론", "투기", "드래프트", "가속"], "weight": 40},
            {"id": "cp3", "concept": "높은 수락률(85%+)로 1.8배 내외 무손실 가속", "keywords": ["수락", "무손실", "배"], "weight": 20},
        ],
        explanation_ko="MTP는 학습 품질 향상과 추론 투기적 가속이라는 두 마리 토끼를 한 모듈로 동시에 해결합니다.",
        source_locator="DeepSeek-V3 Section 2.2",
        prerequisite_topic_slug="modern-llm-serving-engines",
    ),
    QuestionSeed(
        topic_slug="decoding-sampling-mtp-dllm",
        level=4,
        question_type="mcq",
        prompt_ko="검증기가 없는 개방형 번역/요약에서 16개 후보 중 환각이 적은 합의 출력을 고르는 디코딩 전략은?",
        options=[
            "A. Minimum Bayes Risk (MBR) 디코딩",
            "B. Repetition Penalty 2.0 고정",
            "C. Greedy 16회 반복",
            "D. Random Token Dropping",
        ],
        correct_answer="A",
        explanation_ko="MBR은 다른 후보들과의 평균 유사도 효용을 최대화하는 중심 후보를 선택해 이상치 환각을 걸러냅니다.",
        source_locator="MBR & Test-Time Scaling",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    # Topic 14: pretraining-midtraining-scaling (4 questions)
    QuestionSeed(
        topic_slug="pretraining-midtraining-scaling",
        level=2,
        question_type="mcq",
        prompt_ko="현대 8B 오픈웨이트 모델들이 Chinchilla 비율(20 토큰/파라미터)을 훨씬 넘어 1,000+ 토큰/파라미터로 Over-training하는 주된 이유는?",
        options=[
            "A. 배포 후 수억~수조 토큰의 서빙 추론 비용까지 합산하면 작은 고성능 모델이 총비용 최적(Inference-Optimal)이기 때문",
            "B. 70B 모델은 GPU에서 학습이 불가능하기 때문",
            "C. Chinchilla 수식이 수학적으로 틀렸기 때문",
            "D. 토크나이저 크기를 키우기 위해",
        ],
        correct_answer="A",
        explanation_ko="학습비는 1회성이지만 서빙 추론 비용은 모델 수명 내내 누적되므로 Inference-Optimal 관점에서 소형 모델 장기 학습이 압도적으로 유리합니다.",
        source_locator="Inference-Optimal Scaling Analysis",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="pretraining-midtraining-scaling",
        level=2,
        question_type="ox",
        prompt_ko="O/X: WSD(Warmup-Stable-Decay) 스케줄은 총 학습 토큰을 사전에 못 박지 않고도 Stable 체크포인트에서 여러 Mid-training 어닐링 실험을 자유롭게 분기할 수 있다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. Cosine 스케줄의 사전 길이 고정 제약을 깨고 고순도 데이터 어닐링 실험 효율을 극대화합니다.",
        source_locator="MiniCPM (COLM 2024) Section 2.2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="pretraining-midtraining-scaling",
        level=3,
        question_type="oral",
        prompt_ko="[구술] 현대 3단계 사전학습 공정(Base → Long-Context → Mid-Training Annealing)에서 마지막 Annealing 단계가 왜 기초 추론력을 크게 끌어올리는지 설명하세요.",
        correct_answer="학습률이 급감하는 Decay 구간에 웹 노이즈 대신 초고순도 수학·코드·합성 추론 데이터를 집중 투입하면 모델 가중치가 고품질 분포의 깊은 최솟값으로 수렴하여 SFT 전부터 추론력이 도약한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "3단계 흐름(Base -> Long-Context -> Mid-training Annealing)", "keywords": ["3단계", "장문", "어닐링", "mid"], "weight": 30},
            {"id": "cp2", "concept": "학습률 감쇠(Decay) 구간에 고순도 수학·코드·추론 데이터 집중", "keywords": ["학습률", "감쇠", "고품질", "수학", "코드"], "weight": 40},
            {"id": "cp3", "concept": "손실 급락 및 SFT/RLVR 이전 기초 추론력 도약", "keywords": ["손실", "추론", "수렴", "도약"], "weight": 30},
        ],
        explanation_ko="LR Decay 구간은 가중치가 최종 분포로 정착하는 결정적 시기이므로 초고순도 데이터 커리큘럼 투입 효과가 극대화됩니다.",
        source_locator="MiniCPM & Llama-3 Pre/Mid-training",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="pretraining-midtraining-scaling",
        level=4,
        question_type="mcq",
        prompt_ko="40M 소형 프록시 모델에서 찾은 최적 학습률을 70B 대형 모델로 재탐색 없이 전이할 수 있게 해주는 파라미터화 이론은?",
        options=[
            "A. μP (Maximal Update Parameterization)",
            "B. Standard Parameterization (SP)",
            "C. Random Weight Perturbation",
            "D. Static Batching",
        ],
        correct_answer="A",
        explanation_ko="μP는 너비 스케일에 맞춰 은닉층 LR과 초기화를 보정해 제로샷 하이퍼파라미터 전이를 가능케 합니다.",
        source_locator="Tensor Programs V (ICML 2022)",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    # Topic 15: quantization-algorithms-fp8-spinquant (4 questions)
    QuestionSeed(
        topic_slug="quantization-algorithms-fp8-spinquant",
        level=2,
        question_type="mcq",
        prompt_ko="AWQ(Activation-Aware Weight Quantization)가 가중치 자체 크기 대신 입력 활성화 크기를 관찰해 상위 1% 채널을 보호하는 이유는?",
        options=[
            "A. 큰 활성화 값이 곱해지는 채널의 가중치 양자화 오차가 최종 출력 오차를 지배하기 때문",
            "B. 가중치 행렬은 항상 0이기 때문",
            "C. 활성화 값이 메모리 용량을 전혀 쓰지 않기 때문",
            "D. AWQ가 GPU 없이 CPU에서만 돌기 때문",
        ],
        correct_answer="A",
        explanation_ko="출력 오차는 |x_j| * |Δw_j|에 비례하므로 활성화 |x_j|가 큰 소수 Salient 채널의 가중치 정밀도를 보호하는 것이 핵심입니다.",
        source_locator="AWQ (MLSys 2024) Section 3",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="quantization-algorithms-fp8-spinquant",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 동일한 크기의 모델이라도 15T 토큰 이상 극한 Over-training된 모델은 사후 저비트 양자화(PTQ) 시 정확도 열화가 더 크게 발생한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 가중치 정보 밀도가 포화되어 양자화 노이즈에 민감해지므로 QAT나 Blockwise FP8이 중요해집니다.",
        source_locator="Scaling Laws for Precision (ICLR 2025)",
        prerequisite_topic_slug="pretraining-midtraining-scaling",
    ),
    QuestionSeed(
        topic_slug="quantization-algorithms-fp8-spinquant",
        level=3,
        question_type="oral",
        prompt_ko="[구술] DeepSeek-V3가 텐서 전체 단일 스케일 FP8 대신 1×128 활성화 타일·128×128 가중치 블록 단위 FP8을 채택한 이유를 설명하세요.",
        correct_answer="텐서 전체에 단일 스케일을 쓰면 단 하나의 이상치 때문에 나머지 수백만 원소가 언더플로(0으로 뭉개짐)되지만, 128원소 미세 블록마다 독립 FP32 스케일을 두면 이상치 영향을 국소 블록 안에 가둘 수 있다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "Per-tensor 단일 스케일의 이상치 동적 범위 낭비 문제", "keywords": ["단일", "이상치", "언더플로", "범위"], "weight": 35},
            {"id": "cp2", "concept": "1×128 / 128×128 미세 블록별 독립 스케일 적용", "keywords": ["128", "블록", "타일", "독립"], "weight": 35},
            {"id": "cp3", "concept": "이상치 영향 국소화 및 FP32 누적으로 BF16 동등 정확도 달성", "keywords": ["국소", "fp32", "누적", "정확도"], "weight": 30},
        ],
        explanation_ko="Fine-grained 블록 스케일링은 활성화 이상치의 피해 반경을 128원소로 가두어 대규모 FP8 학습과 추론 정확도를 BF16 수준으로 유지합니다.",
        source_locator="DeepSeek-V3 Section 3.3",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="quantization-algorithms-fp8-spinquant",
        level=4,
        question_type="mcq",
        prompt_ko="QAT(Quantization-Aware Training)에서 미분이 불가능한 반올림(round) 함수를 역전파로 통과시키는 표준 기법은?",
        options=[
            "A. Straight-Through Estimator (STE)",
            "B. Reciprocal Rank Fusion",
            "C. Beam Search",
            "D. MinHash LSH",
        ],
        correct_answer="A",
        explanation_ko="STE는 순전파에서는 양자화를 적용하고 역전파에서는 그래디언트를 항등 함수처럼 그대로 통과시켜 가중치를 양자화 내성 영역으로 학습시킵니다.",
        source_locator="QAT Fundamentals",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    # Topic 16: multimodal-rigorous-eval-interpretability (4 questions)
    QuestionSeed(
        topic_slug="multimodal-rigorous-eval-interpretability",
        level=2,
        question_type="mcq",
        prompt_ko="LLM-as-a-Judge 쌍대 평가에서 모델 A와 B의 제시 순서에 따라 승률이 뒤집히는 편향을 제거하는 가장 기본적인 실험 프로토콜은?",
        options=[
            "A. (A, B)와 (B, A) 두 순서를 모두 평가해 일관될 때만 승패를 인정하고 불일치 시 무승부 처리(Position Swapping)",
            "B. 항상 더 긴 답변에 가산점 20점 부여",
            "C. 모델 A 자신이 자기 답변을 채점하게 함",
            "D. 프롬프트에 '공정하게 채점하라'만 추가",
        ],
        correct_answer="A",
        explanation_ko="Position Swapping으로 위치 편향을 걸러내고, 스타일/길이 공변량 보정과 이종 심판 모델 사용으로 편향을 최소화해야 합니다.",
        source_locator="MT-Bench (NeurIPS 2023) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="multimodal-rigorous-eval-interpretability",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 학습 코퍼스에 대해 정확한 13-gram 문자열 중복 검사를 통과했다면, 의역(Paraphrase)된 벤치마크 오염까지 100% 차단되었다고 볼 수 있다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="거짓입니다. 13-gram 검사는 원문 복사만 잡으므로 시맨틱 근접도 검사 및 기호 치환·신규 날짜 분할(LiveBench) 평가를 병행해야 합니다.",
        source_locator="GSM-Symbolic & Decontamination Limits",
        prerequisite_topic_slug="pretraining-midtraining-scaling",
    ),
    QuestionSeed(
        topic_slug="multimodal-rigorous-eval-interpretability",
        level=3,
        question_type="oral",
        prompt_ko="[구술] Sparse Autoencoder(SAE)가 LLM 내부 뉴런의 다의성(Polysemanticity) 문제를 어떻게 해결하며, 왜 은닉 차원보다 훨씬 큰 과완전(Overcomplete) 차원을 쓰는지 설명하세요.",
        correct_answer="LLM은 차원 수보다 훨씬 많은 개념을 중첩(Superposition) 저장해 단일 뉴런이 여러 개념을 동시에 담당하므로, SAE는 더 넓은 과완전 희소 공간으로 투영해 각 특징이 단일 해석 가능 개념을 담당하도록 분리한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "Superposition으로 인해 단일 뉴런이 여러 개념을 섞어 표현(다의성)", "keywords": ["중첩", "superposition", "다의", "여러"], "weight": 35},
            {"id": "cp2", "concept": "과완전(M >> d) 차원 확장 + 희소성(Top-K/L1) 제약", "keywords": ["과완전", "넓", "희소", "top-k"], "weight": 35},
            {"id": "cp3", "concept": "단일 개념(Monosemantic) 특징 분리 및 Activation Steering 활용", "keywords": ["단일", "해석", "분리", "제어"], "weight": 30},
        ],
        explanation_ko="과완전 희소 분해로 중첩된 개념들을 풀어내면 특정 안전성·환각·언어 특징을 직접 관찰하고 조절할 수 있습니다.",
        source_locator="Scaling Sparse Autoencoders (ICLR 2025)",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="multimodal-rigorous-eval-interpretability",
        level=4,
        question_type="mcq",
        prompt_ko="RLHF 사후학습을 거친 모델의 원시 토큰 확률을 모델 라우팅·답변 유보(Abstention) 임계치로 바로 쓰기 전에 ECE를 측정하고 Temperature Scaling을 해야 하는 이유는?",
        options=[
            "A. RLHF가 모델 확률 분포를 지나치게 뾰족하게 만들어 틀릴 때도 95% 확신하는 Overconfidence를 유발하기 때문",
            "B. RLHF 후에는 Softmax 합이 1이 되지 않기 때문",
            "C. Temperature Scaling이 모델 가중치를 4비트로 압축하기 때문",
            "D. ECE가 높을수록 보정이 잘 된 것이기 때문",
        ],
        correct_answer="A",
        explanation_ko="RLHF 모델은 심각한 Overconfidence 경향을 보이므로 검증셋으로 Calibration 보정을 거쳐야 신뢰도 임계치가 정확히 작동합니다.",
        source_locator="LLM Calibration & ECE",
        prerequisite_topic_slug="alignment-dpo-grpo-rlvr",
    ),
]
