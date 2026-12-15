"""Wave 1 High-Density LLM Core Study Curriculum & Assessment Question Bank.

Covers Domain 2 (`LLM Core`):
1. `attention-gqa-mla-rope` (Flagship C2: Lv.1 ~ Lv.5)
2. `alignment-dpo-grpo-rlvr` (C5: Lv.2 ~ Lv.4)
3. `peft-distillation-model-merging` (C6: Lv.2 ~ Lv.4)
"""

from __future__ import annotations

from apps.api.services.study_service import EvidenceSeed, QuestionSeed, StudyDocSeed

DOCS: list[StudyDocSeed] = [
    # =========================================================================
    # TOPIC 1: attention-gqa-mla-rope (Flagship Lv.1 ~ Lv.5)
    # =========================================================================
    StudyDocSeed(
        topic_slug="attention-gqa-mla-rope",
        level=1,
        title="왜 128K 장문 대화에서는 모델 가중치보다 KV 캐시가 GPU를 삼키는가? (MHA·GQA·MLA·RoPE 직관)",
        body_markdown=r"""# 왜 128K 장문 대화에서는 모델 가중치보다 KV 캐시가 GPU를 삼키는가?

## 1. 정량적 동기 (G1): 가중치는 고정되어 있지만, 대화 기억(KV Cache)은 폭증한다

70B(700억 파라미터) 규모의 대형 언어모델을 `BF16`(파라미터당 `2 bytes`) 정밀도로 GPU에 올리면 모델 가중치 자체는 약 `140 GB`로 **고정**됩니다. 많은 입문자가 *"가중치 `140 GB`만 H100 GPU 2장(`160 GB`)에 들어가면 수십 명이 동시에 128K 장문 문서를 넣어도 되겠지?"*라고 생각하지만, 실제 서빙 서버는 단 몇 건의 요청만에 `Out-Of-Memory(OOM)`로 멈춥니다.

이유는 자기회귀(Autoregressive) 생성 중 이전 토큰들의 문맥을 다시 계산하지 않기 위해 저장해 두는 **KV Cache(Key-Value 캐시)** 때문입니다. 80개 레이어, 64개 어텐션 헤드, 헤드 차원 `128`을 쓰는 표준 **MHA(Multi-Head Attention)** 70B 모델에서 토큰 1개가 만드는 KV 캐시 크기를 계산해 보겠습니다.

- **토큰 1개당 KV 캐시**: `2 (Key, Value) × 80 layers × 64 heads × 128 dim × 2 bytes = 2,621,440 bytes ≈ 2.5 MB`
- **128K(`131,072` 토큰) 단일 요청**: `131,072 × 2.5 MB = 320 GB` (모델 가중치 `140 GB`의 **2.28배**!)
- **동시 사용자 `Batch = 32`명 서빙 시**: `32 × 320 GB = 10,240 GB (10 TB)`

즉, 장문 컨텍스트 서빙의 진짜 물리적 병목은 모델 파라미터가 아니라 **매 토큰마다 HBM(고대역폭 메모리)에 쌓이고 매 디코딩 스텝마다 반복해서 읽혀야 하는 KV 캐시 용량과 메모리 대역폭(`TB/s`)**입니다.

---

## 2. 핵심 직관: 개인 바인더(MHA) → 팀 공용 바인더(GQA) → 암호 요약 노트(MLA)

어텐션 아키텍처의 진화는 **"품질 손실 없이 이 `10 TB`짜리 기억 장부를 어떻게 `90%` 이상 압축할 것인가?"**에 대한 해답입니다.

```mermaid
flowchart LR
    H["입력 은닉 벡터 h_t"] --> MHA["MHA: 64명 상담원이 각자 전용 K,V 바인더 보관 (100% 메모리)"]
    H --> GQA["GQA-8: 8명씩 한 팀이 공용 K,V 바인더 8권 공유 (12.5% 메모리, 8배 절감)"]
    H --> MLA["MLA: 핵심 잠재 요약본 c_t^KV 한 줄만 보관 + 질문지에 해석표 흡수 (~4~7% 메모리)"]
    H --> ROPE["RoPE: 절대 좌석표 대신 시계 바늘 회전 각도 차이로 단어 간 상대 거리 인식"]
```

1. **MHA (Multi-Head Attention)**: 64개의 질문 헤드(Query Head)가 각각 자기만의 Key, Value 메모장을 따로 보관합니다. 표현력은 풍부하지만 메모리가 `100%` 소모됩니다.
2. **MQA & GQA (Grouped-Query Attention)**: 64개 질문 헤드를 8개 그룹으로 묶어, 한 그룹(8개 Query)이 단 1개의 Key·Value 바인더만 공유합니다(`GQA-8`). KV 캐시가 정확히 `1/8`(`12.5%`, 단일 128K 요청 기준 `320 GB → 40 GB`)로 줄어들면서도 MHA와 거의 대등한 정확도를 유지해 Llama-3, Qwen-2.5 등의 표준이 되었습니다.
3. **MLA (Multi-head Latent Attention, DeepSeek-V2/V3)**: 한 단계 더 나아가 Key와 Value를 그대로 저장하는 대신 **`512`차원의 압축 잠재 벡터(Latent Vector)** 하나에 핵심 의미를 꾹 눌러 담아 캐싱합니다. 놀라운 점은 추론할 때 이 압축 노트를 다시 원래 크기로 풀어서 HBM에 저장하지 않고, **복원 규칙 행렬을 질문(Query) 쪽에 미리 곱해 흡수(Weight Absorption)**시켜 압축된 상태 그대로 어텐션을 계산한다는 것입니다. 그 결과 KV 캐시를 MHA 대비 **`93% ~ 98%`까지 압축**하면서도 오히려 GQA보다 더 높은 추론 품질을 달성합니다.

---

## 3. RoPE (Rotary Position Embedding)의 직관: 시계 바늘 회전으로 거리 재기

어텐션은 기본적으로 단어 순서를 모릅니다. 초기 트랜스포머는 단어 벡터에 `1번 좌석, 2번 좌석` 같은 절대 숫자를 더했지만, 학습 때 `4K` 좌석까지만 본 모델에게 추론 때 `128K` 좌석표를 주면 완전히 고장 났습니다.

**RoPE**는 벡터에 숫자를 더하는 대신, 2차원 평면 위의 **시계 바늘처럼 토큰 위치 $t$에 비례하는 각도($t\theta$)만큼 Query와 Key 벡터를 회전**시킵니다.
- 10번째 단어와 13번째 단어의 내적을 구하든, 10,000번째 단어와 10,003번째 단어의 내적을 구하든 **두 시계 바늘 사이의 벌어진 각도 차이는 똑같이 `3칸 회전각`**입니다.
- 빠른 초침(고주파 차원)은 바로 옆 단어의 어순을 정밀하게 구분하고, 느린 시침(저주파 차원)은 수만 토큰 떨어진 문단 사이의 거시적 거리를 파악합니다.
""",
        spoken_script_ko=(
            "출퇴근길 오디오 요약입니다. 왜 128케이 장문 컨텍스트 서빙에서는 모델 가중치보다 케이브이 캐시가 지피유 메모리를 삼켜버릴까요? "
            "칠십 빌리언 모델을 비에프십육으로 올리면 가중치는 약 백사십 기가바이트로 고정됩니다. "
            "하지만 표준 멀티헤드 어텐션에서는 토큰 하나당 이점오 메가바이트의 케이브이 캐시가 생기고, 백이십팔케이 길이 요청 서른두 개만 동시에 들어와도 "
            "무려 십 테라바이트의 메모리가 필요합니다. 이를 해결하기 위해 그룹드 쿼리 어텐션, 지큐에이는 여덟 개의 쿼리 헤드가 하나의 케이브이 바인더를 공유해 "
            "메모리를 팔분의 일로 줄였습니다. 나아가 딥시크 브이투와 브이쓰리가 도입한 멀티헤드 잠재 어텐션, 엠엘에이는 케이와 브이를 오백십이 차원의 압축 잠재 벡터로 줄여 저장합니다. "
            "특히 추론 시 압축을 다시 풀어 메모리에 올리지 않고, 복원 행렬을 쿼리 가중치에 미리 흡수시켜 구십삼 퍼센트 이상 메모리를 아끼면서도 더 높은 성능을 냅니다. "
            "여기에 로터리 포지션 임베딩, 로프는 벡터를 시계 바늘처럼 위치에 비례해 회전시켜 두 단어 사이의 각도 차이만으로 상대적 거리를 자연스럽게 인식하게 해 줍니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="GQA는 MQA의 추론 대역폭·KV 메모리 절감 이점을 유지하면서 MHA 수준의 품질을 복원한다.",
                source_url="https://arxiv.org/abs/2305.13245",
                source_locator="Ainslie et al. (EMNLP 2023), GQA Paper, Section 3 & Table 1",
                experiment_setup="T5-XXL 및 uptrained 모델에서 MHA, MQA, GQA-8 추론 지연시간 및 다운스트림 품질 비교",
            ),
            EvidenceSeed(
                claim_text="MLA는 저차원 KV 공동 압축과 추론 시 행렬 흡수를 통해 DeepSeek-V2에서 KV 캐시를 93.3% 절감하면서도 MHA보다 우수한 성능을 달성한다.",
                source_url="https://arxiv.org/abs/2405.04434",
                source_locator="DeepSeek-V2 Technical Report, Section 2.1.2, Figure 2 & Table 1",
                experiment_setup="DeepSeek-V2 236B MoE 아키텍처 및 MHA/GQA/MLA 동등 규모 어블레이션 실험",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="attention-gqa-mla-rope",
        level=2,
        title="MHA·MQA·GQA·MLA 구조 분해와 Decoupled RoPE 데이터 흐름 및 핵심 오개념 FAQ",
        body_markdown=r"""# MHA·MQA·GQA·MLA 구조 분해와 Decoupled RoPE 데이터 흐름

## 1. 아키텍처별 KV 캐시 차원 구조와 정량 비교 (G1)

은닉 차원 $d = 5120$, 어텐션 헤드 수 $n_h = 128$, 헤드당 차원 $d_h = 128$인 프론티어 모델(60 레이어, `BF16 = 2 bytes`)에서 `128K(131,072)` 시퀀스 1개를 처리할 때 각 어텐션 구조가 레이어당 캐싱하는 원소 수와 총 메모리는 다음과 같습니다.

| 아키텍처 | 레이어·토큰당 캐시 원소 수 | 수식 표현 | 토큰당 전체 레이어 메모리 | `128K` 단일 시퀀스 KV 용량 |
|---|---:|---|---:|---:|
| **MHA** ($n_{kv}=128$) | `32,768`개 | $2 \cdot n_h \cdot d_h$ | `3.75 MB` (`3,932,160 bytes`) | **`480.0 GB`** |
| **GQA-8** ($n_{kv}=8$) | `2,048`개 | $2 \cdot n_{kv} \cdot d_h$ | `240.0 KB` (`245,760 bytes`) | **`30.0 GB`** |
| **MQA** ($n_{kv}=1$) | `256`개 | $2 \cdot 1 \cdot d_h$ | `30.0 KB` (`30,720 bytes`) | **`3.75 GB`** |
| **MLA** ($d_c=512, d_h^R=64$) | **`576`개** | $d_c + d_h^R$ | **`67.5 KB`** (`69,120 bytes`) | **`8.44 GB`** (`98.2%` 절감) |

MLA는 MQA의 `2.25`개 헤드 분량(`576 / 256 = 2.25`)밖에 안 되는 극소량의 메모리만 쓰면서, 내부적으로는 `128`개 헤드 각각이 서로 다른 복원 행렬($W_i^{UK}, W_i^{UV}$)을 가지므로 표현력은 MHA를 상회합니다.

---

## 2. MLA + Decoupled RoPE 데이터 흐름 다이어그램

MLA의 가장 정교한 구조적 설계는 **"내용 정보를 담은 압축 잠재 경로(Content Latent Path)"**와 **"위치 회전을 담당하는 분리형 RoPE 경로(Decoupled RoPE Path)"**를 두 갈래로 쪼갠 것입니다.

```mermaid
flowchart TD
    HT["입력 은닉 상태 h_t (차원 d)"] --> WDQ["Query 압축 W^DQ"]
    HT --> WDKV["KV 공동 압축 W^DKV"]
    HT --> WKR["공유 RoPE Key 투영 W^KR"]

    WDQ --> CQ["Query 잠재 벡터 c_t^Q (d_c')"]
    CQ --> WUQ["내용 Query 복원 W_i^UQ (추론 시 W_i^UK 흡수)"]
    CQ --> WQR["위치 Query 투영 W_i^QR + RoPE 회전"]

    WDKV --> CKV["압축 KV 잠재 벡터 c_t^KV (차원 512) -> KV Cache 저장!"]
    WKR --> KPE["RoPE 회전 적용 공유 키 k_t^R (차원 64) -> KV Cache 저장!"]

    WUQ --> SCORE["어텐션 점수 합산: 내용 내적 + 위치(RoPE) 내적"]
    CKV --> SCORE
    WQR --> SCORE
    KPE --> SCORE

    SCORE --> SOFT["Softmax 가중합: 잠재 벡터 c_s^KV 위에서 직접 집계"]
    SOFT --> WUVO["출력 흡수 행렬 (W_i^UV * W_i^O) 통과 -> 최종 출력 u_t"]
```

### 입력 → 출력 4단계 흐름
1. **공동 저랭크 압축**: 입력 $h_t$에 $W^{DKV}$를 곱해 Key와 Value의 공통 의미가 압축된 $c_t^{KV}$(`512`차원)를 만듭니다.
2. **위치 키 분리(Decoupled RoPE)**: 만약 $c_t^{KV}$에서 복원한 Key에 바로 RoPE 회전 행렬을 걸어버리면, 토큰 위치 차이($t-s$)에 따라 회전 행렬이 매번 달라져 복원 가중치 $W^{UK}$를 Query 쪽으로 미리 합칠 수 없게 됩니다. 따라서 작은 `64`차원짜리 전용 위치 키 $k_t^R$(전 헤드 공유, MQA 방식)을 별도로 뽑아 거기에만 RoPE를 적용합니다.
3. **압축 캐싱**: HBM의 KV 캐시에는 거대한 $K, V$ 대신 오직 **`(c_t^KV, k_t^R)` 합계 `576`차원**만 저장합니다.
4. **행렬 흡수 추론**: 디코딩 시 각 헤드의 Query가 미리 $W_i^{UQ}(W_i^{UK})^\top$로 변환되어 `512`차원 공간에서 $c_s^{KV}$와 직접 내적하고, 어텐션 가중합 결과에도 $W_i^{UV}W_i^O$를 한 번에 곱해 최종 출력을 뽑습니다.

---

## 3. 핵심 오개념 교정 FAQ

- **Q1. "MLA는 추론할 때마다 캐시에서 $c_t^{KV}$를 꺼내 $W^{UK}, W^{UV}$를 곱해서 원래 크기의 $K, V$ 텐서를 HBM에 복원한 뒤 어텐션을 돈다?"**
  - **교정**: **가장 흔한 치명적 오해입니다.** 디코딩 스텝마다 전체 시퀀스 길이 $S$에 대해 $K, V$를 HBM에 복원하면 메모리 대역폭 절감 효과가 완전히 사라집니다. 선형 변환 사이에 비선형 활성화 함수가 없기 때문에 행렬 곱셈의 결합법칙 $(A B) C = A (B C)$을 이용해 $W^{UK}$는 Query 투영에, $W^{UV}$는 Output 투영에 흡수시켜 **복원 과정 자체를 없앱니다.**
- **Q2. "RoPE는 상대 위치 각도만 보니까, 4K 길이로만 학습해도 128K 문서를 바로 넣으면 알아서 외삽(Extrapolation)된다?"**
  - **교정**: 아닙니다. 학습 길이 $L=4096$을 넘어서는 순간 저주파 차원들이 학습 때 한 번도 본 적 없는 회전각 구간에 진입하면서 어텐션 점수가 폭주하고 Perplexity가 수백 배로 터집니다. 이를 막기 위해 고주파(국소 어순)는 그대로 두고 저주파(장거리)만 선형 보간하며 어텐션 온도(Temperature)를 보정하는 **YaRN / NTK-by-parts** 스케일링과 장문 추가 학습이 필수입니다.
- **Q3. "MQA가 KV 메모리는 가장 작은데 왜 GQA와 MLA가 등장했나?"**
  - **교정**: MQA는 모든 Query 헤드가 단 1개의 KV 헤드만 보므로 장문 추론 품질 하락이 눈에 띄게 발생하며, 무엇보다 `Tensor Parallelism(TP = 8)` 분산 서빙 시 1개뿐인 KV 헤드를 8개 GPU에 쪼갤 수 없어 결국 각 GPU에 복제해야 하는 비효율이 생깁니다.
""",
        spoken_script_ko=(
            "레벨 투 구조 해설입니다. 멀티헤드 잠재 어텐션 엠엘에이를 제대로 이해하려면 왜 내용 경로와 로프 위치 경로를 두 갈래로 분리했는지 알아야 합니다. "
            "원래 행렬 흡수가 가능하려면 쿼리와 키 사이에 끼어 있는 가중치 행렬들을 미리 곱해 하나로 합칠 수 있어야 합니다. "
            "그런데 만약 복원된 키에 곧바로 로프 회전 변환을 걸면, 쿼리 위치와 키 위치의 차이에 따라 달라지는 회전 행렬이 두 가중치 행렬 한가운데에 끼어 버려서 "
            "가중치를 미리 합치는 것이 수학적으로 불가능해집니다. "
            "딥시크 연구진은 이를 해결하기 위해 오백십이 차원의 내용 잠재 벡터에는 로프를 걸지 않고 행렬 흡수를 온전히 적용한 뒤, "
            "육십사 차원의 작은 공유 위치 벡터를 별도로 뽑아 거기에만 로프 회전을 거는 디커플드 로프 구조를 고안했습니다. "
            "덕분에 에이치비엠 캐시에는 오백십이 더하기 육십사, 총 오백칠십육 차원만 저장되어 육십 레이어 백이십팔케이 시퀀스에서도 사백팔십 기가바이트가 아닌 팔점사 기가바이트만 사용합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="RoPE는 복소 평면 회전 행렬을 통해 내적 결과가 오직 상대 위치 차이(m-n)와 벡터 내용에만 의존하도록 만든다.",
                source_url="https://arxiv.org/abs/2104.09864",
                source_locator="Su et al. (RoFormer, 2021), Section 3.2.1, Eq. (13)-(16)",
                experiment_setup="절대 위치 임베딩 대비 복소 회전 내적의 상대 위치 불변성 유도 및 장문 수렴 실험",
            ),
            EvidenceSeed(
                claim_text="RoPE 행렬이 W^UQ와 W^UK 사이에 위치 의존적으로 개입해 행렬 흡수를 가로막기 때문에 MLA는 Decoupled RoPE 공유 키 k_t^R을 분리 설계하였다.",
                source_url="https://arxiv.org/abs/2405.04434",
                source_locator="DeepSeek-V2 Technical Report, Section 2.1.2, Eq. (12)-(19)",
                experiment_setup="Naive RoPE 결합 실패 분석 및 Decoupled RoPE(d_h^R = d_h / 2) 아키텍처 검증",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="attention-gqa-mla-rope",
        level=3,
        title="MLA 행렬 흡수(Weight Absorption) 수식 유도, YaRN 주파수 보간 & PyTorch 원리 구현",
        body_markdown=r"""# MLA 행렬 흡수(Weight Absorption) 수식 유도와 YaRN · PyTorch 원리 구현

## 1. 정량적 병목 계산 (G1): `Batch=32, Seq=128K`에서의 KV 바이트 및 대역폭 한계

프론티어급 설정인 레이어 수 $L = 60$, 쿼리 헤드 수 $n_h = 128$, 헤드 차원 $d_h = 128$, 정밀도 `BF16`(`2 bytes`), 배치 $B = 32$, 컨텍스트 길이 $S = 131,072$ (`128K`)에서 KV 캐시 메모리와 단일 Decode 스텝당 HBM 읽기 트래픽을 정밀 계산합니다.

1. **표준 MHA ($n_{kv} = 128$)**:
   $$\text{Bytes}_{\text{MHA}} = 2 \times B \times S \times L \times n_h \times d_h \times 2 = 2 \times 32 \times 131,072 \times 60 \times 128 \times 128 \times 2 = 16,492,674,416,640\text{ bytes} = 15,360\text{ GiB}\; (16.49\text{ TB})$$
2. **GQA-8 ($n_{kv} = 8$)**:
   $$\text{Bytes}_{\text{GQA-8}} = \frac{8}{128}\text{Bytes}_{\text{MHA}} = 960\text{ GiB} \approx 1.03\text{ TB}$$
   H100 8장 노드(`3.35 TB/s × 8 = 26.8 TB/s` 합산 대역폭)에서도 **토큰 1개를 생성할 때마다** `960 GiB`의 KV 캐시를 읽어야 하므로 오직 KV 읽기만으로 스텝당 최소 `38.5 ms`(`25.9 tok/s/batch`)의 물리적 하한에 부딪힙니다.
3. **DeepSeek-V2/V3 MLA ($d_c = 512,\; d_h^R = 64$)**:
   $$\text{Bytes}_{\text{MLA}} = B \times S \times L \times (d_c + d_h^R) \times 2 = 32 \times 131,072 \times 60 \times 576 \times 2 = 289,910,292,480\text{ bytes} = \mathbf{270\text{ GiB}}$$
   - MHA 대비 **`98.24%` 감소** (`56.89배` 압축), GQA-8 대비로도 **`71.88%` 추가 절감**(`3.56배` 압축)되어 단일 8×H100(`640 GB` HBM) 노드에 `Batch=32, 128K` 전체 캐시와 가중치가 동시에 상주합니다.

---

## 2. 정밀 수식, 텐서 차원(`shape`) 및 행렬 흡수 증명 (G2)

입력 텐서를 $H \in \mathbb{R}^{B \times S \times d}$라 할 때 단일 레이어의 MLA 연산을 텐서 차원과 함께 추적합니다.

### 2.1 저차원 잠재 투영 (Down-Projection)
$$C^{KV} = H W^{DKV} \in \mathbb{R}^{B \times S \times d_c}, \quad C^Q = H W^{DQ} \in \mathbb{R}^{B \times S \times d_c'}$$
여기서 $W^{DKV} \in \mathbb{R}^{d \times d_c}$ ($d_c \ll n_h d_h$), $W^{DQ} \in \mathbb{R}^{d \times d_c'}$ 입니다(쿼리 저랭크 압축은 학습 시 Activation 메모리를 줄이기 위함).

### 2.2 왜 Naive RoPE는 행렬 흡수를 파괴하는가?
만약 헤드 $i \in \{1,\dots,n_h\}$의 복원된 쿼리 $q_{t,i} = c_t^Q W_i^{UQ} \in \mathbb{R}^{1 \times d_h}$와 키 $k_{s,i} = c_s^{KV} W_i^{UK} \in \mathbb{R}^{1 \times d_h}$에 위치 회전 직교 행렬 $\mathcal{R}_t \in \mathbb{R}^{d_h \times d_h}$ ($\mathcal{R}_t \mathcal{R}_s^\top = \mathcal{R}_{t-s}$)를 직접 곱하면 내적은 다음과 같이 됩니다.
$$(q_{t,i}\mathcal{R}_t)(k_{s,i}\mathcal{R}_s)^\top = c_t^Q \Big(W_i^{UQ} \mathcal{R}_{t-s} (W_i^{UK})^\top\Big) (c_s^{KV})^\top$$
가운데 낀 $\mathcal{R}_{t-s}$가 매 상대 거리 $(t-s)$마다 변하므로 $W_i^{UQ}(W_i^{UK})^\top$를 정적 상수 행렬로 미리 곱해 둘 수 없으며, 매 스텝 길이 $S$ 전체에 대해 재계산해야 하는 **실패 모드(Failure Mode)**가 발생합니다.

### 2.3 Decoupled RoPE 및 추론 행렬 흡수(Weight Absorption) 닫힌 해
이를 해결하기 위해 위치 무관 내용 벡터($C$)와 RoPE 전용 벡터($R$)를 분리합니다.
- **내용(Content) 파트**: $Q_i^C = C^Q W_i^{UQ} \in \mathbb{R}^{B \times S \times d_h}$, $K_i^C = C^{KV} W_i^{UK} \in \mathbb{R}^{B \times S \times d_h}$, $V_i^C = C^{KV} W_i^{UV} \in \mathbb{R}^{B \times S \times d_v}$
- **분리형 RoPE 파트**: $Q_i^R = \operatorname{RoPE}(C^Q W_i^{QR}) \in \mathbb{R}^{B \times S \times d_h^R}$, 공유 키 $K^R = \operatorname{RoPE}(H W^{KR}) \in \mathbb{R}^{B \times S \times d_h^R}$

이제 시각 $t$의 쿼리와 시각 $s \le t$의 키 사이의 어텐션 로짓 $s_{t,s}^{(i)}$를 전개하면 결합법칙에 의해 $W_i^{UK}$가 쿼리 측으로 완전히 흡수됩니다.
$$s_{t,s}^{(i)} = \frac{q_{t,i}^C (k_{s,i}^C)^\top + q_{t,i}^R (k_s^R)^\top}{\sqrt{d_h + d_h^R}} = \frac{\overbrace{\big(c_t^Q (W_i^{UQ} (W_i^{UK})^\top)\big)}^{\tilde{q}_{t,i}^C \in \mathbb{R}^{1 \times d_c}} (c_s^{KV})^\top + q_{t,i}^R (k_s^R)^\top}{\sqrt{d_h + d_h^R}}$$
마찬가지로 어텐션 확률 $\alpha_{t,s}^{(i)} = \operatorname{Softmax}_s(s_{t,s}^{(i)})$를 적용한 뒤 헤드별 출력 투영 $W_i^O \in \mathbb{R}^{d_v \times d}$를 통과하는 최종 출력 $u_t \in \mathbb{R}^{1 \times d}$에서도 $W_i^{UV}$가 출력 측으로 흡수됩니다.
$$u_t = \sum_{i=1}^{n_h} \left(\sum_{s=1}^t \alpha_{t,s}^{(i)} c_s^{KV} W_i^{UV}\right) W_i^O = \sum_{i=1}^{n_h} \underbrace{\left(\sum_{s=1}^t \alpha_{t,s}^{(i)} c_s^{KV}\right)}_{o_{t,i}^{\text{lat}} \in \mathbb{R}^{1 \times d_c}} \underbrace{\big(W_i^{UV} W_i^O\big)}_{W_i^{\text{abs},O} \in \mathbb{R}^{d_c \times d}}$$
- **시간·공간 복잡도**: 추론 KV 캐시 공간 복잡도는 $O(B \cdot S \cdot (d_c + d_h^R))$이며, 단일 토큰 Decode 시 어텐션 연산 복잡도는 모든 $n_h$개 헤드가 단일 공유 잠재 캐시 $C^{KV} \in \mathbb{R}^{B \times S \times d_c}$를 읽는 **거대 MQA 형태**인 $O(B \cdot n_h \cdot S \cdot (d_c + d_h^R))$가 됩니다.

### 2.4 YaRN (NTK-by-parts) 장문 주파수 스케일링
기본 RoPE 주파수 $\theta_j = b^{-2j/d_h^R}$의 파장 $\lambda_j = 2\pi / \theta_j$와 원 학습 길이 $L_{\text{orig}}$의 비율 $r_j = L_{\text{orig}} / \lambda_j$에 대해, 확장 배율 $s = L_{\text{ext}} / L_{\text{orig}}$ 적용 시 램프 함수 $\gamma(r_j) \in [0, 1]$로 고주파는 보존하고 저주파만 보간하며 Softmax 온도 역수 $\sqrt{1/t} = 0.1 \ln(s) + 1$을 곱합니다:
$$\theta_j^{\text{YaRN}} = (1 - \gamma(r_j))\frac{\theta_j}{s} + \gamma(r_j)\theta_j$$

---

## 3. From-Scratch 구현 (G3): 행렬 흡수 전/후 수치 동치 검증 `MLAAttention`

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def apply_yarn_rope(x: torch.Tensor, positions: torch.Tensor, scale: float = 4.0, base: float = 10000.0) -> torch.Tensor:
    # x: [B, H, S, D_r] (D_r must be even), positions: [1, 1, S, 1]
    d_r = x.shape[-1]
    idx = torch.arange(0, d_r, 2, device=x.device, dtype=torch.float32)
    theta = base ** (-idx / d_r)
    wavelength = 2.0 * math.pi / theta
    r = 4096.0 / wavelength
    gamma = torch.clamp((r - 1.0) / (32.0 - 1.0), 0.0, 1.0)
    theta_yarn = (1.0 - gamma) * (theta / scale) + gamma * theta
    mscale = 0.1 * math.log(scale) + 1.0 if scale > 1.0 else 1.0
    angles = positions.float() * theta_yarn
    cos, sin = torch.cos(angles) * mscale, torch.sin(angles) * mscale
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1)
    return out.flatten(-2).to(x.dtype)

class MLAAttention(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, d_h: int = 32, d_c: int = 64, d_cq: int = 96, d_r: int = 16):
        super().__init__()
        self.n_heads, self.d_h, self.d_c, self.d_r = n_heads, d_h, d_c, d_r
        self.scale = 1.0 / math.sqrt(d_h + d_r)
        self.w_dq = nn.Linear(d_model, d_cq, bias=False)
        self.w_dkv = nn.Linear(d_model, d_c, bias=False)
        self.w_uq = nn.Parameter(torch.randn(n_heads, d_cq, d_h) * 0.02)
        self.w_uk = nn.Parameter(torch.randn(n_heads, d_c, d_h) * 0.02)
        self.w_uv = nn.Parameter(torch.randn(n_heads, d_c, d_h) * 0.02)
        self.w_qr = nn.Parameter(torch.randn(n_heads, d_cq, d_r) * 0.02)
        self.w_kr = nn.Linear(d_model, d_r, bias=False)
        self.w_o = nn.Parameter(torch.randn(n_heads, d_h, d_model) * 0.02)

    def forward_unabsorbed(self, h: torch.Tensor) -> torch.Tensor:
        b, s, _ = h.shape
        pos = torch.arange(s, device=h.device).view(1, 1, s, 1)
        c_q, c_kv = self.w_dq(h), self.w_dkv(h)
        q_c = torch.einsum("bsd,hdg->bhsg", c_q, self.w_uq)
        k_c = torch.einsum("bsc,hcg->bhsg", c_kv, self.w_uk)
        v_c = torch.einsum("bsc,hcg->bhsg", c_kv, self.w_uv)
        q_r = apply_yarn_rope(torch.einsum("bsd,hdr->bhsr", c_q, self.w_qr), pos)
        k_r = apply_yarn_rope(self.w_kr(h).unsqueeze(1), pos)
        scores = (torch.matmul(q_c, k_c.transpose(-2, -1)) + torch.matmul(q_r, k_r.transpose(-2, -1))) * self.scale
        mask = torch.triu(torch.full((s, s), float("-inf"), device=h.device), diagonal=1)
        attn = F.softmax(scores + mask, dim=-1)
        heads_out = torch.matmul(attn, v_c)
        return torch.einsum("bhsg,hgm->bsm", heads_out, self.w_o)

    def forward_absorbed(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, s, _ = h.shape
        pos = torch.arange(s, device=h.device).view(1, 1, s, 1)
        c_q, c_kv = self.w_dq(h), self.w_dkv(h)
        k_r = apply_yarn_rope(self.w_kr(h).unsqueeze(1), pos).squeeze(1)
        compressed_kv_cache = torch.cat([c_kv, k_r], dim=-1)  # ONLY [B, S, d_c + d_r] stored in HBM!
        w_abs_q = torch.einsum("hdg,hcg->hdc", self.w_uq, self.w_uk)
        w_abs_o = torch.einsum("hcg,hgm->hcm", self.w_uv, self.w_o)
        q_tilde = torch.einsum("bsd,hdc->bhsc", c_q, w_abs_q)
        q_r = apply_yarn_rope(torch.einsum("bsd,hdr->bhsr", c_q, self.w_qr), pos)
        scores = (torch.einsum("bhsc,btc->bhst", q_tilde, c_kv) + torch.einsum("bhsr,btr->bhst", q_r, k_r)) * self.scale
        mask = torch.triu(torch.full((s, s), float("-inf"), device=h.device), diagonal=1)
        attn = F.softmax(scores + mask, dim=-1)
        latent_agg = torch.einsum("bhst,btc->bhsc", attn, c_kv)
        return torch.einsum("bhsc,hcm->bsm", latent_agg, w_abs_o), compressed_kv_cache

if __name__ == "__main__":
    torch.manual_seed(42)
    mla = MLAAttention().eval()
    x = torch.randn(2, 32, 256)
    y_train = mla.forward_unabsorbed(x)
    y_infer, kv_cache = mla.forward_absorbed(x)
    assert torch.allclose(y_train, y_infer, atol=1e-5), "Absorbed inference must match unabsorbed forward!"
```

### 프로덕션 오픈소스 매핑 (Production Mapping)
- **`Transformers` (`HuggingFace`)**: `transformers.models.deepseek_v3.modeling_deepseek_v3.DeepseekV3Attention` 클래스에서 `kv_a_proj_with_mqa`($W^{DKV}$와 $W^{KR}$ 결합 투영), `kv_a_layernorm`(RMSNorm 안정화), `kv_b_proj`($W^{UK}, W^{UV}$) 및 `rope_scaling={"rope_type": "yarn", "factor": 40, "beta_fast": 32, "beta_slow": 1, "mscale": 1.0}`으로 매핑됩니다.
- **`vLLM`**: `vllm/model_executor/layers/attention/mla_attention.py`(`MLACommonImpl`) 및 Hopper/Blackwell 전용 `FlashMLA` 백엔드가 초기화 시 `w_kc`(즉 $W^{UK}$)와 `w_vc`($W^{UV}$)를 미리 전치·결합하며, Paged KV 캐시 슬롯 크기를 `kv_lora_rank + qk_rope_head_dim`(`576`)으로 단일화합니다.
- **`SGLang`**: `python/sglang/srt/models/deepseek_v2.py`에서 `forward_absorb`(Decode용 MQA 커널)와 `forward_normal`(Prefill용 `FlashAttention` MHA 커널)을 동적으로 분기해 실행합니다.

---

## 4. 대안 기법 정량·정성 비교표 및 안티패턴 (G4)

| 비교 항목 | 표준 MHA | GQA-8 | MQA | MLA (Unabsorbed Prefill) | MLA (Absorbed Decode) |
|---|---|---|---|---|---|
| **레이어당 KV 원소 수** | $2 n_h d_h$ (`32,768`) | $2 n_{kv} d_h$ (`2,048`) | $2 d_h$ (`256`) | 캐시는 $d_c+d_h^R$ (`576`) 저장 | $d_c + d_h^R$ (`576`) 읽기 |
| **어텐션 내적 차원** | $d_h$ (`128`) | $d_h$ (`128`) | $d_h$ (`128`) | $d_h + d_h^R$ (`192`) | **$d_c + d_h^R$ (`576`, 연산량 증가)** |
| **Decode 산술 강도** | 극도로 낮음 (`~1 FLOP/B`) | 낮음 (`~8 FLOP/B`) | 높음 (`~128 FLOP/B`) | 부적합 (복원 오버헤드) | **매우 높음 (`~242 FLOP/B`)** |
| **장문 추론 정확도** | 기준선 (높음) | MHA 근접 | 품질 저하 뚜렷 | **MHA 상회** | **MHA 상회 (수치 동치)** |

## When NOT to Use (안티패턴)

1. **긴 프롬프트 Prefill 구간에서 Absorbed MLA 커널을 그대로 호출하는 안티패턴**: 흡수 모드에서는 헤드당 내적·집계 차원이 `128 → 512`로 **4배** 커집니다. 이미 Compute-bound인 장문 Prefill에서 흡수 모드를 돌리면 Tensor Core FLOPs가 `3~4배` 낭비되어 TTFT(첫 토큰 지연시간)가 폭증합니다. Prefill에서는 반드시 $c_t^{KV}$를 일시 복원해 표준 `FlashAttention`(`d_h=192`)으로 돌리고 캐시에만 압축 저장해야 합니다.
2. **기존 학습된 GQA 체크포인트를 재학습 없이 단순 SVD 절단만으로 MLA로 변환해 배포하는 안티패턴**: 원래 전체 차원에 걸려 있던 RoPE 회전 성분이 저랭크 행렬 흡수와 충돌하므로, Decoupled RoPE 분리를 위한 충분한 토큰 규모의 Continual Pre-training(Upcycling) 없이는 장문 정확도가 붕괴합니다.
3. **장문 확장 시 균일 선형 위치 보간(Uniform Position Interpolation, 모든 주파수를 $1/s$로 축소)을 적용하는 안티패턴**: 인접 토큰 사이의 고주파 위상 차이까지 $1/40$로 눌려버려 코드 구문이나 괄호 짝 같은 국소 해상도(Local Resolution)가 파괴됩니다. 반드시 `YaRN`이나 `NTK-by-parts`처럼 파장별로 차등 스케일링해야 합니다.
""",
        spoken_script_ko=(
            "레벨 쓰리 핵심 수식과 구현 정리입니다. 엠엘에이 행렬 흡수의 본질은 행렬 곱셈의 결합법칙입니다. "
            "내용 쿼리는 잠재 쿼리 벡터에 업 프로젝션 행렬 더블유 유 큐를 곱해 만들어지고, 내용 키는 잠재 케이브이 벡터에 더블유 유 케이를 곱해 만들어집니다. "
            "어텐션 점수를 구할 때 쿼리와 키의 전치를 곱하면, 가운데에 더블유 유 큐와 더블유 유 케이 전치의 곱이 나란히 놓입니다. "
            "두 행렬 모두 입력 토큰에 의존하지 않는 고정 가중치이므로, 추론 시 미리 곱해 하나의 흡수 쿼리 행렬로 합쳐 둘 수 있습니다. "
            "출력 단계에서도 마찬가지로 밸류 복원 행렬 더블유 유 브이와 출력 투영 행렬 더블유 오를 미리 곱해 합칩니다. "
            "그 결과 디코딩 시에는 오백십이 차원의 잠재 케이브이와 육십사 차원의 분리형 로프 키만 에이치비엠에서 읽어 오면 됩니다. "
            "다만 주의할 안티패턴이 있습니다. 흡수 모드는 내적 차원이 백이십팔에서 오백십이로 커져 연산량이 늘어나므로, "
            "연산 병목인 프리필 단계에서는 임시 복원 후 플래시어텐션을 쓰고 메모리 대역폭 병목인 디코드 단계에서만 흡수 커널을 실행해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="MLA는 추론 시 W^UK를 W^UQ에 흡수하고 W^UV를 W^O에 흡수하여 전체 K, V 복원 없이 MQA 형태로 디코딩을 수행한다.",
                source_url="https://arxiv.org/abs/2405.04434",
                source_locator="DeepSeek-V2 Technical Report, Section 2.1.2, Eq. (9)-(19) & Table 1",
                experiment_setup="DeepSeek-V2 60-layer, n_h=128, d_c=512, d_h^R=64 아키텍처 명세",
            ),
            EvidenceSeed(
                claim_text="DeepSeek-V3는 671B(활성 37B) 규모에서도 동일한 MLA(d_c=512, d_h^R=64)와 Decoupled RoPE 구조를 유지해 128K 장문 추론 효율을 입증했다.",
                source_url="https://arxiv.org/abs/2412.19437",
                source_locator="DeepSeek-V3 Technical Report, Section 2.1.1, Eq. (1)-(11)",
                experiment_setup="61-layer, 128 heads, kv_lora_rank=512, q_lora_rank=1536, qk_rope_head_dim=64",
            ),
            EvidenceSeed(
                claim_text="YaRN은 파장 대 컨텍스트 비율에 따른 NTK-by-parts 주파수 보간과 어텐션 Softmax 온도 스케일링(0.1 ln(s) + 1)으로 128K 외삽 성능을 보존한다.",
                source_url="https://arxiv.org/abs/2309.00071",
                source_locator="Peng et al. (ICLR 2024, YaRN), Section 3.2-3.4, Eq. (12)-(21)",
                experiment_setup="Llama-2 7B/13B/70B 4K -> 64K/128K 확장 Perplexity 및 Passkey Retrieval 실험",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="attention-gqa-mla-rope",
        level=4,
        title="MLA Prefill/Decode 이중 커널 손익분기점, Roofline 전환 및 DP-Attention 분산 서빙 설계",
        body_markdown=r"""# MLA Prefill/Decode 이중 커널 손익분기점과 DP-Attention 분산 서빙 설계

## 1. 정량적 Roofline 병목 분석 (G1): 왜 MLA Decode는 GPU를 Compute-Bound 근처까지 끌어올리는가?

NVIDIA H100 SXM GPU 1장의 스펙은 `BF16 Tensor Core = 989 TFLOPS`, `HBM3 대역폭 = 3.35 TB/s`이므로 Roofline 모델의 **산술 강도 변곡점(Ridge Point)**은 다음과 같습니다.
$$I_{\text{ridge}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx \mathbf{295.2\text{ FLOPs/Byte}}$$

이제 $n_h = 128, d_h = 128, d_c = 512, d_h^R = 64$ 모델에서 단일 시퀀스 Decode($S_q = 1$, 과거 컨텍스트 $S_{kv} \gg 1$) 어텐션 커널의 **KV 캐시 바이트당 연산량(Arithmetic Intensity)**을 비교해 보겠습니다.

1. **표준 MHA Decode**: KV 읽기 `2 × 128 × 128 × 2 = 65,536 bytes/tok`, 연산 `4 × 128 × 128 = 65,536 FLOPs/tok`
   $$\implies I_{\text{MHA}} = \mathbf{1.0\text{ FLOP/Byte}} \quad (\text{Tensor Core 가동률 } 0.34\%,\text{ 철저한 HBM 대역폭 병목!})$$
2. **GQA-8 Decode**: 16개 쿼리 헤드가 1개 KV 헤드 공유 $\implies I_{\text{GQA-8}} = \mathbf{16.0\text{ FLOPs/Byte}}$ (여전히 Ridge Point `295.2`의 `5.4%` 수준).
3. **Absorbed MLA Decode (`FlashMLA`)**: HBM에서 읽는 KV 데이터는 전 헤드 공유 $(c_s^{KV}, k_s^R)$ 단 `576 × 2 = 1,152 bytes/tok`뿐이지만, Tensor Core 위에서 **128개 쿼리 헤드 전체**가 이 공유 타일에 대해 내적(`576`차원)과 잠재 집계(`512`차원)를 수행합니다!
   $$F_{\text{abs,decode}} = 2 \cdot n_h \cdot (d_c + d_h^R) + 2 \cdot n_h \cdot d_c = 2 \times 128 \times (576 + 512) = 278,528\text{ FLOPs/tok}$$
   $$I_{\text{MLA,decode}} = \frac{278,528\text{ FLOPs}}{1,152\text{ bytes}} \approx \mathbf{241.8\text{ FLOPs/Byte}}$$
   배치 크기나 MTP(Multi-Token Prediction, $S_q = 2$) 투기적 검증 토큰이 단 1개만 추가되어도 $I_{\text{MLA}} = 483.6 > 295.2\text{ FLOPs/Byte}$가 되어 **Decode 어텐션이 HBM 대역폭 병목을 탈출해 Tensor Core 연산 속도로 실행**됩니다. 이것이 `FlashMLA`가 H100에서 `580~660 TFLOPS`를 찍는 물리적 비결입니다.

---

## 2. Prefill vs Absorbed 커널 전환 수식 및 TP vs DP-Attention 실패 모드 (G2)

### 2.1 쿼리 청크 길이 $S_q$에 따른 이중 커널 손익분기점 ($S_q^*$)
쿼리 길이 $S_q$, 총 컨텍스트 길이 $S_{kv}$($S_{kv} \ge S_q$)에 대해 단일 레이어 어텐션 시간 $T = \max\left(\frac{\text{FLOPs}}{\text{PeakFLOPS}}, \frac{\text{Bytes}}{\text{BW}_{\text{HBM}}}\right)$를 비교합니다(텐서 차원: $Q_{\text{unabs}} \in \mathbb{R}^{B \times n_h \times S_q \times 192}$, $\tilde{Q}_{\text{abs}} \in \mathbb{R}^{B \times n_h \times S_q \times 576}$):
- **Unabsorbed (복원 후 표준 FlashAttention)**:
  $$F_{\text{unabs}}(S_q, S_{kv}) = 2 n_h S_{kv} d_c (d_h + d_v) + 2 n_h S_q S_{kv} (d_h + d_h^R + d_v)$$
  여기서 첫 항은 $C^{KV} \in \mathbb{R}^{S_{kv} \times 512}$로부터 $K^C, V^C \in \mathbb{R}^{128 \times S_{kv} \times 128}$를 복원하는 선형 투영 비용이고, 둘째 항은 차원 `192 + 128 = 320`인 어텐션 코어 FLOPs입니다.
- **Absorbed (흡수 MQA 커널)**:
  $$F_{\text{abs}}(S_q, S_{kv}) = 2 n_h d_c (d_h + d_v) \cdot S_q + 2 n_h S_q S_{kv} (d_c + d_h^R + d_c)$$
  어텐션 코어 차원이 `576 + 512 = 1,088`로 Unabsorbed(`320`) 대비 **`3.4배` 무겁습니다**. 두 연산량이 교차하는 손익분기 쿼리 길이 $S_q^*$를 풀면:
  $$2 n_h S_q^* S_{kv} (1088 - 320) \approx 2 n_h (S_{kv} - S_q^*) \cdot 512 \cdot 256 \implies S_q^* \approx \mathbf{146\text{ tokens}}$$
  따라서 **`S_q <= 64~128` (Decode 및 소형 Speculative/Chunked 검증)에서는 Absorbed 커널**이 압도적으로 빠르고, **`S_q >= 256` (일반 Prefill 및 Prefix Cache 미스 구간)에서는 Unabsorbed FlashAttention**이 최대 `3.1배` 빠릅니다.

### 2.2 실무 장애·실패 모드 (Failure Modes)
1. **TP=8 분산 서빙에서의 공유 잠재 캐시 중복 복제(Latent Duplication Failure)**:
   `Tensor Parallelism (TP = 8)`은 헤드 축 $n_h = 128 \to 16\text{ heads/GPU}$로 쪼개지만, MLA의 캐시 $(c_t^{KV}, k_t^R) \in \mathbb{R}^{576}$은 **모든 헤드가 공유하는 단일 벡터**이므로 헤드 축으로 쪼갤 수 없습니다! 결과적으로 `TP=8`을 쓰면 8개 GPU 모두에 동일한 `576`차원 캐시가 8번 복제되어 GPU당 실질 압축률이 `1/8`로 증발합니다(GQA-8을 TP=8로 1헤드씩 쪼갠 것보다 오히려 GPU당 `256 vs 576`으로 2.25배 더 많은 HBM을 쓰는 역전 현상 발생!).
   - **해결책 (`DP-Attention`)**: 어텐션 모듈에는 TP 대신 **Data Parallelism(`DP = 8`)**을 적용해 각 GPU가 서로 다른 요청 배치의 KV 캐시만 중복 없이 보유하게 하고, MoE FFN 진입 직전에만 All-to-All(`EP`)로 합칩니다.
2. **FP8 KV 양자화 시 RoPE 채널 스케일 오염**: $c_t^{KV}$와 회전 위상에 민감한 $k_t^R$을 단일 Per-token FP8 스케일로 묶어 양자화하면 장문 Needle-in-a-Haystack 검색률이 급락합니다(`k_t^R`은 BF16 유지 또는 별도 타일 스케일링 필수).

---

## 3. From-Scratch 구현 (G3): Roofline 기반 MLA 이중 커널 디스패처 & TP/DP 메모리 플래너

```python
from dataclasses import dataclass
import torch

@dataclass
class HardwareSpec:
    name: str = "H100-SXM-80GB"
    peak_bf16_tflops: float = 989.0
    tensor_util: float = 0.65
    hbm_bw_tbs: float = 3.35
    num_gpus: int = 8

class MLAServingPlanner:
    def __init__(self, n_heads: int = 128, d_h: int = 128, d_c: int = 512, d_r: int = 64, layers: int = 60):
        self.n_h, self.d_h, self.d_c, self.d_r, self.layers = n_heads, d_h, d_c, d_r, layers

    def estimate_kernel_ms(self, batch: int, s_q: int, s_kv: int, hw: HardwareSpec) -> dict[str, float | str]:
        eff_flops = hw.peak_bf16_tflops * hw.tensor_util * 1e12
        eff_bw = hw.hbm_bw_tbs * 0.85 * 1e12
        # 1) Unabsorbed mode: up-project C^KV -> K^C, V^C then standard FlashAttention
        flops_up = 2 * batch * s_kv * self.n_h * self.d_c * (2 * self.d_h)
        flops_attn_unabs = 2 * batch * self.n_h * s_q * s_kv * (2 * self.d_h + self.d_r)
        bytes_unabs = 2 * batch * (s_kv * (self.d_c + self.d_r) + 2 * s_kv * self.n_h * self.d_h)
        t_unabs_ms = max((flops_up + flops_attn_unabs) / eff_flops, bytes_unabs / eff_bw) * 1e3 * self.layers
        # 2) Absorbed mode: pre-absorbed Q_tilde over shared C^KV without K/V materialization
        flops_q_abs = 2 * batch * s_q * self.n_h * self.d_c * (2 * self.d_h)
        flops_attn_abs = 2 * batch * self.n_h * s_q * s_kv * (2 * self.d_c + self.d_r)
        bytes_abs = 2 * batch * s_kv * (self.d_c + self.d_r)
        t_abs_ms = max((flops_q_abs + flops_attn_abs) / eff_flops, bytes_abs / eff_bw) * 1e3 * self.layers
        optimal = "absorbed_flashmla" if t_abs_ms <= t_unabs_ms else "unabsorbed_flashattn"
        return {"unabsorbed_ms": round(t_unabs_ms, 3), "absorbed_ms": round(t_abs_ms, 3), "selected": optimal}

    def per_gpu_kv_gib(self, total_batch: int, seq_len: int, strategy: str, world_size: int = 8) -> float:
        total_kv_bytes = total_batch * seq_len * self.layers * (self.d_c + self.d_r) * 2
        if strategy == "tp_replicated_mla":
            # Shared latent vector cannot be sharded across heads -> duplicated on every TP rank!
            per_gpu_bytes = total_kv_bytes
        elif strategy == "dp_attention_mla":
            # Each GPU holds 1 / world_size of requests' KV cache without duplication
            per_gpu_bytes = total_kv_bytes / world_size
        elif strategy == "tp_sharded_gqa8":
            gqa_total = total_batch * seq_len * self.layers * (2 * 8 * self.d_h) * 2
            per_gpu_bytes = gqa_total / min(world_size, 8)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        return round(per_gpu_bytes / (1024 ** 3), 2)

if __name__ == "__main__":
    planner = MLAServingPlanner()
    hw = HardwareSpec()
    decode_plan = planner.estimate_kernel_ms(batch=32, s_q=1, s_kv=65536, hw=hw)
    prefill_plan = planner.estimate_kernel_ms(batch=2, s_q=16384, s_kv=16384, hw=hw)
    tp_gib = planner.per_gpu_kv_gib(32, 131072, "tp_replicated_mla", world_size=8)
    dp_gib = planner.per_gpu_kv_gib(32, 131072, "dp_attention_mla", world_size=8)
    assert decode_plan["selected"] == "absorbed_flashmla" and prefill_plan["selected"] == "unabsorbed_flashattn"
    assert dp_gib * 8 == tp_gib
```

### 프로덕션 오픈소스 매핑 (Production Mapping)
- **`SGLang`**: `--enable-dp-attention --tp-size 8 --dp-size 8` 플래그로 어텐션 레이어의 KV 캐시 중복 복제를 제거해 DeepSeek-V3/R1 동시 배치 용량을 `8배` 확장하며, `Chunked Prefill`에서 Prefix Hit 구간과 신규 청크 길이에 따라 `FlashMLA`(흡수) vs `FlashAttention-3`(비흡수)를 자동 분기합니다.
- **`vLLM`**: `--enable-expert-parallel` 및 Data-Parallel Attention 그룹 구성과 함께 `FlashMLA`(`get_mla_metadata`, `flash_mla_with_kvcache`, 헤드 차원 `576` 비대칭 TMA 타일 커널)를 호출해 Decode 대역폭 효율을 극대화합니다.

---

## 4. 분산 어텐션 배포 전략 비교표 및 안티패턴 (G4)

| 서빙 구성 (`8×H100`, `B=32, S=128K`) | 전체 클러스터 유효 KV 메모리 | GPU 1장당 소비 KV 메모리 | 어텐션 통신 오버헤드 | 권장 워크로드 |
|---|---|---:|---|---|
| **GQA-8 + `TP=8`** | `960 GiB` | `120.0 GiB` (OOM!) | 매 레이어 `All-Reduce` | 소배치 초저지연 단일 스트림 |
| **MLA + 순수 `TP=8`** (잠재 캐시 복제) | `270 GiB × 8 = 2,160 GiB` | `270.0 GiB` (OOM!) | 매 레이어 `All-Reduce` | **비권장 (잠재 복제 함정)** |
| **MLA + `DP-Attention=8` + `EP=8`** | **`270 GiB` (복제 0%)** | **`33.75 GiB` (적재 성공!)** | MoE 진입 시 `All-to-All` | **대규모 동시 접속 장문 서빙** |
| **MLA + Prefill/Decode 노드 분리** | Prefill 무상태 / Decode `270 GiB` | Decode GPU당 `33.75 GiB` | 압축 KV(`576`차원)만 RDMA 전송 | TTFT·TPOT SLA 엄격 보장 |

## When NOT to Use (안티패턴)

1. **MLA 모델에 `DP-Attention` 없이 대규모 `TP=8` 또는 `TP=16`만 걸어 KV 메모리가 줄어들 것이라 기대하는 안티패턴**: 공유 잠재 벡터 $c_t^{KV}$가 모든 TP 랭크에 그대로 복제되므로, `TP=8` 기준 GPU당 KV 메모리가 GQA-8(`TP=8` 샤딩 시 GPU당 `256` 원소)보다 오히려 `576 / 256 = 2.25배` 더 커지는 역설적 OOM 장애를 겪습니다.
2. **Prefill/Decode 분리 서빙(Disaggregated Serving)에서 압축 전 $K, V$ 텐서를 RDMA로 전송하는 안티패턴**: MLA의 최대 시스템 강점 중 하나는 P→D 노드 간 KV 캐시 전송량조차 토큰당 `67.5 KB`로 GQA 대비 `3.5배` 작다는 점입니다. 반드시 압축된 `(c_t^KV, k_t^R)` 버퍼 그대로 전송해야 네트워크 병목이 사라집니다.
3. **Decoupled RoPE 키($k_t^R$)와 내용 잠재 벡터($c_t^{KV}$)를 구분하지 않고 거친 `INT4` 균일 양자화를 일괄 적용하는 안티패턴**: 회전 각도 위상 오차가 누적되어 64K 이후 정확한 위치 참조(Passkey/Citation) 정확도가 급락합니다.
""",
        spoken_script_ko=(
            "레벨 포 시스템 병목과 서빙 아키텍처 설계입니다. 엠엘에이가 실제 에이치백 지피유에서 놀라운 디코드 속도를 내는 이유는 단순히 메모리가 줄었기 때문만이 아닙니다. "
            "에이치백의 루프라인 변곡점은 바이트당 약 이백구십오 플롭스입니다. 표준 어텐션 디코드는 바이트당 일 플롭스에 불과해 연산기의 구십구 퍼센트가 놀고 있습니다. "
            "반면 행렬 흡수가 적용된 플래시엠엘에이는 에이치비엠에서 단 오백칠십육 차원의 공유 잠재 벡터만 읽어 온 뒤, "
            "텐서 코어 안에서 백이십팔 개 쿼리 헤드가 동시에 연산을 수행하므로 산술 강도가 바이트당 이백사십이 플롭스까지 치솟습니다. "
            "실무 배포에서 반드시 피해야 할 장애 포인트는 텐서 패럴렐리즘 함정입니다. "
            "엠엘에이의 잠재 캐시는 모든 헤드가 공유하므로 티피 팔로 쪼갤 수 없고 여덟 장의 지피유에 똑같이 복제됩니다. "
            "따라서 브이엘엘엠이나 에스지랭으로 대규모 서빙을 할 때는 반드시 어텐션 구간을 데이터 병렬로 운영하는 디피 어텐션을 켜야 지피유당 캐시 복제를 막을 수 있습니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="FlashMLA는 H100 SXM5에서 공유 잠재 KV 타일 재사용을 통해 메모리 바운드 구간 최대 3000 GB/s, 연산 바운드 구간 최대 580~660 TFLOPS를 달성한다.",
                source_url="https://github.com/deepseek-ai/FlashMLA",
                source_locator="DeepSeek FlashMLA Technical Documentation & Benchmark Table (Hopper H800/H100 BF16/FP8)",
                experiment_setup="head_dim=576 (512 latent + 64 RoPE), 128 query heads, variable sequence length Paged KV benchmark",
            ),
            EvidenceSeed(
                claim_text="DeepSeek-V3 추론 배포는 MLA KV 캐시 중복 복제를 제거하기 위해 어텐션 단계에 TP 대신 Data Parallelism(DP-Attention)과 Prefill/Decode 분리를 결합한다.",
                source_url="https://arxiv.org/abs/2412.19437",
                source_locator="DeepSeek-V3 Technical Report, Section 3.4 (Inference and Deployment: Prefilling & Decoding)",
                experiment_setup="DP-Attention + Expert Parallelism + IB/NVLink P/D Disaggregated Serving architecture",
            ),
            EvidenceSeed(
                claim_text="SGLang DP-Attention은 MLA 공유 잠재 캐시의 TP 랭크 간 복제를 제거해 대규모 배치 디코딩 처리량을 대폭 향상시킨다.",
                source_url="https://arxiv.org/abs/2312.07104",
                source_locator="Zheng et al. (SGLang Runtime Architecture) & DeepSeek MLA Optimization Notes, Section 4",
                experiment_setup="8xH100 DeepSeek-V2/V3 serving throughput comparison: TP-8 vs DP-Attention-8",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="attention-gqa-mla-rope",
        level=5,
        title="원논문 비판적 검증과 1M+ 초장문 미해결 난제: MLA의 $O(S^2)$ 한계와 Native Sparse Attention(NSA)",
        body_markdown=r"""# 원논문 비판적 검증과 1M+ 초장문 난제: MLA의 $O(S^2)$ 한계와 Native Sparse Attention (NSA)

## 1. 원전 실험 비판 및 1M 컨텍스트 정량 병목 (G1)

DeepSeek-V2 원논문(Table 1)은 MLA가 GQA 및 MHA 대비 KV 캐시를 `93.3%` 줄이면서도 벤치마크 점수가 오히려 상승했다고 보고합니다. 그러나 연구자 시각에서 원논문 실험 설계를 엄밀히 뜯어보면 두 가지 숨은 비용과 `1M(1,048,576)` 토큰 너머의 근본적 한계가 드러납니다.

1. **학습 시 Activation 메모리 역설 (베이스라인 공정성 분석)**:
   MLA는 추론 KV 캐시는 극적으로 줄이지만, **사전학습(Training)과 장문 Prefill**에서는 행렬 흡수를 쓸 수 없어 $C^Q \in \mathbb{R}^{B \times S \times 1536}$와 복원된 전체 $Q, K, V \in \mathbb{R}^{B \times 128 \times S \times 192}$ 텐서를 모두 실체화해야 합니다. 즉, 역전파를 위한 중간 Activation 메모리는 GQA-8보다 오히려 **더 크며**, 강한 Selective Activation Recomputation 없이는 장문 학습 시 OOM이 먼저 발생합니다.
2. **`1M` 토큰에서의 $O(S^2)$ Prefill 장벽과 선형 Decode 읽기 한계**:
   MLA는 상수 계수를 줄였을 뿐 복잡도 차수 자체는 여전히 **Prefill $O(S^2)$, Decode $O(S)$**입니다. `Seq = 1,048,576 (1M)`, 60 레이어 모델에서 단일 요청의 어텐션 연산량과 디코드 트래픽을 계산하면:
   - **1M 단일 Prefill FLOPs**: $60 \times 2 \times 128 \times (1.048 \times 10^6)^2 \times (192 + 128) \approx \mathbf{5.40 \times 10^{18}\text{ FLOPs (5.4 ExaFLOPs)}}$ $\rightarrow$ H100 8장 클러스터(`65%` 효율 `5.14 PFLOPS`) 전체를 독점해도 첫 토큰 출력(TTFT)에 **`1,050초(17.5분)`**가 걸립니다!
   - **1M 단일 요청 Decode KV 읽기**: 압축된 MLA조차 시퀀스 1개가 `60 × 1,048,576 × 1,152 bytes = 67.5 GiB`에 달해, 매 토큰 생성마다 `67.5 GiB`를 HBM에서 스캔(`H100 1장 기준 최소 21.6 ms/tok`)해야 합니다.

이 물리적 벽 때문에 2025~2026 프론티어 아키텍처 연구는 **학습 가능한 하드웨어 정렬 블록 희소 어텐션(`NSA`, `MoBA`)** 또는 **선형 상태 공간(`Mamba-2` / `Gated DeltaNet`) + MLA 하이브리드**로 수렴하고 있습니다.

---

## 2. Native Sparse Attention (`NSA`) 수식 정식화 및 하드웨어 정렬 제약 (G2)

단순 사후 토큰 가지치기(Post-hoc KV Eviction: H2O, StreamingLLM 등)는 학습-추론 불일치와 중간 단서 영구 소실(Irreversible Recall Loss)이라는 치명적 실패 모드를 겪습니다. **NSA(Yuan et al., 2025)**는 사전학습 단계부터 End-to-End 미분 가능한 3-갈래 계층적 희소 경로를 결합합니다.

시각 $t$의 쿼리 $q_t \in \mathbb{R}^{1 \times d_k}$에 대해 과거 키-밸류 $K_{:t}, V_{:t} \in \mathbb{R}^{t \times d_k}$를 세 가지 압축·선택 표현 $(\tilde{K}_t^c, \tilde{V}_t^c)$ ($c \in \{\text{cmp}, \text{slc}, \text{win}\}$)으로 매핑하고 게이트 $g_t^c = \sigma(\text{MLP}(q_t)) \in [0, 1]^3$로 결합합니다:
$$o_t^* = \sum_{c \in \{\text{cmp}, \text{slc}, \text{win}\}} g_t^c \cdot \operatorname{Attn}\big(q_t, \tilde{K}_t^c, \tilde{V}_t^c\big)$$

1. **Coarse Compression Branch ($\text{cmp}$)**: 블록 길이 $l$, 스트라이드 $d_{\text{str}}$로 연속 블록을 학습 가능한 MLP $\varphi$로 압축해 $\tilde{K}_t^{\text{cmp}} \in \mathbb{R}^{\lfloor t / d_{\text{str}} \rfloor \times d_k}$ 생성 (전역 맥락 스캔, 복잡도 $O(t / d_{\text{str}})$).
2. **Fine-grained Block Selection Branch ($\text{slc}$)**: 압축 어텐션 점수로부터 중요도 상위 $n$개 연속 블록($l'=64$ 토큰 단위)만 선택해 $\tilde{K}_t^{\text{slc}} \in \mathbb{R}^{(n \cdot l') \times d_k}$ 구성.
   - **핵심 하드웨어 제약 (Group-Shared Block Index)**: GQA나 MLA에서 같은 KV 그룹/잠재를 공유하는 모든 쿼리 헤드 $h \in \mathcal{G}$가 **서로 다른 블록 인덱스를 고르면** HBM에서 비연속 산발 읽기(Un-coalesced Gather)가 발생해 희소화에도 불구하고 Dense FlashAttention보다 느려집니다! 따라서 반드시 그룹 내 헤드 점수를 합산해 **동일한 블록 집합 $\mathcal{I}_t$를 공유**해야 합니다:
     $$p_t^{\text{grp}} = \sum_{h \in \mathcal{G}} p_t^{(h)} \in \mathbb{R}^{\lfloor t / l' \rfloor}, \quad \mathcal{I}_t = \operatorname{TopK}\big(p_t^{\text{grp}}, n\big)$$
3. **Sliding Window Branch ($\text{win}$)**: 최근 $w$개 토큰 $\tilde{K}_t^{\text{win}} = K_{t-w:t} \in \mathbb{R}^{w \times d_k}$을 별도 분기로 분리하여, 국소 토큰의 강한 어텐션 그래디언트가 압축/선택 분기 학습을 독식하는 지름길 학습(Shortcut Collapse)을 차단합니다.

---

## 3. From-Scratch 구현 (G3): 그룹 정렬 블록 희소 어텐션(`NSA`) & 잠재 공간 유효 랭크 진단기

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def effective_spectral_rank(latent_kv: torch.Tensor) -> float:
    # latent_kv: [B, S, d_c] -> Shannon entropy effective rank (Roy & Vetterli, 2007)
    centered = latent_kv.reshape(-1, latent_kv.shape[-1]).float()
    centered = centered - centered.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(centered)
    p = (svals ** 2) / (torch.sum(svals ** 2) + 1e-12)
    entropy = -torch.sum(p * torch.log(p + 1e-12))
    return float(torch.exp(entropy).item())

class HardwareAlignedNSABlock(nn.Module):
    def __init__(self, d_model: int = 128, n_q_heads: int = 8, n_kv_groups: int = 2, block_size: int = 16, top_n: int = 2, window: int = 16):
        super().__init__()
        self.n_q, self.n_kv, self.d_h = n_q_heads, n_kv_groups, d_model // n_q_heads
        self.heads_per_group = n_q_heads // n_kv_groups
        self.block_size, self.top_n, self.window = block_size, top_n, window
        self.q_proj = nn.Linear(d_model, n_q_heads * self.d_h, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_groups * self.d_h, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_groups * self.d_h, bias=False)
        self.compress_k = nn.Linear(block_size * self.d_h, self.d_h, bias=False)
        self.compress_v = nn.Linear(block_size * self.d_h, self.d_h, bias=False)
        self.gate_mlp = nn.Linear(self.d_h, 3)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward_step(self, q_tok: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor) -> torch.Tensor:
        # q_tok: [B, 1, D], k_cache / v_cache: [B, G_kv, S, d_h] where S is divisible by block_size
        b, g_kv, s, d_h = k_cache.shape
        n_blocks = s // self.block_size
        q = self.q_proj(q_tok).view(b, g_kv, self.heads_per_group, 1, d_h)
        gates = torch.sigmoid(self.gate_mlp(q))  # [B, G_kv, H_g, 1, 3]
        # 1) Coarse Compression Branch: [B, G_kv, n_blocks, d_h]
        k_blk = k_cache.view(b, g_kv, n_blocks, self.block_size * d_h)
        v_blk = v_cache.view(b, g_kv, n_blocks, self.block_size * d_h)
        k_cmp, v_cmp = self.compress_k(k_blk), self.compress_v(v_blk)
        cmp_logits = torch.einsum("bghqd,bgnd->bghqn", q, k_cmp) / math.sqrt(d_h)
        cmp_probs = F.softmax(cmp_logits, dim=-1)
        out_cmp = torch.einsum("bghqn,bgnd->bghqd", cmp_probs, v_cmp)
        # 2) Hardware-Aligned Group Top-K Block Selection (shared indices across heads in each KV group!)
        group_importance = cmp_probs.squeeze(-2).sum(dim=2)  # [B, G_kv, n_blocks]
        top_idx = torch.topk(group_importance, k=min(self.top_n, n_blocks), dim=-1).indices
        k_blocks_4d = k_cache.view(b, g_kv, n_blocks, self.block_size, d_h)
        v_blocks_4d = v_cache.view(b, g_kv, n_blocks, self.block_size, d_h)
        gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.block_size, d_h)
        k_slc = torch.gather(k_blocks_4d, 2, gather_idx).flatten(2, 3)
        v_slc = torch.gather(v_blocks_4d, 2, gather_idx).flatten(2, 3)
        slc_probs = F.softmax(torch.einsum("bghqd,bgsd->bghqs", q, k_slc) / math.sqrt(d_h), dim=-1)
        out_slc = torch.einsum("bghqs,bgsd->bghqd", slc_probs, v_slc)
        # 3) Local Sliding Window Branch
        k_win, v_win = k_cache[:, :, -self.window :, :], v_cache[:, :, -self.window :, :]
        win_probs = F.softmax(torch.einsum("bghqd,bgwd->bghqw", q, k_win) / math.sqrt(d_h), dim=-1)
        out_win = torch.einsum("bghqw,bgwd->bghqd", win_probs, v_win)
        combined = gates[..., 0:1] * out_cmp + gates[..., 1:2] * out_slc + gates[..., 2:3] * out_win
        return self.o_proj(combined.reshape(b, 1, self.n_q * d_h))

if __name__ == "__main__":
    nsa = HardwareAlignedNSABlock().eval()
    out = nsa.forward_step(torch.randn(2, 1, 128), torch.randn(2, 2, 64, 16), torch.randn(2, 2, 64, 16))
    erank = effective_spectral_rank(torch.randn(2, 64, 32))
    assert out.shape == (2, 1, 128) and erank > 10.0
```

### 프로덕션 오픈소스 매핑 (Production Mapping)
- **`Triton` / `FlashMLA` Sparse Kernel**: `FlashMLA` 최신 릴리스와 `native-sparse-attention-triton` 커널은 `64`-토큰 연속 페이지 블록 인덱스를 받아 Tensor Core `WGMMA` 타일 단위로 선택 블록만 Coalesced HBM 로드합니다(DeepSeek-V3.2 Sparse MLA 계보와 직결).
- **`Transformers` 하이브리드 백본**: `Jamba`, `Qwen3Next`(`Gated DeltaNet + GQA` 3:1 혼합) 등에서는 4개 레이어 중 3개를 $O(S)$ 선형 순환 레이어로 두고 1개만 Full/MLA 레이어로 배치해 `1M` 컨텍스트에서 정확한 In-Context Recall과 선형 메모리를 절충합니다.

---

## 4. 1M+ 초장문 아키텍처 연구 비교표 및 안티패턴 (G4)

| 아키텍처 패러다임 | 1M Prefill 복잡도 | 1M Decode 스텝당 HBM 읽기 | 임의 위치 정밀 복사 (NIAH) | 핵심 미해결 한계 (Research Gap) |
|---|---|---|---|---|
| **Dense MLA** (DeepSeek-V3) | $O(S^2)$ (`~5.4 EFLOPs`) | $O(S)$ (`67.5 GiB/step`) | **최상 (무손실 전역 참조)** | `256K+` 이상에서 TTFT 및 Decode 비용 급증 |
| **Post-hoc KV Eviction** (H2O 등) | $O(S^2)$ (절감 불가) | $O(B_{\text{budget}})$ | **취약 (초기 삭제 정보 복구 불가)** | 멀티턴 질문 전환 시 이미 버린 단서 환각 |
| **Native Sparse (`NSA` / `MoBA`)** | $O(S \cdot (S/d + n l'))$ (`~9~11배` 가속) | $O(S/d + n l' + w)$ (`~11배` 감소) | **우수 (사전학습 적응 시)** | Top-K 이산 선택 경계의 Straight-Through 추정 분산 |
| **Hybrid SSM + Attention (`3:1`)** | $O(S)$ 75% + $O(S^2)$ 25% | 고정 상태 + 25% KV 캐시 | **우수** (Full 레이어가 보완) | 순수 선형 레이어 단독의 다중 키 충돌 용량 한계 |

## When NOT to Use (안티패턴)

1. **텐서 코어 타일 크기(`64` 토큰)를 무시하고 개별 토큰 단위(`1-token granularity`) 비정형 희소 어텐션을 구현하는 안티패턴**: 이론적 FLOPs는 `90%` 줄어도 GPU HBM 캐시 라인(`128 bytes`)과 SRAM 타일 로드가 전부 파편화되어 실제 실행 시간은 Dense `FlashAttention-2/3`보다 **오히려 2~4배 느려집니다**.
2. **멀티턴 에이전트/문서 QA 시스템에 비가역적 Post-hoc KV Eviction(토큰 영구 삭제)을 적용하는 안티패턴**: 첫 번째 질문에서 중요도가 낮아 삭제된 표의 행을 두 번째 턴에서 사용자가 물어보는 순간 복구 불가능한 Silent Hallucination이 발생합니다.
3. **사전학습 없이 추론 시점에만 임의로 블록 희소 마스킹을 켜고 정확도가 유지되길 기대하는 안티패턴**: Dense 어텐션으로 학습된 모델은 어텐션 싱크와 분산된 주의 패턴에 의존하므로, 사전학습/Mid-training 단계의 Native Sparse 적응이 없으면 긴 추론(Reasoning CoT) 정확도가 크게 훼손됩니다.
""",
        spoken_script_ko=(
            "레벨 파이브 연구 비판과 초장문 확장입니다. 엠엘에이가 케이브이 캐시를 구십퍼센트 이상 압축했음에도 백만 토큰 이상의 초장문에서는 여전히 두 가지 물리적 벽에 부딪힙니다. "
            "첫째, 프리필 연산 복잡도가 여전히 시퀀스 길이의 제곱에 비례해 백만 토큰 입력 한 건의 첫 토큰 지연시간이 수백 초로 치솟습니다. "
            "둘째, 디코드 단계에서도 매 토큰을 생성할 때마다 육십칠 기가바이트가 넘는 잠재 캐시 전체를 에이치비엠에서 읽어야 합니다. "
            "이를 돌파하기 위해 등장한 네이티브 스파스 어텐션, 엔에스에이는 사전학습 단계부터 블록 압축 경로, 중요 블록 탑케이 선택 경로, 최근 슬라이딩 윈도우 경로의 세 갈래를 함께 학습합니다. "
            "여기서 가장 중요한 시스템 설계 원리는 같은 케이브이 그룹을 공유하는 쿼리 헤드들이 반드시 동일한 육십사 토큰 블록 인덱스를 선택하도록 강제하는 것입니다. "
            "만약 헤드마다 제각각 흩어진 토큰을 고르면 에이치비엠 메모리 접근이 파편화되어 연산량을 줄이고도 실제 지피유 속도는 오히려 느려지는 함정에 빠지기 때문입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="NSA는 압축·선택·슬라이딩 3분기 구조와 GQA 그룹 공유 블록 선택을 통해 64K 컨텍스트에서 FlashAttention-2 대비 디코딩 11.6배, 순전파 9.0배 가속과 동등 이상의 정확도를 달성한다.",
                source_url="https://arxiv.org/abs/2502.11089",
                source_locator="Yuan et al. (2025, Native Sparse Attention), Section 3.2-3.4, Eq. (5)-(12) & Table 2, Figure 4",
                experiment_setup="27B MoE backbone pretrained with NSA vs Full Attention on 64K long-context & reasoning benchmarks",
            ),
            EvidenceSeed(
                claim_text="MoBA는 별도 보조 손실 없이 쿼리-블록 친화도 라우팅으로 Full Attention에서 Sparse Block Attention으로의 매끄러운 전환과 1M~10M 컨텍스트 확장을 달성한다.",
                source_url="https://arxiv.org/abs/2502.13189",
                source_locator="Lu et al. (Moonshot AI, 2025, MoBA), Section 3 & Section 4.2 Scaling to 1M/10M",
                experiment_setup="1M context prefill speedup (up to 6.5x-16x) and trailing Needle-in-a-Haystack evaluation",
            ),
            EvidenceSeed(
                claim_text="Mamba-2 SSD(Structured State Space Duality)는 선형 상태 공간 모델과 구조화 세미세퍼러블 어텐션의 수학적 동치성을 보이나, 정밀 In-Context 복사를 위해 소수의 Full/MLA 레이어 혼합이 유리하다.",
                source_url="https://arxiv.org/abs/2405.21060",
                source_locator="Dao & Gu (ICML 2024, Transformers are SSMs: Mamba-2), Section 3-4 & Hybrid Ablations Table 3",
                experiment_setup="SSD Tensor Core chunked algorithm and hybrid SSD + Attention multi-query associative recall",
            ),
        ],
    ),
    # =========================================================================
    # TOPIC 2: alignment-dpo-grpo-rlvr (Lv.2 ~ Lv.4)
    # =========================================================================
    StudyDocSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=2,
        title="SFT에서 PPO·DPO를 거쳐 Critic 없는 추론 강화학습(GRPO & RLVR)으로의 진화 구조",
        body_markdown=r"""# SFT에서 PPO·DPO를 거쳐 추론 강화학습(GRPO & RLVR)으로의 진화 구조

## 1. 정량적 동기 (G1): 왜 PPO의 4-모델 메모리 장벽이 DPO와 GRPO를 탄생시켰는가?

사전학습을 마친 베이스 모델에 지시 따르기(SFT)만 적용하면 그럴듯한 말투는 배우지만, 미묘한 인간 선호도 정렬이나 스스로 틀린 추론 경로를 되돌아보는(Backtracking) 깊은 사고 사슬은 얻지 못합니다. 이를 위해 고전 RLHF는 **PPO(Proximal Policy Optimization)**를 도입했지만, 70B 모델을 기준으로 **4개의 거대 모델을 동시에 GPU VRAM에 올려야 하는 엄청난 시스템 비용**이 발생했습니다.

- **학습 대상 모델 2개 (`BF16 가중치 2B + 그래디언트 2B + FP32 AdamW 상태 12B = 파라미터당 16 bytes`)**:
  - Actor 정책 모델($\pi_\theta$): `70B × 16 bytes = 1,120 GB`
  - Critic 가치 모델($V_\phi$, 토큰별 기대 보상 추정): `70B × 16 bytes = 1,120 GB`
- **추론 전용 동결 모델 2개 (`BF16 가중치 2 bytes/param`)**:
  - Reference 기준 모델($\pi_{\text{ref}}$, KL 이탈 방지): `70B × 2 bytes = 140 GB`
  - Reward 보상 모델($R_\psi$, 점수 부여): `70B × 2 bytes = 140 GB`
- **합계 기본 메모리**: Activation과 KV 캐시를 제외하고도 **`2,520 GB` VRAM** (80GB H100 최소 32~64장 필요)!

이 병목을 깨기 위해 두 갈래의 혁신이 일어났습니다.
1. **DPO (Direct Preference Optimization)**: 보상 모델을 따로 학습하거나 온라인 생성(Rollout)을 하지 않고, 정적 선호 쌍 $(x, y_w, y_l)$ 위에서 정책 확률 비율만으로 직접 최적화해 메모리를 **2개 모델(`1,260 GB`, `50%` 절감)**로 줄였습니다.
2. **GRPO + RLVR (Group Relative Policy Optimization + Verifiable Rewards)**: 수학·코딩·논리 추론에서는 온라인 탐색이 필수입니다. DeepSeekMath와 DeepSeek-R1은 한 질문에 $G$개(예: `16개`) 답변을 샘플링해 **그룹 평균 점수를 Baseline으로 사용함으로써 거대한 Critic 모델을 통째로 제거**했고, 신경망 보상 모델 대신 **정답 수식 파서·코드 테스트 실행기(RLVR)**로 채점해 신경망 모델을 **2개(`Actor + Ref`)로 줄이면서 보상 해킹(Reward Hacking)까지 원천 차단**했습니다.

---

## 2. PPO vs DPO vs GRPO+RLVR 파이프라인 비교 다이어그램

```mermaid
flowchart TD
    subgraph PPO["1. 고전 PPO (4개 모델 상주: 2,520 GB @ 70B)"]
        P_ACT["Actor 생성"] --> P_RM["신경망 RM 채점 + Ref KL"]
        P_ACT --> P_CRIT["70B Critic 토큰별 가치 V(s) 추정"]
        P_RM --> P_GAE["GAE 어드밴티지 -> Actor & Critic 동시 업데이트"]
        P_CRIT --> P_GAE
    end

    subgraph DPO["2. Offline DPO (2개 모델, 생성 루프 0회)"]
        D_DATA["고정 선호 데이터셋 (x, 선호 y_w, 비선호 y_l)"] --> D_LOSS["Actor와 Ref의 로그 확률 비율 마진 직접 최대화"]
    end

    subgraph GRPO["3. GRPO + RLVR (Critic 제거 + 결정론적 검증기)"]
        G_Q["추론 문제 q"] --> G_ROLL["Actor가 그룹 G개(예: 16개) 사고 사슬 샘플링"]
        G_ROLL --> G_VER["규칙/실행 검증기(RLVR): 수학 정답·단위 테스트 0/1 채점"]
        G_VER --> G_ADV["그룹 내 상대 어드밴티지 계산 (Critic 불필요!) -> Actor 업데이트"]
    end
```

---

## 3. 핵심 오개념 교정 FAQ

- **Q1. "DPO 손실 함수를 최소화하면 항상 선호 응답($y_w$)의 생성 확률은 올라가고 비선호 응답($y_l$)의 확률은 내려간다?"**
  - **교정**: **거짓입니다.** DPO 목적함수는 오직 두 응답의 암묵적 보상 **차이(Margin)**만 키우도록 설계되어 있습니다. 학습이 진행되면서 선호 응답 $y_w$와 비선호 응답 $y_l$의 절대 로그 확률이 **둘 다 동시에 하락**하고($y_l$이 더 크게 하락), 데이터셋에 없던 엉뚱한 제3의 토큰(Out-of-distribution gibberish)으로 확률 질량이 새어나가는 **Likelihood Displacement(우도 전이)** 현상이 빈번하게 발생합니다.
- **Q2. "수학·코딩 추론 RL에서는 최종 정답만 보는 것보다 신경망 PRM(Process Reward Model)으로 매 줄마다 점수를 주는 것이 무조건 더 좋다?"**
  - **교정**: 이론적으로는 밀집 보상이 유리해 보이지만, DeepSeek-R1 대규모 실험에서 신경망 PRM은 심각한 **보상 해킹(모델이 실제 문제를 푸는 대신 PRM이 좋아하는 감탄사나 단계 표기만 무한 반복)**과 PRM 재학습 파이프라인 복잡도를 유발했습니다. 결과 검증이 명확한 도메인에서는 단순하고 속일 수 없는 **규칙 기반 RLVR**이 스스로 재검토(`"잠깐, 다시 계산해 보자"`)와 백트래킹을 창발시키는 데 훨씬 강력했습니다.
- **Q3. "SFT에서는 프롬프트(User 질문) 토큰까지 전부 Cross-Entropy 손실에 넣어야 문맥을 잘 배운다?"**
  - **교정**: 보통 지시 학습 SFT에서는 User/System 프롬프트 토큰 레이블을 `-100`으로 마스킹(**Assistant Loss Masking**)해 Assistant 응답 토큰에 대해서만 그래디언트를 흘립니다. 그렇지 않으면 모델 용량이 짧은 지시문 문구를 암기하는 데 낭비됩니다.
""",
        spoken_script_ko=(
            "사후학습과 추론 강화학습 레벨 투 구조 해설입니다. 왜 초기 알엘에이치에프의 표준이었던 피피오에서 디피오를 거쳐 지알피오와 알엘브이알로 패러다임이 이동했을까요? "
            "칠십 빌리언 모델을 피피오로 학습하려면 액터와 크리틱 두 개의 학습 모델에 레퍼런스와 리워드 모델까지 총 네 개의 거대 모델을 지피유 메모리에 올려야 해서 기본 메모리만 이천오백 기가바이트가 넘습니다. "
            "디피오는 보상 함수를 정책과 기준 모델의 로그 확률 비율로 치환해 온라인 생성 없이 두 개의 모델만으로 선호도 정렬을 끝내 큰 인기를 얻었습니다. "
            "하지만 디피오는 정적 데이터만 보므로 모델이 스스로 새로운 추론 경로를 탐색하지 못하고 선호 응답의 확률마저 함께 떨어지는 우도 전이 한계를 겪습니다. "
            "그래서 등장한 지알피오는 질문 하나에 열여섯 개 같은 그룹 응답을 직접 생성한 뒤 그룹 평균 점수를 기준선으로 삼아 무거운 크리틱 모델을 완전히 없앴습니다. "
            "여기에 신경망 보상 모델 대신 수학 정답 파서나 코드 테스트 실행기 같은 결정론적 검증기를 결합한 알엘브이알을 쓰면, 보상 해킹 없이 모델 스스로 긴 사고 사슬과 자기 교정을 창발시키게 됩니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="DPO는 KL 제약 보상 최대화 문제의 닫힌 해 역변환을 통해 별도 보상 모델 학습과 RL 샘플링 루프 없이 이진 교차 엔트로피 형태로 선호도를 정렬한다.",
                source_url="https://arxiv.org/abs/2305.18290",
                source_locator="Rafailov et al. (NeurIPS 2023, DPO), Section 4, Eq. (3)-(7)",
                experiment_setup="Bradley-Terry 선호 모델과 KL-constrained RL 목적함수 간 수학적 동치 유도",
            ),
            EvidenceSeed(
                claim_text="DeepSeek-R1-Zero는 신경망 PRM 없이 순수 규칙 기반 검증 보상(정확도+포맷)과 GRPO만으로 자기 검증, 반성(Reflection), 긴 CoT 행동을 자발적으로 창발시켰다.",
                source_url="https://arxiv.org/abs/2501.12948",
                source_locator="DeepSeek-R1 Technical Report, Section 2.2 (DeepSeek-R1-Zero) & Section 4.2 (Unsuccessful Attempts: PRM/MCTS)",
                experiment_setup="AIME 2024 Pass@1 15.6% -> 71.0% 상승 과정 및 CoT 평균 응답 길이 진화 곡선",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=3,
        title="DPO 닫힌 해 유도, GRPO/DAPO 목적함수 및 RLVR 핵심 구현",
        body_markdown=r"""# 선호도 정렬에서 추론 RL까지 — Lv.3 수식·구현 (DPO & GRPO/DAPO)

## 1. 정량적 병목 동기 (`Quantitative Why`)
70B 파라미터 LLM을 표준 PPO로 학습할 때 BF16 가중치(2B) + AdamW FP32 상태(12B) + 그래디언트(2B)를 합산하면 Actor만 **1,120 GB**, 별도 Critic 모델도 **1,120 GB**, Reference·Reward 추론용 BF16 각 **140 GB**로 총 **2,520 GB(H100 80GB 32장 이상)**가 모델 상태만으로 고정 점유됩니다.
- **GRPO**는 Critic(1,120 GB)을 완전히 제거해 메모리 풋프린트를 **약 44% 절감**하고, 그룹 크기 $G = 16$의 On-policy 롤아웃 내 상대 보상으로 분산 감소 Baseline을 계산합니다.
- 반면 초기 GRPO의 시퀀스별 길이 정규화($1/|o_i|$)는 오답($\hat{A}_i < 0$)이 길수록 페널티가 희석되는 **Length Bias**를 유발해 불필요한 장문 반복을 키우는 병목이 실측되었으며, **DAPO / Dr.GRPO**가 토큰 단위 손실 합산과 비대칭 Clip-Higher($\epsilon_{\text{high}} = 0.28 > \epsilon_{\text{low}} = 0.20$)로 이를 교정합니다.

---

## 2. 정밀 수식 및 텐서 Shape (`Exact Mechanics`)

### 2.1 DPO 암묵적 보상 닫힌 해
KL 제약 보상 최대화의 최적 정책 $\pi^*(y|x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y|x)\exp\left(\frac{1}{\beta}r(x,y)\right)$를 보상에 대해 역변환하면 $r(x,y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$가 되며, Bradley-Terry 모델에서 분배함수 $Z(x)$가 상쇄됩니다:
$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$
- 입력 텐서 shape: 로그 확률 합 $\log \pi_\theta(y_w|x) \in \mathbb{R}^{B}$, $\log \pi_\theta(y_l|x) \in \mathbb{R}^{B}$.
- **Failure Mode (Likelihood Displacement)**: 마진 $\Delta = \log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}$만 커지면 손실이 줄어들기 때문에, 두 응답이 유사한 접두사를 공유할 때 $\pi_\theta(y_w)$와 $\pi_\theta(y_l)$의 절대 확률이 **동시에 감소**하며 엉뚱한 OOD 토큰으로 확률 질량이 누출됩니다.

### 2.2 GRPO & DAPO 토큰 단위 목적함수
질문 $q$당 $G$개의 응답 $\{o_i\}_{i=1}^G$를 샘플링하고 검증기 보상 $r \in \mathbb{R}^{B \times G}$를 얻습니다.
$$\hat{A}_{i} = \frac{r_i - \mathrm{mean}(\{r_1,\dots,r_G\})}{\mathrm{std}(\{r_1,\dots,r_G\}) + \varepsilon} \quad (\text{Dr.GRPO는 } \mathrm{std}\text{ 나눗셈을 제거해 난이도 편향 완화})$$
토큰 단위 중요도 비율 $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\text{old}}(o_{i,t} \mid q, o_{i,<t})} \in \mathbb{R}^{B \cdot G \times T}$에 대해 DAPO 스타일 손실은 다음과 같습니다:
$$\mathcal{L}_{\text{DAPO}}(\theta) = -\frac{1}{\sum_{i=1}^{G} |o_i|} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \min\left(\rho_{i,t}\hat{A}_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_i\right) + \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$
- 텐서 shape: `logp_new`, `logp_old`, `logp_ref`, `mask` $\in \mathbb{R}^{B \cdot G \times T}$, `rewards` $\in \mathbb{R}^{B \times G}$, `advantages` $\in \mathbb{R}^{B \cdot G \times 1}$.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch
import torch.nn.functional as F


def dpo_loss(
    policy_chosen_logps: torch.Tensor,   # [B]
    policy_rejected_logps: torch.Tensor, # [B]
    ref_chosen_logps: torch.Tensor,      # [B]
    ref_rejected_logps: torch.Tensor,    # [B]
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    chosen_ratios = policy_chosen_logps - ref_chosen_logps
    rejected_ratios = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_ratios - rejected_ratios)
    loss = -F.logsigmoid(logits).mean()
    with torch.no_grad():
        metrics = {
            "reward_margin": (beta * (chosen_ratios - rejected_ratios)).mean().item(),
            "chosen_logp_shift": chosen_ratios.mean().item(),
            "rejected_logp_shift": rejected_ratios.mean().item(),
        }
    return loss, metrics


def grpo_dapo_loss(
    logp_new: torch.Tensor,        # [B*G, T]
    logp_old: torch.Tensor,        # [B*G, T]
    logp_ref: torch.Tensor,        # [B*G, T]
    response_mask: torch.Tensor,   # [B*G, T] (1 for assistant tokens, 0 for prompt/pad)
    rewards: torch.Tensor,         # [B, G]
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    beta_kl: float = 0.01,
    remove_std_norm: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    bsz, g_size = rewards.shape
    mean_r = rewards.mean(dim=1, keepdim=True)
    if remove_std_norm:
        adv = rewards - mean_r
    else:
        std_r = rewards.std(dim=1, keepdim=True).clamp_min(1e-6)
        adv = (rewards - mean_r) / std_r

    # Dynamic sampling filter: zero-variance groups (all pass or all fail) yield 0 gradient
    active_groups = (rewards.std(dim=1) > 1e-6).float()
    adv_flat = adv.reshape(bsz * g_size, 1)

    log_ratio = (logp_new - logp_old).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    unclipped = ratio * adv_flat
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_flat
    pg_obj = torch.minimum(unclipped, clipped)

    # Schulman unbiased KL estimator: exp(ref - new) - (ref - new) - 1 >= 0
    kl_diff = (logp_ref - logp_new).clamp(-10.0, 10.0)
    kl_per_token = torch.exp(kl_diff) - kl_diff - 1.0

    # Token-level normalization (fixes GRPO length bias on long wrong traces)
    total_tokens = response_mask.sum().clamp_min(1.0)
    loss = (-(pg_obj - beta_kl * kl_per_token) * response_mask).sum() / total_tokens
    with torch.no_grad():
        clip_frac = (((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)) * response_mask).sum() / total_tokens
        metrics = {
            "active_group_ratio": active_groups.mean().item(),
            "mean_kl": (kl_per_token * response_mask).sum().item() / total_tokens.item(),
            "clip_fraction": clip_frac.item(),
        }
    return loss, metrics
```

- **Production Mapping**:
  - `TRL` (`trl.DPOTrainer`, `trl.GRPOTrainer`): `loss_type="dr_grpo"` 또는 `scale_rewards=False`, `epsilon_high=0.28`, `beta=0.0`~`0.04` 파라미터로 위 DAPO/Dr.GRPO 보정을 직접 활성화합니다.
  - `vLLM` + `verl` / `OpenRLHF`: 롤아웃 생성은 `vLLM` 엔진이 FP8/BF16으로 고속 처리하고, 정책 업데이트는 FSDP/Megatron 워커가 수행한 뒤 가중치를 브로드캐스트합니다.

---

## 4. 기법 비교표 & When NOT to Use (안티패턴)

| 기법 | GPU 모델 수 | On-policy 탐색 | 보상 원천 | 주요 장점 | 핵심 한계 |
|---|---|---|---|---|---|
| **PPO (RLHF)** | 4 (Actor, Critic, Ref, RM) | 가능 | 신경망 RM | 범용 개방형 대화 정렬 | 메모리 2배+, Critic 학습 불안정, Reward Hacking |
| **Offline DPO** | 2 (Actor, Ref) | 불가 (정적 데이터) | 암묵적 보상 | 구현 단순, 저비용 빠른 수렴 | 분포 이탈, Likelihood Displacement |
| **GRPO / DAPO (RLVR)** | 2 (Actor, Ref; Critic 제거) | 가능 (그룹 $G$ 롤아웃) | 결정론적 검증기 | 메모리 44% 절감, 긴 CoT 창발 | 검증 불가능한 창의·문체 태스크에 직접 적용 불가 |

### When NOT to Use (안티패턴)
1. **정답 검증기가 없는 주관적 글쓰기·대화 스타일 태스크에 순수 RLVR 적용**: 단위 테스트나 수식 동치 검증이 불가능한 영역에 조잡한 키워드 규칙 보상을 걸면 모델이 규칙만 악용하는 보상 해킹(문장 붕괴)이 즉시 발생합니다.
2. **기초 모델(Base)이 해당 도메인 문제를 16번 중 단 1번도 못 푸는 상태에서 GRPO 착수**: 그룹 내 모든 보상이 0이면 어드밴티지 $\hat{A}_i \equiv 0$으로 그래디언트가 완전히 사라집니다(`active_group_ratio = 0`). 먼저 소량의 고품질 SFT/Cold-start로 정답률 5~15% 이상의 발판을 만든 뒤 RLVR을 진입해야 합니다.
""",
        spoken_script_ko=(
            "선호도 정렬에서 추론 강화학습까지 레벨 쓰리 핵심 수식과 구현 정리입니다. "
            "칠십 빌리언 모델에서 피피오는 액터와 크리틱을 모두 학습해야 해 모델 상태만으로 이천오백 기가바이트가 넘지만, "
            "지알피오는 질문당 그룹 샘플들의 상대 점수를 기준선으로 써서 크리틱을 없애고 메모리를 사십사 퍼센트 가까이 줄입니다. "
            "한편 디피오는 보상 함수를 로그 확률 비율로 치환해 간편하지만, 선호 응답과 비선호 응답의 마진만 키우다 보니 둘 다 확률이 떨어지는 우도 전이 문제가 생깁니다. "
            "최신 다포와 닥터 지알피오는 여기에 두 가지 핵심 보정을 더했습니다. 첫째, 시퀀스 길이로 나누지 않고 전체 토큰 단위로 손실을 정규화해 틀린 답이 길어질수록 페널티가 약해지는 길이 편향을 없앴습니다. "
            "둘째, 상한 클리핑을 영 점 이팔로 넓혀 저확률 탐색 토큰이 살아남아 자기 교정 추론을 발견하도록 돕습니다. "
            "단, 그룹 내 모든 응답이 전부 틀리면 어드밴티지가 영이 되어 학습이 멈추므로 기초 정확도가 확보된 상태에서 진입해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="DAPO는 Clip-Higher, Dynamic Sampling, Token-Level Policy Gradient Loss로 표준 GRPO의 엔트로피 붕괴와 길이 편향을 해결하여 AIME 2024 성능을 크게 끌어올렸다.",
                source_url="https://arxiv.org/abs/2503.14476",
                source_locator="Yu et al. (2025, DAPO), Section 3.1-3.4, Eq. (8)-(10)",
                experiment_setup="Qwen2.5-32B 기반 AIME 2024 50% 달성 및 엔트로피·응답 길이 안정화 비교",
            ),
            EvidenceSeed(
                claim_text="Dr.GRPO는 기존 GRPO의 응답 길이 정규화와 그룹 표준편차 나눗셈이 오답 길이 증가 및 문제 난이도 편향을 야기함을 증명하고 편향 없는 손실 함수를 제시했다.",
                source_url="https://arxiv.org/abs/2503.20783",
                source_locator="Liu et al. (2025, Understanding R1-Zero-Like Training / Dr.GRPO), Section 3.1, Eq. (4)",
                experiment_setup="Qwen2.5-Math-7B RLVR 학습에서 오답 시퀀스 길이 변화 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=4,
        title="Thinking Budget 제어, Agentic RL 및 대규모 추론 학습 장애 진단",
        body_markdown=r"""# 선호도 정렬에서 추론 RL까지 — Lv.4 병목·실패 진단 & Agentic RL

## 1. 정량적 병목 동기 (`Quantitative Why`)
추론 모델의 Test-Time Compute 확장 시, 단순 산술 질문("2+3은?")에 `<think>` 토큰을 **4,000 토큰**씩 소모하는 **Overthinking(과잉 사고)**이 발생하면 초당 50 토큰 생성 기준 응답 지연이 **80초**, 토큰 비용이 **80배** 폭증합니다. 반대로 RLVR 대규모 학습에서는 **롤아웃 생성 단계가 전체 스텝 시간의 75~85%**를 차지하는 심각한 Long-tail straggler 병목(배치 내 1개 시퀀스가 32K 토큰까지 생성할 때 나머지 GPU가 유휴 대기)이 발생합니다.

---

## 2. 정밀 수식 및 시스템 상태 모델 (`Exact Mechanics`)
Test-Time Compute와 Thinking Budget $B_{\max}$ 제약 하의 효용 최대화 목적함수는 길이 페널티 $\lambda_{\text{len}}$과 정확도 검증 보상 $R_{\text{acc}} \in \{0, 1\}$의 결합으로 정식화됩니다:
$$R_{\text{budget}}(q, o) = R_{\text{acc}}(q, o) - \lambda_{\text{len}} \cdot \max\left(0,\; \frac{|o| - B_{\text{soft}}}{B_{\max} - B_{\text{soft}}}\right) \cdot \mathbb{I}[R_{\text{acc}} = 1]$$
- 오답($R_{\text{acc}} = 0$)이 아닌 **정답 내에서만** 불필요한 초과 길이에 부드러운 페널티를 주어야 모델이 어려운 문제의 탐색을 조기 포기하는 **Underthinking**을 막을 수 있습니다.
- **Agentic RL (멀티턴 도구 롤아웃)**의 상태 전이: 모델 출력 토큰 $o_t$는 `assistant` 마스크 $m_t = 1$로 정책 그래디언트를 계산하지만, 샌드박스 코드 실행 결과나 검색 API 반환 토큰 $e_t$는 환경 관측이므로 반드시 **`m_t = 0`으로 Loss Masking**해야 합니다(텐서 shape: `obs_mask` $\in \{0,1\}^{B \cdot G \times T}$).

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
from dataclasses import dataclass


@dataclass
class RolloutTrace:
    tokens_len: int
    correct: bool
    tool_calls: int
    entropy_mean: float


def compute_budget_aware_rewards(
    traces: list[RolloutTrace],
    soft_budget: int = 2048,
    max_budget: int = 8192,
    len_penalty_weight: float = 0.25,
    max_tool_calls: int = 6,
) -> list[float]:
    rewards: list[float] = []
    denom = max(1, max_budget - soft_budget)
    for tr in traces:
        base = 1.0 if tr.correct else 0.0
        tool_pen = 0.1 * max(0, tr.tool_calls - max_tool_calls)
        if tr.correct and tr.tokens_len > soft_budget:
            over_ratio = min(1.0, (tr.tokens_len - soft_budget) / denom)
            r = max(0.2, base - len_penalty_weight * over_ratio - tool_pen)
        elif not tr.correct and tr.tokens_len >= max_budget:
            # Penalize runaway truncation loops
            r = -0.2 - tool_pen
        else:
            r = base - tool_pen
        rewards.append(round(r, 4))
    return rewards


def diagnose_rlvr_step(traces: list[RolloutTrace], kl_mean: float, clip_frac: float) -> dict[str, object]:
    n = max(1, len(traces))
    pass_rate = sum(1 for t in traces if t.correct) / n
    avg_len = sum(t.tokens_len for t in traces) / n
    max_len = max((t.tokens_len for t in traces), default=0)
    avg_ent = sum(t.entropy_mean for t in traces) / n
    straggler_ratio = max_len / max(1.0, avg_len)

    alerts: list[str] = []
    if avg_ent < 0.08:
        alerts.append("ENTROPY_COLLAPSE: Increase eps_high or add temperature/exploration diversity.")
    if kl_mean > 0.15 or clip_frac > 0.25:
        alerts.append("POLICY_INSTABILITY: Reduce LR or tighten off-policy staleness.")
    if straggler_ratio > 3.5:
        alerts.append("LONG_TAIL_STRAGGLER: Enable asynchronous rollout or partial trajectory caching.")
    if pass_rate == 0.0 or pass_rate == 1.0:
        alerts.append("ZERO_ADVANTAGE_GROUP: Drop prompt via DAPO dynamic sampling.")
    return {
        "pass_rate": round(pass_rate, 3),
        "avg_tokens": round(avg_len, 1),
        "straggler_ratio": round(straggler_ratio, 2),
        "alerts": alerts,
    }
```

- **Production Mapping**:
  - `verl` / `TRL` (`GRPOTrainer` + `vLLM` async server): 비동기 롤아웃 풀과 멀티턴 환경 관측 마스킹(`environment_mask = 0`)으로 Long-tail GPU 유휴를 제거합니다.
  - `vLLM` / `SGLang` 추론 제어: `max_thinking_tokens` 도달 시 `</think>` 강제 주입(Budget Forcing)으로 지연 SLA를 보장합니다.

---

## 4. 추론 RL 전략 비교 & When NOT to Use (안티패턴)

| 전략 | GPU 효율 | 과잉 사고 제어 | 도구·검색 확장성 | 핵심 위험 요소 |
|---|---|---|---|---|
| **동기식 순수 RLVR** | 낮음 (Straggler 대기) | 약함 | 불가 (단일 턴) | 엔트로피 붕괴, 무한 반복 |
| **예산 인지 비동기 RLVR** | 높음 (롤아웃 파이프라이닝) | 우수 (Soft-Budget 페널티) | 우수 | 정책 지연(Off-policy staleness) 관리 필요 |
| **Agentic RL (Search/Code)** | 중간 (샌드박스 I/O 병목) | 중간 | 최상 (실제 환경 상호작용) | 외부 환경 토큰 Loss Masking 누락 시 환각 도구 출력 학습 |

### When NOT to Use (안티패턴)
1. **멀티턴 Agentic RL에서 도구 반환 출력(검색 결과·에러 로그)에 Loss Masking을 빼먹는 경우**: 모델이 도구 호출을 배우는 대신 *외부 API 응답 JSON을 스스로 꾸며내는(Tool Output Hallucination)* 치명적 버그가 발생합니다.
2. **비검증 사내 업무 프롬프트 튜닝 단계부터 대규모 RL 인프라 구축**: 평가 Golden Set과 프롬프트·RAG 개선만으로 해결 가능한 문제에 RLVR 클러스터를 투입하면 유지보수 비용 대비 ROI가 극도로 낮습니다.
""",
        spoken_script_ko=(
            "추론 강화학습 레벨 포, 실전 장애 진단과 에이전틱 알엘입니다. "
            "추론 모델을 실서비스에 올릴 때 가장 먼저 부딪히는 두 가지 벽은 과잉 사고와 롤아웃 꼬리 지연입니다. "
            "쉬운 질문에도 사천 토큰씩 생각하면 응답이 팔십 초나 걸리므로, 정답을 맞힌 경우에만 소프트 예산 초과분에 부드러운 길이 페널티를 적용해 과잉 사고를 억제합니다. "
            "또한 검색기나 코드 샌드박스를 호출하는 에이전틱 알엘에서는 외부 환경이 돌려준 관찰 토큰에 반드시 로스 마스킹을 걸어 영으로 제외해야 합니다. "
            "이를 놓치면 모델이 실제 도구를 쓰는 대신 가짜 도구 실행 결과를 스스로 지어내는 치명적인 환각에 빠집니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Search-R1은 검색 엔진이 반환한 문서 토큰을 정책 그래디언트 손실에서 마스킹하고 검증 가능한 최종 정답 보상만으로 다단계 검색-추론을 RL 학습했다.",
                source_url="https://arxiv.org/abs/2503.09516",
                source_locator="Jin et al. (2025, Search-R1), Section 3.2 (Loss Masking for Retrieved Tokens)",
                experiment_setup="Qwen2.5-7B 기반 7개 QA 벤치마크에서 일반 RAG 대비 26% 이상 성능 향상",
            ),
            EvidenceSeed(
                claim_text="s1(Simple test-time scaling)은 추론 토큰 상한 도달 시 종료 태그를 강제 삽입하거나 'Wait' 토큰을 주입하는 Budget Forcing으로 Test-Time Compute를 정밀 제어했다.",
                source_url="https://arxiv.org/abs/2501.19393",
                source_locator="Muennighoff et al. (2025, s1), Section 3 (Budget Forcing)",
                experiment_setup="MATH500, AIME24, GPQA Diamond에서 예산별 정확도 스케일링 측정",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="peft-distillation-model-merging",
        level=2,
        title="PEFT(LoRA/DoRA), On-Policy 증류 및 가중치 공간 모델 머징 구조",
        body_markdown=r"""# 적응(PEFT)·증류·모델 머징 — Lv.2 핵심 구조와 원리

## 1. 정량적 문제의식
70B LLM을 Full Fine-Tuning하려면 가중치·그래디언트·AdamW 모멘트에 **1,120 GB 이상**의 GPU 메모리가 필요하고, 도메인별 모델 5개를 서빙하면 **700 GB**의 HBM이 소모됩니다.
- **LoRA ($r=16$)**는 전체 파라미터의 **약 0.2~0.5%**만 학습해 단일 80GB GPU(QLoRA 시 48GB)에서도 적응이 가능하며, 베이스 모델 하나에 수십 개 어댑터를 얹는 Multi-LoRA 서빙을 가능케 합니다.
- **On-Policy Distillation (GKD)**은 정적 데이터셋만 암기하는 Off-policy 증류의 분포 이탈(Exposure Bias)을 해결해 소형 모델의 추론 정확도를 10~20% 이상 끌어올립니다.
- **Model Merging (TIES / KnOTS)**은 추가 GPU 학습 없이 서로 다른 도메인 파인튜닝 모델들의 태스크 벡터($\tau_i = \theta_i - \theta_{\text{base}}$)를 수초 만에 결합합니다.

---

## 2. 3대 경량 적응 경로 흐름도

```mermaid
flowchart LR
    BASE["사전학습 베이스 모델 θ_base"] --> LORA["1. PEFT (LoRA / DoRA / QLoRA): 저랭크 ΔW = BA만 학습"]
    BASE --> KD["2. On-Policy Distillation: 학생 롤아웃 y ~ π_S에 교사 로짓 π_T 지도"]
    LORA --> MERGE["3. Model Merging (TIES / DARE / KnOTS): 부분공간 간섭 제거 후 병합"]
    KD --> PROD["경량·특화 프로덕션 모델"]
    MERGE --> PROD
```

---

## 3. 핵심 오개념 교정 FAQ
- **Q1. "LoRA 랭크만 적당히 올리면 새로운 사내 지식 수만 건을 Full Fine-Tuning과 똑같이 학습하고 기존 능력도 유지한다?"**
  - **교정**: Biderman et al. ("LoRA Learns Less and Forgets Less")의 실증처럼, LoRA는 저차원 부분공간 제약 덕분에 기존 지식을 덜 잊는 대신 **대규모 신규 사실·코드 지식 습득 용량은 Full FT보다 뚜렷하게 낮습니다.** 반면 스타일·출력 포맷·추론 패턴 적응에는 Full FT에 근접한 효율을 보입니다.
- **Q2. "교사 모델이 생성한 정답 텍스트에 Cross-Entropy(Off-policy SFT)만 걸면 지식 증류가 끝난다?"**
  - **교정**: 추론 시 학생 모델은 교사의 완벽한 접두사가 아닌 **자기 자신이 생성한 불완전한 토큰** 위에서 다음 토큰을 예측해야 합니다(**Exposure Bias**). 학생이 직접 생성한 롤아웃에 교사의 확률 분포를 Reverse/JSD KL로 지도하는 **On-Policy Distillation**이 훨씬 강건합니다.
""",
        spoken_script_ko=(
            "파라미터 효율적 적응과 지식 증류, 모델 머징 레벨 투 구조 해설입니다. "
            "거대 모델 전체를 다시 학습하려면 천 기가바이트가 넘는 메모리가 들지만, 로라는 가중치 변화량을 저랭크 행렬 곱으로 제한해 일 퍼센트 미만의 파라미터만 학습합니다. "
            "다만 로라는 기존 지식을 덜 잊는 대신 완전히 새로운 대규모 사실 지식을 암기하는 용량은 풀 파인튜닝보다 작다는 트레이드오프가 있습니다. "
            "지식 증류에서는 교사가 써놓은 정적 정답만 외우는 오프폴리시 방식보다, 학생이 직접 문장을 생성해 보고 그 경로 위에서 교사의 로짓 피드백을 받는 온폴리시 증류가 실전 추론 오류를 크게 줄입니다. "
            "마지막으로 티즈나 낫츠 같은 모델 머징은 추가 학습 없이 여러 파인튜닝 가중치의 부호 충돌과 부분공간 간섭을 정리해 하나의 모델로 합쳐 줍니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="LoRA는 코드·수학 같은 대규모 신규 지식 학습에서는 Full Fine-Tuning보다 성능이 낮지만, 도메인 외 기존 능력을 훨씬 덜 망각하는 강력한 정규화 효과를 가진다.",
                source_url="https://arxiv.org/abs/2405.09673",
                source_locator="Biderman et al. (TMLR 2024, LoRA Learns Less and Forgets Less), Section 4, Table 1-2",
                experiment_setup="Llama-2 7B/13B에서 코드·수학 지속 학습 및 일반 벤치마크 망각률 정량 비교",
            ),
            EvidenceSeed(
                claim_text="On-Policy Distillation(GKD)은 학생이 직접 샘플링한 출력 시퀀스에 교사 분포 피드백을 적용해 Off-policy 증류의 훈련-추론 분포 불일치를 해소한다.",
                source_url="https://arxiv.org/abs/2306.13649",
                source_locator="Agarwal et al. (ICLR 2024, GKD), Section 3, Eq. (3)-(5)",
                experiment_setup="T5 및 자기회귀 LLM 요약·번역·산술 추론 태스크에서 Off-policy KD 대비 우위 검증",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="peft-distillation-model-merging",
        level=3,
        title="LoRA/DoRA 수식, On-Policy GKD 손실 및 TIES/KnOTS 머징 구현",
        body_markdown=r"""# 적응(PEFT)·증류·모델 머징 — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
hidden 차원 $d = 4096$인 단일 선형층 $W_0 \in \mathbb{R}^{4096 \times 4096}$은 **16.77M 파라미터(BF16 33.5 MB)**를 갖습니다. 랭크 $r = 16$인 LoRA는 $A \in \mathbb{R}^{16 \times 4096}$, $B \in \mathbb{R}^{4096 \times 16}$으로 파라미터를 **0.131M(0.78%, 128배 절감)**으로 축소합니다.
또한 두 개의 전문 모델(수학 모델 + 코딩 모델)을 단순 평균($\theta_{\text{base}} + 0.5\tau_1 + 0.5\tau_2$)하면 파라미터의 **약 50~70%에서 부호 충돌(Sign Conflict) 및 미소 노이즈 상쇄**가 발생해 각 태스크 성능이 10~25% 급락합니다. **TIES-Merging**은 하위 $k\%$ 미소 변화를 제거(Trim)하고 지배 부호를 선출(Elect)한 뒤 부호가 일치하는 값만 평균(Disjoint Merge)하여 간섭을 억제합니다.

---

## 2. 정밀 수식 및 텐서 Shape (`Exact Mechanics`)

### 2.1 LoRA, rsLoRA & DoRA
$$h = W_0 x + \frac{\alpha}{s(r)} B A x, \quad x \in \mathbb{R}^{B \times S \times d_{\text{in}}},\; A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}$$
- 표준 LoRA는 $s(r) = r$이지만 높은 랭크($r \ge 64$)에서 그래디언트가 붕괴하므로 **rsLoRA**는 $s(r) = \sqrt{r}$을 사용합니다.
- **DoRA**는 가중치를 크기(Magnitude) 벡터 $m \in \mathbb{R}^{d_{\text{out}}}$와 방향 행렬로 분해해 Full FT의 학습 동역학에 근접합니다:
$$W' = m \odot \frac{W_0 + \Delta W}{\|W_0 + \Delta W\|_c} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$

### 2.2 On-Policy Generalized Knowledge Distillation (GKD)
학생 모델 $p_S$가 직접 샘플링한 시퀀스 $y \sim p_S(\cdot \mid x)$ 위에서 교사 분포 $p_T$와의 Generalized Jensen-Shannon Divergence를 최소화합니다(로짓 텐서 shape: $z_S, z_T \in \mathbb{R}^{B \times T \times V}$):
$$\mathcal{L}_{\text{GKD}}(\theta) = \mathbb{E}_{x,\; y \sim p_S(\cdot|x)}\left[\beta D_{\text{KL}}(p_T \| m_\beta) + (1-\beta) D_{\text{KL}}(p_S \| m_\beta)\right], \quad m_\beta = \beta p_T + (1-\beta) p_S$$

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoRALinear(nn.Module):
    # Weight-Decomposed Low-Rank Adaptation (DoRA) with rsLoRA scaling.

    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        d_out, d_in = base_linear.weight.shape
        self.scale = alpha / (r ** 0.5)  # rsLoRA scaling
        self.lora_A = nn.Parameter(torch.randn(r, d_in) * (1.0 / (d_in ** 0.5)))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        with torch.no_grad():
            self.magnitude = nn.Parameter(base_linear.weight.norm(p=2, dim=1))  # [d_out]

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, S, d_in]
        delta_w = (self.lora_B @ self.lora_A) * self.scale
        combined = self.base.weight + delta_w  # [d_out, d_in]
        col_norm = combined.norm(p=2, dim=1, keepdim=True).detach().clamp_min(1e-6)
        w_eff = (self.magnitude.unsqueeze(1) / col_norm) * combined
        return F.linear(x, w_eff, self.base.bias)


def on_policy_gkd_loss(
    student_logits: torch.Tensor,  # [B, T, V] on student-generated rollout
    teacher_logits: torch.Tensor,  # [B, T, V]
    mask: torch.Tensor,            # [B, T]
    beta: float = 0.5,
    temperature: float = 1.0,
) -> torch.Tensor:
    p_s = F.softmax(student_logits / temperature, dim=-1).clamp_min(1e-8)
    p_t = F.softmax(teacher_logits.detach() / temperature, dim=-1).clamp_min(1e-8)
    m = (beta * p_t + (1.0 - beta) * p_s).clamp_min(1e-8)
    kl_t = (p_t * (p_t.log() - m.log())).sum(dim=-1)
    kl_s = (p_s * (p_s.log() - m.log())).sum(dim=-1)
    jsd = beta * kl_t + (1.0 - beta) * kl_s  # [B, T]
    return (jsd * mask).sum() / mask.sum().clamp_min(1.0)


def ties_merge_task_vectors(
    base_weight: torch.Tensor,
    task_vectors: list[torch.Tensor],
    trim_density: float = 0.2,
    merge_scale: float = 1.0,
) -> torch.Tensor:
    # Trim redundant tiny deltas -> Elect dominant sign -> Disjoint mean merge.
    trimmed = []
    for tv in task_vectors:
        flat = tv.abs().reshape(-1)
        k = max(1, int(flat.numel() * trim_density))
        thresh = torch.topk(flat, k).values[-1]
        trimmed.append(torch.where(tv.abs() >= thresh, tv, torch.zeros_like(tv)))

    stacked = torch.stack(trimmed, dim=0)  # [M, ...]
    elected_sign = torch.sign(stacked.sum(dim=0))
    agree_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    agree_sum = (stacked * agree_mask).sum(dim=0)
    agree_cnt = agree_mask.sum(dim=0).clamp_min(1)
    return base_weight + merge_scale * (agree_sum / agree_cnt)
```

- **Production Mapping**:
  - `PEFT` (`peft.LoraConfig(r=16, lora_alpha=32, use_rslora=True, use_dora=True, target_modules="all-linear")`): Attention QKV뿐 아니라 FFN `gate/up/down_proj` 전체에 적용해야 Full FT 격차가 크게 줄어듭니다.
  - `TRL` (`trl.GKDTrainer(beta=0.5, lmbda=1.0)`): `lmbda=1.0`으로 완전 On-policy 학생 롤아웃 증류를 실행합니다.
  - `vLLM` (`--enable-lora --max-loras 16`): 베이스 가중치 1개 위에 다수 어댑터를 동적 배칭합니다.

---

## 4. 비교 매트릭스 & When NOT to Use (안티패턴)

| 기법 | 학습 비용 | 신규 지식 용량 | 추론 오버헤드 | 적합 용도 |
|---|---|---|---|---|
| **LoRA / rsLoRA / DoRA** | 매우 낮음 | 중간 (부분공간 제한) | 병합 시 0 / Multi-LoRA 시 소량 | 도메인 스타일·형식·스킬 특화, 다중 테넌트 서빙 |
| **On-Policy Distillation (GKD)** | 중간 (롤아웃 필요) | 높음 (교사 능력 전이) | 0 (소형 학생 단독 서빙) | 70B+ 추론 교사 능력을 7B~14B로 압축 |
| **TIES / KnOTS Merging** | 거의 0 (CPU/GPU 수초) | 기존 전문가 조합 한계 | 0 (단일 가중치) | 동일 베이스 파생 모델들의 다중 기능 통합 |

### When NOT to Use (안티패턴)
1. **Attention `q_proj`, `v_proj`에만 LoRA를 걸고 FFN을 제외한 채 고난도 지식·코드 적응 기대**: 현대 LLM 파라미터의 약 2/3가 FFN에 집중되어 있어 `all-linear` 대비 표현력이 크게 떨어집니다.
2. **서로 다른 베이스 사전학습 체크포인트에서 파생된 두 모델에 TIES/Task Arithmetic 적용**: 가중치 공간의 선형 모드 연결성(Linear Mode Connectivity)과 뉴런 순열 정렬이 깨져 모델 출력이 즉시 붕괴합니다.
""",
        spoken_script_ko=(
            "파라미터 효율적 적응과 온폴리시 증류, 모델 머징 레벨 쓰리 핵심 수식과 구현입니다. "
            "사천구십육 차원 선형층에 랭크 십육 로라를 쓰면 학습 파라미터가 백이십팔 배 줄어듭니다. "
            "도라는 여기에 가중치의 크기와 방향을 분리해 풀 파인튜닝에 가까운 업데이트 패턴을 내고, 알에스로라는 랭크의 제곱근으로 스케일링해 고랭크 붕괴를 막습니다. "
            "온폴리시 지케이디 증류는 학생이 직접 생성한 토큰 시퀀스에서 교사 분포와의 젠슨 섀넌 발산을 최소화해 추론 시 분포 이탈을 차단합니다. "
            "티즈 머징은 작은 노이즈 변화를 잘라내고 우세 부호를 뽑아 부호가 같은 벡터만 평균함으로써 단순 평균 시 발생하는 부호 충돌을 해결합니다. "
            "주의할 점은 로라를 어텐션 일부만 걸지 말고 에프에프엔 전체 선형층에 걸어야 하며, 모델 머징은 반드시 동일한 베이스 모델에서 분기된 체크포인트끼리만 수행해야 한다는 것입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="DoRA는 사전학습 가중치를 크기(magnitude)와 방향(direction)으로 분해해 방향 성분에만 LoRA를 적용함으로써 추가 추론 지연 없이 표준 LoRA를 일관되게 능가한다.",
                source_url="https://arxiv.org/abs/2402.09353",
                source_locator="Liu et al. (ICML 2024 Oral, DoRA), Section 4, Eq. (5)-(6)",
                experiment_setup="LLaMA-7B/13B 상식 추론 및 비전-언어 태스크에서 LoRA 대비 파라미터 효율 비교",
            ),
            EvidenceSeed(
                claim_text="TIES-Merging은 Trim-Elect-Merge 3단계로 다중 태스크 벡터 결합 시 발생하는 미소 파라미터 간섭과 부호 충돌을 제거한다.",
                source_url="https://arxiv.org/abs/2306.01708",
                source_locator="Yadav et al. (NeurIPS 2023, TIES-Merging), Section 3, Algorithm 1",
                experiment_setup="다중 NLP/비전 태스크 병합 시 단순 평균 및 Task Arithmetic 대비 성능 우위",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="peft-distillation-model-merging",
        level=4,
        title="Reasoning Trace 증류 vs RL, KnOTS SVD 정렬 및 Multi-LoRA 실무 트레이드오프",
        body_markdown=r"""# 적응(PEFT)·증류·모델 머징 — Lv.4 아키텍처 선택 & 트레이드오프

## 1. 정량적 병목 동기 (`Quantitative Why`)
DeepSeek-R1 실증에서 7B~32B 소형 베이스 모델에 처음부터 순수 RL(GRPO)을 돌리면 **수천 GPU-hour**를 쓰고도 AIME 2024 정확도가 **47%** 수준에서 정체되지만, 대형 추론 교사가 생성한 **80만 건의 검증된 Reasoning Trace(`SFT` 증류)**를 학습시키면 훨씬 적은 컴퓨트로 **72% 이상**에 도달합니다.
또한 LoRA 어댑터들을 단순 합산(`TIES`)할 때 어댑터별 저랭크 행렬 $B_i A_i$의 특이 벡터 기저가 서로 어긋나 있는 문제가 발생하며, **KnOTS**는 SVD로 공통 특이 부분공간을 정렬한 뒤 병합하여 Multi-LoRA 통합 손실을 줄입니다.

---

## 2. 정밀 수식 및 SVD 부분공간 정렬 (`Exact Mechanics`)
$M$개의 LoRA 업데이트 행렬 $\Delta W_i = B_i A_i \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$을 가로로 연접한 행렬 $\mathcal{M} = [\Delta W_1, \dots, \Delta W_M] \in \mathbb{R}^{d_{\text{out}} \times (M d_{\text{in}})}$에 대해 SVD를 수행합니다:
$$\mathcal{M} = U \Sigma [V_1^T, V_2^T, \dots, V_M^T], \quad U \in \mathbb{R}^{d_{\text{out}} \times k},\; \Sigma \in \mathbb{R}^{k \times k},\; V_i \in \mathbb{R}^{d_{\text{in}} \times k}$$
모든 태스크 업데이트가 공통 좌특이 기저 $U$ 위에 정렬되었으므로, 우특이 투영 행렬 $V_i$ 공간에서 TIES/DARE 병합 함수 $\Phi(\cdot)$를 적용하면 직교 간섭이 크게 감소합니다:
$$\Delta W_{\text{KnOTS}} = U \Sigma \cdot \Phi(V_1^T, \dots, V_M^T) \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import torch


def knots_svd_merge(
    lora_deltas: list[torch.Tensor],  # list of M tensors each [d_out, d_in]
    rank_keep: int | None = None,
    trim_density: float = 0.25,
) -> torch.Tensor:
    # KnOTS: Align LoRA updates into a shared left-singular subspace via SVD before TIES merge.
    m = len(lora_deltas)
    d_out, d_in = lora_deltas[0].shape
    concat = torch.cat(lora_deltas, dim=1)  # [d_out, M * d_in]
    u, s, vh = torch.linalg.svd(concat, full_matrices=False)
    k = min(rank_keep or s.shape[0], s.shape[0])
    u_k = u[:, :k]          # [d_out, k]
    s_k = s[:k]             # [k]
    vh_k = vh[:k, :]        # [k, M * d_in]

    # Split aligned right-singular blocks V_i^T: each [k, d_in]
    blocks = [vh_k[:, i * d_in : (i + 1) * d_in] for i in range(m)]

    # Apply TIES trim + sign election in aligned subspace
    trimmed = []
    for blk in blocks:
        flat = blk.abs().reshape(-1)
        top_k = max(1, int(flat.numel() * trim_density))
        thr = torch.topk(flat, top_k).values[-1]
        trimmed.append(torch.where(blk.abs() >= thr, blk, torch.zeros_like(blk)))

    stacked = torch.stack(trimmed, dim=0)  # [M, k, d_in]
    sign = torch.sign(stacked.sum(dim=0))
    agree = (torch.sign(stacked) == sign.unsqueeze(0)) & (stacked != 0)
    merged_vh = (stacked * agree).sum(dim=0) / agree.sum(dim=0).clamp_min(1)
    return (u_k * s_k.unsqueeze(0)) @ merged_vh


def select_adaptation_strategy(
    has_strong_teacher: bool,
    num_domains: int,
    new_facts_volume_tokens: int,
    has_verifiable_reward: bool,
) -> str:
    if has_strong_teacher and new_facts_volume_tokens < 50_000_000:
        return "Reasoning Trace SFT Distillation + short RLVR polish (or On-Policy GKD)"
    if num_domains >= 4 and new_facts_volume_tokens < 10_000_000:
        return "Multi-LoRA Serving (vLLM/S-LoRA) or KnOTS SVD Merge if single weight required"
    if has_verifiable_reward:
        return "Mid-training/Full SFT cold-start followed by GRPO/DAPO RLVR"
    return "RAG/Context Engineering first; avoid blind fine-tuning for volatile facts"
```

- **Production Mapping**:
  - `mergekit` (`ties`, `dare_ties`, `della`) 및 `PEFT` (`add_weighted_adapter(..., combination_type="ties")`): 프로덕션 어댑터 병합 파이프라인에 직결됩니다.
  - `vLLM` / `SGLang` Multi-LoRA: 어댑터 간 간섭이 치명적인 상충 도메인(예: 법률 vs 크리에이티브)은 머징 대신 요청별 동적 `lora_request` 라우팅이 안전합니다.

---

## 4. 전략 의사결정 매트릭스 & When NOT to Use (안티패턴)

| 시나리오 | 1순위 권장 전략 | 피해야 할 선택 | 근거 |
|---|---|---|---|
| **대형 추론 모델 → 7B/14B 압축** | Reasoning Trace SFT 증류 + 소규모 RL/GKD | 소형 모델 단독 순수 RL | 소형 모델은 스스로 고난도 탐색 패턴을 발견하기 어려움 |
| **10개 부서별 상이한 포맷·톤 서빙** | `vLLM` Multi-LoRA 동적 서빙 | 10개 어댑터 단일 머징 | 상충하는 스타일을 한 가중치로 합치면 간섭으로 모두 열화 |
| **실시간 바뀌는 최신 사내 문서 질의** | Hybrid RAG + Prefix Cache | 주기적 LoRA/Full FT | 가중치 지식은 갱신 지연·환각·출처 귀속 불가 |

### When NOT to Use (안티패턴)
1. **실시간 변동 지식(가격·정책·최신 논문)을 LoRA/SFT로 가중치에 암기시키려는 시도**: 업데이트마다 재학습이 필요하고 환각 시 출처 추적이 불가능하므로 RAG/도구 조회로 풀어야 합니다.
2. **검증 없는 교사 추론 궤적(오답 포함)을 필터링 없이 그대로 증류**: 학생 모델이 교사의 잘못된 논리 습관까지 그대로 복제하므로 반드시 Rejection Sampling(정답 통과 필터) 후 증류해야 합니다.
""",
        spoken_script_ko=(
            "적응과 증류, 모델 머징 레벨 포 실전 아키텍처 선택입니다. "
            "칠 빌리언에서 삼십이 빌리언 소형 모델에 추론 능력을 넣을 때는 처음부터 순수 강화학습을 돌리는 것보다, "
            "대형 추론 교사가 검증을 통과해 생성한 사고 궤적을 증류한 뒤 짧은 강화학습으로 다듬는 것이 압도적으로 효율적입니다. "
            "여러 로라 어댑터를 합칠 때 단순 평균이나 티즈에서 기저가 어긋나는 문제는 낫츠처럼 특이값 분해로 공통 부분공간을 먼저 정렬하면 간섭을 크게 줄일 수 있습니다. "
            "반대로 실시간으로 바뀌는 사내 정책이나 최신 논문 사실을 로라에 암기시키려 하거나, 오답이 섞인 교사 추론 로그를 거르지 않고 증류하는 것은 대표적인 실무 안티패턴입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="소형 모델(7B~32B)은 순수 대규모 RL 단독보다 대형 추론 모델로부터의 Reasoning Trace 증류가 AIME/MATH 벤치마크에서 훨씬 높은 성능과 컴퓨트 효율을 달성했다.",
                source_url="https://arxiv.org/abs/2501.12948",
                source_locator="DeepSeek-R1 Technical Report, Section 2.4 & Table 5-6 (Distillation vs. RL)",
                experiment_setup="Qwen-32B-Base에서 순수 RL(AIME 47.0%) vs R1 증류(AIME 72.6%) 비교",
            ),
            EvidenceSeed(
                claim_text="KnOTS는 다수 LoRA 업데이트를 연접해 SVD 공통 기저로 정렬한 뒤 병합함으로써 기존 TIES/Task Arithmetic 대비 다중 태스크 간섭을 유의미하게 줄인다.",
                source_url="https://arxiv.org/abs/2410.19735",
                source_locator="Stoica et al. (ICLR 2025, KnOTS), Section 3, Eq. (3)-(6)",
                experiment_setup="비전 및 언어 LoRA 어댑터 다중 병합 벤치마크 비교",
            ),
        ],
    ),
]


QUESTIONS: list[QuestionSeed] = [
    # ==================== Topic 1: attention-gqa-mla-rope (9 questions) ====================
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=1,
        question_type="mcq",
        prompt_ko="128K 장문 컨텍스트 서빙에서 표준 MHA(Multi-Head Attention)가 가장 먼저 부딪히는 핵심 병목은 무엇인가요?",
        options=[
            "A. 임베딩 테이블의 CPU RAM 점유",
            "B. 배치와 문맥 길이에 비례해 폭발하는 KV Cache의 HBM 용량 및 메모리 대역폭 병목",
            "C. Softmax 활성화 함수의 미분 불가능성",
            "D. 토크나이저 사전 크기의 지수적 증가",
        ],
        correct_answer="B",
        explanation_ko="디코드 단계는 매 토큰 생성마다 과거 모든 토큰의 K, V를 HBM에서 읽어야 하므로 KV Cache 크기가 동시 배치 수와 생성 속도의 핵심 병목이 됩니다.",
        source_locator="DeepSeek-V2 Section 2.1",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=1,
        question_type="ox",
        prompt_ko="O/X: GQA(Grouped-Query Attention)는 여러 개의 Query 헤드가 하나의 Key-Value 헤드 그룹을 공유하여 MHA 대비 KV Cache 메모리를 절감한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 예를 들어 64개 Query 헤드가 8개 KV 헤드를 공유(GQA-8)하면 KV Cache가 1/8로 줄어듭니다.",
        source_locator="Ainslie et al. GQA Section 2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=2,
        question_type="mcq",
        prompt_ko="DeepSeek-V2/V3의 MLA(Multi-head Latent Attention)가 추론 중 HBM에 실제로 캐싱하는 대상은 무엇인가요?",
        options=[
            "A. 모든 헤드로 복원된 풀 사이즈 Key와 Value 텐서",
            "B. 저차원 KV 잠재 벡터 c_t^{KV}와 소차원 Decoupled RoPE 키 k_t^R",
            "C. Query 텐서 전체와 출력 프로젝션 행렬",
            "D. FFN 활성화 텐서와 잔차 연결 복사본",
        ],
        correct_answer="B",
        explanation_ko="MLA는 추론 시 업프로젝션 행렬 W^{UK}, W^{UV}를 각각 W^{UQ}와 W^O에 흡수(Weight Absorption)시키므로 HBM에는 압축된 잠재 벡터 c_t^{KV}와 k_t^R만 캐싱합니다.",
        source_locator="DeepSeek-V2 Section 2.1.2, Eq. (12)-(15)",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=2,
        question_type="mcq",
        prompt_ko="MLA에서 RoPE를 압축된 잠재 Key에 직접 적용하지 않고 별도의 소차원 Decoupled RoPE 키(k_t^R)로 분리한 근본적인 수학적 이유는?",
        options=[
            "A. RoPE가 BF16에서 언더플로를 일으키기 때문",
            "B. 위치 의존 회전 행렬 R_t가 W^{UQ}와 W^{UK} 사이에 끼어들면 행렬 결합법칙으로 추론 시 행렬 흡수(Weight Absorption)를 할 수 없기 때문",
            "C. RoPE가 인코더 모델에서만 작동하기 때문",
            "D. 잠재 벡터의 차원이 홀수여서 복소 회전이 불가능하기 때문",
        ],
        correct_answer="B",
        explanation_ko="회전 행렬 R_t는 토큰 위치 t마다 달라지므로 q_t^T R_t W^{UK} c_s에서 W^{UK}를 쿼리 쪽으로 미리 합칠 수 없습니다. 따라서 위치 성분을 소차원 Decoupled 경로로 분리합니다.",
        source_locator="DeepSeek-V2 Section 2.1.2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=2,
        question_type="ox",
        prompt_ko="O/X: RoPE의 컨텍스트 길이를 4K에서 128K로 확장할 때, 모든 주파수 차원을 동일한 비율로 선형 축소하는 것이 고주파 국소 정밀도 보존에 최선이다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="틀렸습니다. YaRN/NTK-aware 방식은 국소 상대 거리를 담당하는 고주파 차원은 보존하고 장거리 저주파 차원만 선택적으로 보간하여 Perplexity 붕괴를 막습니다.",
        source_locator="YaRN (Peng et al., ICLR 2024) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=3,
        question_type="calculation",
        prompt_ko="레이어 L=60, KV 헤드 128개, 헤드 차원 128인 MHA(BF16, 2바이트)에서 토큰 1개의 KV Cache는 3.93 MB입니다. 반면 MLA에서 d_c=512, d_R=64만 캐싱하면 토큰 1개당 KV Cache는 약 몇 KB이며, MHA 대비 몇 % 이상 절감되는지 계산 과정과 함께 설명하세요.",
        correct_answer="69 KB / 약 98%",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "토큰당 MLA 캐시 요소 수 (d_c + d_R = 576)", "keywords": ["576", "512", "64"], "weight": 25},
            {"id": "cp2", "concept": "레이어 L=60 및 BF16 2바이트 곱셈 (60*576*2 = 69,120 bytes)", "keywords": ["69", "69120", "67.5", "kb"], "weight": 30},
            {"id": "cp3", "concept": "MHA 대비 약 56배 / 98% 이상 절감 비율 도출", "keywords": ["98%", "98", "56배", "50배"], "weight": 25},
            {"id": "cp4", "concept": "행렬 흡수로 풀 K/V를 캐싱하지 않음을 명시", "keywords": ["흡수", "absorption", "잠재", "latent"], "weight": 20},
        ],
        explanation_ko="레이어당 (512 + 64) * 2 bytes = 1,152 bytes이며, 60레이어 합계 69,120 bytes(약 67.5 KiB / 69 KB)로 MHA(3,932,160 bytes) 대비 약 98.2%(약 57배) 절감됩니다.",
        source_locator="DeepSeek-V2 Table 1",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=3,
        question_type="oral",
        prompt_ko="[구술] MLA의 추론 시 행렬 흡수(Weight Absorption)가 어텐션 점수 계산과 Value 출력 투영에서 각각 어떻게 작동하는지 말로 설명하세요.",
        correct_answer="W^{UK}를 쿼리 투영에 흡수해 q_nope * c_KV로 점수를 구하고, W^{UV}를 출력 투영 W^O에 흡수해 가중합된 잠재 벡터에 직접 곱한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "KV를 저차원 잠재 벡터 c_KV로 단일 캐싱", "keywords": ["잠재", "latent", "압축", "캐시"], "weight": 25},
            {"id": "cp2", "concept": "업프로젝션 W_UK를 쿼리 측에 흡수(결합법칙)", "keywords": ["쿼리", "query", "흡수", "결합"], "weight": 25},
            {"id": "cp3", "concept": "Value 업프로젝션 W_UV를 출력 W_O에 흡수", "keywords": ["value", "밸류", "출력", "w_o"], "weight": 25},
            {"id": "cp4", "concept": "Decoupled RoPE 키 분리 필요성 언급", "keywords": ["rope", "분리", "decoupled", "위치"], "weight": 25},
        ],
        explanation_ko="행렬 곱의 결합법칙을 이용해 (q_nope W^{UK}) c_t^{KV} 형태로 키 업프로젝션을 쿼리에 흡수하고, 어텐션 가중합된 잠재 벡터에 (W^O W^{UV})를 곱함으로써 HBM I/O를 극소화합니다.",
        source_locator="DeepSeek-V2 Section 2.1.2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=3,
        question_type="essay",
        prompt_ko="장문 컨텍스트 확장에서 NTK-aware / YaRN 기법이 단순 Position Interpolation보다 우수한 이유와 Attention Sink 현상이 발생하는 원인을 서술하세요.",
        correct_answer="YaRN은 주파수 대역별 차등 스케일링으로 고주파 국소 해상도를 보존하며, Attention Sink는 Softmax 합=1 제약 하에서 불필요한 어텐션 질량을 첫 번째 초기 토큰에 버리는 현상이다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "고주파(국소 거리) vs 저주파(장거리) 차등 스케일링", "keywords": ["고주파", "저주파", "주파수", "yarn"], "weight": 30},
            {"id": "cp2", "concept": "단순 선형 보간의 인접 토큰 해상도 손실 지적", "keywords": ["보간", "해상도", "국소", "손실"], "weight": 25},
            {"id": "cp3", "concept": "Softmax 확률 합=1 제약과 초기 토큰 집중", "keywords": ["softmax", "합", "초기", "첫"], "weight": 25},
            {"id": "cp4", "concept": "Sliding Window 적용 시 Sink 토큰 보존 필요성", "keywords": ["sink", "윈도우", "보존", "유지"], "weight": 20},
        ],
        explanation_ko="YaRN은 주파수별 램프 함수로 고주파 회전 정밀도를 지키며, Attention Sink는 초기 토큰(BOS)이 항상 시야에 있어 Softmax 잉여 확률의 배출구 역할을 하기 때문에 발생합니다.",
        source_locator="YaRN Section 3 & StreamingLLM Section 2",
        prerequisite_topic_slug="llm-math-foundations",
        commute_compatible=False,
    ),
    QuestionSeed(
        topic_slug="attention-gqa-mla-rope",
        level=4,
        question_type="essay",
        prompt_ko="4K 이하 짧은 문서 분류·임베딩 전용 소형 모델(1B)에 MLA와 복잡한 Block-Sparse Attention을 도입하는 것이 안티패턴인 이유를 연산·커널·KV 병목 관점에서 논하세요.",
        correct_answer="짧은 컨텍스트와 소형 모델에서는 KV Cache가 병목이 아니며, MLA의 추가 프로젝션/커널 복잡도와 Sparse 인덱싱 오버헤드가 표준 GQA+FlashAttention보다 오히려 지연을 늘린다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "짧은 시퀀스에서 KV HBM 점유가 미미함", "keywords": ["짧", "kv", "병목", "미미"], "weight": 25},
            {"id": "cp2", "concept": "MLA 추가 행렬 연산 및 특수 커널 오버헤드", "keywords": ["오버헤드", "커널", "연산", "복잡"], "weight": 25},
            {"id": "cp3", "concept": "표준 GQA + FlashAttention의 최적 대안 제시", "keywords": ["gqa", "flashattention", "표준"], "weight": 25},
            {"id": "cp4", "concept": "Sparse 블록 선택 오버헤드가 짧은 N에서 손해", "keywords": ["sparse", "블록", "손해", "지연"], "weight": 25},
        ],
        explanation_ko="MLA와 NSA는 장문(32K~1M) 및 대규모 동시 배치에서 HBM 용량·대역폭이 병목일 때 빛을 발하며, 짧은 컨텍스트 소형 모델에서는 표준 GQA + FlashAttention이 가장 빠릅니다.",
        source_locator="DeepSeek-V2 & NSA Trade-off Analysis",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    # ==================== Topic 2: alignment-dpo-grpo-rlvr (8 questions) ====================
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=2,
        question_type="mcq",
        prompt_ko="GRPO가 표준 PPO 대비 대규모 LLM 추론 학습에서 GPU 메모리를 약 40~45% 절감하는 핵심 구조적 변화는 무엇인가요?",
        options=[
            "A. Reference 모델과 Actor 모델을 모두 INT2로 양자화한다",
            "B. 별도의 학습 가능한 Critic(Value) 모델을 제거하고, 동일 질문의 그룹 G개 응답 보상 평균을 Baseline으로 사용한다",
            "C. 온라인 롤아웃 생성을 완전히 없애고 정적 데이터만 사용한다",
            "D. Attention 레이어를 학습 중 동결한다",
        ],
        correct_answer="B",
        explanation_ko="GRPO는 Actor와 동일한 크기의 Critic 모델(70B 기준 ~1.1TB 상태)을 제거하고 그룹 내 상대 보상으로 어드밴티지를 추정합니다.",
        source_locator="DeepSeekMath / DeepSeek-R1 Section 2.2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=2,
        question_type="ox",
        prompt_ko="O/X: DPO 손실 함수를 최소화하면 선호 응답(y_w)의 절대 생성 확률은 반드시 상승하고 비선호 응답(y_l)의 확률만 하락한다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="거짓입니다. DPO는 마진 차이만 키우므로 두 응답의 절대 확률이 함께 떨어지는 Likelihood Displacement 현상이 자주 발생합니다.",
        source_locator="DPO / Likelihood Displacement Analysis",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=2,
        question_type="mcq",
        prompt_ko="DeepSeek-R1 대규모 실험에서 신경망 PRM(Process Reward Model) 대신 규칙 기반 검증 보상(RLVR)을 택한 주된 이유는?",
        options=[
            "A. PRM은 GPU에서 추론이 불가능하기 때문",
            "B. 대규모 RL 중 모델이 PRM의 허점을 악용하는 Reward Hacking과 PRM 지속 재학습 비용이 심각했기 때문",
            "C. 규칙 기반 검증기가 창의적 시 쓰기까지 완벽 채점하기 때문",
            "D. PRM이 영어 토큰만 지원하기 때문",
        ],
        correct_answer="B",
        explanation_ko="신경망 PRM은 RL 탐색 과정에서 빠르게 보상 해킹에 노출되며, 수학·코딩처럼 정답 검증이 명확한 영역에서는 결정론적 RLVR이 훨씬 강건합니다.",
        source_locator="DeepSeek-R1 Section 4.2",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=2,
        question_type="mcq",
        prompt_ko="SFT(Supervised Fine-Tuning)에서 User 프롬프트 토큰 레이블을 -100으로 마스킹하는(Assistant Loss Masking) 이유는?",
        options=[
            "A. 역전파 그래디언트를 오직 Assistant 응답 생성 능력에 집중시키고 프롬프트 암기 낭비를 막기 위해",
            "B. 프롬프트 토큰을 Attention 계산에서 완전히 제외하기 위해",
            "C. 토크나이저 어휘 크기를 줄이기 위해",
            "D. BF16 오버플로를 방지하기 위해",
        ],
        correct_answer="A",
        explanation_ko="Loss Masking은 Attention 입력은 유지하되 Cross-Entropy 손실만 Assistant 턴에 적용하여 응답 생성 품질을 높입니다.",
        source_locator="Instruction Tuning Best Practices",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=2,
        question_type="ox",
        prompt_ko="O/X: Agentic RL(멀티턴 검색·도구 호출 학습)에서는 외부 검색 API나 샌드박스가 반환한 관찰 텍스트 토큰도 정책 그래디언트 손실에 포함해야 도구 활용력이 높아진다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="틀렸습니다. 외부 환경이 반환한 토큰은 반드시 Loss Masking(mask=0)해야 모델이 가짜 도구 출력을 환각 생성하는 오류를 막을 수 있습니다.",
        source_locator="Search-R1 Section 3.2",
        prerequisite_topic_slug="workflows-agents-mcp-codeact",
    ),
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=3,
        question_type="calculation",
        prompt_ko="GRPO에서 질문 q에 대해 그룹 G=4 응답의 보상이 r=[1, 0, 0, 1]이고, 정책 로그확률 변화가 없을 때(ratio=1) 각 응답의 Dr.GRPO 어드밴티지(r_i - mean(r))와 만약 보상이 모두 [0, 0, 0, 0]일 때 발생하는 현상을 설명하세요.",
        correct_answer="[+0.5, -0.5, -0.5, +0.5], 모두 0이면 어드밴티지 0으로 그래디언트 소실",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "평균 0.5 및 어드밴티지 [+0.5, -0.5, -0.5, +0.5] 정확 계산", "keywords": ["0.5", "-0.5", "평균"], "weight": 30},
            {"id": "cp2", "concept": "모든 보상 동일 시 분산/어드밴티지 0으로 그래디언트 소실", "keywords": ["0", "소실", "그래디언트", "학습"], "weight": 30},
            {"id": "cp3", "concept": "DAPO Dynamic Sampling으로 무효 그룹 필터링 언급", "keywords": ["dynamic", "필터", "제외", "dapo"], "weight": 20},
            {"id": "cp4", "concept": "표준편차 나눗셈 제거(Dr.GRPO)의 난이도 편향 완화", "keywords": ["표준편차", "난이도", "편향", "dr.grpo"], "weight": 20},
        ],
        explanation_ko="평균은 0.5이므로 어드밴티지는 [+0.5, -0.5, -0.5, +0.5]입니다. 모두 오답([0,0,0,0])이면 어드밴티지가 전부 0이 되어 학습 신호가 사라지므로 Dynamic Sampling으로 필터링합니다.",
        source_locator="DAPO Section 3.2 & Dr.GRPO Section 3.1",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=3,
        question_type="oral",
        prompt_ko="[구술] 기존 GRPO의 시퀀스 길이 정규화(1/|o_i|)가 왜 오답 응답의 길이를 비정상적으로 늘리는 Length Bias를 만들며, DAPO는 이를 어떻게 고쳤는지 설명하세요.",
        correct_answer="오답(A<0)일 때 길이가 길수록 토큰당 음수 페널티가 1/|o_i|로 희석되므로, DAPO는 전체 토큰 수로 나누는 Token-level 손실 정규화로 교정했다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "음수 어드밴티지(오답)에서 분모 |o_i| 증가 시 페널티 약화", "keywords": ["오답", "음수", "희석", "약화", "분모"], "weight": 30},
            {"id": "cp2", "concept": "반대로 정답은 짧을수록 토큰당 보상이 커짐", "keywords": ["정답", "짧", "보상"], "weight": 20},
            {"id": "cp3", "concept": "DAPO의 토큰 단위 손실 합산/정규화(Token-level loss)", "keywords": ["토큰", "token", "정규화", "dapo"], "weight": 30},
            {"id": "cp4", "concept": "Clip-Higher로 탐색 엔트로피 유지 언급", "keywords": ["clip", "엔트로피", "탐색"], "weight": 20},
        ],
        explanation_ko="시퀀스별 평균(1/|o_i|)은 틀린 답이 길어질수록 토큰당 벌점이 줄어드는 역유인을 만듭니다. 토큰 단위 손실 정규화는 모든 오답 토큰에 동일한 페널티를 부여해 이를 해결합니다.",
        source_locator="DAPO Section 3.3 & Dr.GRPO Section 3.1",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="alignment-dpo-grpo-rlvr",
        level=3,
        question_type="essay",
        prompt_ko="DPO 목적함수가 왜 Offline 설정에서 분포 이동과 Likelihood Displacement를 겪는지 수식적 구조와 함께 설명하고, Online/Iterative DPO와의 차이를 서술하세요.",
        correct_answer="DPO는 고정된 데이터셋의 상대 로그확률 마진만 키우므로 정책이 업데이트되면서 데이터 분포와 괴리가 생기고, Online DPO는 현재 정책에서 새로 샘플링해 분포를 일치시킨다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "상대 로그 확률 비율 마진만 최적화하는 구조", "keywords": ["마진", "차이", "비율", "로그"], "weight": 25},
            {"id": "cp2", "concept": "선호·비선호 절대 확률 동반 하락(Likelihood Displacement)", "keywords": ["동반", "하락", "displacement", "전이"], "weight": 25},
            {"id": "cp3", "concept": "정적 오프라인 데이터의 분포 이탈(Distribution Shift)", "keywords": ["분포", "오프라인", "off-policy", "이탈"], "weight": 25},
            {"id": "cp4", "concept": "Online/Iterative DPO의 현재 정책 재샘플링 해결책", "keywords": ["online", "iterative", "샘플링", "정책"], "weight": 25},
        ],
        explanation_ko="Offline DPO는 고정 쌍의 상대 마진만 밀어내므로 업데이트된 정책의 실제 생성 분포와 괴리가 생깁니다. Online DPO는 현재 정책에서 응답을 새로 뽑아 선호 피드백을 반복합니다.",
        source_locator="DPO & Online Preference Alignment Analysis",
        prerequisite_topic_slug="llm-math-foundations",
        commute_compatible=False,
    ),
    # ==================== Topic 3: peft-distillation-model-merging (8 questions) ====================
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=2,
        question_type="mcq",
        prompt_ko="LoRA 초기화 시 행렬 A는 가우시안 난수로, 행렬 B는 0으로 초기화하는 이유는?",
        options=[
            "A. 학습 시작 시점(step 0)에서 ΔW = BA = 0이 되어 사전학습 모델의 기존 출력을 보존하면서도 A에 유효한 그래디언트가 흐르게 하기 위해",
            "B. A와 B를 모두 0으로 두면 메모리가 절반으로 줄기 때문",
            "C. B가 0이면 역전파를 생략할 수 있기 때문",
            "D. 정수 양자화 호환성 때문",
        ],
        correct_answer="A",
        explanation_ko="둘 다 0이면 그래디언트가 0으로 막히고, 둘 다 난수면 step 0에서 사전학습 출력이 깨집니다. A=난수, B=0 비대칭 초기화가 둘을 동시에 해결합니다.",
        source_locator="Hu et al. LoRA Section 4.1",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=2,
        question_type="ox",
        prompt_ko="O/X: On-Policy Distillation(GKD)은 학생 모델이 직접 생성한 롤아웃 시퀀스 위에서 교사 모델의 로짓 분포를 지도하여 Exposure Bias를 완화한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 학생이 스스로 밟은 경로 위에서 교사 피드백을 받으므로 훈련-추론 간 분포 불일치(Exposure Bias)가 해소됩니다.",
        source_locator="GKD (ICLR 2024) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=2,
        question_type="mcq",
        prompt_ko="TIES-Merging의 3단계 절차(Trim → Elect → Disjoint Merge)가 단순 가중치 평균 대비 해결하려는 핵심 문제는?",
        options=[
            "A. 토크나이저 어휘 충돌",
            "B. 다중 태스크 벡터 결합 시 발생하는 미소 파라미터 노이즈와 부호 충돌(Sign Conflict)로 인한 신호 상쇄",
            "C. GPU 간 NVLink 통신 지연",
            "D. Attention Softmax 오버플로",
        ],
        correct_answer="B",
        explanation_ko="TIES는 상위 크기 변화만 남기고(Trim) 우세 부호를 선출(Elect)한 뒤 부호가 일치하는 벡터만 평균(Disjoint Merge)하여 간섭을 제거합니다.",
        source_locator="TIES-Merging (NeurIPS 2023) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=2,
        question_type="mcq",
        prompt_ko="소형 모델(7B~14B)에 강력한 수학·코딩 추론 능력을 부여할 때 DeepSeek-R1 실증에서 가장 효율적이었던 경로는?",
        options=[
            "A. 소형 베이스 모델에 처음부터 순수 RL만 장기간 수행",
            "B. 대형 추론 교사 모델이 생성·검증한 Reasoning Trace로 SFT 증류 후 필요 시 소규모 RL 보강",
            "C. Attention Q 행렬에만 rank=2 LoRA 적용",
            "D. 서로 다른 베이스 아키텍처 두 개를 TIES 머징",
        ],
        correct_answer="B",
        explanation_ko="소형 모델 단독 순수 RL보다 대형 교사의 검증된 추론 궤적 증류가 훨씬 적은 컴퓨트로 압도적으로 높은 성능을 기록했습니다.",
        source_locator="DeepSeek-R1 Section 2.4 & Table 5-6",
        prerequisite_topic_slug="alignment-dpo-grpo-rlvr",
    ),
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=2,
        question_type="ox",
        prompt_ko="O/X: 서로 다른 사전학습 베이스 모델(예: Llama-3와 Qwen-2.5)에서 파생된 체크포인트도 TIES-Merging으로 자유롭게 가중치를 병합할 수 있다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="불가능합니다. 가중치 머징은 동일 베이스 체크포인트에서 분기되어 선형 모드 연결성과 뉴런 정렬을 공유하는 모델들 사이에서만 성립합니다.",
        source_locator="TIES-Merging & Linear Mode Connectivity",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=3,
        question_type="calculation",
        prompt_ko="d_in=4096, d_out=4096인 선형층에 r=16 LoRA를 적용할 때 원본 가중치 대비 학습 파라미터 비율(%)을 계산하고, 왜 FFN 모듈까지 포함한 all-linear에 LoRA를 적용해야 하는지 설명하세요.",
        correct_answer="약 0.78% (131,072 / 16,777,216), FFN이 파라미터의 2/3를 차지하기 때문",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "원본 파라미터 4096*4096 = 16.77M 계산", "keywords": ["16", "1677", "4096"], "weight": 25},
            {"id": "cp2", "concept": "LoRA 파라미터 2*16*4096 = 131,072 계산", "keywords": ["131", "0.13", "2*16"], "weight": 25},
            {"id": "cp3", "concept": "비율 약 0.78% (약 128배 절감) 도출", "keywords": ["0.78", "0.8", "128"], "weight": 25},
            {"id": "cp4", "concept": "현대 LLM 파라미터 약 2/3가 FFN에 집중되어 all-linear 필요", "keywords": ["ffn", "mlp", "2/3", "all-linear"], "weight": 25},
        ],
        explanation_ko="LoRA 파라미터는 2*r*d = 131,072개로 원본(16,777,216)의 약 0.78%입니다. FFN(gate/up/down_proj)이 전체 용량의 대부분을 차지하므로 all-linear 적용이 필수입니다.",
        source_locator="LoRA & QLoRA Section 4",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=3,
        question_type="oral",
        prompt_ko="[구술] Off-policy SFT 증류와 On-Policy Distillation(GKD)의 차이를 Exposure Bias와 KL 발산 방향 관점에서 설명하세요.",
        correct_answer="Off-policy는 정적 교사 텍스트만 보아 추론 시 학생의 실수 복구(Exposure Bias)에 취약하며, On-Policy는 학생이 직접 생성한 분포에서 교사 로짓을 Reverse/JSD KL로 지도한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "Off-policy의 정적 데이터셋 한계 및 Exposure Bias", "keywords": ["exposure", "정적", "오프", "불일치"], "weight": 30},
            {"id": "cp2", "concept": "On-policy의 학생 롤아웃 샘플링", "keywords": ["학생", "롤아웃", "생성", "on-policy"], "weight": 25},
            {"id": "cp3", "concept": "Forward KL(mode-covering) vs Reverse/JSD KL(mode-seeking)", "keywords": ["kl", "reverse", "jsd", "모드"], "weight": 25},
            {"id": "cp4", "concept": "추론 시 자기 오류 복구력 향상", "keywords": ["복구", "실수", "추론", "안정"], "weight": 20},
        ],
        explanation_ko="학생이 직접 생성한 경로 위에서 교사가 로짓을 평가해 주는 On-Policy GKD는 학생의 실수 상태에서 올바른 복구 방향을 직접 가르쳐 Exposure Bias를 해결합니다.",
        source_locator="GKD (ICLR 2024) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="peft-distillation-model-merging",
        level=3,
        question_type="essay",
        prompt_ko="KnOTS가 기존 TIES-Merging보다 다중 LoRA 어댑터 병합에서 간섭을 더 잘 줄이는 수학적 원리(SVD 정렬)와, 언제 머징 대신 Multi-LoRA 서빙을 선택해야 하는지 설명하세요.",
        correct_answer="KnOTS는 LoRA 델타들을 연접해 SVD 공통 좌특이 기저 U로 정렬한 뒤 병합하며, 서로 상충하는 톤/규칙을 가진 다중 테넌트 요구사항에는 머징 대신 Multi-LoRA 동적 라우팅을 써야 한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "어댑터별 저랭크 기저 불일치 문제 지적", "keywords": ["기저", "부분공간", "불일치", "간섭"], "weight": 25},
            {"id": "cp2", "concept": "연접 행렬 SVD를 통한 공통 좌특이 기저 U 정렬", "keywords": ["svd", "특이", "정렬", "공통"], "weight": 30},
            {"id": "cp3", "concept": "정렬된 공간에서 TIES/DARE 적용", "keywords": ["ties", "부호", "병합"], "weight": 20},
            {"id": "cp4", "concept": "상충 도메인에서는 Multi-LoRA 서빙 선택 기준", "keywords": ["multi-lora", "상충", "라우팅", "서빙"], "weight": 25},
        ],
        explanation_ko="KnOTS는 SVD로 각 LoRA 업데이트를 공통 부분공간에 정렬한 뒤 부호 충돌을 제거하며, 상충하는 요구사항은 단일 가중치로 합치지 말고 Multi-LoRA 서빙으로 분리해야 합니다.",
        source_locator="KnOTS (ICLR 2025) Section 3",
        prerequisite_topic_slug="llm-math-foundations",
        commute_compatible=False,
    ),
]

