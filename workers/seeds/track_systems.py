"""Wave 1 Track C — AI Hardware to LLM Serving Systems High-Density Curriculum & Question Bank."""

from __future__ import annotations

from apps.api.services.study_service import EvidenceSeed, QuestionSeed, StudyDocSeed

DOCS: list[StudyDocSeed] = [
    # ==================== Topic 7: gpu-memory-hierarchy-roofline (Lv.2-4) ====================
    StudyDocSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=2,
        title="GPU SM·Tensor Core, SRAM vs HBM 메모리 계층과 Prefill/Decode 병목 구조",
        body_markdown=r"""# GPU 아키텍처 & Roofline 모델 — Lv.2 핵심 구조

## 1. 정량적 문제의식
NVIDIA H100 SXM5 GPU는 **BF16 연산력 989 TFLOPS**라는 압도적 계산 능력을 갖추었지만, HBM3 메모리 대역폭은 **3.35 TB/s**입니다. 두 숫자를 나누면 연산기가 놀지 않기 위해 1바이트를 읽어올 때마다 최소 **295 FLOPs**의 계산을 해야 한다는 결론(**Ridge Point ≈ 295 FLOPs/Byte**)이 나옵니다.
- **Prefill 단계 (프롬프트 2,048토큰 동시 행렬곱)**: 가중치 1번 읽어 2,048개 토큰에 재사용 → 산술 강도 $\approx 2,048$ → **연산 병목(Compute-Bound)**, Tensor Core 가동률 극대화.
- **Decode 단계 (배치 1, 토큰 1개씩 자기회귀 생성)**: 70B BF16 모델 가중치 **140 GB**를 매 토큰마다 HBM에서 몽땅 읽어 고작 1토큰 벡터-행렬곱(GEMV) 수행 → 산술 강도 $\approx \mathbf{1\text{ FLOP/Byte}}$ → **HBM 대역폭 병목(Memory-Bandwidth Bound)**으로 Tensor Core의 **99.6%가 유휴 대기**합니다!

```mermaid
flowchart LR
    HBM["HBM3 (80 GB · 3.35 TB/s · 지연 ~400 cycles)"] -- "TMA / 비동기 타일 로드" --> L2["L2 Cache (50 MB)"]
    L2 --> SRAM["SM Shared Memory / SRAM (228 KB/SM · ~33 TB/s · 지연 ~25 cycles)"]
    SRAM --> REG["Registers & Tensor Core (989 TFLOPS BF16)"]
```

---

## 2. 핵심 오개념 교정 FAQ
- **Q1. "배치 1(단일 사용자)에서 LLM 토큰 생성 속도를 2배 높이려면 GPU TFLOPS가 2배 높은 칩을 쓰면 된다?"**
  - **교정**: **거짓입니다.** 배치 1 Decode는 철저히 HBM 대역폭 병목이므로 TFLOPS가 2배 높아도 HBM 대역폭이 같으면 토큰 생성 속도(tok/s)는 거의 그대로입니다. 속도를 높이려면 **HBM 대역폭이 높은 GPU**, **W4A16/FP8 가중치 양자화(읽는 바이트 2~4배 절감)**, 또는 **Speculative Decoding(가중치 1회 읽기로 여러 토큰 동시 검증)**을 써야 합니다.
""",
        spoken_script_ko=(
            "지피유 아키텍처와 루프라인 모델 레벨 투 구조 해설입니다. "
            "에이치백 지피유의 비에프십육 연산력은 구백팔십구 테라플롭스이지만 에이치비엠 메모리 대역폭은 초당 삼 점 삼오 테라바이트입니다. "
            "이 비율인 리지 포인트가 약 이백구십오이므로, 메모리에서 일 바이트를 읽어올 때 최소 이백구십오 번의 연산을 해야 연산기가 쉬지 않고 돌아갑니다. "
            "입력 프롬프트를 한꺼번에 처리하는 프리필은 가중치를 수천 토큰에 재사용하므로 연산 병목 구간에서 효율적으로 돕니다. "
            "반면 배치 일로 토큰을 한 개씩 뽑는 디코드는 매 토큰마다 백사십 기가바이트 가중치를 다 읽고 연산을 한 번만 하므로, 텐서 코어의 구십구 퍼센트가 노는 메모리 대역폭 병목에 갇힙니다. "
            "그래서 소배치 디코드 가속에는 연산력보다 에이치비엠 대역폭, 가중치 양자화, 투기적 디코딩이 핵심입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Roofline 모델은 하드웨어의 피크 연산 성능과 피크 메모리 대역폭 비율(Ridge Point)을 기준으로 커널의 산술 강도가 연산 병목인지 메모리 대역폭 병목인지 정량 진단한다.",
                source_url="https://dl.acm.org/doi/10.1145/1498765.1498785",
                source_locator="Williams et al. (CACM 2009, Roofline), Section 2, Figure 2",
                experiment_setup="다중 코어·가속기 아키텍처의 산술 강도(FLOP/Byte)별 도달 가능 성능 상한 정식화",
            ),
            EvidenceSeed(
                claim_text="NVIDIA Hopper(H100)는 132개 SM, SM당 228KB SRAM, 3.35 TB/s HBM3, 989 TFLOPS BF16 Tensor Core와 비동기 메모리 전송 엔진(TMA)을 결합한다.",
                source_url="https://resources.nvidia.com/en-us-tensor-core",
                source_locator="NVIDIA H100 Tensor Core Architecture Whitepaper, Section 2 & Table 1",
                experiment_setup="H100 SXM5 공식 하드웨어 스펙 및 FP8/BF16 Transformer Engine 연산량 명세",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=3,
        title="Roofline 산술 강도 수식, 수치 포맷(BF16/FP8/NVFP4) 및 배치 전환점 계산",
        body_markdown=r"""# GPU 아키텍처 & Roofline 모델 — Lv.3 정량 수식 & 시뮬레이터

## 1. 정량적 병목 동기 (`Quantitative Why`)
70B 파라미터 모델($P = 7 \times 10^{10}$, 가중치 바이트 $b_w = 2$ bytes in BF16 → $140\text{ GB}$)의 선형층 Decode 1스텝(배치 크기 $B$)에서:
- **연산량**: $\text{FLOPs} \approx 2 P B$ (FMA 행렬곱 기준, 입력 텐서 shape $X \in \mathbb{R}^{B \times 1 \times d}$, $W \in \mathbb{R}^{d \times d'}$)
- **메모리 전송량**: $\text{Bytes} \approx b_w P + \text{KV Cache Bytes}$ (활성화 $O(Bd)$는 $P$ 대비 미미)
- **산술 강도**: $\mathrm{AI}(B) = \frac{2 P B}{b_w P} = \frac{2 B}{b_w} \text{ FLOPs/Byte}$
  - BF16($b_w = 2$): $\mathrm{AI}(B) = B$. 즉 **H100 Ridge Point(295)에 도달하려면 배치 크기가 최소 $B \approx 295$**여야 합니다!
  - W4A16($b_w = 0.5$): $\mathrm{AI}(B) = 4B$로 메모리 전송량이 4배 줄어 배치 $B=1 \sim 70$ 구간의 토큰 생성 속도가 최대 **3~3.8배 가속**됩니다.

---

## 2. 정밀 수식 및 수치 포맷 비트 구조 (`Exact Mechanics`)
도달 가능한 실효 연산 성능 $P_{\text{attained}}$와 토큰당 이론 하한 지연시간 $T_{\text{step}}$은 다음과 같습니다:
$$P_{\text{attained}}(B) = \min\left(P_{\text{peak}},\; \mathrm{BW}_{\text{HBM}} \cdot \mathrm{AI}(B)\right), \qquad T_{\text{step}}(B) = \max\left(\frac{2 P B}{P_{\text{peak}}},\; \frac{b_w P + \text{KV}_{\text{bytes}}(B, S)}{\mathrm{BW}_{\text{HBM}}}\right)$$
- **부동소수점 포맷 비교 (`Exponent / Mantissa`)**:
  - `FP16` (`1 / 5 / 10`): 최대값 $65,504$로 학습 시 Gradient Overflow 위험(Loss Scaling 필수).
  - `BF16` (`1 / 8 / 7`): `FP32`와 동일한 지수 8비트(최대 $3.4 \times 10^{38}$)로 LLM 학습 표준.
  - `FP8 E4M3` (`1 / 4 / 3`): 정밀도 우선(Forward 가중치·활성화), `E5M2` (`1 / 5 / 2`): 동적 범위 우선(Backward 그래디언트).
  - `NVFP4 / MXFP4`: 16~32개 원소 블록 단위 마이크로 스케일링 지수 공유로 Blackwell 세대 4비트 연산 가속.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
from dataclasses import dataclass


@dataclass
class GPUSpec:
    name: str
    peak_bf16_tflops: float
    peak_fp8_tflops: float
    hbm_bw_tb_s: float
    hbm_capacity_gb: float


H100_SXM = GPUSpec("H100-SXM5-80GB", 989.0, 1979.0, 3.35, 80.0)
B200_SXM = GPUSpec("B200-SXM-192GB", 2250.0, 4500.0, 8.00, 192.0)


def analyze_decode_roofline(
    gpu: GPUSpec,
    params_billion: float,
    weight_bytes: float,          # 2.0 (BF16), 1.0 (FP8), 0.5 (W4)
    compute_precision: str,       # "bf16" | "fp8"
    batch_size: int,
    seq_len: int,
    kv_bytes_per_token: float,    # e.g. GQA-8 8B model ~ 131,072 bytes
    tp_degree: int = 1,
) -> dict[str, object]:
    peak_tflops = (gpu.peak_fp8_tflops if compute_precision == "fp8" else gpu.peak_bf16_tflops) * tp_degree
    total_bw_tb_s = gpu.hbm_bw_tb_s * tp_degree
    ridge_point = (peak_tflops * 1e12) / (total_bw_tb_s * 1e12)

    weights_bytes_total = params_billion * 1e9 * weight_bytes
    kv_bytes_total = batch_size * seq_len * kv_bytes_per_token
    total_mem_bytes = weights_bytes_total + kv_bytes_total
    total_flops = 2.0 * (params_billion * 1e9) * batch_size

    arithmetic_intensity = total_flops / max(1.0, total_mem_bytes)
    t_compute_ms = (total_flops / (peak_tflops * 1e12)) * 1000.0
    t_memory_ms = (total_mem_bytes / (total_bw_tb_s * 1e12)) * 1000.0
    t_step_ms = max(t_compute_ms, t_memory_ms)
    bound = "COMPUTE_BOUND" if t_compute_ms >= t_memory_ms else "MEMORY_BANDWIDTH_BOUND"

    return {
        "gpu": f"{tp_degree}x {gpu.name}",
        "ridge_point_flops_per_byte": round(ridge_point, 1),
        "arithmetic_intensity": round(arithmetic_intensity, 2),
        "bottleneck": bound,
        "t_step_ms": round(t_step_ms, 3),
        "per_user_tok_s": round(1000.0 / max(1e-6, t_step_ms), 1),
        "system_throughput_tok_s": round((batch_size * 1000.0) / max(1e-6, t_step_ms), 1),
        "memory_footprint_gb": round(total_mem_bytes / 1e9, 2),
    }
```

- **Production Mapping**:
  - `PyTorch` (`torch.profiler` + NVIDIA Nsight Compute `ncu`): 실제 커널의 Tensor Core 활용률과 DRAM 대역폭 포화도를 Roofline 차트로 실측합니다.
  - `vLLM` (`--quantization fp8` / `awq_marlin`): Marlin W4A16 커널은 HBM 읽기량을 1/4로 줄여 메모리 병목 구간 디코드 속도를 극대화합니다.

---

## 4. 정밀도·하드웨어 비교표 & When NOT to Use (안티패턴)

| 포맷 | 바이트/파라미터 | 소배치 Decode 속도 이득 | 대배치 Prefill 연산 이득 | 주요 적용처 |
|---|---|---|---|---|
| **BF16** | 2.0 B | 기준 (1.0x) | 기준 (1.0x) | 학습 표준, 정밀도 민감 모델 |
| **W4A16 (AWQ/Marlin)** | 0.5 B | **최대 3.2~3.8x** | **~1.0x (역전 가능)** | 저배치 로컬·엣지·초저지연 서빙 |
| **W8A8 (FP8 Tensor Core)** | 1.0 B | **~1.8~1.9x** | **~1.8~2.0x** | H100/B200 대규모 온라인 프로덕션 서빙 |

### When NOT to Use (안티패턴)
1. **대규모 오프라인 배치 추론(Compute-bound Prefill 비중 90%)에 W4A16 디퀀타이즈 양자화 적용**: W4A16은 연산 전에 BF16으로 매번 복원하므로 연산기 속도는 그대로인 채 디퀀타이즈 오버헤드만 추가되어 오히려 **FP8(W8A8)**보다 느려집니다.
2. **HBM 대역폭·KV 메모리 계산 없이 GPU VRAM 용량(예: 80GB)만 보고 모델이 들어간다고 배포**: 70B 모델 가중치(70GB in FP8)를 80GB GPU 1장에 억지로 넣으면 KV Cache 여유분이 6GB 미만으로 줄어 동시 사용자 2명에서 즉시 OOM·프리엠션이 터집니다.
""",
        spoken_script_ko=(
            "지피유 메모리 계층과 루프라인 모델 레벨 쓰리 정량 계산입니다. "
            "비에프십육 디코드의 산술 강도는 대략 배치 크기와 같으므로, 에이치백의 리지 포인트인 이백구십오에 도달하려면 배치 크기가 삼백 가까이 되어야 연산기가 완전히 바빠집니다. "
            "사비트 가중치 양자화인 더블유포 에이십육은 메모리 읽기량을 사분의 일로 줄여 소배치 디코드 속도를 세 배 이상 높여주지만, 연산 자체는 비에프십육으로 복원해 수행하므로 대배치 프리필 구간에서는 오히려 에프피팔보다 느릴 수 있습니다. "
            "따라서 소배치 초저지연에는 더블유포 에이십육을, 에이치백이나 비이백 기반 대규모 온라인 서빙에는 연산과 대역폭을 모두 두 배 가속하는 네이티브 에프피팔을 선택하는 것이 정석입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Marlin W4A16 커널은 비동기 메모리 파이프라이닝과 레지스터 타일링으로 배치 크기 1~32 메모리 병목 구간에서 이상적 대역폭 한계에 근접한 3.8배 가속을 달성한다.",
                source_url="https://arxiv.org/abs/2408.11743",
                source_locator="Frantar et al. (2024, MARLIN), Section 3-4, Figure 4",
                experiment_setup="A100/H100에서 FP16 GEMM vs INT4-FP16 Marlin 배치 크기별 속도 비교",
            ),
            EvidenceSeed(
                claim_text="DeepSeek-V3는 Fine-grained 타일/블록 단위 FP8 양자화와 높은 정밀도의 누적(FP32 Accumulation)으로 대규모 사전학습에서도 BF16 대비 0.25% 미만의 손실 차이를 입증했다.",
                source_url="https://arxiv.org/abs/2412.19437",
                source_locator="DeepSeek-V3 Technical Report, Section 3.3 (FP8 Mixed Precision Framework), Figure 7",
                experiment_setup="671B MoE 모델 14.8T 토큰 FP8 학습 안정성 검증",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=4,
        title="NVLink vs PCIe/RDMA 인터커넥트 병목과 Tensor/Expert Parallelism 하드웨어 배치",
        body_markdown=r"""# GPU 아키텍처 & Roofline 모델 — Lv.4 인터커넥트 병목 & 병렬화 배치

## 1. 정량적 병목 동기 (`Quantitative Why`)
70B 모델을 8장 GPU로 **Tensor Parallelism (TP=8)** 분할 추론할 때, 레이어당 2회(Attention 출력 + FFN 출력)의 **All-Reduce** 통신이 발생합니다(80레이어 = 토큰당 160회 동기화!).
- **NVLink / NVSwitch (H100 노드 내 900 GB/s 양방향)**: 토큰당 통신 지연이 **~1.5 ms** 수준으로 연산과 균형을 이룹니다.
- **PCIe Gen4/5 (32~64 GB/s) 또는 노드 간 Ethernet/RDMA (50~100 GB/s)**: 대역폭이 **10~20배 느리고 지연이 수십 마이크로초**로 튀어, `TP=16`을 2노드에 걸치는 순간 전체 Decode 시간의 **65% 이상이 네트워크 대기**로 증발합니다.

---

## 2. Ring All-Reduce 및 MoE All-to-All 통신 복잡도 (`Exact Mechanics`)
$N$개 GPU, 메시지 크기 $M$ bytes, 링크 대역폭 $\mathrm{BW}$, 네트워크 레이턴시 $\alpha$에 대해:
$$T_{\text{AllReduce}} = 2(N-1)\alpha + 2\frac{N-1}{N}\frac{M}{\mathrm{BW}}, \qquad T_{\text{MoE-All2All}} \propto \frac{B \cdot S \cdot K \cdot d \cdot b_a}{\mathrm{BW}_{\text{inter-node}}}$$
- **텐서 shape**: 각 토큰 은닉 벡터 $h \in \mathbb{R}^{B \times S \times d}$가 `TP` All-Reduce에서는 매 레이어 동기화되고, `EP(Expert Parallelism)`에서는 Top-$K$ 라우팅된 토큰만 해당 Expert GPU로 Dispatch → Combine 2회 전송됩니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
from dataclasses import dataclass


@dataclass
class InterconnectSpec:
    name: str
    bw_gb_s: float
    latency_us: float


NVLINK_H100 = InterconnectSpec("NVSwitch-H100", 450.0, 2.0)     # unidirectional per GPU
INFINIBAND_400G = InterconnectSpec("IB-NDR-400G", 50.0, 12.0)
PCIE_GEN5 = InterconnectSpec("PCIe-Gen5-x16", 64.0, 8.0)


def estimate_tp_comm_overhead_ms(
    link: InterconnectSpec,
    tp_size: int,
    num_layers: int,
    batch_size: int,
    hidden_dim: int,
    act_bytes: int = 2,
) -> dict[str, float]:
    # Ring All-Reduce communication time for 2 syncs per Transformer layer per decode step.
    if tp_size <= 1:
        return {"comm_ms_per_token": 0.0, "msg_kb": 0.0}
    msg_bytes = batch_size * hidden_dim * act_bytes
    alpha_s = link.latency_us * 1e-6
    bw_bytes_s = link.bw_gb_s * 1e9
    single_allreduce_s = 2.0 * (tp_size - 1) * alpha_s + 2.0 * ((tp_size - 1) / tp_size) * (msg_bytes / bw_bytes_s)
    total_ms = single_allreduce_s * (2 * num_layers) * 1000.0
    return {
        "msg_kb": round(msg_bytes / 1024.0, 2),
        "comm_ms_per_token": round(total_ms, 3),
    }


def recommend_parallelism(
    gpus_per_node: int,
    num_nodes: int,
    has_nvlink: bool,
    is_moe: bool,
) -> str:
    if not has_nvlink and gpus_per_node > 1:
        return "Avoid large TP over PCIe; prefer Pipeline Parallelism (PP) or Data Parallelism (DP) with quantized weights"
    if num_nodes == 1:
        return f"Use intra-node TP={gpus_per_node} over NVLink" + (" + EP within node" if is_moe else "")
    if is_moe:
        return f"Intra-node TP={gpus_per_node} (NVLink) + Inter-node EP/DP over RDMA with DualPipe/comm overlap"
    return f"Intra-node TP={gpus_per_node} (NVLink) + Inter-node PP={num_nodes} (minimal activation traffic)"
```

- **Production Mapping**:
  - `vLLM` / `SGLang` (`--tensor-parallel-size 8 --pipeline-parallel-size 2 --enable-expert-parallel`): `TP`는 반드시 단일 NVLink 노드 안(`<=8`)에 가두고, 노드 경계는 통신량이 적은 `PP`나 `DP+EP`로 넘깁니다.
  - `DeepSpeed` / `PyTorch FSDP`: 통신과 연산을 비동기 스트림으로 겹치는(`overlap_comm=True`, DeepSeek `DualPipe`) 구조가 클러스터 MFU를 결정합니다.

---

## 4. 인터커넥트 & 병렬화 매트릭스 & When NOT to Use (안티패턴)

| 병렬화 축 | 통신 패턴 | 통신 빈도 | 권장 인터커넥트 |
|---|---|---|---|
| **Tensor Parallelism (TP)** | All-Reduce | 레이어당 2회 (극도로 잦음) | **노드 내 NVLink / NVSwitch 필수** |
| **Pipeline Parallelism (PP)** | Point-to-Point | 스테이지 경계 1회 | PCIe / 노드 간 RDMA 허용 |
| **Expert Parallelism (EP)** | All-to-All | MoE 레이어당 2회 | NVLink + 고속 InfiniBand/RoCE RDMA |

### When NOT to Use (안티패턴)
1. **노드 경계를 넘는 `TP=16` 구성 (2노드 × 8GPU)**: 매 토큰마다 160번씩 느린 노드 간 네트워크 All-Reduce 동기화를 기다려 8GPU 단일 노드보다 오히려 지연이 악화될 수 있습니다.
2. **NVLink 없는 소비자용 PCIe 멀티 GPU 서버에서 무리한 TP=4 분산**: 소형 모델은 GPU별 독립 복제본(`DP=4`)으로 띄워 처리량을 4배 선형 확장하는 편이 훨씬 빠릅니다.
""",
        spoken_script_ko=(
            "지피유 인터커넥트와 병렬화 배치 레벨 포입니다. "
            "텐서 병렬화는 트랜스포머 레이어 하나당 두 번씩 올리듀스 동기화를 하므로, 팔십 레이어 모델에서는 토큰 하나를 뽑을 때마다 백육십 번이나 지피유끼리 통신합니다. "
            "이 때문에 텐서 병렬화는 초당 구백 기가바이트 엔브이링크가 연결된 단일 노드 안에서만 써야 하며, 노드 경계를 넘어 티피 십육으로 펼치면 네트워크 대기 시간이 전체 추론의 절반을 넘어서는 치명적 병목이 생깁니다. "
            "노드를 넘나들 때는 통신 횟수가 적은 파이프라인 병렬화나 데이터 병렬화를 쓰고, 엔브이링크가 없는 피씨아이이 멀티 지피유 환경에서는 모델을 쪼개기보다 양자화해 각 지피유에 독립 복제본을 띄우는 것이 훨씬 유리합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Megatron-LM 분석에서 Tensor Parallelism은 고대역폭 노드 내 NVLink에 국한하고 노드 간 확장은 Pipeline/Data Parallelism과 조합할 때 최대 모델 연산 효율(MFU)을 달성한다.",
                source_url="https://arxiv.org/abs/2104.04473",
                source_locator="Narayanan et al. (SC 2021, Megatron-LM 3D Parallelism), Section 3-4, Figure 6",
                experiment_setup="최대 3,072 GPU 클러스터에서 TP/PP/DP 조합별 스케일링 효율 측정",
            ),
            EvidenceSeed(
                claim_text="DeepSeek-V3는 DualPipe 양방향 파이프라인 스케줄링으로 노드 간 MoE All-to-All 통신 시간을 연산 뒤에 거의 완전히 숨겨 통신 오버헤드를 0에 가깝게 낮췄다.",
                source_url="https://arxiv.org/abs/2412.19437",
                source_locator="DeepSeek-V3 Technical Report, Section 3.2 (DualPipe & Cross-Node All-to-All), Figure 5",
                experiment_setup="2,048 H800 GPU 클러스터에서 NVLink-to-IB 4:1 대역폭 비를 활용한 통신-연산 오버랩",
            ),
        ],
    ),
    # ==================== Topic 8: kv-cache-flash-paged-attention (FLAGSHIP Lv.1-5) ====================
    StudyDocSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=1,
        title="KV Cache, FlashAttention, PagedAttention이 LLM 서빙을 구한 이유 — 입문",
        body_markdown=r"""# KV Cache · FlashAttention · PagedAttention — Lv.1 입문

## 1. 한 줄 정의와 정량적 문제의식
LLM 추론과 서빙을 지배하는 3대 시스템 혁신은 모두 **"거대하고 느린 HBM 메모리를 어떻게 덜 읽고, 덜 낭비할 것인가?"**라는 단 하나의 물리적 문제에서 출발합니다.

1. **KV Cache**: 이전 토큰들의 Key·Value를 저장해 두지 않으면 1,000번째 토큰을 생성할 때 앞선 999토큰을 처음부터 다시 계산해야 합니다($O(N^3)$). KV Cache로 연산은 $O(N^2)$로 줄었지만, 이번엔 **메모리 용량이 수십 GB로 폭발**합니다.
2. **FlashAttention**: 표준 어텐션은 길이 $N = 32,768$일 때 거대한 $N \times N$ 어텐션 점수 행렬(**헤드·배치 포함 수십 GB**)을 느린 HBM에 썼다가 다시 읽습니다. FlashAttention은 행렬을 작은 타일로 쪼개 **10배 빠른 GPU 내부 SRAM 안에서 Softmax까지 한 번에 끝내** HBM 왕복을 없앱니다.
3. **PagedAttention & RadixAttention**: 기존 서빙 시스템은 각 요청이 최대 길이(예: 8,192토큰)까지 쓸 줄 알고 **연속 메모리를 미리 통째로 예약**해 실제 메모리의 **60~80%가 빈 공간으로 낭비**되었습니다. OS 가상 메모리처럼 16토큰짜리 작은 페이지(Block)로 잘라 필요할 때만 동적 할당(**PagedAttention**)하고, 공통 시스템 프롬프트 블록을 트리 형태로 공유(**RadixAttention**)하면 동시 처리량이 **2~4배** 뛰어오릅니다.

```mermaid
flowchart LR
    P1["표준 어텐션: N×N 행렬 HBM 왕복 병목"] -- "SRAM 타일링 + Online Softmax" --> FA["FlashAttention (정확도 무손실 · 2~4배 가속)"]
    P2["정적 연속 KV 예약: 60~80% 메모리 단편화"] -- "가상 페이지 블록 테이블" --> PA["PagedAttention (단편화 <4%)"]
    PA -- "공통 프리픽스 LRU 트리 공유" --> RA["RadixAttention / Prefix Cache (TTFT 대폭 절감)"]
```
""",
        spoken_script_ko=(
            "케이브이 캐시와 플래시 어텐션, 페이지드 어텐션 레벨 원 입문입니다. "
            "이 세 기술은 모두 느린 에이치비엠 메모리를 어떻게 덜 오가고 덜 낭비할 것인가라는 한 가지 물리적 질문에서 출발합니다. "
            "먼저 케이브이 캐시는 과거 토큰의 키와 밸류를 저장해 중복 계산을 없애지만, 대화가 길어지면 메모리가 수십 기가바이트로 불어납니다. "
            "플래시 어텐션은 거대한 어텐션 점수 행렬을 느린 에이치비엠에 저장하지 않고, 작은 조각으로 쪼개 열 배 빠른 칩 내부 에스램 안에서 계산을 끝내어 정확도 손실 없이 속도를 몇 배나 끌어올립니다. "
            "마지막으로 페이지드 어텐션은 운영체제의 가상 메모리처럼 케이브이 캐시를 작은 블록 단위로 쪼개 동적 할당함으로써 육십에서 팔십 퍼센트에 달하던 메모리 낭비를 사 퍼센트 미만으로 없애고, "
            "라딕스 어텐션은 여러 요청이 공유하는 시스템 프롬프트 블록을 재사용해 서빙 처리량을 획기적으로 높입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="기존 LLM 서빙 시스템의 정적 연속 KV Cache 할당은 내부·외부 단편화로 인해 실제 KV 메모리의 60~80%를 낭비하며, PagedAttention은 이를 4% 미만으로 줄여 2~4배 높은 처리량을 달성한다.",
                source_url="https://arxiv.org/abs/2309.06180",
                source_locator="Kwon et al. (SOSP 2023, vLLM / PagedAttention), Section 2 & Figure 2-3",
                experiment_setup="13B/65B 모델 ShareGPT/Alpaca 트레이스에서 FasterTransformer/Orca 대비 메모리 낭비율 및 처리량 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=2,
        title="SRAM 타일링, 블록 테이블 매핑 및 Radix 트리 프리픽스 공유 구조",
        body_markdown=r"""# KV Cache · FlashAttention · PagedAttention — Lv.2 내부 동작 구조

## 1. 정량적 메모리 비교
Llama-3-8B (32레이어, GQA 8 KV헤드, 헤드 차원 128, BF16)에서 토큰 1개당 KV Cache 크기는:
$$2 \text{ (K,V)} \times 32 \times 8 \times 128 \times 2\text{ bytes} = \mathbf{131,072\text{ bytes} = 128\text{ KiB/token}}$$
- 8,192토큰 요청 1건 = **1.0 GiB**. 정적 최대 길이 예약 시 평균 응답이 512토큰이어도 1.0 GiB를 통째로 묶어두어 **93.7% 낭비** 발생.
- **PagedAttention (`block_size = 16`)**: 16토큰 = **2 MiB** 블록 단위로 물리 HBM에 비연속 할당하고, 논리 블록 번호를 물리 블록 번호로 매핑하는 `Block Table`만 유지해 마지막 블록 일부(평균 8토큰 = 1 MiB)만 낭비합니다.

```mermaid
flowchart TD
    REQ1["요청 1: [System Prompt 512 tok] + [User A 64 tok]"] --> TREE["Radix Prefix Tree"]
    REQ2["요청 2: [System Prompt 512 tok] + [User B 48 tok]"] --> TREE
    TREE --> B0["공유 물리 블록 #0~#31 (System Prompt KV, RefCount=2)"]
    TREE --> B1["전용 물리 블록 #40~#43 (User A)"]
    TREE --> B2["전용 물리 블록 #51~#53 (User B)"]
```

---

## 2. 핵심 오개념 교정 FAQ
- **Q1. "FlashAttention은 어텐션 복잡도를 $O(N^2)$에서 $O(N)$으로 근사하여 속도를 높인다?"**
  - **교정**: **완전히 틀린 오해입니다!** FlashAttention은 근사가 아니라 표준 Softmax Attention과 수학적으로 **100% 동일한 정확한(Exact) 결과**를 계산하며 FLOPs는 여전히 $O(N^2 d)$입니다(오히려 Backward 재계산 때문에 FLOPs가 약간 늘어납니다). 그럼에도 수 배 빠른 이유는 느린 **HBM 메모리 읽기/쓰기(I/O)만 $O(N^2)$에서 $O(N^2 d^2 M^{-1})$로 극단적으로 줄였기 때문**입니다.
- **Q2. "PagedAttention은 물리 메모리가 흩어져 있으니 Copy-on-Write나 Beam Search에 불리하다?"**
  - **교정**: 오히려 정반대입니다! 동일한 프롬프트나 Beam 후보들이 물리 블록을 `ref_count > 1`로 공유하다가 토큰이 갈라지는 마지막 블록만 **Copy-on-Write**로 복사하므로 병렬 샘플링·Beam Search 메모리를 최대 **55% 절감**합니다.
""",
        spoken_script_ko=(
            "케이브이 캐시와 플래시 어텐션, 페이지드 어텐션 레벨 투 내부 구조 해설입니다. "
            "팔 빌리언 지큐에이 모델에서 토큰 하나당 케이브이 캐시는 백이십팔 킬로바이트이며, 팔천 토큰 요청 하나가 일 기가바이트를 차지합니다. "
            "페이지드 어텐션은 이를 십육 토큰짜리 이 메가바이트 블록으로 쪼개어 논리 블록 테이블로 물리 메모리에 매핑하므로, 비연속 빈 공간에도 쏙쏙 채워 넣고 공용 시스템 프롬프트는 참조 카운트로 안전하게 공유합니다. "
            "가장 흔한 오해는 플래시 어텐션이 어텐션 연산량을 엔 제곱에서 엔으로 근사한다는 것인데, 이는 틀렸습니다. "
            "플래시 어텐션은 근사 없이 정확히 같은 엔 제곱 연산을 수행하되, 느린 에이치비엠 왕복 횟수만 획기적으로 줄여서 압도적인 속도 향상을 이끌어 냅니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="FlashAttention은 근사 없는 정확한(Exact) Attention 출력을 생성하면서 HBM 메모리 접근 횟수를 O(N^2)에서 O(N^2 d^2 / M)으로 줄여 IO-Aware 가속을 달성한다.",
                source_url="https://arxiv.org/abs/2205.14135",
                source_locator="Dao et al. (NeurIPS 2022, FlashAttention), Section 3.1-3.2, Theorem 2",
                experiment_setup="GPT-2 및 장문 시퀀스(N=1K~16K)에서 표준 PyTorch Attention 대비 HBM R/W 및 벽시계 시간 비교",
            ),
            EvidenceSeed(
                claim_text="RadixAttention은 KV Cache 블록을 기수 트리(Radix Tree)와 LRU 제거 정책으로 관리하여 멀티턴 대화, Few-shot, Tree-of-Thought 간 프리픽스 KV를 자동 재사용한다.",
                source_url="https://arxiv.org/abs/2312.07104",
                source_locator="Zheng et al. (NeurIPS 2024, SGLang), Section 3 (RadixAttention), Figure 3",
                experiment_setup="멀티턴 에이전트·Few-shot 벤치마크에서 vLLM(캐시 미적용) 대비 최대 5배 처리량 향상",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=3,
        title="Online Softmax 타일링 FlashAttention 수식 및 Paged/Radix 블록 관리자 구현",
        body_markdown=r"""# KV Cache · FlashAttention · PagedAttention — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
시퀀스 길이 $N = 16,384$, 헤드 수 $H = 32$, 헤드 차원 $d = 128$, BF16(2B)에서 표준 어텐션이 HBM에 쓰고 읽는 중간 점수 행렬 $S = QK^T, P = \mathrm{softmax}(S) \in \mathbb{R}^{H \times N \times N}$의 크기는:
$$32 \times 16,384^2 \times 2\text{ bytes} = \mathbf{17.18\text{ GB}}$$
(배치 1, 단일 레이어 기준!). 반면 FlashAttention은 SRAM($M \approx 200\text{ KB}$)에 $B_r \times B_c = 128 \times 128$ 타일만 올려 계산하므로 HBM에 $S, P$를 단 1바이트도 쓰지 않아 **메모리 사용량 $O(N^2) \to O(N)$**, **HBM I/O $\approx 9\times$ 절감**을 달성합니다.

---

## 2. Online Softmax 재스케일링 수식 & 텐서 Shape (`Exact Mechanics`)
입력 $Q, K, V \in \mathbb{R}^{N \times d}$를 행 블록 $Q_i \in \mathbb{R}^{B_r \times d}$와 열 블록 $K_j, V_j \in \mathbb{R}^{B_c \times d}$로 분할합니다. 각 타일 $j$의 로컬 점수 $S_{ij} = Q_i K_j^T / \sqrt{d} \in \mathbb{R}^{B_r \times B_c}$에 대해 running 최댓값 $m \in \mathbb{R}^{B_r}$와 분모 합 $\ell \in \mathbb{R}^{B_r}$, 비정규화 출력 누적기 $\tilde{O} \in \mathbb{R}^{B_r \times d}$를 Online Softmax로 갱신합니다:
$$m_{\text{new}} = \max(m_{\text{old}}, \tilde{m}_{ij}), \quad \tilde{P}_{ij} = \exp(S_{ij} - m_{\text{new}})$$
$$\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + \mathrm{rowsum}(\tilde{P}_{ij}), \quad \tilde{O}_{\text{new}} = \mathrm{diag}(e^{m_{\text{old}} - m_{\text{new}}})\tilde{O}_{\text{old}} + \tilde{P}_{ij} V_j$$
모든 블록 $j$를 순회한 뒤 마지막에 단 한 번 $O_i = \mathrm{diag}(\ell_{\text{final}})^{-1} \tilde{O}_{\text{final}}$로 나누면 전체 Softmax Attention과 **비트 수준으로 일치(Exact)**합니다.
- **Paged KV 물리 텐서 shape**: `kv_pool` $\in \mathbb{R}^{2 \times N_{\text{blocks}} \times \text{block\_size} \times H_{kv} \times d_h}$.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
from collections import OrderedDict
import torch


def flash_attention_tiled_forward(
    q: torch.Tensor,  # [N, d]
    k: torch.Tensor,  # [N, d]
    v: torch.Tensor,  # [N, d]
    br: int = 32,
    bc: int = 32,
    causal: bool = True,
) -> torch.Tensor:
    # Exact FlashAttention-2 style tiled forward using Online Softmax rescaling.
    n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = torch.zeros_like(q)

    for i_start in range(0, n, br):
        i_end = min(n, i_start + br)
        qi = q[i_start:i_end]  # [Br, d]
        rows = i_end - i_start
        m_i = torch.full((rows, 1), -float("inf"), device=q.device, dtype=q.dtype)
        l_i = torch.zeros((rows, 1), device=q.device, dtype=q.dtype)
        acc = torch.zeros((rows, d), device=q.device, dtype=q.dtype)

        j_limit = i_end if causal else n
        for j_start in range(0, j_limit, bc):
            j_end = min(n, j_start + bc)
            kj = k[j_start:j_end]  # [Bc, d]
            vj = v[j_start:j_end]  # [Bc, d]
            s_ij = (qi @ kj.T) * scale  # [Br, Bc]

            if causal and j_end > i_start:
                row_idx = torch.arange(i_start, i_end, device=q.device).unsqueeze(1)
                col_idx = torch.arange(j_start, j_end, device=q.device).unsqueeze(0)
                s_ij = s_ij.masked_fill(col_idx > row_idx, -float("inf"))

            m_tile = s_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_tile)
            alpha = torch.exp(m_i - m_new)
            p_tilde = torch.exp(s_ij - m_new)
            l_i = alpha * l_i + p_tilde.sum(dim=-1, keepdim=True)
            acc = alpha * acc + (p_tilde @ vj)
            m_i = m_new

        out[i_start:i_end] = acc / l_i
    return out


class PagedPrefixBlockManager:
    # Minimal PagedAttention + Prefix Cache block allocator with LRU eviction.

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        self.block_size = block_size
        self.free_blocks: list[int] = list(range(num_blocks))
        self.cached_prefix: OrderedDict[tuple[int, ...], int] = OrderedDict()
        self.ref_counts: dict[int, int] = {}

    def allocate_sequence(self, token_ids: list[int]) -> tuple[list[int], int]:
        block_table: list[int] = []
        cache_hits = 0
        prefix_key: list[int] = []
        prefix_alive = True

        for start in range(0, len(token_ids), self.block_size):
            chunk = token_ids[start : start + self.block_size]
            is_full = len(chunk) == self.block_size
            prefix_key.extend(chunk)
            key_tuple = tuple(prefix_key)

            if prefix_alive and is_full and key_tuple in self.cached_prefix:
                phys_id = self.cached_prefix[key_tuple]
                self.cached_prefix.move_to_end(key_tuple)
                self.ref_counts[phys_id] = self.ref_counts.get(phys_id, 0) + 1
                block_table.append(phys_id)
                cache_hits += self.block_size
                continue

            prefix_alive = False
            phys_id = self._pop_or_evict_block()
            self.ref_counts[phys_id] = 1
            block_table.append(phys_id)
            if is_full:
                self.cached_prefix[key_tuple] = phys_id
        return block_table, cache_hits

    def _pop_or_evict_block(self) -> int:
        if self.free_blocks:
            return self.free_blocks.pop()
        for key, phys_id in list(self.cached_prefix.items()):
            if self.ref_counts.get(phys_id, 0) == 0:
                del self.cached_prefix[key]
                return phys_id
        raise MemoryError("KV Cache OOM: trigger preemption / recomputation.")
```

- **Production Mapping**:
  - `PyTorch` (`F.scaled_dot_product_attention`) & `FlashAttention` (`flash_attn_varlen_func`) & `Triton` Fused Attention 커널: 위 이중 루프를 GPU Threadblock / Warp 단위로 병렬 매핑합니다.
  - `vLLM` (`--enable-prefix-caching`, `BlockSpaceManager` / `KVCacheManager`) & `SGLang` (`RadixCache`): 위 `PagedPrefixBlockManager`의 참조 카운트 및 LRU 축출 구조가 프로덕션 엔진의 핵심입니다.

---

## 4. 비교 매트릭스 & When NOT to Use (안티패턴)

| 기법 | HBM 메모리 복잡도 | HBM I/O | 정확도 손실 | 핵심 해결 병목 |
|---|---|---|---|---|
| **표준 Eager Attention** | $O(N^2)$ | $O(N^2)$ | 0 | 구현 단순(소형 디버깅용) |
| **FlashAttention-2/3** | **$O(N)$** | **$O(N^2 d^2 / M)$** | **0 (Exact)** | 어텐션 중간 행렬 HBM 왕복 |
| **Paged + RadixAttention** | 물리 단편화 `<4%` | 프리픽스 히트 시 Prefill 생략 | **0 (Exact)** | 동시 배치 KV 메모리 낭비 및 반복 프롬프트 |

### When NOT to Use (안티패턴)
1. **임의의 비정형 Custom Attention Mask(예: 요소별 랜덤 부동소수점 바이어스 행렬)를 `FlashAttention`에 직접 넣으려 하는 것**: FlashAttention 커널은 인과 마스크·슬라이딩 윈도우 등 구조적 마스크에 최적화되어 있어 거대한 밀집 바이어스 행렬을 넘기면 즉시 느린 수학 경로(Math fallback)로 떨어집니다(`FlexAttention` 검토 필요).
2. **`block_size`를 256 이상으로 과도하게 크게 설정**: 블록 크기가 너무 크면 요청 말단 내부 단편화(평균 `block_size/2` 토큰 낭비)가 커지고 Prefix Cache 매칭 경계가 거칠어져 캐시 적중률이 떨어집니다(실무 표준은 `16` 또는 `32`).
""",
        spoken_script_ko=(
            "케이브이 캐시와 플래시 어텐션 레벨 쓰리 핵심 수식과 구현입니다. "
            "시퀀스 길이 만 육천에서 표준 어텐션은 중간 점수 행렬만으로 단일 레이어에 십칠 기가바이트를 에이치비엠에 썼다 읽지만, "
            "플래시 어텐션은 쿼리와 키밸류를 작은 타일로 나누어 온라인 소프트맥스 방식으로 현재 최댓값과 분모 합을 실시간 보정하며 에스램 안에서 누적합니다. "
            "모든 블록을 돌고 마지막에 딱 한 번만 분모로 나누기 때문에 표준 어텐션과 완전히 동일한 정확한 결과를 얻으면서 메모리 복잡도를 엔 제곱에서 엔으로 낮춥니다. "
            "페이지드 프리픽스 블록 관리자는 십육 토큰 단위로 물리 블록을 할당하고, 프리픽스 해시가 일치하는 블록은 참조 카운트만 올려 즉시 재사용하며, 메모리가 부족할 때는 참조 카운트가 영인 오래된 캐시부터 엘알유 정책으로 회수합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="FlashAttention-2는 시퀀스 길이 축 병렬화 강화와 비-행렬곱(non-matmul) 연산 감소, Warp 간 작업 분할 최적화로 FlashAttention-1 대비 약 2배 가속(A100 피크의 73%)을 달성했다.",
                source_url="https://arxiv.org/abs/2307.08691",
                source_locator="Dao (ICLR 2024, FlashAttention-2), Section 3.1-3.3, Algorithm 1",
                experiment_setup="A100/H100에서 시퀀스 길이 512~16K forward+backward TFLOPS/s 실측",
            ),
            EvidenceSeed(
                claim_text="FlashAttention-3는 Hopper GPU의 WGMMA·TMA 비동기 실행과 Warp Specialization, 블록 단위 FP8 인코히런트 처리를 결합해 H100 FP16 740 TFLOPS, FP8 1.2 PFLOPS에 도달했다.",
                source_url="https://arxiv.org/abs/2407.08608",
                source_locator="Shah et al. (NeurIPS 2024, FlashAttention-3), Section 3, Figure 2-3",
                experiment_setup="H100 SXM5에서 FlashAttention-2 대비 FP16 1.5~2.0배 가속 및 FP8 수치 오차 2.6배 감소",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=4,
        title="KV Cache FP8/INT4 양자화, CPU/SSD 오프로딩 및 FlashDecoding 분할 병렬화",
        body_markdown=r"""# KV Cache · FlashAttention · PagedAttention — Lv.4 장문 Decode 최적화 & KV 양자화

## 1. 정량적 병목 동기 (`Quantitative Why`)
배치 크기 $B = 1$, 컨텍스트 길이 $N = 128,000$인 Decode 스텝에서 Query 길이는 고작 **1**입니다.
- 일반 FlashAttention-2는 Query 행($N_q$) 축으로 스레드블록을 분할하므로 $N_q = 1$일 때 **H100의 132개 SM 중 겨우 8~32개(KV 헤드 수만큼)만 동작하고 나머지 75% 이상의 SM이 완전히 놀게 됩니다!**
- **FlashDecoding**은 긴 KV 시퀀스 축($N_{kv}$)을 여러 스플릿(Split-K)으로 쪼개 모든 SM에 병렬 분배한 뒤 마지막에 Online Softmax 공식으로 리덕션하여 장문 Decode 어텐션을 **3~8배 가속**합니다.
- 동시에 **KV Cache FP8 (`--kv-cache-dtype fp8`)** 양자화를 적용하면 KV 메모리 용량과 HBM 읽기 대역폭을 즉시 **50% 절감**해 동시 배치 용량을 2배로 확장합니다.

---

## 2. FlashDecoding Split-K 리덕션 수식 (`Exact Mechanics`)
KV 시퀀스 $[1, N_{kv}]$를 $P$개의 스플릿으로 나누어 각 스플릿 $p$가 독립적으로 부분 결과 $(O^{(p)}, m^{(p)}, \ell^{(p)})$를 계산합니다(텐서 shape: $O^{(p)} \in \mathbb{R}^{B \times H \times P \times d}$, $m^{(p)}, \ell^{(p)} \in \mathbb{R}^{B \times H \times P}$). 최종 병합:
$$m_{\text{glob}} = \max_{p=1..P} m^{(p)}, \quad w^{(p)} = e^{m^{(p)} - m_{\text{glob}}} \ell^{(p)}, \quad O_{\text{final}} = \frac{\sum_{p=1}^P w^{(p)} O^{(p)}}{\sum_{p=1}^P w^{(p)}}$$
- **KV Cache 채널별 이상치 주의(KIVI/FP8)**: Key 텐서는 특정 **채널(Feature dimension)**에 큰 이상치가 집중되고 Value 텐서는 **토큰(Token dimension)** 방향 분산이 크므로, 비대칭 저비트(INT4/2) 양자화 시 Key는 Per-channel, Value는 Per-token 축으로 스케일을 분리해야 정확도 손실을 최소화할 수 있습니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
import torch


def flash_decoding_split_k(
    q: torch.Tensor,   # [1, d] single decode token
    k: torch.Tensor,   # [N_kv, d] long context KV cache
    v: torch.Tensor,   # [N_kv, d]
    num_splits: int = 8,
) -> torch.Tensor:
    # Split-K parallel decode attention with exact log-sum-exp reduction.
    n_kv, d = k.shape
    scale = 1.0 / math.sqrt(d)
    chunk_size = math.ceil(n_kv / num_splits)

    split_outs: list[torch.Tensor] = []
    split_m: list[torch.Tensor] = []
    split_l: list[torch.Tensor] = []

    for s in range(0, n_kv, chunk_size):
        kp = k[s : s + chunk_size]  # [Lp, d]
        vp = v[s : s + chunk_size]
        scores = (q @ kp.T) * scale  # [1, Lp]
        m_p = scores.max(dim=-1, keepdim=True).values
        exps = torch.exp(scores - m_p)
        l_p = exps.sum(dim=-1, keepdim=True)
        o_p = (exps @ vp) / l_p
        split_outs.append(o_p)
        split_m.append(m_p)
        split_l.append(l_p)

    m_stack = torch.stack(split_m, dim=0)    # [P, 1, 1]
    l_stack = torch.stack(split_l, dim=0)    # [P, 1, 1]
    o_stack = torch.stack(split_outs, dim=0) # [P, 1, d]

    m_glob = m_stack.max(dim=0, keepdim=True).values
    weights = torch.exp(m_stack - m_glob) * l_stack
    return (weights * o_stack).sum(dim=0) / weights.sum(dim=0)


def quantize_kv_fp8_simulated(tensor: torch.Tensor, axis: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    # Symmetric per-axis scale quantization simulating E4M3 range (max=448).
    abs_max = tensor.abs().amax(dim=axis, keepdim=True).clamp_min(1e-6)
    scale = abs_max / 448.0
    q_val = torch.clamp(torch.round(tensor / scale), -448.0, 448.0)
    return q_val, scale
```

- **Production Mapping**:
  - `FlashAttention` (`flash_attn_with_kvcache`) & `FlashInfer` (`BatchDecodeWithPagedKVCacheWrapper`): vLLM과 SGLang이 내부적으로 Split-K FlashDecoding과 Paged KV FP8(`--kv-cache-dtype fp8_e4m3`)를 자동 선택합니다.
  - `LMCache` / `Mooncake` KV 오프로딩: HBM에서 밀려난 자주 쓰는 시스템 프리픽스 KV를 호스트 DRAM/NVMe로 오프로딩해 재계산(Prefill) 대신 PCIe 전송으로 복원합니다.

---

## 4. KV 최적화 비교표 & When NOT to Use (안티패턴)

| 기법 | 메모리 절감 | 장문 Decode 속도 | 정확도 영향 | 도입 난이도 |
|---|---|---|---|---|
| **FlashDecoding (Split-K)** | 0% | **3~8배 가속 (소배치 장문)** | **0 (Exact)** | 낮음 (기본 활성화) |
| **FP8 E4M3 KV Cache** | **50%** | **~1.5~1.8x (대역폭 절감)** | 극소 (`<0.2%` 열화) | 낮음 (`vLLM` 플래그 1줄) |
| **INT2/INT4 KV (KIVI 등)** | **75~87%** | 높음 | 중간 (정밀 숫자·니들 민감) | 높음 (캘리브레이션 필요) |

### When NOT to Use (안티패턴)
1. **PCIe 대역폭이 느린 환경에서 짧은 프롬프트(512토큰)의 KV Cache를 CPU DRAM/SSD로 오프로딩**: 호스트에서 KV를 PCIe로 전송하는 시간이 GPU에서 512토큰을 새로 Prefill하는 시간보다 더 오래 걸려 오히려 TTFT가 악화됩니다.
2. **정밀한 장문 코드·수학 숫자 추출 태스크에 캘리브레이션 없는 2-bit KV 양자화 적용**: 희소 어텐션 피크가 무너져 Needle-in-a-Haystack 정확도가 급락합니다.
""",
        spoken_script_ko=(
            "케이브이 캐시와 플래시 어텐션 레벨 포, 장문 디코드 가속과 케이브이 양자화입니다. "
            "십이만 팔천 토큰 문맥에서 배치 일로 토큰 하나를 생성할 때, 일반 플래시 어텐션은 쿼리 길이가 일이라 지피유 에스엠의 칠십오 퍼센트가 놀게 됩니다. "
            "플래시 디코딩은 긴 케이브이 시퀀스를 여러 조각으로 쪼개 모든 에스엠에 병렬 배분한 뒤 마지막에 온라인 소프트맥스로 합쳐 디코드 어텐션을 최대 여덟 배 가속합니다. "
            "여기에 케이브이 캐시를 에프피팔로 양자화하면 메모리와 대역폭 부담이 절반으로 줄어들어 동시 배치 용량이 두 배로 늘어납니다. "
            "단, 오백 토큰처럼 짧은 프롬프트의 케이브이를 시피유나 에스에스디로 오프로딩하면 피씨아이이 전송 시간이 재계산 시간보다 더 길어지는 역효과가 나므로 장문 프리픽스에만 선별 적용해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="FlashDecoding은 긴 시퀀스 길이 축(Split-K)으로 병렬화를 확장하고 최종 리덕션 단계를 추가해 소배치 장문 디코드에서 최대 8배의 속도 향상을 달성했다.",
                source_url="https://crfm.stanford.edu/2023/10/12/flashdecoding.html",
                source_locator="Dao et al. (2023, Flash-Decoding for Long-Context Inference), Method & Benchmarks",
                experiment_setup="A100에서 CodeLlama-34B 컨텍스트 64K 디코드 지연시간 비교",
            ),
            EvidenceSeed(
                claim_text="KIVI는 Key 캐시의 채널별 이상치와 Value 캐시의 토큰별 분포 차이를 규명하고 비대칭 Per-channel Key / Per-token Value 양자화로 2-bit KV 압축의 정확도 손실을 크게 줄였다.",
                source_url="https://arxiv.org/abs/2402.02750",
                source_locator="Liu et al. (ICML 2024, KIVI), Section 3.1, Figure 2",
                experiment_setup="Llama-2/Mistral 2-bit KV 양자화에서 메모리 2.6배 절감 및 최대 4배 배치 크기 확대",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=5,
        title="FlashAttention-3/Blackwell 커널 혁신과 학습형 희소 어텐션(NSA/MoBA) 연구 경계",
        body_markdown=r"""# KV Cache · FlashAttention · PagedAttention — Lv.5 연구·커널 프론티어

## 1. 정량적 병목 동기 (`Quantitative Why`)
FlashAttention-2는 A100에서는 피크 연산의 **73%**에 도달했지만, H100(989 TFLOPS)에 그대로 올렸을 때는 **35%(~350 TFLOPS)**로 효율이 반토막 났습니다. 원인은 H100의 비동기 텐서 복사(`TMA`)와 비동기 행렬곱(`WGMMA`)을 활용하지 못해 **GEMM 연산과 Softmax 지수 연산(SFU)이 직렬 대기**했기 때문입니다.
또한 1M 토큰 Prefill에서는 FlashAttention-3로 HBM I/O를 줄여도 $O(N^2)$ 연산 자체가 **수십 초**가 걸리므로, 2025년 이후 연구는 **하드웨어 정렬된 학습형 블록 희소 어텐션(NSA, MoBA)**으로 패러다임이 이동하고 있습니다.

---

## 2. Warp Specialization 파이프라이닝 & NSA 3-경로 수식 (`Exact Mechanics`)
- **FlashAttention-3 비동기 파이프라인**: SM 내 Warp들을 `Producer Warp(TMA로 다음 타일 비동기 프리페치)`와 `Consumer Warp(WGMMA 연산과 이전 타일 Softmax 동시 오버랩)`으로 특화(**Warp Specialization**)하여 SFU 지연을 완전히 숨깁니다.
- **Native Sparse Attention (NSA)**는 토큰 $q_t \in \mathbb{R}^{d}$에 대해 3개 병렬 어텐션 경로를 학습 가능한 게이트 $g_t^c \in [0, 1]$로 결합합니다:
$$o_t = g_t^{\text{cmp}} \mathrm{Attn}(q_t, \tilde{K}_t^{\text{cmp}}, \tilde{V}_t^{\text{cmp}}) + g_t^{\text{slc}} \mathrm{Attn}(q_t, \tilde{K}_t^{\text{slc}}, \tilde{V}_t^{\text{slc}}) + g_t^{\text{win}} \mathrm{Attn}(q_t, K_{t-w:t}, V_{t-w:t})$$
  - ① `cmp`: 블록 압축 전역 요약, ② `slc`: GQA 그룹 공유 Top-$k$ 중요 블록 선택(하드웨어 타일 정렬로 실제 GPU 속도 달성!), ③ `win`: 최근 $w$토큰 국소 슬라이딩 윈도우.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
import math
import torch
import torch.nn.functional as F


def nsa_block_sparse_attention_demo(
    q: torch.Tensor,          # [1, H, d] single query across H grouped heads
    k: torch.Tensor,          # [N, d] shared KV head for the GQA group
    v: torch.Tensor,          # [N, d]
    block_size: int = 32,
    top_k_blocks: int = 4,
    local_window: int = 64,
) -> dict[str, object]:
    # Minimal hardware-aligned 3-branch NSA prototype (compress + top-k block select + local window).
    n, d = k.shape
    scale = 1.0 / math.sqrt(d)
    num_blocks = n // block_size
    k_blocks = k[: num_blocks * block_size].view(num_blocks, block_size, d)
    v_blocks = v[: num_blocks * block_size].view(num_blocks, block_size, d)

    # Branch 1: Coarse compressed block representations (mean pool surrogate for learned MLP)
    k_cmp = k_blocks.mean(dim=1)  # [num_blocks, d]
    v_cmp = v_blocks.mean(dim=1)
    cmp_scores = (q.squeeze(0) @ k_cmp.T) * scale  # [H, num_blocks]
    cmp_probs = F.softmax(cmp_scores, dim=-1)
    out_cmp = cmp_probs @ v_cmp  # [H, d]

    # Branch 2: Group-shared block importance -> top-k contiguous block selection (hardware-aligned!)
    group_importance = cmp_probs.sum(dim=0)  # [num_blocks]
    sel_idx = torch.topk(group_importance, k=min(top_k_blocks, num_blocks)).indices
    k_slc = k_blocks[sel_idx].reshape(-1, d)  # [top_k * block_size, d]
    v_slc = v_blocks[sel_idx].reshape(-1, d)
    out_slc = F.softmax((q.squeeze(0) @ k_slc.T) * scale, dim=-1) @ v_slc

    # Branch 3: Sliding local window
    k_win = k[-local_window:]
    v_win = v[-local_window:]
    out_win = F.softmax((q.squeeze(0) @ k_win.T) * scale, dim=-1) @ v_win

    out_combined = (out_cmp + out_slc + out_win) / 3.0
    effective_kv_read = num_blocks + k_slc.shape[0] + k_win.shape[0]
    return {
        "output_shape": list(out_combined.shape),
        "dense_kv_tokens": n,
        "nsa_kv_tokens_read": effective_kv_read,
        "io_reduction_x": round(n / max(1, effective_kv_read), 2),
    }
```

- **Production Mapping**:
  - `Triton` / `FlashAttention-3` / `PyTorch FlexAttention`: 블록 희소 마스크(`BlockMask`)를 컴파일러가 SRAM 타일 스킵 코드로 자동 낮춰주어 수작업 CUDA 없이도 희소 어텐션의 실제 속도 향상을 검증할 수 있습니다.

---

## 4. 연구 비교표 & When NOT to Use (안티패턴)

| 희소/하드웨어 접근 | 학습 시 적용 | 실제 GPU 속도 향상 | 주요 한계 |
|---|---|---|---|
| **사후(Post-hoc) 토큰 축출 (H2O 등)** | 불가 (추론 전용) | 중간 (KV 메모리 절감) | 학습-추론 불일치로 장문 니들 손실 |
| **FlashAttention-3 (Dense Exact)** | 가능 | **최상 (64K 이하 표준)** | 256K~1M에서 $O(N^2)$ FLOPs 벽 |
| **NSA / MoBA (학습형 블록 희소)** | **End-to-End 가능** | **최상 (64K~1M 6~11배 가속)** | 사전학습/장문 적응부터 구조 반영 필요 |

### When NOT to Use (안티패턴)
1. **비연속 개별 토큰 단위 희소 마스크(Unstructured Sparsity)로 GPU 가속 기대**: Tensor Core는 연속 블록(예: 64×64) 타일 연산을 요구하므로, 90% 토큰을 불규칙하게 버려도 실제 HBM/SRAM 병목이 풀리지 않아 Dense FlashAttention보다 오히려 느려집니다.
2. **추론 전용 KV Eviction(토큰 영구 삭제)을 멀티턴 에이전트에 무분별 적용**: 앞 턴에서 일시적으로 어텐션이 낮았던 핵심 변수 정의가 삭제되어 뒷 턴에서 복구 불가능한 환각을 일으킵니다.
""",
        spoken_script_ko=(
            "케이브이 캐시와 플래시 어텐션 레벨 파이브 최신 커널과 희소 어텐션 연구입니다. "
            "플래시 어텐션 투가 에이치백 지피유에서 효율이 삼십오 퍼센트로 떨어진 이유는 연산과 소프트맥스가 직렬로 기다렸기 때문이며, "
            "플래시 어텐션 쓰리는 워프 특화 파이프라이닝으로 메모리 복사와 행렬곱, 소프트맥스를 완벽히 겹쳐 효율을 두 배 끌어올렸습니다. "
            "나아가 백만 토큰 시대에는 정확한 어텐션도 엔 제곱 연산량 벽에 부딪히므로, 엔에스에이나 모바처럼 지피유 텐서 코어 블록 크기에 딱 맞춰 설계된 학습형 블록 희소 어텐션이 핵심 프론티어로 부상했습니다. "
            "중요한 교훈은 개별 토큰을 불규칙하게 버리는 비구조적 희소성은 지피유에서 전혀 빨라지지 않으며, 반드시 연속 블록 단위로 정렬되어야 실제 속도 향상이 나온다는 점입니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Native Sparse Attention(NSA)은 압축·블록 선택·슬라이딩 윈도우 3경로를 GQA 그룹 공유 블록 단위로 하드웨어 정렬해 64K 컨텍스트에서 Full FlashAttention 대비 최대 9~11배 가속하면서 동등 이상의 성능을 달성했다.",
                source_url="https://arxiv.org/abs/2502.11089",
                source_locator="Yuan et al. (2025, DeepSeek NSA), Section 3.2-3.4 & Figure 4",
                experiment_setup="27B 모델 64K 컨텍스트에서 Forward/Backward/Decode 커널 속도 및 LongBench 정확도 비교",
            ),
            EvidenceSeed(
                claim_text="FlashAttention-3는 Hopper의 비동기 TMA·WGMMA와 Ping-Pong Warp Specialization으로 FlashAttention-2 대비 H100 활용률을 35%에서 75% 수준으로 끌어올렸다.",
                source_url="https://arxiv.org/abs/2407.08608",
                source_locator="Shah et al. (NeurIPS 2024, FlashAttention-3), Section 3.1-3.2, Figure 4",
                experiment_setup="H100 SXM5 FP16/FP8 커널 TFLOPS 벤치마크",
            ),
        ],
    ),
    # ==================== Topic 9: modern-llm-serving-engines (Lv.2-4) ====================
    StudyDocSeed(
        topic_slug="modern-llm-serving-engines",
        level=2,
        title="Continuous Batching, Chunked Prefill 및 Prefill/Decode 분리 서빙 구조",
        body_markdown=r"""# 모던 LLM 서빙 엔진 — Lv.2 핵심 스케줄러 구조

## 1. 정량적 문제의식
전통적 **Static Batching**에서는 배치에 묶인 8개 요청 중 7개가 50토큰 만에 끝나도 마지막 1개가 2,000토큰을 생성할 때까지 GPU 슬롯 7개가 빈 채로 대기해 **유효 처리량이 5~10배 낭비**됩니다.
- **Continuous (Iteration-level) Batching**: 매 디코딩 1스텝마다 완료된 요청을 즉시 빼고 대기열의 신규 요청을 투입해 처리량을 극대화합니다.
- **Prefill-Decode 간섭 문제**: 그런데 실행 중인 64명 사용자(Decode 20ms/tok) 사이에 갑자기 **16,000토큰 신규 프롬프트(Prefill 800ms)**가 끼어들면 64명 전원의 화면 스트리밍이 **0.8초 동안 멈추는 ITL/TPOT 스파이크**가 터집니다.
- **해법 2단계**: 단일 노드에서는 긴 Prefill을 512~2,048토큰 조각으로 쪼개 Decode와 섞어 실행하는 **Chunked Prefill**, 대규모 클러스터에서는 아예 Prefill 전용 GPU 노드와 Decode 전용 GPU 노드를 분리하고 고속 RDMA로 KV Cache만 넘기는 **Prefill/Decode 분리 서빙(Disaggregated Serving)**을 사용합니다.

```mermaid
flowchart LR
    REQ["신규 요청 (긴 프롬프트)"] --> PNODE["Prefill Pool (Compute-Bound · 고연산 GPU)"]
    PNODE -- "생성된 KV Cache 블록 고속 전송 (NVLink / RDMA)" --> DNODE["Decode Pool (Bandwidth-Bound · 대규모 배치)"]
    DNODE --> STREAM["사용자 스트리밍 응답 (안정적 TTFT & ITL SLA)"]
```

---

## 2. 핵심 오개념 교정 FAQ
- **Q1. "TTFT(첫 토큰 지연)와 TPOT/ITL(토큰 간 생성 지연)은 하나의 배치 설정으로 둘 다 동시에 최소화할 수 있다?"**
  - **교정**: 단일 GPU에서 Prefill과 Decode를 섞으면 서로 강하게 충돌합니다. Prefill 우선 스케줄링은 TTFT를 줄이지만 ITL을 튀게 만들고, 반대로 Decode 우선은 TTFT가 늘어납니다. 이를 구조적으로 분리하는 것이 **Chunked Prefill**과 **P/D 분리 서빙**입니다.
""",
        spoken_script_ko=(
            "모던 LLM 서빙 엔진 레벨 투 스케줄러 구조 해설입니다. "
            "고정 배칭에서는 짧은 응답들이 긴 응답 하나를 기다리며 지피유를 낭비하므로, 매 토큰 스텝마다 끝난 요청을 즉시 교체하는 연속 배칭이 필수입니다. "
            "하지만 연속 배칭에서도 문제가 하나 남습니다. 육십사 명의 사용자가 부드럽게 답변을 스트리밍받는 도중에 만 육천 토큰짜리 긴 문서 프롬프트가 들어오면, 프리필을 처리하는 영 점 팔 초 동안 모든 사용자의 출력이 얼어붙습니다. "
            "단일 서버에서는 긴 프리필을 오백 토큰 조각으로 쪼개 디코드와 섞는 청크드 프리필로 지연을 평탄화하고, "
            "대규모 클러스터에서는 연산 중심 프리필 노드와 대역폭 중심 디코드 노드를 물리적으로 분리해 케이브이 캐시만 고속 전송하는 피디 분리 서빙으로 두 지표를 동시에 최적화합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Orca의 Iteration-level Scheduling(Continuous Batching)은 요청 완료 즉시 배치 슬롯을 회수·투입해 기존 Static Batching 대비 수십 배 높은 서빙 처리량을 달성했다.",
                source_url="https://www.usenix.org/conference/osdi22/presentation/yu",
                source_locator="Yu et al. (OSDI 2022, Orca), Section 4, Figure 5",
                experiment_setup="GPT-3 13B/175B 서빙에서 FasterTransformer Static Batching 대비 지연-처리량 곡선 비교",
            ),
            EvidenceSeed(
                claim_text="Sarathi-Serve의 Chunked Prefill은 긴 Prefill을 고정 토큰 예산 조각으로 분할해 Decode와 Stall-Free 배칭함으로써 ITL 꼬리 지연을 크게 줄이면서 GPU 활용도를 높인다.",
                source_url="https://www.usenix.org/conference/osdi24/presentation/agrawal",
                source_locator="Agrawal et al. (OSDI 2024, Sarathi-Serve), Section 3-4, Figure 4",
                experiment_setup="Yi-34B/Llama-2-70B에서 vLLM 및 Orca 대비 P99 TBT(Time Between Tokens) 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="modern-llm-serving-engines",
        level=3,
        title="Speculative Decoding 수락 기대치 수식, Chunked Prefill 스케줄러 및 S-LoRA 구현",
        body_markdown=r"""# 모던 LLM 서빙 엔진 — Lv.3 수식·구현

## 1. 정량적 병목 동기 (`Quantitative Why`)
배치 크기 $B = 1 \sim 8$인 Memory-bandwidth bound 구간에서 70B 타깃 모델(1스텝 45ms)이 1토큰을 뽑는 시간에 4토큰을 동시에 검증(Forward 1회)해도 걸리는 시간은 **거의 동일한 45~48ms**입니다!
- 드래프트 모델(또는 MTP 헤드)이 $\gamma = 4$토큰을 초안 생성(비용 비율 $c = 0.08$, 총 14.4ms)하고 평균 토큰 수락률 $\alpha = 0.80$일 때, 1회 검증당 기대 생성 토큰 수는 **3.36토큰**, 실효 지연은 **~18ms/tok (2.5배 가속)**으로 단축됩니다.
- 반면 배치 크기 $B = 128$ (Compute-bound 진입)에서는 검증 FLOPs가 $(\gamma + 1) = 5$배 늘어나 타깃 검증 시간 자체가 **4~5배 지연**되어 Speculative Decoding이 **오히려 처리량을 악화**시킵니다!

---

## 2. Speculative Decoding 무손실 수락 및 기대 속도 수식 (`Exact Mechanics`)
드래프트 분포 $q(x)$에서 샘플링한 토큰 $x$에 대해 타깃 모델 분포 $p(x)$의 수락 확률은 $\min\left(1, \frac{p(x)}{q(x)}\right)$이며, 거절 시 잔차 분포 $p'(x) = \mathrm{norm}(\max(0, p(x) - q(x)))$에서 재샘플링하면 최종 출력 분포가 $p(x)$와 **수학적으로 완벽히 동일**합니다.
평균 수락률 $\alpha$, 드래프트 길이 $\gamma$, 드래프트/타깃 상대 비용 $c$에 대한 기대 생성 토큰 수 및 이론 가속 배수(메모리 병목 구간):
$$\mathbb{E}[\text{accepted tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, \qquad \mathrm{Speedup}(\alpha, \gamma, c) = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}$$
- **Multi-LoRA (S-LoRA / Punica) 텐서 shape**: 동일 배치 내 요청마다 다른 어댑터 $r_i$를 쓸 때 베이스 연산 $H_{\text{base}} = X W_0 \in \mathbb{R}^{T \times d_{\text{out}}}$는 1회 통합 GEMM으로 처리하고, 어댑터 항 $\Delta H_i = (X_i A_{k(i)}) B_{k(i)}$만 **Segmented Gather Matrix Multiplication (`SGMV`)** 커널로 병렬 합산합니다.

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
from dataclasses import dataclass


@dataclass
class ServingRequest:
    req_id: str
    prompt_tokens_left: int
    decode_tokens_left: int


def speculative_speedup_analysis(
    alpha: float,
    gamma: int,
    draft_cost_ratio: float,
    is_compute_bound: bool = False,
) -> dict[str, float]:
    # Computes expected tokens per step and net speedup for Speculative Decoding.
    if alpha >= 0.9999:
        exp_tokens = float(gamma + 1)
    else:
        exp_tokens = (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)
    verify_cost = float(gamma + 1) if is_compute_bound else 1.05
    total_step_cost = gamma * draft_cost_ratio + verify_cost
    speedup = exp_tokens / total_step_cost
    return {
        "expected_tokens_per_verify": round(exp_tokens, 3),
        "relative_step_cost": round(total_step_cost, 3),
        "net_speedup_x": round(speedup, 2),
    }


def schedule_chunked_prefill_step(
    queue: list[ServingRequest],
    token_budget_per_step: int = 512,
) -> dict[str, object]:
    # Sarathi-style stall-free scheduler: admits all active decodes first, fills budget with prefill chunks.
    remaining_budget = token_budget_per_step
    scheduled_decodes: list[str] = []
    scheduled_prefills: list[tuple[str, int]] = []

    # Priority 1: Keep all active decode requests moving (prevents ITL spikes)
    for req in queue:
        if req.prompt_tokens_left == 0 and req.decode_tokens_left > 0 and remaining_budget >= 1:
            req.decode_tokens_left -= 1
            remaining_budget -= 1
            scheduled_decodes.append(req.req_id)

    # Priority 2: Pack prefill chunks into leftover compute budget (piggybacking onto compute-bound GEMM)
    for req in queue:
        if req.prompt_tokens_left > 0 and remaining_budget > 0:
            chunk = min(req.prompt_tokens_left, remaining_budget)
            req.prompt_tokens_left -= chunk
            remaining_budget -= chunk
            scheduled_prefills.append((req.req_id, chunk))

    return {
        "tokens_scheduled": token_budget_per_step - remaining_budget,
        "decodes": scheduled_decodes,
        "prefill_chunks": scheduled_prefills,
        "leftover_budget": remaining_budget,
    }
```

- **Production Mapping**:
  - `vLLM` (`--enable-chunked-prefill --max-num-batched-tokens 2048 --speculative-model ... --enable-lora`): Chunked Prefill, Draft/MTP/EAGLE 투기적 디코딩, Punica Multi-LoRA 커널을 통합 제공합니다.
  - `SGLang` (`--enable-dp-attention`, `--speculative-algorithm EAGLE`, `RadixCache`): 오버헤드가 극도로 낮은 Python/C++ 스케줄러와 `Overlap Scheduler`(CPU 스케줄링과 GPU Forward를 완전 중첩)로 고처리량 에이전트 워크로드에서 강점을 보입니다.

---

## 4. 서빙 엔진 비교표 & When NOT to Use (안티패턴)

| 엔진 | 핵심 강점 | Prefix Cache 구조 | Multi-LoRA / 제약 디코딩 | 주력 적합 워크로드 |
|---|---|---|---|---|
| **vLLM** | 광범위한 모델·하드웨어 지원, 성숙한 생태계 | Block Hash Prefix Caching | Punica/S-LoRA, XGrammar | 범용 프로덕션 서빙, 다중 모델 |
| **SGLang** | 초저지연 스케줄러, RadixAttention, Jump-Forward | Radix Tree (LRU) | XGrammar + Jump-Forward | 멀티턴 에이전트, 구조화 JSON 대량 생성 |
| **TensorRT-LLM** | NVIDIA GPU 극한 커널·FP8/FP4 최적화 | KV Reuse | C++ 런타임 (빌드 복잡) | 단일 고정 모델 대규모 초대형 트래픽 |

### When NOT to Use (안티패턴)
1. **고배치(예: `batch >= 64`) 포화 트래픽에서 무분별하게 Speculative Decoding 활성화**: 이미 Compute-bound에 도달한 GPU에 검증 FLOPs를 $(\gamma+1)$배 추가해 전체 처리량(tok/s)이 오히려 하락합니다(동적 배치 임계치 이하에서만 활성화 필요).
2. **단일 GPU 노드에서 억지로 Prefill/Decode 분리(Disaggregation) 아키텍처 도입**: 고속 RDMA/NVLink 풀 없는 소규모 환경에서는 KV 전송 지연이 분리 이득을 상쇄하므로 **Chunked Prefill**이 훨씬 단순하고 빠릅니다.
""",
        spoken_script_ko=(
            "모던 LLM 서빙 엔진 레벨 쓰리 핵심 수식과 스케줄러 구현입니다. "
            "투기적 디코딩은 작은 드래프트 모델이나 멀티 토큰 예측 헤드가 먼저 여러 토큰을 초안으로 뽑고 대형 모델이 한 번의 포워드 패스로 일괄 검증해, "
            "확률 분포는 일 퍼센트의 손실도 없이 유지하면서 소배치 생성 속도를 두 배에서 세 배 높입니다. "
            "단, 배치가 커져 연산 병목에 진입하면 검증 연산량 자체가 폭증하므로 고부하 트래픽에서는 꺼야 합니다. "
            "청크드 프리필 스케줄러는 매 스텝 진행 중인 디코드 요청을 최우선으로 태워 토큰 간 지연을 일정하게 지키고, 남는 연산 예산에 긴 프리필 조각을 끼워 넣어 지피유 연산기 효율을 극대화합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Speculative Decoding은 Rejection Sampling과 잔차 분포 재샘플링을 통해 타깃 모델의 정확한 확률 분포를 보존하면서 메모리 병목 디코드에서 2~3배 속도 향상을 달성한다.",
                source_url="https://arxiv.org/abs/2211.17192",
                source_locator="Leviathan et al. (ICML 2023, Fast Inference from Transformers via Speculative Decoding), Section 2-3, Theorem 1",
                experiment_setup="T5-XXL(11B)에서 T5-Small 드래프트 모델 기반 무손실 가속 및 기대 수락률 공식 검증",
            ),
            EvidenceSeed(
                claim_text="DistServe는 Prefill과 Decode를 독립된 GPU 풀로 분리해 각 단계에 최적화된 병렬화 전략을 따로 배치함으로써 동일 GPU 수 대비 Goodput(TTFT/TPOT SLA 동시 충족률)을 2~4배 높였다.",
                source_url="https://www.usenix.org/conference/osdi24/presentation/zhong",
                source_locator="Zhong et al. (OSDI 2024, DistServe), Section 3-4, Figure 6",
                experiment_setup="OPT-66B/175B 및 ShareGPT/Chatbot 워크로드에서 vLLM 대비 SLA 충족 처리량 비교",
            ),
        ],
    ),
    StudyDocSeed(
        topic_slug="modern-llm-serving-engines",
        level=4,
        title="P/D 분리 Goodput 설계, SLA(TTFT·TPOT) 트레이드오프 및 서빙 프로파일링",
        body_markdown=r"""# 모던 LLM 서빙 엔진 — Lv.4 Goodput 최적화 & 장애 프로파일링

## 1. 정량적 병목 동기 (`Quantitative Why`)
서빙 클러스터의 진짜 지표는 원시 토큰 처리량(Throughput)이 아니라 **Goodput(TTFT SLA와 TPOT SLA를 *동시에* 만족하는 초당 요청 수)**입니다.
- 예: 서비스 SLA가 `TTFT <= 500 ms`, `TPOT <= 40 ms (25 tok/s)`이고 입력 4,096토큰 / 출력 256토큰 워크로드일 때:
  - **공유 노드(Colocated)**: Prefill 지연을 500ms 아래로 맞추려 `TP=8`로 묶으면 Decode 시 과도한 All-Reduce 통신 오버헤드와 배치 제한이 걸립니다.
  - **P/D 분리 (DistServe / Mooncake)**: Prefill 풀은 `TP=4`로 빠른 TTFT를 맞추고, Decode 풀은 `DP` + 큰 배치로 HBM 대역폭을 꽉 채워 **동일 GPU 16장 기준 Goodput을 2.4배** 끌어올립니다.

---

## 2. KV 전송 손익분기점 수식 및 장애 진단 (`Exact Mechanics`)
Prefill 풀에서 생성된 KV Cache($\text{Bytes}_{\text{KV}}$)를 Decode 풀로 전송하는 시간 $T_{\text{xfer}} = \frac{\text{Bytes}_{\text{KV}}}{\mathrm{BW}_{\text{net}}}$가 Prefill 자체 시간 및 TTFT 여유분보다 충분히 작아야 분리가 성립합니다:
$$T_{\text{TTFT, disagg}} = T_{\text{prefill}}(P) + T_{\text{xfer}}(\text{KV}, \mathrm{BW}_{\text{net}}) \le \mathrm{SLA}_{\text{TTFT}}$$
- **MLA / GQA와의 시너지**: MHA 모델은 32K KV가 수 GB에 달해 노드 간 KV 전송이 네트워크를 포화시키지만, **GQA-8이나 MLA(압축률 93~98%)** 모델은 KV 전송량이 수십 MB 수준으로 줄어 **P/D 분리 서빙이 극대화**됩니다!
- **대표 서빙 Failure Mode**: ① *KV Cache Preemption Thrashing*(동시 요청 폭주로 KV 풀 95% 도달 → 진행 중 요청을 쫓아내고 재계산 무한 반복), ② *CPU Overhead Bound*(Python 스케줄러/토크나이저가 15ms/tok Decode보다 느려 GPU에 버블 발생).

---

## 3. From-Scratch 최소 구현 + 프로덕션 매핑 (`Code-to-Production`)

```python
from dataclasses import dataclass


@dataclass
class WorkloadProfile:
    input_tokens: int
    output_tokens: int
    kv_bytes_per_token: int
    sla_ttft_ms: float
    sla_tpot_ms: float


def evaluate_pd_disaggregation_viability(
    w: WorkloadProfile,
    prefill_ms: float,
    inter_node_bw_gb_s: float = 50.0,  # 400Gbps RDMA ~ 50 GB/s
) -> dict[str, object]:
    kv_total_mb = (w.input_tokens * w.kv_bytes_per_token) / (1024 * 1024)
    xfer_ms = ((w.input_tokens * w.kv_bytes_per_token) / (inter_node_bw_gb_s * 1e9)) * 1000.0
    total_ttft_ms = prefill_ms + xfer_ms
    xfer_ratio = xfer_ms / max(1.0, total_ttft_ms)

    if total_ttft_ms > w.sla_ttft_ms:
        verdict = "SLA_VIOLATED: Increase Prefill TP, compress KV (GQA/MLA/FP8), or enable Prefix Cache."
    elif xfer_ratio > 0.25:
        verdict = "NETWORK_XFER_HEAVY: Prefer Colocated Chunked Prefill unless RDMA bandwidth or KV compression improves."
    else:
        verdict = "DISAGGREGATION_RECOMMENDED: KV transfer overhead is low (<25% of TTFT); P/D split maximizes Goodput."

    return {
        "kv_transfer_mb": round(kv_total_mb, 2),
        "kv_transfer_ms": round(xfer_ms, 2),
        "total_ttft_ms": round(total_ttft_ms, 2),
        "xfer_share_of_ttft_pct": round(xfer_ratio * 100.0, 1),
        "verdict": verdict,
    }


def diagnose_serving_metrics(
    kv_cache_util_pct: float,
    preemptions_per_min: int,
    gpu_sm_util_pct: float,
    p99_tpot_ms: float,
    sla_tpot_ms: float,
) -> list[str]:
    findings: list[str] = []
    if kv_cache_util_pct > 90.0 or preemptions_per_min > 0:
        findings.append("KV_THRASHING: Lower max_num_seqs, enable FP8 KV cache, or add KV capacity.")
    if gpu_sm_util_pct < 45.0 and p99_tpot_ms > sla_tpot_ms:
        findings.append("CPU_SCHEDULER_OR_COMM_BUBBLE: Enable Overlap Scheduler / CUDA Graphs / check RDMA.")
    if p99_tpot_ms > sla_tpot_ms * 1.5 and preemptions_per_min == 0:
        findings.append("PREFILL_INTERFERENCE: Tune Chunked Prefill token budget down or split P/D pools.")
    return findings or ["HEALTHY_WITHIN_SLA"]
```

- **Production Mapping**:
  - `vLLM` Prometheus 메트릭 (`vllm:gpu_cache_usage_perc`, `vllm:num_preemptions_total`, `vllm:time_to_first_token_seconds`, `vllm:time_per_output_token_seconds`): 위 진단 함수가 실서비스 모니터링 알람의 4대 핵심 지표입니다.
  - `Mooncake` / `vLLM-V1` + `NIXL` (RDMA KV 전송 계층): Prefill 노드에서 Decode 노드로 Zero-copy RDMA로 KV 블록을 스트리밍 전송합니다.

---

## 4. 서빙 최적화 진단 매트릭스 & When NOT to Use (안티패턴)

| 관측 증상 | 근본 원인 | 즉각 조치 |
|---|---|---|
| **`num_preemptions > 0` & 급격한 지연 폭증** | KV Cache 포화로 요청 스왑·재계산 Thrashing | `--kv-cache-dtype fp8`, `max_num_seqs` 하향 |
| **긴 요청 유입 시 기존 사용자 ITL 스파이크** | Prefill이 Decode 배치를 가로막음 | `--enable-chunked-prefill` 또는 P/D 분리 |
| **배치 늘려도 GPU SM 가동률 `< 40%`** | Python CPU 스케줄링 또는 비효율적 동기화 버블 | CUDA Graphs 활성화, Overlap Scheduler(`SGLang`/`vLLM-V1`) |

### When NOT to Use (안티패턴)
1. **원시 오프라인 처리량(tok/s) 벤치마크 숫자만 보고 TTFT·P99 ITL SLA 검증 없이 프로덕션 배치 설정 결정**: 평균 처리량은 높지만 P99 응답이 5초씩 멈춰 실제 사용자 경험이 붕괴합니다.
2. **CUDA Graphs를 끄고 소형 모델(1B~8B) 고빈도 서빙 운영**: 커널 실행 시간보다 Python CPU 커널 런치 오버헤드가 더 커져 지연시간이 2~3배 악화됩니다.
""",
        spoken_script_ko=(
            "모던 LLM 서빙 엔진 레벨 포, 굿풋 최적화와 장애 프로파일링입니다. "
            "프로덕션 서빙의 진짜 성적표는 단순 처리량이 아니라 첫 토큰 지연과 토큰 간 지연 목표를 동시에 만족하는 요청 수인 굿풋입니다. "
            "프리필과 디코드 분리 서빙이 성공하려면 생성된 케이브이 캐시를 네트워크로 넘기는 시간이 전체 첫 토큰 지연의 이십오 퍼센트 아래여야 하므로, "
            "엠엘에이나 지큐에이, 에프피팔 케이브이 압축과 결합할 때 시너지가 극대화됩니다. "
            "운영 중에는 케이브이 캐시 사용률 구십 퍼센트 초과로 인한 프리엠션 스래싱, 프리필 간섭으로 인한 지연 스파이크, 그리고 쿠다 그래프 미적용으로 생기는 시피유 스케줄링 버블 세 가지를 핵심 지표로 감시해야 합니다."
        ),
        evidences=[
            EvidenceSeed(
                claim_text="Mooncake은 KV Cache 중심의 KVCache-centric 분리 아키텍처와 고속 RDMA 전송 풀로 장문 트래픽에서 기존 공존 서빙 대비 처리량을 5배 이상 높였다.",
                source_url="https://arxiv.org/abs/2407.00079",
                source_locator="Qin et al. (FAST 2025 Best Paper, Mooncake), Section 3-4, Figure 8",
                experiment_setup="Kimi 실제 프로덕션 장문 트래픽 트레이스 기반 Goodput 및 과부하 조기 거절 검증",
            ),
            EvidenceSeed(
                claim_text="S-LoRA는 수천 개 LoRA 어댑터를 통합 페이징 메모리와 커스텀 SGMV 커널로 서빙하여 기존 PEFT/vLLM 대비 동시 어댑터 수와 처리량을 최대 4배 이상 확장했다.",
                source_url="https://arxiv.org/abs/2311.03285",
                source_locator="Sheng et al. (MLSys 2024, S-LoRA), Section 4, Figure 6",
                experiment_setup="단일 A100 80GB에서 최대 2,000개 동시 LoRA 어댑터 서빙 처리량 검증",
            ),
        ],
    ),
]


QUESTIONS: list[QuestionSeed] = [
    # ==================== Topic 7: gpu-memory-hierarchy-roofline (8 questions) ====================
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=2,
        question_type="mcq",
        prompt_ko="단일 사용자(Batch=1) 자기회귀 토큰 생성(Decode)에서 최신 GPU(H100 등)의 성능을 결정짓는 가장 지배적인 물리적 병목은?",
        options=[
            "A. HBM 메모리 대역폭(Memory Bandwidth Bound)",
            "B. Tensor Core의 피크 BF16 TFLOPS(Compute Bound)",
            "C. 토크나이저 정규식 CPU 속도",
            "D. PCIe 슬롯 전원 공급량",
        ],
        correct_answer="A",
        explanation_ko="Batch=1 Decode는 매 토큰마다 거대한 모델 가중치 전체를 HBM에서 읽어 고작 1토큰 연산만 수행하므로 산술 강도가 ~1 FLOP/Byte에 불과한 극단적 메모리 대역폭 병목입니다.",
        source_locator="Roofline Model & LLM Decode Analysis",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=2,
        question_type="ox",
        prompt_ko="O/X: BF16은 FP16보다 가수(Mantissa) 비트가 적지만 FP32와 동일한 8비트 지수(Exponent) 범위를 가져 대규모 LLM 학습에서 오버플로 없이 안정적이다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. BF16(1/8/7)은 FP32와 같은 동적 범위를 제공해 FP16(1/5/10)처럼 손실 스케일링(Loss Scaling) 없이도 안정적으로 학습됩니다.",
        source_locator="Numeric Formats Specification",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=2,
        question_type="mcq",
        prompt_ko="대규모 오프라인 배치 추론(Compute-bound Prefill 비중 90%)에서 W4A16(AWQ/Marlin) 대신 네이티브 FP8(W8A8)을 선택해야 하는 이유는?",
        options=[
            "A. W4A16은 연산 전 BF16으로 매번 복원하므로 연산기 속도는 그대로인 반면, FP8은 H100/B200 FP8 Tensor Core로 연산력 자체를 2배 가속하기 때문",
            "B. FP8이 메모리 크기를 W4A16보다 2배 더 적게 쓰기 때문",
            "C. W4A16은 Prefill 단계를 지원하지 않기 때문",
            "D. FP8이 항상 정확도 손실이 0이기 때문",
        ],
        correct_answer="A",
        explanation_ko="W4A16은 메모리 대역폭 병목(소배치 Decode) 가속용이며, Compute-bound 대배치 Prefill에서는 하드웨어 FP8 Tensor Core를 쓰는 W8A8이 훨씬 빠릅니다.",
        source_locator="Marlin & FP8 Roofline Comparison",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=2,
        question_type="mcq",
        prompt_ko="Tensor Parallelism(TP)을 단일 NVLink 노드(8GPU)를 넘어 노드 간 네트워크(TP=16)로 확장하면 효율이 급락하는 이유는?",
        options=[
            "A. 레이어당 2회(80레이어 기준 토큰당 160회) 발생하는 All-Reduce 동기화가 NVLink 대비 10배 이상 느린 노드 간 네트워크 지연을 매번 기다리기 때문",
            "B. PyTorch가 8GPU 초과를 지원하지 않기 때문",
            "C. KV Cache가 16등분되면 정확도가 떨어지기 때문",
            "D. 노드 간 네트워크는 BF16 전송을 지원하지 않기 때문",
        ],
        correct_answer="A",
        explanation_ko="TP는 레이어마다 동기화 빈도가 극도로 높으므로 반드시 단일 NVSwitch/NVLink 노드 안에 가두고 노드 경계는 PP/DP/EP로 넘겨야 합니다.",
        source_locator="Megatron-LM 3D Parallelism Section 3",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=2,
        question_type="ox",
        prompt_ko="O/X: H100 SXM5 GPU에서 Prefill 단계는 수천 개 입력 토큰이 가중치 1회 로드를 공유하므로 높은 산술 강도를 갖는 Compute-Bound 구간이다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 프롬프트 길이 S가 Ridge Point(~295)를 훌쩍 넘으므로 Prefill은 GEMM 연산기가 꽉 차는 Compute-Bound 구간입니다.",
        source_locator="Roofline Analysis for Prefill vs Decode",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=3,
        question_type="calculation",
        prompt_ko="H100 SXM5(BF16 989 TFLOPS, HBM3 3.35 TB/s)의 Ridge Point(FLOPs/Byte)를 계산하고, BF16 Decode에서 연산 병목에 도달하기 위해 필요한 최소 배치 크기 B를 구하세요.",
        correct_answer="Ridge Point ≈ 295 FLOPs/Byte, BF16 Decode 최소 배치 B ≈ 295",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "Ridge Point = 989 TFLOPS / 3.35 TB/s ≈ 295.2 FLOPs/Byte 계산", "keywords": ["295", "989", "3.35"], "weight": 35},
            {"id": "cp2", "concept": "BF16(2B) Decode 산술 강도 AI = 2PB / 2P = B 유도", "keywords": ["ai", "2p", "b", "산술"], "weight": 30},
            {"id": "cp3", "concept": "최소 배치 크기 B ≈ 295 도출", "keywords": ["295", "300", "배치"], "weight": 20},
            {"id": "cp4", "concept": "실제 KV Cache 읽기 포함 시 요구 배치가 더 높아지거나 메모리 한계에 부딪힘 언급", "keywords": ["kv", "메모리", "한계"], "weight": 15},
        ],
        explanation_ko="989 / 3.35 ≈ 295.2 FLOPs/Byte이며 BF16 가중치(2B) 기준 AI ≈ B이므로 이론상 배치 295 이상이어야 Tensor Core가 포화됩니다.",
        source_locator="Roofline Section 2 & H100 Whitepaper",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=3,
        question_type="oral",
        prompt_ko="[구술] 70B BF16 모델(140GB)을 H100(3.35 TB/s) 2장 TP=2(총 6.7 TB/s)로 Batch=1 Decode할 때, 이론상 최대 초당 토큰 속도(tok/s)의 대략적인 계산 방법과 왜 W4A16 양자화가 이를 크게 가속하는지 설명하세요.",
        correct_answer="토큰당 140GB를 6.7 TB/s로 읽으므로 최소 ~21ms(최대 ~48 tok/s)가 한계이며, W4A16은 읽는 가중치를 35GB(1/4)로 줄여 이론 상한을 4배 가까이 높인다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "가중치 크기 140GB / 총 대역폭 6.7 TB/s ≈ 21ms 계산", "keywords": ["140", "6.7", "21", "48", "50"], "weight": 35},
            {"id": "cp2", "concept": "Batch=1 Decode가 메모리 대역폭 병목임을 명시", "keywords": ["대역폭", "메모리", "병목", "memory"], "weight": 25},
            {"id": "cp3", "concept": "W4A16이 가중치 전송 바이트를 1/4(35GB)로 축소", "keywords": ["w4", "4비트", "1/4", "35", "절감"], "weight": 25},
            {"id": "cp4", "concept": "실제 속도는 All-Reduce 통신·KV 읽기로 이론치보다 다소 낮음 언급", "keywords": ["통신", "kv", "이론", "오버헤드"], "weight": 15},
        ],
        explanation_ko="140GB / 6,700 GB/s ≈ 20.9ms/tok(이론 최대 ~47.8 tok/s)이며, W4A16은 HBM 전송 바이트를 1/4로 줄여 소배치 디코드를 3배 이상 가속합니다.",
        source_locator="Roofline Latency Lower Bound",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="gpu-memory-hierarchy-roofline",
        level=4,
        question_type="essay",
        prompt_ko="NVLink가 없는 PCIe 멀티 GPU 서버(4×48GB)에서 14B 모델을 서빙할 때 TP=4 대신 어떤 병렬화/양자화 전략을 택해야 하며 그 이유를 통신과 Roofline 관점에서 논하세요.",
        correct_answer="14B 모델은 FP8(14GB)이나 W4(7GB)로 단일 48GB GPU에 넉넉히 들어가므로 느린 PCIe All-Reduce를 유발하는 TP=4 대신 독립 복제본 DP=4로 띄워 통신 0으로 처리량을 4배 선형 확장해야 한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "14B 모델(BF16 28GB / FP8 14GB)이 단일 48GB GPU에 충분함 지적", "keywords": ["단일", "14", "28", "48"], "weight": 25},
            {"id": "cp2", "concept": "PCIe 기반 TP=4의 빈번한 All-Reduce 지연 병목 설명", "keywords": ["pcie", "all-reduce", "통신", "지연"], "weight": 30},
            {"id": "cp3", "concept": "독립 복제본 DP=4로 통신 오버헤드 0 및 처리량 4배 선형 확장", "keywords": ["dp", "복제", "4배", "선형"], "weight": 30},
            {"id": "cp4", "concept": "단일 GPU 불가 대형 모델일 경우에도 PCIe에선 PP 고려 언급", "keywords": ["pp", "파이프라인", "대형"], "weight": 15},
        ],
        explanation_ko="단일 GPU에 수용 가능한 모델에 PCIe TP를 거는 것은 통신 낭비입니다. DP=4 독립 서빙이 지연과 처리량 모두에서 압도적입니다.",
        source_locator="Interconnect & Parallelism Selection",
        prerequisite_topic_slug="llm-math-foundations",
        commute_compatible=False,
    ),
    # ==================== Topic 8: kv-cache-flash-paged-attention (9 questions) ====================
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=1,
        question_type="mcq",
        prompt_ko="FlashAttention이 표준 PyTorch Attention 대비 수학적 근사 없이 수 배 빠른 속도와 메모리 절감을 달성하는 핵심 원리는?",
        options=[
            "A. N×N 어텐션 점수 행렬을 느린 HBM에 쓰지 않고, 작은 타일로 쪼개 고속 GPU 내부 SRAM 안에서 Online Softmax로 한 번에 계산한다",
            "B. 어텐션 행렬의 90%를 무작위로 0으로 버린다",
            "C. 연산 복잡도를 O(N^2)에서 O(N)으로 근사한다",
            "D. CPU 메모리로 모든 계산을 옮긴다",
        ],
        correct_answer="A",
        explanation_ko="FlashAttention은 Exact Attention(O(N^2) FLOPs)을 유지하면서 거대한 N×N 행렬의 HBM 읽기/쓰기(I/O)만 제거해 가속합니다.",
        source_locator="FlashAttention (NeurIPS 2022) Section 3",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=1,
        question_type="ox",
        prompt_ko="O/X: FlashAttention은 어텐션 연산 복잡도를 O(N^2)에서 O(N) 근사로 바꾸는 기법이다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="틀렸습니다! 연산량은 여전히 정확한 O(N^2)이며, 줄어드는 것은 중간 행렬의 HBM 메모리 용량(O(N))과 HBM I/O 접근 횟수입니다.",
        source_locator="FlashAttention Section 3.2 Theorem 2",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=2,
        question_type="mcq",
        prompt_ko="vLLM의 PagedAttention이 기존 정적 연속 KV Cache 할당 대비 60~80%의 메모리 낭비를 4% 미만으로 줄이는 메커니즘은?",
        options=[
            "A. KV Cache를 매 스텝마다 삭제하고 다시 계산한다",
            "B. OS 가상 메모리처럼 KV Cache를 고정 크기 블록(예: 16토큰)으로 쪼개 비연속 물리 메모리에 동적 할당하고 블록 테이블로 매핑한다",
            "C. 모든 요청의 최대 길이를 128토큰으로 강제 절단한다",
            "D. Key만 저장하고 Value는 0으로 채운다",
        ],
        correct_answer="B",
        explanation_ko="고정 크기 블록 페이징으로 예약 낭비와 외부 단편화를 없애고 마지막 블록 일부만 남게 만듭니다.",
        source_locator="vLLM (SOSP 2023) Section 4",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=2,
        question_type="mcq",
        prompt_ko="SGLang의 RadixAttention이 멀티턴 대화 및 에이전트 워크로드에서 반복 Prefill을 없애는 자료구조는?",
        options=[
            "A. Prefix 토큰 시퀀스를 키로 KV 블록을 매핑하고 LRU 정책으로 축출하는 Radix Tree",
            "B. 가중치를 압축하는 Huffman Tree",
            "C. 임베딩 벡터를 검색하는 HNSW 그래프",
            "D. FIFO 단일 원형 큐",
        ],
        correct_answer="A",
        explanation_ko="Radix Tree로 공통 시스템 프롬프트·대화 이력 KV 블록을 요청 간 자동 공유하고 메모리 압박 시 참조 없는 오래된 리프부터 LRU 축출합니다.",
        source_locator="SGLang (NeurIPS 2024) Section 3",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=2,
        question_type="ox",
        prompt_ko="O/X: FlashDecoding은 배치 크기가 작고 컨텍스트가 매우 긴 Decode 스텝에서 Query 축 대신 긴 KV 시퀀스 축(Split-K)으로 작업을 쪼개 GPU의 모든 SM을 병렬 활용한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. Batch=1 Decode는 Query 길이가 1이므로 KV 시퀀스를 여러 스플릿으로 나누어 모든 SM을 가동하고 마지막에 Online Softmax로 합칩니다.",
        source_locator="Flash-Decoding (2023)",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=3,
        question_type="calculation",
        prompt_ko="32레이어, GQA 8 KV헤드, 헤드 차원 128, BF16(2바이트) 모델에서 토큰 1개당 KV Cache 크기(KiB)와 16,384토큰 요청 10개를 동시 서빙할 때 필요한 총 KV Cache 용량(GiB)을 계산하세요.",
        correct_answer="토큰당 128 KiB, 16K 요청 10개 = 20 GiB",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "토큰당 2(K,V)*32*8*128*2 = 131,072 bytes = 128 KiB 계산", "keywords": ["128", "131072", "kib", "kb"], "weight": 35},
            {"id": "cp2", "concept": "16,384토큰 1건 = 2 GiB 계산", "keywords": ["2", "2048", "gib", "gb"], "weight": 30},
            {"id": "cp3", "concept": "동시 요청 10개 총 20 GiB 도출", "keywords": ["20", "20gib", "20gb"], "weight": 20},
            {"id": "cp4", "concept": "FP8 KV 적용 시 절반(10 GiB)으로 절감됨 언급", "keywords": ["fp8", "절반", "10"], "weight": 15},
        ],
        explanation_ko="토큰당 2*32*8*128*2 = 128 KiB이며, 16,384토큰 1건은 2 GiB, 10건 동시 서빙에는 20 GiB의 KV 메모리가 필요합니다.",
        source_locator="KV Cache Memory Formula",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=3,
        question_type="oral",
        prompt_ko="[구술] FlashAttention이 전체 행을 한꺼번에 메모리에 올리지 않고도 타일 단위로 정확한(Exact) Softmax 출력을 누적하는 Online Softmax 재스케일링 원리를 말로 설명하세요.",
        correct_answer="각 타일의 로컬 최댓값으로 running 최댓값 m_new를 갱신하고, 기존 누적 분모와 출력 누적기에 exp(m_old - m_new) 보정 계수를 곱해 스케일을 맞춘 뒤 새 타일 기여분을 더하고 마지막에 분모로 한 번 나눈다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "타일마다 running 최댓값 m_new 갱신(수치 오버플로 방지)", "keywords": ["최댓값", "max", "m_new", "갱신"], "weight": 25},
            {"id": "cp2", "concept": "이전 누적 분모 l과 출력 O에 exp(m_old - m_new) 재스케일링 적용", "keywords": ["재스케일", "보정", "exp", "누적"], "weight": 35},
            {"id": "cp3", "concept": "모든 KV 타일 순회 후 마지막에 단 한 번 분모 l로 정규화", "keywords": ["마지막", "분모", "나누", "정규화"], "weight": 20},
            {"id": "cp4", "concept": "중간 N×N 행렬을 HBM에 기록하지 않음 강조", "keywords": ["hbm", "sram", "쓰지", "왕복"], "weight": 20},
        ],
        explanation_ko="Online Softmax는 새 최댓값이 등장할 때마다 기존 누적합에 지수 보정 계수 exp(m_old - m_new)를 곱해 정확성을 수학적으로 100% 보존합니다.",
        source_locator="FlashAttention-2 Algorithm 1",
        prerequisite_topic_slug="llm-math-foundations",
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=4,
        question_type="essay",
        prompt_ko="PagedAttention에서 block_size를 256 이상으로 너무 크게 잡았을 때와 1로 너무 작게 잡았을 때 각각 발생하는 시스템 트레이드오프를 단편화, Prefix Cache, GPU 메모리 접근 효율 관점에서 설명하세요.",
        correct_answer="너무 크면 마지막 블록 내부 단편화가 커지고 Prefix 매칭이 거칠어지며, 너무 작으면 블록 테이블 메타데이터가 폭증하고 GPU Coalesced Memory Access 효율이 무너진다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "큰 block_size의 말단 내부 단편화 증가(평균 block_size/2 낭비)", "keywords": ["단편화", "낭비", "말단", "크"], "weight": 25},
            {"id": "cp2", "concept": "큰 block_size의 Prefix Cache 매칭 경계 거칠어짐", "keywords": ["prefix", "프리픽스", "캐시", "경계"], "weight": 25},
            {"id": "cp3", "concept": "작은 block_size의 블록 테이블 메타데이터·인덱싱 오버헤드 증가", "keywords": ["메타데이터", "테이블", "작", "오버헤드"], "weight": 25},
            {"id": "cp4", "concept": "작은 block_size의 GPU 연속 메모리(Coalesced) 로드 효율 저하", "keywords": ["연속", "coalesced", "대역폭", "로드"], "weight": 25},
        ],
        explanation_ko="실무 표준인 block_size=16 또는 32가 내부 단편화 최소화, 세밀한 Prefix 공유, GPU 연속 메모리 접근 효율 사이의 최적 균형점입니다.",
        source_locator="vLLM SOSP 2023 Section 4.4",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
        commute_compatible=False,
    ),
    QuestionSeed(
        topic_slug="kv-cache-flash-paged-attention",
        level=5,
        question_type="essay",
        prompt_ko="비구조적 토큰 단위 희소 어텐션(Unstructured Sparsity)이 90%의 토큰을 버려도 GPU에서 Dense FlashAttention보다 느린 이유와, DeepSeek NSA가 실제 9~11배 가속을 달성한 하드웨어 정렬 설계 원리를 서술하세요.",
        correct_answer="Tensor Core는 연속 타일 단위로 연산하므로 불규칙한 토큰 마스크는 메모리 로드와 연산을 건너뛰지 못한다. NSA는 GQA 그룹 전체가 공유하는 연속 블록 단위로 Top-K를 선택해 하드웨어 타일 정렬을 달성했다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "Tensor Core 타일 연산 특성상 비구조적 희소성 가속 불가", "keywords": ["타일", "비구조", "연속", "tensor core"], "weight": 30},
            {"id": "cp2", "concept": "NSA의 연속 블록 단위 선택과 GQA 그룹 간 동일 블록 공유(HBM 로드 최소화)", "keywords": ["블록", "gqa", "그룹", "공유"], "weight": 35},
            {"id": "cp3", "concept": "압축·선택·슬라이딩 윈도우 3경로 End-to-End 학습", "keywords": ["압축", "윈도우", "3경로", "학습"], "weight": 20},
            {"id": "cp4", "concept": "Post-hoc Eviction 대비 학습-추론 일치성 우위", "keywords": ["post-hoc", "불일치", "eviction"], "weight": 15},
        ],
        explanation_ko="하드웨어 친화적 연속 블록 선택과 GQA 헤드 그룹 공유가 이론적 희소성을 실제 GPU 벽시계 속도 향상으로 바꾸는 열쇠입니다.",
        source_locator="DeepSeek NSA (2025) Section 3.3",
        prerequisite_topic_slug="attention-gqa-mla-rope",
        commute_compatible=False,
    ),
    # ==================== Topic 9: modern-llm-serving-engines (8 questions) ====================
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=2,
        question_type="mcq",
        prompt_ko="단일 GPU 서버에서 긴 프롬프트 Prefill 요청이 기존 사용자들의 Decode 응답 스트리밍(ITL/TPOT)을 멈추게 하는 간섭을 완화하는 스케줄링 기법은?",
        options=[
            "A. Chunked Prefill (긴 Prefill을 토큰 예산 조각으로 쪼개 Decode 스텝과 혼합 실행)",
            "B. Static Batching으로 복귀",
            "C. KV Cache 비활성화",
            "D. Beam Search 폭 16배 확대",
        ],
        correct_answer="A",
        explanation_ko="Chunked Prefill은 Decode 요청을 매 스텝 우선 태우고 남는 연산 예산에 Prefill 조각을 섞어 ITL 스파이크를 제거합니다.",
        source_locator="Sarathi-Serve (OSDI 2024) Section 3",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
    ),
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=2,
        question_type="ox",
        prompt_ko="O/X: Speculative Decoding은 배치 크기가 매우 커져 GPU가 이미 Compute-bound에 도달한 고부하 트래픽에서도 항상 처리량을 높여준다.",
        options=["O", "X"],
        correct_answer="X",
        explanation_ko="거짓입니다. Compute-bound 고배치 구간에서는 검증 토큰 수가 (γ+1)배 늘어나며 검증 시간 자체가 늘어나므로 오히려 처리량이 하락할 수 있습니다.",
        source_locator="Speculative Decoding Roofline Analysis",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=2,
        question_type="mcq",
        prompt_ko="Prefill/Decode 분리 서빙(Disaggregated Serving: DistServe, Mooncake)이 동일 GPU 수에서 Goodput을 2~4배 높이는 핵심 이유는?",
        options=[
            "A. 연산 병목인 Prefill 풀과 대역폭 병목인 Decode 풀을 분리해 TTFT/TPOT 간섭을 없애고 각 단계에 최적화된 병렬화·배치를 독립 적용하기 때문",
            "B. 모델 파라미터를 절반 삭제하기 때문",
            "C. 네트워크 통신을 완전히 없애기 때문",
            "D. Python 대신 HTML로 추론하기 때문",
        ],
        correct_answer="A",
        explanation_ko="Prefill과 Decode의 상반된 하드웨어 특성을 물리적으로 분리하고 고속 RDMA로 KV만 전송해 두 SLA를 동시에 충족합니다.",
        source_locator="DistServe (OSDI 2024) Section 3",
        prerequisite_topic_slug="gpu-memory-hierarchy-roofline",
    ),
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=2,
        question_type="mcq",
        prompt_ko="vLLM 모니터링 중 `gpu_cache_usage_perc > 95%`와 함께 `num_preemptions_total`이 급증하며 응답 지연이 폭증할 때 가장 정확한 진단은?",
        options=[
            "A. KV Cache Preemption Thrashing (메모리 포화로 진행 중 요청 축출 및 재계산 반복)",
            "B. CUDA Graph 메모리 누수",
            "C. 토크나이저 사전 손상",
            "D. 프롬프트 인젝션 공격",
        ],
        correct_answer="A",
        explanation_ko="동시 요청의 KV 요구량이 가용 블록을 초과해 스왑/재계산이 반복되는 Thrashing 상태이므로 max_num_seqs 하향 또는 FP8 KV 압축이 필요합니다.",
        source_locator="vLLM Production Operations",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
    ),
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=2,
        question_type="ox",
        prompt_ko="O/X: S-LoRA / Punica Multi-LoRA 서빙은 배치 내 서로 다른 LoRA 어댑터를 쓰는 요청들의 베이스 가중치 행렬곱(XW_0)을 1회 통합 GEMM으로 처리하고 어댑터 항만 SGMV 커널로 합산한다.",
        options=["O", "X"],
        correct_answer="O",
        explanation_ko="맞습니다. 베이스 가중치 1회 로드를 전 배치가 공유하므로 수백 개 어댑터를 동시에 서빙해도 처리량이 유지됩니다.",
        source_locator="S-LoRA (MLSys 2024) Section 4",
        prerequisite_topic_slug="peft-distillation-model-merging",
    ),
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=3,
        question_type="calculation",
        prompt_ko="메모리 병목 소배치 구간에서 Speculative Decoding의 드래프트 길이 γ=4, 토큰 평균 수락률 α=0.8, 드래프트 상대 비용 c=0.05일 때, 1회 검증당 기대 생성 토큰 수 (1 - α^(γ+1)) / (1 - α)와 순 가속 배수를 계산하세요.",
        correct_answer="기대 토큰 약 3.36개, 총 비용 1.20~1.25 → 순 가속 약 2.7~2.8배",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "α^5 = 0.8^5 = 0.32768 계산", "keywords": ["0.327", "0.328", "0.33"], "weight": 25},
            {"id": "cp2", "concept": "기대 토큰 = (1 - 0.32768) / 0.2 ≈ 3.36토큰 도출", "keywords": ["3.36", "3.3", "3.4"], "weight": 35},
            {"id": "cp3", "concept": "상대 스텝 비용 γ*c + 1 = 0.2 + 1 = 1.2 계산", "keywords": ["1.2", "1.25", "비용"], "weight": 20},
            {"id": "cp4", "concept": "순 가속 ≈ 3.36 / 1.2 ≈ 2.8배 도출", "keywords": ["2.8", "2.7", "2.6", "배"], "weight": 20},
        ],
        explanation_ko="기대 생성 토큰은 (1 - 0.8^5)/0.2 = 3.3616개이고, 스텝 비용은 4*0.05 + 1 = 1.2이므로 약 2.8배의 무손실 가속을 얻습니다.",
        source_locator="Leviathan et al. ICML 2023 Eq. (1)",
        prerequisite_topic_slug="decoding-sampling-mtp-dllm",
    ),
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=3,
        question_type="oral",
        prompt_ko="[구술] 왜 GQA나 MLA 같은 아키텍처 수준 KV 압축이 Prefill/Decode 분리 서빙(Disaggregated Serving)의 성공 가능성을 크게 높여주는지 전송 지연 관점에서 설명하세요.",
        correct_answer="P/D 분리에서는 Prefill 노드가 만든 KV Cache를 네트워크로 Decode 노드에 보내야 하는데, GQA/MLA는 전송할 KV 바이트를 8~50배 줄여 네트워크 전송 지연이 TTFT SLA를 침범하지 않게 한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "P/D 분리 시 노드 간 KV Cache 전송이 필수 오버헤드임", "keywords": ["전송", "네트워크", "노드", "kv"], "weight": 30},
            {"id": "cp2", "concept": "표준 MHA의 거대한 KV 전송량이 TTFT를 악화시킴", "keywords": ["mha", "ttft", "병목", "크"], "weight": 20},
            {"id": "cp3", "concept": "GQA/MLA가 전송 바이트를 1/8~1/50로 압축", "keywords": ["gqa", "mla", "압축", "줄"], "weight": 30},
            {"id": "cp4", "concept": "RDMA 대역폭 포화 방지 및 Goodput 극대화", "keywords": ["rdma", "goodput", "대역폭"], "weight": 20},
        ],
        explanation_ko="P/D 분리의 아킬레스건은 KV 전송 대역폭이므로, MLA/GQA/FP8 KV 압축으로 전송 용량을 줄일수록 분리 서빙의 Goodput 이득이 극대화됩니다.",
        source_locator="DistServe & Mooncake KV Transfer Analysis",
        prerequisite_topic_slug="attention-gqa-mla-rope",
    ),
    QuestionSeed(
        topic_slug="modern-llm-serving-engines",
        level=4,
        question_type="essay",
        prompt_ko="원시 처리량(Throughput)이 아닌 Goodput(TTFT & TPOT SLA 동시 충족률) 기준으로 서빙 시스템을 최적화할 때, Chunked Prefill과 P/D 분리 서빙 중 어느 쪽을 선택해야 하는 의사결정 기준을 논하세요.",
        correct_answer="단일 노드 또는 느린 네트워크·소규모 트래픽에서는 구현이 단순하고 KV 전송 비용이 없는 Chunked Prefill이 유리하며, 고속 RDMA 클러스터의 장문 대규모 트래픽에서는 Prefill/Decode 풀을 분리해 각자 최적 병렬화를 적용하는 P/D 분리가 Goodput을 극대화한다.",
        rubric_checkpoints=[
            {"id": "cp1", "concept": "Goodput 정의(TTFT 및 TPOT SLA 동시 만족 요청률)", "keywords": ["goodput", "ttft", "tpot", "sla"], "weight": 25},
            {"id": "cp2", "concept": "단일 노드/저속 네트워크에서는 Chunked Prefill이 최적", "keywords": ["단일", "chunked", "단순", "전송"], "weight": 25},
            {"id": "cp3", "concept": "고속 RDMA 대규모 장문 트래픽에서 P/D 분리의 독립 병렬화 이득", "keywords": ["rdma", "분리", "병렬", "대규모"], "weight": 25},
            {"id": "cp4", "concept": "KV 전송 시간이 TTFT의 25% 이하인지 손익분기점 검증 기준", "keywords": ["손익", "비율", "전송", "시간"], "weight": 25},
        ],
        explanation_ko="인프라 규모와 KV 전송 대역폭이 손익분기점을 가릅니다. 소규모·단일 노드는 Chunked Prefill, 고속 RDMA 대규모 클러스터는 P/D 분리가 정답입니다.",
        source_locator="Sarathi-Serve & DistServe Comparison",
        prerequisite_topic_slug="kv-cache-flash-paged-attention",
        commute_compatible=False,
    ),
]
