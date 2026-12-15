"""Sandboxed Python Coding Challenge Evaluator (AST Allowlist + Isolated Subprocess + ADR-0004 Mastery Promotion).

Security invariants (AGENTS.md):
- Never executes external collected code automatically.
- User-submitted challenge code is strictly validated via AST (stdlib pure-math allowlist, zero dunder/IO/OS/network).
- Executed via isolated Python subprocess (`python -I -`, shell=False, strict 3.0s timeout).
- Passing 100% of unit tests invokes ADR-0004 Lv.4 mastery recomputation (`principle_explainable -> applicable`).
"""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

from apps.api.db import utc_now_iso
from apps.api.services.assessment_service import recompute_skill_state

ALLOWED_IMPORTS = frozenset(
    {"math", "statistics", "collections", "itertools", "functools", "typing", "dataclasses"}
)

FORBIDDEN_CALL_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "memoryview",
        "help",
        "exit",
        "quit",
    }
)

MAX_CODE_CHARS = 8000
MAX_CODE_LINES = 250
SUBPROCESS_TIMEOUT_SEC = 3.0


@dataclass(frozen=True)
class CodingChallengeSpec:
    slug: str
    topic_slug: str
    title_ko: str
    difficulty_level: int
    description_ko: str
    starter_code: str
    reference_solution: str
    test_harness_py: str


CHALLENGES: tuple[CodingChallengeSpec, ...] = (
    CodingChallengeSpec(
        slug="online_softmax",
        topic_slug="kv-cache-flash-paged-attention",
        title_ko="FlashAttention 핵심: 수치 안정 1-Pass Online Softmax 구현",
        difficulty_level=4,
        description_ko=(
            "스트리밍 타일링 환경처럼 입력 시퀀스 `xs`를 한 번의 루프로 훑어 최댓값 `m`과 정규화 분모 `d`를 갱신한 뒤 "
            "Softmax 확률 리스트를 반환하는 `online_softmax(xs: list[float]) -> list[float]` 함수를 구현하세요. "
            "`[1000.0, 1001.0, 999.0]` 같은 극대 로짓에서도 `OverflowError` 없이 정확히 동작해야 합니다."
        ),
        starter_code="""import math

def online_softmax(xs: list[float]) -> list[float]:
    # 1-pass running max (m) and running normalizer (d) update
    if not xs:
        return []
    m = -math.inf
    d = 0.0
    for x in xs:
        # TODO: update m_new and rescale d using math.exp(m - m_new)
        pass
    return [math.exp(x - m) / d for x in xs]
""",
        reference_solution="""import math

def online_softmax(xs: list[float]) -> list[float]:
    if not xs:
        return []
    m = -math.inf
    d = 0.0
    for x in xs:
        m_new = x if x > m else m
        d = d * math.exp(m - m_new) + math.exp(x - m_new)
        m = m_new
    return [math.exp(x - m) / d for x in xs]
""",
        test_harness_py="""
def _run_tests():
    results = []
    # Test 1: Standard vector
    out1 = online_softmax([1.0, 2.0, 3.0])
    ok1 = len(out1) == 3 and abs(sum(out1) - 1.0) < 1e-6 and abs(out1[2] - 0.66524096) < 1e-5
    results.append({"name": "standard_vector", "passed": ok1, "detail": f"out={out1[:3]}"})
    # Test 2: Large logits overflow safety (FlashAttention numerical stability)
    out2 = online_softmax([1000.0, 1001.0, 999.0])
    ok2 = len(out2) == 3 and abs(sum(out2) - 1.0) < 1e-6 and abs(out2[1] - 0.66524096) < 1e-5
    results.append({"name": "large_logits_no_overflow", "passed": ok2, "detail": f"out={[round(v, 5) for v in out2]}"})
    # Test 3: Negative logits & empty list
    out3 = online_softmax([-500.0, -500.0])
    ok3 = len(out3) == 2 and abs(out3[0] - 0.5) < 1e-6 and online_softmax([]) == []
    results.append({"name": "negative_and_empty", "passed": ok3, "detail": f"out={out3}"})
    return results
""",
    ),
    CodingChallengeSpec(
        slug="reciprocal_rank_fusion",
        topic_slug="hybrid-agentic-rag-graphrag",
        title_ko="Hybrid RAG 핵심: Reciprocal Rank Fusion (RRF) 융합기 구현",
        difficulty_level=4,
        description_ko=(
            "BM25, Dense, ColBERT 등 여러 검색기의 순위 리스트 `ranked_lists: list[list[str]]`를 받아 "
            "각 문서 `d`의 점수 `sum(1.0 / (k + rank))` (1-indexed rank)를 계산하고, "
            "점수 내림차순(동점 시 문서 ID 오름차순)으로 `list[tuple[str, float]]`를 반환하는 "
            "`rrf_fuse(ranked_lists: list[list[str]], k: int = 60)` 함수를 구현하세요."
        ),
        starter_code="""def rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    # Compute 1-indexed RRF score: sum(1.0 / (k + rank)) across all ranked lists
    scores: dict[str, float] = {}
    # TODO: accumulate scores and sort by (-score, doc_id)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
""",
        reference_solution="""def rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
""",
        test_harness_py="""
def _run_tests():
    results = []
    out1 = rrf_fuse([["docA", "docB", "docC"], ["docB", "docA", "docD"]], k=60)
    ok1 = (
        len(out1) == 4
        and out1[0][0] == "docA"
        and out1[1][0] == "docB"
        and abs(out1[0][1] - (1/61 + 1/62)) < 1e-9
    )
    results.append({"name": "two_retriever_tie_break", "passed": ok1, "detail": f"top2={out1[:2]}"})
    out2 = rrf_fuse([["x", "y"], ["z", "x"], ["x"]], k=10)
    ok2 = out2[0][0] == "x" and abs(out2[0][1] - (1/11 + 1/12 + 1/11)) < 1e-9
    results.append({"name": "three_retriever_boost", "passed": ok2, "detail": f"top1={out2[0]}"})
    out3 = rrf_fuse([], k=60)
    results.append({"name": "empty_input", "passed": out3 == [], "detail": f"out={out3}"})
    return results
""",
    ),
    CodingChallengeSpec(
        slug="roofline_arithmetic_intensity",
        topic_slug="gpu-memory-hierarchy-roofline",
        title_ko="GPU Roofline 모델: GEMM 산술 강도 및 메모리/연산 병목 판별기",
        difficulty_level=4,
        description_ko=(
            "행렬 곱 `(M, K) @ (K, N)`의 FLOPs(`2*M*N*K`)와 HBM 전송 바이트(`(M*K + K*N + M*N)*dtype_bytes`)로부터 "
            "산술 강도 `ai = flops / bytes`, GPU Ridge Point `ridge = (peak_tflops * 1e12) / (hbm_gb_s * 1e9)`, "
            "병목 상태(`'memory_bound'` 또는 `'compute_bound'`), 달성 TFLOPS `min(peak_tflops, ai * hbm_gb_s / 1000.0)`를 "
            "딕셔너리로 반환하는 `analyze_gemm_roofline(m, n, k, dtype_bytes, peak_tflops, hbm_gb_s)`를 구현하세요."
        ),
        starter_code="""def analyze_gemm_roofline(
    m: int,
    n: int,
    k: int,
    dtype_bytes: int = 2,
    peak_tflops: float = 989.0,
    hbm_gb_s: float = 3350.0,
) -> dict[str, float | str]:
    # TODO: compute flops, total_bytes, arithmetic_intensity, ridge_point, bottleneck, achieved_tflops
    return {
        "arithmetic_intensity": 0.0,
        "ridge_point": 0.0,
        "bottleneck": "memory_bound",
        "achieved_tflops": 0.0,
    }
""",
        reference_solution="""def analyze_gemm_roofline(
    m: int,
    n: int,
    k: int,
    dtype_bytes: int = 2,
    peak_tflops: float = 989.0,
    hbm_gb_s: float = 3350.0,
) -> dict[str, float | str]:
    flops = 2.0 * m * n * k
    total_bytes = float((m * k + k * n + m * n) * dtype_bytes)
    ai = flops / total_bytes
    ridge = (peak_tflops * 1000.0) / hbm_gb_s
    bottleneck = "memory_bound" if ai < ridge else "compute_bound"
    achieved = min(peak_tflops, (ai * hbm_gb_s) / 1000.0)
    return {
        "arithmetic_intensity": round(ai, 4),
        "ridge_point": round(ridge, 4),
        "bottleneck": bottleneck,
        "achieved_tflops": round(achieved, 4),
    }
""",
        test_harness_py="""
def _run_tests():
    results = []
    # Decode batch=1 (M=1, K=4096, N=4096, BF16) -> strongly memory_bound
    dec = analyze_gemm_roofline(1, 4096, 4096, 2, 989.0, 3350.0)
    ok1 = dec["bottleneck"] == "memory_bound" and abs(dec["arithmetic_intensity"] - 1.0) < 0.05 and dec["achieved_tflops"] < 5.0
    results.append({"name": "decode_batch1_memory_bound", "passed": ok1, "detail": str(dec)})
    # Prefill batch*seq=2048 -> compute_bound
    pre = analyze_gemm_roofline(2048, 4096, 4096, 2, 989.0, 3350.0)
    ok2 = pre["bottleneck"] == "compute_bound" and abs(pre["achieved_tflops"] - 989.0) < 1e-3
    results.append({"name": "prefill_2048_compute_bound", "passed": ok2, "detail": str(pre)})
    return results
""",
    ),
    CodingChallengeSpec(
        slug="ties_sign_election_merge",
        topic_slug="peft-distillation-model-merging",
        title_ko="Model Merging 핵심: TIES-Merging (Trim → Elect Sign → Disjoint Mean)",
        difficulty_level=4,
        description_ko=(
            "여러 파인튜닝 태스크 벡터 `task_vectors: list[list[float]]`에 대해 TIES-Merging 3단계를 구현하세요: "
            "① 각 벡터에서 절대값이 작은 하위 `trim_fraction` 비율 원소를 0으로 제거(Trim), "
            "② 좌표별로 양수 합 vs 음수 절대값 합을 비교해 우세 부호(Elect Sign) 결정, "
            "③ 우세 부호와 일치하는 비영(non-zero) 원소들만의 평균(Disjoint Mean)을 계산."
        ),
        starter_code="""def ties_merge(task_vectors: list[list[float]], trim_fraction: float = 0.2) -> list[float]:
    if not task_vectors:
        return []
    dim = len(task_vectors[0])
    # TODO: 1) Trim smallest |val| per vector, 2) Elect sign per coordinate, 3) Disjoint mean
    return [0.0] * dim
""",
        reference_solution="""def ties_merge(task_vectors: list[list[float]], trim_fraction: float = 0.2) -> list[float]:
    if not task_vectors:
        return []
    dim = len(task_vectors[0])
    trimmed: list[list[float]] = []
    drop_k = int(dim * trim_fraction)
    for vec in task_vectors:
        order = sorted(range(dim), key=lambda i: abs(vec[i]))
        drop_set = set(order[:drop_k])
        trimmed.append([0.0 if i in drop_set else float(vec[i]) for i in range(dim)])

    merged: list[float] = []
    for i in range(dim):
        pos_sum = sum(v[i] for v in trimmed if v[i] > 0.0)
        neg_sum = sum(abs(v[i]) for v in trimmed if v[i] < 0.0)
        if pos_sum == 0.0 and neg_sum == 0.0:
            merged.append(0.0)
            continue
        sign = 1.0 if pos_sum >= neg_sum else -1.0
        aligned = [v[i] for v in trimmed if v[i] * sign > 0.0]
        merged.append(sum(aligned) / len(aligned) if aligned else 0.0)
    return merged
""",
        test_harness_py="""
def _run_tests():
    results = []
    # 3 task vectors of dim=5, trim_fraction=0.2 (drops 1 smallest |val| per vector)
    out1 = ties_merge([[0.05, 0.8, -0.6, 0.4, 0.2], [0.9, -0.1, -0.5, 0.3, 0.01], [0.7, 0.6, 0.02, -0.2, 0.5]], 0.2)
    # Coord 0: trimmed -> [0.0, 0.9, 0.7] -> pos wins -> mean(0.9, 0.7) = 0.8
    # Coord 2: trimmed -> [-0.6, -0.5, 0.0] -> neg wins -> mean(-0.6, -0.5) = -0.55
    ok1 = abs(out1[0] - 0.8) < 1e-6 and abs(out1[2] - (-0.55)) < 1e-6
    results.append({"name": "trim_elect_disjoint_mean", "passed": ok1, "detail": f"out={[round(x, 4) for x in out1]}"})
    out2 = ties_merge([[1.0, -2.0], [3.0, -4.0]], 0.0)
    ok2 = abs(out2[0] - 2.0) < 1e-6 and abs(out2[1] - (-3.0)) < 1e-6
    results.append({"name": "no_trim_aligned_mean", "passed": ok2, "detail": f"out={out2}"})
    return results
""",
    ),
    CodingChallengeSpec(
        slug="prefix_cache_block_hits",
        topic_slug="context-engineering-constrained-decoding",
        title_ko="Context Engineering 핵심: KV Prefix Cache 블록 적중률 시뮬레이터",
        difficulty_level=4,
        description_ko=(
            "블록 단위 KV Prefix Cache(`cached_blocks: list[tuple[int, ...]]`)와 신규 프롬프트 토큰 시퀀스 "
            "`prompt_tokens: list[int]`를 받아, 블록 크기 `block_size` 단위로 앞쪽부터 연속 일치하는 블록 수와 "
            "재사용 토큰 비율(`hit_ratio`)을 계산하는 `prefix_cache_hit_ratio(cached_blocks, prompt_tokens, block_size=4)`를 구현하세요. "
            "Causal Mask 특성상 첫 불일치 블록 이후의 뒤쪽 블록은 절대 재사용할 수 없습니다."
        ),
        starter_code="""def prefix_cache_hit_ratio(
    cached_blocks: list[tuple[int, ...]],
    prompt_tokens: list[int],
    block_size: int = 4,
) -> dict[str, float | int]:
    # Stop immediately on the first mismatched block (autoregressive causal dependency)
    matched_blocks = 0
    # TODO: compare contiguous blocks of length block_size from index 0
    return {
        "matched_blocks": matched_blocks,
        "cached_tokens": matched_blocks * block_size,
        "hit_ratio": 0.0,
    }
""",
        reference_solution="""def prefix_cache_hit_ratio(
    cached_blocks: list[tuple[int, ...]],
    prompt_tokens: list[int],
    block_size: int = 4,
) -> dict[str, float | int]:
    if not prompt_tokens or block_size <= 0:
        return {"matched_blocks": 0, "cached_tokens": 0, "hit_ratio": 0.0}
    num_full_blocks = len(prompt_tokens) // block_size
    matched_blocks = 0
    for idx in range(min(len(cached_blocks), num_full_blocks)):
        block = tuple(prompt_tokens[idx * block_size : (idx + 1) * block_size])
        if block == cached_blocks[idx]:
            matched_blocks += 1
        else:
            break
    cached_tokens = matched_blocks * block_size
    return {
        "matched_blocks": matched_blocks,
        "cached_tokens": cached_tokens,
        "hit_ratio": round(cached_tokens / len(prompt_tokens), 4),
    }
""",
        test_harness_py="""
def _run_tests():
    results = []
    cache = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)]
    # Dynamic content appended at the end -> 100% prefix reuse of first 3 blocks
    good = prefix_cache_hit_ratio(cache, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 99, 100, 101, 102], 4)
    ok1 = good["matched_blocks"] == 3 and good["cached_tokens"] == 12 and abs(good["hit_ratio"] - 0.75) < 1e-6
    results.append({"name": "append_only_prefix_hit", "passed": ok1, "detail": str(good)})
    # Mutating 1 timestamp token at index 0 -> 0% cache hit despite identical tail!
    bad = prefix_cache_hit_ratio(cache, [999, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4)
    ok2 = bad["matched_blocks"] == 0 and bad["cached_tokens"] == 0 and bad["hit_ratio"] == 0.0
    results.append({"name": "top_mutation_invalidates_all", "passed": ok2, "detail": str(bad)})
    return results
""",
    ),
)

CHALLENGE_BY_SLUG: dict[str, CodingChallengeSpec] = {c.slug: c for c in CHALLENGES}


def validate_code_ast(source_code: str) -> tuple[bool, str]:
    """Strictly validate user Python code against a pure-algorithm AST allowlist."""
    if not source_code or not source_code.strip():
        return False, "Empty submission."
    if len(source_code) > MAX_CODE_CHARS:
        return False, f"Code exceeds max length ({MAX_CODE_CHARS} chars)."
    if len(source_code.splitlines()) > MAX_CODE_LINES:
        return False, f"Code exceeds max line count ({MAX_CODE_LINES} lines)."

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    return False, f"Forbidden import blocked by sandbox AST policy: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                return False, f"Forbidden from-import blocked by sandbox AST policy: '{node.module}'"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False, f"Dunder attribute access blocked by sandbox AST policy: '{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_CALL_NAMES:
                return False, f"Forbidden identifier blocked by sandbox AST policy: '{node.id}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return False, f"Forbidden call blocked by sandbox AST policy: '{node.func.id}()'"
    return True, "ast_verified_safe"


def list_coding_challenges() -> list[dict[str, Any]]:
    return [
        {
            "slug": c.slug,
            "topic_slug": c.topic_slug,
            "title_ko": c.title_ko,
            "difficulty_level": c.difficulty_level,
            "description_ko": c.description_ko,
            "starter_code": c.starter_code,
        }
        for c in CHALLENGES
    ]


def run_coding_challenge(
    conn: sqlite3.Connection | None,
    challenge_slug: str,
    user_code: str,
    user_id: str = "owner",
    promote_mastery: bool = True,
) -> dict[str, Any]:
    """Validate AST, execute in isolated subprocess with 3s timeout, and promote ADR-0004 mastery on 100% pass."""
    spec = CHALLENGE_BY_SLUG.get(challenge_slug)
    if not spec:
        raise ValueError(f"Unknown coding challenge: {challenge_slug}")

    safe, security_msg = validate_code_ast(user_code)
    if not safe:
        return {
            "challenge_slug": spec.slug,
            "topic_slug": spec.topic_slug,
            "passed": False,
            "passed_count": 0,
            "total_tests": 0,
            "elapsed_ms": 0.0,
            "security_check": {"allowed": False, "reason": security_msg},
            "test_results": [],
            "error": security_msg,
            "mastery_update": None,
        }

    runner_script = (
        "import json, math, statistics, collections, itertools, functools\n"
        f"{user_code}\n\n"
        f"{spec.test_harness_py}\n\n"
        "try:\n"
        "    _res = _run_tests()\n"
        "    print(json.dumps({'ok': True, 'results': _res}))\n"
        "except Exception as _exc:\n"
        "    print(json.dumps({'ok': False, 'error': f'{type(_exc).__name__}: {_exc}', 'results': []}))\n"
    )

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-"],
            input=runner_script,
            text=True,
            capture_output=True,
            timeout=SUBPROCESS_TIMEOUT_SEC,
            shell=False,
            env={"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
        )
    except subprocess.TimeoutExpired:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "challenge_slug": spec.slug,
            "topic_slug": spec.topic_slug,
            "passed": False,
            "passed_count": 0,
            "total_tests": 0,
            "elapsed_ms": elapsed_ms,
            "security_check": {"allowed": True, "reason": security_msg},
            "test_results": [],
            "error": f"Execution timed out after {SUBPROCESS_TIMEOUT_SEC}s (infinite loop or excessive work).",
            "mastery_update": None,
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()

    parsed: dict[str, Any] = {}
    if stdout:
        last_line = stdout.splitlines()[-1]
        try:
            parsed = json.loads(last_line)
        except json.JSONDecodeError:
            parsed = {"ok": False, "error": f"Non-JSON output: {last_line[:240]}", "results": []}
    else:
        parsed = {"ok": False, "error": stderr[:300] or f"Process exited with code {proc.returncode}", "results": []}

    test_results = list(parsed.get("results") or [])
    passed_count = sum(1 for t in test_results if t.get("passed"))
    total_tests = len(test_results)
    all_passed = bool(parsed.get("ok")) and total_tests > 0 and passed_count == total_tests

    mastery_update = None
    if all_passed and promote_mastery and conn is not None:
        topic_row = conn.execute(
            "SELECT id FROM tech_topics WHERE slug = ?",
            (spec.topic_slug,),
        ).fetchone()
        if topic_row:
            topic_id = int(topic_row["id"])
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO learning_sessions (
                    user_id, topic_id, session_mode, duration_minutes, summary_ko, user_confirmed, created_at
                ) VALUES (?, ?, 'desk', 10, ?, 1, ?)
                """,
                (user_id, topic_id, f"Lv.4 코딩 챌린지 100% 통과: {spec.title_ko}", now),
            )
            mastery_update = recompute_skill_state(
                conn,
                topic_id=topic_id,
                latest_level=4,
                latest_score=100.0,
                missed_prereq_slugs=[],
                user_id=user_id,
            )

    return {
        "challenge_slug": spec.slug,
        "topic_slug": spec.topic_slug,
        "passed": all_passed,
        "passed_count": passed_count,
        "total_tests": total_tests,
        "elapsed_ms": elapsed_ms,
        "security_check": {"allowed": True, "reason": security_msg},
        "test_results": test_results,
        "error": parsed.get("error") if not parsed.get("ok") else None,
        "mastery_update": mastery_update,
    }
