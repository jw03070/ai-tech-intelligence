"""ADR-0004: Assessment Grading, Rubric Challenge/Override, 7-State Mastery Machine & Spaced Repetition."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

from apps.api.db import utc_now_iso

SPACED_INTERVAL_DAYS = (1, 3, 7, 14, 30)

STATE_RANK = {
    "unstarted": 0,
    "studying": 1,
    "concept_understood": 2,
    "principle_explainable": 3,
    "applicable": 4,
    "research_ready": 5,
}

RANK_TO_STATE = {v: k for k, v in STATE_RANK.items()}

STATE_LABELS_KO = {
    "unstarted": "미학습",
    "studying": "학습 중",
    "concept_understood": "개념 이해",
    "principle_explainable": "원리 설명 가능",
    "applicable": "응용 가능",
    "research_ready": "연구 수준",
    "review_needed": "복습 필요",
}


def record_study_activity(
    conn: sqlite3.Connection,
    topic_slug: str,
    mode: str = "desk",
    duration_minutes: int = 15,
    summary_ko: str = "Study 문서 학습",
    user_confirmed: bool = True,
    client_event_id: str | None = None,
    user_id: str = "owner",
) -> dict[str, Any]:
    """Records reading/listening activity. Strictly capped at `studying` (never promotes mastery without assessment)."""
    if not user_confirmed:
        raise PermissionError("ADR-0003: Learning session write requires explicit user_confirmed=True.")

    if client_event_id:
        dup = conn.execute(
            "SELECT id FROM learning_sessions WHERE client_event_id = ?",
            (client_event_id,),
        ).fetchone()
        if dup:
            return {"status": "duplicate_ignored", "session_id": int(dup["id"])}

    topic = conn.execute("SELECT id, slug FROM tech_topics WHERE slug = ?", (topic_slug,)).fetchone()
    if not topic:
        raise ValueError(f"Unknown topic_slug: {topic_slug}")
    topic_id = int(topic["id"])
    now = utc_now_iso()

    cur = conn.execute(
        """
        INSERT INTO learning_sessions (
            user_id, topic_id, session_mode, duration_minutes, summary_ko,
            user_confirmed, client_event_id, created_at
        ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (user_id, topic_id, mode, duration_minutes, summary_ko, client_event_id, now),
    )

    state_row = conn.execute(
        "SELECT current_state, peak_state FROM skill_states WHERE user_id = ? AND topic_id = ?",
        (user_id, topic_id),
    ).fetchone()
    if not state_row:
        conn.execute(
            """
            INSERT INTO skill_states (user_id, topic_id, current_state, peak_state, last_studied_at, updated_at)
            VALUES (?, ?, 'studying', 'studying', ?, ?)
            """,
            (user_id, topic_id, now, now),
        )
        new_state = "studying"
    else:
        cur_s = state_row["current_state"]
        peak_s = state_row["peak_state"]
        new_state = "studying" if cur_s == "unstarted" else cur_s
        new_peak = "studying" if peak_s == "unstarted" else peak_s
        conn.execute(
            """
            UPDATE skill_states
            SET current_state = ?, peak_state = ?, last_studied_at = ?, updated_at = ?
            WHERE user_id = ? AND topic_id = ?
            """,
            (new_state, new_peak, now, now, user_id, topic_id),
        )

    return {"status": "recorded", "session_id": int(cur.lastrowid), "current_state": new_state}


def start_assessment_session(
    conn: sqlite3.Connection,
    topic_slug: str,
    target_level: int = 2,
    mode: str = "desk",
    max_questions: int = 6,
    user_id: str = "owner",
) -> dict[str, Any]:
    """Creates an assessment session while masking answers and rubrics before submission."""
    topic = conn.execute("SELECT id, slug, name_ko FROM tech_topics WHERE slug = ?", (topic_slug,)).fetchone()
    if not topic:
        raise ValueError(f"Unknown topic_slug: {topic_slug}")
    topic_id = int(topic["id"])
    now = utc_now_iso()

    is_voice_commute = mode in ("commute_pwa", "oral", "external_voice")
    if target_level <= 2:
        level_clause = "level IN (1, 2)"
    else:
        level_clause = f"level = {int(target_level)}"

    rows = conn.execute(
        f"""
        SELECT * FROM questions
        WHERE topic_id = ? AND {level_clause} AND approval_status = 'approved'
        ORDER BY level ASC, id ASC
        """,
        (topic_id,),
    ).fetchall()

    if not rows:
        # Fallback to any available questions for this topic
        rows = conn.execute(
            "SELECT * FROM questions WHERE topic_id = ? AND approval_status = 'approved' ORDER BY level ASC, id ASC",
            (topic_id,),
        ).fetchall()

    selected = []
    saved_for_desk_count = 0
    for r in rows:
        if is_voice_commute and not int(r["commute_compatible"]):
            # ADR-0003: Automatically defer coding/long math derivations during hands-free commute
            conn.execute(
                """
                INSERT INTO review_tasks (user_id, topic_id, trigger_reason, source_question_id, due_at, status, created_at)
                VALUES (?, ?, 'saved_for_desk', ?, ?, 'pending', ?)
                """,
                (user_id, topic_id, int(r["id"]), now, now),
            )
            saved_for_desk_count += 1
            continue
        selected.append(r)
        if len(selected) >= max_questions:
            break

    if not selected:
        raise ValueError(f"No matching questions available for topic '{topic_slug}' (mode={mode}).")

    q_ids = [int(r["id"]) for r in selected]
    cur = conn.execute(
        """
        INSERT INTO assessments (user_id, topic_id, target_level, mode, question_ids_json, status, started_at)
        VALUES (?, ?, ?, ?, ?, 'in_progress', ?)
        """,
        (user_id, topic_id, target_level, mode, json.dumps(q_ids), now),
    )
    assessment_id = int(cur.lastrowid)

    masked_questions = [
        {
            "id": int(r["id"]),
            "level": int(r["level"]),
            "question_type": r["question_type"],
            "prompt_ko": r["prompt_ko"],
            "options": json.loads(r["options_json"] or "[]"),
            "commute_compatible": bool(r["commute_compatible"]),
        }
        for r in selected
    ]
    return {
        "assessment_id": assessment_id,
        "topic_slug": topic["slug"],
        "topic_name_ko": topic["name_ko"],
        "target_level": target_level,
        "mode": mode,
        "saved_for_desk_count": saved_for_desk_count,
        "questions": masked_questions,
    }


def _normalize_choice(ans: str) -> str:
    cleaned = (ans or "").strip()
    m = re.match(r"^([A-Da-d])(?:[\.\)\s:]|$)", cleaned)
    if m and len(cleaned) <= 3:
        return m.group(1).upper()
    return cleaned.lower()


def grade_single_question(question_row: sqlite3.Row, user_answer: str) -> dict[str, Any]:
    q_type = question_row["question_type"]
    correct = (question_row["correct_answer"] or "").strip()
    options = json.loads(question_row["options_json"] or "[]")
    rubric = json.loads(question_row["rubric_checkpoints_json"] or "[]")
    ans = (user_answer or "").strip()

    if q_type in ("mcq", "ox", "short_answer"):
        norm_user = _normalize_choice(ans)
        norm_corr = _normalize_choice(correct)

        # Also check if correct is 'B' and user submitted the full option text 'B. ...' or vice versa
        matched = norm_user == norm_corr
        if not matched and options:
            for idx, opt in enumerate(options):
                letter = chr(ord("A") + idx)
                opt_clean = opt.strip().lower()
                opt_body = re.sub(r"^[A-Da-d][\.\)\s]+", "", opt.strip()).lower()
                if norm_corr in (letter.lower(), opt_clean, opt_body) and norm_user in (
                    letter.lower(),
                    opt_clean,
                    opt_body,
                ):
                    matched = True
                    break

        score = 100.0 if matched else 0.0
        return {
            "score": score,
            "confidence": 1.0,
            "checkpoints": [],
            "misconceptions": [] if matched else [f"핵심 개념 오답 (정답: {correct})"],
            "feedback_ko": (
                f"정답입니다! {question_row['explanation_ko']}"
                if matched
                else f"오답입니다 (정답: {correct}). 해설: {question_row['explanation_ko']}"
            ),
        }

    # Rubric-based grading for calculation, essay, oral, code
    ans_lower = ans.lower()
    if rubric:
        earned = 0.0
        total_weight = sum(float(cp.get("weight", 25)) for cp in rubric) or 100.0
        cp_results = []
        missing_concepts = []
        for cp in rubric:
            kws = [str(k).lower() for k in cp.get("keywords", []) if str(k).strip()]
            weight = float(cp.get("weight", 25))
            hit = any(kw in ans_lower for kw in kws) if kws else (len(ans_lower) >= 25)
            if hit:
                earned += weight
            else:
                missing_concepts.append(str(cp.get("concept", "")))
            cp_results.append(
                {
                    "id": cp.get("id", ""),
                    "concept": cp.get("concept", ""),
                    "weight": weight,
                    "passed": hit,
                    "expected_keywords": kws[:4],
                }
            )
        score = round((earned / total_weight) * 100.0, 1)
        # Calculation exact answer shortcut
        if q_type == "calculation" and correct and correct.lower() in ans_lower:
            score = max(score, 90.0 if len(ans_lower) > len(correct) + 5 else 80.0)

        feedback = (
            f"루브릭 채점 {score}점. "
            + (f"보완 필요 체크포인트: {', '.join(missing_concepts)}. " if missing_concepts else "모든 핵심 체크포인트를 충족했습니다! ")
            + f"참고 해설: {question_row['explanation_ko']}"
        )
        return {
            "score": score,
            "confidence": 0.84,
            "checkpoints": cp_results,
            "misconceptions": missing_concepts,
            "feedback_ko": feedback,
        }

    # Fallback exact/substring comparison
    hit = bool(correct and correct.lower() in ans_lower)
    return {
        "score": 100.0 if hit else 0.0,
        "confidence": 0.8,
        "checkpoints": [],
        "misconceptions": [] if hit else ["핵심 수식/키워드 누락"],
        "feedback_ko": question_row["explanation_ko"],
    }


def recompute_skill_state(
    conn: sqlite3.Connection,
    topic_id: int,
    latest_level: int,
    latest_score: float,
    missed_prereq_slugs: list[str],
    user_id: str = "owner",
) -> dict[str, Any]:
    """Deterministic 7-State Mastery State Machine v1 & Spaced Repetition (ADR-0004)."""
    now_dt = datetime.now(UTC)
    now_iso = now_dt.replace(microsecond=0).isoformat()

    row = conn.execute(
        "SELECT * FROM skill_states WHERE user_id = ? AND topic_id = ?",
        (user_id, topic_id),
    ).fetchone()
    if not row:
        conn.execute(
            "INSERT INTO skill_states (user_id, topic_id, current_state, peak_state, updated_at) VALUES (?, ?, 'studying', 'studying', ?)",
            (user_id, topic_id, now_iso),
        )
        row = conn.execute(
            "SELECT * FROM skill_states WHERE user_id = ? AND topic_id = ?",
            (user_id, topic_id),
        ).fetchone()

    prev_state = row["current_state"]
    prev_peak = row["peak_state"] if row["peak_state"] in STATE_RANK else "studying"
    peak_rank = STATE_RANK.get(prev_peak, 1)
    cur_rank = STATE_RANK.get(prev_state, peak_rank if prev_state == "review_needed" else 1)
    interval_step = int(row["interval_step"] or 0)

    # Aggregate verified sample counts across all attempts for this topic
    totals = conn.execute(
        """
        SELECT
            COUNT(DISTINCT a.assessment_id) AS assess_cnt,
            COUNT(a.id) AS q_cnt,
            SUM(CASE WHEN q.level IN (1, 2) THEN 1 ELSE 0 END) AS lv12_cnt,
            SUM(CASE WHEN q.level = 3 THEN 1 ELSE 0 END) AS lv3_cnt
        FROM attempts a
        JOIN questions q ON q.id = a.question_id
        WHERE a.user_id = ? AND q.topic_id = ?
        """,
        (user_id, topic_id),
    ).fetchone()

    assess_cnt = int(totals["assess_cnt"] or 0)
    q_cnt = int(totals["q_cnt"] or 0)
    lv12_cnt = int(totals["lv12_cnt"] or 0)
    lv3_cnt = int(totals["lv3_cnt"] or 0)

    human_ver_doc = conn.execute(
        "SELECT 1 FROM study_documents WHERE topic_id = ? AND (human_verified = 1 OR reproduced = 1) LIMIT 1",
        (topic_id,),
    ).fetchone()

    # Determine promotion or review_needed transition
    if latest_score >= 80.0:
        if prev_state == "review_needed":
            cur_rank = max(cur_rank, peak_rank)

        if latest_level <= 2 and lv12_cnt >= 5:
            cur_rank = max(cur_rank, STATE_RANK["concept_understood"])
        elif latest_level == 3 and cur_rank >= STATE_RANK["concept_understood"] and lv3_cnt >= 3:
            cur_rank = max(cur_rank, STATE_RANK["principle_explainable"])
        elif latest_level == 4 and cur_rank >= STATE_RANK["principle_explainable"]:
            cur_rank = max(cur_rank, STATE_RANK["applicable"])
        elif latest_level == 5 and cur_rank >= STATE_RANK["applicable"]:
            cur_rank = max(cur_rank, STATE_RANK["research_ready"])

        if human_ver_doc and cur_rank >= STATE_RANK["applicable"]:
            cur_rank = STATE_RANK["research_ready"]

        peak_rank = max(peak_rank, cur_rank)
        new_state = RANK_TO_STATE[cur_rank]
        new_peak = RANK_TO_STATE[peak_rank]
        interval_step = min(interval_step + 1, len(SPACED_INTERVAL_DAYS) - 1) if assess_cnt > 1 else 0
    elif latest_score >= 75.0:
        # Borderline safe: retain state and current interval step
        new_state = RANK_TO_STATE[max(1, cur_rank)] if prev_state != "review_needed" else "review_needed"
        new_peak = RANK_TO_STATE[max(1, peak_rank)]
    else:
        # Score < 75%: trigger review_needed if already achieved concept_understood+, else stay studying
        new_peak = RANK_TO_STATE[max(1, peak_rank)]
        new_state = "review_needed" if peak_rank >= STATE_RANK["concept_understood"] else "studying"
        if latest_score < 70.0:
            interval_step = 0

    due_days = SPACED_INTERVAL_DAYS[interval_step]
    due_iso = (now_dt + timedelta(days=due_days)).replace(microsecond=0).isoformat()

    weak_note = (
        f"선수 개념 보강 권장: {', '.join(sorted(set(missed_prereq_slugs)))}"
        if missed_prereq_slugs and latest_score < 80.0
        else ""
    )

    conn.execute(
        """
        UPDATE skill_states
        SET current_state = ?, peak_state = ?, sample_assessments_count = ?,
            sample_questions_count = ?, last_score = ?, interval_step = ?,
            due_at = ?, weak_Point_note = ?, last_assessed_at = ?, updated_at = ?
        WHERE user_id = ? AND topic_id = ?
        """,
        (
            new_state,
            new_peak,
            assess_cnt,
            q_cnt,
            latest_score,
            interval_step,
            due_iso,
            weak_note,
            now_iso,
            now_iso,
            user_id,
            topic_id,
        ),
    )

    # Complete existing pending review tasks for this topic if passed, else schedule spaced/prerequisite tasks
    if latest_score >= 80.0:
        conn.execute(
            """
            UPDATE review_tasks SET status = 'completed', completed_at = ?
            WHERE user_id = ? AND topic_id = ? AND status = 'pending' AND trigger_reason != 'saved_for_desk'
            """,
            (now_iso, user_id, topic_id),
        )
        conn.execute(
            """
            INSERT INTO review_tasks (user_id, topic_id, trigger_reason, due_at, status, created_at)
            VALUES (?, ?, 'spaced_repetition', ?, 'pending', ?)
            """,
            (user_id, topic_id, due_iso, now_iso),
        )
    elif latest_score < 70.0:
        conn.execute(
            """
            INSERT INTO review_tasks (user_id, topic_id, trigger_reason, due_at, status, created_at)
            VALUES (?, ?, 'failed_attempt', ?, 'pending', ?)
            """,
            (user_id, topic_id, due_iso, now_iso),
        )
        for prereq_slug in sorted(set(missed_prereq_slugs)):
            p_row = conn.execute("SELECT id FROM tech_topics WHERE slug = ?", (prereq_slug,)).fetchone()
            if p_row:
                conn.execute(
                    """
                    INSERT INTO review_tasks (user_id, topic_id, trigger_reason, due_at, status, created_at)
                    VALUES (?, ?, 'weak_prerequisite', ?, 'pending', ?)
                    """,
                    (user_id, int(p_row["id"]), now_iso, now_iso),
                )

    return {
        "current_state": new_state,
        "current_state_ko": STATE_LABELS_KO[new_state],
        "peak_state": new_peak,
        "sample_assessments_count": assess_cnt,
        "sample_questions_count": q_cnt,
        "next_review_in_days": due_days,
        "due_at": due_iso,
        "weak_prerequisite_slugs": sorted(set(missed_prereq_slugs)) if latest_score < 80.0 else [],
    }


def submit_assessment_answers(
    conn: sqlite3.Connection,
    assessment_id: int,
    answers: list[dict[str, Any]],
    user_confirmed: bool = True,
    user_id: str = "owner",
) -> dict[str, Any]:
    """Grades submitted answers, records immutable version snapshots, and updates 7-state mastery."""
    if not user_confirmed:
        raise PermissionError("ADR-0003: Submitting assessment answers requires user_confirmed=True.")

    assess = conn.execute("SELECT * FROM assessments WHERE id = ? AND user_id = ?", (assessment_id, user_id)).fetchone()
    if not assess:
        raise ValueError(f"Assessment {assessment_id} not found.")

    now = utc_now_iso()
    answer_map = {int(a["question_id"]): str(a.get("answer", "")) for a in answers}
    q_ids = json.loads(assess["question_ids_json"] or "[]")

    graded_items = []
    missed_prereqs: list[str] = []
    scores: list[float] = []

    for qid in q_ids:
        q_row = conn.execute("SELECT * FROM questions WHERE id = ?", (qid,)).fetchone()
        if not q_row:
            continue
        u_ans = answer_map.get(qid, "")
        g = grade_single_question(q_row, u_ans)
        scores.append(g["score"])
        if g["score"] < 80.0 and q_row["prerequisite_topic_slug"]:
            missed_prereqs.append(q_row["prerequisite_topic_slug"])

        cur_att = conn.execute(
            """
            INSERT INTO attempts (
                assessment_id, user_id, question_id, document_version_snapshot_id,
                user_answer, auto_score, final_score, rubric_Result_json,
                misconceptions_json, feedback_ko, confidence, attempted_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                assessment_id,
                user_id,
                qid,
                q_row["document_version_id"],
                u_ans,
                g["score"],
                g["score"],
                json.dumps(g["checkpoints"], ensure_ascii=False),
                json.dumps(g["misconceptions"], ensure_ascii=False),
                g["feedback_ko"],
                g["confidence"],
                now,
            ),
        )
        graded_items.append(
            {
                "attempt_id": int(cur_att.lastrowid),
                "question_id": qid,
                "score": g["score"],
                "confidence": g["confidence"],
                "checkpoints": g["checkpoints"],
                "misconceptions": g["misconceptions"],
                "feedback_ko": g["feedback_ko"],
                "correct_answer": q_row["correct_answer"],
            }
        )

    avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0
    passed = 1 if avg_score >= 80.0 else 0
    conn.execute(
        """
        UPDATE assessments
        SET status = 'completed', total_score = ?, passed = ?, completed_at = ?
        WHERE id = ?
        """,
        (avg_score, passed, now, assessment_id),
    )

    skill_summary = recompute_skill_state(
        conn=conn,
        topic_id=int(assess["topic_id"]),
        latest_level=int(assess["target_level"]),
        latest_score=avg_score,
        missed_prereq_slugs=missed_prereqs,
        user_id=user_id,
    )
    return {
        "assessment_id": assessment_id,
        "total_score": avg_score,
        "passed": bool(passed),
        "attempts": graded_items,
        "skill_state": skill_summary,
    }


def override_attempt_score(
    conn: sqlite3.Connection,
    attempt_id: int,
    new_score: float,
    reason: str,
    user_id: str = "owner",
) -> dict[str, Any]:
    """ADR-0004: User dispute/override mechanism for AI/rubric grading uncertainty."""
    if not (0.0 <= new_score <= 100.0):
        raise ValueError("new_score must be between 0 and 100.")
    att = conn.execute("SELECT * FROM attempts WHERE id = ? AND user_id = ?", (attempt_id, user_id)).fetchone()
    if not att:
        raise ValueError(f"Attempt {attempt_id} not found.")

    conn.execute(
        """
        UPDATE attempts
        SET final_score = ?, overridden_by_user = 1, override_reason = ?
        WHERE id = ?
        """,
        (new_score, reason.strip(), attempt_id),
    )

    assess_id = int(att["assessment_id"])
    rows = conn.execute("SELECT final_score FROM attempts WHERE assessment_id = ?", (assess_id,)).fetchall()
    avg_score = round(sum(float(r["final_score"]) for r in rows) / len(rows), 1)
    passed = 1 if avg_score >= 80.0 else 0
    conn.execute("UPDATE assessments SET total_score = ?, passed = ? WHERE id = ?", (avg_score, passed, assess_id))

    assess = conn.execute("SELECT topic_id, target_level FROM assessments WHERE id = ?", (assess_id,)).fetchone()
    skill_summary = recompute_skill_state(
        conn=conn,
        topic_id=int(assess["topic_id"]),
        latest_level=int(assess["target_level"]),
        latest_score=avg_score,
        missed_prereq_slugs=[],
        user_id=user_id,
    )
    return {
        "attempt_id": attempt_id,
        "assessment_id": assess_id,
        "updated_total_score": avg_score,
        "passed": bool(passed),
        "skill_state": skill_summary,
    }


def refresh_overdue_skill_states(conn: sqlite3.Connection, user_id: str = "owner") -> int:
    """Transitions topics overdue by >7 days past `due_at` into `review_needed` while preserving `peak_state`."""
    threshold_iso = (datetime.now(UTC) - timedelta(days=7)).replace(microsecond=0).isoformat()
    cur = conn.execute(
        """
        UPDATE skill_states
        SET current_state = 'review_needed', updated_at = ?
        WHERE user_id = ?
          AND current_state IN ('concept_understood', 'principle_explainable', 'applicable', 'research_ready')
          AND due_at IS NOT NULL
          AND due_at < ?
        """,
        (utc_now_iso(), user_id, threshold_iso),
    )
    return int(cur.rowcount)
