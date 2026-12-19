"""Database access layer strictly scoped to the isolated py_ai_rw PostgreSQL role."""

from __future__ import annotations

import json
import uuid
from typing import Any

import asyncpg

from app.config import get_settings

_pool: asyncpg.Pool | None = None


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"


async def init_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        settings = get_settings()
        # STRICT SECURITY INVARIANT: Python AI ONLY connects as py_ai_rw (zero core_identity access)
        _pool = await asyncpg.create_pool(dsn=settings.database.py_ai_dsn, min_size=1, max_size=10)
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("Database pool has not been initialized.")
    return _pool


async def upsert_blind_profile(
    *,
    candidate_id: str,
    public_handle: str,
    primary_track: str,
    blinded_claims_json: dict[str, Any],
    extracted_skills: list[str],
    scrubber_version: str,
    embedding_version: str,
    skill_embedding: list[float],
) -> dict[str, Any]:
    pool = get_pool()
    vec_str = _vector_literal(skill_embedding)
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO blind_assessment.blind_profiles (
                candidate_id, public_handle, primary_track, blinded_claims_json,
                extracted_skills, scrubber_version, embedding_version, skill_embedding, updated_at
            )
            VALUES ($1::uuid, $2, $3, $4::jsonb, $5::text[], $6, $7, $8::vector, NOW())
            ON CONFLICT (candidate_id) DO UPDATE SET
                primary_track       = EXCLUDED.primary_track,
                blinded_claims_json = EXCLUDED.blinded_claims_json,
                extracted_skills    = EXCLUDED.extracted_skills,
                scrubber_version    = EXCLUDED.scrubber_version,
                embedding_version   = EXCLUDED.embedding_version,
                skill_embedding     = EXCLUDED.skill_embedding,
                updated_at          = NOW()
            RETURNING candidate_id, public_handle, primary_track, blinded_claims_json,
                      extracted_skills, scrubber_version, embedding_version, updated_at
            """,
            candidate_id,
            public_handle,
            primary_track,
            json.dumps(blinded_claims_json),
            extracted_skills,
            scrubber_version,
            embedding_version,
            vec_str,
        )
    return _decode_profile_row(row)


def _decode_profile_row(row: asyncpg.Record) -> dict[str, Any]:
    data = dict(row)
    data["candidate_id"] = str(data["candidate_id"])
    if isinstance(data["blinded_claims_json"], str):
        data["blinded_claims_json"] = json.loads(data["blinded_claims_json"])
    return data


async def get_blind_profile(candidate_id: str) -> dict[str, Any] | None:
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT candidate_id, public_handle, primary_track, blinded_claims_json,
                   extracted_skills, scrubber_version, embedding_version, updated_at
            FROM blind_assessment.blind_profiles
            WHERE candidate_id = $1::uuid
            """,
            candidate_id,
        )
    return _decode_profile_row(row) if row else None


async def create_assessment_session(
    *,
    candidate_id: str,
    role_track: str,
    rubric_version: str,
    max_turns: int,
) -> dict[str, Any]:
    pool = get_pool()
    session_id = str(uuid.uuid4())
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO blind_assessment.assessment_sessions (
                id, candidate_id, role_track, rubric_version, status, current_turn, max_turns
            )
            VALUES ($1::uuid, $2::uuid, $3, $4, 'IN_PROGRESS', 1, $5)
            RETURNING id, candidate_id, role_track, rubric_version, status, current_turn, max_turns,
                      cheat_signals_json, integrity_tier, started_at, completed_at
            """,
            session_id,
            candidate_id,
            role_track,
            rubric_version,
            max_turns,
        )
    return _decode_session_row(row)


def _decode_session_row(row: asyncpg.Record) -> dict[str, Any]:
    data = dict(row)
    data["id"] = str(data["id"])
    data["candidate_id"] = str(data["candidate_id"])
    if isinstance(data.get("cheat_signals_json"), str):
        data["cheat_signals_json"] = json.loads(data["cheat_signals_json"])
    return data


def _decode_turn_row(row: asyncpg.Record) -> dict[str, Any]:
    data = dict(row)
    data["id"] = str(data["id"])
    data["session_id"] = str(data["session_id"])
    if data.get("paste_char_ratio") is not None:
        data["paste_char_ratio"] = float(data["paste_char_ratio"])
    return data


async def insert_question_turn(
    *,
    session_id: str,
    turn_index: int,
    target_dimension: str,
    difficulty_level: int,
    question_text: str,
) -> dict[str, Any]:
    pool = get_pool()
    turn_id = str(uuid.uuid4())
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO blind_assessment.assessment_turns (
                id, session_id, turn_index, target_dimension, difficulty_level, question_text
            )
            VALUES ($1::uuid, $2::uuid, $3, $4, $5, $6)
            RETURNING id, session_id, turn_index, target_dimension, difficulty_level,
                      question_text, answer_text, response_latency_ms, paste_char_ratio, created_at
            """,
            turn_id,
            session_id,
            turn_index,
            target_dimension,
            difficulty_level,
            question_text,
        )
        await conn.execute(
            """
            UPDATE blind_assessment.assessment_sessions
            SET current_turn = $2
            WHERE id = $1::uuid
            """,
            session_id,
            turn_index,
        )
    return _decode_turn_row(row)


async def record_turn_answer(
    *,
    session_id: str,
    turn_index: int,
    answer_text: str,
    response_latency_ms: int,
    paste_char_ratio: float,
) -> None:
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE blind_assessment.assessment_turns
            SET answer_text = $3,
                response_latency_ms = $4,
                paste_char_ratio = $5
            WHERE session_id = $1::uuid AND turn_index = $2
            """,
            session_id,
            turn_index,
            answer_text,
            response_latency_ms,
            round(min(1.0, max(0.0, paste_char_ratio)), 3),
        )


async def get_session_with_turns(session_id: str) -> dict[str, Any] | None:
    pool = get_pool()
    async with pool.acquire() as conn:
        session_row = await conn.fetchrow(
            """
            SELECT s.id, s.candidate_id, p.public_handle, s.role_track, s.rubric_version,
                   s.status, s.current_turn, s.max_turns, s.cheat_signals_json,
                   s.integrity_tier, s.started_at, s.completed_at
            FROM blind_assessment.assessment_sessions s
            JOIN blind_assessment.blind_profiles p ON p.candidate_id = s.candidate_id
            WHERE s.id = $1::uuid
            """,
            session_id,
        )
        if session_row is None:
            return None
        turn_rows = await conn.fetch(
            """
            SELECT id, session_id, turn_index, target_dimension, difficulty_level,
                   question_text, answer_text, response_latency_ms, paste_char_ratio, created_at
            FROM blind_assessment.assessment_turns
            WHERE session_id = $1::uuid
            ORDER BY turn_index ASC
            """,
            session_id,
        )
    session = _decode_session_row(session_row)
    session["turns"] = [_decode_turn_row(r) for r in turn_rows]
    return session


async def mark_session_grading_queued(
    *,
    session_id: str,
    cheat_signals_json: dict[str, Any],
    integrity_tier: str,
) -> None:
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE blind_assessment.assessment_sessions
            SET status = 'GRADING_QUEUED',
                cheat_signals_json = $2::jsonb,
                integrity_tier = $3
            WHERE id = $1::uuid
            """,
            session_id,
            json.dumps(cheat_signals_json),
            integrity_tier,
        )


async def mark_session_failed(session_id: str) -> None:
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE blind_assessment.assessment_sessions SET status = 'FAILED' WHERE id = $1::uuid",
            session_id,
        )


async def save_scorecard_and_complete_session(
    *,
    session_id: str,
    candidate_id: str,
    role_track: str,
    score_fundamentals: int,
    score_problem_solving: int,
    score_system_tradeoffs: int,
    score_logic_clarity: int,
    evidence_citations: list[dict[str, Any]],
    verified_skills: dict[str, float],
    strengths: list[str],
    rejection_risks: list[str],
    learning_plan: dict[str, Any],
    grader_adapter_version: str,
    coach_adapter_version: str,
    rubric_hash: str,
) -> str:
    pool = get_pool()
    scorecard_id = str(uuid.uuid4())
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                """
                INSERT INTO blind_assessment.scorecards (
                    id, session_id, candidate_id, role_track,
                    score_fundamentals, score_problem_solving, score_system_tradeoffs, score_logic_clarity,
                    evidence_citations_json, verified_skills_json, strengths_json,
                    rejection_risks_json, learning_plan_json,
                    grader_adapter_version, coach_adapter_version, rubric_hash
                )
                VALUES (
                    $1::uuid, $2::uuid, $3::uuid, $4,
                    $5, $6, $7, $8,
                    $9::jsonb, $10::jsonb, $11::jsonb,
                    $12::jsonb, $13::jsonb,
                    $14, $15, $16
                )
                ON CONFLICT (session_id) DO UPDATE SET
                    score_fundamentals      = EXCLUDED.score_fundamentals,
                    score_problem_solving   = EXCLUDED.score_problem_solving,
                    score_system_tradeoffs  = EXCLUDED.score_system_tradeoffs,
                    score_logic_clarity     = EXCLUDED.score_logic_clarity,
                    evidence_citations_json = EXCLUDED.evidence_citations_json,
                    verified_skills_json    = EXCLUDED.verified_skills_json,
                    strengths_json          = EXCLUDED.strengths_json,
                    rejection_risks_json    = EXCLUDED.rejection_risks_json,
                    learning_plan_json      = EXCLUDED.learning_plan_json,
                    grader_adapter_version  = EXCLUDED.grader_adapter_version,
                    coach_adapter_version   = EXCLUDED.coach_adapter_version,
                    rubric_hash             = EXCLUDED.rubric_hash
                RETURNING id
                """,
                scorecard_id,
                session_id,
                candidate_id,
                role_track,
                score_fundamentals,
                score_problem_solving,
                score_system_tradeoffs,
                score_logic_clarity,
                json.dumps(evidence_citations),
                json.dumps(verified_skills),
                json.dumps(strengths),
                json.dumps(rejection_risks),
                json.dumps(learning_plan),
                grader_adapter_version,
                coach_adapter_version,
                rubric_hash,
            )
            saved_id = str(row["id"])
            await conn.execute(
                """
                UPDATE blind_assessment.assessment_sessions
                SET status = 'COMPLETED', completed_at = NOW()
                WHERE id = $1::uuid
                """,
                session_id,
            )
    return saved_id


async def get_scorecard_by_session(session_id: str) -> dict[str, Any] | None:
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT sc.id, sc.session_id, p.public_handle, sc.role_track,
                   sc.score_fundamentals, sc.score_problem_solving,
                   sc.score_system_tradeoffs, sc.score_logic_clarity,
                   sc.canonical_total, sc.evidence_citations_json,
                   sc.verified_skills_json, sc.strengths_json,
                   sc.rejection_risks_json, sc.learning_plan_json,
                   sc.grader_adapter_version, sc.coach_adapter_version,
                   sc.rubric_hash, sc.created_at
            FROM blind_assessment.scorecards sc
            JOIN blind_assessment.blind_profiles p ON p.candidate_id = sc.candidate_id
            WHERE sc.session_id = $1::uuid
            """,
            session_id,
        )
    if row is None:
        return None
    data = dict(row)
    data["id"] = str(data["id"])
    data["session_id"] = str(data["session_id"])
    for key in ("evidence_citations_json", "verified_skills_json", "strengths_json", "rejection_risks_json", "learning_plan_json"):
        if isinstance(data[key], str):
            data[key] = json.loads(data[key])
    return data


async def get_vacancy_for_prep(vacancy_id: str) -> dict[str, Any] | None:
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id, title, role_track, must_have_skills, nice_to_have_skills, blind_jd_summary
            FROM blind_assessment.vacancies
            WHERE id = $1::uuid
            """,
            vacancy_id,
        )
    if row is None:
        return None
    d = dict(row)
    d["id"] = str(d["id"])
    return d
