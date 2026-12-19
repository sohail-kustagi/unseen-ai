"""Async Grading Pipeline: grader-lora -> Deterministic Quote Verifier -> coach-lora -> Postgres + SSE."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from typing import Any

from app import db
from app.config import get_settings
from app.inference import get_inference_router
from app.mcp_server import compute_rubric_hash, get_role_rubric, verify_quote_against_turns
from app.schemas import (
    AssessmentSSEEvent,
    CoachPlanOutput,
    DimensionEvaluation,
    GraderScorecardOutput,
    RoleTrack,
    RubricDimension,
)

logger = logging.getLogger(__name__)

# In-process SSE subscriber queues (reliable even if Redis pub/sub drops during rapid local runs)
_SSE_SUBSCRIBERS: dict[str, list[asyncio.Queue[AssessmentSSEEvent]]] = defaultdict(list)
_LATEST_EVENTS: dict[str, AssessmentSSEEvent] = {}

ALL_DIMENSIONS: tuple[RubricDimension, ...] = (
    "fundamentals",
    "problem_solving_debugging",
    "system_tradeoffs",
    "logic_clarity",
)

GRADER_SYSTEM_PROMPT = """You are Unseen Talent's strict, unbiased technical rubric grader.
CRITICAL FAIRNESS & ANTI-BLUFF RULES:
1. Evaluate EXACTLY all 4 dimensions: fundamentals, problem_solving_debugging, system_tradeoffs, logic_clarity.
2. Score scale per dimension (integer 0–3):
   - 0 = Unverified / incorrect / pure buzzword bluff without mechanism
   - 1 = Surface familiarity (names tools/patterns, fails to explain how or why)
   - 2 = Applied understanding (solid happy-path mechanics, misses edge cases)
   - 3 = Production-ready reasoning (accurate root-cause, edge cases, concrete trade-offs)
3. LINGUISTIC EQUITY: Non-native English grammar, typos, informal tone, or Hinglish phrases (e.g., "kyunki lock wait ho raha hai", "pehle index check karenge") MUST NEVER lower ANY score—including logic_clarity. Only judge technical reasoning and causal engineering steps.
4. ANTI-BLUFF: Confident fluent English stuffed with buzzwords (microservices, Kafka, Redis, sharding, eventual consistency) with NO causal explanation or mechanism MUST score 0 or 1.
5. VERBATIM CITATIONS: Every cited_evidence_quote MUST be copied word-for-word from the candidate's actual answer in cited_turn_index. Do NOT paraphrase or invent quotes."""

COACH_SYSTEM_PROMPT = """You are Unseen Talent's constructive technical career coach.
Given a verified 4-dimension technical scorecard and cited transcript quotes:
1. Write encouraging, concrete, zero-fluff feedback.
2. For each weak or partial dimension (prioritize lowest scores first), state the observed_gap, honest rejection_risk_if_unfixed, a concrete_practice_task, and estimated_hours (1–12).
3. Include 2–3 mock_drill_questions targeting the candidate's weakest area.
4. Never mention college names, grammar flaws, or English fluency."""


async def publish_sse_event(session_id: str, event: AssessmentSSEEvent, redis_client: Any = None) -> None:
    _LATEST_EVENTS[session_id] = event
    for q in list(_SSE_SUBSCRIBERS.get(session_id, [])):
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass
    if redis_client is not None:
        try:
            await redis_client.publish(f"sse:session:{session_id}", event.model_dump_json())
        except Exception as exc:  # noqa: BLE001
            logger.debug("Redis SSE publish skipped: %s", exc)


def subscribe_sse_events(session_id: str) -> tuple[asyncio.Queue[AssessmentSSEEvent], AssessmentSSEEvent | None]:
    q: asyncio.Queue[AssessmentSSEEvent] = asyncio.Queue(maxsize=32)
    _SSE_SUBSCRIBERS[session_id].append(q)
    return q, _LATEST_EVENTS.get(session_id)


def unsubscribe_sse_events(session_id: str, q: asyncio.Queue[AssessmentSSEEvent]) -> None:
    subs = _SSE_SUBSCRIBERS.get(session_id)
    if subs and q in subs:
        subs.remove(q)
        if not subs:
            _SSE_SUBSCRIBERS.pop(session_id, None)


def _normalize_four_dimensions(
    evals: list[DimensionEvaluation],
    turns: list[dict[str, Any]],
) -> list[DimensionEvaluation]:
    """Guarantee exactly one evaluation entry per canonical dimension in canonical order."""
    by_dim: dict[str, DimensionEvaluation] = {}
    for ev in evals:
        if ev.dimension not in by_dim:
            by_dim[ev.dimension] = ev

    fallback_turn = next((int(t["turn_index"]) for t in turns if t.get("answer_text")), 1)
    fallback_quote = next(
        (str(t["answer_text"]).strip()[:200] for t in turns if t.get("answer_text")),
        "No candidate answer recorded.",
    )
    if len(fallback_quote) < 10:
        fallback_quote = fallback_quote.ljust(10, ".")

    normalized: list[DimensionEvaluation] = []
    for dim in ALL_DIMENSIONS:
        if dim in by_dim:
            normalized.append(by_dim[dim])
        else:
            normalized.append(
                DimensionEvaluation(
                    dimension=dim,
                    score=1,
                    cited_turn_index=fallback_turn,
                    cited_evidence_quote=fallback_quote,
                    technical_justification="Insufficient independent signal captured for this dimension.",
                )
            )
    return normalized


async def run_grading_pipeline(session_id: str, redis_client: Any = None) -> str | None:
    """Execute end-to-end grading, deterministic evidence verification, coaching plan, and DB persistence."""
    settings = get_settings()
    try:
        session = await db.get_session_with_turns(session_id)
        if session is None:
            logger.error("Grading skipped: session %s not found", session_id)
            return None

        role_track: RoleTrack = session["role_track"]
        turns: list[dict[str, Any]] = session["turns"]
        rubric = get_role_rubric(role_track)
        rubric_hash = compute_rubric_hash()

        await publish_sse_event(
            session_id,
            AssessmentSSEEvent(stage="SCORING_RUBRIC", message="Evaluating 4 engineering dimensions against canonical rubric..."),
            redis_client,
        )

        transcript_text = "\n\n".join(
            f"Turn {t['turn_index']} (dimension={t['target_dimension']}, difficulty=L{t['difficulty_level']}):\n"
            f"Question: {t['question_text']}\n"
            f"Candidate Answer: {t.get('answer_text') or '(no answer)'}"
            for t in turns
        )

        grader_user_prompt = (
            f"ROLE TRACK: {role_track}\n"
            f"RUBRIC DIMENSIONS:\n{json.dumps(rubric['dimensions'], indent=2)}\n\n"
            f"FULL BLIND TRANSCRIPT:\n{transcript_text}\n\n"
            "Score all 4 dimensions (0–3) with exact verbatim cited_evidence_quote from the candidate's answers."
        )

        router = get_inference_router()
        raw_scorecard: GraderScorecardOutput = await router.generate_structured(
            role="grader",
            system_prompt=GRADER_SYSTEM_PROMPT,
            user_prompt=grader_user_prompt,
            schema_model=GraderScorecardOutput,
            temperature=0.0,
        )

        # Deterministic Anti-Hallucination Evidence Quote Verification
        await publish_sse_event(
            session_id,
            AssessmentSSEEvent(stage="VERIFYING_EVIDENCE", message="Verifying verbatim transcript quotes deterministically..."),
            redis_client,
        )

        normalized_evals = _normalize_four_dimensions(raw_scorecard.evaluations, turns)
        evidence_records: list[dict[str, Any]] = []
        dim_scores: dict[str, int] = {}

        for ev in normalized_evals:
            check = verify_quote_against_turns(
                cited_turn_index=ev.cited_turn_index,
                cited_evidence_quote=ev.cited_evidence_quote,
                turns=turns,
            )
            verified_quote = check["verified_quote"]
            if len(verified_quote) < 10:
                verified_quote = verified_quote.ljust(10, ".")
            evidence_records.append(
                {
                    "dimension": ev.dimension,
                    "score": ev.score,
                    "cited_turn_index": check["turn_index"],
                    "cited_evidence_quote": verified_quote,
                    "technical_justification": ev.technical_justification,
                    "verifier_overlap_score": check["verifier_overlap_score"],
                    "verified": check["verified"],
                }
            )
            dim_scores[ev.dimension] = int(ev.score)

        # Personalized Coaching Plan (coach-lora)
        await publish_sse_event(
            session_id,
            AssessmentSSEEvent(stage="GENERATING_COACH_PLAN", message="Generating personalized gap analysis & 7-day learning plan..."),
            redis_client,
        )

        coach_user_prompt = (
            f"ROLE TRACK: {role_track}\n"
            f"VERIFIED SCORECARD:\n{json.dumps(evidence_records, indent=2)}\n"
            f"KEY STRENGTHS: {json.dumps(raw_scorecard.key_strengths)}\n\n"
            "Generate a concise, high-impact 7-day improvement plan and 2–3 mock drill questions."
        )

        coach_plan: CoachPlanOutput = await router.generate_structured(
            role="coach",
            system_prompt=COACH_SYSTEM_PROMPT,
            user_prompt=coach_user_prompt,
            schema_model=CoachPlanOutput,
            temperature=0.25,
        )

        verified_skills_map = {
            s.skill_tag: round(float(s.verified_level), 2)
            for s in raw_scorecard.verified_skills
        }
        rejection_risks = [
            f"{g.target_dimension}: {g.rejection_risk_if_unfixed}"
            for g in coach_plan.priority_gaps
        ]

        scorecard_id = await db.save_scorecard_and_complete_session(
            session_id=session_id,
            candidate_id=str(session["candidate_id"]),
            role_track=role_track,
            score_fundamentals=dim_scores["fundamentals"],
            score_problem_solving=dim_scores["problem_solving_debugging"],
            score_system_tradeoffs=dim_scores["system_tradeoffs"],
            score_logic_clarity=dim_scores["logic_clarity"],
            evidence_citations=evidence_records,
            verified_skills=verified_skills_map,
            strengths=raw_scorecard.key_strengths,
            rejection_risks=rejection_risks,
            learning_plan=coach_plan.model_dump(),
            grader_adapter_version=f"{settings.inference.grader_adapter_version} ({router.last_backend_used})",
            coach_adapter_version=f"{settings.inference.coach_adapter_version} ({router.last_backend_used})",
            rubric_hash=rubric_hash,
        )

        await publish_sse_event(
            session_id,
            AssessmentSSEEvent(
                stage="COMPLETED",
                message="Verified scorecard and coaching roadmap are ready.",
                scorecard_id=scorecard_id,
            ),
            redis_client,
        )
        return scorecard_id
    except Exception as exc:  # noqa: BLE001
        logger.exception("Grading pipeline failed for session %s: %s", session_id, exc)
        try:
            await db.mark_session_failed(session_id)
        except Exception:  # noqa: BLE001
            pass
        await publish_sse_event(
            session_id,
            AssessmentSSEEvent(stage="FAILED", message=f"Grading failed: {exc}"),
            redis_client,
        )
        return None
