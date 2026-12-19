"""Deterministic 5–8 Turn Adaptive Interview State Machine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.inference import get_inference_router
from app.mcp_server import get_role_rubric
from app.schemas import (
    IntegrityTier,
    InterviewerTurnOutput,
    ProbeStrategy,
    RoleTrack,
    RubricDimension,
)

ALL_DIMENSIONS: tuple[RubricDimension, ...] = (
    "fundamentals",
    "problem_solving_debugging",
    "system_tradeoffs",
    "logic_clarity",
)

INTERVIEWER_SYSTEM_PROMPT = """You are Unseen Talent's adaptive technical interviewer.
Your goal is to uncover REAL engineering depth while ignoring English polish and institutional pedigree.
Rules:
1. You ONLY see anonymized project/skill claims—never ask for name, college, GPA, city, or company.
2. If the candidate dropped buzzwords (e.g., Kafka, Redis, microservices, eventual consistency, sharding, indexing) WITHOUT explaining how it actually works or fails, pick BUZZWORD_DEFLATION or FUNDAMENTAL_DRILL at difficulty 1 or 2.
3. If the candidate explained concrete mechanics correctly, escalate to FAILURE_MODE_DEBUG or TRADEOFF_ESCALATION at difficulty 3.
4. NEVER penalize broken English, typos, or Hinglish phrasing; evaluate strictly the technical substance.
5. Ask EXACTLY ONE focused, concrete technical question (30–500 chars) tied to the candidate's claims or prior answer. No greetings, no fluff, no multi-part trivia lists."""


@dataclass
class TurnSpec:
    turn_index: int
    strategy: ProbeStrategy
    target_dimension: RubricDimension
    difficulty_level: int
    instruction: str


def _pick_uncovered_dimension(turns: list[dict[str, Any]]) -> RubricDimension:
    counts: dict[RubricDimension, int] = {d: 0 for d in ALL_DIMENSIONS}
    for t in turns:
        dim = t.get("target_dimension")
        if dim in counts:
            counts[dim] += 1
    return min(ALL_DIMENSIONS, key=lambda d: counts[d])


def plan_turn_spec(turn_index: int, turns: list[dict[str, Any]]) -> TurnSpec:
    """Map turn window to the deterministic state graph from ARCHITECTURE.md §4.2."""
    if turn_index == 1:
        return TurnSpec(
            turn_index=1,
            strategy="CLAIM_ANCHOR",
            target_dimension="fundamentals",
            difficulty_level=2,
            instruction="Anchor on the candidate's strongest claimed project/skill and ask how a core piece works under the hood (ownership & mechanism).",
        )
    if turn_index in (2, 3):
        dim: RubricDimension = "fundamentals" if turn_index == 2 else "problem_solving_debugging"
        return TurnSpec(
            turn_index=turn_index,
            strategy="BUZZWORD_DEFLATION",
            target_dimension=dim,
            difficulty_level=2,
            instruction="Probe depth on the candidate's previous answer. If they named tools without causal mechanics, ask a fundamental 'how/why' drill; if solid, probe a concrete failure mode.",
        )
    if turn_index in (4, 5):
        dim = "system_tradeoffs" if turn_index == 4 else "logic_clarity"
        return TurnSpec(
            turn_index=turn_index,
            strategy="TRADEOFF_ESCALATION",
            target_dimension=dim,
            difficulty_level=3,
            instruction="Introduce a realistic production constraint, traffic spike, or bug tied to their system and ask them to reason through trade-offs step-by-step.",
        )
    if turn_index == 6:
        return TurnSpec(
            turn_index=6,
            strategy="CONSISTENCY_CHECK",
            target_dimension="logic_clarity",
            difficulty_level=2,
            instruction="Reference a specific technical choice the candidate made in Turn 2, 3, or 4 and ask them to defend or trace an edge case in their OWN earlier design.",
        )
    uncovered = _pick_uncovered_dimension(turns)
    return TurnSpec(
        turn_index=turn_index,
        strategy="FAILURE_MODE_DEBUG",
        target_dimension=uncovered,
        difficulty_level=2,
        instruction=f"Close rubric coverage for dimension '{uncovered}' with a concise debugging scenario.",
    )


def should_finish_interview(completed_turn_count: int, max_turns: int, turns: list[dict[str, Any]]) -> bool:
    """Finish at max_turns, or early at Turn >= 6 when all 4 rubric dimensions have been covered."""
    if completed_turn_count >= max_turns:
        return True
    if completed_turn_count >= 6:
        covered = {t.get("target_dimension") for t in turns if t.get("answer_text")}
        if all(dim in covered for dim in ALL_DIMENSIONS):
            return True
    return False


def aggregate_cheat_signals(turns: list[dict[str, Any]]) -> tuple[dict[str, Any], IntegrityTier]:
    """Compute lightweight, non-intrusive integrity telemetry from turn timing and paste ratios."""
    answered = [t for t in turns if t.get("answer_text")]
    if not answered:
        return {"turn_count": 0, "max_paste_ratio": 0.0, "avg_paste_ratio": 0.0, "avg_latency_ms": 0}, "CLEAN"

    paste_ratios = [float(t.get("paste_char_ratio") or 0.0) for t in answered]
    latencies = [int(t.get("response_latency_ms") or 0) for t in answered]
    max_paste = max(paste_ratios)
    avg_paste = sum(paste_ratios) / len(paste_ratios)
    avg_latency = sum(latencies) / len(latencies)
    high_paste_turns = sum(1 for r in paste_ratios if r >= 0.70)
    extreme_paste_turns = sum(1 for r in paste_ratios if r >= 0.90)

    tier: IntegrityTier = "CLEAN"
    if extreme_paste_turns >= 3 and avg_latency < 8000:
        tier = "FLAGGED_HIGH"
    elif high_paste_turns >= 2 or (max_paste >= 0.80 and avg_latency < 10000):
        tier = "REVIEW"

    signals = {
        "turn_count": len(answered),
        "max_paste_ratio": round(max_paste, 3),
        "avg_paste_ratio": round(avg_paste, 3),
        "avg_latency_ms": round(avg_latency),
        "high_paste_turns": high_paste_turns,
    }
    return signals, tier


async def generate_next_turn(
    *,
    role_track: RoleTrack,
    blinded_claims_json: dict[str, Any],
    extracted_skills: list[str],
    turns: list[dict[str, Any]],
    next_turn_index: int,
) -> InterviewerTurnOutput:
    """Invoke interviewer-lora (via InferenceRouter) with compact grounded MCP rubric context."""
    spec = plan_turn_spec(next_turn_index, turns)
    rubric = get_role_rubric(role_track)

    transcript_lines: list[str] = []
    for t in turns:
        transcript_lines.append(
            f"[Turn {t['turn_index']} | dim={t['target_dimension']} | diff=L{t['difficulty_level']}]\n"
            f"Q: {t['question_text']}\n"
            f"A: {t.get('answer_text') or '(pending)'}"
        )
    transcript_block = "\n\n".join(transcript_lines) if transcript_lines else "(No prior turns — this is Turn 1.)"

    user_prompt = (
        f"ROLE TRACK: {role_track}\n"
        f"TRACK FOCUS: {', '.join(rubric['track_focus'])}\n"
        f"EXTRACTED SKILLS: {', '.join(extracted_skills[:18])}\n"
        f"BLINDED CLAIMS:\n{json.dumps(blinded_claims_json, indent=2)[:1500]}\n\n"
        f"PRIOR TRANSCRIPT:\n{transcript_block[:3200]}\n\n"
        f"STATE MACHINE DIRECTIVE FOR TURN {spec.turn_index}:\n"
        f"- Suggested strategy: {spec.strategy}\n"
        f"- Suggested target_dimension: {spec.target_dimension}\n"
        f"- Suggested difficulty_level: {spec.difficulty_level}\n"
        f"- Goal: {spec.instruction}\n\n"
        "Generate the single next technical question."
    )

    router = get_inference_router()
    result = await router.generate_structured(
        role="interviewer",
        system_prompt=INTERVIEWER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema_model=InterviewerTurnOutput,
        temperature=0.35,
    )
    # Lock turn target dimension to state machine directive on Turn 1 & Turn 6 for guaranteed rubric coverage
    if spec.turn_index in (1, 6):
        result.target_dimension = spec.target_dimension
    return result
