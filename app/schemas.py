from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

RoleTrack = Literal["BACKEND", "FRONTEND", "DATA", "QA", "DEVOPS"]

RubricDimension = Literal[
    "fundamentals",
    "problem_solving_debugging",
    "system_tradeoffs",
    "logic_clarity",
]

ProbeStrategy = Literal[
    "CLAIM_ANCHOR",
    "BUZZWORD_DEFLATION",
    "FUNDAMENTAL_DRILL",
    "FAILURE_MODE_DEBUG",
    "TRADEOFF_ESCALATION",
    "CONSISTENCY_CHECK",
]

AssessmentStatus = Literal[
    "IN_PROGRESS",
    "GRADING_QUEUED",
    "COMPLETED",
    "FAILED",
    "EXPIRED",
]

IntegrityTier = Literal["CLEAN", "REVIEW", "FLAGGED_HIGH"]

SSEStage = Literal[
    "GRADING_QUEUED",
    "SCORING_RUBRIC",
    "VERIFYING_EVIDENCE",
    "GENERATING_COACH_PLAN",
    "COMPLETED",
    "FAILED",
]


# ---------------------------------------------------------------------------
# Guided Decoding LLM Output Schemas (xgrammar / Ollama JSON Schema)
# ---------------------------------------------------------------------------

class InterviewerTurnOutput(BaseModel):
    detected_shallow_buzzwords: list[str] = Field(
        default_factory=list,
        description="Buzzwords dropped by candidate without causal explanation in the prior turn.",
    )
    prior_turn_depth_signal: Literal["WEAK", "PARTIAL", "STRONG", "INITIAL"]
    next_strategy: ProbeStrategy
    target_dimension: RubricDimension
    difficulty_level: Literal[1, 2, 3]
    next_question: str = Field(
        min_length=25,
        max_length=600,
        description="Single focused technical question referencing concrete failure modes, constraints, or prior claims.",
    )


class DimensionEvaluation(BaseModel):
    dimension: RubricDimension
    score: Literal[0, 1, 2, 3]
    cited_turn_index: int = Field(ge=1, le=8)
    cited_evidence_quote: str = Field(
        min_length=10,
        max_length=360,
        description="Exact verbatim substring from candidate answer in cited_turn_index supporting this score.",
    )
    technical_justification: str = Field(max_length=320)


class VerifiedSkillScore(BaseModel):
    skill_tag: str
    verified_level: float = Field(ge=0.0, le=3.0)


class GraderScorecardOutput(BaseModel):
    evaluations: list[DimensionEvaluation] = Field(min_length=4, max_length=4)
    verified_skills: list[VerifiedSkillScore] = Field(default_factory=list, max_length=10)
    consistency_check_passed: bool
    key_strengths: list[str] = Field(min_length=1, max_length=4)


class GapLearningStep(BaseModel):
    target_dimension: RubricDimension
    observed_gap: str
    rejection_risk_if_unfixed: str
    concrete_practice_task: str
    estimated_hours: int = Field(ge=1, le=12)


class CoachPlanOutput(BaseModel):
    summary_encouragement: str
    priority_gaps: list[GapLearningStep] = Field(min_length=1, max_length=4)
    mock_drill_questions: list[str] = Field(min_length=2, max_length=3)


class MockPrepOutput(BaseModel):
    focus_areas: list[str]
    tailored_questions: list[str] = Field(min_length=3, max_length=5)
    evaluation_tips: list[str]


# ---------------------------------------------------------------------------
# HTTP & SSE API Contracts (1:1 aligned with FRONTEND_SPEC.md)
# ---------------------------------------------------------------------------

class BlindProjectClaim(BaseModel):
    project_label: str
    architecture_summary: str
    claimed_technologies: list[str]
    complexity_signals: list[str]


class BlindClaimsPayload(BaseModel):
    experience_band: Literal["FRESHER", "0_1_YEARS", "1_3_YEARS"] = "FRESHER"
    projects: list[BlindProjectClaim]
    redacted_entity_count: int


class BlindProfileResponse(BaseModel):
    candidate_id: str
    public_handle: str
    primary_track: RoleTrack
    extracted_skills: list[str]
    blinded_claims_json: BlindClaimsPayload
    scrubber_version: str
    updated_at: datetime


class TranscriptTurn(BaseModel):
    turn_index: int
    target_dimension: RubricDimension
    difficulty_level: Literal[1, 2, 3]
    question_text: str
    answer_text: str | None = None
    response_latency_ms: int | None = None
    created_at: datetime


class AssessmentSessionState(BaseModel):
    session_id: str
    public_handle: str
    role_track: RoleTrack
    status: AssessmentStatus
    current_turn: int
    min_turns: int = 5
    max_turns: int = 8
    turns: list[TranscriptTurn]
    draft_answer: str | None = None
    draft_updated_at: datetime | None = None


class StartAssessmentRequest(BaseModel):
    role_track: RoleTrack | None = None
    max_turns: int = Field(default=6, ge=5, le=8)


class DraftSaveRequest(BaseModel):
    turn_index: int = Field(ge=1, le=8)
    draft_text: str


class SubmitTurnRequest(BaseModel):
    turn_index: int = Field(ge=1, le=8)
    answer_text: str = Field(min_length=10, max_length=6000)
    response_latency_ms: int = Field(default=15000, ge=0)
    paste_char_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    paste_event_count: int = Field(default=0, ge=0)
    tab_blur_count: int = Field(default=0, ge=0)


class SubmitTurnInProgressResponse(BaseModel):
    status: Literal["IN_PROGRESS"] = "IN_PROGRESS"
    next_turn: TranscriptTurn


class SubmitTurnQueuedResponse(BaseModel):
    status: Literal["GRADING_QUEUED"] = "GRADING_QUEUED"
    sse_url: str


SubmitTurnResponse = SubmitTurnInProgressResponse | SubmitTurnQueuedResponse


class AssessmentSSEEvent(BaseModel):
    stage: SSEStage
    message: str
    scorecard_id: str | None = None


class VerifiedSkillResponse(BaseModel):
    skill_tag: str
    verified_level: float


class CoachPlanResponse(BaseModel):
    summary_encouragement: str
    priority_gaps: list[GapLearningStep]
    mock_drill_questions: list[str]


class ScorecardReportResponse(BaseModel):
    scorecard_id: str
    session_id: str
    public_handle: str
    role_track: RoleTrack
    canonical_total: int
    evaluations: list[DimensionEvaluation]
    verified_skills: list[VerifiedSkillResponse]
    key_strengths: list[str]
    coaching_plan: CoachPlanResponse
    grader_adapter_version: str
    created_at: datetime


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)
    input_type: Literal["jd", "candidate_claims"] = "candidate_claims"


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dimension: int
    embedding_version: str


class MCPCallRequest(BaseModel):
    tool: str
    arguments: dict = Field(default_factory=dict)
