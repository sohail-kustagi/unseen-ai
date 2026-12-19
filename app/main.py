"""Unseen Talent — FastAPI AI Orchestration Service."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator

import httpx
import redis.asyncio as aioredis
from cryptography.fernet import Fernet
from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app import db
from app.config import get_settings
from app.embeddings import get_embedding_service
from app.inference import get_inference_router
from app.interview import aggregate_cheat_signals, generate_next_turn, should_finish_interview
from app.mcp_server import call_mcp_tool, list_mcp_tools
from app.mcp_server.tools import RUBRIC_VERSION
from app.schemas import (
    AssessmentSessionState,
    AssessmentSSEEvent,
    BlindProfileResponse,
    CoachPlanResponse,
    DimensionEvaluation,
    DraftSaveRequest,
    EmbedRequest,
    EmbedResponse,
    MCPCallRequest,
    MockPrepOutput,
    RoleTrack,
    ScorecardReportResponse,
    StartAssessmentRequest,
    SubmitTurnInProgressResponse,
    SubmitTurnQueuedResponse,
    SubmitTurnRequest,
    TranscriptTurn,
    VerifiedSkillResponse,
)
from app.scrubber import QuarantineLeakError, extract_text_from_upload, scrub_resume
from app.scrubber.scrubber import SCRUBBER_VERSION
from app.workers.grader import run_grading_pipeline, subscribe_sse_events, unsubscribe_sse_events

logger = logging.getLogger(__name__)
DEV_DEFAULT_CANDIDATE_ID = "00000000-0000-4000-8000-000000000001"

_redis: aioredis.Redis | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    global _redis
    settings = get_settings()
    settings.encrypted_resume_path.mkdir(parents=True, exist_ok=True)
    await db.init_pool()
    try:
        _redis = aioredis.from_url(settings.redis.url, decode_responses=True)
        await _redis.ping()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Redis unavailable at startup (%s); continuing with in-memory draft/SSE fallback.", exc)
        _redis = None
    yield
    if _redis is not None:
        await _redis.aclose()
        _redis = None
    await db.close_pool()


settings = get_settings()
app = FastAPI(
    title="Unseen Talent — AI Orchestration Service",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.app.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _derive_public_handle(candidate_id: str) -> str:
    secret = get_settings().app.handle_hmac_secret.encode("utf-8")
    digest = hmac.new(secret, candidate_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"CAND-{digest[:6].upper()}"


def _resolve_candidate_id(authorization: str | None, x_candidate_id: str | None) -> str:
    """
    Extract candidate UUID from JWT `sub` claim (unsigned decode for local handoff;
    gateway verifies signature in prod) or `X-Candidate-Id` header during dev.
    """
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        parts = token.split(".")
        if len(parts) == 3:
            try:
                padded = parts[1] + "=" * (-len(parts[1]) % 4)
                payload = json.loads(base64.urlsafe_b64decode(padded.encode("utf-8")))
                sub = str(payload.get("sub", ""))
                return str(uuid.UUID(sub))
            except Exception:  # noqa: BLE001
                pass
    if x_candidate_id:
        try:
            return str(uuid.UUID(x_candidate_id.strip()))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="X-Candidate-Id must be a valid UUID.") from exc
    return DEV_DEFAULT_CANDIDATE_ID


def _encrypt_raw_resume(candidate_id: str, raw_bytes: bytes) -> str:
    cfg = get_settings().app
    fernet = Fernet(cfg.resume_encryption_key_b64.encode("utf-8"))
    target_dir = get_settings().encrypted_resume_path
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{candidate_id}.enc"
    out_path.write_bytes(fernet.encrypt(raw_bytes))
    return str(out_path)


def _turn_row_to_schema(t: dict) -> TranscriptTurn:
    return TranscriptTurn(
        turn_index=int(t["turn_index"]),
        target_dimension=t["target_dimension"],
        difficulty_level=int(t["difficulty_level"]),  # type: ignore[arg-type]
        question_text=t["question_text"],
        answer_text=t.get("answer_text"),
        response_latency_ms=t.get("response_latency_ms"),
        created_at=t["created_at"],
    )


@app.get("/health")
async def health() -> dict:
    cfg = get_settings()
    redis_ok = False
    if _redis is not None:
        try:
            redis_ok = bool(await _redis.ping())
        except Exception:  # noqa: BLE001
            redis_ok = False
    return {
        "status": "ok",
        "service": "ai-python",
        "redis_connected": redis_ok,
        "embedding_version": cfg.embeddings.version,
        "scrubber_version": SCRUBBER_VERSION,
        "primary_inference_configured": bool(cfg.inference.primary_base_url.strip()),
        "last_llm_backend": get_inference_router().last_backend_used,
    }


@app.post("/internal/v1/embed", response_model=EmbedResponse)
async def embed_texts(req: EmbedRequest) -> EmbedResponse:
    emb_service = get_embedding_service()
    vectors = await asyncio.to_thread(emb_service.embed_texts, req.texts)
    return EmbedResponse(
        embeddings=vectors,
        dimension=emb_service.dimension,
        embedding_version=emb_service.version,
    )


@app.post("/api/v1/resumes/upload", response_model=BlindProfileResponse)
async def upload_resume(
    file: UploadFile = File(...),
    preferred_track: RoleTrack | None = Form(default=None),
    candidate_name_hint: str | None = Form(default=None),
    candidate_email_hint: str | None = Form(default=None),
    authorization: str | None = Header(default=None),
    x_candidate_id: str | None = Header(default=None),
) -> BlindProfileResponse:
    candidate_id = _resolve_candidate_id(authorization, x_candidate_id)
    public_handle = _derive_public_handle(candidate_id)

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Resume exceeds 5 MB limit.")

    # Encrypt raw binary at rest (90d TTL purge boundary); raw PII never enters blind_assessment
    enc_path = _encrypt_raw_resume(candidate_id, raw_bytes)

    # Best-effort sync of encrypted resume path & 90d TTL mirror into Go Core PII vault
    go_port = get_settings().core_go.port
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            await client.post(
                f"http://127.0.0.1:{go_port}/internal/v1/vault/resume-meta",
                json={"candidate_id": candidate_id, "raw_resume_s3_key": enc_path},
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Go vault resume-meta sync skipped: %s", exc)

    raw_text = extract_text_from_upload(raw_bytes, file.filename or "resume.txt")
    if len(raw_text.strip()) < 20:
        raise HTTPException(status_code=422, detail="Could not extract readable text from uploaded resume.")

    try:
        scrub_result = scrub_resume(
            raw_text,
            preferred_track=preferred_track,
            candidate_name_hint=candidate_name_hint,
            candidate_email_hint=candidate_email_hint,
        )
    except QuarantineLeakError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    emb_service = get_embedding_service()
    [skill_vec] = await asyncio.to_thread(emb_service.embed_texts, [scrub_result.embedding_text])

    saved = await db.upsert_blind_profile(
        candidate_id=candidate_id,
        public_handle=public_handle,
        primary_track=scrub_result.primary_track,
        blinded_claims_json=scrub_result.claims.model_dump(),
        extracted_skills=scrub_result.extracted_skills,
        scrubber_version=SCRUBBER_VERSION,
        embedding_version=emb_service.version,
        skill_embedding=skill_vec,
    )

    return BlindProfileResponse(
        candidate_id=saved["candidate_id"],
        public_handle=saved["public_handle"],
        primary_track=saved["primary_track"],
        extracted_skills=saved["extracted_skills"],
        blinded_claims_json=saved["blinded_claims_json"],
        scrubber_version=saved["scrubber_version"],
        updated_at=saved["updated_at"],
    )


@app.get("/api/v1/resumes/me", response_model=BlindProfileResponse)
async def get_my_blind_profile(
    authorization: str | None = Header(default=None),
    x_candidate_id: str | None = Header(default=None),
) -> BlindProfileResponse:
    candidate_id = _resolve_candidate_id(authorization, x_candidate_id)
    profile = await db.get_blind_profile(candidate_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Blind profile not found. Upload a resume first.")
    return BlindProfileResponse(
        candidate_id=profile["candidate_id"],
        public_handle=profile["public_handle"],
        primary_track=profile["primary_track"],
        extracted_skills=profile["extracted_skills"],
        blinded_claims_json=profile["blinded_claims_json"],
        scrubber_version=profile["scrubber_version"],
        updated_at=profile["updated_at"],
    )


@app.post("/api/v1/assessments/start", response_model=AssessmentSessionState)
async def start_assessment(
    req: StartAssessmentRequest,
    authorization: str | None = Header(default=None),
    x_candidate_id: str | None = Header(default=None),
) -> AssessmentSessionState:
    candidate_id = _resolve_candidate_id(authorization, x_candidate_id)
    profile = await db.get_blind_profile(candidate_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Upload a resume before starting an assessment.")

    role_track: RoleTrack = req.role_track or profile["primary_track"]
    session = await db.create_assessment_session(
        candidate_id=candidate_id,
        role_track=role_track,
        rubric_version=RUBRIC_VERSION,
        max_turns=req.max_turns,
    )

    first_turn_llm = await generate_next_turn(
        role_track=role_track,
        blinded_claims_json=profile["blinded_claims_json"],
        extracted_skills=profile["extracted_skills"],
        turns=[],
        next_turn_index=1,
    )

    turn_row = await db.insert_question_turn(
        session_id=session["id"],
        turn_index=1,
        target_dimension=first_turn_llm.target_dimension,
        difficulty_level=first_turn_llm.difficulty_level,
        question_text=first_turn_llm.next_question,
    )

    return AssessmentSessionState(
        session_id=session["id"],
        public_handle=profile["public_handle"],
        role_track=role_track,
        status="IN_PROGRESS",
        current_turn=1,
        min_turns=5,
        max_turns=req.max_turns,
        turns=[_turn_row_to_schema(turn_row)],
    )


@app.get("/api/v1/assessments/{session_id}", response_model=AssessmentSessionState)
async def get_assessment_session(session_id: str) -> AssessmentSessionState:
    session = await db.get_session_with_turns(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Assessment session not found.")

    draft_text: str | None = None
    draft_updated: datetime | None = None
    if _redis is not None:
        try:
            raw_draft = await _redis.get(f"draft:{session_id}:{session['current_turn']}")
            if raw_draft:
                parsed = json.loads(raw_draft)
                draft_text = parsed.get("draft_text")
                if parsed.get("updated_at"):
                    draft_updated = datetime.fromisoformat(parsed["updated_at"])
        except Exception:  # noqa: BLE001
            pass

    return AssessmentSessionState(
        session_id=session["id"],
        public_handle=session["public_handle"],
        role_track=session["role_track"],
        status=session["status"],
        current_turn=int(session["current_turn"]),
        min_turns=5,
        max_turns=int(session["max_turns"]),
        turns=[_turn_row_to_schema(t) for t in session["turns"]],
        draft_answer=draft_text,
        draft_updated_at=draft_updated,
    )


@app.put("/api/v1/assessments/{session_id}/draft")
async def save_draft(session_id: str, req: DraftSaveRequest) -> dict:
    updated_at = datetime.now(timezone.utc).isoformat()
    if _redis is not None:
        try:
            await _redis.setex(
                f"draft:{session_id}:{req.turn_index}",
                86400,
                json.dumps({"draft_text": req.draft_text, "updated_at": updated_at}),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Redis draft save skipped: %s", exc)
    return {"saved": True, "turn_index": req.turn_index, "updated_at": updated_at}


@app.post("/api/v1/assessments/{session_id}/turn")
async def submit_turn(
    session_id: str,
    req: SubmitTurnRequest,
    background_tasks: BackgroundTasks,
):
    session = await db.get_session_with_turns(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Assessment session not found.")
    if session["status"] != "IN_PROGRESS":
        raise HTTPException(status_code=409, detail=f"Session is already {session['status']}.")

    await db.record_turn_answer(
        session_id=session_id,
        turn_index=req.turn_index,
        answer_text=req.answer_text,
        response_latency_ms=req.response_latency_ms,
        paste_char_ratio=req.paste_char_ratio,
    )

    if _redis is not None:
        try:
            await _redis.delete(f"draft:{session_id}:{req.turn_index}")
        except Exception:  # noqa: BLE001
            pass

    updated = await db.get_session_with_turns(session_id)
    assert updated is not None
    turns = updated["turns"]
    completed_count = sum(1 for t in turns if t.get("answer_text"))

    if should_finish_interview(completed_count, int(updated["max_turns"]), turns):
        signals, integrity_tier = aggregate_cheat_signals(turns)
        await db.mark_session_grading_queued(
            session_id=session_id,
            cheat_signals_json=signals,
            integrity_tier=integrity_tier,
        )
        background_tasks.add_task(run_grading_pipeline, session_id, _redis)
        payload = SubmitTurnQueuedResponse(sse_url=f"/api/v1/assessments/{session_id}/events")
        return JSONResponse(status_code=202, content=payload.model_dump())

    profile = await db.get_blind_profile(str(updated["candidate_id"]))
    if profile is None:
        raise HTTPException(status_code=404, detail="Candidate blind profile missing.")

    next_index = completed_count + 1
    next_llm = await generate_next_turn(
        role_track=updated["role_track"],
        blinded_claims_json=profile["blinded_claims_json"],
        extracted_skills=profile["extracted_skills"],
        turns=turns,
        next_turn_index=next_index,
    )
    next_row = await db.insert_question_turn(
        session_id=session_id,
        turn_index=next_index,
        target_dimension=next_llm.target_dimension,
        difficulty_level=next_llm.difficulty_level,
        question_text=next_llm.next_question,
    )
    return SubmitTurnInProgressResponse(next_turn=_turn_row_to_schema(next_row))


@app.get("/api/v1/assessments/{session_id}/events")
async def stream_assessment_events(session_id: str) -> StreamingResponse:
    async def event_generator() -> AsyncGenerator[str, None]:
        session = await db.get_session_with_turns(session_id)
        if session and session["status"] == "COMPLETED":
            sc = await db.get_scorecard_by_session(session_id)
            ev = AssessmentSSEEvent(
                stage="COMPLETED",
                message="Verified scorecard and coaching roadmap are ready.",
                scorecard_id=sc["id"] if sc else None,
            )
            yield f"data: {ev.model_dump_json()}\n\n"
            return

        queue, latest = subscribe_sse_events(session_id)
        try:
            initial = latest or AssessmentSSEEvent(
                stage="GRADING_QUEUED",
                message="Transcript sealed & queued for evaluation...",
            )
            yield f"data: {initial.model_dump_json()}\n\n"
            if initial.stage in ("COMPLETED", "FAILED"):
                return

            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {ev.model_dump_json()}\n\n"
                    if ev.stage in ("COMPLETED", "FAILED"):
                        break
                except asyncio.TimeoutError:
                    # Keep-alive heartbeat + DB completion check
                    sc = await db.get_scorecard_by_session(session_id)
                    if sc is not None:
                        done_ev = AssessmentSSEEvent(
                            stage="COMPLETED",
                            message="Verified scorecard and coaching roadmap are ready.",
                            scorecard_id=sc["id"],
                        )
                        yield f"data: {done_ev.model_dump_json()}\n\n"
                        break
                    yield ": keepalive\n\n"
        finally:
            unsubscribe_sse_events(session_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/assessments/{session_id}/report", response_model=ScorecardReportResponse)
async def get_scorecard_report(session_id: str) -> ScorecardReportResponse:
    sc = await db.get_scorecard_by_session(session_id)
    if sc is None:
        session = await db.get_session_with_turns(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Assessment session not found.")
        raise HTTPException(status_code=202, detail=f"Scorecard not ready yet (status={session['status']}).")

    evaluations = [
        DimensionEvaluation(
            dimension=e["dimension"],
            score=int(e["score"]),  # type: ignore[arg-type]
            cited_turn_index=int(e["cited_turn_index"]),
            cited_evidence_quote=e["cited_evidence_quote"],
            technical_justification=e["technical_justification"],
        )
        for e in sc["evidence_citations_json"]
    ]
    verified_skills = [
        VerifiedSkillResponse(skill_tag=k, verified_level=float(v))
        for k, v in sc["verified_skills_json"].items()
    ]
    return ScorecardReportResponse(
        scorecard_id=sc["id"],
        session_id=sc["session_id"],
        public_handle=sc["public_handle"],
        role_track=sc["role_track"],
        canonical_total=int(sc["canonical_total"]),
        evaluations=evaluations,
        verified_skills=verified_skills,
        key_strengths=sc["strengths_json"],
        coaching_plan=CoachPlanResponse.model_validate(sc["learning_plan_json"]),
        grader_adapter_version=sc["grader_adapter_version"],
        created_at=sc["created_at"],
    )


@app.post("/api/v1/prep/{vacancy_id}/mock", response_model=MockPrepOutput)
async def generate_jd_mock_prep(
    vacancy_id: str,
    authorization: str | None = Header(default=None),
    x_candidate_id: str | None = Header(default=None),
) -> MockPrepOutput:
    candidate_id = _resolve_candidate_id(authorization, x_candidate_id)
    vacancy = await db.get_vacancy_for_prep(vacancy_id)
    if vacancy is None:
        raise HTTPException(status_code=404, detail="Vacancy not found.")
    profile = await db.get_blind_profile(candidate_id)
    skills = profile["extracted_skills"] if profile else []
    router = get_inference_router()
    return await router.generate_structured(
        role="coach",
        system_prompt="You are a concise technical interview coach preparing a shortlisted candidate for a specific job description.",
        user_prompt=(
            f"VACANCY: {vacancy['title']} ({vacancy['role_track']})\n"
            f"MUST-HAVE SKILLS: {', '.join(vacancy['must_have_skills'])}\n"
            f"BLIND JD SUMMARY: {vacancy['blind_jd_summary']}\n"
            f"CANDIDATE VERIFIED SKILLS: {', '.join(skills)}\n"
            "Generate focused mock interview prep questions and evaluation tips."
        ),
        schema_model=MockPrepOutput,
        temperature=0.3,
    )


@app.get("/mcp/tools")
async def mcp_list_tools() -> dict:
    return {"tools": list_mcp_tools()}


@app.post("/mcp/call")
async def mcp_call(req: MCPCallRequest) -> dict:
    try:
        result = call_mcp_tool(req.tool, req.arguments)
        return {"tool": req.tool, "result": result}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tool arguments: {exc}") from exc
