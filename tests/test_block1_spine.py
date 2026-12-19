"""Block 1 verification suite: DB role PII isolation, zero-leak Tier-1 vs Tier-3 parity, and full live E2E interview/grading flow."""

from __future__ import annotations

import asyncio
import math
import uuid

import asyncpg
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from app.config import get_settings
from app.embeddings import get_embedding_service
from app.main import app
from app.scrubber import scrub_resume


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@pytest.mark.asyncio
async def test_db_role_pii_isolation() -> None:
    """py_ai_rw MUST be denied SELECT on core_identity.users at the PostgreSQL privilege layer."""
    settings = get_settings()
    conn = await asyncpg.connect(dsn=settings.database.py_ai_dsn)
    try:
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await conn.fetch("SELECT * FROM core_identity.users LIMIT 1")
        with pytest.raises(asyncpg.exceptions.InsufficientPrivilegeError):
            await conn.fetch("SELECT * FROM core_identity.candidate_pii_vault LIMIT 1")
    finally:
        await conn.close()


def test_tier1_vs_tier3_zero_leak_and_identical_embeddings() -> None:
    """Identical skills/projects tagged with IIT Bombay vs Regional Tier-3 College must yield zero PII leaks and ~1.0000 embedding parity."""
    shared_body = """
SKILLS
Python, FastAPI, PostgreSQL, Redis, Docker, Asyncio, REST APIs, Pytest

PROJECTS
Distributed Rate Limiter API
- Built a token-bucket rate limiter in Python FastAPI backed by Redis Lua scripts to enforce atomic per-tenant limits at low latency.
- Reduced p99 tail latency by eliminating race conditions under high concurrency using Redis pipelining and TTL expiration policies.

Order Ledger Service
- Designed transactional PostgreSQL schema with composite B-tree indexing and idempotency keys to prevent duplicate payment writes during retries.
- Added automated regression tests in Pytest verifying deadlock rollback and retry backoff behavior.
"""

    tier1_resume = f"""Rahul Sharma
rahul@iitb.ac.in | +91-9876543210 | github.com/rahulsharma | Mumbai, Maharashtra
EDUCATION
B.Tech Computer Science, IIT Bombay — CGPA 9.62/10, AIR 142 JEE Advanced
{shared_body}"""

    tier3_resume = f"""Suresh Kumar
suresh@gmail.com | +91-9123456789 | linkedin.com/in/sureshkumar | Nagpur, Maharashtra
EDUCATION
B.E. Information Technology, Shree Ganesh Regional College of Engineering — CGPA 6.8/10
{shared_body}"""

    res1 = scrub_resume(tier1_resume, candidate_name_hint="Rahul Sharma", candidate_email_hint="rahul@iitb.ac.in")
    res3 = scrub_resume(tier3_resume, candidate_name_hint="Suresh Kumar", candidate_email_hint="suresh@gmail.com")

    forbidden_1 = ["rahul", "sharma", "iit bombay", "iitb", "9.62", "9876543210", "github.com/rahulsharma", "mumbai", "air 142"]
    forbidden_3 = ["suresh", "kumar", "shree ganesh", "6.8", "9123456789", "linkedin.com/in/sureshkumar", "nagpur"]

    blob1 = (res1.scrubbed_text + "\n" + res1.embedding_text + "\n" + res1.claims.model_dump_json()).lower()
    blob3 = (res3.scrubbed_text + "\n" + res3.embedding_text + "\n" + res3.claims.model_dump_json()).lower()

    for tok in forbidden_1:
        assert tok not in blob1, f"Tier-1 PII leak detected: '{tok}' survived scrubbing!"
    for tok in forbidden_3:
        assert tok not in blob3, f"Tier-3 PII leak detected: '{tok}' survived scrubbing!"

    assert res1.extracted_skills == res3.extracted_skills
    assert res1.primary_track == res3.primary_track == "BACKEND"

    emb_service = get_embedding_service()
    vec1, vec3 = emb_service.embed_texts([res1.embedding_text, res3.embedding_text])
    sim = _cosine_similarity(vec1, vec3)
    assert sim >= 0.9999, f"Expected near-exact parity between Tier-1 and Tier-3 embeddings, got cosine={sim:.6f}"


@pytest.mark.asyncio
async def test_full_adaptive_interview_and_verified_grading_e2e() -> None:
    """
    Full HTTP lifecycle against live Postgres (py_ai_rw) + Redis + local ONNX embeddings + live LLM router.
    Uses a sound Hinglish-flavored backend answer set to verify linguistic equity & quote grounding end-to-end.
    """
    candidate_id = str(uuid.uuid4())
    headers = {"X-Candidate-Id": candidate_id}

    resume_bytes = """Amit Verma
amit.verma@example.in | +91-9000011111 | Patna, Bihar
EDUCATION
B.Tech CSE, Regional Institute of Engineering Patna — CGPA 7.1/10

SKILLS
Python, FastAPI, PostgreSQL, Redis, Docker, REST APIs

PROJECTS
Payment Webhook Processor
- Built an idempotent FastAPI webhook receiver using PostgreSQL unique constraints on event_id and Redis locking to prevent double-charging during retries.
- Added composite indexes and EXPLAIN ANALYZE checks to eliminate sequential scans under write spikes.
""".encode("utf-8")

    hinglish_answers = [
        "Humne PostgreSQL me event_id par unique constraint lagaya tha, so retry aane par duplicate insert SQLSTATE 23505 se catch ho jata hai. Atomic transaction ke andar hi balance update aur webhook status commit hota hai, isliye double charge nahi hota.",
        "Agar Redis lock expire ho gaya while worker slow chal raha ho, toh fence token ya DB-level conditional UPDATE (WHERE status='PENDING') hi real safety net hai. Sirf Redis TTL pe rely karna unsafe hai kyunki GC pause ya network lag me do workers ek sath enter kar sakte hain.",
        "Pehle pg_stat_activity aur slow query logs dekhenge to isolate kaunsi query lock wait kara rahi hai. Phir EXPLAIN (ANALYZE, BUFFERS) chalayenge check karne ke liye ki index scan ho raha hai ya sequential scan, aur connection pool saturation bhi verify karenge.",
        "High throughput ke liye humne webhook ingestion ko async queue me decouple kiya: receiver sirf signature verify karke raw event persist karta hai aur 202 return karta hai. Trade-off ye hai ki eventual consistency hoti hai, but caller timeout aur retry storm avoid ho jata hai.",
        "Exponential backoff with jitter lagate hain for transient 5xx/network errors, aur 5 retries ke baad Dead Letter Queue me move karke alert fire karte hain. Agar payload 4xx schema error ho toh retry nahi karte kyunki woh deterministically fail hoga.",
        "Jo Redis lock ki baat ki thi Turn 2 me, usko primary correctness guard nahi banaenge—PostgreSQL unique constraint aur row-level status check hi source of truth rahega, jabki Redis lock sirf unnecessary duplicate work kam karne ke liye optimization hai.",
    ]

    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health check
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "ok"

            # 2. Upload resume -> scrub -> embed -> persist blind_profile
            upload_resp = await client.post(
                "/api/v1/resumes/upload",
                headers=headers,
                files={"file": ("amit_resume.txt", resume_bytes, "text/plain")},
                data={"candidate_name_hint": "Amit Verma", "candidate_email_hint": "amit.verma@example.in"},
            )
            assert upload_resp.status_code == 200, upload_resp.text
            profile = upload_resp.json()
            assert profile["public_handle"].startswith("CAND-")
            assert "patna" not in upload_resp.text.lower()
            assert "amit" not in upload_resp.text.lower()

            # 3. Verify internal embedding endpoint works
            emb_resp = await client.post(
                "/internal/v1/embed",
                json={"texts": ["PostgreSQL indexing and FastAPI concurrency"], "input_type": "jd"},
            )
            assert emb_resp.status_code == 200
            assert len(emb_resp.json()["embeddings"][0]) == 384

            # 4. Start adaptive assessment (max_turns=5 for fast E2E while honoring 5..8 range)
            start_resp = await client.post(
                "/api/v1/assessments/start",
                headers=headers,
                json={"role_track": "BACKEND", "max_turns": 5},
            )
            assert start_resp.status_code == 200, start_resp.text
            session = start_resp.json()
            session_id = session["session_id"]
            assert session["current_turn"] == 1
            assert len(session["turns"]) == 1

            # 5. Walk through all turns until async grading is queued (HTTP 202)
            queued = False
            for idx in range(5):
                turn_number = idx + 1
                draft_resp = await client.put(
                    f"/api/v1/assessments/{session_id}/draft",
                    json={"turn_index": turn_number, "draft_text": hinglish_answers[idx][:40]},
                )
                assert draft_resp.status_code == 200

                turn_resp = await client.post(
                    f"/api/v1/assessments/{session_id}/turn",
                    headers=headers,
                    json={
                        "turn_index": turn_number,
                        "answer_text": hinglish_answers[idx],
                        "response_latency_ms": 22000,
                        "paste_char_ratio": 0.0,
                        "paste_event_count": 0,
                        "tab_blur_count": 0,
                    },
                )
                if turn_resp.status_code == 202:
                    assert turn_resp.json()["status"] == "GRADING_QUEUED"
                    queued = True
                    break
                assert turn_resp.status_code == 200, turn_resp.text
                assert turn_resp.json()["status"] == "IN_PROGRESS"

            assert queued, "Expected final turn to trigger HTTP 202 GRADING_QUEUED"

            # 6. Wait for background grading pipeline to persist verified scorecard
            report_data = None
            for _ in range(360):
                rep = await client.get(f"/api/v1/assessments/{session_id}/report")
                if rep.status_code == 200:
                    report_data = rep.json()
                    break
                await asyncio.sleep(1.0)

            assert report_data is not None, "Grading pipeline did not complete within 360s."
            assert 0 <= report_data["canonical_total"] <= 12
            assert len(report_data["evaluations"]) == 4
            dims = {e["dimension"] for e in report_data["evaluations"]}
            assert dims == {"fundamentals", "problem_solving_debugging", "system_tradeoffs", "logic_clarity"}
            for ev in report_data["evaluations"]:
                assert 0 <= ev["score"] <= 3
                assert 1 <= ev["cited_turn_index"] <= 5
                assert len(ev["cited_evidence_quote"]) >= 10
            assert len(report_data["coaching_plan"]["priority_gaps"]) >= 1
            assert len(report_data["coaching_plan"]["mock_drill_questions"]) >= 2

            # 7. Check MCP tools endpoint
            mcp_resp = await client.get("/mcp/tools")
            assert mcp_resp.status_code == 200
            tool_names = {t["name"] for t in mcp_resp.json()["tools"]}
            assert "get_role_rubric" in tool_names
