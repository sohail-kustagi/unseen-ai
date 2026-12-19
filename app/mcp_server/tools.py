"""Read-only domain MCP tools callable both in-process and over HTTP (/mcp/*)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable

from rapidfuzz import fuzz

from app.schemas import RoleTrack
from app.scrubber.gazetteer import SKILL_TAXONOMY

RUBRIC_VERSION = "rubric-4d-v1.0"

ROLE_RUBRICS: dict[str, dict[str, Any]] = {
    "version": RUBRIC_VERSION,
    "scale": "0 = Unverified/Bluff, 1 = Surface Buzzword, 2 = Applied Happy-Path, 3 = Production-Ready Reasoning",
    "dimensions": {
        "fundamentals": {
            "label": "Core Engineering Fundamentals",
            "criteria": "Explains how the underlying mechanism works (data structures, HTTP/DB semantics, memory, locking, rendering lifecycle). Does NOT credit namedropping tools without mechanism.",
        },
        "problem_solving_debugging": {
            "label": "Problem Solving & Debugging",
            "criteria": "Breaks down failures systematically (hypothesis -> isolation/logs/metrics -> root cause -> minimal safe fix) when given production symptoms or edge cases.",
        },
        "system_tradeoffs": {
            "label": "System & Architectural Trade-offs",
            "criteria": "Articulates concrete trade-offs (latency vs consistency, memory vs CPU, throughput vs cost, complexity vs maintainability) tied to constraints.",
        },
        "logic_clarity": {
            "label": "Causal Logic Clarity",
            "criteria": "Evaluates ONLY logical coherence and causal step-by-step reasoning. NEVER penalizes non-native English grammar, regional phrasing, typos, or Hinglish code-switching.",
        },
    },
    "tracks": {
        "BACKEND": ["API idempotency & retries", "Database indexing, locking & transactions", "Caching invalidation & TTL", "Concurrency & backpressure"],
        "FRONTEND": ["Render lifecycle & state isolation", "Network resilience & caching", "Accessibility & DOM semantics", "Bundle & CWV performance"],
        "DATA": ["Pipeline idempotency & skew handling", "SQL query plans & partitioning", "Model evaluation & leakage checks", "Schema evolution & lineage"],
        "QA": ["Root-cause flaky test isolation", "Contract & boundary test design", "Load/stress bottleneck detection", "CI feedback determinism"],
        "DEVOPS": ["Container isolation & failure recovery", "Zero-downtime rollout & rollback", "Observability (logs/metrics/traces)", "IAM/least-privilege boundaries"],
    },
}


def compute_rubric_hash() -> str:
    canonical = json.dumps(ROLE_RUBRICS, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_role_rubric(role_track: RoleTrack = "BACKEND") -> dict[str, Any]:
    return {
        "rubric_version": RUBRIC_VERSION,
        "rubric_hash": compute_rubric_hash(),
        "role_track": role_track,
        "scale": ROLE_RUBRICS["scale"],
        "dimensions": ROLE_RUBRICS["dimensions"],
        "track_focus": ROLE_RUBRICS["tracks"].get(role_track, ROLE_RUBRICS["tracks"]["BACKEND"]),
    }


def get_skill_taxonomy(role_track: RoleTrack | None = None) -> dict[str, list[str]]:
    if role_track and role_track in SKILL_TAXONOMY:
        return {role_track: list(SKILL_TAXONOMY[role_track])}
    return {k: list(v) for k, v in SKILL_TAXONOMY.items()}


def _best_sentence_match(quote: str, answer_text: str) -> tuple[str, float]:
    """Find best matching verbatim sentence/span inside answer_text for deterministic grounding."""
    clean_answer = answer_text.strip()
    if not clean_answer:
        return "", 0.0
    if quote.strip():
        score = float(fuzz.partial_ratio(quote.lower().strip(), clean_answer.lower()))
        if score >= 85.0:
            return quote.strip(), round(score, 2)
        # Try sentence-level best snippet repair
        chunks = [c.strip() for c in re.split(r"(?<=[.!?;\n])\s+", clean_answer) if len(c.strip()) >= 10]
        if chunks:
            best_chunk = max(chunks, key=lambda ch: fuzz.partial_ratio(quote.lower().strip(), ch.lower()))
            chunk_score = float(fuzz.partial_ratio(quote.lower().strip(), best_chunk.lower()))
            if chunk_score >= score:
                return best_chunk[:340], round(chunk_score, 2)
            return quote.strip(), round(score, 2)
        return quote.strip(), round(score, 2)
    # Empty quote fallback: anchor to first meaningful sentence
    return clean_answer[:220], 0.0


def verify_quote_against_turns(
    *,
    cited_turn_index: int,
    cited_evidence_quote: str,
    turns: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Deterministic anti-hallucination verifier.
    Checks rapidfuzz partial_ratio of cited_evidence_quote against the candidate's actual answer_text.
    """
    answered = [t for t in turns if t.get("answer_text")]
    if not answered:
        return {
            "turn_index": cited_turn_index,
            "verified_quote": cited_evidence_quote,
            "verifier_overlap_score": 0.0,
            "verified": False,
        }

    # Check claimed turn first
    target = next((t for t in answered if int(t["turn_index"]) == int(cited_turn_index)), None)
    if target is not None:
        matched_quote, score = _best_sentence_match(cited_evidence_quote, str(target["answer_text"]))
        if score >= 75.0:
            return {
                "turn_index": int(target["turn_index"]),
                "verified_quote": matched_quote,
                "verifier_overlap_score": score,
                "verified": True,
            }

    # Search across all candidate answers in case turn index was off by one
    best_turn = answered[0]
    best_quote = str(best_turn["answer_text"])[:220]
    best_score = -1.0
    for turn in answered:
        q, sc = _best_sentence_match(cited_evidence_quote, str(turn["answer_text"]))
        if sc > best_score:
            best_score = sc
            best_quote = q
            best_turn = turn

    if best_score < 75.0 and target is not None:
        # Snap to verbatim excerpt from the cited turn so UI never highlights fabricated text
        snippet = str(target["answer_text"]).strip()[:240]
        return {
            "turn_index": int(target["turn_index"]),
            "verified_quote": snippet,
            "verifier_overlap_score": round(max(0.0, best_score), 2),
            "verified": False,
            "snapped_to_verbatim": True,
        }

    return {
        "turn_index": int(best_turn["turn_index"]),
        "verified_quote": best_quote,
        "verifier_overlap_score": round(max(0.0, best_score), 2),
        "verified": best_score >= 75.0,
    }


def verify_transcript_evidence(cited_turn_index: int, cited_evidence_quote: str, turns: list[dict[str, Any]]) -> dict[str, Any]:
    return verify_quote_against_turns(
        cited_turn_index=cited_turn_index,
        cited_evidence_quote=cited_evidence_quote,
        turns=turns,
    )


MCP_TOOL_REGISTRY: dict[str, tuple[str, Callable[..., Any]]] = {
    "get_role_rubric": ("Returns canonical 4-dimension technical rubric and version hash for a role track.", get_role_rubric),
    "get_skill_taxonomy": ("Returns canonical technical skill taxonomy grouped by role track.", get_skill_taxonomy),
    "verify_transcript_evidence": ("Verifies a cited evidence quote against real candidate transcript turns.", verify_transcript_evidence),
}


def list_mcp_tools() -> list[dict[str, str]]:
    return [{"name": name, "description": desc} for name, (desc, _) in MCP_TOOL_REGISTRY.items()]


def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
    entry = MCP_TOOL_REGISTRY.get(tool_name)
    if entry is None:
        raise KeyError(f"Unknown MCP tool: {tool_name}")
    _, fn = entry
    return fn(**arguments)
