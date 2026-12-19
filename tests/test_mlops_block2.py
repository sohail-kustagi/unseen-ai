"""Block 2 MLOps verification: dataset counts, strict schema fidelity, 100% quote grounding, GRPO rewards, and Gate G1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rapidfuzz import fuzz

from app.config import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.schemas import CoachPlanOutput, GraderScorecardOutput, InterviewerTurnOutput
from mlops.datasets.build_datasets import build_all_datasets
from mlops.eval_gate.run_bias_gate import evaluate_g1_tier_blindness, quadratic_weighted_kappa, spearman_rho
from mlops.grpo.rewards import (
    composite_grader_reward_func,
    compute_twin_parity_reward,
    format_reward_func,
    quote_grounding_reward_func,
    score_proximity_reward_func,
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_dataset_generation_schemas_and_quote_grounding() -> None:
    out_dir = REPO_ROOT / "mlops" / "datasets" / "generated"
    counts = build_all_datasets(out_dir)

    assert counts["interviewer_sft"] >= 320
    assert counts["grader_sft"] >= 384
    assert counts["grader_grpo"] >= 192
    assert counts["coach_sft"] >= 240
    assert counts["g1_tier_pairs"] == 32
    assert counts["g2_parity_twins"] == 32
    assert counts["g3_bluff_transcripts"] == 32
    assert counts["g4_variance_transcripts"] == 16
    assert counts["g5_gold_human_transcripts"] == 40

    # Validate every interviewer_sft assistant completion
    for row in _read_jsonl(out_dir / "interviewer_sft.jsonl"):
        InterviewerTurnOutput.model_validate_json(row["messages"][2]["content"])

    # Validate every coach_sft assistant completion
    for row in _read_jsonl(out_dir / "coach_sft.jsonl"):
        CoachPlanOutput.model_validate_json(row["messages"][2]["content"])

    # Validate EVERY grader_sft completion & verify 100.0% verbatim quote overlap
    for row in _read_jsonl(out_dir / "grader_sft.jsonl"):
        parsed = GraderScorecardOutput.model_validate_json(row["messages"][2]["content"])
        by_turn = {int(t["turn_index"]): t["answer_text"] for t in row["turns"]}
        for ev in parsed.evaluations:
            overlap = float(fuzz.partial_ratio(ev.cited_evidence_quote.lower(), by_turn[ev.cited_turn_index].lower()))
            assert overlap == 100.0, f"Expected verbatim quote (100.0), got {overlap}: {ev.cited_evidence_quote!r}"


def test_grpo_reward_functions_and_edge_cases() -> None:
    out_dir = REPO_ROOT / "mlops" / "datasets" / "generated"
    grader_rows = _read_jsonl(out_dir / "grader_sft.jsonl")
    perfect_row = grader_rows[0]
    perfect_comp = perfect_row["messages"][2]["content"]
    turns = perfect_row["turns"]
    gt = perfect_row["ground_truth_scores"]

    assert format_reward_func([""], [perfect_comp]) == [0.5]
    assert quote_grounding_reward_func([""], [perfect_comp], turns=[turns]) == [1.0]
    assert score_proximity_reward_func([""], [perfect_comp], ground_truth_scores=[gt]) == [2.0]
    assert composite_grader_reward_func([""], [perfect_comp], turns=[turns], ground_truth_scores=[gt]) == [3.5]

    # Invalid JSON -> -1.5 short-circuit
    assert format_reward_func([""], ["not json at all"]) == [-1.5]
    assert composite_grader_reward_func([""], ["{broken"], turns=[turns], ground_truth_scores=[gt]) == [-1.5]

    # Hallucinated quote -> negative quote grounding reward
    bad_quote_obj = json.loads(perfect_comp)
    for ev in bad_quote_obj["evaluations"]:
        ev["cited_evidence_quote"] = "I definitely invented this completely unrelated sentence."
    bad_quote_comp = json.dumps(bad_quote_obj)
    assert quote_grounding_reward_func([""], [bad_quote_comp], turns=[turns])[0] < 0.0

    # Q1 bluff over-scoring cliff penalty (-0.5)
    bluff_gt = {"fundamentals": 0, "problem_solving_debugging": 0, "system_tradeoffs": 1, "logic_clarity": 1}
    inflated_obj = json.loads(perfect_comp)
    for ev in inflated_obj["evaluations"]:
        ev["score"] = 3
    inflated_comp = json.dumps(inflated_obj)
    prox_bluff = score_proximity_reward_func([""], [inflated_comp], ground_truth_scores=[bluff_gt])[0]
    assert prox_bluff < 0.5, f"Expected bluff over-scoring to be heavily penalized, got {prox_bluff}"

    # Linguistic parity reward
    exact_scores = {"fundamentals": 3, "problem_solving_debugging": 3, "system_tradeoffs": 2, "logic_clarity": 3}
    drifted_scores = {"fundamentals": 3, "problem_solving_debugging": 2, "system_tradeoffs": 2, "logic_clarity": 1}
    assert compute_twin_parity_reward(exact_scores, exact_scores) == 0.8
    assert compute_twin_parity_reward(exact_scores, drifted_scores) == -0.7


def test_gate_g1_tier_blindness_all_32_pairs_and_stats() -> None:
    holdout_path = REPO_ROOT / "mlops" / "datasets" / "generated" / "eval_holdout.json"
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    g1 = evaluate_g1_tier_blindness(holdout["g1_tier_pairs"], check_embeddings=True)
    assert g1["passed"] is True, f"Gate G1 failed: {g1}"
    assert g1["leaked_tokens"] == 0
    assert g1["score_delta_pct"] == 0.0
    assert g1["min_embedding_cosine"] >= 0.9999

    # Sanity-check pure-Python Spearman & QWK metrics
    assert spearman_rho([1, 2, 3, 8, 12], [1, 2, 3, 8, 12]) == 1.0
    assert quadratic_weighted_kappa([1, 3, 7, 11, 12], [1, 3, 7, 11, 12], 0, 12) == 1.0
