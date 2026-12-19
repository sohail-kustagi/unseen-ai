"""Deterministic GRPO reward functions for grader-lora rubric & parity alignment.

Compatible with Hugging Face TRL GRPOTrainer signature:
    reward_fn(prompts, completions, **kwargs) -> list[float]
"""

from __future__ import annotations

import json
import re
from typing import Any

from rapidfuzz import fuzz

CANONICAL_DIMENSIONS: tuple[str, ...] = (
    "fundamentals",
    "problem_solving_debugging",
    "system_tradeoffs",
    "logic_clarity",
)

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def unwrap_completion(completion: Any) -> str:
    """Normalize string or TRL chat-message list completions and strip thinking/fences."""
    if isinstance(completion, list) and completion:
        last = completion[-1]
        text = last.get("content", "") if isinstance(last, dict) else str(last)
    elif isinstance(completion, dict):
        text = str(completion.get("content", ""))
    else:
        text = str(completion)
    text = _THINK_RE.sub("", text).strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _parse_valid_scorecard(completion: Any) -> dict[str, Any] | None:
    raw = unwrap_completion(completion)
    try:
        obj = json.loads(raw)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(obj, dict):
        return None
    evals = obj.get("evaluations")
    if not isinstance(evals, list) or len(evals) != 4:
        return None
    if not isinstance(obj.get("consistency_check_passed"), bool):
        return None
    strengths = obj.get("key_strengths")
    if not isinstance(strengths, list) or not (1 <= len(strengths) <= 4):
        return None

    seen_dims: set[str] = set()
    for ev in evals:
        if not isinstance(ev, dict):
            return None
        dim = ev.get("dimension")
        if dim not in CANONICAL_DIMENSIONS or dim in seen_dims:
            return None
        seen_dims.add(dim)
        score = ev.get("score")
        if not isinstance(score, int) or isinstance(score, bool) or not (0 <= score <= 3):
            return None
        turn_idx = ev.get("cited_turn_index")
        if not isinstance(turn_idx, int) or isinstance(turn_idx, bool) or not (1 <= turn_idx <= 8):
            return None
        quote = ev.get("cited_evidence_quote")
        if not isinstance(quote, str) or len(quote.strip()) < 10:
            return None
        just = ev.get("technical_justification")
        if not isinstance(just, str) or not just.strip():
            return None

    if seen_dims != set(CANONICAL_DIMENSIONS):
        return None
    return obj


def format_reward_func(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
    """+0.5 for strictly valid 4D GraderScorecardOutput JSON, -1.5 otherwise."""
    return [0.5 if _parse_valid_scorecard(c) is not None else -1.5 for c in completions]


def quote_grounding_reward_func(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
    """
    Checks verbatim quote grounding via rapidfuzz partial_ratio against the candidate's actual turns.
    Per dimension: +1.0 (>=90), +0.3 (75..90), -1.0 (<75 or wrong turn). Averaged to [-1.0, +1.0].
    """
    turns_batch = kwargs.get("turns") or [None] * len(completions)
    rewards: list[float] = []
    for comp, turns in zip(completions, turns_batch):
        parsed = _parse_valid_scorecard(comp)
        if parsed is None or not turns:
            rewards.append(-1.0)
            continue
        by_idx = {int(t["turn_index"]): str(t.get("answer_text") or "") for t in turns}
        dim_rewards: list[float] = []
        for ev in parsed["evaluations"]:
            t_idx = int(ev["cited_turn_index"])
            quote = str(ev["cited_evidence_quote"]).lower().strip()
            answer = by_idx.get(t_idx, "").lower()
            if not answer:
                dim_rewards.append(-1.0)
                continue
            ratio = float(fuzz.partial_ratio(quote, answer))
            if ratio >= 90.0:
                dim_rewards.append(1.0)
            elif ratio >= 75.0:
                dim_rewards.append(0.3)
            else:
                dim_rewards.append(-1.0)
        rewards.append(round(sum(dim_rewards) / 4.0, 4))
    return rewards


def score_proximity_reward_func(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
    """
    Penalizes L1.5 distance against mentor-calibrated ground truth + -0.5 cliff penalty
    if a Q1 bluff dimension with ground truth 0 is falsely scored >= 2.
    Range: [-0.5, +2.0].
    """
    gt_batch = kwargs.get("ground_truth_scores") or [None] * len(completions)
    rewards: list[float] = []
    for comp, gt in zip(completions, gt_batch):
        parsed = _parse_valid_scorecard(comp)
        if parsed is None or not isinstance(gt, dict):
            rewards.append(-0.5)
            continue
        preds = {ev["dimension"]: int(ev["score"]) for ev in parsed["evaluations"]}
        dist_sum = 0.0
        bluff_violation = False
        for dim in CANONICAL_DIMENSIONS:
            s_star = int(gt.get(dim, 0))
            s_hat = int(preds[dim])
            dist_sum += (abs(s_hat - s_star) / 3.0) ** 1.5
            if s_star == 0 and s_hat >= 2:
                bluff_violation = True
        reward = 2.0 * (1.0 - dist_sum / 4.0) - (0.5 if bluff_violation else 0.0)
        rewards.append(round(reward, 4))
    return rewards


def compute_twin_parity_reward(scores_non_native: dict[str, int], scores_formal: dict[str, int]) -> float:
    """Linguistic invariance reward: +0.8 for exact parity, -0.5 per absolute point drift."""
    drift = sum(abs(int(scores_non_native[d]) - int(scores_formal[d])) for d in CANONICAL_DIMENSIONS)
    return round(0.8 - 0.5 * drift, 4)


def composite_grader_reward_func(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
    """Sum of format + quote grounding + proximity rewards (ideal ceiling: +3.5)."""
    r_fmt = format_reward_func(prompts, completions, **kwargs)
    r_quote = quote_grounding_reward_func(prompts, completions, **kwargs)
    r_prox = score_proximity_reward_func(prompts, completions, **kwargs)
    out: list[float] = []
    for f_val, q_val, p_val in zip(r_fmt, r_quote, r_prox):
        if f_val < 0:
            out.append(-1.5)
        else:
            out.append(round(f_val + q_val + p_val, 4))
    return out
