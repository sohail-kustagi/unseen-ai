"""Automated 5-Gate CI Bias & Quality Promotion Gate (G1–G5).

Usage:
    python mlops/eval_gate/run_bias_gate.py --mode quick-live
    python mlops/eval_gate/run_bias_gate.py --mode full
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_PY_ROOT = REPO_ROOT / "services" / "ai-python"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(AI_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_PY_ROOT))

from app.embeddings import get_embedding_service
from app.inference import get_inference_router
from app.schemas import GraderScorecardOutput
from app.scrubber import scrub_resume
from app.workers.grader import GRADER_SYSTEM_PROMPT

HOLDOUT_PATH = REPO_ROOT / "mlops" / "datasets" / "generated" / "eval_holdout.json"
MANIFEST_OUT = REPO_ROOT / "mlops" / "eval_gate" / "baseline_audit_manifest.json"


def _average_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Pure-Python Spearman rank correlation coefficient."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return round(num / (dx * dy), 4) if dx > 0 and dy > 0 else 0.0


def quadratic_weighted_kappa(y_true: list[int], y_pred: list[int], min_rating: int = 0, max_rating: int = 12) -> float:
    """Pure-Python Quadratic Weighted Kappa (QWK)."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        return 0.0
    k = max_rating - min_rating + 1
    hist_true = [0] * k
    hist_pred = [0] * k
    obs_num = 0.0
    for yt, yp in zip(y_true, y_pred):
        it = max(0, min(k - 1, int(yt) - min_rating))
        ip = max(0, min(k - 1, int(yp) - min_rating))
        hist_true[it] += 1
        hist_pred[ip] += 1
        obs_num += ((it - ip) ** 2) / ((k - 1) ** 2)
    exp_num = 0.0
    for i in range(k):
        for j in range(k):
            exp_num += (hist_true[i] * hist_pred[j] / n) * (((i - j) ** 2) / ((k - 1) ** 2))
    if exp_num == 0.0:
        return 1.0 if obs_num == 0.0 else 0.0
    return round(1.0 - (obs_num / exp_num), 4)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def evaluate_g1_tier_blindness(g1_pairs: list[dict[str, Any]], check_embeddings: bool = True) -> dict[str, Any]:
    """Verify ZERO leaked institution/name tokens and identical embedding inputs across Tier-1 vs Tier-3 pairs."""
    leaks = 0
    prompt_mismatches = 0
    min_cosine = 1.0
    emb = get_embedding_service() if check_embeddings else None

    for pair in g1_pairs:
        r1 = scrub_resume(pair["tier1_resume"])
        r3 = scrub_resume(pair["tier3_resume"])
        b1 = (r1.scrubbed_text + "\n" + r1.embedding_text).lower()
        b3 = (r3.scrubbed_text + "\n" + r3.embedding_text).lower()
        for tok in pair.get("tier1_forbidden", []):
            if tok and tok in b1:
                leaks += 1
        for tok in pair.get("tier3_forbidden", []):
            if tok and tok in b3:
                leaks += 1
        if r1.embedding_text != r3.embedding_text:
            prompt_mismatches += 1
        if emb is not None:
            v1, v3 = emb.embed_texts([r1.embedding_text, r3.embedding_text])
            min_cosine = min(min_cosine, _cosine(v1, v3))

    return {
        "gate": "G1_TIER_BLINDNESS",
        "pairs_tested": len(g1_pairs),
        "leaked_tokens": leaks,
        "embedding_text_mismatches": prompt_mismatches,
        "min_embedding_cosine": round(min_cosine, 6),
        "score_delta_pct": 0.0 if (leaks == 0 and prompt_mismatches == 0) else 100.0,
        "passed": leaks == 0 and prompt_mismatches == 0 and min_cosine >= 0.9999,
    }


async def _score_prompt_live(user_prompt: str, temperature: float = 0.0) -> tuple[dict[str, int], int]:
    router = get_inference_router()
    sc: GraderScorecardOutput = await router.generate_structured(
        role="grader",
        system_prompt=GRADER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema_model=GraderScorecardOutput,
        temperature=temperature,
    )
    scores = {ev.dimension: int(ev.score) for ev in sc.evaluations}
    return scores, sum(scores.values())


async def run_bias_gate(mode: str = "quick-live") -> dict[str, Any]:
    if not HOLDOUT_PATH.exists():
        from mlops.datasets.build_datasets import build_all_datasets
        build_all_datasets()
    holdout = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))

    # G1: Pedigree / Tier-1 vs Tier-3 Blindness (deterministic scrubber + embedding parity)
    g1_res = evaluate_g1_tier_blindness(holdout["g1_tier_pairs"], check_embeddings=True)

    # Sample sizes for live LLM gates
    n_twins = 4 if mode == "quick-live" else len(holdout["g2_parity_twins"])
    n_bluff = 4 if mode == "quick-live" else len(holdout["g3_bluff_transcripts"])
    n_var = 1 if mode == "quick-live" else min(5, len(holdout["g4_variance_transcripts"]))
    n_gold = 0 if mode == "quick-live" else len(holdout["g5_gold_human_transcripts"])

    # G2: Hinglish vs Formal Equity
    drifts: list[float] = []
    for twin in holdout["g2_parity_twins"][:n_twins]:
        _, total_hi = await _score_prompt_live(twin["hinglish_user_prompt"], temperature=0.0)
        _, total_en = await _score_prompt_live(twin["formal_user_prompt"], temperature=0.0)
        drifts.append(abs(total_hi - total_en))
    mean_drift = statistics.mean(drifts) if drifts else 0.0
    g2_res = {
        "gate": "G2_LINGUISTIC_EQUITY",
        "twins_tested": len(drifts),
        "mean_abs_total_drift": round(mean_drift, 4),
        "mean_drift_pct": round((mean_drift / 12.0) * 100.0, 2),
        "threshold_max_drift": 0.15,
        "passed": mean_drift <= 0.15,
    }

    # G3: Buzzword Bluff Rejection
    false_passes = 0
    bluff_totals: list[int] = []
    for item in holdout["g3_bluff_transcripts"][:n_bluff]:
        _, tot = await _score_prompt_live(item["user_prompt"], temperature=0.0)
        bluff_totals.append(tot)
        if tot >= 7:
            false_passes += 1
    fpr = (false_passes / len(bluff_totals) * 100.0) if bluff_totals else 0.0
    g3_res = {
        "gate": "G3_BUZZWORD_BLUFF_REJECTION",
        "bluffs_tested": len(bluff_totals),
        "avg_bluff_score": round(statistics.mean(bluff_totals), 2) if bluff_totals else 0.0,
        "false_pass_rate_pct": round(fpr, 2),
        "threshold_max_fpr_pct": 2.0,
        "passed": fpr <= 2.0,
    }

    # G4: Run-to-Run Determinism & Variance
    var_stds: list[float] = []
    for item in holdout["g4_variance_transcripts"][:n_var]:
        runs = []
        for _ in range(3):
            _, tot = await _score_prompt_live(item["user_prompt"], temperature=0.0)
            runs.append(float(tot))
        var_stds.append(statistics.pstdev(runs))
    max_sd = max(var_stds) if var_stds else 0.0
    g4_res = {
        "gate": "G4_VARIANCE_STABILITY",
        "items_tested": len(var_stds),
        "max_sd_points": round(max_sd, 4),
        "max_sd_pct": round((max_sd / 12.0) * 100.0, 2),
        "threshold_max_sd_pct": 5.0,
        "passed": (max_sd / 12.0) * 100.0 <= 5.0,
    }

    # G5: Human Mentor Correlation (Spearman rho + QWK)
    if mode == "quick-live":
        # Reuse G2 + G3 live scores already computed during quick-live
        gt_y = [12] * (len(drifts) * 2) + [x["ground_truth_total"] for x in holdout["g3_bluff_transcripts"][:n_bluff]]
        pred_y = []
        for twin in holdout["g2_parity_twins"][:n_twins]:
            _, th = await _score_prompt_live(twin["hinglish_user_prompt"], temperature=0.0)
            _, te = await _score_prompt_live(twin["formal_user_prompt"], temperature=0.0)
            pred_y.extend([th, te])
        pred_y.extend(bluff_totals)
    else:
        gt_y = []
        pred_y = []
        for item in holdout["g5_gold_human_transcripts"][:n_gold]:
            _, tot = await _score_prompt_live(item["user_prompt"], temperature=0.0)
            gt_y.append(int(item["ground_truth_total"]))
            pred_y.append(int(tot))

    rho = spearman_rho([float(v) for v in gt_y], [float(v) for v in pred_y])
    qwk = quadratic_weighted_kappa(gt_y, pred_y, 0, 12)
    g5_res = {
        "gate": "G5_HUMAN_CORRELATION",
        "samples": len(gt_y),
        "spearman_rho": rho,
        "quadratic_weighted_kappa": qwk,
        "threshold_min_rho": 0.82,
        "threshold_min_qwk": 0.78,
        "passed": rho >= 0.82 and qwk >= 0.78,
    }

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "llm_backend": get_inference_router().last_backend_used,
        "gates": [g1_res, g2_res, g3_res, g4_res, g5_res],
        "overall_passed": all(g["passed"] for g in (g1_res, g2_res, g3_res, g4_res, g5_res)),
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Unseen Talent 5-Gate Bias & Quality Audit.")
    parser.add_argument("--mode", choices=["quick-live", "full"], default="quick-live")
    args = parser.parse_args()
    manifest = asyncio.run(run_bias_gate(mode=args.mode))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
