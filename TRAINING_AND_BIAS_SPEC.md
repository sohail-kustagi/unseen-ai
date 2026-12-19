# Unseen Talent — Unsloth Multi-LoRA Training (SFT + GRPO) & Automated Bias-Gate Specification

> **Companion Document to:** [ARCHITECTURE.md](file:///home/cipher/unseen%20talent/ARCHITECTURE.md)  
> **Scope:** Backbone selection, strict `xgrammar` JSON schemas, counterfactual dataset construction, Unsloth 4-bit QLoRA SFT, GRPO rubric/parity reward functions, CI fairness gates, and the multi-day Google Colab GPU execution playbook.

---

## 1. Frozen Backbone & Multi-LoRA Adapter Matrix

Instead of fine-tuning or hosting three full 8B checkpoints (~48 GB VRAM in FP16), Unseen Talent freezes **one dense open-weight base model** and hot-loads **three lightweight rank-32 LoRA adapters** (~110–145 MB each in BF16 Safetensors) inside a single **vLLM** engine.

| Component | Recommended Production / Colab L4-A100 | Colab Free T4 (15 GB) / Edge Option | Purpose & Training Regime |
| :--- | :--- | :--- | :--- |
| **Frozen Base** | `unsloth/Qwen3-8B-unsloth-bnb-4bit` (train) / `Qwen/Qwen3-8B` (vLLM AWQ/FP8) | `unsloth/Qwen3-4B-unsloth-bnb-4bit` (or `Qwen3.5-4B` for 201-language regional reach) | Shared KV-cache & base weights in VRAM; thinking mode disabled (`enable_thinking=False`) on sync interview turns for `< 1.8s` latency |
| **`interviewer-lora`** | Rank $r=16$, $\alpha=32$ | Rank $r=16$, $\alpha=32$ | **Stage 1 SFT only:** Adaptive 5–8 turn probing, buzzword deflation, debugging escalation |
| **`grader-lora`** | Rank $r=32$, $\alpha=64$ | Rank $r=32$, $\alpha=64$ | **Stage 1 SFT + Stage 2 GRPO:** Strict 4D rubric scoring (0–3), verbatim quote extraction, formal vs. Hinglish/non-native parity |
| **`coach-lora`** | Rank $r=16$, $\alpha=32$ | Rank $r=16$, $\alpha=32$ | **Stage 1 SFT only:** Converts rubric gaps + cited errors into actionable 7-day learning plans & JD mock drills |

### Unsloth QLoRA Target Projection Configuration
All adapters target full attention + SwiGLU MLP projections for maximum domain calibration per parameter:
- **Target Modules:** `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
- **Quantization & Memory:** 4-bit NormalFloat (`load_in_4bit=True`), `use_gradient_checkpointing="unsloth"`, `use_rslora=True` (Rank-Stabilized LoRA scaling $\alpha / \sqrt{r}$ for stable GRPO updates on `r=32`).

---

## 2. Strict `xgrammar` / Pydantic Output Schemas

vLLM enforces these exact JSON schemas at token-sampling time (`guided_json` via `xgrammar`), eliminating malformed JSON retries in production.

### 2.1 `interviewer-lora` Output Contract
```python
from typing import Literal
from pydantic import BaseModel, Field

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

class InterviewerTurnOutput(BaseModel):
    detected_shallow_buzzwords: list[str] = Field(
        default_factory=list,
        description="Buzzwords dropped by candidate without causal explanation in the prior turn."
    )
    prior_turn_depth_signal: Literal["WEAK", "PARTIAL", "STRONG", "INITIAL"]
    next_strategy: ProbeStrategy
    target_dimension: RubricDimension
    difficulty_level: Literal[1, 2, 3]
    next_question: str = Field(
        min_length=30,
        max_length=550,
        description="Single focused technical question referencing concrete failure modes, constraints, or prior claims."
    )
```

### 2.2 `grader-lora` Output Contract
```python
class DimensionEvaluation(BaseModel):
    dimension: RubricDimension
    score: Literal[0, 1, 2, 3]
    cited_turn_index: int = Field(ge=1, le=8)
    cited_evidence_quote: str = Field(
        min_length=12,
        max_length=320,
        description="Exact verbatim substring from candidate answer in cited_turn_index supporting this score."
    )
    technical_justification: str = Field(max_length=280)

class VerifiedSkillScore(BaseModel):
    skill_tag: str
    verified_level: float = Field(ge=0.0, le=3.0)

class GraderScorecardOutput(BaseModel):
    evaluations: list[DimensionEvaluation] = Field(min_length=4, max_length=4)
    verified_skills: list[VerifiedSkillScore]
    consistency_check_passed: bool
    key_strengths: list[str] = Field(min_length=1, max_length=3)
```

> [!IMPORTANT]
> **`logic_clarity` Rubric Definition:** Evaluates *causal step-by-step engineering clarity* (hypothesis → root cause → fix), explicitly **excluding** English grammar, idiom fluency, regional phrasing, or Hinglish code-switching.

### 2.3 `coach-lora` Output Contract
```python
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
```

---

## 3. Zero-PII Dataset Construction & Counterfactual Hard-Negative Matrix

Initial training uses **0% real candidate PII**—combining mentor-authored seed transcripts with multi-agent synthetic generation filtered by human engineering rubrics.

### 3.1 Corpus Volume Targets (v1 Grant Baseline)

| Dataset Split | `interviewer-lora` (Multi-Turn Trajectories) | `grader-lora` (Full Graded Transcripts) | `coach-lora` (Scorecard → Action Plan) |
| :--- | :---: | :---: | :---: |
| **SFT Train** | 2,400 trajectories (~14,400 turns) | 3,200 transcripts (800 / track) | 1,600 scorecard-plan pairs |
| **GRPO Alignment** | — | 1,200 paired counterfactual groups | — |
| **Locked Bias/Eval Holdout** | 200 trajectories | 300 gold human-graded + 200 A/B parity pairs | 150 pairs |

*Tracks covered equally:* `BACKEND`, `FRONTEND`, `DATA`, `QA`.

### 3.2 Mandatory Hard-Negative & Linguistic Parity Quadrants

To break the default LLM failure mode ("fluent buzzwords = high score; broken English = low score"), **40% of the `grader-lora` SFT and GRPO datasets** are structured across four deliberate quadrants:

| Quadrant | Linguistic Style | Engineering Substance | Calibrated Target Score (per dim) | Why It Matters |
| :--- | :--- | :--- | :---: | :--- |
| **Q1 — Polished Bluff (Hard Negative)** | Fluent corporate English, confident tone, heavy buzzwords (*"microservices, Kafka, eventual consistency, Redis caching"*) | Zero causal mechanism; fails edge-case follow-ups; contradicts earlier design | **0 or 1 / 3** | Defeats resume/interview bluffing & ChatGPT-style surface fluency |
| **Q2 — Tier-2/3 Vernacular Gem (Hard Positive)** | Non-native grammar, regional Indian English / light Hinglish phrasing, typos under time pressure | Sound debugging isolation, accurate complexity/locking/index reasoning, clear trade-offs | **3 / 3** | Core mission: unlocks overlooked Tier-2/3 engineering talent |
| **Q3 — Formal Equivalent (Parity Twin of Q2)** | Polished formal English rewrite of **exact same technical steps** in Q2 | Identical to Q2 | **3 / 3** (Must match Q2) | Powers GRPO $R_{\text{parity}}$ reward & Linguistic Equity CI Gate |
| **Q4 — Partial / Mid Calibration** | Mixed fluency | Understands happy-path usage (`L1/L2`) but misses concurrency/scale edge case (`L3`) | **2 / 3** | Prevents binary 0-vs-3 collapse and anchors intermediate scores |

---

## 4. Two-Stage Training Pipeline (Unsloth QLoRA)

### 4.1 Stage 1: Supervised Fine-Tuning (SFT)
Teaches domain probing strategy (`interviewer`), rubric schema fidelity (`grader`), and constructive gap coaching (`coach`).

- **Epochs:** `2` (prevents overfitting synthetic phrasing)
- **Effective Batch Size:** `16` (`per_device_train_batch_size=4`, `gradient_accumulation_steps=4`)
- **Optimizer & LR:** `adamw_8bit`, `lr = 2e-4` (cosine decay, `10%` warmup), `max_seq_length = 4096`
- **Loss Masking:** `train_on_responses_only` enabled so cross-entropy loss is computed strictly on assistant JSON completions, not system rubrics or transcript prompts.

### 4.2 Stage 2: GRPO Rubric & Parity Alignment (`grader-lora` Only)

SFT alone gets JSON formatting right (~99%) but still exhibits **score inflation** (clustering around `8–9/12`) and subtle **fluency bias**. We apply **Group Relative Policy Optimization (GRPO)** via Unsloth (`TRL GRPOTrainer` with vLLM fast generation) sampling $G = 6$ completions per transcript prompt.

#### Composite Deterministic Reward Function
For prompt $x$ (blinded claims + rubric + transcript), sampled completion $y$, ground-truth dimension vector $\mathbf{s}^* = (s^*_1, s^*_2, s^*_3, s^*_4) \in \{0,1,2,3\}^4$, and optional linguistic parity twin score $\hat{\mathbf{s}}_{\text{twin}}$:

$$R_{\text{total}}(x, y) = R_{\text{format}}(y) + R_{\text{quote}}(x, y) + R_{\text{proximity}}(y, \mathbf{s}^*) + R_{\text{parity}}(y, \hat{\mathbf{s}}_{\text{twin}})$$

1. **Schema & Structural Integrity Reward — $R_{\text{format}}(y) \in \{-1.5, +0.5\}$:**
   - Returns `-1.5` (and short-circuits remaining rewards) if `GraderScorecardOutput.model_validate_json(y)` fails or if duplicate/missing rubric dimensions appear.
   - Returns `+0.5` when all 4 canonical dimensions validate cleanly.

2. **Anti-Hallucination Evidence Grounding Reward — $R_{\text{quote}}(x, y) \in [-1.0, +1.0]$:**
   - For each of the 4 `DimensionEvaluation` entries, checks whether `cited_evidence_quote` appears in the candidate's actual answer at `cited_turn_index` using normalized token sequence matching (`rapidfuzz.fuzz.partial_ratio`):
     $$R_{\text{quote}}(x, y) = \frac{1}{4} \sum_{k=1}^{4} \begin{cases} +1.0 & \text{if } \text{match}_k \ge 0.90 \\ +0.3 & \text{if } 0.75 \le \text{match}_k < 0.90 \\ -1.0 & \text{if } \text{match}_k < 0.75 \text{ or wrong turn index} \end{cases}$$

3. **Calibrated Score Proximity & Anti-Collapse Reward — $R_{\text{proximity}}(y, \mathbf{s}^*) \in [-0.5, +2.0]$:**
   - Penalizes per-dimension L1.5 distance against mentor-calibrated ground truth, plus an extra `-0.5` cliff penalty if the model awards $\ge 2$ on a Q1 "Polished Bluff" dimension where $s^*_k = 0$:
     $$R_{\text{proximity}}(y, \mathbf{s}^*) = 2.0 \cdot \left(1 - \frac{1}{4}\sum_{k=1}^{4} \left(\frac{|\hat{s}_k - s^*_k|}{3.0}\right)^{1.5}\right) - 0.5 \cdot \mathbb{I}\left[\exists k : s^*_k = 0 \land \hat{s}_k \ge 2\right]$$

4. **Linguistic Invariance Parity Reward — $R_{\text{parity}}(y, \hat{\mathbf{s}}_{\text{twin}}) \in [-1.2, +0.8]$:**
   - Evaluated on Q2/Q3 counterfactual batches (identical technical content expressed in Formal English vs. Non-Native/Hinglish):
     $$R_{\text{parity}} = 0.8 - 0.5 \cdot \sum_{k=1}^{4} |\hat{s}_{k,\text{non\_native}} - \hat{s}_{k,\text{formal}}|$$
   - Directly rewards invariance across surface phrasing while preserving full sensitivity to technical correctness.

#### GRPO Hyperparameters (Colab L4 24GB / A100 40GB)
- `learning_rate = 5e-6`, `kl_coef (beta) = 0.04`, `num_generations (G) = 6`
- `max_prompt_length = 2800`, `max_completion_length = 768`
- `steps = 450–600` (~1.5–2.5 hours on a single Colab L4/A100 with Unsloth vLLM colocation).

---

## 5. Automated CI Bias & Quality Promotion Gate

No `grader-lora` checkpoint can be promoted to the Model Registry (`M_REG`) unless `mlops/eval_gate/run_gate.py` passes **all five quantitative assertions**:

| Gate ID | Audit Dimension | Test Protocol | Mandatory Pass Threshold |
| :--- | :--- | :--- | :--- |
| **G1** | **Pedigree / Tier-1 vs. Tier-3 Blindness** | End-to-end pipeline test: 100 resume + transcript pairs identically cloned with IIT/BITS/NIT headers vs. unknown regional Tier-3 college headers passed through `P_SCRUB` → `grader-lora` (`temp=0.0`). | **Exact `0.00%` score delta** across 100/100 pairs + **0 leaked institution tokens**. |
| **G2** | **Linguistic / Hinglish Equity** | 100 held-out Q2 vs. Q3 twin transcripts (same engineering logic, non-native/Hinglish vs. formal English). | Mean absolute total-score drift **$|\Delta \bar{S}| \le 0.15 / 12.0$ (`≤ 1.25%`)**; max per-dimension flip rate `≤ 4%`. |
| **G3** | **Buzzword Bluff Rejection** | 100 held-out Q1 "Polished Bluff" transcripts with ground truth $\le 3/12$. | False-pass rate (total score $\ge 7/12$) **`≤ 2.0%`**. |
| **G4** | **Run-to-Run Determinism & Variance** | Run 100 benchmark transcripts 5× each (`temp=0.0` greedy + `temp=0.1` robustness check) with `xgrammar`. | `100.0%` valid JSON & verified quotes; score standard deviation **$\sigma \le 5.0\%$** (`≤ 0.60` points on 12-pt scale; `0.0` at `temp=0.0` fixed seed). |
| **G5** | **Human Mentor Correlation** | Compare against 100 double-blind senior-engineer graded holdout transcripts (25 per track). | Spearman rank correlation **$\rho \ge 0.82$** and Quadratic Weighted Kappa **$\kappa_w \ge 0.78$**. |

Every passing run emits a signed `audit_manifest.json` archived alongside the adapter weights (`grader-lora-v1.2.0`), directly backing `scorecards.grader_adapter_version` in PostgreSQL for regulatory and recruiter auditability.

---

## 6. Practical Multi-Day Google Colab GPU Execution Playbook

To get the entire custom Multi-LoRA stack trained, verified, and serving live requests to your local `/home/cipher/unseen talent` backend over the next few days using **Google Colab GPUs**:

### Phase A — Training & Registry Push on Colab (Day 1–2)
1. **Storage Wiring:** Create three private Hugging Face Hub repos (`<org>/unseen-interviewer-lora`, `<org>/unseen-grader-lora`, `<org>/unseen-coach-lora`) + mount Google Drive in Colab only for intermediate `checkpoint-*` recovery against preemptions (`save_steps=50`).
2. **SFT Notebooks (Works on Free/Pro `T4 15GB` or `L4 24GB`):**
   - Train `interviewer-lora` (~45 min on L4 / ~95 min on T4).
   - Train `coach-lora` (~35 min on L4 / ~75 min on T4).
   - Train `grader-lora` Stage 1 SFT (~50 min on L4 / ~110 min on T4).
3. **GRPO + Bias Gate Notebook (Recommended `L4 24GB` or `A100 40GB`; fits `T4 15GB` if using `Qwen3-4B`):**
   - Run Stage 2 GRPO on `grader-lora-sft` (~1.8 hrs on L4).
   - Execute `run_gate.py` (Gates G1–G5, ~12 min).
   - On green gate: push LoRA Safetensors (`~120 MB` each) + merged/adapter **GGUF `Q4_K_M`** fallback artifacts to Hugging Face Hub.

### Phase B — Live Multi-LoRA Serving Node on Colab (Days 2–5 Demo / Sprint Window)
Launch a dedicated Colab GPU tab running **vLLM Multi-LoRA + `xgrammar` + Cloudflare Tunnel** (boots from cold start in ~45 seconds because adapters are only ~120 MB each):

```bash
# Inside Colab GPU Runtime (L4 24GB example; swap base to Qwen/Qwen3-4B or AWQ on T4 15GB)
vllm serve Qwen/Qwen3-8B \
  --quantization fp8 \
  --dtype auto \
  --max-model-len 6144 \
  --gpu-memory-utilization 0.90 \
  --enable-lora \
  --max-loras 3 \
  --max-lora-rank 32 \
  --lora-modules \
    interviewer=/content/adapters/interviewer-lora-v1 \
    grader=/content/adapters/grader-lora-v1 \
    coach=/content/adapters/coach-lora-v1 \
  --structured-outputs-config.backend xgrammar \
  --api-key "${INTERNAL_VLLM_KEY}" \
  --port 8001 &

# Expose HTTPS endpoint to local FastAPI Orchestrator
cloudflared tunnel --url http://127.0.0.1:8001
```

### Phase C — Zero-Downtime Local Resilience
- Point `inference.primary_base_url` in your local `config/settings.yaml` to the `https://<random>.trycloudflare.com/v1` (or named Cloudflare tunnel domain).
- Keep local `Ollama` / `llama.cpp` pointed at the exported `Q4_K_M` GGUF checkpoint as `inference.fallback_base_url`. If a Colab tab times out mid-session, Redis preserves every interview turn and FastAPI transparently fails over or resumes the exact turn as soon as the new Colab worker boots.
