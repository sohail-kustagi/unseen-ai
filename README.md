# Unseen Talent — Multi-LoRA AI Plane (`unseen-ai`)

Domain-adapted **Multi-LoRA** AI orchestration, blind PII scrubbing, adaptive interviewing, GRPO rubric alignment, and 5-gate fairness auditing for **Unseen Talent**.  
Companion Go Core Hiring Service: **[`sohail-kustagi/unseen-backend`](https://github.com/sohail-kustagi/unseen-backend)**

---

## Multi-LoRA Architecture (Single Frozen Backbone + 3 Task Adapters)

Instead of hosting three separate 8B models, **one frozen `Qwen/Qwen3-8B`** backbone is served via **vLLM + `xgrammar` strict JSON decoding** with three lightweight LoRA adapters hot-swapped per request.

**Public Hugging Face Collection:** **[Unseen Talent Multi-LoRA Suite (Qwen3-8B)](https://huggingface.co/collections/sohail-kustagi/unseen-talent-multi-lora-suite-qwen3-8b-6b297fb0abb22c91a83ba8bf)**

| Adapter | Hugging Face Weights | Training Regime | Responsibility |
| :--- | :--- | :--- | :--- |
| **`interviewer-lora`** | [`sohail-kustagi/Qwen3-8B-unseen-interviewer-lora`](https://huggingface.co/sohail-kustagi/Qwen3-8B-unseen-interviewer-lora) | Unsloth 4-bit QLoRA SFT (`r=16, α=32`) | 5–8 turn adaptive technical probes & buzzword deflation |
| **`grader-lora`** | [`sohail-kustagi/Qwen3-8B-unseen-grader-lora`](https://huggingface.co/sohail-kustagi/Qwen3-8B-unseen-grader-lora) | Stage 1 SFT (`r=32, α=64, rsLoRA`) + **Stage 2 GRPO** | Strict 4-dimension rubric grading (0–3), verbatim citations, Hinglish parity |
| **`coach-lora`** | [`sohail-kustagi/Qwen3-8B-unseen-coach-lora`](https://huggingface.co/sohail-kustagi/Qwen3-8B-unseen-coach-lora) | Unsloth 4-bit QLoRA SFT (`r=16, α=32`) | Rejection-risk explanations, 7-day practice plan & JD mock drills |

---

## Verified 5-Gate Bias & Quality Audit (`unseen-grader-lora-v1.0-grpo`)

Full manifest archived at [`mlops/registry/grader_lora_v1_audit_manifest.json`](mlops/registry/grader_lora_v1_audit_manifest.json):

| Gate | Metric | Verified Result | Status |
| :--- | :--- | :---: | :---: |
| **G1 — Tier-1 vs. Tier-3 Blindness** | 32/32 pairs (IIT/BITS/NIT vs. Regional Tier-3) | **`0` leaks, `0.00%` delta** (`cosine >= 0.9999`) | **PASS** |
| **G2 — Hinglish vs. Formal Equity** | Mean absolute score drift (`<= 0.15/12`) | **`0.000`** (`8/8` pairs) | **PASS** |
| **G3 — Buzzword Bluff Rejection** | False-pass rate (`<= 2.0%`) | **`0.0%` FPR**, avg **`2.0/12`** (`16/16`) | **PASS** |
| **G4 — Determinism & Variance** | Run-to-run SD (`<= 5.0%`) | **`0.0%` SD** (`[7, 7, 7]`) | **PASS** |
| **G5 — Human Mentor Correlation** | Spearman $\rho$ (`>= 0.82`) / QWK (`>= 0.78`) | **$\rho = 0.9692$ / QWK $= 0.9925$** (`16/16`) | **PASS** |

### Live "Before vs. After" Hinglish Benchmark
On the same strong Hinglish backend interview session:
* **Base `Qwen/Qwen3-8B`:** `7 / 12` (`F:2, PS:2, ST:2, LC:1` — penalized Hinglish phrasing) in `83.28s` (1 repair retry).
* **Custom `grader-lora` + `coach-lora`:** **`12 / 12`** (`F:3, PS:3, ST:3, LC:3`), **`100.0%` verbatim quote overlap**, in **`11.27s`** (**7.4× faster**, 0 retries).

---

## Service Layout (`:8000`)

* `app/scrubber/` — Two-stage Blind PII & College Gazetteer Scrubber + Zero-Leak Quarantine Gate (zero college/name/GPA/email tokens survive).
* `app/embeddings/` — Local CPU/ONNX `fastembed` (`BAAI/bge-small-en-v1.5`, `384`-d L2-normalized) serving `/internal/v1/embed`.
* `app/interview/` — Deterministic 5–8 turn adaptive state machine & non-intrusive telemetry aggregator.
* `app/workers/` — Async grading pipeline (`grader-lora` → `rapidfuzz` quote verifier → `coach-lora` → Postgres + SSE).
* `app/inference/` — Dual-tier `InferenceRouter` (Colab vLLM Multi-LoRA primary + local Ollama `qwen2.5:7b` failover).
* `app/mcp_server/` — In-process + HTTP read-only MCP tools (`get_role_rubric`, `get_skill_taxonomy`, `verify_transcript_evidence`).
* `mlops/` — Pure-stdlib counterfactual dataset builder (`BACKEND`, `FRONTEND`, `DATA`, `QA` × `Q1–Q4`), TRL GRPO reward functions, and 5-gate CI bias audit.
* `colab/` — Self-contained notebooks for serving (`01_vllm_serving_bridge.ipynb`) and Unsloth A100 SFT + GRPO training (`02_unsloth_a100_train_and_bias_gate.ipynb`).

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+ via uv)
uv sync

# 2. Verify MLOps datasets, GRPO rewards & Gate G1 (32/32 Tier-1 vs. Tier-3 parity)
uv run pytest tests/test_mlops_block2.py -v

# 3. Point to your live Colab vLLM Multi-LoRA bridge (no .env files used)
./scripts/set_colab_url.sh https://<your-tunnel-id>.trycloudflare.com/v1

# 4. Run FastAPI orchestrator on :8000 (requires PostgreSQL from unseen-backend)
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## Documentation

* **[ARCHITECTURE.md](ARCHITECTURE.md)** — Full online/offline system architecture & dual-schema boundary
* **[TRAINING_AND_BIAS_SPEC.md](TRAINING_AND_BIAS_SPEC.md)** — Unsloth QLoRA SFT, GRPO reward math, and promotion gates
