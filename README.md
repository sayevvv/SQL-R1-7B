# SQL-R1-7B

**Execution-Verified Two-Stage Post-Training (SFT + GRPO) for Complex Analytical Text-to-SQL on `Qwen2.5-Coder-7B-Instruct`.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--Coder--7B--Instruct-6E40C9)](https://huggingface.co/unsloth/Qwen2.5-Coder-7B-Instruct)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA043)](pyproject.toml)
[![Code Style: Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![Tests: Pytest](https://img.shields.io/badge/Tests-34%20Passing-2EA043?logo=pytest&logoColor=white)](tests/)

---

## Executive Summary

Frontier LLM APIs excel at natural-language-to-SQL translation, yet deploying them at high volume introduces **per-token API cost**, **multi-second network latency**, and **schema privacy exposure**. **SQL-R1-7B** demonstrates an end-to-end, reproducible post-training system that specializes an open-weight 7B model (`unsloth/Qwen2.5-Coder-7B-Instruct`) for complex analytical SQLite queries (multi-table joins, aggregations, subqueries, CTEs, window functions, and set operations) using:

1. **Deterministic SQLite Execution Verification (`src/sql_r1/verifier.py`)** — an isolated in-memory SQLite engine with hard 2-second monotonic timeouts (`conn.set_progress_handler`), C-level read-only sandboxing (`conn.set_authorizer`), order-aware multiset result matching (`1e-4` float tolerance + exact bipartite matching), and static schema hallucination detection.
2. **Zero-Leakage Automated Dataset Curation (`src/sql_r1/data_prep.py`)** — filters 100,000 raw examples down to SQLite-verified medium-to-hard queries, deduplicates via SHA-256 over normalized `(sql_context, question)`, and guarantees strictly disjoint splits across SFT, GRPO, and validation.
3. **Stage 1 QLoRA SFT → Stage 2 GRPO (`src/sql_r1/train_sft.py`, `src/sql_r1/train_grpo.py`)** — warms up strict `<reasoning>...</reasoning><sql>...</sql>` structured reasoning with 4,000 verified examples, then optimizes directly for functional execution equivalence on the 2,000 hardest queries via four decomposed GRPO reward signals (`format`, `execution`, `correctness`, and `schema_hallucination_penalty`).
4. **Production Serving, Evaluation & Failure Diagnostics** — unified multi-backend evaluator (`mock`, `openai`, `gemini`, `vllm`, `hf`, `unsloth`) with row-level checkpointing/auto-resume, 6-category automated failure mode taxonomy, 16-bit/4-bit/GGUF `q4_k_m` export + async vLLM load testing, and a Hugging Face Spaces-ready Gradio demo.

> **Benchmark Integrity Policy:** Every number reported below comes strictly from real GPU execution logs. Unrun full-scale A100 (`N=500`), frontier API (`gpt-4o`, `gemini-2.5-pro`), external Spider, and vLLM concurrency benchmarks remain explicitly marked `PENDING_REAL_RUN`.

---

## Architecture & End-to-End Pipeline

```mermaid
flowchart LR
    A["HF Datasets<br/>gretelai/synthetic_text_to_sql (100k)<br/>xlangai/spider (1,034)"] --> B["SQLite-Verified Curation<br/>Complexity Filter + SHA-256 Dedup<br/>24,985 / 36,602 Passed (68.26%)"]
    B --> C1["sft_train.jsonl<br/>(4,000 disjoint)"]
    B --> C2["grpo_train.jsonl<br/>(2,000 hardest disjoint)"]
    B --> C3["val_internal.jsonl (500)<br/>val_spider.jsonl (1,034)"]

    C1 --> D["Stage 1: QLoRA SFT<br/>Unsloth 4-bit · LoRA r=32, alpha=64<br/>Modern TRL SFTConfig + SFTTrainer"]
    D --> E["Stage 2: GRPO<br/>G=4 Rollouts · save_steps=50<br/>4 Modular SQLite Verifier Rewards"]
    C2 --> E
    V["Deterministic SQLite Verifier<br/>2s progress_handler · set_authorizer<br/>Multiset + Float Tol 1e-4 + Hallucination Check"] -.->|"Reward Signals"| E

    E --> F["Export & Serving<br/>Merged BF16 · 4-bit · GGUF q4_k_m<br/>Async vLLM Load Bench (c=1, 8, 16)"]
    E --> G["Multi-Backend Eval & Error Analysis<br/>6-Category Failure Taxonomy + Diffs"]
    C3 --> G
    F --> H["Gradio Studio Demo<br/>3 Realistic SQLite DBs + Side-by-Side"]
```

### Strict XML Output Contract (`src/sql_r1/prompts.py`)

Every prompt enforces a machine-parseable two-block XML contract with zero markdown code fences and pure SQLite syntax rules (`strftime()` instead of `YEAR()`/`DATE_TRUNC()`, no `ILIKE`/`TOP`/`QUALIFY`):

```xml
<reasoning>
Join retailers, sales, and products on their matching keys, filter for South America
and fair-trade items, group by retailer name, and return the top 3 by total revenue.
</reasoning>
<sql>
SELECT r.name, SUM(p.price * s.quantity) AS total_revenue
FROM retailers r
JOIN sales s ON r.id = s.retailer
JOIN products p ON s.product = p.name
WHERE r.country = 'South America' AND p.is_fair_trade = true
GROUP BY r.name
ORDER BY total_revenue DESC
LIMIT 3;
</sql>
```

### Decomposed GRPO Reward Design (`src/sql_r1/verifier.py`)

| Reward Function | Range | Signal Purpose |
| :--- | ---: | :--- |
| `format_reward_func` | `0.0` to `+0.5` | Strict `<reasoning>...</reasoning><sql>...</sql>` compliance (no code fences, single SQL statement, no extraneous text) |
| `execution_reward_func` | `-0.5` to `+0.5` | `+0.5` clean SQLite execution; `0.0` syntax/runtime error; `-0.5` security violation (`ATTACH`/`PRAGMA`/`VACUUM`/write) or 2s timeout |
| `correctness_reward_func` | `0.0` or `+2.0` | Functional execution match vs. gold query (order-sensitive only on top-level `ORDER BY`, unordered multiset with `1e-4` float tolerance otherwise) |
| `schema_hallucination_penalty_func` | `-1.0` to `0.0` | `-0.5` per hallucinated table, `-0.25` per hallucinated column (CTE & alias aware), floored at `-1.0` |
| **Total Possible Reward** | **`-1.5` to `+3.0`** | Smooth, dense optimization signal for group-relative advantage estimation (`G = 4`) |

---

## Real Dataset Curation Audit (`data_prep.py`)

Measured across the complete `gretelai/synthetic_text_to_sql` corpus (100,000 rows) + `xlangai/spider` validation split:

| Pipeline Stage | Count | Notes |
| :--- | ---: | :--- |
| Raw rows scanned (`gretelai/synthetic_text_to_sql`) | `100,000` | Full training corpus |
| Dropped trivial queries (`basic SQL`, `single join`) | `63,398` | Filtered out before execution |
| Medium-to-hard candidates tested in SQLite | `36,602` | `aggregation`, `subqueries`, `window functions`, `multiple_joins`, `set operations` |
| **Passed deterministic SQLite execution** | **`24,985` (`68.26%`)** | `11,617` failed (`runtime: 6,332`, `syntax: 3,070`, `security/DML: 1,319`, `context_error: 896`) |
| Final zero-leakage splits (SHA-256 disjoint) | `4,000` / `2,000` / `500` | `sft_train` / `grpo_train` (hardest) / `val_internal` (stratified & shuffled) |
| External validation (`xlangai/spider`) | `1,034` | `914 / 1,034` verified executable against converted SQLite DDL schemas |

---

## Verified Benchmark Results

### 1. Real End-to-End Colab Pro+ Results (Tesla T4 High-RAM — Stratified `val_internal.jsonl`, N = 100)

Evaluated identically across all three stages (`unsloth/Qwen2.5-Coder-7B-Instruct` 4-bit, `--batch-size 8`, deterministic SQLite verifier, total compute cost across curation + training + 3 evaluations = **5.74 CU**):

| Stage / Model | Backend | N | Exec Acc (%) | Exec Success (%) | Format (%) | Hallucination (%) | Avg Latency (ms) | p95 Latency (ms) | Avg Tokens (In/Out) | Avg Reward (/3.0) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base 7B** (`Qwen2.5-Coder-7B-Instruct`) | `unsloth` | 100 | **63.00%** | 95.00% | 100.00% | 2.00% | 3,684.2 | 6,070.9 | 363 / 143 | 2.2300 |
| **Stage 1 SFT** (1 epoch, 4,000 rows, LoRA `r=32`) | `unsloth` | 100 | **69.00%** (+6.0%) | 97.00% | 100.00% | 2.00% | 2,204.0 (-40%) | 2,842.3 (-53%) | 363 / 91 | 2.3600 |
| **Stage 2 GRPO** (+50 steps SQLite Verifier, `G=4`) | `unsloth` | 100 | **71.00%** (+8.0%) | **98.00%** | **100.00%** | **1.00%** (-50%) | **2,126.1** (-42%) | **2,595.3** (-57%) | 363 / 89 | **2.4075** |

#### Per-Complexity Execution Accuracy (`N = 100` Stratified)

| Complexity Category | Base 7B | Stage 1 SFT | Stage 2 GRPO (50 steps) | Observation |
| :--- | ---: | ---: | ---: | :--- |
| `multiple_joins` | 80.00% | **100.00%** | **100.00%** | Eliminated over-projection & join mismatches |
| `set operations` | 75.00% | **100.00%** | **100.00%** | Fixed invalid `SELECT ... + COUNT(*)` into `UNION ALL` |
| `aggregation` | 64.79% | 74.65% | **77.46%** | Monotonic gains across both SFT and GRPO |
| `subqueries` | 56.25% | 37.50% | 37.50% | SFT over-compressed reasoning (91 tok); target for full 500-step A100 GRPO |
| `window functions` | 25.00% | 25.00% | 25.00% | Requires deeper RL exploration (`500` steps on A100) |

#### Selected Verified Before → After Fixes (From Real `predictions.jsonl`)

- **`gretel_75762` (`set operations` — Syntax Error Fixed):**
  - *Base 7B (FAIL — `near "FROM": syntax error`):* `SELECT COUNT(*) FROM articles WHERE topic = 'media literacy' + COUNT(*) FROM news WHERE topic = 'media literacy'`
  - *GRPO 7B (PASS):* `SELECT COUNT(*) FROM articles WHERE topic = 'media literacy' UNION ALL SELECT COUNT(*) FROM news WHERE topic = 'media literacy';`
- **`gretel_87910` (`aggregation` — SQLite Dialect Rule Fixed):**
  - *Base 7B (FAIL — `ORDER BY clause should come after UNION not before`):* `SELECT country FROM hotels ORDER BY stars DESC LIMIT 1 UNION SELECT country FROM hotels ORDER BY stars ASC LIMIT 1`
  - *GRPO 7B (PASS):* `SELECT country, MIN(stars) AS min_stars, MAX(stars) AS max_stars FROM hotels GROUP BY country;`
- **`gretel_90669` (`aggregation` — GRPO-Specific Fix Over Both Base & SFT):**
  - *Base & SFT (FAIL):* `SELECT category, SUM(num_units) FROM building_categories GROUP BY category;`
  - *GRPO 7B (PASS):* `SELECT category, COUNT(*) FROM building_categories GROUP BY category;`
- **`gretel_62340` (`aggregation` — GRPO Recovery from SFT Over-Join):**
  - *Stage 1 SFT (FAIL — wrong join key projection):* joined `community_policing_centers` and grouped by `center_name` instead of `center_id`.
  - *GRPO 7B (PASS):* `SELECT center_id, incident_type, SUM(incident_count) FROM emergency_incidents GROUP BY center_id, incident_type;`

---

### 2. Full-Scale A100 40GB Benchmark Targets (`val_internal.jsonl`, N = 500 & Frontier Baselines)

Generated via `python -m sql_r1.eval_benchmark --compare-runs` after executing the full 500-step GRPO run in [`notebooks/colab_a100_runner.ipynb`](notebooks/colab_a100_runner.ipynb):

| Run / Model | Backend | N | Exec Acc (%) | Format (%) | Syntax Err (%) | Avg Latency (ms) | p95 Latency (ms) | Avg Tokens (In/Out) | Est. Cost / 10k ($) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `Qwen2.5-Coder-7B-Instruct` | `unsloth` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Stage 1 SFT `sql-r1-7b-sft` | `unsloth` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Stage 2 GRPO `sql-r1-7b-grpo` (BF16 vLLM) | `vllm` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Stage 2 GRPO `sql-r1-7b-grpo` (4-bit / GGUF) | `vllm` / `local` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Frontier Baseline `gpt-4o` | `openai` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Frontier Baseline `gemini-2.5-pro` | `gemini` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |

#### External Generalization (`xlangai/spider` Validation, N = 1,034)

| Run / Model | N | Exec / Schema Pass (%) | Format (%) | Syntax Err (%) | Hallucination Rate (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base `Qwen2.5-Coder-7B-Instruct` | 1,034 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Stage 2 GRPO `sql-r1-7b-grpo` | 1,034 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |

#### vLLM Serving Load Test (A100 40GB — `export_and_serve_bench.py bench`)

| Concurrency | Success | Avg TTFT (ms) | p95 TTFT (ms) | Avg Latency (ms) | p95 Latency (ms) | Throughput (tok/s) | Peak VRAM (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| 8 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| 16 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |

---

## Weights & Biases Telemetry Placeholders

When `WANDB_API_KEY` is configured in `.env` or Colab Secrets, `train_sft.py` and `train_grpo.py` automatically record separate curves for loss, KL divergence, completion length, and all four verifier rewards:

- **Stage 1 SFT Train & Eval Loss Curve:** `PENDING_REAL_RUN` *(export to `docs/assets/wandb_sft_loss.png`)*
- **Stage 2 GRPO Decomposed Verifier Rewards (`format`, `execution`, `correctness`, `schema_hallucination_penalty`):** `PENDING_REAL_RUN` *(export to `docs/assets/wandb_grpo_rewards.png`)*
- **Stage 2 GRPO KL Divergence & Completion Length Trajectory:** `PENDING_REAL_RUN` *(export to `docs/assets/wandb_grpo_kl_len.png`)*

---

## Failure Mode Analysis

Automated classification via `python -m sql_r1.error_analysis --input results/<run_name>/predictions.jsonl`:

| Failure Category | Base 7B (`N=100`) | Stage 1 SFT (`N=100`) | Stage 2 GRPO (`N=100`) | Full A100 (`N=500`) | Mitigation Lever |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `format_error` | 0 | 0 | 0 | `PENDING_REAL_RUN` | Stage 1 SFT XML formatting + `format_reward_func` |
| `syntax_error` | 3 | 1 | **1** | `PENDING_REAL_RUN` | Pure SQLite prompt rules + `execution_reward_func` |
| `timeout` | 0 | 0 | 0 | `PENDING_REAL_RUN` | `-0.5` timeout penalty via `set_progress_handler` |
| `schema_hallucination` | 3 | 2 | **1** | `PENDING_REAL_RUN` | Explicit negative `schema_hallucination_penalty_func` |
| `join_or_filter_mismatch` | 6 | 6 | 6 | `PENDING_REAL_RUN` | Multi-join / subquery GRPO emphasis (`+2.0` execution match) |
| `aggregation_or_ordering_mismatch` | 25 | 22 | **21** | `PENDING_REAL_RUN` | Top-level `ORDER BY` awareness + exact column projection |
| **Total Failures** | **37 (37%)** | **31 (31%)** | **29 (29%)** | `PENDING_REAL_RUN` | — |

---

## Repository Map

```text
SQL-R1-7B/
├── configs/
│   ├── data_config.yaml           # Dataset sources, complexity filters, zero-leakage split budgets
│   ├── sft_config.yaml            # Stage 1 QLoRA SFT hyperparameters & persistent Drive paths
│   ├── grpo_config.yaml           # Stage 2 GRPO A100 40GB hyperparameters (save_steps=50)
│   └── eval_config.yaml           # Multi-backend inference settings & 10k-query pricing table
├── src/sql_r1/
│   ├── prompts.py                 # Strict XML contract, pure SQLite prompt rules, regex parser
│   ├── verifier.py                # Isolated SQLite verifier & 4 modular GRPO reward functions
│   ├── data_prep.py               # Automated curation, SQLite filter, SHA-256 zero-leakage splits
│   ├── eval_benchmark.py          # Batched multi-backend evaluator with checkpoint & auto-resume
│   ├── error_analysis.py          # 6-category failure classifier & Markdown report generator
│   ├── train_sft.py               # Unsloth 4-bit QLoRA + modern TRL SFTConfig/SFTTrainer
│   ├── train_grpo.py              # Unsloth + modern TRL GRPOTrainer + auto-resume from Drive
│   └── export_and_serve_bench.py  # 16-bit/4-bit/GGUF q4_k_m export + async vLLM load benchmark
├── tests/
│   ├── test_prompts.py            # XML contract, markdown fence, multi-statement parser tests
│   ├── test_verifier.py           # 18+ tests: timeout, security, float tol, NULLs, hallucinations
│   ├── test_data_prep.py          # Deduplication, difficulty ranking, strict zero-leakage tests
│   └── test_eval_benchmark.py     # Metrics, cost calculation, auto-resume, 6-category taxonomy
├── notebooks/
│   └── colab_a100_runner.ipynb    # Thin Google Colab Pro A100 orchestrator (9 CLI cells)
├── app/
│   ├── sample_dbs.py              # 3 realistic SQLite DBs: E-Commerce, Manufacturing QA, Finance
│   └── demo.py                    # Gradio studio: side-by-side Base 7B vs GRPO 7B + live SQLite
├── docs/
│   └── ADR.md                     # 4 Architecture Decision Records (model, RL, timeout, quant)
├── requirements-local.txt         # CPU-only local dev dependencies (zero CUDA packages)
├── requirements-colab.txt         # GPU training & vLLM serving dependencies for Colab Pro
├── pyproject.toml                 # Editable package build, pytest & ruff configuration
├── .env.example                   # Environment variable template for Hub, W&B, Frontier APIs
└── .gitignore                     # Excludes .env, .venv, data/, results/, outputs/, weights
```

---

## Quickstart & Reproduction

### 1. Local CPU Setup (Development, Testing, Dry-Run & Gradio Demo)

No CUDA libraries (`unsloth`, `vllm`, `bitsandbytes`) are installed locally:

```bash
git clone https://github.com/sayevvv/SQL-R1-7B.git
cd SQL-R1-7B

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-local.txt
uv pip install --no-deps -e .

cp .env.example .env

# Lint & full unit test suite (34 deterministic CPU tests)
ruff check src tests app
pytest -v

# Fast streaming dataset dry-run (first 150 rows)
python -m sql_r1.data_prep --dry-run

# Local mock smoke benchmark + automated failure mode analysis
python -m sql_r1.eval_benchmark --backend mock --input data/processed/val_internal.jsonl --run-name smoke_test
python -m sql_r1.error_analysis --input results/smoke_test/predictions.jsonl

# Launch interactive Gradio Studio (http://localhost:7860)
python app/demo.py
```

### 2. Frontier API Baselines (Local CPU or Colab)

Populate `OPENAI_API_KEY` and/or `GEMINI_API_KEY` in `.env`, then evaluate against `data/processed/val_internal.jsonl` (row-level checkpointing automatically resumes on rate limits):

```bash
python -m sql_r1.eval_benchmark --backend openai --model gpt-4o --run-name frontier_gpt4o
python -m sql_r1.eval_benchmark --backend gemini --model gemini-2.5-pro --run-name frontier_gemini25pro
python -m sql_r1.eval_benchmark --compare-runs
```

### 3. Full GPU Training & Serving on Google Colab Pro (A100 40GB)

1. Open [`notebooks/colab_a100_runner.ipynb`](notebooks/colab_a100_runner.ipynb) in Google Colab and choose **Runtime → Change runtime type → A100 GPU**.
2. Add Colab Secrets (`🔑`): `HF_TOKEN`, `HF_REPO_PREFIX`, `WANDB_API_KEY`, and optionally `OPENAI_API_KEY` / `GEMINI_API_KEY`.
3. Execute Cells 1–9 sequentially:
   - Checkpoints persist to `/content/drive/MyDrive/sql-r1-7b/` and automatically resume if a Colab session disconnects.
   - Cell 8 merges GRPO weights into `merged_16bit`, exports `merged_4bit` + GGUF `q4_k_m`, launches a live vLLM server, and benchmarks TTFT / p95 / throughput / peak VRAM at concurrencies `1`, `8`, and `16`.

---

## Architecture Decisions & Licensing

- **Design Rationale:** See [`docs/ADR.md`](docs/ADR.md) for detailed trade-off analyses covering:
  - **ADR-001:** Base model selection (`Qwen2.5-Coder-7B-Instruct` vs. Llama-3.1-8B / DeepSeek-R1-Distill / 14B)
  - **ADR-002:** Two-stage SFT + GRPO with deterministic SQLite verifier vs. SFT-only, DPO, and PPO
  - **ADR-003:** In-process `set_progress_handler` + `set_authorizer` vs. subprocess isolation inside GRPO loops
  - **ADR-004:** Precision trade-offs across BF16, 4-bit serving, and GGUF `q4_k_m`
- **Licensing & Hugging Face Publishing Compliance:**
  - Repository code: **MIT / Apache-2.0 compatible**
  - Base model (`unsloth/Qwen2.5-Coder-7B-Instruct` / `Qwen/Qwen2.5-Coder-7B-Instruct`): **Apache-2.0**
  - Primary training & internal validation corpus (`gretelai/synthetic_text_to_sql`): **Apache-2.0**
  - External evaluation benchmark (`xlangai/spider`): **CC-BY-SA-4.0** *(used strictly for external evaluation; exclude Spider rows if publishing a standalone Apache-2.0 training dataset on Hugging Face Hub)*
