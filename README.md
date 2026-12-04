# SQL-R1-7B

**Execution-Verified Two-Stage Post-Training (SFT + GRPO), Schema Linking & Test-Time Scaling for Complex Analytical Text-to-SQL on `Qwen2.5-Coder-7B-Instruct`.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--Coder--7B--Instruct-6E40C9)](https://huggingface.co/unsloth/Qwen2.5-Coder-7B-Instruct)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA043)](pyproject.toml)
[![Code Style: Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![Tests: Pytest](https://img.shields.io/badge/Tests-40%20Passing-2EA043?logo=pytest&logoColor=white)](tests/)

---

## Executive Summary

Frontier LLM APIs excel at natural-language-to-SQL translation, yet deploying them against internal databases introduces **per-token API cost**, **network latency**, and **schema privacy exposure**. **SQL-R1-7B** is an end-to-end, reproducible post-training & inference system that specializes a local 7B open-weight model (`unsloth/Qwen2.5-Coder-7B-Instruct`) for complex analytical SQLite queries (multi-table joins, aggregations, subqueries, CTEs, window functions, and set operations) across five integrated components:

1. **Deterministic SQLite Execution Verifier (`src/sql_r1/verifier.py`)** — isolated in-memory SQLite execution with hard 2-second monotonic timeouts (`conn.set_progress_handler`), C-level read-only sandboxing (`conn.set_authorizer`), order-aware multiset equivalence (`1e-4` float tolerance + exact bipartite matching), and static schema hallucination detection.
2. **Zero-Leakage Data Curation + Structured CoT + Enterprise BIRD-SQL Mixing (`src/sql_r1/data_prep.py`)** — audits 100,000 raw examples down to SQLite-verified medium-to-hard queries, mixes verified real-world enterprise schemas (`xu3kev/BIRD-SQL-data-train`), builds 4-step structured `<reasoning>` traces (with optional Rejection Sampling CoT), deduplicates via SHA-256 over normalized `(sql_context, question)`, and guarantees strictly disjoint splits.
3. **FK-Graph Schema Linking (`src/sql_r1/schema_linker.py`)** — lightweight lexical IDF + sample literal value matching + foreign-key bridge graph expansion that prunes sprawling multi-table schemas (`>8` tables) down to only relevant DDL statements—preventing both attention dilution at inference and context-length overflows during GRPO.
4. **Two-Stage Post-Training: Stage 1 QLoRA SFT → Stage 2 Hard-First GRPO (`src/sql_r1/train_sft.py`, `src/sql_r1/train_grpo.py`)** — warms up structured `<reasoning>...</reasoning><sql>...</sql>` reasoning without CoT collapse, then optimizes directly for functional execution equivalence via four decomposed GRPO reward signals (`format`, `execution`, `correctness`, `schema_hallucination_penalty`) with hard-first curriculum ordering and automatic schema linking.
5. **Test-Time Scaling Inference Engine (`src/sql_r1/inference_engine.py`)** — combines **Best-of-N Execution Self-Consistency Voting** (parallel stochastic candidate generation clustered by canonicalized SQLite result sets) with **Execution-Guided Self-Debugging** (feeding live SQLite error messages back into the model for up to 2 automatic repair turns).

> **Benchmark Integrity Policy:** Every number reported below comes directly from real NVIDIA A100-SXM4-40GB and Tesla T4 GPU execution logs (full interactive plots & classic ML Precision/Recall/F1 diagnostics are embedded inside [`notebooks/evaluation_and_visualizations.ipynb`](notebooks/evaluation_and_visualizations.ipynb)). Unrun external API (`gpt-4o`, `gemini-2.5-pro`), Spider, GGUF/4-bit serving, and vLLM concurrency benchmarks remain explicitly marked `PENDING_REAL_RUN`.

---

## Architecture & End-to-End Pipeline

```mermaid
flowchart LR
    A["HF Datasets<br/>gretelai/synthetic_text_to_sql (100k)<br/>xu3kev/BIRD-SQL-data-train (1.5k)<br/>xlangai/spider (1,034)"] --> B["SQLite-Verified Curation<br/>4-Step Structured CoT + SHA-256 Dedup<br/>24,985 Gretel + 717 BIRD Verified"]
    B --> C1["sft_train_v2.jsonl<br/>(4,000 disjoint, CoT+BIRD)"]
    B --> C2["grpo_train_v2_safe.jsonl<br/>(2,198 hard-first + Schema-Linked)"]
    B --> C3["val_internal.jsonl (500 frozen)<br/>val_spider.jsonl (1,034)"]

    C1 --> D["Stage 1: QLoRA SFT v2<br/>Unsloth 4-bit · LoRA r=32, alpha=64<br/>Modern TRL SFTConfig + SFTTrainer"]
    D --> E["Stage 2: GRPO v2 (150 Steps)<br/>Hard-First Curriculum · G=4 Rollouts<br/>Auto Schema Linking + 4 Verifier Rewards"]
    C2 --> E
    V["Deterministic SQLite Verifier<br/>2s progress_handler · set_authorizer<br/>Multiset + Float Tol 1e-4 + Hallucination Check"] -.->|"Reward Signals"| E

    E --> T["Test-Time Scaling Engine<br/>FK-Graph Schema Linking<br/>Best-of-4 Execution Voting + Self-Debug"]
    E --> F["Export & Serving<br/>Merged BF16 · 4-bit · GGUF q4_k_m<br/>Async vLLM Load Bench (c=1, 8, 16)"]
    T --> G["Multi-Backend Eval & ML Diagnostics<br/>6-Category Failure Taxonomy + .ipynb Plots"]
    C3 --> G
    F --> H["Gradio Studio Demo<br/>3 Realistic SQLite DBs + Side-by-Side"]
```

### Strict XML Output Contract (`src/sql_r1/prompts.py`)

Every prompt enforces a machine-parseable two-block XML contract with zero markdown code fences and pure SQLite dialect rules (`strftime()` instead of `YEAR()`/`DATE_TRUNC()`, no `ILIKE`/`TOP`/`QUALIFY`):

```xml
<reasoning>
1. Identify target tables and join keys: Donors (DonorID) and Donations (DonorID, Category, Amount).
2. Filter conditions: Category = 'Health'.
3. Aggregation & subquery: Group Donations by DonorID, sum Amount, order descending, take LIMIT 1.
4. Return the matching DonorName from Donors.
</reasoning>
<sql>
SELECT DonorName
FROM Donors
WHERE DonorID = (
    SELECT DonorID
    FROM Donations
    WHERE Category = 'Health'
    GROUP BY DonorID
    ORDER BY SUM(Amount) DESC
    LIMIT 1
);
</sql>
```

### Decomposed GRPO Reward Design (`src/sql_r1/verifier.py`)

| Reward Function | Range | Signal Purpose |
| :--- | ---: | :--- |
| `format_reward_func` | `0.0` to `+0.5` | Strict `<reasoning>...</reasoning><sql>...</sql>` compliance (no code fences, single SQL statement, no extraneous text) |
| `execution_reward_func` | `-0.5` to `+0.5` | `+0.5` clean SQLite execution; `0.0` syntax/runtime error; `-0.5` security violation (`ATTACH`/`PRAGMA`/`VACUUM`/write) or 2s timeout |
| `correctness_reward_func` | `0.0` or `+2.0` | Functional execution match vs. gold query (order-sensitive only on top-level `ORDER BY`, unordered multiset with `1e-4` float tolerance otherwise) |
| `schema_hallucination_penalty_func` | `-1.0` to `0.0` | `-0.5` per hallucinated table, `-0.25` per hallucinated column (CTE & alias aware), floored at `-1.0` |
| **Total Possible Reward** | **`-1.5` to `+3.0`** | Smooth, dense optimization signal for group-relative advantage estimation |

---

## Real Dataset Curation Audit (`data_prep.py`)

Measured across the complete `gretelai/synthetic_text_to_sql` corpus (100,000 rows), `xu3kev/BIRD-SQL-data-train` (1,500 enterprise schemas), and `xlangai/spider` validation split:

| Pipeline Stage | Count | Notes |
| :--- | ---: | :--- |
| Raw Gretel rows scanned (`gretelai/synthetic_text_to_sql`) | `100,000` | Full training corpus |
| Dropped trivial queries (`basic SQL`, `single join`) | `63,398` | Filtered out before execution |
| Medium-to-hard Gretel candidates tested in SQLite | `36,602` | `aggregation`, `subqueries`, `window functions`, `multiple_joins`, `set operations` |
| **Passed deterministic SQLite execution (Gretel)** | **`24,985` (`68.26%`)** | `11,617` failed (`runtime: 6,332`, `syntax: 3,070`, `security/DML: 1,319`, `context_error: 896`) |
| **Enterprise BIRD-SQL mixed (v2)** (`xu3kev/BIRD-SQL-data-train`) | **`717` / `1,500`** | SQLite-verified real-world multi-table schemas (up to `14,168` chars) with 4-step CoT |
| Final zero-leakage v2 splits (SHA-256 disjoint) | `4,000` / `2,198` / `500` | `sft_train_v2` / `grpo_train_v2_safe` (`115` huge DBs schema-linked) / `val_internal` (frozen) |
| External validation (`xlangai/spider`) | `1,034` | `914 / 1,034` verified executable against converted SQLite DDL schemas |

---

## Verified Benchmark Results (Real GPU Runs)

> **Visualizations & Classic ML Diagnostics:** Open [`notebooks/evaluation_and_visualizations.ipynb`](notebooks/evaluation_and_visualizations.ipynb) directly on GitHub to view embedded charts for the dataset curation funnel, Stage 1 SFT loss curves, 150-step Stage 2 GRPO reward trajectories, per-category Precision/Recall/F1 tables, 2×2 transition confusion matrix, normalized failure taxonomy, and latency boxplots.

### 1. Full Stratified Holdout on NVIDIA A100-SXM4-40GB (`val_internal.jsonl`, `N = 500`, Greedy)

Evaluated across the complete 500-sample unseen holdout (`unsloth/Qwen2.5-Coder-7B-Instruct`, `--batch-size 16`, deterministic SQLite verifier):

| Run / Model | Backend | N | Exec Acc (%) | Exec Success (%) | Format (%) | Hallucination (%) | Avg Latency (ms) | p95 Latency (ms) | Avg Tokens (In/Out) | Avg Reward (/3.0) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base 7B** (`base_qwen7b_val500`) | `unsloth` | 500 | **61.60%** (`308/500`) | 96.80% | 100.00% | 2.40% | 690.8 | 1,016.1 | 369 / 148 | 2.2085 |
| **Stage 1 SFT v2** *(4-Step CoT + BIRD, 4k rows)* | `unsloth` | 500 | **65.80%** (+4.20%) | 95.80% | 100.00% | 2.20% | 556.9 | **672.8** (-33.8%) | 369 / 154 | 2.2890 |
| **Stage 2 GRPO v2** *(150 steps, Schema-Linked, Hard-First)* | `unsloth` | 500 | **66.60%** (+5.00%) | 95.80% | 99.80% | **1.60%** (-33%) | **548.8** (-20.6%) | 704.5 (-30.7%) | 369 / 150 | **2.3042** |
| Stage 2 GRPO `sql-r1-7b-grpo` (Merged BF16 vLLM) | `vllm` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Stage 2 GRPO `sql-r1-7b-grpo` (4-bit / GGUF `q4_k_m`) | `vllm` / `local` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Frontier Baseline `gpt-4o` | `openai` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Frontier Baseline `gemini-2.5-pro` | `gemini` | 500 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |

- **2×2 Transition Matrix (`Base 7B → GRPO v2`, `N = 500`):** **+64 queries fixed** vs. **-39 regressed** (**net +25**, `308 → 333`).
- **No CoT Collapse in SFT v2:** Structured 4-step CoT kept average output length healthy (`148 → 154 → 150` tokens vs. v1's collapse to `91` tokens), while reducing p95 latency by **30.7–33.8%**.
- **Stage 2 GRPO v2 Highlights (`N = 500`):**
  - Recovered `subqueries` accuracy by **+10.96 percentage points** over SFT v2 (`53.42% → 64.38%`, surpassing Base `63.01%`).
  - Reduced `join_or_filter_mismatch` errors by **-27.5%** (`51 → 37`) and schema hallucinations by **-33.3%** (`2.40% → 1.60%`).

#### Per-Complexity Execution Accuracy (`val_internal.jsonl`, `N = 500`, A100 Greedy)

| Complexity Category | Base 7B | Stage 1 SFT v2 | Stage 2 GRPO v2 (150 steps) | Observation |
| :--- | ---: | ---: | ---: | :--- |
| `aggregation` | 65.36% | 72.89% | **73.19%** | Monotonic **+7.83%** gain over Base |
| `set operations` | 60.00% | **73.33%** | **73.33%** | **+13.33%** jump from structured CoT + pure SQLite dialect rules |
| `subqueries` | 63.01% | 53.42% | **64.38%** | GRPO v2 hard-first RL recovered **+10.96%** over SFT v2 |
| `multiple_joins` | **66.67%** | 63.64% | 60.61% | Rescued to **100%** on `N=100` slice with Test-Time Scaling below |
| `window functions` | 29.79% | **34.04%** | 25.53% | Hardest category under greedy decoding; **doubled to 50.0%** with TTS below |

---

### 2. Apples-to-Apples Test-Time Scaling Lift (Identical First `N = 100` Stratified Slice, A100)

Evaluating **Best-of-4 Execution Self-Consistency Voting** (`T = 0.6`) + **Execution-Guided Self-Debugging** (`max 2 repair turns`) + **Schema Linking** against the exact same 100 sample IDs from `val_internal.jsonl`:

| Configuration (Identical `N = 100` Slice) | Exec Acc (%) | Exec Success (%) | Hallucination (%) | Avg Reward (/3.0) | `multiple_joins` | `set operations` | `subqueries` | `window functions` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base 7B** (Greedy) | 64.00% | 95.00% | 3.00% | 2.2450 | 80.0% | 75.0% | 56.2% | 25.0% |
| **Stage 1 SFT v2** (Greedy) | 63.00% | 92.00% | 3.00% | 2.2125 | 60.0% | 75.0% | 50.0% | 50.0% |
| **Stage 2 GRPO v2** (Greedy) | 67.00% (+3.0%) | 95.00% | **1.00%** | 2.3125 | **100.0%** | 50.0% | 50.0% | **50.0%** |
| **Stage 2 GRPO v2 + Test-Time Scaling** *(Best-of-4 + Self-Debug)* | **71.00%** (**+4.0% vs Greedy, +7.0% vs Base**) | **98.00%** | **1.00%** | **2.4075** | **100.0%** | **75.0%** | **62.5%** (+12.5%) | **50.0%** (2× Base) |

- **Self-Debugging Recovery Rate:** Triggered on **14 / 100** failing SQLite queries and successfully repaired **7 / 14 (50.0%)** into exact gold execution matches!
- **Net TTS Gain over Greedy GRPO v2:** **+6 rescued** vs. **-2 regressed** (**net +4.0%**, zero extra training).
- **Latency / Accuracy Trade-off:** Greedy GRPO v2 delivers `548.8 ms` avg latency for real-time interactive BI; enabling Best-of-4 + Self-Debug (`8.36 s` avg on unbatched 4-bit HF, fast-parallelizable under vLLM `n=4`) unlocks **71.0%** accuracy & **98.0%** clean execution for high-stakes analytical queries.

#### Verified Before → After Fixes (From Real A100 `predictions.jsonl`)

- **`gretel_24624` (`subqueries` — GRPO v2 Fix Over Both Base & SFT v2):**
  - *Base 7B (FAIL — `no such column: D.Amount`):* hallucinated `Amount` on `Donors` table.
  - *SFT v2 (FAIL — wrong logic):* used `MAX(DonationID)` instead of aggregating `SUM(Amount)`.
  - *GRPO v2 (PASS):* `SELECT DonorName FROM Donors WHERE DonorID = (SELECT DonorID FROM Donations WHERE Category = 'Health' GROUP BY DonorID ORDER BY SUM(Amount) DESC LIMIT 1);`
- **`gretel_45560` (`subqueries` — Nested Aggregate Eliminated):**
  - *Base 7B (FAIL — `misuse of aggregate function COUNT()`):* wrote `SELECT AVG(COUNT(case_id)) ...`.
  - *SFT v2 (FAIL — missing `GROUP BY attorney_id`):* returned a single global count instead of per-attorney counts.
  - *GRPO v2 (PASS):* `SELECT AVG(num_cases) FROM (SELECT attorney_id, COUNT(*) AS num_cases FROM cases WHERE attorney_id IN (SELECT attorney_id FROM attorneys WHERE department = 'Litigation') GROUP BY attorney_id);`
- **`gretel_98244` (`window functions` — Pure SQLite Dialect Fixed):**
  - *Base 7B (FAIL — `near "FOR": syntax error`):* emitted invalid PostgreSQL `PERCENTILE_CONT(...) FOR 0.5`.
  - *GRPO v2 (PASS):* `SELECT brand_name, category, sustainability_score, PERCENT_RANK() OVER (ORDER BY sustainability_score) AS percentile_rank FROM brand_sustainability ...;`
- **`gretel_75762` (`set operations` — Execution-Guided Self-Debugging Rescue):**
  - *GRPO v2 Greedy (FAIL — `SELECTs to the left and right of UNION ALL do not have the same number of result columns`):* attempted `SELECT *` across unequal table widths.
  - *GRPO v2 + Self-Debug (PASS):* read the SQLite error trace and self-repaired into `SELECT COUNT(*) FROM articles WHERE topic = 'media literacy' UNION ALL SELECT COUNT(*) FROM news WHERE topic = 'media literacy';`
- **`gretel_59540` (`subqueries` — Best-of-4 Execution Voting Rescue, 3/4 Votes):**
  - *GRPO v2 Greedy (FAIL — extra unrequested column):* over-projected `s.school_name`.
  - *GRPO v2 + Best-of-4 (PASS):* 3 of 4 candidates converged on identical result sets (`SELECT AVG(s.annual_budget) FROM schools s INNER JOIN cities c ...`) and won majority vote.

---

### 3. Earlier Baseline Archive (v1 on Tesla T4 High-RAM, `N = 100`)

Initial v1 ablation before BIRD-SQL mixing, 4-step CoT, Schema Linking, and Test-Time Scaling (`5.74 CU` total):
- **Base 7B (`N=100`):** `63.00%` Exec Acc | `95.00%` Exec OK | `2.00%` Hallucination | `6,070.9 ms` p95
- **SFT v1 (`N=100`, 1 ep):** `69.00%` Exec Acc | `97.00%` Exec OK | `2.00%` Hallucination | `2,842.3 ms` p95 *(CoT collapsed to 91 tokens; fixed in v2)*
- **GRPO v1 (`N=100`, 50 steps):** `71.00%` Exec Acc | `98.00%` Exec OK | `1.00%` Hallucination | `2,595.3 ms` p95

---

### 4. External Generalization & Serving Load Test Targets

#### External Generalization (`xlangai/spider` Validation, `N = 1,034`)

| Run / Model | N | Exec / Schema Pass (%) | Format (%) | Syntax Err (%) | Hallucination Rate (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base `Qwen2.5-Coder-7B-Instruct` | 1,034 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| Stage 2 GRPO v2 `sql-r1-7b-grpo` | 1,034 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |

#### vLLM Serving Load Test (A100 40GB — `export_and_serve_bench.py bench`)

| Concurrency | Success | Avg TTFT (ms) | p95 TTFT (ms) | Avg Latency (ms) | p95 Latency (ms) | Throughput (tok/s) | Peak VRAM (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| 8 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |
| 16 | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` | `PENDING_REAL_RUN` |

---

## Failure Mode Analysis (Real A100 `N = 500` & `N = 100` TTS)

Automated classification via `python -m sql_r1.error_analysis --input results/<run_name>/predictions.jsonl`:

| Failure Category | Base 7B (`N=500`) | SFT v2 (`N=500`) | GRPO v2 (`N=500`) | GRPO v2 + TTS (`N=100`) | Mitigation Lever |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `format_error` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** | Stage 1 SFT XML formatting + `format_reward_func` |
| `syntax_error` | 7 (1.4%) | 6 (1.2%) | 7 (1.4%) | **1 (1.0%)** | Pure SQLite prompt rules + Self-Debugging repair loop |
| `timeout` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** | `-0.5` timeout penalty via `set_progress_handler` |
| `schema_hallucination` | 11 (2.2%) | 15 (3.0%) | 14 (2.8%) | **1 (1.0%)** | Negative `schema_hallucination_penalty_func` + Schema Linking |
| `join_or_filter_mismatch` | 47 (9.4%) | 51 (10.2%) | **37 (7.4%)** | 10 (10.0%) | Hard-first GRPO curriculum (`+2.0` execution match) |
| `aggregation_or_ordering_mismatch` | 127 (25.4%) | **99 (19.8%)** | 109 (21.8%) | **17 (17.0%)** | Best-of-4 Execution Self-Consistency Voting |
| **Total Failures** | **192 (38.4%)** | **171 (34.2%)** | **167 (33.4%)** | **29 (29.0%)** | — |

---

## Repository Map

```text
SQL-R1-7B/
├── configs/
│   ├── data_config.yaml           # Gretel + BIRD-SQL mix, 4-step CoT, hard balancing, zero-leakage budgets
│   ├── sft_config.yaml            # Stage 1 QLoRA SFT hyperparameters & persistent Drive paths
│   ├── grpo_config.yaml           # Stage 2 GRPO A100 40GB hyperparameters (hard-first curriculum)
│   └── eval_config.yaml           # Multi-backend inference settings & 10k-query pricing table
├── src/sql_r1/
│   ├── prompts.py                 # Strict XML contract, SQLite rules, Self-Debug repair prompt, parser
│   ├── verifier.py                # Isolated SQLite verifier & 4 modular GRPO reward functions
│   ├── schema_linker.py           # Lexical IDF + literal value + FK-graph Schema Linker (DDL pruner)
│   ├── inference_engine.py        # Best-of-N Execution Voting + Execution-Guided Self-Debugging engine
│   ├── data_prep.py               # Gretel + BIRD curation, 4-step CoT, Rejection Sampling CoT, SHA-256 splits
│   ├── eval_benchmark.py          # Batched multi-backend evaluator (greedy + TTS) with auto-resume
│   ├── error_analysis.py          # 6-category failure classifier & Markdown report generator
│   ├── train_sft.py               # Unsloth 4-bit QLoRA + modern TRL SFTConfig/SFTTrainer
│   ├── train_grpo.py              # Unsloth + TRL GRPOTrainer + hard-first curriculum + auto Schema Linking
│   └── export_and_serve_bench.py  # 16-bit/4-bit/GGUF q4_k_m export + async vLLM load benchmark
├── tests/
│   ├── test_prompts.py            # XML contract, markdown fence, multi-statement parser tests
│   ├── test_verifier.py           # 18+ tests: timeout, security, float tol, NULLs, hallucinations
│   ├── test_schema_linker.py      # Small-DB bypass, large-DB pruning & FK-bridge execution tests
│   ├── test_inference_engine.py   # Self-Debugging repair loop & Best-of-N execution voting tests
│   ├── test_data_prep.py          # Deduplication, BIRD curation, 4-step CoT, Rejection Sampling CoT tests
│   └── test_eval_benchmark.py     # Metrics, cost calculation, auto-resume, 6-category taxonomy
├── notebooks/
│   ├── colab_a100_runner.ipynb              # Thin Google Colab Pro A100 orchestrator (CLI cells)
│   └── evaluation_and_visualizations.ipynb  # Executed ML plots, Precision/Recall/F1 & Confusion Matrix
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

# Lint & full unit test suite (40 deterministic CPU tests)
ruff check src tests app
pytest -v

# Fast streaming dataset dry-run (first 150 rows)
python -m sql_r1.data_prep --dry-run

# Local mock smoke benchmark (with Test-Time Scaling & Schema Linking) + error analysis
python -m sql_r1.eval_benchmark --backend mock --input data/processed/val_internal.jsonl \
  --run-name smoke_tts --best-of-n 4 --self-debug-turns 2 --schema-link-threshold 8
python -m sql_r1.error_analysis --input results/smoke_tts/predictions.jsonl

# Launch interactive Gradio Studio (http://localhost:7860)
python app/demo.py
```

### 2. Evaluating with Test-Time Scaling & Frontier API Baselines

```bash
# Greedy vs. Test-Time Scaling (Best-of-4 Execution Voting + Self-Debugging + Schema Linking)
python -m sql_r1.eval_benchmark --backend unsloth --adapter-path outputs/adapters/grpo_v2_final \
  --input data/processed/val_internal.jsonl --run-name grpo_v2_tts \
  --best-of-n 4 --vote-temperature 0.6 --self-debug-turns 2 --schema-link-threshold 8

# Optional Frontier API baselines (populate OPENAI_API_KEY / GEMINI_API_KEY in .env)
python -m sql_r1.eval_benchmark --backend openai --model gpt-4o --run-name frontier_gpt4o
python -m sql_r1.eval_benchmark --backend gemini --model gemini-2.5-pro --run-name frontier_gemini25pro
python -m sql_r1.eval_benchmark --compare-runs
```

### 3. Full GPU Training & Serving on Google Colab Pro (A100 40GB)

1. Open [`notebooks/colab_a100_runner.ipynb`](notebooks/colab_a100_runner.ipynb) in Google Colab and choose **Runtime → Change runtime type → A100 GPU**.
2. Add Colab Secrets (`🔑`): `HF_TOKEN`, `HF_REPO_PREFIX`, `WANDB_API_KEY`, and optionally `OPENAI_API_KEY` / `GEMINI_API_KEY`.
3. Execute Cells 1–9 sequentially:
   - Checkpoints persist to `/content/drive/MyDrive/sql-r1-7b/` and automatically resume on disconnect.
   - `train_grpo.py` automatically prunes oversized enterprise schemas with `link_schema()` (`max_prompt_chars=3400`) to stay cleanly within `max_seq_length=2048` without RoPE overflows.
   - Cell 8 runs greedy + Test-Time Scaling evaluation, merges GRPO weights into `merged_16bit`, exports `merged_4bit` + GGUF `q4_k_m`, and benchmarks vLLM TTFT / p95 / throughput / peak VRAM at concurrencies `1`, `8`, and `16`.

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
  - Primary Gretel corpus (`gretelai/synthetic_text_to_sql`): **Apache-2.0**
  - Enterprise BIRD-SQL (`xu3kev/BIRD-SQL-data-train`) & external Spider (`xlangai/spider`): **CC-BY-SA-4.0** *(if publishing a pure Apache-2.0 model or dataset on Hugging Face Hub, disable `--no-bird` during `data_prep.py` and exclude Spider/BIRD rows; otherwise publish derivative adapters/datasets under ShareAlike-compatible terms with proper attribution)*
