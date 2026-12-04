# Architecture Decision Records (ADR) — SQL-R1-7B

This document records the core engineering decisions behind `sql-r1-7b`, including concrete alternatives considered, architectural trade-offs, and empirical hypotheses to be validated during the Google Colab Pro A100 run.

---

## ADR-001: Selecting `unsloth/Qwen2.5-Coder-7B-Instruct` as the Base Model

- **Status:** Accepted
- **Context:** We need an open-weight 7B-class foundation model that fits comfortably inside a single 40GB A100 GPU for both QLoRA SFT and 4-generation GRPO rollouts, while offering strong zero-shot SQL syntax grounding and low inference latency in production serving (vLLM / GGUF).
- **Alternatives Considered:**
  1. `meta-llama/Llama-3.1-8B-Instruct` — strong general instruction following, but weaker dense code/SQL pre-training distribution and higher token fragmentation on SQL keywords and snake_case identifiers.
  2. `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` — strong math/reasoning traces, but emits long, verbose `<think>` trajectories (often 1,500+ tokens) that bloat TTFT/p95 latency and degrade cost-per-10k-queries on structured Text-to-SQL workloads.
  3. `Qwen/Qwen2.5-Coder-14B-Instruct` — higher base capability, but doubles KV-cache and rollout memory pressure during GRPO on a 40GB A100, reducing `num_generations` or forcing smaller context limits.
- **Decision:** Adopt `unsloth/Qwen2.5-Coder-7B-Instruct`.
- **Rationale & Trade-offs:**
  - Pre-trained heavily on structured code, relational DDL, and SQL dialects, yielding a high starting execution pass rate prior to RL.
  - At 7B parameters in 4-bit QLoRA (~5.5 GB base weights), it leaves >30 GB of VRAM headroom on an A100 40GB for Unsloth gradient checkpointing, colocated vLLM rollouts (`num_generations=4`), and 2,048-token sequences.
  - **Trade-off:** Smaller parameter capacity than 14B–32B models means multi-hop semantic disambiguation must be earned through targeted Stage 2 RL rather than raw pre-training scale.

---

## ADR-002: Two-Stage SFT + GRPO with Deterministic SQLite Verifier vs. SFT-Only or DPO

- **Status:** Accepted
- **Context:** Text-to-SQL has an exact, machine-verifiable ground truth: two syntactically distinct SQL queries (e.g., CTE vs. correlated subquery, `INNER JOIN` order variations, column aliases) are functionally equivalent if and only if their execution results match on the target database.
- **Alternatives Considered:**
  1. **SFT-Only:** Cross-entropy next-token loss penalizes valid alternative SQL formulations that differ lexically from the reference string, and offers zero explicit penalty when a single wrong character causes a syntax error or hallucinated column.
  2. **DPO (Direct Preference Optimization):** Requires pre-collecting static chosen/rejected pairs offline. Once the policy improves, offline preference pairs go stale (off-policy distribution shift) and cannot catch subtle execution edge cases discovered dynamically by the current policy.
  3. **PPO with Learned Reward Model:** Requires maintaining a separate critic network and reward model in VRAM (impractical on a single 40GB GPU) and introduces reward hacking risks against an imperfect learned RM.
- **Decision:** Run a short, clean **Stage 1 SFT** warm-start (4,000 verified examples) to lock in the strict `<reasoning>...</reasoning><sql>...</sql>` XML output contract, followed by **Stage 2 GRPO** on a strictly disjoint pool of the 2,000 hardest verified queries using a **deterministic SQLite Execution Verifier** with four decomposed reward signals (`format`, `execution`, `correctness`, `schema_hallucination_penalty`).
- **Rationale & Trade-offs:**
  - GRPO eliminates the critic network by normalizing advantages across `G = 4` sampled completions per prompt, cutting RL VRAM requirements roughly in half compared to PPO.
  - Because the verifier executes real SQLite in memory, the policy is rewarded strictly for **functional execution equivalence** (including order-insensitive multiset matching when `ORDER BY` is absent and `1e-4` float tolerance), not superficial string overlap.
  - **Trade-off:** GRPO requires online rollout generation, which is substantially slower per step than SFT; we mitigate this via colocated vLLM rollouts (`use_vllm=True`) and hard `save_steps=50` checkpointing to persistent Google Drive.

---

## ADR-003: In-Process `sqlite3.Connection.set_progress_handler` + `time.monotonic()` for GRPO Timeout Isolation

- **Status:** Accepted
- **Context:** During GRPO training, the model samples `batch_size * grad_accum * num_generations` candidate SQL queries per optimizer step. Exploratory completions can emit pathological SQL (infinite `WITH RECURSIVE` loops, Cartesian cross-joins across multiple tables, or hostile `ATTACH`/`PRAGMA` directives).
- **Alternatives Considered:**
  1. **`multiprocessing.Process` / `subprocess` per query:** Guarantees OS-level kill via `SIGKILL`, but incurs 30–120 ms of process spawn/IPC serialization overhead per candidate query (hundreds of seconds wasted per epoch) and risks deadlocks with CUDA/vLLM forked contexts on Linux.
  2. **`signal.SIGALRM`:** Only works in the main thread, is non-portable, and interacts badly with multi-threaded PyTorch / vLLM runtimes.
  3. **No timeout / static heuristics:** Unacceptable — a single infinite recursive CTE stalls an entire paid A100 Colab Pro session indefinitely.
- **Decision:** Execute each query in a fresh in-memory `sqlite3.connect(":memory:")` database protected by:
  1. Static lexical safety validation + SQLite C-level `conn.set_authorizer(...)` blocking `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `load_extension`, `readfile`/`writefile`, and all write/DDL operations during evaluation.
  2. `conn.set_progress_handler(callback, 1000)` checking `time.monotonic() > deadline` (hard 2.0-second cap), which instructs the SQLite VM to abort cleanly with `OperationalError: interrupted`.
  3. Row fetch cap (`max_rows=10,000`) preventing memory spikes from large projections.
- **Rationale & Trade-offs:**
  - Sub-millisecond setup/teardown overhead (~0.2–1.0 ms per verification), zero fork-safety conflicts with CUDA/vLLM, and deterministic interruption of runaway loops (verified in `tests/test_verifier.py` in `< 0.3s`).
  - **Trade-off:** `set_progress_handler` fires between SQLite bytecode instructions; an adversarial single C-function call (e.g., gigantic `zeroblob(...)` or huge string concatenation) could momentarily block a single step before the callback runs. Combined with `set_authorizer` and `max_rows`, residual risk inside the controlled GRPO loop is negligible while throughput stays >500 verifications/sec on CPU.

---

## ADR-004: 4-Bit Quantization Trade-Off Analysis (QLoRA Training, GGUF `q4_k_m`, and 4-Bit Serving vs. BF16)

- **Status:** Accepted (Empirical comparison tracked as `PENDING_REAL_RUN`)
- **Context:** The end goal is beating or matching frontier API execution accuracy at a fraction of latency and serving cost, across both cloud GPU serving (vLLM on A100/L4) and local developer workstations (`llama.cpp` / Ollama).
- **Analysis of Precision Formats:**

| Format | Approx. Weight Footprint (7B) | Target Runtime | Expected Strength | Key Risk / Trade-off |
| :--- | ---: | :--- | :--- | :--- |
| **Merged BF16 (`merged_16bit`)** | ~14.2 GB | vLLM on A100 40GB / L4 24GB | Zero quantization degradation; highest KV-cache throughput on A100 Tensor Cores | Too large for consumer 8–12 GB GPUs or thin laptops |
| **4-Bit Serving (`merged_4bit` / AWQ / BnB)** | ~4.5–5.0 GB | Single-GPU low-cost cloud (T4/L4) | ~3× lower VRAM weight footprint; allows larger concurrent KV cache | Slight perplexity bump on rare schema column names; dequantization overhead at high batch sizes |
| **GGUF `q4_k_m`** | ~4.7 GB | Local CPU / Apple Silicon / Ollama | Runs fully offline with zero API cost and strict data privacy | ~0.5–1.5% potential execution accuracy drop on edge-case nested subqueries/window functions |

- **Decision:**
  - Train Stage 1 SFT and Stage 2 GRPO using **4-bit NF4 QLoRA** (LoRA `r=32, alpha=64` across all 7 attention + MLP linear projections) to maximize A100 rollout headroom.
  - Export **all three production artifacts** via `export_and_serve_bench.py`: `merged_16bit` (primary cloud vLLM benchmark baseline), `merged_4bit` (memory-constrained GPU serving), and GGUF `q4_k_m` (edge/local deployment).
  - Quantify the exact BF16 vs. 4-bit execution accuracy delta and p95 latency / TTFT / VRAM curves on the exact same `val_internal.jsonl` split during the Colab Pro run (see `README.md` benchmark table — `PENDING_REAL_RUN`).
