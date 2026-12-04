"""Unit tests for Execution-Guided Self-Debugging, Best-of-N Execution Voting, and Schema Linking integration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sql_r1.eval_benchmark import GenerationOutput, InferenceBackend
from sql_r1.inference_engine import TestTimeConfig, run_test_time_inference
from sql_r1.prompts import build_sft_completion
from sql_r1.verifier import compute_detailed_rewards

SCHEMA_CTX = (
    "CREATE TABLE sales (id INTEGER PRIMARY KEY, region TEXT, sale_date TEXT, amount REAL);\n"
    "INSERT INTO sales VALUES "
    "(1, 'APAC', '2025-01-10', 100.0), "
    "(2, 'APAC', '2025-02-15', 250.0), "
    "(3, 'EU', '2024-12-01', 900.0);"
)
GOLD_SQL = "SELECT region, SUM(amount) FROM sales WHERE strftime('%Y', sale_date) = '2025' GROUP BY region;"


class _SelfDebugBackend(InferenceBackend):
    """Emits a MySQL YEAR() dialect error on turn 1, then repairs to SQLite strftime() when shown feedback."""

    def __init__(self) -> None:
        super().__init__(model_name="self-debug-stub")
        self.calls: list[list[dict[str, str]]] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        self.calls.append(messages)
        if len(messages) == 2:
            # First attempt uses invalid SQLite function YEAR()
            text = build_sft_completion(
                "Filter 2025 sales by region.",
                "SELECT region, SUM(amount) FROM sales WHERE YEAR(sale_date) = 2025 GROUP BY region;",
            )
        else:
            # Repair turn receives SQLite error message and fixes to strftime()
            assert "no such function: YEAR" in messages[-1]["content"]
            text = build_sft_completion(
                "Replace MySQL YEAR() with SQLite strftime('%Y', sale_date) = '2025'.",
                GOLD_SQL,
            )
        return GenerationOutput(
            text=text,
            latency_ms=10.0,
            input_tokens=80,
            output_tokens=40,
            model_name=self.model_name,
        )


class _VotingBackend(InferenceBackend):
    """Returns 4 candidates: greedy is wrong, 2 diverse valid SQL formulations agree on the exact answer, 1 has syntax error."""

    def __init__(self) -> None:
        super().__init__(model_name="voting-stub")

    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        return self.generate_candidates(messages, sample, n=1)[0]

    def generate_candidates(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
        *,
        n: int = 1,
        vote_temperature: float = 0.6,
    ) -> list[GenerationOutput]:
        candidates = [
            # Candidate 0 (greedy): forgets 2025 filter -> wrong result
            build_sft_completion(
                "Sum amount by region.",
                "SELECT region, SUM(amount) FROM sales GROUP BY region;",
            ),
            # Candidate 1 (sampled): correct via strftime
            build_sft_completion(
                "Filter 2025 via strftime and sum.",
                GOLD_SQL,
            ),
            # Candidate 2 (sampled): syntactically different CTE + LIKE, SAME SQLite result!
            build_sft_completion(
                "Use CTE filtering sale_date LIKE '2025-%' then sum.",
                "WITH y25 AS (SELECT region, amount FROM sales WHERE sale_date LIKE '2025-%') "
                "SELECT region, SUM(amount) AS rev FROM y25 GROUP BY region;",
            ),
            # Candidate 3 (sampled): broken syntax
            build_sft_completion(
                "Broken SQL.",
                "SELECT region FROMM sales;",
            ),
        ]
        return [
            GenerationOutput(
                text=txt,
                latency_ms=15.0,
                input_tokens=90 if idx == 0 else 0,
                output_tokens=45,
                model_name=self.model_name,
            )
            for idx, txt in enumerate(candidates[:n])
        ]


def test_execution_guided_self_debugging_repairs_sqlite_dialect_error() -> None:
    backend = _SelfDebugBackend()
    sample = {
        "id": "s_repair",
        "question": "Total 2025 sales amount per region.",
        "sql_context": SCHEMA_CTX,
        "gold_sql": GOLD_SQL,
    }
    res = run_test_time_inference(
        backend,
        sample,
        TestTimeConfig(best_of_n=1, self_debug_turns=2),
    )
    assert res.repair_turns_used == 1
    assert res.valid_candidates_count == 1
    detailed = compute_detailed_rewards(res.selected.text, SCHEMA_CTX, GOLD_SQL)
    assert detailed.is_correct is True


def test_best_of_n_execution_voting_clusters_equivalent_sql_and_beats_greedy() -> None:
    backend = _VotingBackend()
    sample = {
        "id": "s_vote",
        "question": "Total 2025 sales amount per region.",
        "sql_context": SCHEMA_CTX,
        "gold_sql": GOLD_SQL,
    }
    res = run_test_time_inference(
        backend,
        sample,
        TestTimeConfig(best_of_n=4, vote_temperature=0.6, self_debug_turns=0),
    )
    assert res.candidates_count == 4
    assert res.valid_candidates_count == 3  # 1 broken syntax discarded
    assert res.winning_cluster_votes == 2  # strftime + CTE LIKE agreed on exact same result!
    detailed = compute_detailed_rewards(res.selected.text, SCHEMA_CTX, GOLD_SQL)
    assert detailed.is_correct is True
