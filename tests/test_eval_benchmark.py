"""Unit tests for benchmark metrics, checkpoint auto-resume, Markdown tables, and error taxonomy."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from sql_r1.error_analysis import analyze_predictions, categorize_failure, run_error_analysis
from sql_r1.eval_benchmark import (
    GenerationOutput,
    InferenceBackend,
    MockBackend,
    compute_benchmark_metrics,
    generate_comparison_markdown,
    run_benchmark,
)
from sql_r1.prompts import build_sft_completion

TEST_CONTEXT = (
    "CREATE TABLE orders (id INT, region TEXT, amount REAL); "
    "INSERT INTO orders VALUES (1, 'North', 100.0), (2, 'North', 50.0), (3, 'South', 200.0);"
)


class _CountingBackend(InferenceBackend):
    """Test double that tracks exactly how many inference calls occur (for resume verification)."""

    def __init__(self, responses_by_id: dict[str, str]) -> None:
        super().__init__(model_name="counting-test-model")
        self.responses_by_id = responses_by_id
        self.called_ids: list[str] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        sid = str(sample["id"])
        self.called_ids.append(sid)
        text = self.responses_by_id[sid]
        return GenerationOutput(
            text=text,
            latency_ms=12.5,
            input_tokens=100,
            output_tokens=40,
            model_name=self.model_name,
        )


def _write_samples(path: Path) -> None:
    samples = [
        {
            "id": "s1",
            "sql_complexity": "aggregation",
            "question": "Total amount per region ordered by region.",
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT region, SUM(amount) FROM orders GROUP BY region ORDER BY region;",
        },
        {
            "id": "s2",
            "sql_complexity": "aggregation",
            "question": "Count orders.",
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT COUNT(*) FROM orders;",
        },
        {
            "id": "s3",
            "sql_complexity": "subqueries",
            "question": "Max order amount.",
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT MAX(amount) FROM orders;",
        },
    ]
    with path.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")


def test_metrics_computation_and_markdown_table() -> None:
    preds = [
        {
            "is_correct": True,
            "pred_exec_success": True,
            "pred_error_type": None,
            "extracted_sql": "SELECT 1;",
            "pred_timed_out": False,
            "has_hallucination": False,
            "is_strict_format": True,
            "latency_ms": 100.0,
            "input_tokens": 500,
            "output_tokens": 200,
            "total_reward": 3.0,
            "sql_complexity": "aggregation",
        },
        {
            "is_correct": False,
            "pred_exec_success": False,
            "pred_error_type": "syntax",
            "extracted_sql": "SELECT FROMM;",
            "pred_timed_out": False,
            "has_hallucination": False,
            "is_strict_format": False,
            "latency_ms": 300.0,
            "input_tokens": 500,
            "output_tokens": 200,
            "total_reward": 0.0,
            "sql_complexity": "subqueries",
        },
    ]
    metrics = compute_benchmark_metrics(
        preds,
        run_name="test_run",
        backend="openai",
        model_name="gpt-4o",
        input_price_per_1m=2.50,
        output_price_per_1m=10.00,
    )
    assert metrics["total_samples"] == 2
    assert metrics["execution_accuracy"] == pytest.approx(0.5)
    assert metrics["syntax_error_rate"] == pytest.approx(0.5)
    assert metrics["format_compliance_rate"] == pytest.approx(0.5)
    assert metrics["avg_latency_ms"] == pytest.approx(200.0)
    assert metrics["p95_latency_ms"] == pytest.approx(290.0)
    # (500 * 2.5 + 200 * 10.0) / 1e6 * 10000 = 32.50 USD per 10k queries
    assert metrics["estimated_cost_per_10k_usd"] == pytest.approx(32.5)

    md = generate_comparison_markdown([metrics])
    assert "| Run / Model |" in md
    assert "test_run (`gpt-4o`)" in md
    assert "50.00%" in md
    assert "$32.50" in md


def test_checkpoint_and_auto_resume_skips_completed_samples(tmp_path: Path) -> None:
    input_path = tmp_path / "val.jsonl"
    results_dir = tmp_path / "results"
    _write_samples(input_path)

    responses = {
        "s1": build_sft_completion(
            "Group by region and sum amounts.",
            "SELECT region, SUM(amount) FROM orders GROUP BY region ORDER BY region;",
        ),
        "s2": build_sft_completion("Count orders.", "SELECT COUNT(*) FROM orders;"),
        "s3": build_sft_completion("Max amount.", "SELECT MIN(amount) FROM orders;"),
    }

    # First partial run: only 2 samples
    be_first = _CountingBackend(responses)
    metrics_partial, pred_path = run_benchmark(
        backend=be_first,
        backend_name="mock",
        input_path=input_path,
        results_dir=results_dir,
        run_name="resume_test",
        max_samples=2,
    )
    assert be_first.called_ids == ["s1", "s2"]
    assert metrics_partial["total_samples"] == 2
    assert pred_path.exists()

    # Second run over all 3 samples: must resume and ONLY invoke backend for s3!
    be_second = _CountingBackend(responses)
    metrics_full, _ = run_benchmark(
        backend=be_second,
        backend_name="mock",
        input_path=input_path,
        results_dir=results_dir,
        run_name="resume_test",
    )
    assert be_second.called_ids == ["s3"]
    assert metrics_full["total_samples"] == 3
    assert metrics_full["execution_accuracy"] == pytest.approx(2 / 3, abs=1e-3)


def test_error_taxonomy_covers_all_six_failure_categories(tmp_path: Path) -> None:
    records = [
        # 1. format_error
        {
            "id": "f1",
            "is_correct": False,
            "has_sql_tag": False,
            "extracted_sql": None,
            "pred_exec_success": False,
            "pred_error_type": "syntax",
            "pred_timed_out": False,
            "has_hallucination": False,
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT COUNT(*) FROM orders;",
        },
        # 2. timeout
        {
            "id": "f2",
            "is_correct": False,
            "has_sql_tag": True,
            "extracted_sql": "WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM x) SELECT * FROM x;",
            "pred_exec_success": False,
            "pred_error_type": "timeout",
            "pred_timed_out": True,
            "has_hallucination": False,
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT COUNT(*) FROM orders;",
        },
        # 3. schema_hallucination
        {
            "id": "f3",
            "is_correct": False,
            "has_sql_tag": True,
            "extracted_sql": "SELECT ghost_col FROM ghost_table;",
            "pred_exec_success": False,
            "pred_error_type": "runtime",
            "pred_error_message": "no such table: ghost_table",
            "pred_timed_out": False,
            "has_hallucination": True,
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT COUNT(*) FROM orders;",
        },
        # 4. syntax_error
        {
            "id": "f4",
            "is_correct": False,
            "has_sql_tag": True,
            "extracted_sql": "SELECT region FROMM orders;",
            "pred_exec_success": False,
            "pred_error_type": "syntax",
            "pred_error_message": "near 'FROMM': syntax error",
            "pred_timed_out": False,
            "has_hallucination": False,
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT region FROM orders;",
        },
        # 5. aggregation_or_ordering_mismatch (pure ordering error on top-level ORDER BY)
        {
            "id": "f5",
            "is_correct": False,
            "has_sql_tag": True,
            "extracted_sql": "SELECT region, SUM(amount) FROM orders GROUP BY region ORDER BY region DESC;",
            "pred_exec_success": True,
            "pred_error_type": None,
            "pred_timed_out": False,
            "has_hallucination": False,
            "pred_row_count": 2,
            "gold_row_count": 2,
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT region, SUM(amount) FROM orders GROUP BY region ORDER BY region ASC;",
        },
        # 6. join_or_filter_mismatch (wrong WHERE filter)
        {
            "id": "f6",
            "is_correct": False,
            "has_sql_tag": True,
            "extracted_sql": "SELECT id FROM orders WHERE region = 'South';",
            "pred_exec_success": True,
            "pred_error_type": None,
            "pred_timed_out": False,
            "has_hallucination": False,
            "pred_row_count": 1,
            "gold_row_count": 2,
            "sql_context": TEST_CONTEXT,
            "gold_sql": "SELECT id FROM orders WHERE region = 'North';",
        },
    ]

    assert categorize_failure(records[0]) == "format_error"
    assert categorize_failure(records[1]) == "timeout"
    assert categorize_failure(records[2]) == "schema_hallucination"
    assert categorize_failure(records[3]) == "syntax_error"
    assert categorize_failure(records[4]) == "aggregation_or_ordering_mismatch"
    assert categorize_failure(records[5]) == "join_or_filter_mismatch"

    analysis = analyze_predictions(records)
    assert analysis["total_failures"] == 6
    assert all(cnt == 1 for cnt in analysis["category_counts"].values())

    # End-to-end file report generation
    pred_file = tmp_path / "run_x" / "predictions.jsonl"
    pred_file.parent.mkdir(parents=True)
    with pred_file.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    _, md_path = run_error_analysis(pred_file)
    report_text = md_path.read_text(encoding="utf-8")
    assert "Failure Mode Analysis" in report_text
    assert "`schema_hallucination`" in report_text
    assert "`aggregation_or_ordering_mismatch`" in report_text


def test_mock_backend_end_to_end_smoke(tmp_path: Path) -> None:
    input_path = tmp_path / "val.jsonl"
    _write_samples(input_path)
    metrics, pred_path = run_benchmark(
        backend=MockBackend(),
        backend_name="mock",
        input_path=input_path,
        results_dir=tmp_path / "results",
        run_name="mock_smoke",
    )
    assert metrics["total_samples"] == 3
    assert pred_path.exists()
