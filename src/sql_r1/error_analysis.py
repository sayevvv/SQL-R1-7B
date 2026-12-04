"""Automated Text-to-SQL failure mode taxonomy and Markdown report generator."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sql_r1.verifier import compare_execution_results, execute_sql_in_memory, has_top_level_order_by

logger = logging.getLogger(__name__)

FAILURE_CATEGORIES: tuple[str, ...] = (
    "format_error",
    "syntax_error",
    "timeout",
    "schema_hallucination",
    "join_or_filter_mismatch",
    "aggregation_or_ordering_mismatch",
)

_AGG_ORDER_CLAUSE_RE = re.compile(
    r"\b(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|OVER\s*\(|SUM\s*\(|AVG\s*\(|COUNT\s*\(|MIN\s*\(|MAX\s*\(|DISTINCT)\b",
    re.IGNORECASE,
)
_JOIN_FILTER_CLAUSE_RE = re.compile(
    r"\b(?:JOIN|WHERE|ON|UNION|INTERSECT|EXCEPT)\b",
    re.IGNORECASE,
)


def _extract_clause_signature(sql: str, pattern: re.Pattern[str]) -> Counter[str]:
    return Counter(re.sub(r"\s+", " ", m.group(0).upper().strip()) for m in pattern.finditer(sql))


def categorize_failure(record: Mapping[str, Any]) -> str:
    """Classify an incorrect prediction record into a canonical failure mode category."""
    if record.get("is_correct"):
        raise ValueError("categorize_failure should only be called on incorrect predictions.")

    pred_error_type = str(record.get("pred_error_type") or "")
    pred_error_msg = str(record.get("pred_error_message") or "").lower()
    extracted_sql = str(record.get("extracted_sql") or "").strip()
    gold_sql = str(record.get("gold_sql") or "").strip()

    # 1. Timeout
    if record.get("pred_timed_out") or pred_error_type == "timeout":
        return "timeout"

    # 2. Format error (missing SQL block or completely broken XML structure)
    if not extracted_sql or not record.get("has_sql_tag", True):
        return "format_error"

    # 3. Schema hallucination (static detector OR SQLite runtime missing table/column)
    if (
        record.get("has_hallucination")
        or "no such table" in pred_error_msg
        or "no such column" in pred_error_msg
    ):
        return "schema_hallucination"

    # 4. Syntax / security / execution error
    if not record.get("pred_exec_success", False):
        return "syntax_error"

    # 5. Executable SQL that returned wrong rows -> distinguish aggregation/ordering vs join/filter
    sql_context = str(record.get("sql_context") or "")
    if sql_context and gold_sql and has_top_level_order_by(gold_sql):
        # Check whether ignoring ORDER BY makes results match (pure ordering mismatch)
        pred_res = execute_sql_in_memory(sql_context, extracted_sql)
        gold_res = execute_sql_in_memory(sql_context, gold_sql)
        if (
            pred_res.success
            and gold_res.success
            and compare_execution_results(pred_res.rows, gold_res.rows, gold_sql="")
        ):
            return "aggregation_or_ordering_mismatch"

    pred_agg_sig = _extract_clause_signature(extracted_sql, _AGG_ORDER_CLAUSE_RE)
    gold_agg_sig = _extract_clause_signature(gold_sql, _AGG_ORDER_CLAUSE_RE)
    pred_jf_sig = _extract_clause_signature(extracted_sql, _JOIN_FILTER_CLAUSE_RE)
    gold_jf_sig = _extract_clause_signature(gold_sql, _JOIN_FILTER_CLAUSE_RE)

    if pred_agg_sig != gold_agg_sig and pred_jf_sig == gold_jf_sig:
        return "aggregation_or_ordering_mismatch"

    pred_rows = int(record.get("pred_row_count", 0))
    gold_rows = int(record.get("gold_row_count", 0))
    if pred_rows == gold_rows and pred_rows > 0 and (pred_agg_sig or gold_agg_sig):
        return "aggregation_or_ordering_mismatch"

    return "join_or_filter_mismatch"


def analyze_predictions(
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Group all incorrect predictions by failure category and return structured analytics."""
    total = len(predictions)
    failures: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in predictions:
        if rec.get("is_correct"):
            continue
        category = categorize_failure(rec)
        enriched = dict(rec)
        enriched["failure_category"] = category
        failures.append(enriched)
        by_category[category].append(enriched)

    counts = {cat: len(by_category.get(cat, [])) for cat in FAILURE_CATEGORIES}
    return {
        "total_samples": total,
        "total_failures": len(failures),
        "failure_rate": round(len(failures) / total, 4) if total else 0.0,
        "category_counts": counts,
        "by_category": dict(by_category),
    }


def render_error_analysis_markdown(
    analysis: Mapping[str, Any],
    *,
    run_label: str,
    max_samples_per_category: int = 3,
) -> str:
    """Render a portfolio-grade Failure Mode Analysis Markdown report."""
    total = int(analysis["total_samples"])
    total_fail = int(analysis["total_failures"])
    fail_rate = float(analysis["failure_rate"]) * 100.0
    counts: Mapping[str, int] = analysis["category_counts"]
    by_category: Mapping[str, list[dict[str, Any]]] = analysis["by_category"]

    lines: list[str] = [
        f"# Failure Mode Analysis — `{run_label}`",
        "",
        f"- **Total Evaluated Samples:** {total}",
        f"- **Total Incorrect Predictions:** {total_fail} ({fail_rate:.2f}%)",
        "",
        "## Failure Category Breakdown",
        "",
        "| Failure Category | Count | % of Failures | % of Total |",
        "| :--- | ---: | ---: | ---: |",
    ]

    for cat in FAILURE_CATEGORIES:
        cnt = int(counts.get(cat, 0))
        pct_fail = (cnt / total_fail * 100.0) if total_fail else 0.0
        pct_total = (cnt / total * 100.0) if total else 0.0
        lines.append(f"| `{cat}` | {cnt} | {pct_fail:.1f}% | {pct_total:.1f}% |")

    lines.extend(["", "## Representative Failure Cases", ""])

    if total_fail == 0:
        lines.append("_No failure cases found in this run._")
        return "\n".join(lines) + "\n"

    for cat in FAILURE_CATEGORIES:
        items = by_category.get(cat, [])
        if not items:
            continue
        lines.append(f"### `{cat}` ({len(items)} cases)")
        lines.append("")
        for sample in items[:max_samples_per_category]:
            sid = sample.get("id", "unknown")
            comp = sample.get("sql_complexity", "unknown")
            question = str(sample.get("question", "")).strip()
            pred_sql = str(sample.get("extracted_sql") or "<no SQL extracted>").strip()
            gold_sql = str(sample.get("gold_sql", "")).strip()
            err_msg = sample.get("pred_error_message")
            halluc_tbls = sample.get("hallucinated_tables") or []
            halluc_cols = sample.get("hallucinated_columns") or []

            lines.append(f"#### Sample `{sid}` (`{comp}`)")
            lines.append(f"- **Question:** {question}")
            if err_msg:
                lines.append(f"- **Execution Error:** `{err_msg}`")
            if halluc_tbls or halluc_cols:
                lines.append(
                    f"- **Hallucinations:** tables={halluc_tbls}, columns={halluc_cols}"
                )
            lines.append(
                f"- **Row Counts (Pred / Gold):** "
                f"{sample.get('pred_row_count', 0)} / {sample.get('gold_row_count', 0)}"
            )
            lines.append("- **Predicted SQL:**")
            lines.append(f"```sql\n{pred_sql}\n```")
            lines.append("- **Reference SQL:**")
            lines.append(f"```sql\n{gold_sql}\n```")
            lines.append("")

    return "\n".join(lines) + "\n"


def _resolve_default_predictions_path(results_dir: Path) -> Path:
    smoke = results_dir / "smoke_test" / "predictions.jsonl"
    if smoke.exists():
        return smoke
    candidates = sorted(
        results_dir.glob("*/predictions.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"No predictions.jsonl found under {results_dir}. "
        "Run `python -m sql_r1.eval_benchmark --backend mock` first."
    )


def run_error_analysis(
    predictions_path: Path,
    *,
    output_path: Path | None = None,
    max_samples_per_category: int = 3,
) -> tuple[dict[str, Any], Path]:
    """Load `predictions.jsonl`, categorize all errors, and write Markdown + JSON summaries."""
    predictions: list[dict[str, Any]] = []
    with predictions_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                predictions.append(json.loads(stripped))

    analysis = analyze_predictions(predictions)
    run_label = predictions_path.parent.name
    md_report = render_error_analysis_markdown(
        analysis,
        run_label=run_label,
        max_samples_per_category=max_samples_per_category,
    )

    out_md = output_path or (predictions_path.parent / "error_analysis.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_report, encoding="utf-8")

    summary_json = predictions_path.parent / "error_analysis.json"
    summary_payload = {
        "total_samples": analysis["total_samples"],
        "total_failures": analysis["total_failures"],
        "failure_rate": analysis["failure_rate"],
        "category_counts": analysis["category_counts"],
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    logger.info("========== ERROR ANALYSIS [%s] ==========", run_label)
    logger.info(
        "Failures: %d / %d (%.2f%%)",
        analysis["total_failures"],
        analysis["total_samples"],
        analysis["failure_rate"] * 100.0,
    )
    logger.info("Category breakdown: %s", analysis["category_counts"])
    logger.info("Markdown report written to: %s", out_md.resolve())
    return analysis, out_md


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Text-to-SQL prediction failures and generate a Markdown report."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to predictions.jsonl (defaults to latest run under results/).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Root directory searched when --input is omitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output Markdown path (defaults to <run_dir>/error_analysis.md).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=3,
        help="Maximum representative samples included per failure category.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    predictions_path = args.input or _resolve_default_predictions_path(args.results_dir)
    run_error_analysis(
        predictions_path,
        output_path=args.output,
        max_samples_per_category=args.max_samples,
    )


if __name__ == "__main__":
    main()
