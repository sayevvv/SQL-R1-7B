"""Test-time compute engine: Execution-Guided Self-Debugging, Best-of-N Voting, and Schema Linking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sql_r1.prompts import (
    ParsedResponse,
    build_messages,
    build_repair_messages,
    parse_model_response,
)
from sql_r1.schema_linker import link_schema
from sql_r1.verifier import (
    DEFAULT_FLOAT_TOLERANCE,
    DEFAULT_TIMEOUT_SECONDS,
    ExecutionResult,
    HallucinationReport,
    compare_execution_results,
    detect_schema_hallucinations,
    execute_sql_in_memory,
    extract_schema_from_context,
    has_top_level_order_by,
)

if TYPE_CHECKING:
    from sql_r1.eval_benchmark import GenerationOutput, InferenceBackend


@dataclass(frozen=True)
class TestTimeConfig:
    """Controls test-time scaling, self-debugging repair loops, and schema pruning."""

    __test__ = False
    best_of_n: int = 1
    vote_temperature: float = 0.6
    self_debug_turns: int = 0
    schema_link_threshold: int = 0  # 0 disables schema pruning; e.g. 8 prunes DBs with >8 tables
    schema_link_max_tables: int = 8
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    float_tol: float = DEFAULT_FLOAT_TOLERANCE


@dataclass
class CandidateTrace:
    """Evaluated candidate completion produced during Best-of-N sampling and optional repair."""

    output: GenerationOutput
    parsed: ParsedResponse
    exec_result: ExecutionResult
    hallucination: HallucinationReport
    is_greedy: bool
    repair_turns: int = 0
    total_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0

    @property
    def is_clean_executable(self) -> bool:
        return (
            self.parsed.sql is not None
            and self.exec_result.success
            and not self.hallucination.has_hallucination
        )

    @property
    def quality_score(self) -> float:
        score = self.parsed.format_score
        if self.exec_result.success:
            score += 1.0
        if not self.hallucination.has_hallucination:
            score += 0.5
        if self.exec_result.success and len(self.exec_result.rows) > 0:
            score += 0.25
        if self.is_greedy:
            score += 0.05
        return score


@dataclass(frozen=True)
class TestTimeResult:
    """Final consensus output and diagnostic telemetry for a single test-time scaled query."""

    __test__ = False
    selected: GenerationOutput
    candidates_count: int
    valid_candidates_count: int
    winning_cluster_votes: int
    repair_turns_used: int
    schema_was_pruned: bool
    schema_selected_tables: list[str] = field(default_factory=list)
    total_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0


def _format_valid_schema_summary(sql_context: str) -> str:
    schema = extract_schema_from_context(sql_context)
    if not schema.tables:
        return ""
    lines: list[str] = []
    for tbl in sorted(schema.tables):
        cols = sorted(schema.table_columns.get(tbl, set()))
        lines.append(f"  - {tbl}({', '.join(cols)})")
    return "\n".join(lines)


def _evaluate_candidate(
    output: GenerationOutput,
    full_sql_context: str,
    *,
    is_greedy: bool,
    timeout_seconds: float,
) -> CandidateTrace:
    parsed = parse_model_response(output.text)
    if parsed.sql:
        exec_res = execute_sql_in_memory(
            full_sql_context,
            parsed.sql,
            timeout_seconds=timeout_seconds,
        )
        halluc = detect_schema_hallucinations(parsed.sql, full_sql_context)
    else:
        exec_res = ExecutionResult(
            success=False,
            error_type="syntax",
            error_message="No SQL query extracted from <sql>...</sql> block",
        )
        halluc = HallucinationReport([], [], False)

    return CandidateTrace(
        output=output,
        parsed=parsed,
        exec_result=exec_res,
        hallucination=halluc,
        is_greedy=is_greedy,
        repair_turns=0,
        total_latency_ms=output.latency_ms,
        total_input_tokens=output.input_tokens,
        total_output_tokens=output.output_tokens,
    )


def _self_debug_candidate(
    backend: InferenceBackend,
    base_messages: list[dict[str, str]],
    sample: Mapping[str, Any],
    trace: CandidateTrace,
    full_sql_context: str,
    *,
    max_turns: int,
    timeout_seconds: float,
    valid_schema_summary: str,
) -> CandidateTrace:
    """Iteratively repair a failing or hallucinated SQL candidate using SQLite error feedback."""
    current = trace
    acc_latency = trace.total_latency_ms
    acc_in = trace.total_input_tokens
    acc_out = trace.total_output_tokens
    turns_used = 0

    for _ in range(max_turns):
        if current.is_clean_executable:
            break
        repair_msgs = build_repair_messages(
            base_messages,
            current.output.text,
            error_message=current.exec_result.error_message,
            hallucinated_tables=current.hallucination.hallucinated_tables,
            hallucinated_columns=current.hallucination.hallucinated_columns,
            valid_schema_summary=valid_schema_summary,
        )
        repaired_out = backend.generate(repair_msgs, sample)
        turns_used += 1
        acc_latency += repaired_out.latency_ms
        acc_in += repaired_out.input_tokens
        acc_out += repaired_out.output_tokens

        candidate = _evaluate_candidate(
            repaired_out,
            full_sql_context,
            is_greedy=trace.is_greedy,
            timeout_seconds=timeout_seconds,
        )
        # Keep repaired candidate if it improves over previous trace
        if candidate.quality_score >= current.quality_score or not current.exec_result.success:
            current = candidate

    current.repair_turns = turns_used
    current.total_latency_ms = acc_latency
    current.total_input_tokens = acc_in
    current.total_output_tokens = acc_out
    return current


def select_consensus_candidate(
    traces: list[CandidateTrace],
    *,
    float_tol: float = DEFAULT_FLOAT_TOLERANCE,
) -> tuple[CandidateTrace, int]:
    """Select the winning candidate via execution-result self-consistency voting.

    Executable candidates returning equivalent SQLite result sets vote together in the
    same cluster regardless of surface SQL formatting differences.
    """
    executable = [t for t in traces if t.exec_result.success and t.parsed.sql]
    if not executable:
        best = max(traces, key=lambda t: t.quality_score)
        return best, 0

    clusters: list[list[CandidateTrace]] = []
    for trace in executable:
        placed = False
        for cluster in clusters:
            rep = cluster[0]
            rep_sql = rep.parsed.sql or ""
            cur_sql = trace.parsed.sql or ""
            # Only enforce row ordering in cluster equivalence if BOTH queries specify top-level ORDER BY
            order_ref = rep_sql if (has_top_level_order_by(rep_sql) and has_top_level_order_by(cur_sql)) else ""
            if compare_execution_results(
                trace.exec_result.rows,
                rep.exec_result.rows,
                gold_sql=order_ref,
                float_tol=float_tol,
            ):
                cluster.append(trace)
                placed = True
                break
        if not placed:
            clusters.append([trace])

    def _cluster_rank(cluster: list[CandidateTrace]) -> tuple[int, int, int, float]:
        clean_votes = sum(1 for t in cluster if t.is_clean_executable)
        total_votes = len(cluster)
        has_non_empty = 1 if any(len(t.exec_result.rows) > 0 for t in cluster) else 0
        best_q = max(t.quality_score for t in cluster)
        return (clean_votes, total_votes, has_non_empty, best_q)

    winning_cluster = max(clusters, key=_cluster_rank)
    winner = max(
        winning_cluster,
        key=lambda t: (
            int(t.is_clean_executable),
            t.parsed.format_score,
            int(t.is_greedy),
            -len(t.parsed.sql or ""),
        ),
    )
    return winner, len(winning_cluster)


def run_test_time_inference(
    backend: InferenceBackend,
    sample: Mapping[str, Any],
    config: TestTimeConfig,
) -> TestTimeResult:
    """Run Schema Linking + Best-of-N Execution Voting + Self-Debugging for a single query."""
    full_sql_context = str(sample.get("sql_context", ""))
    question = str(sample.get("question", ""))

    # 1. Optional deterministic Schema Linking on large multi-table databases
    schema_was_pruned = False
    schema_selected_tables: list[str] = []
    prompt_context = full_sql_context
    if config.schema_link_threshold > 0 and full_sql_context:
        link_res = link_schema(
            full_sql_context,
            question,
            threshold_tables=config.schema_link_threshold,
            max_tables=config.schema_link_max_tables,
        )
        schema_was_pruned = link_res.was_pruned
        schema_selected_tables = link_res.selected_tables
        prompt_context = link_res.pruned_context

    if schema_was_pruned or not isinstance(sample.get("prompt"), list) or not sample.get("prompt"):
        base_messages = build_messages(prompt_context, question)
    else:
        base_messages = list(sample["prompt"])

    # 2. Generate N candidates (candidate 0 greedy, candidates 1..N-1 sampled at vote_temperature)
    n_candidates = max(1, int(config.best_of_n))
    raw_candidates = backend.generate_candidates(
        base_messages,
        sample,
        n=n_candidates,
        vote_temperature=config.vote_temperature,
    )

    # 3. Verify every candidate in SQLite and optionally repair failing ones
    valid_schema_summary = (
        _format_valid_schema_summary(prompt_context) if config.self_debug_turns > 0 else ""
    )
    traces: list[CandidateTrace] = []
    for idx, out in enumerate(raw_candidates):
        trace = _evaluate_candidate(
            out,
            full_sql_context,
            is_greedy=(idx == 0),
            timeout_seconds=config.timeout_seconds,
        )
        if config.self_debug_turns > 0 and not trace.is_clean_executable:
            trace = _self_debug_candidate(
                backend,
                base_messages,
                sample,
                trace,
                full_sql_context,
                max_turns=config.self_debug_turns,
                timeout_seconds=config.timeout_seconds,
                valid_schema_summary=valid_schema_summary,
            )
        traces.append(trace)

    # 4. Execution-result majority vote across verified candidates
    winner, cluster_votes = select_consensus_candidate(traces, float_tol=config.float_tol)

    total_latency_ms = sum(t.total_latency_ms for t in traces)
    total_in = sum(t.total_input_tokens for t in traces)
    total_out = sum(t.total_output_tokens for t in traces)
    total_repairs = sum(t.repair_turns for t in traces)
    valid_count = sum(1 for t in traces if t.exec_result.success)

    # Package selected output carrying aggregate test-time latency/tokens for honest benchmarking
    from sql_r1.eval_benchmark import GenerationOutput

    selected_out = GenerationOutput(
        text=winner.output.text,
        latency_ms=total_latency_ms,
        input_tokens=total_in,
        output_tokens=total_out,
        model_name=winner.output.model_name,
    )
    return TestTimeResult(
        selected=selected_out,
        candidates_count=len(traces),
        valid_candidates_count=valid_count,
        winning_cluster_votes=cluster_votes,
        repair_turns_used=total_repairs,
        schema_was_pruned=schema_was_pruned,
        schema_selected_tables=schema_selected_tables,
        total_latency_ms=total_latency_ms,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
    )
