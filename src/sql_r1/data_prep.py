"""Automated Text-to-SQL dataset curation pipeline with SQLite verification and zero-leakage splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from datasets import Dataset, DatasetDict, load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

from sql_r1.prompts import build_messages, build_sft_messages, parse_model_response
from sql_r1.verifier import (
    compare_execution_results,
    execute_sql_in_memory,
    extract_sql_references,
)

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_SPIDER_TYPE_MAP = {
    "number": "REAL",
    "text": "TEXT",
    "time": "TEXT",
    "boolean": "INTEGER",
    "others": "TEXT",
}


@dataclass
class CurationStats:
    """Counters tracking filtering, SQLite verification pass rate, and deduplication."""

    raw_scanned: int = 0
    complexity_kept: int = 0
    complexity_dropped: int = 0
    sqlite_passed: int = 0
    sqlite_failed: int = 0
    sqlite_error_breakdown: Counter[str] = field(default_factory=Counter)
    duplicates_removed: int = 0
    complexity_breakdown: Counter[str] = field(default_factory=Counter)
    split_counts: dict[str, int] = field(default_factory=dict)
    bird_scanned: int = 0
    bird_passed: int = 0
    spider_count: int = 0
    spider_schema_verified: int = 0

    @property
    def sqlite_pass_rate(self) -> float:
        if self.complexity_kept == 0:
            return 0.0
        return self.sqlite_passed / self.complexity_kept

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_scanned": self.raw_scanned,
            "complexity_kept": self.complexity_kept,
            "complexity_dropped": self.complexity_dropped,
            "sqlite_passed": self.sqlite_passed,
            "sqlite_failed": self.sqlite_failed,
            "sqlite_pass_rate": round(self.sqlite_pass_rate, 4),
            "sqlite_error_breakdown": dict(self.sqlite_error_breakdown),
            "duplicates_removed": self.duplicates_removed,
            "complexity_breakdown": dict(self.complexity_breakdown),
            "split_counts": dict(self.split_counts),
            "bird_scanned": self.bird_scanned,
            "bird_passed": self.bird_passed,
            "spider_count": self.spider_count,
            "spider_schema_verified": self.spider_schema_verified,
        }


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(data).__name__}")
    return data


def normalize_complexity_label(label: str | None) -> str:
    """Normalize complexity strings (e.g., 'multiple_joins' / 'Multiple Joins') for comparison."""
    if not label:
        return ""
    cleaned = label.strip().lower().replace("_", " ").replace("-", " ")
    return _WHITESPACE_RE.sub(" ", cleaned)


def normalize_for_hash(text: str) -> str:
    """Canonicalize SQL context or question text for strict deduplication hashing."""
    lowered = text.strip().lower()
    collapsed = _WHITESPACE_RE.sub(" ", lowered)
    return collapsed.rstrip(";?. ")


def compute_dedup_hash(sql_context: str, question: str) -> str:
    """Compute a deterministic SHA-256 deduplication key from normalized context and question."""
    payload = f"{normalize_for_hash(sql_context)}\x1f{normalize_for_hash(question)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_difficulty_score(
    sql: str,
    complexity_label: str,
    hard_complexities: set[str],
) -> float:
    """Estimate query difficulty to prioritize the hardest verified queries for GRPO."""
    norm_label = normalize_complexity_label(complexity_label)
    score = 0.0

    # Base tier by dataset complexity tag
    if norm_label in {"ctes", "cte", "window functions"}:
        score += 5.0
    elif norm_label in {"multiple joins", "subqueries", "set operations"}:
        score += 4.0
    elif norm_label in hard_complexities:
        score += 3.5
    elif norm_label == "aggregation":
        score += 2.0
    else:
        score += 1.0

    upper_sql = sql.upper()
    join_count = len(re.findall(r"\bJOIN\b", upper_sql))
    select_count = len(re.findall(r"\bSELECT\b", upper_sql))
    score += min(join_count, 5) * 0.8
    score += max(0, select_count - 1) * 1.1

    if re.search(r"\bWITH\b", upper_sql):
        score += 1.5
    if re.search(r"\bOVER\s*\(", upper_sql):
        score += 1.5
    if re.search(r"\bHAVING\b", upper_sql):
        score += 0.6
    if re.search(r"\bCASE\b", upper_sql):
        score += 0.5
    if re.search(r"\b(?:UNION|INTERSECT|EXCEPT)\b", upper_sql):
        score += 1.0
    score += min(len(sql) / 400.0, 1.5)
    return round(score, 4)


def resolve_column_mapping(sample: Mapping[str, Any]) -> dict[str, str | None]:
    """Defensively map varying Hugging Face column names to canonical field names."""
    keys = set(sample.keys())

    def _pick(candidates: tuple[str, ...]) -> str | None:
        for c in candidates:
            if c in keys:
                return c
        return None

    return {
        "id": _pick(("id", "sample_id", "idx")),
        "question": _pick(("sql_prompt", "question", "prompt", "natural_language_query")),
        "sql_context": _pick(("sql_context", "context", "schema", "ddl")),
        "sql": _pick(("sql", "query", "gold_sql", "answer")),
        "reasoning": _pick(("sql_explanation", "explanation", "reasoning")),
        "complexity": _pick(("sql_complexity", "complexity", "hardness", "difficulty")),
        "domain": _pick(("domain", "db_id", "category")),
    }


def _synthesize_reasoning(question: str, sql: str, complexity: str) -> str:
    """Create a concise fallback reasoning string if source dataset omits an explanation."""
    clauses: list[str] = []
    upper = sql.upper()
    if "WITH " in upper:
        clauses.append("define a CTE for intermediate results")
    if "JOIN " in upper:
        clauses.append("join the required tables on their matching keys")
    if "WHERE " in upper:
        clauses.append("apply row-level filtering conditions")
    if "GROUP BY" in upper:
        clauses.append("group rows to compute aggregates")
    if "HAVING " in upper:
        clauses.append("filter aggregated groups via HAVING")
    if "OVER (" in upper or "OVER(" in upper:
        clauses.append("compute window functions over partitions")
    if "ORDER BY" in upper:
        clauses.append("sort the final output according to the requested ordering")
    plan = ", ".join(clauses) if clauses else "query the relevant table and columns directly"
    return (
        f"To answer '{question.strip()}' (complexity: {complexity}), "
        f"inspect the schema and {plan}."
    )


def infer_sql_complexity(sql: str) -> str:
    """Infer canonical SQL complexity label from query structure (used for BIRD-SQL rows)."""
    upper = sql.upper()
    if re.search(r"\bWITH\b", upper):
        return "CTEs"
    if re.search(r"\bOVER\s*\(", upper):
        return "window functions"
    if re.search(r"\b(?:UNION|INTERSECT|EXCEPT)\b", upper):
        return "set operations"
    if len(re.findall(r"\bSELECT\b", upper)) >= 2:
        return "subqueries"
    if len(re.findall(r"\bJOIN\b", upper)) >= 2:
        return "multiple_joins"
    if re.search(r"\b(?:GROUP\s+BY|HAVING|COUNT\s*\(|SUM\s*\(|AVG\s*\(|MIN\s*\(|MAX\s*\()", upper):
        return "aggregation"
    return "basic SQL"


def build_structured_cot_reasoning(
    sql_context: str,
    question: str,
    gold_sql: str,
    complexity: str,
    base_explanation: str = "",
) -> str:
    """Build a structured 4-step analytical Chain-of-Thought `<reasoning>` trace for SFT.

    Prevents SFT reasoning collapse on multi-step queries (subqueries, window functions, CTEs)
    by explicitly decomposing schema tables, join/nesting structure, filters/aggregates, and output.
    """
    refs = extract_sql_references(gold_sql)
    upper = gold_sql.upper()

    real_tables = sorted(t for t in refs.tables if t not in refs.cte_names)
    table_list = ", ".join(real_tables) if real_tables else "the provided schema tables"
    cte_note = (
        f" using CTE(s) {', '.join(sorted(refs.cte_names))}" if refs.cte_names else ""
    )

    step1 = f"1. Schema & Tables: Use {table_list}{cte_note} matching only columns defined in the SQLite DDL."

    join_count = len(re.findall(r"\bJOIN\b", upper))
    select_count = len(re.findall(r"\bSELECT\b", upper))
    struct_parts: list[str] = []
    if refs.cte_names:
        struct_parts.append("stage intermediate computations inside WITH CTEs")
    if join_count >= 2:
        struct_parts.append(f"combine {join_count + 1} table references via explicit JOIN keys")
    elif join_count == 1:
        struct_parts.append("join the two related tables on their key columns")
    if select_count >= 2 and not refs.cte_names:
        struct_parts.append("evaluate the nested subquery before applying the outer query condition")
    if re.search(r"\b(?:UNION|INTERSECT|EXCEPT)\b", upper):
        struct_parts.append("combine result sets with SQLite set operations")
    step2 = (
        "2. Query Structure: " + "; ".join(struct_parts) + "."
        if struct_parts
        else "2. Query Structure: Query the target table directly with clean SQLite syntax."
    )

    op_parts: list[str] = []
    if re.search(r"\bWHERE\b", upper):
        op_parts.append("apply WHERE row filters")
    if re.search(r"\bGROUP\s+BY\b", upper):
        op_parts.append("aggregate by GROUP BY keys")
    if re.search(r"\bHAVING\b", upper):
        op_parts.append("filter groups with HAVING")
    if re.search(r"\bOVER\s*\(", upper):
        op_parts.append("compute window functions using OVER (PARTITION BY / ORDER BY)")
    if re.search(r"\bORDER\s+BY\b", upper):
        op_parts.append("sort rows via ORDER BY")
    if re.search(r"\bLIMIT\b", upper):
        op_parts.append("cap returned rows with LIMIT")
    step3 = (
        "3. Logic & Operations: " + ", ".join(op_parts) + "."
        if op_parts
        else "3. Logic & Operations: Compute the requested scalar/aggregate expression directly."
    )

    summary = base_explanation.strip() or _synthesize_reasoning(question, gold_sql, complexity)
    step4 = f"4. Target Output: {summary}"
    return "\n".join((step1, step2, step3, step4))


def curate_bird_records(
    rows: Iterable[Mapping[str, Any]],
    *,
    allowed_complexities: Iterable[str],
    hard_complexities: Iterable[str],
    seen_hashes: set[str],
    source_name: str = "xu3kev/BIRD-SQL-data-train",
    timeout_seconds: float = 2.0,
    structured_cot: bool = True,
    max_raw_rows: int | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Curate SQLite-executable realistic business queries from BIRD-SQL (with evidence hints)."""
    allowed_norm = {normalize_complexity_label(c) for c in allowed_complexities}
    hard_norm = {normalize_complexity_label(c) for c in hard_complexities}
    curated: list[dict[str, Any]] = []
    scanned = 0
    passed = 0

    for idx, row in enumerate(rows):
        if max_raw_rows is not None and idx >= max_raw_rows:
            break
        scanned += 1

        question = str(row.get("question", "")).strip()
        evidence = str(row.get("evidence", "")).strip()
        sql_context = str(row.get("schema", row.get("sql_context", ""))).strip()
        gold_sql = str(row.get("SQL", row.get("sql", ""))).strip()
        db_id = str(row.get("db_id", "bird")).strip()
        if not question or not sql_context or not gold_sql:
            continue

        full_question = f"{question}\nBusiness Evidence: {evidence}" if evidence else question
        inferred_comp = infer_sql_complexity(gold_sql)
        if allowed_norm and normalize_complexity_label(inferred_comp) not in allowed_norm:
            continue

        dedup_hash = compute_dedup_hash(sql_context, full_question)
        if dedup_hash in seen_hashes:
            continue

        exec_res = execute_sql_in_memory(
            sql_context,
            gold_sql,
            timeout_seconds=timeout_seconds,
            read_only=True,
        )
        if not exec_res.success:
            continue

        seen_hashes.add(dedup_hash)
        passed += 1
        base_expl = f"Answer the BIRD '{db_id}' analytical query incorporating any business hints."
        reasoning = (
            build_structured_cot_reasoning(
                sql_context, full_question, gold_sql, inferred_comp, base_expl
            )
            if structured_cot
            else base_expl
        )
        diff_score = compute_difficulty_score(gold_sql, inferred_comp, hard_norm) + 0.5
        curated.append(
            {
                "id": f"bird_{idx}_{db_id}",
                "source": source_name,
                "domain": db_id,
                "sql_complexity": inferred_comp,
                "difficulty_score": round(diff_score, 4),
                "question": full_question,
                "sql_context": sql_context,
                "gold_sql": gold_sql,
                "reasoning": reasoning,
                "dedup_hash": dedup_hash,
                "verified_row_count": len(exec_res.rows),
                "prompt": build_messages(sql_context, full_question),
                "messages": build_sft_messages(sql_context, full_question, reasoning, gold_sql),
            }
        )

    return curated, scanned, passed


def rejection_sample_cot(
    backend: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    candidates_per_sample: int = 4,
    vote_temperature: float = 0.7,
    min_reasoning_chars: int = 40,
    timeout_seconds: float = 2.0,
) -> list[dict[str, Any]]:
    """Rejection-sample step-by-step CoT traces verified by deterministic SQLite execution.

    Generates candidate `<reasoning><sql>` trajectories for each hard training sample and retains
    ONLY trajectories whose extracted SQL executes cleanly AND produces results equivalent to
    `gold_sql`, replacing terse explanations with verified model-generated reasoning.
    """
    upgraded: list[dict[str, Any]] = []
    for rec in records:
        sql_context = str(rec["sql_context"])
        question = str(rec["question"])
        gold_sql = str(rec["gold_sql"])
        gold_res = execute_sql_in_memory(sql_context, gold_sql, timeout_seconds=timeout_seconds)
        if not gold_res.success:
            continue

        messages = rec.get("prompt") or build_messages(sql_context, question)
        candidates = backend.generate_candidates(
            messages,
            rec,
            n=max(1, candidates_per_sample),
            vote_temperature=vote_temperature,
        )

        best_reasoning: str | None = None
        best_sql: str | None = None
        for cand in candidates:
            parsed = parse_model_response(cand.text)
            if not parsed.is_strict_format or not parsed.sql or not parsed.reasoning:
                continue
            if len(parsed.reasoning) < min_reasoning_chars:
                continue
            pred_res = execute_sql_in_memory(
                sql_context,
                parsed.sql,
                timeout_seconds=timeout_seconds,
            )
            if not pred_res.success:
                continue
            if compare_execution_results(pred_res.rows, gold_res.rows, gold_sql=gold_sql) and (
                best_reasoning is None or len(parsed.reasoning) > len(best_reasoning)
            ):
                best_reasoning = parsed.reasoning
                best_sql = parsed.sql

        if best_reasoning is not None and best_sql is not None:
            new_rec = dict(rec)
            new_rec["reasoning"] = best_reasoning
            new_rec["messages"] = build_sft_messages(
                sql_context, question, best_reasoning, best_sql
            )
            new_rec["rejection_sampled"] = True
            upgraded.append(new_rec)
    return upgraded


def curate_primary_records(
    rows: Iterable[Mapping[str, Any]],
    *,
    allowed_complexities: Iterable[str],
    hard_complexities: Iterable[str],
    source_name: str = "gretelai/synthetic_text_to_sql",
    timeout_seconds: float = 2.0,
    require_non_empty_result: bool = False,
    structured_cot: bool = True,
    max_raw_rows: int | None = None,
    show_progress: bool = False,
) -> tuple[list[dict[str, Any]], CurationStats]:
    """Filter, execute-verify in SQLite, and hash-deduplicate primary training/validation rows."""
    allowed_norm = {normalize_complexity_label(c) for c in allowed_complexities}
    hard_norm = {normalize_complexity_label(c) for c in hard_complexities}

    stats = CurationStats()
    seen_hashes: set[str] = set()
    curated: list[dict[str, Any]] = []
    col_map: dict[str, str | None] | None = None

    iterator: Iterable[Mapping[str, Any]] = (
        tqdm(rows, total=max_raw_rows, desc="Curating SQLite-verified samples")
        if show_progress
        else rows
    )

    for idx, row in enumerate(iterator):
        if max_raw_rows is not None and idx >= max_raw_rows:
            break
        stats.raw_scanned += 1

        if col_map is None:
            col_map = resolve_column_mapping(row)
            logger.info("Detected dataset column mapping: %s", col_map)
            for req in ("question", "sql_context", "sql"):
                if col_map[req] is None:
                    raise KeyError(
                        f"Required logical field '{req}' not found in dataset columns: {list(row.keys())}"
                    )

        raw_complexity = str(row.get(col_map["complexity"], "")) if col_map["complexity"] else ""
        norm_comp = normalize_complexity_label(raw_complexity)
        if allowed_norm and norm_comp not in allowed_norm:
            stats.complexity_dropped += 1
            continue
        stats.complexity_kept += 1

        question = str(row.get(col_map["question"] or "", "")).strip()
        sql_context = str(row.get(col_map["sql_context"] or "", "")).strip()
        gold_sql = str(row.get(col_map["sql"] or "", "")).strip()
        if not question or not sql_context or not gold_sql:
            stats.sqlite_failed += 1
            stats.sqlite_error_breakdown["empty_field"] += 1
            continue

        dedup_hash = compute_dedup_hash(sql_context, question)
        if dedup_hash in seen_hashes:
            stats.duplicates_removed += 1
            continue

        exec_res = execute_sql_in_memory(
            sql_context,
            gold_sql,
            timeout_seconds=timeout_seconds,
            read_only=True,
        )
        if not exec_res.success:
            stats.sqlite_failed += 1
            stats.sqlite_error_breakdown[exec_res.error_type or "unknown"] += 1
            continue

        if require_non_empty_result and len(exec_res.rows) == 0:
            stats.sqlite_failed += 1
            stats.sqlite_error_breakdown["empty_result"] += 1
            continue

        seen_hashes.add(dedup_hash)
        stats.sqlite_passed += 1
        stats.complexity_breakdown[raw_complexity or "unknown"] += 1

        raw_reasoning = (
            str(row.get(col_map["reasoning"], "")).strip()
            if col_map["reasoning"]
            else ""
        )
        comp_label = raw_complexity or "complex"
        reasoning = (
            build_structured_cot_reasoning(
                sql_context,
                question,
                gold_sql,
                comp_label,
                base_explanation=raw_reasoning,
            )
            if structured_cot
            else (raw_reasoning or _synthesize_reasoning(question, gold_sql, comp_label))
        )
        orig_id = str(row.get(col_map["id"], idx)) if col_map["id"] else str(idx)
        domain = str(row.get(col_map["domain"], "general")) if col_map["domain"] else "general"
        diff_score = compute_difficulty_score(gold_sql, raw_complexity, hard_norm)

        record = {
            "id": f"gretel_{orig_id}",
            "source": source_name,
            "domain": domain,
            "sql_complexity": raw_complexity or "unknown",
            "difficulty_score": diff_score,
            "question": question,
            "sql_context": sql_context,
            "gold_sql": gold_sql,
            "reasoning": reasoning,
            "dedup_hash": dedup_hash,
            "verified_row_count": len(exec_res.rows),
            "prompt": build_messages(sql_context, question),
            "messages": build_sft_messages(sql_context, question, reasoning, gold_sql),
        }
        curated.append(record)

    return curated, stats


def split_disjoint_datasets(
    records: list[dict[str, Any]],
    *,
    sft_target: int,
    grpo_target: int,
    val_target: int,
    seed: int = 42,
    hard_complexities: Iterable[str] = (
        "CTEs",
        "window functions",
        "multiple_joins",
        "subqueries",
        "set operations",
    ),
    min_hard_sft_share: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition curated records into strictly disjoint SFT, GRPO, and Val splits.

    Strategy:
    1. Deduplicate defensively by `dedup_hash` (first occurrence wins).
    2. Carve out `val_internal` first using complexity-stratified seeded sampling.
    3. Rank the remaining disjoint pool by `difficulty_score` descending (seeded tie-breaker)
       so `grpo_train` receives the hardest verified samples and `sft_train` receives the next
       disjoint pool.
    4. Assert zero hash overlap across all three splits.
    """
    unique_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rec in records:
        h = rec["dedup_hash"]
        if h not in seen:
            seen.add(h)
            unique_records.append(rec)

    n_total = len(unique_records)
    if n_total == 0:
        return [], [], []

    rng = random.Random(seed)

    # Determine actual split budgets (scale proportionally if fewer rows than targets, e.g. dry-run)
    requested_total = sft_target + grpo_target + val_target
    if n_total >= requested_total:
        n_val = val_target
        n_grpo = grpo_target
        n_sft = sft_target
    elif n_total >= 3:
        n_val = max(1, round(n_total * (val_target / requested_total)))
        n_grpo = max(1, round(n_total * (grpo_target / requested_total)))
        n_sft = max(1, n_total - n_val - n_grpo)
        while n_val + n_grpo + n_sft > n_total:
            if n_sft > 1:
                n_sft -= 1
            elif n_grpo > 1:
                n_grpo -= 1
            else:
                n_val -= 1
    else:
        # Tiny edge case (1 or 2 records)
        val_split = unique_records[:1]
        sft_split = unique_records[1:2]
        return sft_split, [], val_split

    # 1. Stratified validation sampling by complexity
    by_complexity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in unique_records:
        by_complexity[str(rec.get("sql_complexity", "unknown"))].append(rec)

    val_hashes: set[str] = set()
    val_records: list[dict[str, Any]] = []
    for comp in sorted(by_complexity.keys()):
        bucket = list(by_complexity[comp])
        rng.shuffle(bucket)
        quota = max(1, round(n_val * (len(bucket) / n_total))) if n_val >= len(by_complexity) else 0
        for rec in bucket[:quota]:
            if len(val_records) < n_val and rec["dedup_hash"] not in val_hashes:
                val_records.append(rec)
                val_hashes.add(rec["dedup_hash"])

    if len(val_records) < n_val:
        remaining_for_val = [r for r in unique_records if r["dedup_hash"] not in val_hashes]
        rng.shuffle(remaining_for_val)
        for rec in remaining_for_val[: n_val - len(val_records)]:
            val_records.append(rec)
            val_hashes.add(rec["dedup_hash"])

    # Deterministically shuffle stratified validation split so any prefix subset is balanced
    rng.shuffle(val_records)

    # 2. Remaining disjoint pool -> hardest go to GRPO, rest to SFT
    train_pool = [r for r in unique_records if r["dedup_hash"] not in val_hashes]
    # Attach deterministic tie-breaker so identical difficulty scores shuffle reproducibly
    tie_breakers = {r["dedup_hash"]: rng.random() for r in train_pool}
    train_pool.sort(
        key=lambda r: (float(r.get("difficulty_score", 0.0)), tie_breakers[r["dedup_hash"]]),
        reverse=True,
    )

    grpo_records = train_pool[:n_grpo]
    sft_pool = train_pool[n_grpo:]

    # Optionally ensure balanced hard-category representation inside SFT (preventing aggregation dominance)
    hard_norm = {normalize_complexity_label(c) for c in hard_complexities}
    if min_hard_sft_share > 0.0 and sft_pool:
        hard_sft = [r for r in sft_pool if normalize_complexity_label(str(r.get("sql_complexity"))) in hard_norm]
        easy_sft = [r for r in sft_pool if normalize_complexity_label(str(r.get("sql_complexity"))) not in hard_norm]
        rng.shuffle(hard_sft)
        rng.shuffle(easy_sft)
        desired_hard = min(len(hard_sft), round(n_sft * min_hard_sft_share))
        sft_records = hard_sft[:desired_hard] + easy_sft[: max(0, n_sft - desired_hard)]
        if len(sft_records) < n_sft:
            leftover = hard_sft[desired_hard:] + easy_sft[max(0, n_sft - desired_hard) :]
            sft_records.extend(leftover[: n_sft - len(sft_records)])
        rng.shuffle(sft_records)
    else:
        rng.shuffle(sft_pool)
        sft_records = sft_pool[:n_sft]
    rng.shuffle(grpo_records)

    # 3. Hard zero-leakage invariant check
    sft_hashes = {r["dedup_hash"] for r in sft_records}
    grpo_hashes = {r["dedup_hash"] for r in grpo_records}
    val_hash_set = {r["dedup_hash"] for r in val_records}

    if (sft_hashes & grpo_hashes) or (sft_hashes & val_hash_set) or (grpo_hashes & val_hash_set):
        raise AssertionError("Data leakage detected between train/GRPO/validation splits!")

    return sft_records, grpo_records, val_records


def spider_schema_row_to_ddl(schema_str: str, primary_keys_str: str = "") -> str:
    """Convert a `richardr1126/spider-schema` table description into executable SQLite DDL."""
    pk_map: dict[str, set[str]] = defaultdict(set)
    if primary_keys_str:
        for segment in primary_keys_str.split("|"):
            if ":" in segment:
                tbl, col = segment.split(":", 1)
                pk_map[tbl.strip().lower()].add(col.strip().lower())

    ddl_blocks: list[str] = []
    for table_part in schema_str.split("|"):
        table_part = table_part.strip()
        if ":" not in table_part:
            continue
        tbl_name, cols_part = table_part.split(":", 1)
        tbl_clean = tbl_name.strip().replace('"', "")
        if not tbl_clean:
            continue

        col_defs: list[str] = []
        seen_cols: set[str] = set()
        for raw_col in cols_part.split(","):
            raw_col = raw_col.strip()
            if not raw_col:
                continue
            m = re.match(r"^([^\(]+?)(?:\s*\(([^)]+)\))?$", raw_col)
            if not m:
                continue
            col_name = m.group(1).strip().replace('"', "")
            raw_type = (m.group(2) or "text").strip().lower()
            sql_type = _SPIDER_TYPE_MAP.get(raw_type, "TEXT")
            if not col_name or col_name.lower() in seen_cols:
                continue
            seen_cols.add(col_name.lower())
            col_defs.append(f'    "{col_name}" {sql_type}')

        if col_defs:
            pks = sorted(c for c in pk_map.get(tbl_clean.lower(), set()) if c in seen_cols)
            if pks:
                pk_cols = ", ".join(f'"{c}"' for c in pks)
                col_defs.append(f"    PRIMARY KEY ({pk_cols})")
            ddl = f'CREATE TABLE "{tbl_clean}" (\n' + ",\n".join(col_defs) + "\n);"
            ddl_blocks.append(ddl)

    return "\n\n".join(ddl_blocks)


def load_spider_schema_map(schema_repo_id: str, schema_split: str = "train") -> dict[str, str]:
    """Load Spider `db_id -> CREATE TABLE DDL` mapping from Hugging Face."""
    schema_map: dict[str, str] = {}
    try:
        ds = load_dataset(schema_repo_id, split=schema_split)
        for row in ds:
            db_id = str(row.get("db_id", "")).strip()
            schema_text = str(row.get("Schema (values (type))", "")).strip()
            pk_text = str(row.get("Primary Keys", "")).strip()
            if db_id and schema_text:
                ddl = spider_schema_row_to_ddl(schema_text, pk_text)
                if ddl:
                    schema_map[db_id] = ddl
        logger.info("Loaded %d Spider DDL schemas from %s", len(schema_map), schema_repo_id)
    except Exception as exc:
        logger.warning(
            "Could not load Spider schemas from %s (%s). Continuing with placeholder context.",
            schema_repo_id,
            exc,
        )
    return schema_map


def prepare_spider_validation(
    rows: Iterable[Mapping[str, Any]],
    schema_map: Mapping[str, str],
    *,
    source_name: str = "xlangai/spider",
    timeout_seconds: float = 2.0,
    max_rows: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Format Spider validation samples into the unified SQL-R1 JSONL evaluation contract."""
    formatted: list[dict[str, Any]] = []
    verified_count = 0
    seen_hashes: set[str] = set()

    for idx, row in enumerate(rows):
        if max_rows is not None and idx >= max_rows:
            break
        db_id = str(row.get("db_id", "unknown")).strip()
        question = str(row.get("question", "")).strip()
        gold_sql = str(row.get("query", row.get("sql", ""))).strip()
        if not question or not gold_sql:
            continue

        sql_context = schema_map.get(
            db_id,
            f"-- Schema DDL unavailable offline for Spider database: {db_id}",
        )
        dedup_hash = compute_dedup_hash(sql_context, question)
        if dedup_hash in seen_hashes:
            continue
        seen_hashes.add(dedup_hash)

        schema_exec_ok = False
        if db_id in schema_map:
            exec_res = execute_sql_in_memory(
                sql_context,
                gold_sql,
                timeout_seconds=timeout_seconds,
                read_only=True,
            )
            schema_exec_ok = exec_res.success
            if schema_exec_ok:
                verified_count += 1

        reasoning = _synthesize_reasoning(question, gold_sql, "spider_validation")
        formatted.append(
            {
                "id": f"spider_{idx}_{db_id}",
                "source": source_name,
                "domain": db_id,
                "db_id": db_id,
                "sql_complexity": "spider_validation",
                "difficulty_score": compute_difficulty_score(gold_sql, "spider_validation", set()),
                "question": question,
                "sql_context": sql_context,
                "gold_sql": gold_sql,
                "reasoning": reasoning,
                "dedup_hash": dedup_hash,
                "schema_executable": schema_exec_ok,
                "prompt": build_messages(sql_context, question),
            }
        )
    return formatted, verified_count


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a list of dictionaries to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dictionaries."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def push_splits_to_hub(
    *,
    sft_records: list[dict[str, Any]],
    grpo_records: list[dict[str, Any]],
    val_internal_records: list[dict[str, Any]],
    val_spider_records: list[dict[str, Any]],
    repo_id: str,
    private: bool = False,
) -> None:
    """Upload curated splits to Hugging Face Hub as a DatasetDict."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required for --push-to-hub.")

    splits_dict: dict[str, Dataset] = {}
    if sft_records:
        splits_dict["sft_train"] = Dataset.from_list(sft_records)
    if grpo_records:
        splits_dict["grpo_train"] = Dataset.from_list(grpo_records)
    if val_internal_records:
        splits_dict["val_internal"] = Dataset.from_list(val_internal_records)
    if val_spider_records:
        splits_dict["val_spider"] = Dataset.from_list(val_spider_records)

    dataset_dict = DatasetDict(splits_dict)
    logger.info("Pushing curated DatasetDict (%s) to %s", list(splits_dict.keys()), repo_id)
    dataset_dict.push_to_hub(repo_id, token=token, private=private)
    logger.info("Successfully pushed dataset to https://huggingface.co/datasets/%s", repo_id)


def run_data_prep(
    config_path: Path,
    *,
    dry_run: bool = False,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
) -> CurationStats:
    """Execute the full end-to-end dataset curation pipeline."""
    load_dotenv()
    cfg = load_yaml_config(config_path)

    seed = int(cfg.get("seed", 42))
    primary_cfg = cfg["primary_dataset"]
    bird_cfg = cfg.get("bird_dataset", {})
    reasoning_cfg = cfg.get("reasoning", {})
    spider_cfg = cfg["external_benchmark"]
    splits_cfg = cfg["splits"]
    out_cfg = cfg["output"]
    hub_cfg = cfg.get("hub", {})

    structured_cot = bool(reasoning_cfg.get("structured_cot", True))
    max_rows = int(splits_cfg.get("dry_run_max_rows", 150)) if dry_run else None
    use_streaming = dry_run

    logger.info(
        "Loading primary dataset %s (split=%s, streaming=%s, max_rows=%s, structured_cot=%s)",
        primary_cfg["repo_id"],
        primary_cfg["split"],
        use_streaming,
        max_rows,
        structured_cot,
    )
    primary_ds = load_dataset(
        primary_cfg["repo_id"],
        split=primary_cfg["split"],
        streaming=use_streaming,
    )

    curated, stats = curate_primary_records(
        primary_ds,
        allowed_complexities=primary_cfg["allowed_complexities"],
        hard_complexities=primary_cfg["hard_complexities"],
        source_name=primary_cfg["repo_id"],
        timeout_seconds=float(primary_cfg.get("sqlite_timeout_seconds", 2.0)),
        require_non_empty_result=bool(primary_cfg.get("require_non_empty_result", False)),
        structured_cot=structured_cot,
        max_raw_rows=max_rows,
        show_progress=True,
    )

    # Optionally mix realistic enterprise multi-table BIRD-SQL queries (with business evidence hints)
    if bool(bird_cfg.get("enabled", False)):
        bird_max = (
            int(bird_cfg.get("dry_run_max_rows", 50))
            if dry_run
            else int(bird_cfg.get("max_samples", 1500))
        )
        try:
            logger.info(
                "Loading BIRD-SQL dataset %s (split=%s, max_rows=%d)",
                bird_cfg["repo_id"],
                bird_cfg.get("split", "train"),
                bird_max,
            )
            bird_ds = load_dataset(
                bird_cfg["repo_id"],
                split=bird_cfg.get("split", "train"),
                streaming=True,
            )
            seen_hashes = {r["dedup_hash"] for r in curated}
            bird_curated, bird_scanned, bird_passed = curate_bird_records(
                bird_ds,
                allowed_complexities=primary_cfg["allowed_complexities"],
                hard_complexities=primary_cfg["hard_complexities"],
                seen_hashes=seen_hashes,
                source_name=bird_cfg["repo_id"],
                timeout_seconds=float(primary_cfg.get("sqlite_timeout_seconds", 2.0)),
                structured_cot=structured_cot,
                max_raw_rows=bird_max,
            )
            stats.bird_scanned = bird_scanned
            stats.bird_passed = bird_passed
            curated.extend(bird_curated)
            for rec in bird_curated:
                stats.complexity_breakdown[rec["sql_complexity"]] += 1
            logger.info(
                "BIRD-SQL curated: %d / %d SQLite-verified rows merged.",
                bird_passed,
                bird_scanned,
            )
        except Exception as exc:
            logger.warning("BIRD-SQL mixing skipped due to load error: %s", exc)

    sft_records, grpo_records, val_internal_records = split_disjoint_datasets(
        curated,
        sft_target=int(splits_cfg["sft_train_size"]),
        grpo_target=int(splits_cfg["grpo_train_size"]),
        val_target=int(splits_cfg["val_internal_size"]),
        seed=seed,
        hard_complexities=primary_cfg["hard_complexities"],
        min_hard_sft_share=float(splits_cfg.get("min_hard_sft_share", 0.0)),
    )

    # Prepare external Spider validation benchmark
    spider_max = max_rows if dry_run else int(spider_cfg.get("max_samples", 1034))
    schema_map = load_spider_schema_map(
        spider_cfg["schema_repo_id"],
        spider_cfg.get("schema_split", "train"),
    )
    logger.info(
        "Loading external benchmark %s (split=%s, max_rows=%s)",
        spider_cfg["repo_id"],
        spider_cfg["split"],
        spider_max,
    )
    spider_ds = load_dataset(
        spider_cfg["repo_id"],
        split=spider_cfg["split"],
        streaming=use_streaming,
    )
    val_spider_records, spider_verified = prepare_spider_validation(
        spider_ds,
        schema_map,
        source_name=spider_cfg["repo_id"],
        timeout_seconds=float(primary_cfg.get("sqlite_timeout_seconds", 2.0)),
        max_rows=spider_max,
    )

    stats.split_counts = {
        "sft_train": len(sft_records),
        "grpo_train": len(grpo_records),
        "val_internal": len(val_internal_records),
        "val_spider": len(val_spider_records),
    }
    stats.spider_count = len(val_spider_records)
    stats.spider_schema_verified = spider_verified

    processed_dir = Path(out_cfg["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(processed_dir / out_cfg["sft_filename"], sft_records)
    write_jsonl(processed_dir / out_cfg["grpo_filename"], grpo_records)
    write_jsonl(processed_dir / out_cfg["val_internal_filename"], val_internal_records)
    write_jsonl(processed_dir / out_cfg["val_spider_filename"], val_spider_records)

    stats_path = processed_dir / out_cfg.get("stats_filename", "curation_stats.json")
    stats_path.write_text(json.dumps(stats.to_dict(), indent=2), encoding="utf-8")

    logger.info("========== CURATION SUMMARY ==========")
    logger.info("Raw scanned rows        : %d", stats.raw_scanned)
    logger.info("Complexity filter kept  : %d (dropped: %d)", stats.complexity_kept, stats.complexity_dropped)
    logger.info(
        "SQLite execution passed : %d / %d (%.2f%%)",
        stats.sqlite_passed,
        stats.complexity_kept,
        stats.sqlite_pass_rate * 100.0,
    )
    logger.info("SQLite failure breakdown: %s", dict(stats.sqlite_error_breakdown))
    logger.info("Duplicates removed      : %d", stats.duplicates_removed)
    logger.info("Complexity distribution : %s", dict(stats.complexity_breakdown))
    logger.info("Final zero-leakage split: %s", stats.split_counts)
    logger.info(
        "BIRD-SQL mixed rows     : %d / %d SQLite-verified",
        stats.bird_passed,
        stats.bird_scanned,
    )
    logger.info(
        "Spider validation       : %d rows (%d schema-executable)",
        stats.spider_count,
        stats.spider_schema_verified,
    )
    logger.info("Artifacts written to    : %s", processed_dir.resolve())

    if push_to_hub:
        prefix = os.environ.get("HF_REPO_PREFIX", "").strip()
        target_repo = hub_repo_id or (
            f"{prefix}/{hub_cfg.get('dataset_repo_suffix', 'sql-r1-7b-dataset')}"
            if prefix
            else ""
        )
        if not target_repo:
            raise ValueError(
                "Specify --hub-repo-id or set HF_REPO_PREFIX in .env when using --push-to-hub."
            )
        push_splits_to_hub(
            sft_records=sft_records,
            grpo_records=grpo_records,
            val_internal_records=val_internal_records,
            val_spider_records=val_spider_records,
            repo_id=target_repo,
            private=bool(hub_cfg.get("private", False)),
        )

    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Curate SQLite-verified, zero-leakage Text-to-SQL datasets for SQL-R1-7B."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data_config.yaml"),
        help="Path to YAML dataset configuration file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Process only the first 150 rows via streaming for fast local verification.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push the curated splits to Hugging Face Hub.",
    )
    parser.add_argument(
        "--hub-repo-id",
        type=str,
        default=None,
        help="Explicit Hugging Face dataset repo ID (overrides HF_REPO_PREFIX).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    args = parse_args(argv)
    run_data_prep(
        args.config,
        dry_run=args.dry_run,
        push_to_hub=args.push_to_hub,
        hub_repo_id=args.hub_repo_id,
    )


if __name__ == "__main__":
    main()
