"""Unit tests for dataset curation, deduplication, difficulty ranking, and zero-leakage splits."""

from __future__ import annotations

from sql_r1.data_prep import (
    build_structured_cot_reasoning,
    compute_dedup_hash,
    curate_bird_records,
    curate_primary_records,
    infer_sql_complexity,
    prepare_spider_validation,
    rejection_sample_cot,
    spider_schema_row_to_ddl,
    split_disjoint_datasets,
)
from sql_r1.eval_benchmark import GenerationOutput, InferenceBackend
from sql_r1.prompts import build_sft_completion


def _make_mock_gretel_rows() -> list[dict[str, str]]:
    base_ctx = (
        "CREATE TABLE dept (id INT, name TEXT); "
        "CREATE TABLE emp (id INT, dept_id INT, salary REAL); "
        "INSERT INTO dept VALUES (1, 'Eng'), (2, 'Ops'); "
        "INSERT INTO emp VALUES (1, 1, 100.0), (2, 1, 120.0), (3, 2, 90.0);"
    )
    rows: list[dict[str, str]] = [
        # 1. Dropped: too easy ('basic SQL')
        {
            "id": "drop_easy",
            "domain": "hr",
            "sql_complexity": "basic SQL",
            "sql_prompt": "List all departments.",
            "sql_context": base_ctx,
            "sql": "SELECT name FROM dept;",
            "sql_explanation": "Selects all names from dept.",
        },
        # 2. Dropped: invalid SQLite syntax
        {
            "id": "drop_broken_sql",
            "domain": "hr",
            "sql_complexity": "aggregation",
            "sql_prompt": "Average salary broken syntax.",
            "sql_context": base_ctx,
            "sql": "SELECT AVG(salary) FROMM emp;",
            "sql_explanation": "Broken query.",
        },
        # 3. Dropped: non-SELECT write query
        {
            "id": "drop_write",
            "domain": "hr",
            "sql_complexity": "subqueries",
            "sql_prompt": "Delete low salaries.",
            "sql_context": base_ctx,
            "sql": "DELETE FROM emp WHERE salary < 100;",
            "sql_explanation": "Deletes rows.",
        },
    ]

    # Add 12 distinct valid medium/hard queries + 2 exact/whitespace duplicates
    specs = [
        ("c1", "CTEs", "WITH s AS (SELECT dept_id, AVG(salary) AS a FROM emp GROUP BY dept_id) SELECT * FROM s;", "CTE avg salary"),
        ("c2", "window functions", "SELECT id, RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) FROM emp;", "Rank employees"),
        ("c3", "multiple_joins", "SELECT d.name, e.salary FROM dept d JOIN emp e ON d.id = e.dept_id JOIN dept d2 ON d.id = d2.id;", "Multi join dept"),
        ("c4", "subqueries", "SELECT id FROM emp WHERE salary > (SELECT AVG(salary) FROM emp);", "Above avg salary"),
        ("c5", "set operations", "SELECT id FROM dept UNION SELECT dept_id FROM emp;", "Union dept ids"),
        ("c6", "aggregation", "SELECT dept_id, SUM(salary) FROM emp GROUP BY dept_id;", "Sum salary by dept"),
        ("c7", "aggregation", "SELECT dept_id, MAX(salary) FROM emp GROUP BY dept_id;", "Max salary by dept"),
        ("c8", "aggregation", "SELECT dept_id, MIN(salary) FROM emp GROUP BY dept_id;", "Min salary by dept"),
        ("c9", "aggregation", "SELECT dept_id, COUNT(*) FROM emp GROUP BY dept_id;", "Count emp by dept"),
        ("c10", "subqueries", "SELECT name FROM dept WHERE id IN (SELECT dept_id FROM emp WHERE salary >= 100);", "High pay depts"),
        ("c11", "window functions", "SELECT id, SUM(salary) OVER (ORDER BY id) FROM emp;", "Running total salary"),
        ("c12", "CTEs", "WITH hi AS (SELECT * FROM emp WHERE salary > 95) SELECT COUNT(*) FROM hi;", "CTE high earners"),
    ]
    for sid, comp, sql, q in specs:
        rows.append(
            {
                "id": sid,
                "domain": "hr",
                "sql_complexity": comp,
                "sql_prompt": q,
                "sql_context": base_ctx,
                "sql": sql,
                "sql_explanation": f"Explanation for {q}",
            }
        )

    # Whitespace/casing duplicate of c1 (must be deduplicated!)
    rows.append(
        {
            "id": "dup_c1",
            "domain": "hr",
            "sql_complexity": "CTEs",
            "sql_prompt": "  CTE   AVG SALARY?  ",
            "sql_context": "  " + base_ctx.replace("  ", " ").upper(),
            "sql": "SELECT 1;",
            "sql_explanation": "Duplicate row.",
        }
    )
    return rows


def test_dedup_hash_normalizes_case_whitespace_and_punctuation() -> None:
    h1 = compute_dedup_hash("CREATE TABLE t (id INT);", "What is the total count?")
    h2 = compute_dedup_hash("  create   table t (id int)  ", "what is the total count ")
    h3 = compute_dedup_hash("CREATE TABLE t (id INT);", "What is the average value?")
    assert h1 == h2
    assert h1 != h3


def test_curation_filters_verifies_and_deduplicates() -> None:
    rows = _make_mock_gretel_rows()
    curated, stats = curate_primary_records(
        rows,
        allowed_complexities=[
            "multiple_joins",
            "subqueries",
            "aggregation",
            "window functions",
            "CTEs",
            "set operations",
        ],
        hard_complexities=["CTEs", "window functions", "multiple_joins", "subqueries"],
    )

    assert stats.raw_scanned == len(rows)
    assert stats.complexity_dropped == 1  # 'basic SQL'
    assert stats.sqlite_failed == 2  # syntax error + DELETE write query
    assert stats.duplicates_removed == 1  # dup_c1
    assert stats.sqlite_passed == 12
    assert len(curated) == 12
    assert len({r["dedup_hash"] for r in curated}) == 12


def test_split_disjoint_zero_leakage_and_deterministic() -> None:
    rows = _make_mock_gretel_rows()
    curated, _ = curate_primary_records(
        rows,
        allowed_complexities=[
            "multiple_joins",
            "subqueries",
            "aggregation",
            "window functions",
            "CTEs",
            "set operations",
        ],
        hard_complexities=["CTEs", "window functions", "multiple_joins", "subqueries"],
    )

    sft_1, grpo_1, val_1 = split_disjoint_datasets(
        curated, sft_target=6, grpo_target=4, val_target=2, seed=42
    )
    sft_2, grpo_2, val_2 = split_disjoint_datasets(
        curated, sft_target=6, grpo_target=4, val_target=2, seed=42
    )

    # Exact determinism with fixed seed
    assert [r["id"] for r in sft_1] == [r["id"] for r in sft_2]
    assert [r["id"] for r in grpo_1] == [r["id"] for r in grpo_2]
    assert [r["id"] for r in val_1] == [r["id"] for r in val_2]

    # Exact split sizes
    assert len(sft_1) == 6
    assert len(grpo_1) == 4
    assert len(val_1) == 2

    # Strict zero leakage across all splits
    h_sft = {r["dedup_hash"] for r in sft_1}
    h_grpo = {r["dedup_hash"] for r in grpo_1}
    h_val = {r["dedup_hash"] for r in val_1}
    assert not (h_sft & h_grpo)
    assert not (h_sft & h_val)
    assert not (h_grpo & h_val)

    # GRPO average difficulty should be >= SFT average difficulty
    avg_grpo_diff = sum(r["difficulty_score"] for r in grpo_1) / len(grpo_1)
    avg_sft_diff = sum(r["difficulty_score"] for r in sft_1) / len(sft_1)
    assert avg_grpo_diff >= avg_sft_diff


def test_spider_schema_conversion_and_formatting() -> None:
    ddl = spider_schema_row_to_ddl(
        "singer : Singer_ID (number) , Name (text) , Age (number) | concert : Concert_ID (number) , Year (number)",
        "singer : Singer_ID | concert : Concert_ID",
    )
    assert 'CREATE TABLE "singer"' in ddl
    assert 'CREATE TABLE "concert"' in ddl

    spider_rows = [
        {
            "db_id": "concert_singer",
            "question": "How many singers are older than 30?",
            "query": "SELECT COUNT(*) FROM singer WHERE Age > 30",
        }
    ]
    formatted, verified = prepare_spider_validation(
        spider_rows,
        {"concert_singer": ddl},
    )
    assert len(formatted) == 1
    assert verified == 1
    assert formatted[0]["schema_executable"] is True
    assert len(formatted[0]["prompt"]) == 2


def test_structured_cot_and_bird_curation_with_dedup() -> None:
    schema = (
        "CREATE TABLE publisher (id INTEGER PRIMARY KEY, publisher_name TEXT);\n"
        "CREATE TABLE game (id INTEGER PRIMARY KEY, publisher_id INTEGER, sales REAL);"
    )
    sql = (
        "WITH top_pub AS (SELECT publisher_id, SUM(sales) AS total_s FROM game GROUP BY publisher_id) "
        "SELECT p.publisher_name, RANK() OVER (ORDER BY t.total_s DESC) "
        "FROM publisher p JOIN top_pub t ON p.id = t.publisher_id;"
    )
    assert infer_sql_complexity(sql) == "CTEs"
    cot = build_structured_cot_reasoning(schema, "Rank publishers by total sales.", sql, "CTEs")
    assert "1. Schema & Tables:" in cot
    assert "2. Query Structure:" in cot
    assert "3. Logic & Operations:" in cot
    assert "4. Target Output:" in cot

    bird_rows = [
        {
            "db_id": "video_games",
            "question": "Rank publishers by total sales.",
            "evidence": "total sales refers to SUM(sales)",
            "SQL": sql,
            "schema": schema,
        },
        # Invalid syntax BIRD row must be filtered out
        {
            "db_id": "video_games",
            "question": "Broken BIRD query",
            "evidence": "",
            "SQL": "SELECT FROMM game;",
            "schema": schema,
        },
    ]
    seen: set[str] = set()
    curated, scanned, passed = curate_bird_records(
        bird_rows,
        allowed_complexities=["CTEs", "window functions", "subqueries", "multiple_joins", "aggregation"],
        hard_complexities=["CTEs", "window functions", "subqueries", "multiple_joins"],
        seen_hashes=seen,
    )
    assert scanned == 2
    assert passed == 1
    assert "Business Evidence:" in curated[0]["question"]
    assert "1. Schema & Tables:" in curated[0]["reasoning"]


def test_rejection_sample_cot_keeps_only_verified_execution_matches() -> None:
    ctx = "CREATE TABLE emp (id INT, sal REAL); INSERT INTO emp VALUES (1, 100.0), (2, 200.0);"
    gold = "SELECT AVG(sal) FROM emp;"

    class _StubSampler(InferenceBackend):
        def __init__(self) -> None:
            super().__init__(model_name="stub-sampler")

        def generate(self, messages, sample):
            return self.generate_candidates(messages, sample, n=1)[0]

        def generate_candidates(self, messages, sample, *, n=1, vote_temperature=0.7):
            cands = [
                # Wrong SQL
                build_sft_completion(
                    "Step 1: Inspect emp table. Step 2: Compute wrong sum instead of average.",
                    "SELECT SUM(sal) FROM emp;",
                ),
                # Verified exact match with multi-step reasoning
                build_sft_completion(
                    "Step 1: Inspect emp table with column sal. Step 2: Compute exact AVG(sal) in SQLite.",
                    "SELECT AVG(sal) AS avg_salary FROM emp;",
                ),
            ]
            return [
                GenerationOutput(text=t, latency_ms=1.0, input_tokens=10, output_tokens=20, model_name="stub")
                for t in cands[:n]
            ]

    records = [
        {
            "id": "r1",
            "question": "Average employee salary?",
            "sql_context": ctx,
            "gold_sql": gold,
            "reasoning": "Short",
        }
    ]
    upgraded = rejection_sample_cot(_StubSampler(), records, candidates_per_sample=2)
    assert len(upgraded) == 1
    assert upgraded[0]["rejection_sampled"] is True
    assert "Step 1: Inspect emp table with column sal" in upgraded[0]["reasoning"]
