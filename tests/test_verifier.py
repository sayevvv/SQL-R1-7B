"""Comprehensive unit tests for the deterministic SQLite verifier and GRPO rewards."""

from __future__ import annotations

import time

import pytest

from sql_r1.prompts import build_sft_completion
from sql_r1.verifier import (
    compare_execution_results,
    compute_detailed_rewards,
    correctness_reward_func,
    detect_schema_hallucinations,
    execute_sql_in_memory,
    execution_reward_func,
    extract_schema_from_context,
    format_reward_func,
    has_top_level_order_by,
    schema_hallucination_penalty_func,
    validate_sql_safety,
)

SAMPLE_SCHEMA_AND_DATA = """
CREATE TABLE departments (
    dept_id INTEGER PRIMARY KEY,
    dept_name TEXT NOT NULL,
    budget REAL
);

CREATE TABLE employees (
    emp_id INTEGER PRIMARY KEY,
    emp_name TEXT NOT NULL,
    dept_id INTEGER,
    salary REAL,
    bonus REAL,
    FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
);

INSERT INTO departments VALUES (1, 'Engineering', 500000.0);
INSERT INTO departments VALUES (2, 'Analytics', 300000.0);
INSERT INTO departments VALUES (3, 'Operations', 200000.0);

INSERT INTO employees VALUES (101, 'Alice', 1, 120000.0, 15000.0);
INSERT INTO employees VALUES (102, 'Bob', 1, 100000.0, NULL);
INSERT INTO employees VALUES (103, 'Carol', 2, 110000.0, 10000.0);
INSERT INTO employees VALUES (104, 'Dave', 2, 90000.0, 5000.0);
INSERT INTO employees VALUES (105, 'Eve', 3, 80000.0, NULL);
"""


def test_complex_cte_and_window_query_executes_and_matches() -> None:
    gold_sql = """
    WITH dept_stats AS (
        SELECT
            d.dept_name,
            AVG(e.salary) AS avg_salary
        FROM departments d
        JOIN employees e ON d.dept_id = e.dept_id
        GROUP BY d.dept_name
    )
    SELECT
        dept_name,
        avg_salary,
        RANK() OVER (ORDER BY avg_salary DESC) AS salary_rank
    FROM dept_stats
    ORDER BY salary_rank ASC, dept_name ASC;
    """
    res = execute_sql_in_memory(SAMPLE_SCHEMA_AND_DATA, gold_sql)
    assert res.success is True
    assert res.rows == [
        ("Engineering", 110000.0, 1),
        ("Analytics", 100000.0, 2),
        ("Operations", 80000.0, 3),
    ]
    report = detect_schema_hallucinations(gold_sql, SAMPLE_SCHEMA_AND_DATA)
    assert report.has_hallucination is False


def test_different_sql_styles_produce_equivalent_results() -> None:
    gold_sql = (
        "SELECT d.dept_name, COUNT(e.emp_id) "
        "FROM departments d INNER JOIN employees e ON d.dept_id = e.dept_id "
        "GROUP BY d.dept_name"
    )
    pred_sql = (
        "WITH joined AS ("
        "  SELECT departments.dept_name AS dname, employees.emp_id AS eid "
        "  FROM employees LEFT JOIN departments ON employees.dept_id = departments.dept_id"
        ") "
        "SELECT dname, COUNT(*) FROM joined GROUP BY dname"
    )
    gold_res = execute_sql_in_memory(SAMPLE_SCHEMA_AND_DATA, gold_sql)
    pred_res = execute_sql_in_memory(SAMPLE_SCHEMA_AND_DATA, pred_sql)
    assert gold_res.success and pred_res.success
    assert compare_execution_results(pred_res.rows, gold_res.rows, gold_sql=gold_sql) is True


def test_order_by_sensitivity_enforced_only_at_top_level() -> None:
    gold_rows = [("Engineering", 110000), ("Analytics", 100000)]
    reversed_rows = [("Analytics", 100000), ("Engineering", 110000)]

    sql_with_order = "SELECT dept_name, salary FROM employees ORDER BY salary DESC"
    sql_without_order = "SELECT dept_name, salary FROM employees"
    sql_window_order_only = (
        "SELECT emp_name, ROW_NUMBER() OVER (ORDER BY salary DESC) AS rn FROM employees"
    )

    assert has_top_level_order_by(sql_with_order) is True
    assert has_top_level_order_by(sql_without_order) is False
    assert has_top_level_order_by(sql_window_order_only) is False

    # Top-level ORDER BY must fail on reversed rows
    assert compare_execution_results(reversed_rows, gold_rows, gold_sql=sql_with_order) is False
    # No top-level ORDER BY must pass as unordered multiset
    assert compare_execution_results(reversed_rows, gold_rows, gold_sql=sql_without_order) is True
    assert (
        compare_execution_results(reversed_rows, gold_rows, gold_sql=sql_window_order_only) is True
    )


def test_float_precision_tolerance_and_int_float_unification() -> None:
    gold_rows = [("A", 10, 3.14159), ("B", 20.0, 1.000051)]
    pred_within_tol = [("B", 20, 1.000049), ("A", 10.0, 3.14154)]
    pred_outside_tol = [("B", 20, 1.0005), ("A", 10.0, 3.14159)]

    assert compare_execution_results(pred_within_tol, gold_rows, float_tol=1e-4) is True
    assert compare_execution_results(pred_outside_tol, gold_rows, float_tol=1e-4) is False


def test_null_handling_and_multiset_duplicate_counts() -> None:
    gold_rows = [("Bob", None), ("Eve", None), ("Alice", 15000.0)]
    pred_same = [("Eve", None), ("Alice", 15000), ("Bob", None)]
    pred_wrong_null = [("Eve", 0.0), ("Alice", 15000), ("Bob", None)]
    pred_wrong_dup = [("Bob", None), ("Bob", None), ("Alice", 15000.0)]

    assert compare_execution_results(pred_same, gold_rows) is True
    assert compare_execution_results(pred_wrong_null, gold_rows) is False
    assert compare_execution_results(pred_wrong_dup, gold_rows) is False


def test_syntax_error_handled_cleanly() -> None:
    bad_sql = "SELECT emp_name FROMM employees WHERE salary >"
    res = execute_sql_in_memory(SAMPLE_SCHEMA_AND_DATA, bad_sql)
    assert res.success is False
    assert res.error_type == "syntax"
    assert res.timed_out is False


def test_infinite_recursive_cte_triggers_timeout_quickly() -> None:
    infinite_sql = (
        "WITH RECURSIVE loop(n) AS ("
        "  SELECT 1 UNION ALL SELECT n + 1 FROM loop"
        ") SELECT SUM(n) FROM loop;"
    )
    t0 = time.monotonic()
    res = execute_sql_in_memory("", infinite_sql, timeout_seconds=0.25, progress_steps=500)
    elapsed = time.monotonic() - t0
    assert res.success is False
    assert res.timed_out is True
    assert res.error_type == "timeout"
    assert elapsed < 1.5


@pytest.mark.parametrize(
    "dangerous_sql",
    [
        "ATTACH DATABASE '/tmp/pwn.db' AS pwn;",
        "DETACH DATABASE main;",
        "PRAGMA table_info(employees);",
        "VACUUM;",
        "SELECT load_extension('/tmp/evil.so');",
        "SELECT readfile('/etc/passwd');",
        "SELECT 1; DROP TABLE employees;",
        "DELETE FROM employees WHERE emp_id = 101;",
    ],
)
def test_security_filter_blocks_dangerous_queries(dangerous_sql: str) -> None:
    is_safe, reason = validate_sql_safety(dangerous_sql, read_only=True)
    assert is_safe is False
    assert reason is not None

    res = execute_sql_in_memory(SAMPLE_SCHEMA_AND_DATA, dangerous_sql)
    assert res.success is False
    assert res.error_type == "security"


def test_benign_string_literal_containing_keyword_is_allowed() -> None:
    sql = "SELECT emp_name FROM employees WHERE emp_name != 'ATTACH PRAGMA DROP';"
    res = execute_sql_in_memory(SAMPLE_SCHEMA_AND_DATA, sql)
    assert res.success is True
    assert len(res.rows) == 5


def test_schema_extraction_and_table_column_hallucinations() -> None:
    schema = extract_schema_from_context(SAMPLE_SCHEMA_AND_DATA)
    assert schema.tables == frozenset({"departments", "employees"})
    assert "salary" in schema.table_columns["employees"]
    assert "budget" in schema.table_columns["departments"]

    bad_table_sql = "SELECT * FROM ghost_table;"
    r1 = detect_schema_hallucinations(bad_table_sql, SAMPLE_SCHEMA_AND_DATA)
    assert r1.has_hallucination is True
    assert "ghost_table" in r1.hallucinated_tables

    bad_col_sql = "SELECT e.emp_name, e.nonexistent_col FROM employees e;"
    r2 = detect_schema_hallucinations(bad_col_sql, SAMPLE_SCHEMA_AND_DATA)
    assert r2.has_hallucination is True
    assert "e.nonexistent_col" in r2.hallucinated_columns

    wrong_table_col_sql = "SELECT d.salary FROM departments d;"
    r3 = detect_schema_hallucinations(wrong_table_col_sql, SAMPLE_SCHEMA_AND_DATA)
    assert r3.has_hallucination is True
    assert "d.salary" in r3.hallucinated_columns

    bare_bad_col_sql = "SELECT nonexistent_bare_col FROM employees;"
    r4 = detect_schema_hallucinations(bare_bad_col_sql, SAMPLE_SCHEMA_AND_DATA)
    assert r4.has_hallucination is True
    assert "nonexistent_bare_col" in r4.hallucinated_columns


def test_grpo_modular_reward_functions_end_to_end() -> None:
    gold_sql = "SELECT emp_name FROM employees WHERE bonus IS NULL ORDER BY emp_name;"
    perfect_comp = build_sft_completion(
        "Filter employees whose bonus is NULL and sort by name.",
        gold_sql,
    )
    wrong_result_comp = build_sft_completion(
        "Filter employees with positive bonus.",
        "SELECT emp_name FROM employees WHERE bonus IS NOT NULL ORDER BY emp_name;",
    )
    hallucinated_comp = build_sft_completion(
        "Select imaginary column.",
        "SELECT fake_col FROM fake_table;",
    )
    broken_xml_comp = "SELECT emp_name FROM employees WHERE bonus IS NULL;"
    security_comp = build_sft_completion("Attach db.", "ATTACH DATABASE ':memory:' AS x;")

    completions = [
        [{"role": "assistant", "content": perfect_comp}],
        wrong_result_comp,
        hallucinated_comp,
        broken_xml_comp,
        security_comp,
    ]
    contexts = [SAMPLE_SCHEMA_AND_DATA] * len(completions)
    golds = [gold_sql] * len(completions)

    fmt = format_reward_func(completions)
    exe = execution_reward_func(completions, sql_context=contexts)
    cor = correctness_reward_func(completions, sql_context=contexts, gold_sql=golds)
    pen = schema_hallucination_penalty_func(completions, sql_context=contexts)

    assert fmt == [0.5, 0.5, 0.5, 0.0, 0.5]
    assert exe == [0.5, 0.5, 0.0, 0.0, -0.5]
    assert cor == [2.0, 0.0, 0.0, 0.0, 0.0]
    assert pen[0] == 0.0
    assert pen[1] == 0.0
    assert pen[2] < 0.0  # hallucinated table + column penalty
    assert pen[3] == 0.0  # no SQL extracted

    detailed = compute_detailed_rewards(perfect_comp, SAMPLE_SCHEMA_AND_DATA, gold_sql)
    assert detailed.is_correct is True
    assert detailed.total_reward == pytest.approx(3.0)
    assert detailed.schema_hallucination_penalty == 0.0
