"""Deterministic in-memory SQLite execution verifier and modular GRPO reward functions."""

from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sql_r1.prompts import ParsedResponse, extract_completion_text, parse_model_response

DEFAULT_TIMEOUT_SECONDS = 2.0
DEFAULT_PROGRESS_STEPS = 1000
DEFAULT_FLOAT_TOLERANCE = 1e-4
DEFAULT_MAX_ROWS = 10_000

_FORBIDDEN_KEYWORDS_RE = re.compile(
    r"\b(?:ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|LOAD_EXTENSION|SAVEPOINT|RELEASE)\b",
    re.IGNORECASE,
)
_FORBIDDEN_FUNCTIONS_RE = re.compile(
    r"\b(?:load_extension|readfile|writefile|edit|fts3_tokenizer)\s*\(",
    re.IGNORECASE,
)
_WRITE_KEYWORDS_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|BEGIN|COMMIT|ROLLBACK)\b",
    re.IGNORECASE,
)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_SINGLE_STRING_RE = re.compile(r"'(?:''|[^'])*'")

_SQL_KEYWORDS: frozenset[str] = frozenset(
    {
        "abort", "action", "add", "after", "all", "alter", "always", "analyze", "and",
        "as", "asc", "attach", "autoincrement", "before", "begin", "between", "by",
        "cascade", "case", "cast", "check", "collate", "column", "commit", "conflict",
        "constraint", "create", "cross", "current", "current_date", "current_time",
        "current_timestamp", "database", "default", "deferrable", "deferred", "delete",
        "desc", "detach", "distinct", "do", "drop", "each", "else", "end", "escape",
        "except", "exclude", "exclusive", "exists", "explain", "fail", "false", "filter",
        "first", "following", "for", "foreign", "from", "full", "generated", "glob",
        "group", "groups", "having", "if", "ignore", "immediate", "in", "index",
        "indexed", "initially", "inner", "insert", "instead", "intersect", "into", "is",
        "isnull", "join", "key", "last", "left", "like", "limit", "match", "materialized",
        "natural", "no", "not", "nothing", "notnull", "null", "nulls", "of", "offset",
        "on", "or", "order", "others", "outer", "over", "partition", "plan", "pragma",
        "preceding", "primary", "query", "raise", "range", "recursive", "references",
        "regexp", "reindex", "release", "rename", "replace", "restrict", "returning",
        "right", "rollback", "row", "rows", "savepoint", "select", "set", "table",
        "temp", "temporary", "then", "ties", "to", "transaction", "trigger", "true",
        "unbounded", "union", "unique", "update", "using", "vacuum", "values", "view",
        "virtual", "when", "where", "window", "with", "without",
        # SQL types used in CAST(...)
        "int", "integer", "real", "float", "double", "numeric", "decimal", "text",
        "varchar", "char", "blob", "boolean", "date", "datetime", "timestamp",
        # SQLite built-in scalar, aggregate, date, and window functions
        "abs", "avg", "changes", "coalesce", "concat", "concat_ws", "count",
        "cume_dist", "dense_rank", "first_value", "format", "group_concat",
        "hex", "ifnull", "iif", "instr", "json", "json_array", "json_extract",
        "json_object", "julianday", "lag", "last_value", "lead", "length",
        "likelihood", "likely", "lower", "ltrim", "max", "min", "nth_value", "ntile",
        "nullif", "octet_length", "percent_rank", "printf", "quote", "random",
        "randomblob", "rank", "round", "row_number", "rtrim", "sign",
        "soundex", "sqlite_version", "strftime", "substr", "substring", "sum", "time",
        "timediff", "total", "trim", "typeof", "unhex", "unicode", "unixepoch",
        "unlikely", "upper", "zeroblob",
        # Common time modifiers
        "day", "days", "month", "months", "year", "years", "hour", "hours", "minute",
        "minutes", "second", "seconds", "week", "weeks",
    }
)


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of running a SQL query against an in-memory SQLite context."""

    success: bool
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error_type: str | None = None  # "security" | "timeout" | "syntax" | "context_error" | "runtime"
    error_message: str | None = None
    execution_time_ms: float = 0.0
    timed_out: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class SchemaInfo:
    """Normalized (lowercased) schema extracted from a SQLite DDL context."""

    tables: frozenset[str]
    table_columns: dict[str, frozenset[str]]
    all_columns: frozenset[str]


@dataclass(frozen=True)
class SQLReferences:
    """Tables, CTEs, aliases, and column references statically extracted from a SQL query."""

    tables: frozenset[str]
    cte_names: frozenset[str]
    aliases: dict[str, str]
    select_aliases: frozenset[str]
    qualified_columns: list[tuple[str, str]]
    unqualified_columns: list[str]


@dataclass(frozen=True)
class HallucinationReport:
    """Detected table and column hallucinations against a schema."""

    hallucinated_tables: list[str]
    hallucinated_columns: list[str]
    has_hallucination: bool


@dataclass(frozen=True)
class DetailedRewardResult:
    """Detailed breakdown of all deterministic reward components for a single sample."""

    format_reward: float
    execution_reward: float
    correctness_reward: float
    schema_hallucination_penalty: float
    total_reward: float
    parsed: ParsedResponse
    pred_execution: ExecutionResult
    gold_execution: ExecutionResult
    is_correct: bool
    hallucination_report: HallucinationReport


def _strip_comments_and_literals(sql: str) -> str:
    """Remove SQL comments and single-quoted string literals for safe lexical inspection."""
    no_block = _BLOCK_COMMENT_RE.sub(" ", sql)
    no_line = _LINE_COMMENT_RE.sub(" ", no_block)
    return _SINGLE_STRING_RE.sub(" '' ", no_line)


def _strip_comments_only(sql: str) -> str:
    """Remove SQL comments while preserving quoted literals."""
    no_block = _BLOCK_COMMENT_RE.sub(" ", sql)
    return _LINE_COMMENT_RE.sub(" ", no_block)


def _split_top_level_statements(sql: str) -> list[str]:
    """Split SQL text on semicolons outside strings and comments."""
    statements: list[str] = []
    current: list[str] = []
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    n = len(sql)

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue
        if not in_single and not in_double:
            if ch == "-" and nxt == "-":
                in_line_comment = True
                i += 2
                continue
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue

        if ch == "'" and not in_double:
            if in_single and nxt == "'":
                current.append("''")
                i += 2
                continue
            in_single = not in_single
            current.append(ch)
            i += 1
            continue

        if ch == '"' and not in_single:
            if in_double and nxt == '"':
                current.append('""')
                i += 2
                continue
            in_double = not in_double
            current.append(ch)
            i += 1
            continue

        if ch == ";" and not in_single and not in_double:
            stmt = "".join(current).strip()
            if stmt:
                statements.append(stmt)
            current = []
            i += 1
            continue

        current.append(ch)
        i += 1

    trailing = "".join(current).strip()
    if trailing:
        statements.append(trailing)
    return statements


def validate_sql_safety(sql: str, *, read_only: bool = True) -> tuple[bool, str | None]:
    """Validate that a SQL query contains no dangerous, destructive, or host-escaping operations."""
    if not sql or not sql.strip():
        return False, "Empty SQL query"

    statements = _split_top_level_statements(sql)
    if len(statements) == 0:
        return False, "Empty SQL query after stripping comments"
    if len(statements) > 1:
        return False, "Multiple SQL statements are not allowed"

    sanitized = _strip_comments_and_literals(statements[0])

    forbidden_kw = _FORBIDDEN_KEYWORDS_RE.search(sanitized)
    if forbidden_kw:
        return False, f"Forbidden SQL keyword detected: {forbidden_kw.group(0).upper()}"

    forbidden_fn = _FORBIDDEN_FUNCTIONS_RE.search(sanitized)
    if forbidden_fn:
        return False, f"Forbidden SQLite function call detected: {forbidden_fn.group(0)}"

    if read_only:
        write_kw = _WRITE_KEYWORDS_RE.search(sanitized)
        if write_kw:
            return False, f"Write/DDL statement disallowed in read-only mode: {write_kw.group(0).upper()}"

        first_token_match = re.match(r"^\s*\(*\s*([A-Za-z_]+)", sanitized)
        if not first_token_match or first_token_match.group(1).upper() not in {"SELECT", "WITH", "VALUES"}:
            return False, "Read-only query must start with SELECT or WITH"

    return True, None


def _validate_context_safety(sql_context: str) -> tuple[bool, str | None]:
    """Ensure the setup SQL context itself does not touch external files or extensions."""
    sanitized = _strip_comments_and_literals(sql_context)
    forbidden_kw = _FORBIDDEN_KEYWORDS_RE.search(sanitized)
    if forbidden_kw:
        return False, f"Forbidden keyword in sql_context: {forbidden_kw.group(0).upper()}"
    forbidden_fn = _FORBIDDEN_FUNCTIONS_RE.search(sanitized)
    if forbidden_fn:
        return False, f"Forbidden function in sql_context: {forbidden_fn.group(0)}"
    return True, None


def _sqlite_read_only_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """SQLite C-level authorizer enforcing read-only, filesystem-isolated query execution."""
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
    if action == sqlite3.SQLITE_FUNCTION:
        fn_name = (arg2 or arg1 or "").lower()
        if fn_name in {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action in allowed_actions:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _classify_sqlite_error(exc: Exception, timed_out: bool) -> str:
    """Map sqlite3 exceptions to structured error categories."""
    if timed_out:
        return "timeout"
    msg = str(exc).lower()
    if "not authorized" in msg:
        return "security"
    if "interrupted" in msg:
        return "timeout"
    if "syntax error" in msg or "incomplete input" in msg or "unrecognized token" in msg:
        return "syntax"
    return "runtime"


def execute_sql_in_memory(
    sql_context: str,
    query: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    progress_steps: int = DEFAULT_PROGRESS_STEPS,
    max_rows: int = DEFAULT_MAX_ROWS,
    read_only: bool = True,
) -> ExecutionResult:
    """Execute a SQLite query inside an isolated in-memory database with a hard monotonic timeout.

    Uses `conn.set_progress_handler` checked against `time.monotonic()` so runaway queries
    (such as recursive CTE loops or massive cross-joins) abort deterministically without
    spawning subprocesses inside the GRPO training loop.
    """
    start = time.monotonic()

    ctx_safe, ctx_err = _validate_context_safety(sql_context)
    if not ctx_safe:
        return ExecutionResult(
            success=False,
            error_type="security",
            error_message=ctx_err,
            execution_time_ms=(time.monotonic() - start) * 1000.0,
        )

    is_safe, safety_err = validate_sql_safety(query, read_only=read_only)
    if not is_safe:
        return ExecutionResult(
            success=False,
            error_type="security",
            error_message=safety_err,
            execution_time_ms=(time.monotonic() - start) * 1000.0,
        )

    conn: sqlite3.Connection | None = None
    timed_out = False
    try:
        conn = sqlite3.connect(":memory:")
        deadline = time.monotonic() + timeout_seconds

        def _progress_handler() -> int:
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

        conn.set_progress_handler(_progress_handler, progress_steps)

        if sql_context.strip():
            try:
                conn.executescript(sql_context)
            except sqlite3.Error as exc:
                err_type = "timeout" if timed_out else "context_error"
                return ExecutionResult(
                    success=False,
                    error_type=err_type,
                    error_message=f"Context setup failed: {exc}",
                    execution_time_ms=(time.monotonic() - start) * 1000.0,
                    timed_out=timed_out,
                )

        if read_only:
            conn.set_authorizer(_sqlite_read_only_authorizer)

        # Reset deadline specifically for query execution so large contexts do not eat query budget
        deadline = time.monotonic() + timeout_seconds
        cursor = conn.cursor()
        cursor.execute(query)

        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [tuple(r) for r in fetched[:max_rows]]

        return ExecutionResult(
            success=True,
            rows=rows,
            columns=columns,
            execution_time_ms=(time.monotonic() - start) * 1000.0,
            timed_out=False,
            truncated=truncated,
        )
    except sqlite3.Error as exc:
        err_type = _classify_sqlite_error(exc, timed_out)
        err_msg = (
            f"Query exceeded {timeout_seconds:.2f}s timeout"
            if err_type == "timeout"
            else str(exc)
        )
        return ExecutionResult(
            success=False,
            error_type=err_type,
            error_message=err_msg,
            execution_time_ms=(time.monotonic() - start) * 1000.0,
            timed_out=(err_type == "timeout"),
        )
    finally:
        if conn is not None:
            conn.set_progress_handler(None, 0)
            conn.close()


def has_top_level_order_by(sql: str) -> bool:
    """Return True if the SQL query has an ORDER BY clause at top-level parenthesis depth 0."""
    if not sql:
        return False
    sanitized = _strip_comments_and_literals(sql)
    depth = 0
    tokens = re.finditer(r"\(|\)|\bORDER\s+BY\b", sanitized, flags=re.IGNORECASE)
    for match in tokens:
        tok = match.group(0)
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            return True
    return False


def _normalize_cell(val: Any) -> tuple[int, Any]:
    """Normalize a cell into a comparable (type_rank, canonical_value) tuple."""
    if val is None:
        return (0, None)
    if isinstance(val, bool):
        return (1, float(int(val)))
    if isinstance(val, (int, float)):
        fval = float(val)
        if math.isnan(fval):
            return (2, "nan")
        if math.isinf(fval):
            return (3, fval)
        if fval == 0.0:
            fval = 0.0  # normalize -0.0 -> 0.0
        return (1, fval)
    if isinstance(val, bytes):
        return (4, val)
    return (5, str(val))


def _cells_equal(a: tuple[int, Any], b: tuple[int, Any], float_tol: float) -> bool:
    """Compare two normalized cells with float tolerance and safe None handling."""
    if a[0] != b[0]:
        return False
    if a[0] == 1:
        return math.isclose(a[1], b[1], rel_tol=1e-9, abs_tol=float_tol)
    return a[1] == b[1]


def _rows_equal(
    row_a: tuple[tuple[int, Any], ...],
    row_b: tuple[tuple[int, Any], ...],
    float_tol: float,
) -> bool:
    """Compare two normalized rows element-by-element."""
    if len(row_a) != len(row_b):
        return False
    return all(_cells_equal(ca, cb, float_tol) for ca, cb in zip(row_a, row_b, strict=True))


def _bipartite_rows_match(
    pred_left: list[tuple[tuple[int, Any], ...]],
    gold_left: list[tuple[tuple[int, Any], ...]],
    float_tol: float,
) -> bool:
    """Exact maximum bipartite matching for unordered rows with floating-point tolerance."""
    n = len(pred_left)
    if n != len(gold_left):
        return False
    if n == 0:
        return True

    adj: list[list[int]] = []
    for p_row in pred_left:
        matches = [j for j, g_row in enumerate(gold_left) if _rows_equal(p_row, g_row, float_tol)]
        if not matches:
            return False
        adj.append(matches)

    match_gold: list[int] = [-1] * n

    def _dfs(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_gold[v] == -1 or _dfs(match_gold[v], seen):
                match_gold[v] = u
                return True
        return False

    for u in range(n):
        seen = [False] * n
        if not _dfs(u, seen):
            return False
    return True


def compare_execution_results(
    pred_rows: Sequence[Sequence[Any]],
    gold_rows: Sequence[Sequence[Any]],
    *,
    gold_sql: str = "",
    float_tol: float = DEFAULT_FLOAT_TOLERANCE,
) -> bool:
    """Compare predicted and reference SQLite rows fairly.

    - Order-sensitive if `gold_sql` contains a top-level `ORDER BY`.
    - Order-insensitive multiset comparison otherwise.
    - Unifies int and float types (e.g. `4 == 4.0`).
    - Applies floating-point tolerance (`1e-4` by default).
    - Handles `None` (NULL) safely without type errors.
    """
    if len(pred_rows) != len(gold_rows):
        return False
    if len(pred_rows) == 0:
        return True

    norm_pred = [tuple(_normalize_cell(v) for v in row) for row in pred_rows]
    norm_gold = [tuple(_normalize_cell(v) for v in row) for row in gold_rows]

    if has_top_level_order_by(gold_sql):
        return all(_rows_equal(p, g, float_tol) for p, g in zip(norm_pred, norm_gold, strict=True))

    # Fast exact multiset elimination first
    pred_counts = Counter(norm_pred)
    gold_counts = Counter(norm_gold)

    pred_residual: list[tuple[tuple[int, Any], ...]] = []
    gold_residual: list[tuple[tuple[int, Any], ...]] = []

    for row, cnt in pred_counts.items():
        matched = min(cnt, gold_counts.get(row, 0))
        rem = cnt - matched
        if rem > 0:
            pred_residual.extend([row] * rem)

    for row, cnt in gold_counts.items():
        matched = min(cnt, pred_counts.get(row, 0))
        rem = cnt - matched
        if rem > 0:
            gold_residual.extend([row] * rem)

    if not pred_residual and not gold_residual:
        return True

    if len(pred_residual) != len(gold_residual):
        return False

    # If residual is very large, fall back to canonical sorting to guarantee bounded latency
    if len(pred_residual) > 256:
        pred_sorted = sorted(pred_residual)
        gold_sorted = sorted(gold_residual)
        return all(
            _rows_equal(p, g, float_tol)
            for p, g in zip(pred_sorted, gold_sorted, strict=True)
        )

    return _bipartite_rows_match(pred_residual, gold_residual, float_tol)


def _unquote_identifier(ident: str) -> str:
    """Strip SQLite identifier quoting (`"..."`, `` `...` ``, `[...]`) and lowercase."""
    s = ident.strip()
    if len(s) >= 2 and (
        (s[0] == '"' and s[-1] == '"')
        or (s[0] == "`" and s[-1] == "`")
        or (s[0] == "[" and s[-1] == "]")
    ):
        s = s[1:-1]
    return s.strip().lower()


def _extract_schema_regex_fallback(sql_context: str) -> SchemaInfo:
    """Fallback DDL regex extractor if `sql_context` cannot be executed cleanly in SQLite."""
    sanitized = _strip_comments_only(sql_context)
    table_pattern = re.compile(
        r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
        r"([\"`\[]?[\w]+[\"`\]]?)\s*\((.*?)\)\s*;",
        re.IGNORECASE | re.DOTALL,
    )
    tables: set[str] = set()
    table_columns: dict[str, set[str]] = {}
    all_columns: set[str] = set()

    constraint_starts = {"primary", "foreign", "unique", "check", "constraint"}

    for match in table_pattern.finditer(sanitized):
        tbl = _unquote_identifier(match.group(1))
        body = match.group(2)
        tables.add(tbl)
        cols: set[str] = set()
        # Split body by top-level commas
        depth = 0
        part: list[str] = []
        parts: list[str] = []
        for ch in body:
            if ch == "(":
                depth += 1
                part.append(ch)
            elif ch == ")":
                depth = max(0, depth - 1)
                part.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(part).strip())
                part = []
            else:
                part.append(ch)
        if part:
            parts.append("".join(part).strip())

        for col_def in parts:
            m = re.match(r"^([\"`\[]?[\w]+[\"`\]]?)", col_def)
            if m:
                col_name = _unquote_identifier(m.group(1))
                if col_name and col_name not in constraint_starts:
                    cols.add(col_name)
                    all_columns.add(col_name)
        table_columns[tbl] = cols

    return SchemaInfo(
        tables=frozenset(tables),
        table_columns={k: frozenset(v) for k, v in table_columns.items()},
        all_columns=frozenset(all_columns),
    )


def extract_schema_from_context(sql_context: str) -> SchemaInfo:
    """Extract normalized table and column names from a SQLite `sql_context` DDL script."""
    if not sql_context or not sql_context.strip():
        return SchemaInfo(tables=frozenset(), table_columns={}, all_columns=frozenset())

    ctx_safe, _ = _validate_context_safety(sql_context)
    if not ctx_safe:
        return _extract_schema_regex_fallback(sql_context)

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(":memory:")
        deadline = time.monotonic() + DEFAULT_TIMEOUT_SECONDS
        conn.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0,
            DEFAULT_PROGRESS_STEPS,
        )
        conn.executescript(sql_context)
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        )
        raw_tables = [row[0] for row in cur.fetchall()]

        tables: set[str] = set()
        table_columns: dict[str, frozenset[str]] = {}
        all_columns: set[str] = set()

        for raw_tbl in raw_tables:
            tbl_lower = raw_tbl.lower()
            tables.add(tbl_lower)
            escaped = raw_tbl.replace('"', '""')
            cur.execute(f'PRAGMA table_info("{escaped}")')
            cols = {str(row[1]).lower() for row in cur.fetchall()}
            table_columns[tbl_lower] = frozenset(cols)
            all_columns.update(cols)

        return SchemaInfo(
            tables=frozenset(tables),
            table_columns=table_columns,
            all_columns=frozenset(all_columns),
        )
    except sqlite3.Error:
        return _extract_schema_regex_fallback(sql_context)
    finally:
        if conn is not None:
            conn.set_progress_handler(None, 0)
            conn.close()


def _extract_cte_names(sanitized_sql: str) -> set[str]:
    """Extract CTE names defined in WITH clauses."""
    cte_names: set[str] = set()
    pattern = re.compile(
        r"(?:\bWITH(?:\s+RECURSIVE)?|,)\s*([\"`\[]?[A-Za-z_][\w]*[\"`\]]?)"
        r"(?:\s*\([^)]*\))?\s+AS\s*\(",
        re.IGNORECASE,
    )
    for match in pattern.finditer(sanitized_sql):
        cte_names.add(_unquote_identifier(match.group(1)))
    return cte_names


def _extract_select_aliases(sanitized_sql: str) -> set[str]:
    """Extract column aliases introduced via `AS alias_name`."""
    aliases: set[str] = set()
    # Skip `AS (` which belongs to CTEs, and `AS type` inside CAST(... AS TYPE)
    cast_types = {
        "int", "integer", "real", "float", "double", "numeric", "decimal",
        "text", "varchar", "char", "blob", "boolean", "date", "datetime",
    }
    for match in re.finditer(
        r"\bAS\s+([\"`\[]?[A-Za-z_][\w]*[\"`\]]?)(?!\s*\()",
        sanitized_sql,
        flags=re.IGNORECASE,
    ):
        alias = _unquote_identifier(match.group(1))
        if alias not in cast_types and alias not in _SQL_KEYWORDS:
            aliases.add(alias)
    return aliases


def extract_sql_references(sql: str) -> SQLReferences:
    """Statically extract referenced tables, aliases, and columns from a SQLite query."""
    sanitized = _strip_comments_and_literals(sql)
    cte_names = _extract_cte_names(sanitized)
    select_aliases = _extract_select_aliases(sanitized)

    tables: set[str] = set()
    aliases: dict[str, str] = {}

    # Match FROM / JOIN targets: FROM table [AS] [alias]
    # Negative lookahead `(?!\s*\()` avoids matching subqueries like `FROM (SELECT ...)`
    table_ref_re = re.compile(
        r"\b(?:FROM|JOIN)\s+(?!\()([\"`\[]?[A-Za-z_][\w]*[\"`\]]?)"
        r"(?:\s+(?:AS\s+)?([\"`\[]?[A-Za-z_][\w]*[\"`\]]?))?",
        re.IGNORECASE,
    )
    for match in table_ref_re.finditer(sanitized):
        raw_tbl = _unquote_identifier(match.group(1))
        if raw_tbl in _SQL_KEYWORDS:
            continue
        tables.add(raw_tbl)
        aliases[raw_tbl] = raw_tbl
        if match.group(2):
            maybe_alias = _unquote_identifier(match.group(2))
            if maybe_alias not in _SQL_KEYWORDS:
                aliases[maybe_alias] = raw_tbl

    # Also capture subquery aliases like `) AS sub` or `) sub` so `sub.col` isn't misread as table
    subquery_aliases: set[str] = set()
    for match in re.finditer(
        r"\)\s+(?:AS\s+)?([\"`\[]?[A-Za-z_][\w]*[\"`\]]?)",
        sanitized,
        flags=re.IGNORECASE,
    ):
        sub_alias = _unquote_identifier(match.group(1))
        if sub_alias not in _SQL_KEYWORDS:
            subquery_aliases.add(sub_alias)

    # Qualified columns: prefix.column (avoiding numbers like 1.5)
    qualified_columns: list[tuple[str, str]] = []
    qualified_spans: list[tuple[int, int]] = []
    for match in re.finditer(
        r"(?<![\w.])([\"`\[]?[A-Za-z_][\w]*[\"`\]]?)\s*\.\s*([\"`\[]?[A-Za-z_][\w]*[\"`\]]?)",
        sanitized,
    ):
        prefix = _unquote_identifier(match.group(1))
        col = _unquote_identifier(match.group(2))
        if col != "*":
            qualified_columns.append((prefix, col))
            qualified_spans.append(match.span())

    # Build masked string replacing qualified references & function calls to inspect bare identifiers
    masked = sanitized
    # Mask qualified references with spaces
    chars = list(masked)
    for start_idx, end_idx in qualified_spans:
        for idx in range(start_idx, end_idx):
            chars[idx] = " "
    masked = "".join(chars)

    # Mask function names followed immediately by `(`
    masked = re.sub(r"\b[A-Za-z_][\w]*\s*(?=\()", " ", masked)

    # Mask CTE column list definitions like `WITH cte(col1, col2) AS (`
    cte_defined_cols: set[str] = set()
    for m in re.finditer(
        r"(?:\bWITH(?:\s+RECURSIVE)?|,)\s*[\"`\[]?[A-Za-z_][\w]*[\"`\]]?\s*\(([^)]*)\)\s+AS\s*\(",
        sanitized,
        flags=re.IGNORECASE,
    ):
        for col_tok in m.group(1).split(","):
            c = _unquote_identifier(col_tok)
            if c:
                cte_defined_cols.add(c)

    known_non_cols = (
        _SQL_KEYWORDS
        | tables
        | cte_names
        | set(aliases.keys())
        | select_aliases
        | subquery_aliases
        | cte_defined_cols
    )

    unqualified_columns: list[str] = []
    seen_unqual: set[str] = set()
    for match in re.finditer(r"[\"`\[]?[A-Za-z_][\w]*[\"`\]]?", masked):
        ident = _unquote_identifier(match.group(0))
        if not ident or ident in known_non_cols or ident in seen_unqual:
            continue
        seen_unqual.add(ident)
        unqualified_columns.append(ident)

    return SQLReferences(
        tables=frozenset(tables),
        cte_names=frozenset(cte_names),
        aliases=aliases,
        select_aliases=frozenset(select_aliases | subquery_aliases | cte_defined_cols),
        qualified_columns=qualified_columns,
        unqualified_columns=unqualified_columns,
    )


def detect_schema_hallucinations(sql: str, sql_context: str) -> HallucinationReport:
    """Detect hallucinated table or column identifiers not present in `sql_context`."""
    schema = extract_schema_from_context(sql_context)
    if not schema.tables:
        return HallucinationReport(
            hallucinated_tables=[],
            hallucinated_columns=[],
            has_hallucination=False,
        )

    refs = extract_sql_references(sql)

    hallucinated_tables = sorted(
        tbl for tbl in refs.tables if tbl not in schema.tables and tbl not in refs.cte_names
    )

    hallucinated_cols_set: set[str] = set()
    for prefix, col in refs.qualified_columns:
        resolved_table = refs.aliases.get(prefix, prefix)
        # Skip columns coming from CTEs or derived subqueries (their projected columns are dynamic)
        if resolved_table in refs.cte_names or resolved_table in refs.select_aliases:
            continue
        if resolved_table in schema.table_columns:
            if col not in schema.table_columns[resolved_table]:
                hallucinated_cols_set.add(f"{prefix}.{col}")
        elif resolved_table not in hallucinated_tables and col not in schema.all_columns:
            hallucinated_cols_set.add(f"{prefix}.{col}")

    # Check unqualified columns only when no CTE/subquery could dynamically introduce new column names
    has_dynamic_source = bool(refs.cte_names) or bool(
        re.search(r"\bFROM\s*\(|\bJOIN\s*\(", _strip_comments_and_literals(sql), flags=re.IGNORECASE)
    )
    for col in refs.unqualified_columns:
        if col not in schema.all_columns and not has_dynamic_source:
            hallucinated_cols_set.add(col)

    hallucinated_columns = sorted(hallucinated_cols_set)
    return HallucinationReport(
        hallucinated_tables=hallucinated_tables,
        hallucinated_columns=hallucinated_columns,
        has_hallucination=bool(hallucinated_tables or hallucinated_columns),
    )


# ---------------------------------------------------------------------------
# Modular GRPO Reward Functions (compatible with trl.GRPOTrainer)
# ---------------------------------------------------------------------------


def _broadcast_list(value: Any, length: int) -> list[Any]:
    """Ensure a dataset column passed by TRL matches the batch completion count."""
    if isinstance(value, list):
        if len(value) == length:
            return value
        if len(value) == 1:
            return value * length
    return [value] * length


def format_reward_func(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """GRPO reward signal for strict XML `<reasoning>...</reasoning><sql>...</sql>` adherence.

    Returns:
        +0.5 for strict format compliance, +0.1 for partial tags with SQL, 0.0 otherwise.
    """
    rewards: list[float] = []
    for comp in completions:
        parsed = parse_model_response(extract_completion_text(comp))
        if parsed.is_strict_format:
            rewards.append(0.5)
        elif parsed.has_reasoning_tag and parsed.has_sql_tag and parsed.sql:
            rewards.append(0.1)
        else:
            rewards.append(0.0)
    return rewards


def execution_reward_func(
    completions: Sequence[Any],
    sql_context: Sequence[str] | str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    **kwargs: Any,
) -> list[float]:
    """GRPO reward signal for clean, safe, in-memory SQLite execution.

    Returns:
        +0.5 if SQL executes cleanly without error,
        -0.5 on security violation or timeout,
         0.0 on syntax/runtime error or missing SQL.
    """
    contexts = _broadcast_list(sql_context, len(completions))
    rewards: list[float] = []
    for comp, ctx in zip(completions, contexts, strict=True):
        parsed = parse_model_response(extract_completion_text(comp))
        if not parsed.sql:
            rewards.append(0.0)
            continue
        res = execute_sql_in_memory(ctx, parsed.sql, timeout_seconds=timeout_seconds)
        if res.success:
            rewards.append(0.5)
        elif res.error_type in {"security", "timeout"}:
            rewards.append(-0.5)
        else:
            rewards.append(0.0)
    return rewards


def correctness_reward_func(
    completions: Sequence[Any],
    sql_context: Sequence[str] | str,
    gold_sql: Sequence[str] | str | None = None,
    sql: Sequence[str] | str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    float_tol: float = DEFAULT_FLOAT_TOLERANCE,
    **kwargs: Any,
) -> list[float]:
    """GRPO reward signal for exact execution equivalence against reference SQL.

    Accepts either `gold_sql` or `sql` dataset column via keyword arguments.

    Returns:
        +2.0 when predicted query execution results match reference query results, 0.0 otherwise.
    """
    refs_source = gold_sql if gold_sql is not None else sql
    if refs_source is None:
        raise ValueError("correctness_reward_func requires either 'gold_sql' or 'sql' column.")

    contexts = _broadcast_list(sql_context, len(completions))
    refs = _broadcast_list(refs_source, len(completions))

    rewards: list[float] = []
    for comp, ctx, ref_sql in zip(completions, contexts, refs, strict=True):
        parsed = parse_model_response(extract_completion_text(comp))
        if not parsed.sql:
            rewards.append(0.0)
            continue
        pred_res = execute_sql_in_memory(ctx, parsed.sql, timeout_seconds=timeout_seconds)
        if not pred_res.success:
            rewards.append(0.0)
            continue
        gold_res = execute_sql_in_memory(ctx, ref_sql, timeout_seconds=timeout_seconds)
        if not gold_res.success:
            rewards.append(0.0)
            continue
        matched = compare_execution_results(
            pred_res.rows,
            gold_res.rows,
            gold_sql=ref_sql,
            float_tol=float_tol,
        )
        rewards.append(2.0 if matched else 0.0)
    return rewards


def schema_hallucination_penalty_func(
    completions: Sequence[Any],
    sql_context: Sequence[str] | str,
    **kwargs: Any,
) -> list[float]:
    """GRPO penalty signal for referencing non-existent tables or columns.

    Returns:
        0.0 when no hallucinations are found, otherwise a negative penalty
        (-0.5 per hallucinated table, -0.25 per hallucinated column, floored at -1.0).
    """
    contexts = _broadcast_list(sql_context, len(completions))
    penalties: list[float] = []
    for comp, ctx in zip(completions, contexts, strict=True):
        parsed = parse_model_response(extract_completion_text(comp))
        if not parsed.sql:
            penalties.append(0.0)
            continue
        report = detect_schema_hallucinations(parsed.sql, ctx)
        if not report.has_hallucination:
            penalties.append(0.0)
            continue
        penalty = -0.5 * len(report.hallucinated_tables) - 0.25 * len(report.hallucinated_columns)
        penalties.append(max(-1.0, penalty))
    return penalties


def compute_detailed_rewards(
    completion: Any,
    sql_context: str,
    gold_sql: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    float_tol: float = DEFAULT_FLOAT_TOLERANCE,
) -> DetailedRewardResult:
    """Compute all four GRPO reward signals and rich diagnostics for testing and evaluation."""
    text = extract_completion_text(completion)
    parsed = parse_model_response(text)

    if parsed.is_strict_format:
        fmt_reward = 0.5
    elif parsed.has_reasoning_tag and parsed.has_sql_tag and parsed.sql:
        fmt_reward = 0.1
    else:
        fmt_reward = 0.0

    gold_exec = execute_sql_in_memory(sql_context, gold_sql, timeout_seconds=timeout_seconds)

    if not parsed.sql:
        pred_exec = ExecutionResult(
            success=False,
            error_type="syntax",
            error_message="No SQL query extracted from completion",
        )
        halluc_report = HallucinationReport([], [], False)
        return DetailedRewardResult(
            format_reward=fmt_reward,
            execution_reward=0.0,
            correctness_reward=0.0,
            schema_hallucination_penalty=0.0,
            total_reward=fmt_reward,
            parsed=parsed,
            pred_execution=pred_exec,
            gold_execution=gold_exec,
            is_correct=False,
            hallucination_report=halluc_report,
        )

    pred_exec = execute_sql_in_memory(sql_context, parsed.sql, timeout_seconds=timeout_seconds)
    if pred_exec.success:
        exec_reward = 0.5
    elif pred_exec.error_type in {"security", "timeout"}:
        exec_reward = -0.5
    else:
        exec_reward = 0.0

    is_correct = False
    if pred_exec.success and gold_exec.success:
        is_correct = compare_execution_results(
            pred_exec.rows,
            gold_exec.rows,
            gold_sql=gold_sql,
            float_tol=float_tol,
        )
    corr_reward = 2.0 if is_correct else 0.0

    halluc_report = detect_schema_hallucinations(parsed.sql, sql_context)
    if halluc_report.has_hallucination:
        halluc_penalty = max(
            -1.0,
            -0.5 * len(halluc_report.hallucinated_tables)
            - 0.25 * len(halluc_report.hallucinated_columns),
        )
    else:
        halluc_penalty = 0.0

    total = fmt_reward + exec_reward + corr_reward + halluc_penalty
    return DetailedRewardResult(
        format_reward=fmt_reward,
        execution_reward=exec_reward,
        correctness_reward=corr_reward,
        schema_hallucination_penalty=halluc_penalty,
        total_reward=total,
        parsed=parsed,
        pred_execution=pred_exec,
        gold_execution=gold_exec,
        is_correct=is_correct,
        hallucination_report=halluc_report,
    )
