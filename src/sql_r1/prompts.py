"""Prompt contract and strict XML response parser for SQL-R1-7B."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert SQLite database engineer specializing in complex analytical SQL.\n"
    "Given a SQLite database schema/context and a natural language question, carefully inspect "
    "the tables, columns, primary/foreign keys, and aggregation or ordering requirements.\n\n"
    "You MUST respond strictly in the following XML format and output NOTHING outside these tags:\n"
    "<reasoning>\n"
    "Briefly explain which tables and columns are needed, the join strategy, filters, "
    "aggregations, window functions, or CTEs required.\n"
    "</reasoning>\n"
    "<sql>\n"
    "Write exactly one valid, executable SQLite SELECT (or WITH ... SELECT) query here.\n"
    "</sql>\n\n"
    "Strict rules:\n"
    "1. Do NOT use markdown code fences (such as ```sql or ```) anywhere in your response.\n"
    "2. Use ONLY tables and columns that exist in the provided schema.\n"
    "3. Output a single read-only SQLite query inside <sql>...</sql>.\n"
    "4. Use pure SQLite syntax only (e.g. strftime() instead of YEAR()/MONTH()/DATE_TRUNC(); "
    "no ILIKE, TOP, or QUALIFY) and project only the exact columns requested."
)

_REASONING_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_SQL_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)
_STRICT_XML_RE = re.compile(
    r"^\s*<reasoning>(?P<reasoning>.*?)</reasoning>\s*<sql>(?P<sql>.*?)</sql>\s*$",
    re.DOTALL,
)
_MARKDOWN_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedResponse:
    """Structured parse output for a model response under the SQL-R1 XML contract."""

    raw_text: str
    reasoning: str | None
    sql: str | None
    has_reasoning_tag: bool
    has_sql_tag: bool
    has_markdown_fence: bool
    has_extra_text: bool
    is_strict_format: bool
    format_score: float


def build_user_prompt(sql_context: str, question: str) -> str:
    """Build the user message containing the database schema context and question."""
    context_clean = sql_context.strip()
    question_clean = question.strip()
    return (
        "### Database Schema & Context (SQLite)\n"
        f"{context_clean}\n\n"
        "### Question\n"
        f"{question_clean}\n\n"
        "Respond strictly with <reasoning>...</reasoning> followed by <sql>...</sql>."
    )


def build_messages(
    sql_context: str,
    question: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build chat messages (system + user) for inference, evaluation, and GRPO prompts."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_prompt(sql_context, question)},
    ]


def build_sft_completion(reasoning: str, sql: str) -> str:
    """Format a reference reasoning trace and SQL query into the strict XML contract."""
    clean_reasoning = reasoning.strip()
    clean_sql = _strip_markdown_fences(sql.strip()).strip()
    return f"<reasoning>\n{clean_reasoning}\n</reasoning>\n<sql>\n{clean_sql}\n</sql>"


def build_sft_messages(
    sql_context: str,
    question: str,
    reasoning: str,
    sql: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build full chat messages (system + user + assistant) for SFT training."""
    messages = build_messages(sql_context, question, system_prompt=system_prompt)
    messages.append({"role": "assistant", "content": build_sft_completion(reasoning, sql)})
    return messages


def build_repair_messages(
    base_messages: list[dict[str, str]],
    failed_response: str,
    *,
    error_message: str | None = None,
    hallucinated_tables: list[str] | None = None,
    hallucinated_columns: list[str] | None = None,
    valid_schema_summary: str | None = None,
) -> list[dict[str, str]]:
    """Construct a multi-turn execution-guided self-debugging prompt from SQLite verifier feedback."""
    diagnostics: list[str] = []
    if error_message:
        diagnostics.append(f"- SQLite execution error: {error_message}")
    if hallucinated_tables:
        diagnostics.append(
            f"- Non-existent tables referenced: {', '.join(hallucinated_tables)}"
        )
    if hallucinated_columns:
        diagnostics.append(
            f"- Non-existent columns referenced: {', '.join(hallucinated_columns)}"
        )
    if valid_schema_summary:
        diagnostics.append(f"- Valid tables and columns:\n{valid_schema_summary}")
    if not diagnostics:
        diagnostics.append("- Previous output did not contain a valid executable <sql> block.")

    feedback = (
        "Your previous SQL query failed SQLite verification:\n"
        + "\n".join(diagnostics)
        + "\n\nFix the query using ONLY valid SQLite syntax and existing tables/columns. "
        "Respond strictly with <reasoning>...</reasoning> followed by <sql>...</sql>."
    )
    return [
        *base_messages,
        {"role": "assistant", "content": failed_response},
        {"role": "user", "content": feedback},
    ]


def extract_completion_text(completion: Any) -> str:
    """Extract raw assistant text from either a plain string or TRL conversational completion."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, list):
        parts: list[str] = []
        for item in completion:
            if isinstance(item, dict):
                role = item.get("role")
                if role is None or role == "assistant":
                    parts.append(str(item.get("content", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(completion)


def _strip_markdown_fences(text: str) -> str:
    """Remove surrounding markdown SQL fences if a model accidentally emitted them."""
    match = _MARKDOWN_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _has_multiple_sql_statements(sql: str) -> bool:
    """Check whether SQL contains more than one non-empty statement separated by semicolons."""
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    statements: list[str] = []
    current: list[str] = []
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
    return len(statements) > 1


def parse_model_response(text: str) -> ParsedResponse:
    """Parse an LLM completion and evaluate strict XML format compliance.

    Strict compliance requires:
    - Exact lowercase `<reasoning>...</reasoning>` followed by `<sql>...</sql>`
    - Non-empty reasoning and non-empty SQL content
    - Exactly one reasoning block and one SQL block
    - No markdown code fences (` ``` `) anywhere in the output
    - No extraneous non-whitespace text outside the XML tags
    - At most one SQL statement inside `<sql>`
    """
    raw = text if isinstance(text, str) else extract_completion_text(text)
    has_markdown_fence = "```" in raw

    reasoning_matches = _REASONING_RE.findall(raw)
    sql_matches = _SQL_RE.findall(raw)

    has_reasoning_tag = len(reasoning_matches) > 0
    has_sql_tag = len(sql_matches) > 0

    reasoning: str | None = reasoning_matches[0].strip() if has_reasoning_tag else None
    raw_sql: str | None = sql_matches[-1].strip() if has_sql_tag else None
    cleaned_sql: str | None = _strip_markdown_fences(raw_sql) if raw_sql else None
    if cleaned_sql == "":
        cleaned_sql = None
    if reasoning == "":
        reasoning = None

    strict_match = _STRICT_XML_RE.match(raw)
    single_pair = len(reasoning_matches) == 1 and len(sql_matches) == 1
    has_extra_text = strict_match is None

    single_statement = bool(cleaned_sql) and not _has_multiple_sql_statements(cleaned_sql)

    is_strict_format = (
        strict_match is not None
        and single_pair
        and reasoning is not None
        and cleaned_sql is not None
        and not has_markdown_fence
        and single_statement
    )

    if is_strict_format:
        format_score = 1.0
    elif has_reasoning_tag and has_sql_tag and reasoning is not None and cleaned_sql is not None:
        format_score = 0.5
    elif has_sql_tag and cleaned_sql is not None:
        format_score = 0.25
    else:
        format_score = 0.0

    return ParsedResponse(
        raw_text=raw,
        reasoning=reasoning,
        sql=cleaned_sql,
        has_reasoning_tag=has_reasoning_tag,
        has_sql_tag=has_sql_tag,
        has_markdown_fence=has_markdown_fence,
        has_extra_text=has_extra_text,
        is_strict_format=is_strict_format,
        format_score=format_score,
    )
