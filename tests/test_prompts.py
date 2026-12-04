"""Unit tests for the SQL-R1 XML prompt contract and parser."""

from __future__ import annotations

from sql_r1.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    build_sft_completion,
    build_sft_messages,
    build_user_prompt,
    extract_completion_text,
    parse_model_response,
)


def test_build_messages_structure() -> None:
    schema = "CREATE TABLE users (id INT, name TEXT);"
    question = "List all user names."
    messages = build_messages(schema, question)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["role"] == "user"
    assert schema in messages[1]["content"]
    assert question in messages[1]["content"]


def test_build_sft_messages_and_strict_roundtrip() -> None:
    schema = "CREATE TABLE items (id INT, price REAL);"
    question = "Get total price."
    sft_msgs = build_sft_messages(
        schema,
        question,
        reasoning="Aggregate prices with SUM on the items table.",
        sql="SELECT SUM(price) FROM items;",
    )
    assert len(sft_msgs) == 3
    assert sft_msgs[2]["role"] == "assistant"
    parsed = parse_model_response(sft_msgs[2]["content"])
    assert parsed.is_strict_format is True
    assert parsed.format_score == 1.0
    assert parsed.sql == "SELECT SUM(price) FROM items;"
    assert parsed.reasoning == "Aggregate prices with SUM on the items table."


def test_parse_strict_valid_xml() -> None:
    raw = (
        "<reasoning>\nJoin orders and customers on customer_id, then aggregate revenue.\n</reasoning>\n"
        "<sql>\nSELECT c.name, SUM(o.amount) FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.name;\n</sql>"
    )
    parsed = parse_model_response(raw)
    assert parsed.is_strict_format is True
    assert parsed.has_reasoning_tag is True
    assert parsed.has_sql_tag is True
    assert parsed.has_markdown_fence is False
    assert parsed.has_extra_text is False
    assert parsed.format_score == 1.0
    assert parsed.sql is not None and parsed.sql.startswith("SELECT c.name")


def test_parse_markdown_fence_inside_sql_penalized_but_extracted() -> None:
    raw = (
        "<reasoning>Select all active users.</reasoning>\n"
        "<sql>\n```sql\nSELECT id FROM users WHERE active = 1;\n```\n</sql>"
    )
    parsed = parse_model_response(raw)
    assert parsed.is_strict_format is False
    assert parsed.has_markdown_fence is True
    assert parsed.sql == "SELECT id FROM users WHERE active = 1;"
    assert parsed.format_score == 0.5


def test_parse_extra_text_outside_tags_not_strict() -> None:
    raw = (
        "Sure! Here is the answer:\n"
        "<reasoning>Simple filter.</reasoning>\n"
        "<sql>SELECT * FROM users;</sql>\n"
        "Hope that helps!"
    )
    parsed = parse_model_response(raw)
    assert parsed.is_strict_format is False
    assert parsed.has_extra_text is True
    assert parsed.sql == "SELECT * FROM users;"
    assert parsed.format_score == 0.5


def test_parse_broken_xml_missing_sql_or_reasoning() -> None:
    missing_sql = "<reasoning>I need to query orders.</reasoning>"
    p1 = parse_model_response(missing_sql)
    assert p1.is_strict_format is False
    assert p1.sql is None
    assert p1.format_score == 0.0

    only_sql = "<sql>SELECT 1;</sql>"
    p2 = parse_model_response(only_sql)
    assert p2.is_strict_format is False
    assert p2.has_reasoning_tag is False
    assert p2.has_sql_tag is True
    assert p2.sql == "SELECT 1;"
    assert p2.format_score == 0.25

    empty_tags = "<reasoning>   </reasoning><sql>   </sql>"
    p3 = parse_model_response(empty_tags)
    assert p3.is_strict_format is False
    assert p3.sql is None
    assert p3.format_score == 0.0


def test_parse_rejects_multiple_sql_statements_for_strict_format() -> None:
    raw = (
        "<reasoning>Run query and cleanup.</reasoning>\n"
        "<sql>SELECT 1; SELECT 2;</sql>"
    )
    parsed = parse_model_response(raw)
    assert parsed.is_strict_format is False
    assert parsed.format_score == 0.5


def test_extract_completion_text_supports_trl_conversational_and_string() -> None:
    sft_str = build_sft_completion("Check count.", "SELECT COUNT(*) FROM t;")
    assert extract_completion_text(sft_str) == sft_str
    conv = [{"role": "assistant", "content": sft_str}]
    assert extract_completion_text(conv) == sft_str
    assert "### Question" in build_user_prompt("CREATE TABLE t(x INT);", "Count rows.")
