"""Clean, modern Gradio SQL Workbench for SQL-R1-7B (Apple MLX, vLLM, OpenAI, or Local Mock)."""

from __future__ import annotations

import html
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
from dotenv import load_dotenv

# Ensure repo root and src/ are importable when launched via `python app/demo.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.sample_dbs import SAMPLE_DATABASES, SampleDatabase  # noqa: E402
from sql_r1.inference_engine import _format_valid_schema_summary  # noqa: E402
from sql_r1.prompts import (  # noqa: E402
    build_messages,
    build_repair_messages,
    build_sft_completion,
    parse_model_response,
)
from sql_r1.schema_linker import link_schema  # noqa: E402
from sql_r1.verifier import (  # noqa: E402
    detect_schema_hallucinations,
    execute_sql_in_memory,
)

logger = logging.getLogger(__name__)
load_dotenv()

DB_CHOICES: list[tuple[str, str]] = [
    (db.title, key) for key, db in SAMPLE_DATABASES.items()
]
DEFAULT_DB_KEY = "ecommerce"

BACKEND_LIVE = "Live Endpoint (MLX / vLLM / OpenAI)"
BACKEND_MOCK = "Local Mock (CPU Fallback)"

CUSTOM_CSS = """
.gradio-container {
    max-width: 1380px !important;
    margin: 0 auto !important;
    padding: 18px 22px 32px !important;
}

/* Header */
.studio-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 18px;
    border-radius: 12px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    margin-bottom: 14px;
}
.studio-title-wrap {
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.studio-title {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--body-text-color);
    margin: 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.studio-subtitle {
    font-size: 0.82rem;
    color: var(--body-text-color-subdued);
    margin: 0;
}
.studio-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

/* Pills & Badges */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    line-height: 1.3;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-primary);
    color: var(--body-text-color-subdued);
    white-space: nowrap;
}
.pill-accent {
    background: rgba(79, 70, 229, 0.10);
    border-color: rgba(79, 70, 229, 0.28);
    color: #4f46e5;
}
.dark .pill-accent {
    background: rgba(129, 140, 248, 0.14);
    border-color: rgba(129, 140, 248, 0.32);
    color: #a5b4fc;
}
.pill-ok {
    background: rgba(16, 185, 129, 0.12);
    border-color: rgba(16, 185, 129, 0.32);
    color: #059669;
}
.dark .pill-ok {
    color: #34d399;
}
.pill-err {
    background: rgba(239, 68, 68, 0.12);
    border-color: rgba(239, 68, 68, 0.32);
    color: #dc2626;
}
.dark .pill-err {
    color: #f87171;
}
.pill-warn {
    background: rgba(245, 158, 11, 0.12);
    border-color: rgba(245, 158, 11, 0.32);
    color: #b45309;
}
.dark .pill-warn {
    color: #fbbf24;
}

/* Schema Cards */
.schema-wrap {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 2px;
}
.schema-desc {
    font-size: 0.78rem;
    color: var(--body-text-color-subdued);
    line-height: 1.38;
    margin: 0 0 2px 0;
}
.schema-card {
    border: 1px solid var(--border-color-primary);
    border-radius: 9px;
    padding: 7px 10px;
    background: var(--background-fill-primary);
}
.schema-card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 4px;
}
.schema-tbl {
    font-family: var(--font-mono);
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--body-text-color);
}
.schema-rows {
    font-size: 0.68rem;
    font-weight: 600;
    color: var(--body-text-color-subdued);
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 999px;
    padding: 1px 7px;
}
.schema-cols {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
}
.col-chip {
    font-family: var(--font-mono);
    font-size: 0.69rem;
    padding: 1px 6px;
    border-radius: 5px;
    background: var(--background-fill-secondary);
    color: var(--body-text-color-subdued);
    border: 1px solid var(--border-color-primary);
}

/* Uniform subtle labels (removes inconsistent blue pill labels on Dropdown/Code) */
.gradio-container label[data-testid="block-label"],
.gradio-container span[data-testid="block-info"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding-left: 0 !important;
    color: var(--body-text-color-subdued) !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

/* Compact SQL code box so everything fits comfortably above the fold */
.sql-code-box .cm-editor,
.sql-code-box .cm-scroller {
    min-height: 112px !important;
    max-height: 220px !important;
}
.run-sql-btn {
    height: 100% !important;
    min-height: 62px !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}

/* Panel Headers & Status Strip */
.panel-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 2px 6px;
    border-bottom: 1px solid var(--border-color-primary);
    margin-bottom: 6px;
}
.panel-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--body-text-color);
    letter-spacing: -0.01em;
}
.status-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 4px 0 6px;
}
.section-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--body-text-color-subdued);
    margin: 4px 0 2px;
}

/* Compact sample buttons */
.example-btn {
    text-align: left !important;
    justify-content: flex-start !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    line-height: 1.35 !important;
    padding: 7px 10px !important;
    border-radius: 8px !important;
}

/* Clean card containers */
.rail-panel, .stage-panel {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 12px !important;
    padding: 14px !important;
    background: var(--background-fill-secondary) !important;
}

/* Tighten Gradio spacing */
.block {
    box-shadow: none !important;
}
footer {
    display: none !important;
}
"""


def _render_status_html(
    *,
    state: str,
    summary: str,
    badges: list[tuple[str, str]] | None = None,
) -> str:
    """Render sleek inline HTML status pills."""
    state_cls = {
        "ok": "pill pill-ok",
        "err": "pill pill-err",
        "idle": "pill",
    }.get(state, "pill")
    parts = [f'<span class="{state_cls}">{html.escape(summary)}</span>']
    for label, cls in badges or []:
        parts.append(f'<span class="pill {cls}">{html.escape(label)}</span>')
    return f'<div class="status-strip">{"".join(parts)}</div>'


def render_schema_cards_html(sql_context: str, *, description: str = "") -> str:
    """Inspect SQLite DDL in memory and render compact, scannable table cards."""
    res = execute_sql_in_memory(
        sql_context,
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
    )
    if not res.success:
        return (
            '<div class="schema-wrap">'
            f'<span class="pill pill-err">Schema error: {html.escape(res.error_message or "invalid DDL")}</span>'
            "</div>"
        )

    cards: list[str] = []
    if description:
        cards.append(f'<p class="schema-desc">{html.escape(description)}</p>')

    for (tbl_name,) in res.rows:
        cnt_res = execute_sql_in_memory(sql_context, f'SELECT COUNT(*) FROM "{tbl_name}";')
        row_cnt = cnt_res.rows[0][0] if cnt_res.success and cnt_res.rows else 0
        cols_res = execute_sql_in_memory(sql_context, f'SELECT * FROM "{tbl_name}" LIMIT 0;')
        col_chips = "".join(
            f'<span class="col-chip">{html.escape(str(c))}</span>'
            for c in (cols_res.columns if cols_res.success else [])
        )
        cards.append(
            '<div class="schema-card">'
            '<div class="schema-card-head">'
            f'<span class="schema-tbl">{html.escape(str(tbl_name))}</span>'
            f'<span class="schema-rows">{row_cnt} rows</span>'
            "</div>"
            f'<div class="schema-cols">{col_chips}</div>'
            "</div>"
        )

    return f'<div class="schema-wrap">{"".join(cards)}</div>'


def _find_matching_example(db: SampleDatabase, question: str) -> Any | None:
    norm_q = " ".join(question.strip().lower().split())
    for ex in db.examples:
        if " ".join(ex.question.strip().lower().split()) == norm_q:
            return ex
    return None


def _generate_mock_completion(db: SampleDatabase, question: str, *, role: str) -> tuple[str, float]:
    """Deterministic local fallback demonstrating Base 7B vs. GRPO 7B outputs without a GPU."""
    t0 = time.perf_counter()
    matched = _find_matching_example(db, question)
    if matched is not None:
        if role == "grpo":
            raw = build_sft_completion(matched.reference_reasoning, matched.reference_sql)
        else:
            raw = build_sft_completion(matched.mock_base_reasoning, matched.mock_base_sql)
        return raw, (time.perf_counter() - t0) * 1000.0

    tables_res = execute_sql_in_memory(
        db.sql_context,
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT 1;",
    )
    first_table = tables_res.rows[0][0] if tables_res.success and tables_res.rows else "sqlite_master"
    if role == "grpo":
        reasoning = (
            f"[Local Mock Fallback] No live endpoint configured; inspecting table `{first_table}` "
            f"for: '{question.strip()}'. Switch to Live Endpoint in Engine Settings for real 7B generation."
        )
        sql = f'SELECT * FROM "{first_table}" LIMIT 10;'
    else:
        reasoning = (
            f"[Local Mock Base Fallback] Simple row count on `{first_table}` for '{question.strip()}'."
        )
        sql = f'SELECT COUNT(*) AS row_count FROM "{first_table}";'
    return build_sft_completion(reasoning, sql), (time.perf_counter() - t0) * 1000.0


def _generate_openai_compatible(
    *,
    messages: list[dict[str, str]],
    base_url: str,
    api_key: str,
    model_name: str,
) -> tuple[str, float]:
    """Query an OpenAI-compatible vLLM, MLX, or cloud API endpoint."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url or None)
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.0,
        max_tokens=768,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    text = resp.choices[0].message.content or ""
    return text, latency_ms


def _run_single_model_panel(
    *,
    db: SampleDatabase,
    active_sql_context: str,
    question: str,
    role: str,
    backend_mode: str,
    base_url: str,
    api_key: str,
    model_name: str,
    enable_self_debug: bool = True,
) -> tuple[str, str, pd.DataFrame, str]:
    """Generate XML response, parse `<reasoning>` & `<sql>`, optionally self-debug, and execute live in SQLite."""
    if not question or not question.strip():
        empty_df = pd.DataFrame(columns=["Status"])
        return (
            "_Enter a question above and click Run SQL._",
            "",
            empty_df,
            _render_status_html(state="idle", summary="Ready"),
        )

    sql_ctx = active_sql_context.strip() if active_sql_context and active_sql_context.strip() else db.sql_context
    link_res = link_schema(sql_ctx, question, threshold_tables=8, max_tables=6)
    prompt_ctx = link_res.pruned_context

    repairs_used = 0
    total_gen_ms = 0.0
    base_msgs = build_messages(prompt_ctx, question)
    try:
        if backend_mode == BACKEND_LIVE:
            if not model_name.strip():
                raise ValueError("Please specify a model name in Engine Settings.")
            raw_text, gen_ms = _generate_openai_compatible(
                messages=base_msgs,
                base_url=base_url.strip(),
                api_key=api_key.strip() or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                model_name=model_name.strip(),
            )
            total_gen_ms += gen_ms
        else:
            raw_text, gen_ms = _generate_mock_completion(db, question, role=role)
            total_gen_ms += gen_ms
    except Exception as exc:
        err_df = pd.DataFrame({"error": [str(exc)]})
        return (
            f"**Inference Error:** `{exc}`",
            "",
            err_df,
            _render_status_html(state="err", summary=f"Endpoint Error: {exc}"),
        )

    parsed = parse_model_response(raw_text)
    sql_code = parsed.sql or ""
    exec_res = execute_sql_in_memory(sql_ctx, sql_code, timeout_seconds=2.0) if sql_code else None

    if (
        enable_self_debug
        and backend_mode == BACKEND_LIVE
        and (exec_res is None or not exec_res.success)
    ):
        schema_summary = _format_valid_schema_summary(prompt_ctx)
        for _ in range(2):
            err_msg = (
                exec_res.error_message
                if exec_res is not None and exec_res.error_message
                else "No valid <sql> block extracted."
            )
            h_check = detect_schema_hallucinations(sql_code, sql_ctx) if sql_code else None
            try:
                repair_msgs = build_repair_messages(
                    base_msgs,
                    raw_text,
                    error_message=err_msg,
                    hallucinated_tables=h_check.hallucinated_tables if h_check else None,
                    hallucinated_columns=h_check.hallucinated_columns if h_check else None,
                    valid_schema_summary=schema_summary,
                )
                raw_text, r_ms = _generate_openai_compatible(
                    messages=repair_msgs,
                    base_url=base_url.strip(),
                    api_key=api_key.strip() or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                    model_name=model_name.strip(),
                )
                total_gen_ms += r_ms
                repairs_used += 1
                parsed = parse_model_response(raw_text)
                sql_code = parsed.sql or ""
                exec_res = execute_sql_in_memory(sql_ctx, sql_code, timeout_seconds=2.0) if sql_code else None
                if exec_res is not None and exec_res.success:
                    break
            except Exception as exc:
                logger.warning("Self-debug repair turn failed: %s", exc)
                break

    reasoning_md = parsed.reasoning or "_No `<reasoning>` block returned._"
    gen_label = f"{total_gen_ms / 1000.0:.1f}s" if total_gen_ms >= 1000.0 else f"{total_gen_ms:.0f} ms"

    if not sql_code or exec_res is None:
        err_df = pd.DataFrame({"error": ["No valid <sql> block extracted from model output."]})
        status_html = _render_status_html(
            state="err",
            summary="No SQL Extracted",
            badges=[("FORMAT FAIL", "pill-err"), (f"Gen {gen_label}", "")],
        )
        return reasoning_md, sql_code, err_df, status_html

    halluc = detect_schema_hallucinations(sql_code, sql_ctx)
    badges: list[tuple[str, str]] = [
        ("STRICT XML", "pill-ok") if parsed.is_strict_format else ("NON-STRICT XML", "pill-warn"),
        (
            f"HALLUCINATION ({len(halluc.hallucinated_tables)}t/{len(halluc.hallucinated_columns)}c)",
            "pill-err",
        )
        if halluc.has_hallucination
        else ("SCHEMA OK", "pill-ok"),
    ]
    if link_res.was_pruned:
        badges.append((f"Schema Linked ({len(link_res.selected_tables)}/{link_res.total_tables}t)", "pill-accent"))
    if repairs_used > 0:
        badges.append((f"Self-Debug: {repairs_used} repair", "pill-accent"))
    badges.append((f"Gen {gen_label}", ""))

    if exec_res.success:
        df = pd.DataFrame(exec_res.rows, columns=exec_res.columns or ["result"])
        status_html = _render_status_html(
            state="ok",
            summary=f"SQLite OK · {len(exec_res.rows)} rows · {exec_res.execution_time_ms:.1f} ms",
            badges=badges,
        )
    else:
        df = pd.DataFrame({"sqlite_error": [exec_res.error_message or "Execution failed"]})
        status_html = _render_status_html(
            state="err",
            summary=f"SQLite {exec_res.error_type or 'ERROR'} · {exec_res.execution_time_ms:.1f} ms",
            badges=badges,
        )

    return reasoning_md, sql_code, df, status_html


def on_database_change(db_key: str) -> tuple[str, str, str, str, str]:
    """Update schema cards, editable DDL, and example prompts when DB changes."""
    db = SAMPLE_DATABASES[db_key]
    schema_html = render_schema_cards_html(db.sql_context, description=db.description)
    ex1 = db.examples[0].question if len(db.examples) > 0 else ""
    ex2 = db.examples[1].question if len(db.examples) > 1 else ""
    return schema_html, db.sql_context, ex1, ex2, ex1


def on_apply_custom_ddl(raw_ddl_text: str) -> str:
    """Refresh Schema Explorer cards live after user edits custom SQLite DDL."""
    return render_schema_cards_html(raw_ddl_text, description="Custom SQLite schema active.")


def on_toggle_compare(compare_mode: bool) -> Any:
    """Show or completely hide the Base 7B comparison column."""
    return gr.update(visible=compare_mode)


def run_comparison_query(
    db_key: str,
    raw_ddl_text: str,
    question: str,
    compare_mode: bool,
    enable_self_debug: bool,
    backend_mode: str,
    base_url: str,
    api_key: str,
    base_model_name: str,
    grpo_model_name: str,
) -> tuple[str, str, pd.DataFrame, str, str, str, pd.DataFrame, str]:
    """Execute query against GRPO 7B and (optionally) Base 7B side-by-side."""
    db = SAMPLE_DATABASES[db_key]

    grpo_reason, grpo_sql, grpo_df, grpo_status = _run_single_model_panel(
        db=db,
        active_sql_context=raw_ddl_text,
        question=question,
        role="grpo",
        backend_mode=backend_mode,
        base_url=base_url,
        api_key=api_key,
        model_name=grpo_model_name,
        enable_self_debug=enable_self_debug,
    )

    if compare_mode:
        base_reason, base_sql, base_df, base_status = _run_single_model_panel(
            db=db,
            active_sql_context=raw_ddl_text,
            question=question,
            role="base",
            backend_mode=backend_mode,
            base_url=base_url,
            api_key=api_key,
            model_name=base_model_name,
            enable_self_debug=False,
        )
    else:
        base_reason = ""
        base_sql = ""
        base_df = pd.DataFrame()
        base_status = _render_status_html(state="idle", summary="Hidden")

    return (
        base_reason,
        base_sql,
        base_df,
        base_status,
        grpo_reason,
        grpo_sql,
        grpo_df,
        grpo_status,
    )


def build_demo() -> gr.Blocks:
    """Construct the sleek, modern SQL-R1-7B Gradio workbench."""
    default_db = SAMPLE_DATABASES[DEFAULT_DB_KEY]
    default_schema_html = render_schema_cards_html(
        default_db.sql_context,
        description=default_db.description,
    )
    default_ex1 = default_db.examples[0].question
    default_ex2 = default_db.examples[1].question

    is_live_default = os.environ.get("SQL_R1_BACKEND", "mock").lower() in {"openai", "vllm", "mlx"}
    default_backend = BACKEND_LIVE if is_live_default else BACKEND_MOCK
    default_compare = os.environ.get("SQL_R1_COMPARE", "1").lower() not in {"0", "false", "no"}
    mode_badge = "Live Local MLX / API" if is_live_default else "Local Mock CPU"

    with gr.Blocks(title="SQL-R1-7B — Execution-Verified Text-to-SQL Studio") as demo:
        gr.HTML(
            f"""
            <div class="studio-header">
                <div class="studio-title-wrap">
                    <h1 class="studio-title">SQL-R1-7B Studio</h1>
                    <p class="studio-subtitle">
                        Natural-language analytical SQLite workbench powered by Qwen2.5-Coder-7B (SFT + GRPO v2)
                    </p>
                </div>
                <div class="studio-badges">
                    <span class="pill pill-accent">{html.escape(mode_badge)}</span>
                    <span class="pill pill-ok">SQLite Sandbox</span>
                    <span class="pill">Self-Debug Ready</span>
                </div>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # LEFT RAIL: Database, Schema Cards, Custom DDL & Settings
            with gr.Column(scale=4, min_width=300, elem_classes=["rail-panel"]):
                db_selector = gr.Dropdown(
                    choices=DB_CHOICES,
                    value=DEFAULT_DB_KEY,
                    label="Database",
                )
                schema_preview = gr.HTML(value=default_schema_html)

                with gr.Accordion("Custom SQLite DDL (Edit / Paste)", open=False):
                    raw_ddl = gr.Code(
                        value=default_db.sql_context,
                        language="sql",
                        label="CREATE TABLE + INSERT Statements",
                        interactive=True,
                        lines=10,
                        wrap_lines=True,
                    )
                    apply_ddl_btn = gr.Button("Apply Custom Schema", size="sm", variant="secondary")

                with gr.Accordion("Engine & Model Settings", open=False):
                    backend_radio = gr.Radio(
                        choices=[BACKEND_LIVE, BACKEND_MOCK],
                        value=default_backend,
                        label="Inference Mode",
                    )
                    self_debug_toggle = gr.Checkbox(
                        value=True,
                        label="Execution-Guided Self-Debugging (up to 2 repairs)",
                    )
                    compare_toggle = gr.Checkbox(
                        value=default_compare,
                        label="Side-by-Side Comparison (Base 7B vs GRPO v2)",
                    )
                    base_url_input = gr.Textbox(
                        value=os.environ.get("SQL_R1_BASE_URL", "http://127.0.0.1:8089/v1"),
                        label="Endpoint Base URL",
                    )
                    grpo_model_input = gr.Textbox(
                        value=os.environ.get("SQL_R1_GRPO_MODEL", "default_model"),
                        label="SQL-R1-7B (GRPO v2) Model ID",
                    )
                    base_model_input = gr.Textbox(
                        value=os.environ.get(
                            "SQL_R1_BASE_MODEL",
                            "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
                        ),
                        label="Base 7B Model ID (Side-by-Side)",
                    )
                    api_key_input = gr.Textbox(
                        value=os.environ.get("SQL_R1_API_KEY", ""),
                        label="API Key (blank for local MLX / vLLM)",
                        type="password",
                    )

            # RIGHT MAIN STAGE: Prompt Composer + Clean Result Panels
            with gr.Column(scale=8, min_width=460, elem_classes=["stage-panel"]):
                gr.HTML('<div class="section-label">Ask Your Database</div>')
                with gr.Row(equal_height=True):
                    question_box = gr.Textbox(
                        value=default_ex1,
                        show_label=False,
                        placeholder="Ask an analytical SQL question in English or Indonesian...",
                        lines=2,
                        scale=5,
                    )
                    run_btn = gr.Button(
                        "Run SQL",
                        variant="primary",
                        scale=1,
                        min_width=120,
                        elem_classes=["run-sql-btn"],
                    )

                with gr.Row():
                    ex_btn_1 = gr.Button(
                        value=default_ex1,
                        variant="secondary",
                        size="sm",
                        elem_classes=["example-btn"],
                    )
                    ex_btn_2 = gr.Button(
                        value=default_ex2,
                        variant="secondary",
                        size="sm",
                        elem_classes=["example-btn"],
                    )

                with gr.Row(equal_height=False):
                    # Primary SQL-R1-7B GRPO v2 Column (Full Width when Compare is OFF)
                    with gr.Column(scale=1):
                        gr.HTML(
                            '<div class="panel-head">'
                            '<span class="panel-title">SQL-R1-7B · Stage-2 GRPO v2</span>'
                            '<span class="pill pill-accent">Fine-Tuned + RL</span>'
                            "</div>"
                        )
                        grpo_status = gr.HTML(
                            value=_render_status_html(state="idle", summary="Ready — click Run SQL")
                        )
                        grpo_table = gr.Dataframe(
                            label="Live SQLite Result",
                            interactive=False,
                            wrap=True,
                        )
                        grpo_sql = gr.Code(
                            value="-- Click Run SQL to generate and execute a verified SQLite query",
                            label="Generated SQL",
                            language="sql",
                            interactive=False,
                            lines=5,
                            wrap_lines=True,
                            elem_classes=["sql-code-box"],
                        )
                        with gr.Accordion("Reasoning Trace (<reasoning>)", open=False):
                            grpo_reasoning = gr.Markdown("_Run a query to inspect step-by-step reasoning._")

                    # Optional Base 7B Comparison Column (Hidden cleanly when Compare is OFF)
                    with gr.Column(scale=1, visible=default_compare) as base_col:
                        gr.HTML(
                            '<div class="panel-head">'
                            '<span class="panel-title">Base 7B · Zero-Shot</span>'
                            '<span class="pill">Baseline</span>'
                            "</div>"
                        )
                        base_status = gr.HTML(
                            value=_render_status_html(state="idle", summary="Ready")
                        )
                        base_table = gr.Dataframe(
                            label="Live SQLite Result",
                            interactive=False,
                            wrap=True,
                        )
                        base_sql = gr.Code(
                            value="-- Enable Side-by-Side Comparison to inspect Base 7B SQL",
                            label="Generated SQL",
                            language="sql",
                            interactive=False,
                            lines=5,
                            wrap_lines=True,
                            elem_classes=["sql-code-box"],
                        )
                        with gr.Accordion("Reasoning Trace (<reasoning>)", open=False):
                            base_reasoning = gr.Markdown("_Run a query to inspect step-by-step reasoning._")

        # Event wiring
        db_selector.change(
            fn=on_database_change,
            inputs=[db_selector],
            outputs=[schema_preview, raw_ddl, ex_btn_1, ex_btn_2, question_box],
        )
        apply_ddl_btn.click(
            fn=on_apply_custom_ddl,
            inputs=[raw_ddl],
            outputs=[schema_preview],
        )
        compare_toggle.change(
            fn=on_toggle_compare,
            inputs=[compare_toggle],
            outputs=[base_col],
        )
        ex_btn_1.click(fn=lambda txt: txt, inputs=[ex_btn_1], outputs=[question_box])
        ex_btn_2.click(fn=lambda txt: txt, inputs=[ex_btn_2], outputs=[question_box])

        query_inputs = [
            db_selector,
            raw_ddl,
            question_box,
            compare_toggle,
            self_debug_toggle,
            backend_radio,
            base_url_input,
            api_key_input,
            base_model_input,
            grpo_model_input,
        ]
        query_outputs = [
            base_reasoning,
            base_sql,
            base_table,
            base_status,
            grpo_reasoning,
            grpo_sql,
            grpo_table,
            grpo_status,
        ]
        run_btn.click(fn=run_comparison_query, inputs=query_inputs, outputs=query_outputs)
        question_box.submit(fn=run_comparison_query, inputs=query_inputs, outputs=query_outputs)

    return demo


def _build_theme() -> gr.themes.Base:
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_sm,
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    app = build_demo()
    app.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=_build_theme(),
        css=CUSTOM_CSS,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
