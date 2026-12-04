"""Interactive Gradio demo for SQL-R1-7B (ready for Hugging Face Spaces & local CPU verification)."""

from __future__ import annotations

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

from app.sample_dbs import (  # noqa: E402
    SAMPLE_DATABASES,
    SampleDatabase,
    get_schema_preview_markdown,
)
from sql_r1.prompts import (  # noqa: E402
    build_messages,
    build_sft_completion,
    parse_model_response,
)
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

    # Free-form question fallback in mock mode: inspect first available table cleanly
    tables_res = execute_sql_in_memory(
        db.sql_context,
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name LIMIT 1;",
    )
    first_table = tables_res.rows[0][0] if tables_res.success and tables_res.rows else "sqlite_master"
    if role == "grpo":
        reasoning = (
            f"[Local Mock GRPO Fallback] No live endpoint configured; inspecting table `{first_table}` "
            f"to answer: '{question.strip()}'. Connect an OpenAI-compatible vLLM endpoint in Settings "
            "for live 7B generation on arbitrary questions."
        )
        sql = f'SELECT * FROM "{first_table}" LIMIT 10;'
    else:
        reasoning = (
            f"[Local Mock Base Fallback] Attempting simple lookup on `{first_table}` for '{question.strip()}'."
        )
        sql = f'SELECT COUNT(*) AS row_count FROM "{first_table}";'
    return build_sft_completion(reasoning, sql), (time.perf_counter() - t0) * 1000.0


def _generate_openai_compatible(
    *,
    sql_context: str,
    question: str,
    base_url: str,
    api_key: str,
    model_name: str,
) -> tuple[str, float]:
    """Query an OpenAI-compatible vLLM or cloud API endpoint."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url or None)
    messages = build_messages(sql_context, question)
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
    question: str,
    role: str,
    backend_mode: str,
    base_url: str,
    api_key: str,
    model_name: str,
) -> tuple[str, str, pd.DataFrame, str]:
    """Generate XML response, parse `<reasoning>` & `<sql>`, and execute live in SQLite."""
    if not question or not question.strip():
        empty_df = pd.DataFrame(columns=["Status"])
        return "_Enter a question above to run._", "", empty_df, "Idle"

    try:
        if backend_mode == "OpenAI-Compatible / vLLM Endpoint":
            if not model_name.strip():
                raise ValueError("Please specify a model name for the OpenAI-compatible endpoint.")
            raw_text, gen_ms = _generate_openai_compatible(
                sql_context=db.sql_context,
                question=question,
                base_url=base_url.strip(),
                api_key=api_key.strip() or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                model_name=model_name.strip(),
            )
        else:
            raw_text, gen_ms = _generate_mock_completion(db, question, role=role)
    except Exception as exc:
        err_df = pd.DataFrame({"error": [str(exc)]})
        return f"**Inference Error:** `{exc}`", "", err_df, f"Inference failed ({exc})"

    parsed = parse_model_response(raw_text)
    reasoning_md = parsed.reasoning or "_No `<reasoning>` block returned._"
    sql_code = parsed.sql or ""

    if not sql_code:
        err_df = pd.DataFrame({"error": ["No valid <sql> block extracted from model output."]})
        status = f"Format: FAIL | Model latency: {gen_ms:.1f} ms | SQLite: not executed"
        return reasoning_md, sql_code, err_df, status

    exec_res = execute_sql_in_memory(db.sql_context, sql_code, timeout_seconds=2.0)
    halluc = detect_schema_hallucinations(sql_code, db.sql_context)

    fmt_badge = "STRICT XML" if parsed.is_strict_format else "NON-STRICT XML"
    halluc_badge = (
        f"HALLUCINATION ({len(halluc.hallucinated_tables)}t/{len(halluc.hallucinated_columns)}c)"
        if halluc.has_hallucination
        else "SCHEMA OK"
    )

    if exec_res.success:
        df = pd.DataFrame(exec_res.rows, columns=exec_res.columns or ["result"])
        status = (
            f"SQLite: OK ({len(exec_res.rows)} rows in **{exec_res.execution_time_ms:.2f} ms**) | "
            f"{fmt_badge} | {halluc_badge} | Gen: {gen_ms:.1f} ms"
        )
    else:
        df = pd.DataFrame({"sqlite_error": [exec_res.error_message or "Execution failed"]})
        status = (
            f"SQLite: ERROR (`{exec_res.error_type}` in **{exec_res.execution_time_ms:.2f} ms**) | "
            f"{fmt_badge} | {halluc_badge} | Gen: {gen_ms:.1f} ms"
        )

    return reasoning_md, sql_code, df, status


def on_database_change(db_key: str) -> tuple[str, str, str, str, str]:
    """Update schema preview, raw DDL, and example question buttons when DB changes."""
    db = SAMPLE_DATABASES[db_key]
    preview = get_schema_preview_markdown(db)
    ex1 = db.examples[0].question if len(db.examples) > 0 else ""
    ex2 = db.examples[1].question if len(db.examples) > 1 else ""
    return preview, db.sql_context, ex1, ex2, ex1


def run_comparison_query(
    db_key: str,
    question: str,
    compare_mode: bool,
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
        question=question,
        role="grpo",
        backend_mode=backend_mode,
        base_url=base_url,
        api_key=api_key,
        model_name=grpo_model_name,
    )

    if compare_mode:
        base_reason, base_sql, base_df, base_status = _run_single_model_panel(
            db=db,
            question=question,
            role="base",
            backend_mode=backend_mode,
            base_url=base_url,
            api_key=api_key,
            model_name=base_model_name,
        )
    else:
        base_reason = "_Side-by-side comparison disabled. Enable toggle above to compare with Base 7B._"
        base_sql = ""
        base_df = pd.DataFrame(columns=["Comparison Disabled"])
        base_status = "Skipped (single-model mode)"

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
    """Construct the Hugging Face Spaces-compatible Gradio Blocks application."""
    default_db = SAMPLE_DATABASES[DEFAULT_DB_KEY]
    default_preview = get_schema_preview_markdown(default_db)
    default_ex1 = default_db.examples[0].question
    default_ex2 = default_db.examples[1].question

    default_backend = (
        "OpenAI-Compatible / vLLM Endpoint"
        if os.environ.get("SQL_R1_BACKEND", "mock").lower() in {"openai", "vllm"}
        else "Local Mock Fallback (CPU)"
    )

    with gr.Blocks(title="SQL-R1-7B — Execution-Verified Text-to-SQL Studio") as demo:
        gr.Markdown(
            "# SQL-R1-7B — Execution-Verified Text-to-SQL Studio\n"
            "Compare **Base `Qwen2.5-Coder-7B-Instruct`** against **Stage-2 GRPO `SQL-R1-7B`** "
            "trained with our deterministic in-memory SQLite execution verifier. Every generated query "
            "is parsed under the strict `<reasoning>` / `<sql>` XML contract and executed live in an "
            "isolated in-memory SQLite database."
        )

        with gr.Row():
            db_selector = gr.Dropdown(
                choices=DB_CHOICES,
                value=DEFAULT_DB_KEY,
                label="Select Sample SQLite Database",
                scale=2,
            )
            compare_toggle = gr.Checkbox(
                value=True,
                label="Side-by-Side Comparison (Base 7B vs. GRPO 7B)",
                scale=2,
            )
            backend_radio = gr.Radio(
                choices=["Local Mock Fallback (CPU)", "OpenAI-Compatible / vLLM Endpoint"],
                value=default_backend,
                label="Inference Backend",
                scale=3,
            )

        with gr.Accordion("Schema Explorer & Raw SQLite DDL", open=True):
            schema_preview = gr.Markdown(value=default_preview)
            with gr.Accordion("View Full CREATE TABLE + Seed SQL", open=False):
                raw_ddl = gr.Code(
                    value=default_db.sql_context,
                    language="sql",
                    label="SQLite Schema & Seed Context",
                    interactive=False,
                )

        with gr.Accordion("OpenAI-Compatible / vLLM Endpoint Settings", open=False):
            with gr.Row():
                base_url_input = gr.Textbox(
                    value=os.environ.get("SQL_R1_BASE_URL", "http://127.0.0.1:8000/v1"),
                    label="Base URL (vLLM or OpenAI-compatible)",
                )
                api_key_input = gr.Textbox(
                    value=os.environ.get("SQL_R1_API_KEY", ""),
                    label="API Key (leave blank for local vLLM)",
                    type="password",
                )
            with gr.Row():
                base_model_input = gr.Textbox(
                    value=os.environ.get("SQL_R1_BASE_MODEL", "unsloth/Qwen2.5-Coder-7B-Instruct"),
                    label="Base 7B Model Name",
                )
                grpo_model_input = gr.Textbox(
                    value=os.environ.get("SQL_R1_GRPO_MODEL", "sql-r1-7b"),
                    label="GRPO 7B Model Name",
                )

        gr.Markdown("### Complex Analytical Question Examples")
        with gr.Row():
            ex_btn_1 = gr.Button(value=default_ex1, variant="secondary")
            ex_btn_2 = gr.Button(value=default_ex2, variant="secondary")

        with gr.Row():
            question_box = gr.Textbox(
                value=default_ex1,
                label="Natural Language Question",
                placeholder="Ask a complex analytical SQL question (CTEs, window functions, multi-joins)...",
                lines=2,
                scale=5,
            )
            run_btn = gr.Button("Generate & Execute SQL", variant="primary", scale=1)

        with gr.Row():
            with gr.Column():
                gr.Markdown("## Base 7B (`Qwen2.5-Coder-7B-Instruct`)")
                base_status = gr.Markdown("_Ready._")
                base_reasoning = gr.Textbox(
                    label="1. <reasoning>",
                    lines=4,
                    interactive=False,
                )
                base_sql = gr.Code(
                    label="2. <sql>",
                    language="sql",
                    interactive=False,
                )
                base_table = gr.Dataframe(
                    label="3. Live SQLite Execution Result",
                    interactive=False,
                    wrap=True,
                )

            with gr.Column():
                gr.Markdown("## SQL-R1-7B (Stage 1 SFT + Stage 2 GRPO)")
                grpo_status = gr.Markdown("_Ready._")
                grpo_reasoning = gr.Textbox(
                    label="1. <reasoning>",
                    lines=4,
                    interactive=False,
                )
                grpo_sql = gr.Code(
                    label="2. <sql>",
                    language="sql",
                    interactive=False,
                )
                grpo_table = gr.Dataframe(
                    label="3. Live SQLite Execution Result",
                    interactive=False,
                    wrap=True,
                )

        db_selector.change(
            fn=on_database_change,
            inputs=[db_selector],
            outputs=[schema_preview, raw_ddl, ex_btn_1, ex_btn_2, question_box],
        )
        ex_btn_1.click(fn=lambda txt: txt, inputs=[ex_btn_1], outputs=[question_box])
        ex_btn_2.click(fn=lambda txt: txt, inputs=[ex_btn_2], outputs=[question_box])

        run_btn.click(
            fn=run_comparison_query,
            inputs=[
                db_selector,
                question_box,
                compare_toggle,
                backend_radio,
                base_url_input,
                api_key_input,
                base_model_input,
                grpo_model_input,
            ],
            outputs=[
                base_reasoning,
                base_sql,
                base_table,
                base_status,
                grpo_reasoning,
                grpo_sql,
                grpo_table,
                grpo_status,
            ],
        )

    return demo


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    app = build_demo()
    app.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
