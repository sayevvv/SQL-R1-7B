"""Model merging, GGUF/4-bit production quantization export, and async vLLM serving benchmark."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from sql_r1.eval_benchmark import estimate_token_count, percentile
from sql_r1.prompts import build_messages

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RequestTelemetry:
    """Latency and token streaming telemetry for a single vLLM request."""

    success: bool
    ttft_ms: float
    total_latency_ms: float
    output_tokens: int
    error: str | None = None


def query_gpu_vram_mb() -> float | None:
    """Query current NVIDIA GPU VRAM usage in MiB via nvidia-smi (returns None on CPU machines)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        values = [float(line.strip()) for line in out.strip().splitlines() if line.strip()]
        return max(values) if values else None
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return None


def export_merged_and_quantized(
    *,
    base_model_name: str,
    grpo_adapter_path: str,
    export_dir: Path,
    max_seq_length: int = 2048,
    export_gguf: bool = True,
    export_4bit: bool = True,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
) -> dict[str, str]:
    """Merge GRPO LoRA weights into 16-bit and export GGUF q4_k_m + serving-ready 4-bit weights."""
    load_dotenv()
    # Unsloth must be imported prior to transformers/peft
    from unsloth import FastLanguageModel  # noqa: I001
    from peft import PeftModel

    export_dir.mkdir(parents=True, exist_ok=True)
    merged_16bit_dir = export_dir / "merged_16bit"
    gguf_dir = export_dir / "gguf_q4_k_m"
    quant_4bit_dir = export_dir / "merged_4bit"

    logger.info("Loading base model %s and GRPO adapter %s", base_model_name, grpo_adapter_path)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(model, grpo_adapter_path)

    artifacts: dict[str, str] = {}

    logger.info("Merging LoRA adapter to 16-bit weights in %s", merged_16bit_dir)
    model.save_pretrained_merged(
        str(merged_16bit_dir),
        tokenizer,
        save_method="merged_16bit",
    )
    artifacts["merged_16bit"] = str(merged_16bit_dir)

    if export_4bit:
        logger.info("Exporting 4-bit serving weights to %s", quant_4bit_dir)
        model.save_pretrained_merged(
            str(quant_4bit_dir),
            tokenizer,
            save_method="merged_4bit_forced",
        )
        artifacts["merged_4bit"] = str(quant_4bit_dir)

    if export_gguf:
        logger.info("Exporting GGUF q4_k_m weights to %s", gguf_dir)
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method="q4_k_m",
        )
        artifacts["gguf_q4_k_m"] = str(gguf_dir)

    if push_to_hub:
        hf_token = os.environ.get("HF_TOKEN")
        hf_prefix = os.environ.get("HF_REPO_PREFIX", "").strip()
        target_repo = hub_repo_id or (f"{hf_prefix}/sql-r1-7b-merged" if hf_prefix else "")
        if hf_token and target_repo:
            logger.info("Pushing merged 16-bit model to Hugging Face Hub: %s", target_repo)
            model.push_to_hub_merged(
                target_repo,
                tokenizer,
                save_method="merged_16bit",
                token=hf_token,
            )
            if export_gguf:
                model.push_to_hub_gguf(
                    f"{target_repo}-gguf",
                    tokenizer,
                    quantization_method="q4_k_m",
                    token=hf_token,
                )
            artifacts["hub_repo"] = target_repo
        else:
            logger.warning("Skipping Hub push: HF_TOKEN or target repo ID not configured.")

    manifest_path = export_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    logger.info("Export completed. Manifest written to %s", manifest_path)
    return artifacts


def _load_bench_prompts(prompts_jsonl: Path | None, count: int) -> list[list[dict[str, str]]]:
    """Load real SQL prompts from processed validation data or synthesize realistic fallback prompts."""
    prompts: list[list[dict[str, str]]] = []
    if prompts_jsonl and prompts_jsonl.exists():
        with prompts_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                msgs = rec.get("prompt") or build_messages(
                    str(rec.get("sql_context", "")),
                    str(rec.get("question", "")),
                )
                prompts.append(msgs)
                if len(prompts) >= count:
                    break

    if not prompts:
        fallback_schema = (
            "CREATE TABLE customers (customer_id INT, name TEXT, segment TEXT);\n"
            "CREATE TABLE orders (order_id INT, customer_id INT, order_date TEXT, total REAL);"
        )
        fallback_q = (
            "Compute the top 5 customers by total revenue in each segment using a CTE and window rank."
        )
        prompts = [build_messages(fallback_schema, fallback_q)]

    # Cycle cleanly to hit exact requested batch count
    return [prompts[i % len(prompts)] for i in range(count)]


async def _single_streaming_request(
    client: Any,
    model_name: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> RequestTelemetry:
    """Send one streaming chat completion request and record exact TTFT and total latency."""
    start = time.perf_counter()
    first_token_at: float | None = None
    chunks: list[str] = []
    usage_completion_tokens: int | None = None

    try:
        stream = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    chunks.append(piece)
            if getattr(chunk, "usage", None) and chunk.usage.completion_tokens is not None:
                usage_completion_tokens = int(chunk.usage.completion_tokens)

        end = time.perf_counter()
        full_text = "".join(chunks)
        ttft_ms = ((first_token_at or end) - start) * 1000.0
        total_ms = (end - start) * 1000.0
        out_tokens = (
            usage_completion_tokens
            if usage_completion_tokens is not None
            else estimate_token_count(full_text)
        )
        return RequestTelemetry(
            success=True,
            ttft_ms=ttft_ms,
            total_latency_ms=total_ms,
            output_tokens=out_tokens,
        )
    except Exception as exc:
        end = time.perf_counter()
        return RequestTelemetry(
            success=False,
            ttft_ms=(end - start) * 1000.0,
            total_latency_ms=(end - start) * 1000.0,
            output_tokens=0,
            error=str(exc),
        )


async def _poll_peak_vram(stop_event: asyncio.Event, interval_s: float = 0.25) -> float | None:
    """Continuously sample NVIDIA GPU memory while a concurrency wave executes."""
    peak: float | None = query_gpu_vram_mb()
    while not stop_event.is_set():
        current = query_gpu_vram_mb()
        if current is not None:
            peak = current if peak is None else max(peak, current)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
    return peak


async def run_vllm_load_test(
    *,
    base_url: str,
    model_name: str,
    concurrency_levels: Sequence[int] = (1, 8, 16),
    requests_per_level: int = 16,
    max_tokens: int = 512,
    prompts_jsonl: Path | None = None,
    api_key: str = "EMPTY",
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run async streaming load tests across concurrency levels (e.g. 1, 8, 16) against vLLM."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    results_summary: list[dict[str, Any]] = []

    try:
        for conc in concurrency_levels:
            total_reqs = max(conc, requests_per_level)
            prompts = _load_bench_prompts(prompts_jsonl, total_reqs)
            semaphore = asyncio.Semaphore(conc)
            stop_event = asyncio.Event()
            vram_task = asyncio.create_task(_poll_peak_vram(stop_event))

            async def _bounded_call(
                msgs: list[dict[str, str]],
                sem: asyncio.Semaphore = semaphore,
            ) -> RequestTelemetry:
                async with sem:
                    return await _single_streaming_request(client, model_name, msgs, max_tokens)

            wave_start = time.perf_counter()
            telemetries = await asyncio.gather(*(_bounded_call(m) for m in prompts))
            wave_elapsed_s = max(1e-6, time.perf_counter() - wave_start)

            stop_event.set()
            peak_vram_mb = await vram_task

            ok = [t for t in telemetries if t.success]
            total_out_tokens = sum(t.output_tokens for t in ok)
            ttfts = [t.ttft_ms for t in ok]
            latencies = [t.total_latency_ms for t in ok]

            row = {
                "concurrency": conc,
                "total_requests": total_reqs,
                "successful_requests": len(ok),
                "failed_requests": len(telemetries) - len(ok),
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
                "p95_ttft_ms": round(percentile(ttfts, 95.0), 2) if ttfts else 0.0,
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
                "p95_latency_ms": round(percentile(latencies, 95.0), 2) if latencies else 0.0,
                "throughput_tokens_per_sec": round(total_out_tokens / wave_elapsed_s, 2),
                "requests_per_sec": round(len(ok) / wave_elapsed_s, 2),
                "peak_vram_mb": round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
            }
            results_summary.append(row)
            logger.info(
                "Concurrency=%2d | ok=%d/%d | TTFT avg=%.1fms | p95=%.1fms | "
                "Throughput=%.1f tok/s | Peak VRAM=%s MB",
                conc,
                row["successful_requests"],
                total_reqs,
                row["avg_ttft_ms"],
                row["p95_latency_ms"],
                row["throughput_tokens_per_sec"],
                row["peak_vram_mb"] if row["peak_vram_mb"] is not None else "N/A",
            )
    finally:
        await client.close()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
        md_path = output_path.with_suffix(".md")
        md_path.write_text(render_load_test_markdown(results_summary), encoding="utf-8")
        logger.info("Saved serving benchmark results to %s and %s", output_path, md_path)

    return results_summary


def render_load_test_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Format serving load-test metrics into a Markdown table."""
    lines = [
        "| Concurrency | Success | Avg TTFT (ms) | p95 TTFT (ms) | Avg Latency (ms) | p95 Latency (ms) | Throughput (tok/s) | Peak VRAM (MB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        vram_str = f"{r['peak_vram_mb']:.1f}" if r.get("peak_vram_mb") is not None else "N/A"
        lines.append(
            f"| {r['concurrency']} | {r['successful_requests']}/{r['total_requests']} | "
            f"{r['avg_ttft_ms']:.1f} | {r['p95_ttft_ms']:.1f} | "
            f"{r['avg_latency_ms']:.1f} | {r['p95_latency_ms']:.1f} | "
            f"{r['throughput_tokens_per_sec']:.1f} | {vram_str} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge/quantize SQL-R1-7B GRPO weights and run async vLLM serving load tests."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Merge LoRA to 16-bit and export GGUF q4_k_m / 4-bit.")
    exp.add_argument(
        "--base-model",
        type=str,
        default="unsloth/Qwen2.5-Coder-7B-Instruct",
    )
    exp.add_argument("--grpo-adapter", type=str, required=True)
    exp.add_argument(
        "--export-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/sql-r1-7b/exports"),
    )
    exp.add_argument("--max-seq-length", type=int, default=2048)
    exp.add_argument("--skip-gguf", action="store_true")
    exp.add_argument("--skip-4bit", action="store_true")
    exp.add_argument("--push-to-hub", action="store_true")
    exp.add_argument("--hub-repo-id", type=str, default=None)

    bench = sub.add_parser("bench", help="Run async streaming load test against a vLLM server.")
    bench.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    bench.add_argument("--model", type=str, required=True)
    bench.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 16])
    bench.add_argument("--requests-per-level", type=int, default=16)
    bench.add_argument("--max-tokens", type=int, default=512)
    bench.add_argument(
        "--prompts-jsonl",
        type=Path,
        default=Path("data/processed/val_internal.jsonl"),
    )
    bench.add_argument(
        "--output",
        type=Path,
        default=Path("results/serving_bench/vllm_load_test.json"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    if args.command == "export":
        export_merged_and_quantized(
            base_model_name=args.base_model,
            grpo_adapter_path=args.grpo_adapter,
            export_dir=args.export_dir,
            max_seq_length=args.max_seq_length,
            export_gguf=not args.skip_gguf,
            export_4bit=not args.skip_4bit,
            push_to_hub=args.push_to_hub,
            hub_repo_id=args.hub_repo_id,
        )
    elif args.command == "bench":
        asyncio.run(
            run_vllm_load_test(
                base_url=args.base_url,
                model_name=args.model,
                concurrency_levels=args.concurrency,
                requests_per_level=args.requests_per_level,
                max_tokens=args.max_tokens,
                prompts_jsonl=args.prompts_jsonl,
                output_path=args.output,
            )
        )


if __name__ == "__main__":
    main()
