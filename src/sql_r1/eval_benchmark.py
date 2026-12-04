"""Multi-backend Text-to-SQL benchmark runner with checkpointing, auto-resume, and Markdown reporting."""

from __future__ import annotations

import abc
import argparse
import json
import logging
import math
import os
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

from sql_r1.inference_engine import TestTimeConfig, run_test_time_inference
from sql_r1.prompts import build_messages, build_sft_completion
from sql_r1.verifier import (
    DEFAULT_FLOAT_TOLERANCE,
    DEFAULT_TIMEOUT_SECONDS,
    compute_detailed_rewards,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationOutput:
    """Standardized response payload emitted by any inference backend."""

    text: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    model_name: str


def estimate_token_count(text: str) -> int:
    """Fast heuristic token estimator used when a backend omits token usage metadata."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def _messages_token_estimate(messages: Sequence[Mapping[str, str]]) -> int:
    return sum(estimate_token_count(str(m.get("content", ""))) for m in messages)


class InferenceBackend(abc.ABC):
    """Abstract inference adapter supporting mock, frontier APIs, vLLM, and local HF/Unsloth."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abc.abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        """Generate a single completion for a chat prompt."""

    def generate_batch(
        self,
        batch_messages: Sequence[list[dict[str, str]]],
        batch_samples: Sequence[Mapping[str, Any]],
    ) -> list[GenerationOutput]:
        """Generate completions for a batch (override for native GPU batching)."""
        return [
            self.generate(msgs, sample)
            for msgs, sample in zip(batch_messages, batch_samples, strict=True)
        ]

    def generate_candidates(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
        *,
        n: int = 1,
        vote_temperature: float = 0.6,
    ) -> list[GenerationOutput]:
        """Generate `n` candidate completions (candidate 0 greedy, 1..n-1 sampled)."""
        return [self.generate(messages, sample) for _ in range(max(1, n))]


class MockBackend(InferenceBackend):
    """Deterministic CPU-only backend for local smoke tests and CI verification.

    Cycles across realistic success and failure patterns (exact match, filter mismatch,
    schema hallucination, syntax error, broken XML) so both metrics and error analysis
    can be exercised end-to-end without GPU or paid API calls.
    """

    def __init__(self, model_name: str = "mock-sql-r1-7b") -> None:
        super().__init__(model_name=model_name)
        self._counter = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        t0 = time.perf_counter()
        gold_sql = str(sample.get("gold_sql", "SELECT 1;")).strip()
        mode = self._counter % 5
        self._counter += 1

        if mode in {0, 2}:
            text = build_sft_completion(
                "Inspect the SQLite schema, match join keys, and apply the requested aggregation.",
                gold_sql,
            )
        elif mode == 1:
            # Valid SQLite query that yields wrong rows (filter/join mismatch)
            altered = self._sabotage_filter(gold_sql)
            text = build_sft_completion(
                "Filter records with an inverted condition for smoke-test failure coverage.",
                altered,
            )
        elif mode == 3:
            # Schema hallucination
            text = build_sft_completion(
                "Query a nonexistent column to exercise hallucination detection.",
                "SELECT nonexistent_metric_xyz FROM ghost_analytics_table;",
            )
        else:
            # Broken XML / markdown fence / syntax error
            text = "```sql\nSELECT FROMM broken_syntax WHERE;\n```"

        latency_ms = max(0.5, (time.perf_counter() - t0) * 1000.0)
        return GenerationOutput(
            text=text,
            latency_ms=latency_ms,
            input_tokens=_messages_token_estimate(messages),
            output_tokens=estimate_token_count(text),
            model_name=self.model_name,
        )

    @staticmethod
    def _sabotage_filter(gold_sql: str) -> str:
        """Produce an executable SQLite query guaranteed to return a different result when possible."""
        return f"SELECT * FROM ({gold_sql.rstrip(';')}) AS _sub WHERE 1 = 0;"


class OpenAICompatibleBackend(InferenceBackend):
    """Inference backend for OpenAI frontier models and OpenAI-compatible vLLM servers."""

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        super().__init__(model_name=model_name)
        from openai import OpenAI

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self.client = OpenAI(api_key=resolved_key, base_url=base_url)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=self.temperature,
                    max_tokens=self.max_new_tokens,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = response.choices[0].message.content or ""
                usage = response.usage
                in_toks = (
                    int(usage.prompt_tokens)
                    if usage and usage.prompt_tokens is not None
                    else _messages_token_estimate(messages)
                )
                out_toks = (
                    int(usage.completion_tokens)
                    if usage and usage.completion_tokens is not None
                    else estimate_token_count(content)
                )
                return GenerationOutput(
                    text=content,
                    latency_ms=latency_ms,
                    input_tokens=in_toks,
                    output_tokens=out_toks,
                    model_name=self.model_name,
                )
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    sleep_s = self.retry_backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "OpenAI-compatible request failed (attempt %d/%d): %s. Retrying in %.1fs",
                        attempt,
                        self.max_retries,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
        raise RuntimeError(f"Inference failed after {self.max_retries} attempts: {last_exc}")

    def generate_candidates(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
        *,
        n: int = 1,
        vote_temperature: float = 0.6,
    ) -> list[GenerationOutput]:
        if n <= 1:
            return [self.generate(messages, sample)]
        results = [self.generate(messages, sample)]
        sampled_count = n - 1
        t0 = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=vote_temperature,
            top_p=0.9,
            max_tokens=self.max_new_tokens,
            n=sampled_count,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_cand_ms = elapsed_ms / max(1, len(response.choices))
        usage = response.usage
        in_toks = (
            int(usage.prompt_tokens)
            if usage and usage.prompt_tokens is not None
            else _messages_token_estimate(messages)
        )
        total_out = (
            int(usage.completion_tokens)
            if usage and usage.completion_tokens is not None
            else 0
        )
        for idx, choice in enumerate(response.choices):
            text = choice.message.content or ""
            out_toks = (
                max(1, total_out // len(response.choices))
                if total_out > 0
                else estimate_token_count(text)
            )
            results.append(
                GenerationOutput(
                    text=text,
                    latency_ms=per_cand_ms,
                    input_tokens=in_toks if idx == 0 else 0,
                    output_tokens=out_toks,
                    model_name=self.model_name,
                )
            )
        return results


class GeminiBackend(InferenceBackend):
    """Inference backend using the official `google-genai` SDK."""

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
    ) -> None:
        super().__init__(model_name=model_name)
        from google import genai

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise RuntimeError("GEMINI_API_KEY is required for --backend gemini.")
        self.client = genai.Client(api_key=resolved_key)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        from google.genai import types

        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        user_parts = [m["content"] for m in messages if m.get("role") != "system"]
        system_instruction = "\n\n".join(system_parts) if system_parts else None
        user_content = "\n\n".join(user_parts)

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_content,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=self.temperature,
                        max_output_tokens=self.max_new_tokens,
                    ),
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                text = response.text or ""
                usage = getattr(response, "usage_metadata", None)
                in_toks = (
                    int(usage.prompt_token_count)
                    if usage and getattr(usage, "prompt_token_count", None)
                    else _messages_token_estimate(messages)
                )
                out_toks = (
                    int(usage.candidates_token_count)
                    if usage and getattr(usage, "candidates_token_count", None)
                    else estimate_token_count(text)
                )
                return GenerationOutput(
                    text=text,
                    latency_ms=latency_ms,
                    input_tokens=in_toks,
                    output_tokens=out_toks,
                    model_name=self.model_name,
                )
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    sleep_s = self.retry_backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Gemini request failed (attempt %d/%d): %s. Retrying in %.1fs",
                        attempt,
                        self.max_retries,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
        raise RuntimeError(f"Gemini inference failed after {self.max_retries} attempts: {last_exc}")


class LocalModelBackend(InferenceBackend):
    """Direct checkpoint evaluator via Unsloth or Hugging Face Transformers (for Colab GPU)."""

    def __init__(
        self,
        model_name: str,
        *,
        use_unsloth: bool = True,
        adapter_path: str | None = None,
        max_seq_length: int = 2048,
        load_in_4bit: bool = True,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
    ) -> None:
        super().__init__(model_name=model_name)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        import torch

        self._torch = torch
        if use_unsloth:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=max_seq_length,
                dtype=None,
                load_in_4bit=load_in_4bit,
            )
            if adapter_path:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter_path)
            FastLanguageModel.for_inference(model)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            )
            if adapter_path:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter_path)
            model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None

        self.model = model
        self.tokenizer = tokenizer

    def generate(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
    ) -> GenerationOutput:
        return self.generate_batch([messages], [sample])[0]

    def generate_batch(
        self,
        batch_messages: Sequence[list[dict[str, str]]],
        batch_samples: Sequence[Mapping[str, Any]],
    ) -> list[GenerationOutput]:
        prompt_texts = [
            self.tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            for msgs in batch_messages
        ]
        inputs = self.tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        padded_in_len = int(inputs["input_ids"].shape[-1])
        attention_mask = inputs["attention_mask"]

        do_sample = self.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature

        t0 = time.perf_counter()
        with self._torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_ms = total_ms / max(1, len(batch_messages))

        results: list[GenerationOutput] = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        for idx in range(len(batch_messages)):
            in_toks = int(attention_mask[idx].sum().item())
            gen_ids = outputs[idx][padded_in_len:]
            # Count real generated tokens up to first pad/eos
            out_toks = int(
                sum(1 for tid in gen_ids.tolist() if tid not in {pad_id, eos_id})
            )
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append(
                GenerationOutput(
                    text=text,
                    latency_ms=per_sample_ms,
                    input_tokens=in_toks,
                    output_tokens=max(1, out_toks),
                    model_name=self.model_name,
                )
            )
        return results

    def generate_candidates(
        self,
        messages: list[dict[str, str]],
        sample: Mapping[str, Any],
        *,
        n: int = 1,
        vote_temperature: float = 0.6,
    ) -> list[GenerationOutput]:
        """Generate candidate 0 greedily plus n-1 diverse sampled candidates in a single GPU batch."""
        if n <= 1:
            return [self.generate(messages, sample)]

        results = [self.generate(messages, sample)]
        sampled_n = n - 1
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=1536,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[-1])

        t0 = time.perf_counter()
        with self._torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=max(0.05, float(vote_temperature)),
                top_p=0.9,
                num_return_sequences=sampled_n,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_cand_ms = total_ms / max(1, sampled_n)
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        for idx in range(outputs.shape[0]):
            gen_ids = outputs[idx][in_len:]
            out_toks = int(sum(1 for tid in gen_ids.tolist() if tid not in {pad_id, eos_id}))
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append(
                GenerationOutput(
                    text=text,
                    latency_ms=per_cand_ms,
                    input_tokens=in_len if idx == 0 else 0,
                    output_tokens=max(1, out_toks),
                    model_name=self.model_name,
                )
            )
        return results


def load_eval_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return cfg


def resolve_pricing(
    cfg: Mapping[str, Any],
    backend: str,
    model_name: str,
) -> tuple[float, float]:
    """Return `(input_usd_per_1m, output_usd_per_1m)` for cost estimation."""
    table: Mapping[str, Any] = cfg.get("pricing_per_1m_tokens", {})
    candidates = [model_name, model_name.lower()]
    if backend == "vllm":
        candidates.append("vllm-7b-a100")
    candidates.extend([backend, "default"])

    for key in candidates:
        if key in table:
            entry = table[key]
            return float(entry.get("input", 0.0)), float(entry.get("output", 0.0))
    # Substring match for versioned API snapshots (e.g. gpt-4o-2024-11-20)
    lowered = model_name.lower()
    for key, entry in table.items():
        if key not in {"default", "mock"} and key.lower() in lowered:
            return float(entry.get("input", 0.0)), float(entry.get("output", 0.0))
    return 0.0, 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) without requiring external libraries."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def compute_benchmark_metrics(
    predictions: Sequence[Mapping[str, Any]],
    *,
    run_name: str,
    backend: str,
    model_name: str,
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
) -> dict[str, Any]:
    """Compute objective execution accuracy, error rates, latency quantiles, and 10k-query cost."""
    n = len(predictions)
    if n == 0:
        return {
            "run_name": run_name,
            "backend": backend,
            "model_name": model_name,
            "total_samples": 0,
            "execution_accuracy": 0.0,
            "execution_success_rate": 0.0,
            "syntax_error_rate": 0.0,
            "timeout_rate": 0.0,
            "hallucination_rate": 0.0,
            "format_compliance_rate": 0.0,
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_input_tokens": 0.0,
            "avg_output_tokens": 0.0,
            "estimated_cost_per_10k_usd": 0.0,
            "avg_total_reward": 0.0,
            "accuracy_by_complexity": {},
        }

    correct = sum(1 for r in predictions if r.get("is_correct"))
    exec_ok = sum(1 for r in predictions if r.get("pred_exec_success"))
    syntax_err = sum(
        1
        for r in predictions
        if r.get("pred_error_type") == "syntax" or not r.get("extracted_sql")
    )
    timeouts = sum(1 for r in predictions if r.get("pred_timed_out"))
    hallucinations = sum(1 for r in predictions if r.get("has_hallucination"))
    strict_fmt = sum(1 for r in predictions if r.get("is_strict_format"))

    latencies = [float(r.get("latency_ms", 0.0)) for r in predictions]
    in_tokens = [int(r.get("input_tokens", 0)) for r in predictions]
    out_tokens = [int(r.get("output_tokens", 0)) for r in predictions]
    rewards = [float(r.get("total_reward", 0.0)) for r in predictions]

    avg_in = sum(in_tokens) / n
    avg_out = sum(out_tokens) / n
    cost_per_query = (
        avg_in * input_price_per_1m + avg_out * output_price_per_1m
    ) / 1_000_000.0
    cost_per_10k = cost_per_query * 10_000.0

    by_comp_total: dict[str, int] = defaultdict(int)
    by_comp_correct: dict[str, int] = defaultdict(int)
    for r in predictions:
        comp = str(r.get("sql_complexity", "unknown"))
        by_comp_total[comp] += 1
        if r.get("is_correct"):
            by_comp_correct[comp] += 1

    acc_by_comp = {
        comp: round(by_comp_correct[comp] / total, 4)
        for comp, total in sorted(by_comp_total.items())
    }

    return {
        "run_name": run_name,
        "backend": backend,
        "model_name": model_name,
        "total_samples": n,
        "execution_accuracy": round(correct / n, 4),
        "execution_success_rate": round(exec_ok / n, 4),
        "syntax_error_rate": round(syntax_err / n, 4),
        "timeout_rate": round(timeouts / n, 4),
        "hallucination_rate": round(hallucinations / n, 4),
        "format_compliance_rate": round(strict_fmt / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "p50_latency_ms": round(percentile(latencies, 50.0), 2),
        "p95_latency_ms": round(percentile(latencies, 95.0), 2),
        "avg_input_tokens": round(avg_in, 2),
        "avg_output_tokens": round(avg_out, 2),
        "estimated_cost_per_10k_usd": round(cost_per_10k, 4),
        "avg_total_reward": round(sum(rewards) / n, 4),
        "accuracy_by_complexity": acc_by_comp,
    }


def generate_comparison_markdown(metrics_list: Sequence[Mapping[str, Any]]) -> str:
    """Render a cross-model Markdown comparison table ready to paste into README.md."""
    header = (
        "| Run / Model | Backend | N | Exec Acc (%) | Format (%) | Syntax Err (%) | "
        "Avg Latency (ms) | p95 Latency (ms) | Avg Tokens (In/Out) | Est. Cost / 10k ($) |"
    )
    sep = (
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header, sep]
    for m in metrics_list:
        label = f"{m.get('run_name', 'run')} (`{m.get('model_name', 'unknown')}`)"
        exec_acc = float(m.get("execution_accuracy", 0.0)) * 100.0
        fmt_rate = float(m.get("format_compliance_rate", 0.0)) * 100.0
        syn_rate = float(m.get("syntax_error_rate", 0.0)) * 100.0
        avg_lat = float(m.get("avg_latency_ms", 0.0))
        p95_lat = float(m.get("p95_latency_ms", 0.0))
        in_tok = float(m.get("avg_input_tokens", 0.0))
        out_tok = float(m.get("avg_output_tokens", 0.0))
        cost = float(m.get("estimated_cost_per_10k_usd", 0.0))
        lines.append(
            f"| {label} | {m.get('backend', '-')} | {int(m.get('total_samples', 0))} | "
            f"{exec_acc:.2f}% | {fmt_rate:.2f}% | {syn_rate:.2f}% | "
            f"{avg_lat:.1f} | {p95_lat:.1f} | {in_tok:.0f} / {out_tok:.0f} | ${cost:.2f} |"
        )
    return "\n".join(lines)


def _load_existing_predictions(predictions_path: Path) -> dict[str, dict[str, Any]]:
    """Load previously checkpointed prediction rows keyed by sample ID for auto-resume."""
    completed: dict[str, dict[str, Any]] = {}
    if not predictions_path.exists():
        return completed
    with predictions_path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                sid = str(rec["id"])
                completed[sid] = rec
            except (json.JSONDecodeError, KeyError) as exc:
                logger.warning(
                    "Skipping malformed checkpoint line %d in %s: %s",
                    line_num,
                    predictions_path,
                    exc,
                )
    return completed


def _read_input_samples(input_path: Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found at {input_path}. "
            "Run `python -m sql_r1.data_prep --dry-run` (or full data_prep) first."
        )
    samples: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if max_samples is not None and len(samples) >= max_samples:
                break
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if "id" not in rec:
                rec["id"] = f"sample_{idx}"
            samples.append(rec)
    return samples


def run_benchmark(
    *,
    backend: InferenceBackend,
    backend_name: str,
    input_path: Path,
    results_dir: Path,
    run_name: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    float_tol: float = DEFAULT_FLOAT_TOLERANCE,
    input_price_per_1m: float = 0.0,
    output_price_per_1m: float = 0.0,
    max_samples: int | None = None,
    batch_size: int = 1,
    test_time_config: TestTimeConfig | None = None,
    reset: bool = False,
) -> tuple[dict[str, Any], Path]:
    """Execute evaluation with row-by-row checkpointing and automatic resume."""
    samples = _read_input_samples(input_path, max_samples=max_samples)
    run_dir = results_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions.jsonl"
    metrics_path = run_dir / "metrics.json"

    if reset and predictions_path.exists():
        predictions_path.unlink()

    completed = _load_existing_predictions(predictions_path)
    if completed:
        logger.info(
            "Resuming run '%s': found %d/%d already completed samples in %s",
            run_name,
            len(completed),
            len(samples),
            predictions_path,
        )

    pending = [s for s in samples if str(s["id"]) not in completed]
    use_test_time = test_time_config is not None and (
        test_time_config.best_of_n > 1
        or test_time_config.self_debug_turns > 0
        or test_time_config.schema_link_threshold > 0
    )
    effective_bs = 1 if use_test_time else max(1, int(batch_size))
    with predictions_path.open("a", encoding="utf-8") as out_fh:
        pbar = tqdm(total=len(pending), desc=f"Evaluating [{run_name}]")
        for start in range(0, len(pending), effective_bs):
            chunk = pending[start : start + effective_bs]
            tt_meta: list[dict[str, Any]] = []
            if use_test_time and test_time_config is not None:
                gens = []
                for sample in chunk:
                    tt_res = run_test_time_inference(backend, sample, test_time_config)
                    gens.append(tt_res.selected)
                    tt_meta.append(
                        {
                            "candidates_count": tt_res.candidates_count,
                            "valid_candidates_count": tt_res.valid_candidates_count,
                            "winning_cluster_votes": tt_res.winning_cluster_votes,
                            "repair_turns_used": tt_res.repair_turns_used,
                            "schema_was_pruned": tt_res.schema_was_pruned,
                        }
                    )
            else:
                chunk_messages: list[list[dict[str, str]]] = []
                for sample in chunk:
                    sql_context = str(sample.get("sql_context", ""))
                    question = str(sample.get("question", ""))
                    messages = sample.get("prompt")
                    if not isinstance(messages, list) or not messages:
                        messages = build_messages(sql_context, question)
                    chunk_messages.append(messages)
                    tt_meta.append(
                        {
                            "candidates_count": 1,
                            "valid_candidates_count": 0,
                            "winning_cluster_votes": 1,
                            "repair_turns_used": 0,
                            "schema_was_pruned": False,
                        }
                    )

                gens = (
                    backend.generate_batch(chunk_messages, chunk)
                    if effective_bs > 1
                    else [backend.generate(chunk_messages[0], chunk[0])]
                )

            for sample, gen, extra_tt in zip(chunk, gens, tt_meta, strict=True):
                sid = str(sample["id"])
                sql_context = str(sample.get("sql_context", ""))
                question = str(sample.get("question", ""))
                gold_sql = str(sample.get("gold_sql", sample.get("sql", "")))

                detailed = compute_detailed_rewards(
                    gen.text,
                    sql_context,
                    gold_sql,
                    timeout_seconds=timeout_seconds,
                    float_tol=float_tol,
                )

                row_record = {
                    "id": sid,
                    "source": sample.get("source", "unknown"),
                    "domain": sample.get("domain", "unknown"),
                    "sql_complexity": sample.get("sql_complexity", "unknown"),
                    "question": question,
                    "sql_context": sql_context,
                    "gold_sql": gold_sql,
                    "raw_response": gen.text,
                    "extracted_reasoning": detailed.parsed.reasoning,
                    "extracted_sql": detailed.parsed.sql,
                    "has_reasoning_tag": detailed.parsed.has_reasoning_tag,
                    "has_sql_tag": detailed.parsed.has_sql_tag,
                    "has_markdown_fence": detailed.parsed.has_markdown_fence,
                    "is_strict_format": detailed.parsed.is_strict_format,
                    "pred_exec_success": detailed.pred_execution.success,
                    "pred_error_type": detailed.pred_execution.error_type,
                    "pred_error_message": detailed.pred_execution.error_message,
                    "pred_timed_out": detailed.pred_execution.timed_out,
                    "pred_row_count": len(detailed.pred_execution.rows),
                    "gold_exec_success": detailed.gold_execution.success,
                    "gold_row_count": len(detailed.gold_execution.rows),
                    "is_correct": detailed.is_correct,
                    "has_hallucination": detailed.hallucination_report.has_hallucination,
                    "hallucinated_tables": detailed.hallucination_report.hallucinated_tables,
                    "hallucinated_columns": detailed.hallucination_report.hallucinated_columns,
                    "format_reward": detailed.format_reward,
                    "execution_reward": detailed.execution_reward,
                    "correctness_reward": detailed.correctness_reward,
                    "schema_hallucination_penalty": detailed.schema_hallucination_penalty,
                    "total_reward": detailed.total_reward,
                    "latency_ms": round(gen.latency_ms, 2),
                    "input_tokens": gen.input_tokens,
                    "output_tokens": gen.output_tokens,
                    "model_name": gen.model_name,
                    **extra_tt,
                }
                out_fh.write(json.dumps(row_record, ensure_ascii=False) + "\n")
                completed[sid] = row_record
            out_fh.flush()
            pbar.update(len(chunk))
        pbar.close()

    # Preserve input order for deterministic metrics & analysis
    ordered_predictions = [
        completed[str(s["id"])] for s in samples if str(s["id"]) in completed
    ]

    metrics = compute_benchmark_metrics(
        ordered_predictions,
        run_name=run_name,
        backend=backend_name,
        model_name=backend.model_name,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    logger.info("========== BENCHMARK METRICS [%s] ==========", run_name)
    logger.info("Samples evaluated      : %d", metrics["total_samples"])
    logger.info("Execution Accuracy     : %.2f%%", metrics["execution_accuracy"] * 100.0)
    logger.info("Format Compliance      : %.2f%%", metrics["format_compliance_rate"] * 100.0)
    logger.info("Syntax Error Rate      : %.2f%%", metrics["syntax_error_rate"] * 100.0)
    logger.info("Hallucination Rate     : %.2f%%", metrics["hallucination_rate"] * 100.0)
    logger.info(
        "Latency avg / p95 (ms) : %.1f / %.1f",
        metrics["avg_latency_ms"],
        metrics["p95_latency_ms"],
    )
    logger.info("Est. Cost / 10k queries: $%.4f", metrics["estimated_cost_per_10k_usd"])
    logger.info("Saved outputs to       : %s", run_dir.resolve())

    return metrics, predictions_path


def build_backend_from_args(args: argparse.Namespace, cfg: Mapping[str, Any]) -> InferenceBackend:
    """Instantiate the selected inference backend cleanly from CLI arguments + YAML config."""
    gen_cfg = cfg.get("generation", {})
    be_cfg = cfg.get("backends", {})
    temperature = float(gen_cfg.get("temperature", 0.0))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 768))
    max_retries = int(gen_cfg.get("max_retries", 3))
    retry_backoff = float(gen_cfg.get("retry_backoff_seconds", 2.0))

    if args.backend == "mock":
        return MockBackend(model_name=args.model or "mock-sql-r1-7b")
    if args.backend == "openai":
        return OpenAICompatibleBackend(
            model_name=args.model or str(be_cfg.get("openai_default_model", "gpt-4o")),
            base_url=args.base_url,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff,
        )
    if args.backend == "vllm":
        return OpenAICompatibleBackend(
            model_name=args.model or str(be_cfg.get("hf_default_model", "sql-r1-7b")),
            api_key="EMPTY",
            base_url=args.base_url or str(be_cfg.get("vllm_base_url", "http://127.0.0.1:8000/v1")),
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff,
        )
    if args.backend == "gemini":
        return GeminiBackend(
            model_name=args.model or str(be_cfg.get("gemini_default_model", "gemini-2.5-pro")),
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff,
        )
    if args.backend in {"hf", "unsloth"}:
        return LocalModelBackend(
            model_name=args.model
            or str(be_cfg.get("hf_default_model", "unsloth/Qwen2.5-Coder-7B-Instruct")),
            use_unsloth=(args.backend == "unsloth"),
            adapter_path=args.adapter_path,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def collect_comparison_table(results_dir: Path, run_names: Sequence[str] | None = None) -> str:
    """Load `metrics.json` across multiple runs and render a unified Markdown comparison table."""
    metrics_list: list[dict[str, Any]] = []
    if run_names:
        paths = [results_dir / r / "metrics.json" for r in run_names]
    else:
        paths = sorted(results_dir.glob("*/metrics.json"))
    for p in paths:
        if p.exists():
            metrics_list.append(json.loads(p.read_text(encoding="utf-8")))
    return generate_comparison_markdown(metrics_list)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic Text-to-SQL benchmark evaluation across backends."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval_config.yaml"),
        help="Path to YAML evaluation configuration.",
    )
    parser.add_argument(
        "--backend",
        choices=["mock", "openai", "gemini", "vllm", "hf", "unsloth"],
        default="mock",
        help="Inference backend to evaluate.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model identifier or local checkpoint path.",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional LoRA adapter path when using --backend hf or unsloth.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Custom OpenAI-compatible base URL (for vLLM or proxies).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input JSONL evaluation file (defaults to configs/eval_config.yaml).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Root directory for benchmark run artifacts.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Name of the evaluation run folder inside results/.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of evaluation rows to process.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for local HF/Unsloth GPU inference (e.g. 8 or 16).",
    )
    parser.add_argument(
        "--best-of-n",
        type=int,
        default=1,
        help="Number of candidate SQL generations for Best-of-N execution voting (1 disables).",
    )
    parser.add_argument(
        "--vote-temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for candidates 2..N in Best-of-N execution voting.",
    )
    parser.add_argument(
        "--self-debug-turns",
        type=int,
        default=0,
        help="Max execution-guided SQLite self-debugging repair turns per candidate.",
    )
    parser.add_argument(
        "--schema-link-threshold",
        type=int,
        default=0,
        help="Enable schema linking when DB table count exceeds this threshold (0 disables).",
    )
    parser.add_argument(
        "--schema-link-max-tables",
        type=int,
        default=8,
        help="Maximum tables retained after schema linking + FK expansion.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Discard any existing predictions.jsonl for this run_name instead of resuming.",
    )
    parser.add_argument(
        "--compare-runs",
        nargs="*",
        default=None,
        help="Instead of running inference, generate a Markdown comparison table across runs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for noisy_logger in ("httpx", "httpx2", "httpcore", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    load_dotenv()
    args = parse_args(argv)
    cfg = load_eval_config(args.config)
    results_dir = args.results_dir or Path(cfg.get("paths", {}).get("results_dir", "results"))

    if args.compare_runs is not None:
        table = collect_comparison_table(results_dir, args.compare_runs or None)
        print(table)
        out_md = results_dir / "comparison_table.md"
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(table + "\n", encoding="utf-8")
        logger.info("Wrote Markdown comparison table to %s", out_md)
        return

    input_path = args.input or Path(
        cfg.get("paths", {}).get("default_input", "data/processed/val_internal.jsonl")
    )
    safe_model_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.model or args.backend).strip("_")
    run_name = args.run_name or ("smoke_test" if args.backend == "mock" else f"{args.backend}_{safe_model_tag}")

    backend = build_backend_from_args(args, cfg)
    in_price, out_price = resolve_pricing(cfg, args.backend, backend.model_name)
    ver_cfg = cfg.get("verification", {})

    tt_cfg = TestTimeConfig(
        best_of_n=args.best_of_n,
        vote_temperature=args.vote_temperature,
        self_debug_turns=args.self_debug_turns,
        schema_link_threshold=args.schema_link_threshold,
        schema_link_max_tables=args.schema_link_max_tables,
        timeout_seconds=float(ver_cfg.get("sqlite_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        float_tol=float(ver_cfg.get("float_tol", DEFAULT_FLOAT_TOLERANCE)),
    )

    run_benchmark(
        backend=backend,
        backend_name=args.backend,
        input_path=input_path,
        results_dir=results_dir,
        run_name=run_name,
        timeout_seconds=float(ver_cfg.get("sqlite_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        float_tol=float(ver_cfg.get("float_tol", DEFAULT_FLOAT_TOLERANCE)),
        input_price_per_1m=in_price,
        output_price_per_1m=out_price,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        test_time_config=tt_cfg,
        reset=args.reset,
    )

    table = collect_comparison_table(results_dir)
    comparison_path = results_dir / "comparison_table.md"
    comparison_path.write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
