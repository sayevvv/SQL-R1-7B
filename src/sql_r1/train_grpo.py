"""Stage 2 Group Relative Policy Optimization (GRPO) with deterministic SQLite execution rewards."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml
from datasets import Dataset, load_dataset
from dotenv import load_dotenv

from sql_r1.prompts import build_messages
from sql_r1.schema_linker import link_schema
from sql_r1.train_sft import find_latest_checkpoint
from sql_r1.verifier import (
    correctness_reward_func,
    execution_reward_func,
    format_reward_func,
    schema_hallucination_penalty_func,
)

logger = logging.getLogger(__name__)


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return cfg


def _filter_supported_kwargs(cls: type[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs to those accepted by the installed TRL GRPOConfig constructor."""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    filtered: dict[str, Any] = {}
    for key, val in kwargs.items():
        if key in params:
            filtered[key] = val
        else:
            logger.debug("Omitting unsupported kwarg '%s' for %s", key, cls.__name__)
    return filtered


def _load_grpo_dataset(
    local_path: Path,
    hub_dataset_repo: str | None,
    *,
    curriculum_hard_first: bool = False,
    schema_link_threshold: int = 6,
    schema_link_max_tables: int = 6,
    max_prompt_chars: int = 3400,
) -> Dataset:
    if local_path.exists():
        records: list[dict[str, Any]] = []
        with local_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        logger.info("Loaded %d GRPO training records from %s", len(records), local_path)
        ds = Dataset.from_list(records)
    elif hub_dataset_repo:
        logger.info("Pulling 'grpo_train' split from Hub dataset %s", hub_dataset_repo)
        ds = load_dataset(hub_dataset_repo, split="grpo_train")
    else:
        raise FileNotFoundError(
            f"GRPO dataset not found at {local_path} and no hub_dataset_repo specified."
        )

    if curriculum_hard_first and "sql_complexity" in ds.column_names:
        priority = {
            "window functions": 0,
            "subqueries": 1,
            "ctes": 2,
            "multiple_joins": 3,
            "set operations": 4,
            "aggregation": 5,
        }
        indices = sorted(
            range(len(ds)),
            key=lambda i: (
                priority.get(str(ds[i].get("sql_complexity", "")).strip().lower(), 6),
                -float(ds[i].get("difficulty_score", 0.0)),
            ),
        )
        ds = ds.select(indices)
        logger.info(
            "Applied hard-first GRPO curriculum ordering (window functions -> subqueries -> CTEs -> joins)."
        )

    # Ensure each row carries canonical prompt, sql_context, and gold_sql columns for reward_funcs
    # Automatically schema-link very wide schemas (>6 tables) so prompts never overflow Unsloth RoPE cache
    def _ensure_columns(example: dict[str, Any]) -> dict[str, Any]:
        sql_context = str(example["sql_context"])
        question = str(example["question"])
        gold_sql = str(example.get("gold_sql", example.get("sql", "")))
        link_res = link_schema(
            sql_context,
            question,
            threshold_tables=schema_link_threshold,
            max_tables=schema_link_max_tables,
        )
        prompt_ctx = link_res.pruned_context
        prompt = (
            build_messages(prompt_ctx, question)
            if link_res.was_pruned or not example.get("prompt")
            else example["prompt"]
        )
        return {
            "prompt": prompt,
            "sql_context": sql_context,
            "gold_sql": gold_sql,
            "_prompt_chars": len(prompt_ctx) + len(question),
        }

    keep_cols = {"prompt", "sql_context", "gold_sql", "id", "sql_complexity"}
    drop_cols = [c for c in ds.column_names if c not in keep_cols]
    ds = ds.map(_ensure_columns, remove_columns=drop_cols, desc="Preparing GRPO prompt columns")
    before_len = len(ds)
    ds = ds.filter(lambda ex: int(ex["_prompt_chars"]) <= max_prompt_chars)
    ds = ds.remove_columns(["_prompt_chars"])
    if len(ds) < before_len:
        logger.info(
            "Filtered %d oversized GRPO prompts (>%d chars) to protect GPU RoPE budget (%d remaining).",
            before_len - len(ds),
            max_prompt_chars,
            len(ds),
        )
    return ds


def run_grpo_training(
    config_path: Path,
    *,
    sft_adapter_override: str | None = None,
    output_dir_override: Path | None = None,
    final_adapter_dir_override: Path | None = None,
    train_path_override: Path | None = None,
    hub_dataset_repo_override: str | None = None,
    max_steps_override: int | None = None,
    grad_accum_override: int | None = None,
    num_generations_override: int | None = None,
    max_completion_length_override: int | None = None,
    curriculum_hard_first_override: bool | None = None,
    no_vllm: bool = False,
    no_push: bool = False,
    no_resume: bool = False,
) -> None:
    """Load the Stage 1 SFT adapter and optimize execution accuracy via GRPO."""
    load_dotenv()
    cfg = load_yaml_config(config_path)

    # IMPORTANT: Unsloth must be imported BEFORE trl/transformers/peft for kernel patching
    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001
    from peft import set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from trl import GRPOConfig, GRPOTrainer

    seed = int(cfg.get("seed", 42))
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    grpo_cfg = cfg["grpo"]
    hub_cfg = cfg.get("hub", {})

    output_dir = output_dir_override or Path(grpo_cfg["output_dir"])
    final_adapter_dir = final_adapter_dir_override or Path(grpo_cfg["final_adapter_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    final_adapter_dir.mkdir(parents=True, exist_ok=True)

    train_path = train_path_override or Path(data_cfg["train_path"])
    hub_ds_repo = hub_dataset_repo_override or data_cfg.get("hub_dataset_repo")
    sft_adapter_ref = sft_adapter_override or str(model_cfg["sft_adapter_path"])

    use_vllm = bool(grpo_cfg.get("use_vllm", True)) and not no_vllm
    fast_inference = bool(model_cfg.get("fast_inference", True)) and use_vllm

    report_to = str(grpo_cfg.get("report_to", "wandb"))
    if report_to == "wandb":
        if os.environ.get("WANDB_API_KEY"):
            os.environ.setdefault("WANDB_PROJECT", os.environ.get("WANDB_PROJECT", "sql-r1-7b"))
        else:
            logger.warning("WANDB_API_KEY not set; falling back to report_to='none'.")
            report_to = "none"

    lora_rank = int(lora_cfg["r"])
    max_seq_length = int(model_cfg["max_seq_length"])

    logger.info(
        "Loading base model %s for GRPO (fast_inference=%s, lora_rank=%d)",
        model_cfg["base_model_name"],
        fast_inference,
        lora_rank,
    )
    from_pretrained_kwargs: dict[str, Any] = {
        "model_name": str(model_cfg["base_model_name"]),
        "max_seq_length": max_seq_length,
        "load_in_4bit": bool(model_cfg.get("load_in_4bit", True)),
    }
    if fast_inference:
        from_pretrained_kwargs["fast_inference"] = True
        from_pretrained_kwargs["max_lora_rank"] = lora_rank
        from_pretrained_kwargs["gpu_memory_utilization"] = float(
            model_cfg.get("gpu_memory_utilization", 0.55)
        )
    model, tokenizer = FastLanguageModel.from_pretrained(**from_pretrained_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.0)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=list(lora_cfg["target_modules"]),
        use_gradient_checkpointing=lora_cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state=seed,
    )

    # Inject Stage 1 SFT LoRA adapter weights into the patched Unsloth PEFT model
    resume_ckpt = None if no_resume else find_latest_checkpoint(output_dir)
    if resume_ckpt is None:
        logger.info("Loading Stage 1 SFT adapter weights from: %s", sft_adapter_ref)
        hf_token = os.environ.get("HF_TOKEN")
        load_kwargs = {"token": hf_token} if (hf_token and not Path(sft_adapter_ref).exists()) else {}
        sft_weights = load_peft_weights(sft_adapter_ref, **load_kwargs)
        incompatible = set_peft_model_state_dict(model, sft_weights, adapter_name="default")
        if incompatible.unexpected_keys:
            logger.warning(
                "Unexpected keys when loading SFT adapter: %s", incompatible.unexpected_keys[:10]
            )
        logger.info("Successfully initialized GRPO policy from Stage 1 SFT adapter.")
    else:
        logger.info(
            "Found existing GRPO checkpoint %s; trainer will resume policy + optimizer state.",
            resume_ckpt,
        )

    use_curriculum = (
        curriculum_hard_first_override
        if curriculum_hard_first_override is not None
        else bool(data_cfg.get("curriculum_hard_first", False))
    )
    train_ds = _load_grpo_dataset(
        train_path,
        hub_ds_repo,
        curriculum_hard_first=use_curriculum,
    )

    # Four modular deterministic reward functions logged individually in Weights & Biases
    reward_funcs = [
        format_reward_func,
        execution_reward_func,
        correctness_reward_func,
        schema_hallucination_penalty_func,
    ]

    use_bf16 = bool(is_bfloat16_supported())
    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(grpo_cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(
            grad_accum_override
            if grad_accum_override is not None
            else grpo_cfg.get("gradient_accumulation_steps", 4)
        ),
        "num_generations": int(
            num_generations_override
            if num_generations_override is not None
            else grpo_cfg.get("num_generations", 4)
        ),
        "max_prompt_length": int(grpo_cfg.get("max_prompt_length", 1024)),
        "max_completion_length": int(
            max_completion_length_override
            if max_completion_length_override is not None
            else grpo_cfg.get("max_completion_length", 768)
        ),
        "num_train_epochs": float(grpo_cfg.get("num_train_epochs", 1)),
        "max_steps": int(
            max_steps_override if max_steps_override is not None else grpo_cfg.get("max_steps", 500)
        ),
        "learning_rate": float(grpo_cfg.get("learning_rate", 5.0e-6)),
        "lr_scheduler_type": str(grpo_cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(grpo_cfg.get("warmup_ratio", 0.08)),
        "weight_decay": float(grpo_cfg.get("weight_decay", 0.01)),
        "adam_beta1": float(grpo_cfg.get("adam_beta1", 0.9)),
        "adam_beta2": float(grpo_cfg.get("adam_beta2", 0.99)),
        "max_grad_norm": float(grpo_cfg.get("max_grad_norm", 0.5)),
        "optim": str(grpo_cfg.get("optim", "adamw_8bit")),
        "temperature": float(grpo_cfg.get("temperature", 0.9)),
        "beta": float(grpo_cfg.get("beta", 0.04)),
        "use_vllm": use_vllm,
        "vllm_mode": str(grpo_cfg.get("vllm_mode", "colocate")),
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "logging_steps": int(grpo_cfg.get("logging_steps", 1)),
        "save_strategy": str(grpo_cfg.get("save_strategy", "steps")),
        "save_steps": int(grpo_cfg.get("save_steps", 50)),
        "save_total_limit": int(grpo_cfg.get("save_total_limit", 4)),
        "report_to": report_to,
        "run_name": str(grpo_cfg.get("run_name", "sql-r1-7b-stage2-grpo")),
        "seed": seed,
        "data_seed": seed,
    }

    training_args = GRPOConfig(**_filter_supported_kwargs(GRPOConfig, grpo_kwargs))

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_ds,
    )

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    logger.info("GRPO training completed. Metrics: %s", train_result.metrics)

    logger.info("Saving final GRPO LoRA adapter to %s", final_adapter_dir)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    if bool(hub_cfg.get("push_to_hub", False)) and not no_push:
        hf_token = os.environ.get("HF_TOKEN")
        hf_prefix = os.environ.get("HF_REPO_PREFIX", "").strip()
        if hf_token and hf_prefix:
            repo_id = f"{hf_prefix}/{hub_cfg.get('adapter_repo_suffix', 'sql-r1-7b-grpo-adapter')}"
            logger.info("Pushing GRPO LoRA adapter to Hugging Face Hub: %s", repo_id)
            model.push_to_hub(repo_id, token=hf_token, private=bool(hub_cfg.get("private", False)))
            tokenizer.push_to_hub(
                repo_id,
                token=hf_token,
                private=bool(hub_cfg.get("private", False)),
            )
        else:
            logger.warning("Skipping Hub push: HF_TOKEN or HF_REPO_PREFIX is unset.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 GRPO training for SQL-R1-7B.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/grpo_config.yaml"),
        help="Path to YAML GRPO config.",
    )
    parser.add_argument("--sft-adapter", type=str, default=None, help="Override SFT adapter path/repo.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override checkpoint dir.")
    parser.add_argument("--final-adapter-dir", type=Path, default=None, help="Override final adapter dir.")
    parser.add_argument("--train-path", type=Path, default=None, help="Override GRPO JSONL path.")
    parser.add_argument("--hub-dataset-repo", type=str, default=None, help="HF Hub dataset repo.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max GRPO steps.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation.")
    parser.add_argument("--num-generations", type=int, default=None, help="Override num_generations.")
    parser.add_argument("--max-completion-length", type=int, default=None, help="Override max_completion_length.")
    parser.add_argument(
        "--curriculum-hard-first",
        action="store_true",
        default=None,
        help="Order GRPO prompts prioritizing window functions, subqueries, and CTEs.",
    )
    parser.add_argument("--no-vllm", action="store_true", help="Disable colocated vLLM rollouts.")
    parser.add_argument("--no-push", action="store_true", help="Disable pushing adapter to Hub.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    run_grpo_training(
        args.config,
        sft_adapter_override=args.sft_adapter,
        output_dir_override=args.output_dir,
        final_adapter_dir_override=args.final_adapter_dir,
        train_path_override=args.train_path,
        hub_dataset_repo_override=args.hub_dataset_repo,
        max_steps_override=args.max_steps,
        grad_accum_override=args.grad_accum,
        num_generations_override=args.num_generations,
        max_completion_length_override=args.max_completion_length,
        curriculum_hard_first_override=args.curriculum_hard_first,
        no_vllm=args.no_vllm,
        no_push=args.no_push,
        no_resume=args.no_resume,
    )


if __name__ == "__main__":
    main()
