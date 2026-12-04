"""Stage 1 Supervised Fine-Tuning (SFT) script for Qwen2.5-Coder-7B-Instruct on Colab Pro A100."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml
from datasets import Dataset, load_dataset
from dotenv import load_dotenv

from sql_r1.prompts import build_sft_messages

logger = logging.getLogger(__name__)


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return cfg


def find_latest_checkpoint(output_dir: Path) -> str | None:
    """Locate the highest-step valid Hugging Face Trainer checkpoint for automatic resume."""
    if not output_dir.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if not child.is_dir():
            continue
        match = re.match(r"^checkpoint-(\d+)$", child.name)
        if match and (child / "trainer_state.json").exists():
            candidates.append((int(match.group(1)), child))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return str(candidates[0][1])


def _filter_supported_kwargs(cls: type[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs supported by the installed TRL/Transformers class signature."""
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


def _load_sft_dataset(
    local_path: Path,
    hub_dataset_repo: str | None,
    split_name: str,
) -> Dataset:
    if local_path.exists():
        records: list[dict[str, Any]] = []
        with local_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        logger.info("Loaded %d rows from %s", len(records), local_path)
        return Dataset.from_list(records)
    if hub_dataset_repo:
        logger.info("Local file %s missing; pulling split '%s' from Hub repo %s", local_path, split_name, hub_dataset_repo)
        return load_dataset(hub_dataset_repo, split=split_name)
    raise FileNotFoundError(
        f"SFT dataset not found at {local_path} and no hub_dataset_repo specified."
    )


def _format_sft_examples(dataset: Dataset, tokenizer: Any, text_field: str) -> Dataset:
    """Apply chat template to produce deterministic SFT text sequences."""

    def _map_row(example: dict[str, Any]) -> dict[str, str]:
        messages = example.get("messages")
        if not messages:
            messages = build_sft_messages(
                sql_context=str(example["sql_context"]),
                question=str(example["question"]),
                reasoning=str(example.get("reasoning", "")),
                sql=str(example.get("gold_sql", example.get("sql", ""))),
            )
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {text_field: rendered}

    return dataset.map(_map_row, desc="Formatting SFT chat templates")


def run_sft_training(
    config_path: Path,
    *,
    output_dir_override: Path | None = None,
    final_adapter_dir_override: Path | None = None,
    train_path_override: Path | None = None,
    val_path_override: Path | None = None,
    hub_dataset_repo_override: str | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    epochs_override: float | None = None,
    max_steps_override: int | None = None,
    max_seq_length_override: int | None = None,
    no_push: bool = False,
    no_resume: bool = False,
) -> None:
    """Execute Unsloth 4-bit QLoRA Supervised Fine-Tuning with auto-resume and Hub export."""
    load_dotenv()
    cfg = load_yaml_config(config_path)

    # IMPORTANT: Unsloth must be imported BEFORE trl/transformers/peft for kernel patching
    from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001
    from trl import SFTConfig, SFTTrainer

    seed = int(cfg.get("seed", 42))
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    hub_cfg = cfg.get("hub", {})

    output_dir = output_dir_override or Path(train_cfg["output_dir"])
    final_adapter_dir = final_adapter_dir_override or Path(train_cfg["final_adapter_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    final_adapter_dir.mkdir(parents=True, exist_ok=True)

    train_path = train_path_override or Path(data_cfg["train_path"])
    val_path = val_path_override or Path(data_cfg["val_path"])
    hub_ds_repo = hub_dataset_repo_override or data_cfg.get("hub_dataset_repo")
    text_field = str(data_cfg.get("dataset_text_field", "text"))

    report_to = str(train_cfg.get("report_to", "wandb"))
    if report_to == "wandb":
        wandb_key = os.environ.get("WANDB_API_KEY")
        if wandb_key:
            os.environ.setdefault("WANDB_PROJECT", os.environ.get("WANDB_PROJECT", "sql-r1-7b"))
        else:
            logger.warning("WANDB_API_KEY not set; falling back to report_to='none'.")
            report_to = "none"

    max_seq_length = (
        int(max_seq_length_override)
        if max_seq_length_override is not None
        else int(model_cfg["max_seq_length"])
    )
    logger.info(
        "Loading base model %s (4-bit=%s, max_seq_length=%d)",
        model_cfg["base_model_name"],
        model_cfg["load_in_4bit"],
        max_seq_length,
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_cfg["base_model_name"]),
        max_seq_length=max_seq_length,
        dtype=model_cfg.get("dtype"),
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.0)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=list(lora_cfg["target_modules"]),
        use_gradient_checkpointing=lora_cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state=seed,
    )

    raw_train = _load_sft_dataset(train_path, hub_ds_repo, "sft_train")
    train_ds = _format_sft_examples(raw_train, tokenizer, text_field)

    eval_ds: Dataset | None = None
    if val_path.exists() or hub_ds_repo:
        raw_val = _load_sft_dataset(val_path, hub_ds_repo, "val_internal")
        eval_ds = _format_sft_examples(raw_val, tokenizer, text_field)

    use_bf16 = bool(is_bfloat16_supported())
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "dataset_text_field": text_field,
        "max_length": max_seq_length,
        "packing": bool(data_cfg.get("packing", False)),
        "num_train_epochs": float(
            epochs_override if epochs_override is not None else train_cfg.get("num_train_epochs", 2)
        ),
        "max_steps": int(max_steps_override) if max_steps_override is not None else -1,
        "per_device_train_batch_size": int(
            batch_size_override
            if batch_size_override is not None
            else train_cfg.get("per_device_train_batch_size", 4)
        ),
        "per_device_eval_batch_size": int(
            batch_size_override
            if batch_size_override is not None
            else train_cfg.get("per_device_eval_batch_size", 4)
        ),
        "gradient_accumulation_steps": int(
            grad_accum_override
            if grad_accum_override is not None
            else train_cfg.get("gradient_accumulation_steps", 4)
        ),
        "learning_rate": float(train_cfg.get("learning_rate", 1.5e-4)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.05)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "optim": str(train_cfg.get("optim", "adamw_8bit")),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "save_strategy": "steps",
        "save_steps": int(train_cfg.get("save_steps", 100)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 3)),
        "eval_strategy": "steps" if eval_ds is not None else "no",
        "eval_steps": int(train_cfg.get("eval_steps", 100)),
        "report_to": report_to,
        "run_name": str(train_cfg.get("run_name", "sql-r1-7b-stage1-sft")),
        "seed": seed,
        "data_seed": seed,
    }

    sft_config = SFTConfig(**_filter_supported_kwargs(SFTConfig, sft_kwargs))

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_config,
    )

    resume_ckpt = None if no_resume else find_latest_checkpoint(output_dir)
    if resume_ckpt:
        logger.info("Auto-resuming SFT from latest checkpoint: %s", resume_ckpt)
    else:
        logger.info("Starting fresh SFT training run in %s", output_dir)

    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    logger.info("SFT training completed. Metrics: %s", train_result.metrics)

    logger.info("Saving final SFT LoRA adapter to %s", final_adapter_dir)
    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    if bool(hub_cfg.get("push_to_hub", False)) and not no_push:
        hf_token = os.environ.get("HF_TOKEN")
        hf_prefix = os.environ.get("HF_REPO_PREFIX", "").strip()
        if hf_token and hf_prefix:
            repo_id = f"{hf_prefix}/{hub_cfg.get('adapter_repo_suffix', 'sql-r1-7b-sft-adapter')}"
            logger.info("Pushing SFT LoRA adapter to Hugging Face Hub: %s", repo_id)
            model.push_to_hub(repo_id, token=hf_token, private=bool(hub_cfg.get("private", False)))
            tokenizer.push_to_hub(
                repo_id,
                token=hf_token,
                private=bool(hub_cfg.get("private", False)),
            )
        else:
            logger.warning("Skipping Hub push: HF_TOKEN or HF_REPO_PREFIX is unset.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 1 QLoRA SFT for SQL-R1-7B.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sft_config.yaml"),
        help="Path to YAML SFT config.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Override checkpoint dir.")
    parser.add_argument("--final-adapter-dir", type=Path, default=None, help="Override final adapter dir.")
    parser.add_argument("--train-path", type=Path, default=None, help="Override train JSONL path.")
    parser.add_argument("--val-path", type=Path, default=None, help="Override val JSONL path.")
    parser.add_argument("--hub-dataset-repo", type=str, default=None, help="HF Hub dataset repo.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation.")
    parser.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument("--max-seq-length", type=int, default=None, help="Override max_seq_length.")
    parser.add_argument("--no-push", action="store_true", help="Disable pushing adapter to Hub.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    run_sft_training(
        args.config,
        output_dir_override=args.output_dir,
        final_adapter_dir_override=args.final_adapter_dir,
        train_path_override=args.train_path,
        val_path_override=args.val_path,
        hub_dataset_repo_override=args.hub_dataset_repo,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        epochs_override=args.epochs,
        max_steps_override=args.max_steps,
        max_seq_length_override=args.max_seq_length,
        no_push=args.no_push,
        no_resume=args.no_resume,
    )


if __name__ == "__main__":
    main()
