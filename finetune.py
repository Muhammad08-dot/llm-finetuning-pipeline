"""LoRA / QLoRA parameter-efficient fine-tuning of causal language models.

The fine-tuning workflow is driven by :class:`FinetuneConfig`, which can be
built programmatically (see ``examples/quickstart_finetune.py``) or from the
command line:

    # Defaults: Llama-2-7B, Dolly-15k, 8-bit quantization
    python finetune.py

    # Mock data + a small model, suitable for CPU smoke tests
    python finetune.py --model-name gpt2 --dataset-mode mock --use-8bit false

    # Full run on a local HuggingFace dataset
    python finetune.py --model-name mistralai/Mistral-7B-v0.1 \
        --dataset-name your-org/your-dataset --output-dir ./outputs/mistral
"""

import argparse
import os
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

from dataset import prepare_instruction_dataset, prepare_mock_dataset

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


DEFAULT_MODEL = os.getenv("MODEL_NAME", "meta-llama/Llama-2-7b-hf")
DEFAULT_DATASET = os.getenv("DATASET_NAME", "databricks/databricks-dolly-15k")


def _env_bool(name, default):
    """Parse a boolean env var, falling back to ``default`` when unset."""
    value = os.getenv(name, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass
class FinetuneConfig:
    """Configuration for the LoRA/QLoRA fine-tuning workflow."""

    # Model / tokenizer
    model_name: str = DEFAULT_MODEL
    tokenizer_name: str = ""
    dataset_mode: str = "hub"                # "hub" (download) or "mock" (synthetic)
    dataset_name: str = DEFAULT_DATASET
    num_mock_examples: int = 8

    # Output locations
    output_dir: str = field(default_factory=lambda: os.getenv("OUTPUT_DIR", "./lora_adapters"))
    final_adapter_dir: str = field(default_factory=lambda: os.getenv("FINAL_ADAPTER_DIR", "./lora_adapters_final"))

    # Compute
    use_8bit: bool = field(default_factory=lambda: _env_bool("USE_8BIT", True))
    fp16: bool = field(default_factory=lambda: _env_bool("FP16", True))
    use_wandb: Optional[bool] = None

    # LoRA hyperparameters
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])

    # Training hyperparameters
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    optim: str = "paged_adamw_32bit"
    max_seq_length: int = 512
    max_steps: Optional[int] = 500            # set to None to train by epochs
    num_train_epochs: float = 1.0
    save_steps: int = 100
    logging_steps: int = 10
    max_grad_norm: float = 0.3
    warmup_ratio: float = 0.03
    group_by_length: bool = True
    lr_scheduler_type: str = "cosine"


def run_lora_finetune(config: Optional[FinetuneConfig] = None) -> str:
    """Run the full LoRA/QLoRA fine-tuning workflow and return the adapter path."""
    if config is None:
        config = FinetuneConfig()

    model_name = config.model_name
    tokenizer_name = config.tokenizer_name or model_name
    print(f"🚀 Initializing LoRA Fine-Tuning Pipeline for {model_name} 🚀")

    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    # 2. Prepare Dataset
    if config.dataset_mode == "mock":
        train_dataset = prepare_mock_dataset(
            tokenizer, num_examples=config.num_mock_examples
        )
    else:
        train_dataset = prepare_instruction_dataset(
            tokenizer, dataset_name=config.dataset_name
        )

    # 3. Load Model (8-bit quantized on GPU, plain fp16/fp32 otherwise)
    if config.use_8bit:
        print("Loading Base Model (8-bit Quantized)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            load_in_8bit=True,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        print("Loading Base Model...")
        load_kwargs = {"torch_dtype": torch.float16} if config.fp16 else {}
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    # 4. Setup PEFT/LoRA Config
    print("Applying PEFT LoRA Adapters...")
    lora_config = LoraConfig(
        r=config.r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # 5. Define Training Arguments
    training_kwargs = dict(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        optim=config.optim,
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        learning_rate=config.learning_rate,
        fp16=config.fp16,
        max_grad_norm=config.max_grad_norm,
        warmup_ratio=config.warmup_ratio,
        group_by_length=config.group_by_length,
        lr_scheduler_type=config.lr_scheduler_type,
    )
    if config.max_steps is not None:
        training_kwargs["max_steps"] = config.max_steps
    else:
        training_kwargs["num_train_epochs"] = config.num_train_epochs
    if config.use_wandb:
        if os.getenv("WANDB_API_KEY"):
            training_kwargs["report_to"] = "wandb"
        else:
            print("⚠️  WANDB_API_KEY not set — skipping W&B logging.")
    training_args = TrainingArguments(**training_kwargs)

    # 6. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        tokenizer=tokenizer,
        args=training_args,
    )

    # 7. Start Training
    print("Starting Training Loop...")
    trainer.train()

    # 8. Save final adapters
    print(f"Saving Fine-tuned Adapters to {config.final_adapter_dir}...")
    trainer.model.save_pretrained(config.final_adapter_dir)
    print("Fine-tuning Complete! 🎉")
    return config.final_adapter_dir


def main():
    parser = argparse.ArgumentParser(
        description="LoRA/QLoRA fine-tune a causal language model."
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer-name", default="")
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET)
    parser.add_argument(
        "--dataset-mode", choices=["hub", "mock"], default="hub",
        help="Load from the Hub, or build a synthetic dataset ('mock').",
    )
    parser.add_argument("--num-mock-examples", type=int, default=8)
    parser.add_argument("--output-dir", default="./lora_adapters")
    parser.add_argument("--final-adapter-dir", default="./lora_adapters_final")
    parser.add_argument("--use-8bit", choices=["true", "false"], default=None)
    parser.add_argument("--fp16", choices=["true", "false"], default=None)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging (requires WANDB_API_KEY).")
    args = parser.parse_args()

    config = FinetuneConfig(
        model_name=args.model_name,
        tokenizer_name=args.tokenizer_name,
        dataset_mode=args.dataset_mode,
        dataset_name=args.dataset_name,
        num_mock_examples=args.num_mock_examples,
        output_dir=args.output_dir,
        final_adapter_dir=args.final_adapter_dir,
        max_steps=args.max_steps if args.max_steps not in (None, -1) else None,
        num_train_epochs=args.num_train_epochs or 1.0,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
    )
    if args.use_8bit is not None:
        config.use_8bit = args.use_8bit == "true"
    if args.fp16 is not None:
        config.fp16 = args.fp16 == "true"
    if args.wandb:
        config.use_wandb = True

    run_lora_finetune(config)


if __name__ == "__main__":
    main()