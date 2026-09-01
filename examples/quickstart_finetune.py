"""Quickstart: run the full LoRA fine-tuning workflow end-to-end and run inference.

This script drives the exact same pipeline as ``finetune.run_lora_finetune``,
but is designed to run on a plain laptop (CPU only, no GPU required):

* Base model: ``hf-internal-testing/tiny-random-gpt2`` -- a ~2M-parameter
  model, so the download and the training step are both fast.
* Dataset: fully synthetic instruction examples generated in memory
  (``dataset.prepare_mock_dataset``), so no dataset download is required.
* Quantization and fp16 are disabled so it works without CUDA.

When training finishes the saved LoRA adapter weights are reloaded with
``PeftModel`` and used to generate a completion. You can reuse the --infer-only
flag to skip training and just reload the previously saved adapters.

Usage:

    python examples/quickstart_finetune.py             # train + inference
    python examples/quickstart_finetune.py --infer-only  # reload + inference
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetune import FinetuneConfig, run_lora_finetune

BASE_MODEL = "hf-internal-testing/tiny-random-gpt2"
TOKENIZER = "gpt2"
OUTPUT_DIR = "outputs/quickstart"
ADAPTER_DIR = os.path.join(OUTPUT_DIR, "adapters")

PROMPT = "What is the capital of France?"


def build_config():
    """A CPU-friendly configuration using a tiny model and mock data."""
    return FinetuneConfig(
        model_name=BASE_MODEL,
        tokenizer_name=TOKENIZER,
        dataset_mode="mock",
        num_mock_examples=8,
        output_dir=os.path.join(OUTPUT_DIR, "checkpoints"),
        final_adapter_dir=ADAPTER_DIR,
        use_8bit=False,
        fp16=False,
        optim="adamw_torch",
        target_modules=["c_attn"],
        max_seq_length=512,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=None,
        num_train_epochs=1,
        save_steps=2,
        logging_steps=1,
        use_wandb=False,
    )


def run_inference(config):
    """Reload the saved LoRA adapters and generate a completion."""
    print("\nLoading fine-tuned adapters...")
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name or config.model_name)
    base_model = AutoModelForCausalLM.from_pretrained(config.model_name)
    model = PeftModel.from_pretrained(base_model, config.final_adapter_dir)
    model.eval()

    inputs = tokenizer(PROMPT, return_tensors="pt")
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=32, do_sample=False)

    print(f"\nPrompt : {PROMPT}")
    print(f"Output : {tokenizer.decode(outputs[0], skip_special_tokens=True)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--infer-only",
        action="store_true",
        help="Skip training and only reload the saved adapters for inference.",
    )
    args = parser.parse_args()

    config = build_config()

    if not args.infer_only:
        adapter_path = run_lora_finetune(config)
        print(f"\nAdapters saved to: {adapter_path}")
    else:
        if not os.path.isdir(config.final_adapter_dir):
            sys.exit(
                f"No adapters found at {config.final_adapter_dir}. "
                "Run the script without --infer-only first to train them."
            )

    run_inference(config)


if __name__ == "__main__":
    main()