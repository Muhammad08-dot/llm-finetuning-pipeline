"""Dataset loading, prompt formatting and tokenization for instruction fine-tuning.

Two sources of data are supported:

* ``prepare_instruction_dataset`` -- any HuggingFace Hub instruction dataset
  (ShareGPT / Alpaca style) downloaded via ``datasets.load_dataset``.
* ``prepare_mock_dataset`` -- a fully synthetic instruction dataset used for
  smoke tests and the quickstart example. No network access required.

CLI usage (export a formatted dataset to JSONL):

    python dataset.py --mode mock --num-examples 16 --output data/mock.jsonl
    python dataset.py --dataset-name databricks/databricks-dolly-15k --output data/train.jsonl
"""

import os
from datasets import load_dataset

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_DATASET = "databricks/databricks-dolly-15k"

MOCK_INSTRUCTION_PAIRS = [
    ("What is the capital of France?", "Paris."),
    ("What is 2 + 2?", "4."),
    ("Name one ocean.", "Pacific Ocean."),
    ("How many sides does a triangle have?", "Three."),
    ("What is the largest planet in our solar system?", "Jupiter."),
    ("What does CPU stand for?", "Central Processing Unit."),
]


def format_prompt(example):
    """Format a raw instruction-tuning example into the training prompt template."""
    instruction = example.get('instruction', '')
    context = example.get('context', '')
    response = example.get('response', '')

    prompt = f"### Instruction:\n{instruction}\n\n"
    if context:
        prompt += f"### Context:\n{context}\n\n"
    prompt += f"### Response:\n{response}"

    return {"text": prompt}


def generate_mock_examples(num_examples=8):
    """Create ``num_examples`` synthetic instruction-tuning examples."""
    examples = []
    for i in range(num_examples):
        instruction, response = MOCK_INSTRUCTION_PAIRS[i % len(MOCK_INSTRUCTION_PAIRS)]
        examples.append(
            {"instruction": instruction, "context": "", "response": response}
        )
    return examples


def build_mock_dataset(num_examples=8):
    """Return a formatted dataset built from synthetic examples (no downloads)."""
    from datasets import Dataset

    examples = generate_mock_examples(num_examples)
    return Dataset.from_list([format_prompt(example) for example in examples])


def prepare_mock_dataset(tokenizer, num_examples=8, max_length=512):
    """Build and tokenize a synthetic instruction dataset for Causal LM fine-tuning."""
    print(f"Building mock dataset with {num_examples} examples...")
    formatted_dataset = build_mock_dataset(num_examples)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    return formatted_dataset.map(tokenize, batched=True)


def prepare_instruction_dataset(tokenizer, dataset_name=DEFAULT_DATASET):
    """Loads and formats an instruction-tuning dataset for Causal LM fine-tuning."""
    print(f"Loading dataset: {dataset_name}...")
    dataset = load_dataset(dataset_name, split="train")

    print("Formatting prompts...")
    formatted_dataset = dataset.map(format_prompt)

    print("Tokenizing dataset...")
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=512,
        )

    tokenized_dataset = formatted_dataset.map(tokenize, batched=True)
    return tokenized_dataset


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Prepare an instruction-tuning dataset and export it as JSONL."
    )
    parser.add_argument(
        "--dataset-name",
        default=DEFAULT_DATASET,
        help="HuggingFace dataset id to load when --mode hub (default: %(default)s).",
    )
    parser.add_argument(
        "--mode",
        choices=["hub", "mock"],
        default="hub",
        help="Load from the Hub, or build a synthetic dataset (default: %(default)s).",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=8,
        help="Number of synthetic examples when --mode mock (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        default="data/train.jsonl",
        help="Output JSONL path (default: %(default)s).",
    )
    args = parser.parse_args()

    if args.mode == "mock":
        dataset = build_mock_dataset(args.num_examples)
    else:
        print(f"Loading dataset: {args.dataset_name}...")
        dataset = load_dataset(args.dataset_name, split="train").map(format_prompt)

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dataset.to_json(output_path, lines=True)
    print(f"Prepared {len(dataset)} formatted examples -> {output_path}")


if __name__ == "__main__":
    main()