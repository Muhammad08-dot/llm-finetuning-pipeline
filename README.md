<div align="center">
  <h1>🧠 LLM Fine-Tuning Pipeline</h1>
  <p><strong>An end-to-end platform for parameter-efficient fine-tuning (PEFT) of open-source LLMs.</strong></p>
</div>

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Repository Layout](#-repository-layout)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Environment Configuration](#-environment-configuration)
- [Hardware Requirements](#-hardware-requirements)
- [Usage](#-usage)
  - [Quickstart (recommended)](#quickstart-recommended)
  - [Dataset Preparation (CLI)](#dataset-preparation-cli)
  - [Fine-tuning (CLI)](#fine-tuning-cli)
  - [Fine-tuning (Programmatic API)](#fine-tuning-programmatic-api)
  - [Inference](#inference)
  - [Streamlit Dashboard](#streamlit-dashboard)
- [Testing](#-testing)
- [Outputs](#-outputs)
- [FAQ & Troubleshooting](#-faq--troubleshooting)
- [License](#-license)

## 🌍 Overview

Fine-tune open-source large language models (such as Llama, Mistral, and Gemma) on custom instruction datasets using consumer hardware. The pipeline implements **LoRA** and **QLoRA (Quantized Low-Rank Adaptation)** to drastically reduce VRAM requirements while keeping model quality close to full fine-tuning.

The repo provides:

- A **CLI** for dataset preparation and fine-tuning.
- A **programmatic API** (`FinetuneConfig`) for embedding the workflow into your own scripts.
- A **running quickstart example** with mock data that works on CPU without a GPU.
- A **Streamlit dashboard** for interactive configuration and monitoring.
- A **pytest suite** that runs without installing heavy ML libraries.

## 🏗️ Architecture

The pipeline is a linear, stage-by-stage process:

```
┌──────────────────┐    ┌─────────────────────────┐    ┌──────────────────────────────┐
│  1. Dataset      │───▶│  2. Tokenization &      │───▶│  3. LoRA / QLoRA             │
│     Loading      │    │     Preprocessing        │    │     Fine-tuning              │
│  dataset.py      │    │  dataset.py / tokenizer  │    │  finetune.py + PEFT + TRL   │
└──────────────────┘    └─────────────────────────┘    └──────────────┬───────────────┘
                                                                      │
                                                                      ▼
┌──────────────────┐    ┌─────────────────────────┐    ┌──────────────────────────────┐
│  5. Streamlit UI │    │  4. Evaluation & Export │◀───│  trained LoRA adapter weights │
│  streamlit_app.py│    │  finetune.py            │    │  /lora_adapters_final         │
└──────────────────┘    └─────────────────────────┘    └──────────────────────────────┘
```

1. **Dataset Loading** (`dataset.py`) — Loads instruction datasets from the HuggingFace Hub (Alpaca/ShareGPT style) or generates a fully synthetic dataset in memory. Every raw example is normalized through `format_prompt` into a uniform `### Instruction:` / `### Context:` / `### Response:` template.
2. **Tokenization & Preprocessing** (`dataset.py`) — The formatted prompts are tokenized with padding/truncation to a fixed `max_seq_length`, ready for the trainer.
3. **LoRA / QLoRA Fine-tuning** (`finetune.py`) — A base causal LM is loaded in fp16 or 8-bit quantization, wrapped with a PEFT LoRA adapter targeting the attention projections, and trained with `trl.SFTTrainer`. Details are fully configurable through `FinetuneConfig`.
4. **Evaluation & Export** (`finetune.py`) — The trained adapter weights are saved with `save_pretrained` to `final_adapter_dir`; they can later be merged into the base model or pushed to the Hub.
5. **Streamlit UI** (`streamlit_app.py`) — A dashboard to configure hyperparameters and visualize training.

## 📁 Repository Layout

```
.
├── dataset.py                  # Dataset loading, prompt formatting, tokenization, mock data, export CLI
├── finetune.py                 # FinetuneConfig + run_lora_finetune(), training & export CLI
├── main.py                     # General-purpose app entry point
├── streamlit_app.py            # Streamlit dashboard (UI)
├── examples/
│   └── quickstart_finetune.py  # Runnable CPU quickstart: mock data → train → inference
├── tests/                      # pytest unit tests
├── .env.example                # Environment template (HF_TOKEN, WANDB_API_KEY, device config)
└── requirements.txt
```

## ✨ Features

- **Quantization support:** 4-bit / 8-bit QLoRA via `bitsandbytes`.
- **PEFT / LoRA:** efficient fine-tuning that targets specific attention modules, with a trainable parameter count of ~1% or less.
- **Dataset integration:** load ShareGPT/Alpaca-style JSONL/parquet from the Hub, or generate synthetic mock data offline.
- **Configurable training:** epochs, learning rate, batch size, max sequence length, gradient accumulation, scheduler, and more — via CLI or `FinetuneConfig`.
- **Programmatic API + CLI:** both `python finetune.py` and `run_lora_finetune(FinetuneConfig(...))` give access to the same workflow.
- **Interactive UI:** configure hyperparameters and inspect training config/metrics in Streamlit.
- **Experiment tracking:** optional Weights & Biases logging via `WANDB_API_KEY`.

## 🛠️ Tech Stack

| Layer      | Libraries                                                                                    |
|------------|----------------------------------------------------------------------------------------------|
| ML backend | HuggingFace [Transformers](https://huggingface.co/), [TRL](https://huggingface.co/docs/trl/index), [PEFT](https://huggingface.co/docs/peft/index), [Datasets](https://huggingface.co/docs/datasets/) |
| Performance| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), [Accelerate](https://huggingface.co/docs/accelerate/index), PyTorch |
| Frontend   | [Streamlit](https://streamlit.io/)                                                             |
| Tracking   | Weights & Biases (W&B), [python-dotenv](https://pypi.org/project/python-dotenv/)               |
| Testing    | [pytest](https://docs.pytest.org/)                                                             |

## 📦 Installation

> **Prerequisites:** Python 3.10+ and `pip`. A CUDA GPU is only required for quantized training — the quickstart and mock runs work on CPU.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Muhammad08-dot/llm-finetuning-pipeline.git
   cd llm-finetuning-pipeline
   ```

2. **Create and activate a virtual environment.**

   Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Upgrade pip and install dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Configure environment variables** (optional but recommended — see [Environment Configuration](#-environment-configuration)):
   ```bash
   cp .env.example .env
   ```

5. **Verify the install with a CPU quickstart:**
   ```bash
   python examples/quickstart_finetune.py
   ```

## 🔐 Environment Configuration

Copy `.env.example` to `.env`, fill in your secrets, and the pipeline loads them automatically (via `python-dotenv`).

| Variable            | Required | Description                                                                                      |
|---------------------|----------|--------------------------------------------------------------------------------------------------|
| `HF_TOKEN`          | For gated models (e.g. `meta-llama/*`) | HuggingFace access token, <https://huggingface.co/settings/tokens>.             |
| `WANDB_API_KEY`     | For W&B logging | Weights & Biases key enabling `report_to="wandb"`.                          |
| `WANDB_PROJECT`     | No       | W&B project name (default `llm-finetuning-pipeline`).                                              |
| `WANDB_ENTITY`      | No       | W&B team/entity name.                                                                             |
| `CUDA_VISIBLE_DEVICES` | No    | Comma-separated GPU ids exposed to PyTorch (e.g. `0,1`).                                           |
| `USE_8BIT`          | No       | `true`/`false` — enable 8-bit QLoRA loading (default `true`; requires CUDA).                      |
| `FP16`              | No       | `true`/`false` — fp16 mixed precision (default `true`; GPU only).                                 |
| `MODEL_NAME`        | No       | Default base model for CLI runs.                                                                  |
| `DATASET_NAME`      | No       | Default Hub dataset for CLI runs.                                                                 |
| `OUTPUT_DIR`        | No       | Default training checkpoint directory.                                                            |
| `FINAL_ADAPTER_DIR` | No       | Default directory for the saved LoRA adapters.                                                    |

`.env` is never committed — it is listed in `.gitignore`.

## 🖥️ Hardware Requirements

The table shows rough minimums for a **7B-parameter** base model. QLoRA/LoRA dramatically reduce the memory footprint compared with full fine-tuning.

| Scenario               | Method       | Min. GPU VRAM | Min. RAM  | Recommended GPU            | Notes                                                            |
|------------------------|--------------|---------------|-----------|----------------------------|------------------------------------------------------------------|
| **Full fine-tuning**   | Full         | 60+ GB        | 64 GB     | NVIDIA A100 80GB / H100    | Requires multiple high-end GPUs; rarely practical on consumer HW.|
| **LoRA (8-bit)**       | LoRA + 8-bit | 12–16 GB      | 32 GB     | RTX 4070 / 4080            | fp16 + `load_in_8bit`; ~1% trainable params.                     |
| **QLoRA (4-bit)**      | QLoRA + 4-bit| 8–10 GB       | 32 GB     | RTX 3060 12GB / RTX 4070   | `bitsandbytes` 4-bit NF4; lowest VRAM footprint.                 |
| **CPU-only (small models)** | LoRA (fp32/fp16) | none     | 4–8 GB    | —                           | `examples/quickstart_finetune.py`; set `USE_8BIT=false`, `FP16=false`. |

General guidance:

- Set `USE_8BIT=true` (default) only when a CUDA GPU is available — `bitsandbytes` requires it.
- On CPU-only machines choose small models (`gpt2`, `distilgpt2`, `Qwen2-0.5B`, ...), set `USE_8BIT=false` and `FP16=false`.
- Loading a 7B model in fp32 without quantization needs ~28 GB of RAM and is not recommended.

## 💻 Usage

### Quickstart (recommended)

Run the full workflow with a tiny model and synthetic mock data — no GPU, no large downloads:

```bash
python examples/quickstart_finetune.py
```

This trains LoRA adapters on a small random GPT-2 checkpoint, saves them to `outputs/quickstart/adapters`, reloads them with `PeftModel`, and prints a generated completion. To skip training and only reload previously saved adapters:

```bash
python examples/quickstart_finetune.py --infer-only
```

### Dataset Preparation (CLI)

Export a Hub dataset (formatted into the instruction template) to JSONL:

```bash
python dataset.py --dataset-name databricks/databricks-dolly-15k --output data/train.jsonl
```

Build a synthetic dataset without any downloads:

```bash
python dataset.py --mode mock --num-examples 16 --output data/mock.jsonl
```

### Fine-tuning (CLI)

Default run (Llama-2-7B on Dolly-15k with 8-bit QLoRA — **requires a CUDA GPU**):

```bash
python finetune.py
```

CPU-friendly smoke run with mock data:

```bash
python finetune.py --model-name gpt2 --dataset-mode mock --use-8bit false --fp16 false --max-steps 10
```

Train a small model on a Hub dataset:

```bash
python finetune.py \
  --model-name mistralai/Mistral-7B-v0.1 \
  --dataset-name your-org/your-dataset \
  --output-dir ./outputs/mistral \
  --final-adapter-dir ./outputs/mistral/adapters \
  --batch-size 4 \
  --learning-rate 2e-4 \
  --max-seq-length 1024 \
  --max-steps 500
```

Fine-tune for a fixed number of epochs instead of steps (`--max-steps -1`):

```bash
python finetune.py --model-name gpt2 --dataset-mode mock --use-8bit false --fp16 false --max-steps -1 --num-train-epochs 3
```

Passing `--wandb` enables Weights & Biases tracking (requires `WANDB_API_KEY`):

```bash
python finetune.py --model-name gpt2 --dataset-mode mock --use-8bit false --fp16 false --max-steps 5 --wandb
```

### Fine-tuning (Programmatic API)

Use the workflow from your own script (this is exactly what the quickstart does):

```python
from finetune import FinetuneConfig, run_lora_finetune

config = FinetuneConfig(
    model_name="meta-llama/Llama-2-7b-hf",
    dataset_name="databricks/databricks-dolly-15k",
    output_dir="./outputs/model/checkpoints",
    final_adapter_dir="./outputs/model/adapters",
    use_8bit=True,
    num_train_epochs=1,
    learning_rate=2e-4,
)
adapter_path = run_lora_finetune(config)
print(f"Adapters saved to {adapter_path}")
```

### Inference

Load the saved LoRA adapters on top of the base model:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
model = PeftModel.from_pretrained(base, "./lora_adapters_final")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

inputs = tokenizer("What is the capital of France?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Streamlit Dashboard

Launch the interactive dashboard:

```bash
streamlit run streamlit_app.py
```

Then open the printed URL — typically <http://localhost:8501>. In the sidebar you can pick a base model, training method, dataset format, and hyperparameters; the "Start Fine-tuning" button runs a simulated training loop with live metrics, loss curves, evaluation results, and an export/deploy tab.

## 🧪 Testing

The test suite is designed to run **without** installing the heavy ML libraries (`torch`, `transformers`, `peft`, `trl`, `bitsandbytes`): `tests/conftest.py` injects lightweight stand-ins for those modules, so the suite is fast and CI-friendly. The only extra test dependency is `pytest` (bundled in `requirements.txt`; the Streamlit tests additionally require `streamlit`).

Run the full suite from the repository root:

```bash
pytest
```

Run with verbose per-test output:

```bash
pytest -v
```

Run a single test module or a specific test:

```bash
pytest tests/test_dataset.py
pytest tests/test_finetune.py::TestRunLoraFinetune
```

Run just the quick file (dataset + finetune logic), skipping heavy UI tests:

```bash
pytest tests/test_dataset.py tests/test_finetune.py
```

> **Tip:** if a `.pytest_cache` folder appears it is created by pytest itself and is already git-ignored.

## 📦 Outputs

| Path                             | Description                                          |
|----------------------------------|------------------------------------------------------|
| `lora_adapters/`                 | Training checkpoints (default `output_dir`).         |
| `lora_adapters_final/`           | Final LoRA adapter weights (`adapter_config.json` + `adapter_model.safetensors`). |
| `outputs/quickstart/`            | Artifacts produced by the quickstart example.        |
| `data/`                          | Datasets exported via `python dataset.py --output data/...`. |

To merge the adapters back into a standalone model or push them to the Hub, use `model.merge_and_unload()` then `model.push_to_hub(...)`.

## ❓ FAQ & Troubleshooting

- **`bitsandbytes` import/runtime errors** — 8-bit quantization requires a supported CUDA GPU. Set `USE_8BIT=false` (or pass `--use-8bit false`) and use a smaller model on CPU.
- **`401 Unauthorized` downloading a model** — the model is gated on the Hub. Accept its terms of use and set `HF_TOKEN` in your `.env`.
- **fp16 errors on CPU** — set `FP16=false` (or pass `--fp16 false`); fp16 mixed precision needs a GPU.
- **Slow training / OOM with a 7B model on a laptop** — switch to QLoRA (4-bit), reduce `max_seq_length`, lower `per_device_train_batch_size`, and increase `gradient_accumulation_steps`. See the [Hardware Requirements](#-hardware-requirements) table.
- **`paged_adamw_32bit` not available** — use `optim="adamw_torch"` (the quickstart already does this for CPU).

## 📄 License

This project is licensed under the MIT License.