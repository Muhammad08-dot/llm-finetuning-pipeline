<div align="center">
  <h1>🧠 LLM Fine-Tuning Pipeline</h1>
  <p><strong>An end-to-end platform for parameter-efficient fine-tuning (PEFT) of open-source LLMs.</strong></p>
</div>

## 🚀 Overview
Fine-tune large language models (like Llama-3, Mistral, and Gemma) on custom datasets using consumer hardware. This pipeline implements QLoRA (Quantized Low-Rank Adaptation) to drastically reduce VRAM requirements while maintaining high model performance.

## ✨ Features
- **Quantization Support:** 4-bit and 8-bit quantization via `bitsandbytes`.
- **PEFT / LoRA:** Efficient fine-tuning targeting specific attention modules.
- **Dataset Integration:** Seamlessly load ShareGPT or Alpaca formatted JSONL files.
- **Interactive UI:** Configure hyperparameters (epochs, learning rate, batch size) and monitor loss curves visually.

## 🛠️ Tech Stack
- **ML Backend:** [HuggingFace Transformers](https://huggingface.co/), [TRL](https://huggingface.co/docs/trl/index), [PEFT](https://huggingface.co/docs/peft/index)
- **Optimization:** BitsAndBytes, Accelerate
- **Frontend:** [Streamlit](https://streamlit.io/)
- **Tracking:** Weights & Biases (W&B)

## 📦 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Muhammad08-dot/llm-finetuning-pipeline.git
   cd llm-finetuning-pipeline
   ```

2. **Install dependencies:**
   ```bash
   pip install transformers peft trl accelerate bitsandbytes datasets streamlit
   ```

3. **Run the application:**
   ```bash
   streamlit run streamlit_app.py
   ```

## 📄 License
This project is licensed under the MIT License.
