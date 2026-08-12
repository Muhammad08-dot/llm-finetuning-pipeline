import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from dataset import prepare_instruction_dataset
import os

def run_lora_finetune():
    model_name = "meta-llama/Llama-2-7b-hf"
    print(f"🚀 Initializing LoRA Fine-Tuning Pipeline for {model_name} 🚀")
    
    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 2. Prepare Dataset
    train_dataset = prepare_instruction_dataset(tokenizer)
    
    # 3. Load Model in 8-bit quantization to save memory
    print("Loading Base Model (8-bit Quantized)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        load_in_8bit=True,
        device_map="auto",
        torch_dtype=torch.float16
    )
    
    # 4. Setup PEFT/LoRA Config
    print("Applying PEFT LoRA Adapters...")
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    
    # 5. Define Training Arguments
    training_args = TrainingArguments(
        output_dir="./lora_adapters",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        save_steps=100,
        logging_steps=10,
        learning_rate=2e-4,
        fp16=True,
        max_grad_norm=0.3,
        max_steps=500,
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="cosine",
    )
    
    # 6. Initialize Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args,
    )
    
    # 7. Start Training
    print("Starting Training Loop...")
    trainer.train()
    
    # 8. Save final adapters
    print("Saving Fine-tuned Adapters...")
    trainer.model.save_pretrained("./lora_adapters_final")
    print("Fine-tuning Complete! 🎉")

if __name__ == "__main__":
    run_lora_finetune()
