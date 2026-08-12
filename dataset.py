from datasets import load_dataset

def prepare_instruction_dataset(tokenizer, dataset_name="databricks/databricks-dolly-15k"):
    """
    Loads and formats an instruction-tuning dataset for Causal LM fine-tuning.
    """
    print(f"Loading dataset: {dataset_name}...")
    dataset = load_dataset(dataset_name, split="train")
    
    def format_prompt(example):
        instruction = example.get('instruction', '')
        context = example.get('context', '')
        response = example.get('response', '')
        
        prompt = f"### Instruction:\n{instruction}\n\n"
        if context:
            prompt += f"### Context:\n{context}\n\n"
        prompt += f"### Response:\n{response}"
        
        return {"text": prompt}
        
    print("Formatting prompts...")
    formatted_dataset = dataset.map(format_prompt)
    
    print("Tokenizing dataset...")
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=512
        )
        
    tokenized_dataset = formatted_dataset.map(tokenize, batched=True)
    return tokenized_dataset
