"""Unit tests for finetune.py -- the LoRA training loop, configs and model export."""

import pytest

MODEL_NAME = "meta-llama/Llama-2-7b-hf"

EXPECTED_LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_proj", "v_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

EXPECTED_TRAINING_ARGS = {
    "output_dir": "./lora_adapters",
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "optim": "paged_adamw_32bit",
    "save_steps": 100,
    "logging_steps": 10,
    "learning_rate": 2e-4,
    "fp16": True,
    "max_grad_norm": 0.3,
    "max_steps": 500,
    "warmup_ratio": 0.03,
    "group_by_length": True,
    "lr_scheduler_type": "cosine",
}


class TestRunLoraFinetune:
    def test_happy_path_executes_full_pipeline(self, finetune_module, fake_deps):
        transformers = fake_deps["transformers"]
        peft = fake_deps["peft"]
        trl = fake_deps["trl"]

        finetune_module.run_lora_finetune()

        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(MODEL_NAME)
        tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
        assert tokenizer.pad_token is tokenizer.eos_token

        transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            MODEL_NAME,
            load_in_8bit=True,
            device_map="auto",
            torch_dtype=fake_deps["torch"].float16,
        )

        peft.prepare_model_for_kbit_training.assert_called_once_with(
            transformers.AutoModelForCausalLM.from_pretrained.return_value
        )
        peft.LoraConfig.assert_called_once_with(**EXPECTED_LORA_CONFIG)
        peft.get_peft_model.assert_called_once_with(
            peft.prepare_model_for_kbit_training.return_value,
            peft.LoraConfig.return_value,
        )

        transformers.TrainingArguments.assert_called_once_with(**EXPECTED_TRAINING_ARGS)

        assert trl.SFTTrainer.call_count == 1
        kwargs = trl.SFTTrainer.call_args.kwargs
        assert kwargs["model"] is peft.get_peft_model.return_value
        assert kwargs["train_dataset"] is fake_deps["fake_dataset"]
        assert kwargs["peft_config"] is peft.LoraConfig.return_value
        assert kwargs["tokenizer"] is tokenizer
        assert kwargs["args"] is transformers.TrainingArguments.return_value
        assert kwargs["dataset_text_field"] == "text"
        assert kwargs["max_seq_length"] == 512

        trainer = trl.SFTTrainer.return_value
        trainer.train.assert_called_once_with()
        trainer.model.save_pretrained.assert_called_once_with("./lora_adapters_final")

    def test_uses_prepared_instruction_dataset(self, finetune_module, fake_deps):
        finetune_module.run_lora_finetune()
        fake_deps["datasets"].load_dataset.assert_called_once_with(
            "databricks/databricks-dolly-15k", split="train"
        )


class TestConfigSanity:
    def test_lora_config_values_are_valid(self, finetune_module, fake_deps):
        finetune_module.run_lora_finetune()
        kwargs = fake_deps["peft"].LoraConfig.call_args.kwargs
        assert kwargs["r"] >= 1
        assert kwargs["lora_alpha"] > kwargs["r"]
        assert 0 <= kwargs["lora_dropout"] < 1
        assert kwargs["bias"] in {"none", "all", "lora_only"}
        assert kwargs["task_type"] == "CAUSAL_LM"
        assert isinstance(kwargs["target_modules"], list) and kwargs["target_modules"]

    def test_training_args_values_are_valid(self, finetune_module, fake_deps):
        finetune_module.run_lora_finetune()
        kwargs = fake_deps["transformers"].TrainingArguments.call_args.kwargs
        assert kwargs["output_dir"].strip()
        assert kwargs["per_device_train_batch_size"] > 0
        assert kwargs["gradient_accumulation_steps"] > 0
        assert kwargs["learning_rate"] > 0
        assert kwargs["max_steps"] > 0
        assert isinstance(kwargs["fp16"], bool)
        assert 0 <= kwargs["max_grad_norm"]
        assert 0 <= kwargs["warmup_ratio"]
        assert isinstance(kwargs["group_by_length"], bool)


class TestErrorHandling:
    def test_tokenizer_load_failure_propagates(self, finetune_module, fake_deps):
        fake_deps["transformers"].AutoTokenizer.from_pretrained.side_effect = (
            RuntimeError("cannot reach hub")
        )
        with pytest.raises(RuntimeError, match="cannot reach hub"):
            finetune_module.run_lora_finetune()

    def test_base_model_load_failure_propagates(self, finetune_module, fake_deps):
        fake_deps["transformers"].AutoModelForCausalLM.from_pretrained.side_effect = (
            OSError("GPU out of memory")
        )
        with pytest.raises(OSError, match="GPU out of memory"):
            finetune_module.run_lora_finetune()

    def test_dataset_prep_failure_propagates(self, finetune_module, monkeypatch):
        def boom(tokenizer, **kwargs):
            raise ValueError("invalid split name")

        monkeypatch.setattr(finetune_module, "prepare_instruction_dataset", boom)
        with pytest.raises(ValueError, match="invalid split name"):
            finetune_module.run_lora_finetune()

    def test_invalid_lora_config_propagates(self, finetune_module, fake_deps):
        fake_deps["peft"].get_peft_model.side_effect = ValueError(
            "invalid target_modules for model"
        )
        with pytest.raises(ValueError, match="invalid target_modules"):
            finetune_module.run_lora_finetune()

    def test_trainer_construction_failure_propagates(self, finetune_module, fake_deps):
        fake_deps["trl"].SFTTrainer.side_effect = OSError("CUDA out of memory")
        with pytest.raises(OSError, match="CUDA out of memory"):
            finetune_module.run_lora_finetune()

    def test_training_loop_failure_propagates(self, finetune_module, fake_deps):
        fake_deps["trl"].SFTTrainer.return_value.train.side_effect = RuntimeError(
            "loss went to NaN"
        )
        with pytest.raises(RuntimeError, match="NaN"):
            finetune_module.run_lora_finetune()

    def test_save_failure_propagates(self, finetune_module, fake_deps):
        fake_deps["trl"].SFTTrainer.return_value.model.save_pretrained.side_effect = (
            PermissionError("read-only filesystem")
        )
        with pytest.raises(PermissionError, match="read-only"):
            finetune_module.run_lora_finetune()