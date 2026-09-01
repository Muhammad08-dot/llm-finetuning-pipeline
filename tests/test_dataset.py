"""Unit tests for dataset.py -- the data loader, prompt formatting and tokenizer."""

import pytest

INSTRUCTION_0 = "What is the capital of France?"
RESPONSE_0 = "Paris."
PROMPT_0 = f"### Instruction:\n{INSTRUCTION_0}\n\n### Response:\n{RESPONSE_0}"

INSTRUCTION_1 = "Summarize the provided document."
CONTEXT_1 = "The quick brown fox jumps over the lazy dog."
RESPONSE_1 = "The fox jumps over the dog."
PROMPT_1 = (
    f"### Instruction:\n{INSTRUCTION_1}\n\n"
    f"### Context:\n{CONTEXT_1}\n\n"
    f"### Response:\n{RESPONSE_1}"
)


class TestDatasetLoading:
    def test_loads_default_dolly_dataset(self, prepared_dataset):
        prepared_dataset["load_dataset"].assert_called_once_with(
            "databricks/databricks-dolly-15k", split="train"
        )

    def test_custom_dataset_name_is_used(self, fake_tokenizer, fake_datasets_module, dataset_module):
        dataset_module.prepare_instruction_dataset(fake_tokenizer, dataset_name="mylorg/my-custom")
        fake_datasets_module.load_dataset.assert_called_once_with(
            "mylorg/my-custom", split="train"
        )

    def test_returns_tokenized_dataset(self, prepared_dataset):
        assert prepared_dataset["result"] is prepared_dataset["fake_dataset"]
        assert prepared_dataset["fake_dataset"].tokenize_fn is not None

    def test_load_dataset_error_propagates(
        self, fake_tokenizer, fake_datasets_module, dataset_module
    ):
        fake_datasets_module.load_dataset.side_effect = RuntimeError("cannot resolve dataset")
        with pytest.raises(RuntimeError, match="cannot resolve dataset"):
            dataset_module.prepare_instruction_dataset(fake_tokenizer)


class TestPromptFormatting:
    def test_context_included_when_present(self, prepared_dataset):
        formatted = prepared_dataset["format_fn"](
            {"instruction": INSTRUCTION_1, "context": CONTEXT_1, "response": RESPONSE_1}
        )
        assert formatted == {"text": PROMPT_1}

    def test_context_omitted_when_empty(self, prepared_dataset):
        formatted = prepared_dataset["format_fn"](
            {"instruction": INSTRUCTION_0, "context": "", "response": RESPONSE_0}
        )
        assert formatted == {"text": PROMPT_0}

    def test_context_omitted_when_missing(self, prepared_dataset):
        formatted = prepared_dataset["format_fn"](
            {"instruction": INSTRUCTION_0, "response": RESPONSE_0}
        )
        assert formatted == {"text": PROMPT_0}

    def test_all_empty_fields_are_tolerated(self, prepared_dataset):
        formatted = prepared_dataset["format_fn"](
            {"instruction": "", "context": "", "response": ""}
        )
        assert formatted == {"text": "### Instruction:\n\n\n### Response:\n"}

    def test_unknown_keys_are_ignored(self, prepared_dataset):
        formatted = prepared_dataset["format_fn"](
            {"instruction": "Hi", "response": "Hello", "extra": "ignored"}
        )
        assert formatted == {"text": "### Instruction:\nHi\n\n### Response:\nHello"}

    def test_missing_required_keys_yield_empty_sections(self, prepared_dataset):
        formatted = prepared_dataset["format_fn"]({"instruction": "Hi"})
        assert formatted == {"text": "### Instruction:\nHi\n\n### Response:\n"}

    def test_non_string_values_are_stringified(self, prepared_dataset):
        formatted = prepared_dataset["format_fn"](
            {"instruction": 42, "response": True}
        )
        assert formatted == {"text": "### Instruction:\n42\n\n### Response:\nTrue"}

    def test_none_example_raises_attribute_error(self, prepared_dataset):
        with pytest.raises(AttributeError):
            prepared_dataset["format_fn"](None)

    def test_invalid_example_in_dataset_propagates(
        self, fake_tokenizer, fake_datasets_module, dataset_module, make_fake_dataset
    ):
        fake_datasets_module.load_dataset.return_value = make_fake_dataset(data=[None])
        with pytest.raises(AttributeError):
            dataset_module.prepare_instruction_dataset(fake_tokenizer)


class TestTokenization:
    def test_tokenizer_receives_prompt_text_and_encoding_args(self, prepared_dataset):
        tokenizer = prepared_dataset["tokenizer"]
        tokenizer.assert_called_once_with(
            [PROMPT_0, PROMPT_1],
            padding="max_length",
            truncation=True,
            max_length=512,
        )

    def test_tokenize_handles_custom_batch(self, prepared_dataset):
        batch = {"text": ["a", "b"]}
        prepared_dataset["tokenize_fn"](batch)
        prepared_dataset["tokenizer"].assert_called_with(
            ["a", "b"],
            padding="max_length",
            truncation=True,
            max_length=512,
        )

    def test_tokenize_missing_text_key_raises_key_error(self, prepared_dataset):
        with pytest.raises(KeyError):
            prepared_dataset["tokenize_fn"]({})

    def test_empty_dataset_tokenizes_without_error(
        self, fake_tokenizer, fake_datasets_module, dataset_module, make_fake_dataset
    ):
        fake_datasets_module.load_dataset.return_value = make_fake_dataset(data=[])
        result = dataset_module.prepare_instruction_dataset(fake_tokenizer)
        fake_tokenizer.assert_not_called()
        assert result is not None

    def test_tokenizer_error_propagates(
        self, fake_datasets_module, dataset_module, make_fake_dataset
    ):
        fake_datasets_module.load_dataset.return_value = make_fake_dataset(
            data=[
                {"instruction": "Hello", "context": "", "response": "Hi"},
                {"instruction": "Goodbye", "context": "", "response": "Bye"},
            ]
        )

        def broken_tokenizer(texts, **kwargs):
            raise ValueError("tokenizer sequence length too large")

        with pytest.raises(ValueError, match="sequence length"):
            dataset_module.prepare_instruction_dataset(broken_tokenizer)