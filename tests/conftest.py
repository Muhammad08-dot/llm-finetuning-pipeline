"""Shared fixtures for the llm-finetuning-pipeline test suite.

The pipeline depends on heavy ML libraries (torch, transformers, peft, trl,
datasets) that are not guaranteed to be installed.  These fixtures inject
lightweight stand-ins into ``sys.modules`` so the production modules can be
imported and exercised entirely with mocks.
"""

import sys
import types
from unittest.mock import MagicMock

import pytest

DEFAULT_DOLLY = [
    {
        "instruction": "What is the capital of France?",
        "context": "",
        "response": "Paris.",
    },
    {
        "instruction": "Summarize the provided document.",
        "context": "The quick brown fox jumps over the lazy dog.",
        "response": "The fox jumps over the dog.",
    },
]


class FakeDataset:
    """Drops in for ``datasets.Dataset``.

    ``map`` behaves like the HuggingFace datasets version: non-batched calls
    apply the function to every example, batched calls pass a collated batch
    to the function.  Every applied function is recorded on ``mapped``.
    """

    def __init__(self, data=None):
        self.mapped = []
        self.data = list(data) if data is not None else []

    @staticmethod
    def _collate(records):
        keys = set()
        for record in records:
            keys.update(record)
        return {key: [record.get(key) for record in records] for key in keys}

    def map(self, fn, batched=False):
        self.mapped.append((fn, batched))
        if not self.data:
            return self
        if batched:
            self.data = fn(self._collate(self.data))
        else:
            self.data = [fn(record) for record in self.data]
        return self

    @property
    def format_fn(self):
        return self.mapped[0][0] if self.mapped else None

    @property
    def tokenize_fn(self):
        return self.mapped[1][0] if len(self.mapped) > 1 else None


@pytest.fixture
def make_fake_dataset():
    def _make(data=None):
        return FakeDataset(data)

    return _make


@pytest.fixture
def fake_dataset():
    return FakeDataset(DEFAULT_DOLLY)


@pytest.fixture
def fake_tokenizer():
    return MagicMock(name="fake-tokenizer")


@pytest.fixture
def fake_datasets_module(monkeypatch, fake_dataset):
    """Injects a fake ``datasets`` package and forces a fresh ``dataset`` import."""
    datasets_module = types.ModuleType("datasets")
    datasets_module.load_dataset = MagicMock(return_value=fake_dataset)
    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    monkeypatch.delitem(sys.modules, "dataset", raising=False)
    return datasets_module


@pytest.fixture
def fake_deps(monkeypatch, fake_dataset):
    """Injects stand-ins for torch/transformers/peft/trl/datasets.

    Returns a dict keyed by package name (plus ``fake_dataset``) so tests can
    reach into the mocks and drive errors.
    """
    torch_module = types.ModuleType("torch")
    torch_module.float16 = object()

    transformers_module = types.ModuleType("transformers")
    transformers_module.AutoModelForCausalLM = MagicMock(name="AutoModelForCausalLM")
    transformers_module.AutoTokenizer = MagicMock(name="AutoTokenizer")
    transformers_module.TrainingArguments = MagicMock(name="TrainingArguments")

    peft_module = types.ModuleType("peft")
    peft_module.LoraConfig = MagicMock(name="LoraConfig")
    peft_module.get_peft_model = MagicMock(name="get_peft_model")
    peft_module.prepare_model_for_kbit_training = MagicMock(
        name="prepare_model_for_kbit_training"
    )

    trl_module = types.ModuleType("trl")
    trl_module.SFTTrainer = MagicMock(name="SFTTrainer")

    datasets_module = types.ModuleType("datasets")
    datasets_module.load_dataset = MagicMock(return_value=fake_dataset)

    replacements = {
        "torch": torch_module,
        "transformers": transformers_module,
        "peft": peft_module,
        "trl": trl_module,
        "datasets": datasets_module,
    }
    for name, module in replacements.items():
        monkeypatch.setitem(sys.modules, name, module)

    for name in ("dataset", "finetune"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    replacements["fake_dataset"] = fake_dataset
    return replacements


@pytest.fixture
def dataset_module(fake_datasets_module):
    import dataset as dataset_module

    return dataset_module


@pytest.fixture
def finetune_module(fake_deps):
    import finetune as finetune_module

    return finetune_module


@pytest.fixture
def prepared_dataset(fake_tokenizer, fake_datasets_module, dataset_module, fake_dataset):
    """Runs ``prepare_instruction_dataset`` once and exposes the pieces for assertions."""
    result = dataset_module.prepare_instruction_dataset(fake_tokenizer)
    return {
        "result": result,
        "load_dataset": fake_datasets_module.load_dataset,
        "format_fn": fake_dataset.format_fn,
        "tokenize_fn": fake_dataset.tokenize_fn,
        "tokenizer": fake_tokenizer,
        "fake_dataset": fake_dataset,
    }