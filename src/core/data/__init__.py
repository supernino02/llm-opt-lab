"""Optimizer-independent dataset contracts and normalized batching."""

from src.core.data.contracts import (
    PROMPT_TOKEN_LENGTH_FIELD,
    DatasetCapabilities,
)
from src.core.data.dataset import TaskDataset
from src.core.data.batching import BatchedDataset, NativeDatasetView
from src.core.data.rendering import PromptRenderer
from src.core.data.factory import (
    create_dataset,
    create_batched_dataset,
    create_native_batched_dataset,
    create_native_dataset_view,
)
from src.core.data.logprobs import build_logprob_inputs
from src.core.data.preflight import preflight_splits

__all__ = [
    "PROMPT_TOKEN_LENGTH_FIELD",
    "TaskDataset",
    "BatchedDataset",
    "NativeDatasetView",
    "PromptRenderer",
    "DatasetCapabilities",
    "build_logprob_inputs",
    "create_dataset",
    "create_batched_dataset",
    "create_native_dataset_view",
    "create_native_batched_dataset",
    "preflight_splits",
]
