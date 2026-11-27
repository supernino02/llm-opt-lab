"""Native runtime split views and unchanged epoch-aware batching algorithms."""
import copy
import random
from typing import Any, Dict, List, Tuple
from src.core.data.contracts import PROMPT_TOKEN_LENGTH_FIELD
from src.core.data.dataset import TaskDataset
from src.core.data.records import record_prompt, record_ground_truth, record_messages, validate_sample_limit
from src.core.data.rendering import PromptRenderer
from src.core.data.preflight import preflight_dataset
from src.core.data.logprobs import build_logprob_inputs


class NativeDatasetView:
    """Own split selection, rendering and token caches for native pipeline callers."""
    def __init__(self, task_name, renderer, *, max_response_length, files=None, limits=None, datasets=None):
        self.renderer = renderer
        self.tokenizer = renderer.tokenizer
        self.dataset_name = task_name
        if type(max_response_length) is not int or max_response_length <= 0:
            raise ValueError('evaluation.generation.max_response_length must be a positive integer.')
        self.max_response_tokens = max_response_length
        self.files = dict(files or {})
        self.limits = limits or {'train': -1, 'validation': -1, 'test': -1}
        self.limits = {key: validate_sample_limit(value) for key, value in self.limits.items()}
        self.max_samples = self.limits['train']
        self.validation_max_samples = self.limits['validation']
        self.test_max_samples = self.limits['test']
        self.datasets = dict(datasets or {})
        self._views = {}
        self._render_key = None
        self._capabilities_by_split = {}
        self.capabilities = None

    def load_data(self, split='train'):
        key = (id(self.renderer), id(self.renderer.tokenizer), self.renderer.mode,
               repr(self.renderer.kwargs), getattr(self.renderer.tokenizer, 'chat_template', None))
        if key != self._render_key:
            self._views.clear()
            self._capabilities_by_split.clear()
            self.capabilities = None
            self.tokenizer = self.renderer.tokenizer
            self._render_key = key
        if split in self._views:
            return
        if split not in self.datasets:
            if not self.files.get(split):
                raise ValueError(f'No files configured for {split!r}; specify the split in data configuration.')
            self.datasets[split] = TaskDataset(self.files[split], data_source=self.dataset_name,
                                               split=split, max_samples=self.limits.get(split, -1))
        records = []
        for canonical in self.datasets[split]:
            record = copy.deepcopy(canonical)
            messages = record_messages(record)
            record['rendered_prompt'] = self.renderer.render(messages)
            if self.tokenizer is not None:
                record[PROMPT_TOKEN_LENGTH_FIELD] = len(self.renderer.token_ids(messages))
            records.append(record)
        self._views[split] = records

    def get_dataset(self, split='train'):
        self.load_data(split)
        return self._views[split]

    @property
    def data(self):
        return self.get_dataset('train')

    @property
    def validation_data(self):
        return self.get_dataset('validation')

    @property
    def test_data(self):
        return self.get_dataset('test')

    def preflight(self, evaluator, split='train'):
        capabilities = preflight_dataset(self, evaluator, split=split)
        self._capabilities_by_split[split] = capabilities
        if split == 'train':
            self.capabilities = capabilities
        return capabilities

    def build_logprob_inputs(self, prompts, targets):
        return build_logprob_inputs(self.tokenizer, prompts, targets, dataset_name=self.dataset_name)


class BatchedDataset:
    """Pipeline batching state over one task-owned dataset."""

    def __init__(
        self,
        task_data,
        batch_size: int = 64,
        mini_batch_size: int = 8,
        epoch_aware_batching: bool = True,
        *, renderer=None, max_response_length=None,
    ):
        if isinstance(task_data, TaskDataset):
            task_data = NativeDatasetView(task_data.dataset_name, renderer or PromptRenderer(None),
                max_response_length=max_response_length,
                limits={'train': task_data.max_samples, 'validation': -1, 'test': -1},
                datasets={task_data.split: task_data})
        self.renderer = task_data.renderer
        self.task_data = task_data
        self._epoch_aware_batching = bool(epoch_aware_batching)
        self.configure_batching(batch_size, mini_batch_size)

    @property
    def dataset(self):
        self.task_data.load_data('train')
        return self.task_data.datasets['train']

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "task_data"), name)

    def configure_batching(self, batch_size: int, mini_batch_size: int) -> None:
        """Configures per-cycle train batching without reloading the dataset.

        Minus one means the complete loaded dataset is the
        batch, and the complete batch is submitted as one minibatch.
        """
        normalized_batch_size = None if batch_size == -1 else batch_size
        normalized_mini_batch_size = None if mini_batch_size == -1 else mini_batch_size
        if normalized_batch_size is not None and normalized_batch_size <= 0:
            raise ValueError("batch_size must be -1 (no limit) or a positive integer.")
        if normalized_mini_batch_size is not None and normalized_mini_batch_size <= 0:
            raise ValueError("mini_batch_size must be -1 (no limit) or a positive integer.")
        if (
            self.max_samples > 0
            and normalized_batch_size is not None
            and normalized_batch_size > self.max_samples
        ):
            raise ValueError("batch_size cannot exceed max_samples.")
        # Keep the previous configuration intact if either candidate is invalid.
        self.batch_size = normalized_batch_size
        self.mini_batch_size = normalized_mini_batch_size
        self._reset_training_batch_state()

    def configure_epoch_aware_batching(self, enabled: bool) -> None:
        """Select epoch-covering or independent train-batch sampling."""
        self._epoch_aware_batching = bool(enabled)
        self._reset_training_batch_state()

    def _reset_training_batch_state(self) -> None:
        self._training_epoch = 0
        self._training_epoch_remaining = None
        self._training_epoch_dataset_size = None

    def get_full_batch(
        self,
        seed: int | None = None,
        order_by_prompt_length: bool = False,
    ) -> Tuple[List[int], List[str], List[Dict[str, Any]]]:
        """
        Samples the deterministic global batch for the current training iteration.

        ``order_by_prompt_length`` changes only the order of the already-sampled
        membership. It is intended for ES, where consecutive inference minibatches
        can be length-bucketed without changing the population objective. First-order
        optimizers must leave it disabled so each SGD minibatch remains stochastic.
        """
        self.load_data() #ensure data is loaded before sampling

        dataset_size = len(self.data)
        fetch_size = dataset_size if self.batch_size is None else min(self.batch_size, dataset_size)

        # A local RNG keeps dataset sampling independent from process-global random state.
        local_rng = random.Random(seed) if seed is not None else random
        if not self._epoch_aware_batching:
            indices = local_rng.sample(range(dataset_size), fetch_size)
        else:
            if self.batch_size is not None and self.batch_size > dataset_size:
                raise ValueError(
                    "batch_size cannot exceed the loaded training dataset when "
                    "epoch-aware batching is enabled."
                )
            if (
                self._training_epoch_dataset_size is not None
                and self._training_epoch_dataset_size != dataset_size
            ):
                raise ValueError(
                    "The loaded training dataset changed while an epoch was active."
                )
            self._training_epoch_dataset_size = dataset_size
            indices = []
            while len(indices) < fetch_size:
                if not self._training_epoch_remaining:
                    self._training_epoch += 1
                    self._training_epoch_remaining = list(range(dataset_size))
                already_selected = set(indices)
                candidates = [
                    index
                    for index in self._training_epoch_remaining
                    if index not in already_selected
                ]
                needed = fetch_size - len(indices)
                selected = local_rng.sample(
                    candidates,
                    min(needed, len(candidates)),
                )
                indices.extend(selected)
                selected_set = set(selected)
                self._training_epoch_remaining = [
                    index
                    for index in self._training_epoch_remaining
                    if index not in selected_set
                ]

        if order_by_prompt_length:
            missing_lengths = [
                index
                for index in indices
                if not isinstance(
                    self.data[index].get(PROMPT_TOKEN_LENGTH_FIELD), int
                )
            ]
            if missing_lengths:
                raise ValueError(
                    "Prompt-length ordering requires a tokenizer when the dataset is "
                    "loaded (missing cached lengths for indices "
                    f"{missing_lengths[:10]})."
                )
            # Python's sort is stable, so equal-length samples retain the random order
            # produced above rather than acquiring an index-based bias.
            indices.sort(
                key=lambda index: self.data[index][PROMPT_TOKEN_LENGTH_FIELD]
            )

        prompts = [record_prompt(self.data[i]) for i in indices]
        targets = [record_ground_truth(self.data[i]) for i in indices]

        return indices, prompts, targets

    def get_iteration_batches(
        self,
        seed: int | None = None,
        order_by_prompt_length: bool = False,
    ):
        """
        Generator yielding memory-safe minibatches.

        Yields:
            Tuple containing:
            - List[int]: Original dataset indices (for JSON traceability).
            - List[str]: The sampled prompts.
            - List[Dict]: The sampled targets.
        """

        indices, prompts, targets = self.get_full_batch(
            seed,
            order_by_prompt_length=order_by_prompt_length,
        )

        mini_batch_size = len(indices) if self.mini_batch_size is None else min(self.mini_batch_size, len(indices))
        for i in range(0, len(indices), mini_batch_size):
            yield (
                indices[i : i + mini_batch_size],
                prompts[i : i + mini_batch_size],
                targets[i : i + mini_batch_size]
            )

    def get_evaluation_batches(
        self,
        split: str = "validation",
        max_samples: int = -1,
        seed: int = 0,
    ):
        """Yield deterministic batches from an explicit evaluation split.

        Evaluation uses the configured mini-batch cap independently of training
        batch_size. Native capacity planning accounts for the wider of the two
        request widths.
        """
        validate_sample_limit(max_samples)

        dataset = self.get_dataset(split)
        fetch_size = len(dataset) if max_samples == -1 else min(max_samples, len(dataset))
        if split == "train":
            # Training baselines are an independent diagnostic sample: use only
            # the evaluation seed and never advance epoch-aware batching state.
            indices = random.Random(seed).sample(range(len(dataset)), fetch_size)
        else:
            # Evaluation limits address the deterministic on-disk prefix. This is
            # the same subset bounded loading and preflight inspect, rather than a
            # later random extraction from a larger resident evaluation corpus.
            indices = list(range(fetch_size))

        effective_mini_batch = (
            fetch_size
            if self.mini_batch_size is None
            else min(self.mini_batch_size, fetch_size)
        )
        if effective_mini_batch == 0:
            return
        for offset in range(0, fetch_size, effective_mini_batch):
            batch_indices = indices[offset : offset + effective_mini_batch]
            yield (
                batch_indices,
                [record_prompt(dataset[index]) for index in batch_indices],
                [record_ground_truth(dataset[index]) for index in batch_indices],
            )
