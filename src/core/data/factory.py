"""Prepared-file construction shared by native runtimes."""
from src.core.configuration import DataConfig
from src.core.data.dataset import TaskDataset
from src.core.data.batching import BatchedDataset, NativeDatasetView
from src.core.data.rendering import PromptRenderer


def infer_task_name(data: DataConfig):
    """Prepared records carry the task identity; YAML does not duplicate it."""
    from src.core.data.files import read_records
    records = read_records(data.train.file)
    try:
        first = next(records, None)
    finally:
        records.close()
    if not isinstance(first, dict) or not isinstance(first.get("data_source"), str) or not first["data_source"].strip():
        raise ValueError("data.train.file must contain prepared records with a nonempty data_source.")
    return first["data_source"]


def create_dataset(task_name, *, data_files, **settings):
    return TaskDataset(data_files, data_source=task_name, **settings)


def create_native_dataset_view(task_name, tokenizer, *, data: DataConfig,
                               max_response_length,
                               max_train_samples=None, max_validation_samples=None,
                               max_test_samples=-1, load_splits=(),
                               apply_chat_template_kwargs=None):
    task_name = task_name or infer_task_name(data)
    max_train_samples = data.train.max_samples if max_train_samples is None else max_train_samples
    max_validation_samples = data.validation.max_samples if max_validation_samples is None else max_validation_samples
    view = NativeDatasetView(task_name, PromptRenderer(tokenizer, apply_chat_template_kwargs),
                             max_response_length=max_response_length,
                             files=data.files_by_split(),
                             limits={'train': max_train_samples, 'validation': max_validation_samples,
                                     'test': max_test_samples})
    for split in load_splits:
        view.load_data(str(split))
    return view


def create_native_batched_dataset(task_name, tokenizer, *, batch_size=-1,
                                  mini_batch_size=-1, epoch_aware_batching=True,
                                  **settings):
    return BatchedDataset(create_native_dataset_view(task_name, tokenizer, **settings),
                          batch_size, mini_batch_size, epoch_aware_batching)


def create_batched_dataset(task_name, tokenizer, *, data_files, max_response_length,
                           batch_size=-1, mini_batch_size=-1, epoch_aware_batching=True,
                           apply_chat_template_kwargs=None, **settings):
    dataset = create_dataset(task_name, data_files=data_files, **settings)
    return BatchedDataset(dataset, batch_size, mini_batch_size, epoch_aware_batching,
                          renderer=PromptRenderer(tokenizer, apply_chat_template_kwargs),
                          max_response_length=max_response_length)
