"""Actor-local evaluation and fixed single-split datasets."""
class EngineSlice:
    """Constrain shared EvaluationRunner to one actor, keeping batch seeds stable."""
    def __init__(self, owner, actor):
        self.owner = owner
        self.engines = (actor,)

    @property
    def num_rollouts(self):
        return self.owner.num_rollouts

    def dispatch(self, *args, **kwargs):
        return self.owner.dispatch(*args, **kwargs)

    def dispatch_reference_batch(self, *args, **kwargs):
        return self.owner.dispatch_reference_batch(*args, **kwargs)

    def finish_dispatch(self, future):
        return self.owner.finish_dispatch(future)

    def unpack_generation_result(self, *args, **kwargs):
        return self.owner.unpack_generation_result(*args, **kwargs)

    def reset_prefix_caches(self, engines=None):
        return self.owner.reset_prefix_caches(list(self.engines if engines is None else engines))


def prepare_data(model, task_name, *, data_config, max_response_length,
                 split, max_samples, mini_batch_size, evaluator):
    """Resolve assets and load/preflight only the requested split; caller owns evaluator."""
    from src.core.data.factory import create_native_batched_dataset
    from src.core.data.preflight import preflight_splits
    from src.core.model_assets import load_tokenizer, resolve_model_snapshot

    snapshot = resolve_model_snapshot(model)
    tokenizer = load_tokenizer(model, model_path=snapshot)
    data = create_native_batched_dataset(
        task_name, tokenizer, data=data_config, max_response_length=max_response_length,
        max_train_samples=max_samples if split == "train" else -1,
        max_validation_samples=max_samples if split == "validation" else -1,
        mini_batch_size=mini_batch_size, load_splits=(split,),
    )
    capabilities = preflight_splits(data, evaluator, (split,))[split]
    return snapshot, data, capabilities


def fixed_batches(data, *, split, max_samples, seed):
    batches = tuple(data.get_evaluation_batches(split=split, max_samples=max_samples, seed=seed))
    if not batches:
        raise ValueError(f"The selected {split} split is empty.")
    return batches
