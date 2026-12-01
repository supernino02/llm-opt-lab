"""Collection-specific source inheritance and runtime overrides."""
from src.core.data.factory import infer_task_name
from src.pipelines.zeroth_order.analysis.source import load_source
from src.pipelines.zeroth_order.config import ZOConfig
from src.pipelines.zeroth_order.catalog import load_evolution_strategies


def make_runtime(source, config):
    runtime = ZOConfig.from_spec(source.spec)
    runtime.update({
        "num_physical_cpus": config.runtime.cpus,
        "num_physical_gpus": config.runtime.gpus,
        "num_engines": config.runtime.gpus,
        "physical_gpus": config.runtime.gpu_ids,
        "ray_object_store_memory": config.runtime.ray_object_store_memory,
        "gpu_memory_utilization": config.runtime.gpu_memory_utilization,
        "vram_reserve_gib": config.runtime.vram_reserve_gib,
        "mini_batch_size": config.evaluation.mini_batch_size,
        "temperature": config.evaluation.temperature,
        "num_rollouts": config.evaluation.num_rollouts,
        "profile_mode": "no",
        "anchor_model": config.tensors.anchor_model,
    })
    if source.adapter is not None:
        runtime.lora_adapter_path = str(source.adapter)
    return runtime


def inspect_source(config):
    source = load_source(config.source.run_dir, start=config.anchors.start,
                         stop=config.anchors.stop, stride=config.anchors.stride,
                         prefer_saved_checkpoints=config.source.prefer_saved_checkpoints)
    spec = source.spec
    if config.sampling.scale.mode == "optimizer":
        strategy = load_evolution_strategies()[spec.algorithm.name](**dict(spec.algorithm.configs[spec.algorithm.name]))
        strategy.declared_variable("sigma")
    task = config.task
    data = config.data or spec.data
    name = task.name or infer_task_name(data)
    if task.name and name != infer_task_name(data):
        raise ValueError("task.name must match the data_source in the prepared training file")
    if config.data is not None and task.max_samples is None and name != infer_task_name(spec.data):
        raise ValueError("overriding the source task requires explicit task.max_samples")
    limit = task.max_samples if task.max_samples is not None else getattr(data, task.split).max_samples
    resolved = config.model_copy(update={
        "data": data,
        "task": task.model_copy(update={"name": name, "max_samples": limit}),
        "anchors": config.anchors.model_copy(update={"stop": source.stop}),
        "evaluation": config.evaluation.model_copy(update={
            "scorers": config.evaluation.scorers or spec.evaluation.scorers,
            "max_response_length": config.evaluation.max_response_length or spec.evaluation.generation.max_response_length,
        }),
    })
    return resolved, source
