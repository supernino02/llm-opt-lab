"""Registration of TRL 0.18.0's native SFT implementation."""

from src.pipelines.first_order.algorithms.base import FirstOrderAlgorithm
from src.pipelines.first_order.catalog import register_algorithm


@register_algorithm
class SFTAlgorithm(FirstOrderAlgorithm):
    algorithm_name = "sft"
    trainer_class_name = "SFTTrainer"
    config_class_name = "SFTConfig"

    @classmethod
    def run_name_parameters(cls, config):
        return {
            "bs": config.per_device_train_batch_size,
            "ga": config.gradient_accumulation_steps,
            "lr": config.learning_rate,
            "pack": config.packing or None,
            "padfree": config.padding_free or None,
        }
