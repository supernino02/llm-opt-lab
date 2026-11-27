"""Registration of TRL 0.18.0's native GRPO implementation."""

from src.pipelines.first_order.algorithms.base import FirstOrderAlgorithm
from src.pipelines.first_order.catalog import register_algorithm


@register_algorithm
class GRPOAlgorithm(FirstOrderAlgorithm):
    algorithm_name = "grpo"
    trainer_class_name = "GRPOTrainer"
    config_class_name = "GRPOConfig"

    @classmethod
    def run_name_parameters(cls, config):
        return {
            "bs": config.per_device_train_batch_size,
            "ga": config.gradient_accumulation_steps,
            "lr": config.learning_rate,
            "spg": config.steps_per_generation,
            "roll": config.n_rollouts,
            "mu": config.policy_iterations,
            "kl": config.kl_coef,
            "clip": config.clip_eps,
            "loss": config.loss_type,
        }
