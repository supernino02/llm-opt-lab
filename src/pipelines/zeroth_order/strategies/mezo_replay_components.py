"""Separate learning-rate and noise controls for the HiZOO replay experiment.

Both controls read the same paired, training-only donor schedule as
``mezo_replay``. ``mezo_replay_lr`` uses the donor learning rate with the
configured, constant sigma. ``mezo_replay_noise`` uses the donor noise variance
with the configured, constant learning rate. The original joint replay
strategy is unchanged.

The ``mean_*`` scalar state records the scales actually used by the completed
update. ``donor_mean_*`` records the corresponding donor row, including the
component deliberately held constant in this run. These moments describe the
intended update before model-dtype rounding.
"""
from dataclasses import replace

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import StateScope, StateVariable
from src.pipelines.zeroth_order.strategies.mezo import MeZOEvolutionStrategy
from src.pipelines.zeroth_order.strategies.mezo_replay import (
    ScheduleReplayMeZOEvolutionStrategy, _first_rate, _first_variance,
)


class _ComponentReplayMeZOEvolutionStrategy(ScheduleReplayMeZOEvolutionStrategy):
    """Keep donor extraction/checkpointing shared with the joint control."""

    replay_learning_rate = False
    replay_noise_variance = False
    state_spec = (
        *ScheduleReplayMeZOEvolutionStrategy.state_spec,
        StateVariable("donor_mean_effective_learning_rate", StateScope.GLOBAL,
                      initializer=_first_rate, dtype=torch.float64),
        StateVariable("donor_mean_diagonal_noise_variance", StateScope.GLOBAL,
                      initializer=_first_variance, dtype=torch.float64),
    )

    def validate_configuration(self, spec):
        super().validate_configuration(spec)
        if self.setting("sigma") <= 0 or self.setting("learning_rate") <= 0:
            raise ValueError("Component replay requires positive sigma and learning_rate")

    def initialize_variable(self, variable, birth):
        if not self.replay_noise_variance and variable.name in (
                "sigma", "mean_diagonal_noise_variance"):
            sigma = self.configured_setting("sigma")
            value = sigma if variable.name == "sigma" else sigma**2
            return birth.theta.new_tensor(value, dtype=torch.float64)
        if (not self.replay_learning_rate and
                variable.name == "mean_effective_learning_rate"):
            return birth.theta.new_tensor(
                self.configured_setting("learning_rate"), dtype=torch.float64)
        return super().initialize_variable(variable, birth)

    def prepare_with_state(self, perf_by_key, state):
        prepared = super().prepare_with_state(perf_by_key, state)
        prepared["donor_mean_effective_learning_rate"] = prepared["replay_learning_rate"]
        prepared["donor_mean_diagonal_noise_variance"] = prepared["replay_noise_variance"]
        if not self.replay_learning_rate:
            prepared["replay_learning_rate"] = self.configured_setting("learning_rate")
        if not self.replay_noise_variance:
            prepared["replay_noise_variance"] = self.configured_setting("sigma") ** 2
        return prepared

    def update(self, source_iteration, population, prepared, state=None):
        if state is None:
            raise ValueError("Component replay requires resident schedule state")
        index = int(state.value_for("schedule_index").item())
        schedule = state.value_for("schedule")
        if index != source_iteration:
            raise ValueError("Replay schedule and model iteration disagree")
        if index >= len(schedule):
            raise ValueError("The HiZOO donor schedule ended before this MeZO update")
        # Build the ordinary MeZO step with our inherited replay-weight scaling;
        # avoid the joint strategy's replacement of both donor components.
        update = MeZOEvolutionStrategy.update(
            self, source_iteration, population, prepared, state)
        next_sigma = (
            schedule[min(index + 1, len(schedule) - 1), 1].sqrt()
            if self.replay_noise_variance else state.value_for("sigma").clone()
        )
        return replace(update, global_replacements={
            "sigma": next_sigma.clone(),
            "schedule_index": state.value_for("schedule_index").new_tensor(index + 1),
            "mean_effective_learning_rate": schedule.new_tensor(
                prepared["replay_learning_rate"]),
            "mean_diagonal_noise_variance": schedule.new_tensor(
                prepared["replay_noise_variance"]),
            "donor_mean_effective_learning_rate": schedule[index, 0].clone(),
            "donor_mean_diagonal_noise_variance": schedule[index, 1].clone(),
        })


@register_evolution_strategy
class LearningRateReplayMeZOEvolutionStrategy(_ComponentReplayMeZOEvolutionStrategy):
    """Replay donor learning rate while keeping configured sigma constant."""

    strategy_name = "mezo_replay_lr"
    replay_learning_rate = True


@register_evolution_strategy
class NoiseReplayMeZOEvolutionStrategy(_ComponentReplayMeZOEvolutionStrategy):
    """Replay donor noise variance while keeping configured learning rate constant."""

    strategy_name = "mezo_replay_noise"
    replay_noise_variance = True
