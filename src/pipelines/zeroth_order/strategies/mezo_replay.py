"""MeZO replay of training-only aggregate HiZOO scales.

The campaign launcher supplies LLM_OPT_SCALE_REPLAY_FILE and archives that
file with the run. Rows are [mean effective learning rate, mean noise variance]
for each donor update. The schedule is stored in optimizer state so broadcasts,
checkpoints, and model-tree replay preserve it without rereading external files.
"""
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import torch

from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.strategies.base import StateScope, StateVariable
from src.pipelines.zeroth_order.strategies.mezo import MeZOEvolutionStrategy


def _schedule_birth(birth):
    if birth.theta.device.type == "meta":
        return torch.empty((1, 2), device="meta", dtype=torch.float64)
    filename = os.environ.get("LLM_OPT_SCALE_REPLAY_FILE")
    if not filename:
        raise ValueError("MeZO replay requires LLM_OPT_SCALE_REPLAY_FILE")
    document = json.loads(Path(filename).read_text())
    rows = document["scales"]
    if (not rows or any(len(row) != 2 or any(
            not math.isfinite(float(v)) or float(v) <= 0 for v in row) for row in rows)):
        raise ValueError("Invalid HiZOO replay schedule")
    return torch.tensor(rows, device=birth.theta.device, dtype=torch.float64)


def _first_sigma(birth):
    return _schedule_birth(birth)[0, 1].sqrt().clone()


def _first_rate(birth):
    return _schedule_birth(birth)[0, 0].clone()


def _first_variance(birth):
    return _schedule_birth(birth)[0, 1].clone()


def _schedule_bytes(birth):
    # A conservative reservation for the campaign's <=1365 rows. The schedule
    # length is checked against the run horizon by the allocated entrypoint.
    return 16 * 10000


@register_evolution_strategy
class ScheduleReplayMeZOEvolutionStrategy(MeZOEvolutionStrategy):
    strategy_name = "mezo_replay"
    setting_defaults = {**MeZOEvolutionStrategy.setting_defaults, "donor_seed": 123}
    state_spec = (
        StateVariable("sigma", StateScope.GLOBAL, initializer=_first_sigma,
                      operator=SCALAR, dtype=torch.float64),
        StateVariable("schedule", StateScope.GLOBAL, initializer=_schedule_birth,
                      estimate_bytes=_schedule_bytes, dtype=torch.float64),
        StateVariable("schedule_index", StateScope.GLOBAL, initial_value=0.,
                      dtype=torch.float64),
        StateVariable("mean_effective_learning_rate", StateScope.GLOBAL,
                      initializer=_first_rate, dtype=torch.float64),
        StateVariable("mean_diagonal_noise_variance", StateScope.GLOBAL,
                      initializer=_first_variance, dtype=torch.float64),
    )

    def validate_configuration(self, spec):
        self.validate_gaussian_pair(spec, pairing="mirrored", population_size=2)
        if self.setting("learning_rate_decay") != 1:
            raise ValueError("The donor schedule already includes learning-rate decay")
        if spec.algorithm.common.num_steps > 10000:
            raise ValueError("MeZO replay supports at most 10000 schedule rows")

    def prepare_with_state(self, perf_by_key, state):
        prepared = super().prepare(perf_by_key)
        index = int(state.value_for("schedule_index").item())
        schedule = state.value_for("schedule")
        if index >= len(schedule):
            raise ValueError("The HiZOO donor schedule ended before this MeZO update")
        rate, variance = schedule[index].tolist()
        prepared["replay_learning_rate"] = rate
        prepared["replay_noise_variance"] = variance
        return prepared

    def weigh(self, prepared):
        original = super().weigh(prepared)
        scale = prepared["replay_learning_rate"] / self.configured_setting("learning_rate")
        return {key: weight * scale for key, weight in original.items()}

    def update(self, source_iteration, population, prepared, state=None):
        update = super().update(source_iteration, population, prepared, state)
        index = int(state.value_for("schedule_index").item())
        if index != source_iteration:
            raise ValueError("Replay schedule and model iteration disagree")
        schedule = state.value_for("schedule")
        next_sigma = schedule[min(index + 1, len(schedule) - 1), 1].sqrt()
        return replace(update, global_replacements={
            "sigma": next_sigma.clone(),
            "schedule_index": state.value_for("schedule_index").new_tensor(index + 1),
            "mean_effective_learning_rate": schedule[index, 0].clone(),
            "mean_diagonal_noise_variance": schedule[index, 1].clone(),
        })
