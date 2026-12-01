"""Greedy ES: adopt the best candidate only when its reward improves the incumbent.

For one coordinate::

    theta_j = theta + sigma * epsilon_j
    theta'  = theta + sigma * epsilon_best  if reward_best > best_reward
    best_reward' = reward_best             if accepted, else best_reward
    sigma'  = sigma

The initial reward is -inf, so the first finite candidate establishes the
incumbent. Rewards are compared across iterations on the supplied training
batches; this does not imply monotonic reward on a changing batch or validation.
"""


import math

import torch

from src.pipelines.zeroth_order.operators import SCALAR
from src.pipelines.zeroth_order.catalog import register_evolution_strategy
from src.pipelines.zeroth_order.strategies.base import (
    EvolutionStrategy,
    EvolutionUpdate,
    Population,
    OptimizerUpdate,
    StateScope,
    StateVariable,
)


@register_evolution_strategy
class GreedyEvolutionStrategy(EvolutionStrategy):
    """Keep the incumbent unless a sampled candidate has strictly higher reward."""

    strategy_name = "greedy"
    state_spec = (
        StateVariable("sigma", StateScope.GLOBAL, setting="sigma", operator=SCALAR),
        StateVariable(
            "best_reward", StateScope.GLOBAL,
            initial_value=float("-inf"), dtype=torch.float64,
        ),
    )
    setting_defaults = {"sigma": None}
    model_scale = "sigma"

    def prepare(self, perf_by_key, state=None):
        keys = tuple(sorted(int(key) for key in perf_by_key))
        prepared = {"advantages": dict.fromkeys(keys, 0.0), "weights": {}}
        rewards = {
            key: float(perf_by_key[key].get("avg_reward", 0.0))
            for key in keys
        }
        finite_keys = tuple(key for key in keys if math.isfinite(rewards[key]))
        if not finite_keys:
            return prepared

        # Sorted keys give a stable tie-break among equally good candidates.
        best_key = max(finite_keys, key=rewards.__getitem__)
        best_reward = (
            float("-inf") if state is None else state.value_for("best_reward").item()
        )
        if rewards[best_key] > best_reward:
            prepared["advantages"][best_key] = 1.0
            prepared["weights"] = {best_key: 1.0}
            prepared["best_reward"] = rewards[best_key]
        return prepared

    def prepare_with_state(self, perf_by_key, state):
        return self.prepare(perf_by_key, state)

    def weigh(self, prepared):
        return prepared["weights"]

    def update(self, source_iteration, population, prepared, state=None):
        direction = Population(population, self.weigh(prepared)).direction()
        replacements = {}
        if prepared["weights"]:
            old = state.value_for("best_reward") if state is not None else torch.tensor(0., dtype=torch.float64)
            replacements["best_reward"] = old.new_tensor(prepared["best_reward"])
        return EvolutionUpdate(self.model_step(source_iteration, direction), global_replacements=replacements)
