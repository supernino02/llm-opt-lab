"""Shared reward planning and arithmetic; execution belongs to runtimes."""
from dataclasses import dataclass
from typing import Mapping
from src.core.configuration import EvaluatorRuntimeConfig
from src.core.evaluation.contracts import RewardPlugin, extract_score


@dataclass(frozen=True)
class ResolvedScorer:
    name: str
    plugin: RewardPlugin
    weight: float


def combine_scores(weights, results):
    """Combine already-normalized weights; zero/-1 components are diagnostic."""
    return {
        'score': sum(extract_score(results[name]) * max(weight, 0.0)
                     for name, weight in weights if name in results),
        **{f'component/{name}': extract_score(value) for name, value in results.items()},
    }


class RewardComposer:
    def __init__(self, scorers, registry=None):
        from src.core.catalog import REWARD_REGISTRY, EVALUATOR_REGISTRY
        self.config = EvaluatorRuntimeConfig(scorers=scorers)
        self.registry = REWARD_REGISTRY if registry is None else registry
        for scorer in self.config.scorers:
            if scorer.name not in self.registry:
                if scorer.weight == -1 and scorer.name in EVALUATOR_REGISTRY:
                    continue
                raise ValueError(f'Unknown reward {scorer.name!r}; available: {sorted(self.registry)}')

    def plan(self, *, scope='optimization'):
        if scope not in {'optimization', 'evaluation'}:
            raise ValueError(f'Unknown reward scope {scope!r}.')
        missing = [s.name for s in self.config.scorers
                   if (scope == 'evaluation' or s.weight != -1) and s.name not in self.registry]
        if missing:
            raise ValueError(f'Native runtime diagnostics unavailable in direct reward scope: {missing}')
        return tuple(ResolvedScorer(s.name, self.registry[s.name], s.weight)
                     for s in self.config.scorers
                     if scope == 'evaluation' or s.weight != -1)

    def combine(self, component_results: Mapping, *, scope='optimization'):
        plan = self.plan(scope=scope)
        expected = {s.name for s in plan}
        if set(component_results) != expected:
            raise ValueError('Component results do not match the reward plan.')
        result = combine_scores([(s.name, s.weight) for s in plan], component_results)
        for name, value in component_results.items():
            if isinstance(value, Mapping):
                for metric, scalar in value.items():
                    if metric != 'score':
                        if not isinstance(scalar, (str, int, float, bool)) and scalar is not None:
                            raise ValueError('Reward metrics must be serializable scalars.')
                        result[f'metric/{name}/{metric}'] = scalar
        return result


def score_profile(data_source, solution_str, ground_truth, extra_info=None, *, profile_name):
    """Execute a named composition inside the boundary chosen by its caller."""
    from src.core.catalog import REWARD_PROFILE_REGISTRY, load_plugins
    load_plugins('src.tasks')
    specification, scale = REWARD_PROFILE_REGISTRY[profile_name]
    composer = RewardComposer(specification)
    results = {}
    invalid_objective = False
    from src.core.evaluation.contracts import InvalidEvaluatorOutput
    for scorer in composer.plan(scope='evaluation'):
        try:
            results[scorer.name] = scorer.plugin.fn(
                data_source=data_source, solution_str=solution_str,
                ground_truth=ground_truth, extra_info=extra_info)
        except InvalidEvaluatorOutput:
            results[scorer.name] = 0.0
            invalid_objective = invalid_objective or scorer.weight > 0
    result = composer.combine(results, scope='evaluation')
    result['score'] = 0.0 if invalid_objective else result['score'] * scale
    return result
