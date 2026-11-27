"""VERL reward boundary over shared plugins and composition.

Pure rewards run directly. Plugins requiring isolation reuse a bounded native
sandbox in the calling reward worker; no generated code runs in that worker.
"""
import atexit
import threading
from functools import lru_cache
from src.core.catalog import load_plugins
from src.core.evaluation.compose import RewardComposer
from src.core.evaluation.contracts import InvalidEvaluatorOutput


@lru_cache(maxsize=128)
def _composer(spec):
    return RewardComposer([{'name': name, 'weight': weight} for name, weight in spec])


_sandbox_evaluators = {}
_sandbox_lock = threading.Lock()


def close_scoring_workers():
    """Release isolated callback workers after in-flight requests have finished."""
    with _sandbox_lock:
        evaluators = list(_sandbox_evaluators.values())
        _sandbox_evaluators.clear()
    for evaluator in evaluators:
        evaluator.close()
    _composer.cache_clear()


atexit.register(close_scoring_workers)


def _isolated_score(plugin, data_source, solution_str, ground_truth, extra_info,
                    timeout_seconds, max_workers):
    from src.core.evaluation.evaluator import PluginEvaluator
    from src.core.evaluation.session import EvaluationContext, EvaluationSession
    key = (plugin.name, timeout_seconds, max_workers)
    with _sandbox_lock:
        if key not in _sandbox_evaluators:
            _sandbox_evaluators[key] = PluginEvaluator(
                plugin, timeout_seconds=timeout_seconds, max_workers=max_workers)
        evaluator = _sandbox_evaluators[key]
    result = EvaluationSession(evaluator).rewards(EvaluationContext(
        data_source=data_source, grouped_outputs=[[solution_str]],
        targets=[ground_truth], indices=[0], extra_infos=[extra_info],
    ))[0][0]
    return {'score': result.reward, 'status': result.status.value}


def compute_score(data_source, solution_str, ground_truth, extra_info=None, *,
                  scorers, scope='optimization',
                  sandbox_backend='native', timeout_seconds=10, max_workers=1):
    """Score with shared weights. ``sandbox_backend='reject'`` allows pure leaves only."""
    if sandbox_backend not in {'native', 'reject'}:
        raise ValueError('sandbox_backend must be native or reject.')
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError('max_workers must be a positive integer.')
    if type(timeout_seconds) is not int or timeout_seconds < 1:
        raise ValueError('timeout_seconds must be a positive integer.')
    load_plugins('src.tasks')
    composer = _composer(tuple((str(s['name']).strip().lower(), s.get('weight', 1.0))
                               for s in scorers))
    plan = composer.plan(scope=scope)
    for item in plan:
        if item.plugin.execution == 'external' or (
            item.plugin.execution == 'sandbox_required' and sandbox_backend == 'reject'
        ):
            raise RuntimeError(f'Reward {item.name!r} requires {item.plugin.execution!r}.')
    results = {}
    invalid_objective = False
    for item in plan:
        try:
            if item.plugin.execution == 'sandbox_required':
                results[item.name] = _isolated_score(
                    item.plugin, data_source, solution_str, ground_truth, extra_info,
                    timeout_seconds, max_workers)
                invalid_objective |= (item.weight > 0 and results[item.name]['status'] != 'ok')
            else:
                results[item.name] = item.plugin.fn(
                    data_source=data_source, solution_str=solution_str,
                    ground_truth=ground_truth, extra_info=extra_info)
        except InvalidEvaluatorOutput:
            results[item.name] = {'score': 0.0, 'invalid_answer': True}
            invalid_objective = invalid_objective or item.weight > 0
    result = composer.combine(results, scope=scope)
    if invalid_objective:
        result['score'] = 0.0
    return result
