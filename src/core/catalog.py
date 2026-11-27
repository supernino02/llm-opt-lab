import importlib
import pkgutil
import re
from typing import Dict, Type

EVALUATOR_REGISTRY: Dict[str, Type] = {}


def import_package_modules(package_name: str) -> None:
    """Imports every public module of a package so its decorators run.

    Submodules are imported by their fully qualified names, which is also what pickle
    needs to reconstruct a strategy inside a Ray worker.
    """
    package = importlib.import_module(package_name)
    for _, module_name, _ in pkgutil.iter_modules(package.__path__):
        if module_name.startswith("_"):
            continue
        importlib.import_module(f"{package_name}.{module_name}")


def load_plugins(package_name: str) -> None:
    """Import every public task module so registration decorators run."""
    try:
        import_package_modules(package_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Task plugin package {package_name!r} is unavailable."
        ) from exc


REWARD_REGISTRY = {}


def _registration_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError('Registration names must be strings.')
    key = name.strip().lower()
    if not re.fullmatch(r'[a-z][a-z0-9_]*', key):
        raise ValueError('Registration names must use lowercase letters, digits and underscores.')
    return key


def register_evaluator(name: str):
    """Register a native runtime evaluator; task scoring uses register_reward."""
    key = _registration_name(name)

    def decorate(cls):
        from src.core.evaluation.evaluator import Evaluator
        if not isinstance(cls, type) or not issubclass(cls, Evaluator):
            raise TypeError('Registered native evaluators must inherit Evaluator.')
        if key in EVALUATOR_REGISTRY or key in REWARD_REGISTRY:
            raise ValueError(f'Evaluator name collision: {key!r}.')
        if 'evaluator_name' in cls.__dict__:
            raise ValueError('Specify the evaluator name only in @register_evaluator(name).')
        cls.evaluator_name = key
        EVALUATOR_REGISTRY[key] = cls
        return cls
    return decorate


def register_reward(name, *, execution='direct'):
    import inspect
    from src.core.evaluation.contracts import RewardPlugin
    key = _registration_name(name)
    if not key or execution not in {'direct', 'sandbox_required', 'external'}:
        raise ValueError('Invalid reward name or execution policy.')

    def decorate(fn):
        if key in REWARD_REGISTRY or key in EVALUATOR_REGISTRY:
            raise ValueError(f'Reward name collision: {key!r}.')
        if not inspect.isfunction(fn) or inspect.iscoroutinefunction(fn) or fn.__qualname__ != fn.__name__:
            raise TypeError('Reward functions must be importable top-level functions.')
        signature = inspect.signature(fn)
        required = {'data_source', 'solution_str', 'ground_truth', 'extra_info'}
        if not required.issubset(signature.parameters):
            raise TypeError(f'Reward must accept {sorted(required)}.')
        try:
            signature.bind(**{name: None for name in required})
        except TypeError as exc:
            raise TypeError('Reward has incompatible or additional required parameters.') from exc
        REWARD_REGISTRY[key] = RewardPlugin(key, fn, execution)
        return fn
    return decorate


def get_reward(name):
    key = _registration_name(name)
    try:
        return REWARD_REGISTRY[key]
    except KeyError as exc:
        raise ValueError(f'Unknown reward {name!r}; available: {sorted(REWARD_REGISTRY)}') from exc


REWARD_PROFILE_REGISTRY = {}


def register_reward_profile(name, scorers, *, normalize_weights=True):
    """Register a named composition with normalized or absolute weights."""
    from functools import partial
    from src.core.evaluation.compose import RewardComposer, score_profile
    from src.core.evaluation.contracts import RewardPlugin
    key = _registration_name(name)
    if key in REWARD_REGISTRY or key in EVALUATOR_REGISTRY:
        raise ValueError(f'Reward name collision: {key!r}.')
    composer = RewardComposer(scorers)
    plan = composer.plan(scope='evaluation')
    execution = 'direct'
    if any(s.plugin.execution == 'sandbox_required' for s in plan):
        execution = 'sandbox_required'
    if any(s.plugin.execution == 'external' for s in plan):
        execution = 'external'
    scale = sum(max(float(s.get('weight', 1.0)), 0) for s in scorers) if not normalize_weights else 1.0
    REWARD_PROFILE_REGISTRY[key] = (tuple(dict(s) for s in scorers), scale)
    REWARD_REGISTRY[key] = RewardPlugin(key, partial(score_profile, profile_name=key), execution)
