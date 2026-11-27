"""Map shared configuration to VERL's built-in prepared-Parquet dataset path."""
from pathlib import Path
from src.core.catalog import load_plugins
from src.core.configuration import DataConfig, GenerationEvaluationConfig
from src.core.evaluation.compose import RewardComposer


def build_verl_overrides(evaluation: GenerationEvaluationConfig, *, data: DataConfig):
    load_plugins('src.tasks')
    composer = RewardComposer(evaluation.scorers)
    for scorer in composer.plan(scope='optimization'):
        if scorer.plugin.execution == 'external':
            raise ValueError(f'{scorer.name} requires an external reward backend.')
    if data.validation.file is None:
        raise ValueError('VERL training requires explicit data.validation.file.')
    root = Path(__file__).resolve().parents[3]
    return {
        'data': {
            'train_files': [str(data.train.file)],
            'val_files': [str(data.validation.file)],
            'train_max_samples': data.train.max_samples,
            'val_max_samples': data.validation.max_samples,
            'max_response_length': evaluation.generation.max_response_length,
            'prompt_key': 'prompt',
            'reward_fn_key': 'data_source',
            'custom_cls': {'path': None, 'name': None},
        },
        'custom_reward_function': {
            'path': str(root / 'src/core/evaluation/scoring.py'),
            'name': 'compute_score',
            'reward_kwargs': {'scorers': [s.model_dump() for s in evaluation.scorers],
                              'timeout_seconds': evaluation.timeout_seconds,
                              'sandbox_backend': 'native'},
        },
        'reward_manager': {'source': 'register', 'name': 'naive'},
        'reward_model': {'enable': False},
    }
