"""Per-entry correctness whose mean is MeZO classification accuracy.

No format reward or named composite evaluator is registered.
"""
from src.core.catalog import register_reward
from src.tasks._super_glue import classification_accuracy


@register_reward("sst2")
def super_glue_sst2_accuracy(data_source, solution_str, ground_truth, extra_info=None):
    return classification_accuracy(solution_str, ground_truth)
