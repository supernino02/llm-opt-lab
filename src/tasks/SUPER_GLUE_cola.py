"""Accuracy surrogate explicitly selected for CoLA; MeZO reports batch MCC.

No format reward or named composite evaluator is registered.
"""
from src.core.catalog import register_reward
from src.tasks._super_glue import classification_accuracy


@register_reward("cola")
def super_glue_cola_accuracy(data_source, solution_str, ground_truth, extra_info=None):
    return classification_accuracy(solution_str, ground_truth)
