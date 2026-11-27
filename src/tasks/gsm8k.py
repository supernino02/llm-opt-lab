from typing import Dict, Any
import re

from src.core.catalog import register_reward



def extract_solution(solution_str, method="strict"):
    """Exact RandOpt GSM8K extraction logic."""
    assert method in ["strict", "flexible"]

    if method == "strict":
        solutions = re.findall(r"#### (\-?[0-9\.\,]+)", solution_str)
        if len(solutions) == 0:
            final_answer = None
        else:
            final_answer = solutions[-1].replace(",", "").replace("$", "")
    elif method == "flexible":
        answer = re.findall(r"(\-?[0-9\.\,]+)", solution_str)
        final_answer = None
        if len(answer) != 0:
            invalid_str = ["", "."]
            for final_answer in reversed(answer):
                if final_answer not in invalid_str:
                    break

    return final_answer


def randopt_compute_score(
    solution_str,
    ground_truth,
    method="strict",
    format_score=0.0,
    score=1.0,
):
    """Exact RandOpt GSM8K scoring logic."""
    answer = extract_solution(solution_str=solution_str, method=method)
    if answer is None:
        return 0
    if answer == ground_truth:
        return score
    return format_score


@register_reward("gsm8k_format")
def gsm8k_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    return float(extract_solution(solution_str, method="strict") is not None)


@register_reward("gsm8k_correctness")
def gsm8k_correctness(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    target = str(ground_truth["answer"])

    reward = randopt_compute_score(
        solution_str,
        target,
        method="strict",
    )

    if reward == 0:
        reward = randopt_compute_score(
            solution_str,
            target,
            method="flexible",
        )
    return float(reward)


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('gsm8k', [
        {'name': 'gsm8k_format', 'weight': 0.1}, 
        {'name': 'gsm8k_correctness', 'weight': 1.0}
    ], normalize_weights=False)
