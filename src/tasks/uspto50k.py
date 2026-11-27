import re
from typing import Any, Dict

from src.core.catalog import register_reward




class _USPTO50KUtils:
    @staticmethod
    def extract_answer(response: str) -> str:
        matches = re.findall(
            r"<answer>\s*(\d+)\s*</answer>",
            str(response),
            re.IGNORECASE,
        )
        if matches:
            return matches[-1]

        matches = re.findall(r"\b([1-9]|10)\b", str(response))
        if matches:
            return matches[-1]

        return ""


@register_reward("uspto50k_format")
def uspto50k_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    pred = _USPTO50KUtils.extract_answer(solution_str)
    return float(1 <= int(pred) <= 10)


@register_reward("uspto50k_correctness")
def uspto50k_correctness(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    pred = _USPTO50KUtils.extract_answer(solution_str)
    return float(
        int(pred) == int(ground_truth["reaction_class"])
    )


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('uspto50k', [{'name': 'uspto50k_format', 'weight': 0.1}, {'name': 'uspto50k_correctness', 'weight': 1.0}], normalize_weights=False)
