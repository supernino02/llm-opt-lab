from typing import Dict, Any, List, Optional
import re

from src.core.catalog import register_reward


def format_reward_function(
    response: str,
    end_token: Optional[str] = None,
) -> float:
    """Countdown format reward checking only the <answer>...</answer> tag."""
    if end_token and response.endswith(end_token):
        response = response[:-len(end_token)]

    answer_regex = r"<answer>.*?<\/answer>"
    return 1.0 if re.search(answer_regex, response, re.DOTALL) else 0.0


def answer_reward_function(
    response: str,
    numbers: List[int] = None,
    target: int = None,
) -> float:
    """Exact RandOpt Countdown answer reward."""
    answer_regex = r"<answer>(.*?)<\/answer>"
    all_matches = re.findall(answer_regex, response, re.DOTALL)
    if not all_matches:
        return 0.0

    answer_content = all_matches[-1]
    allowed_chars = r"^[0-9+\-*/()= ]+$"
    formula_chars = r"^[0-9+\-*/() ]+$"

    if not answer_content:
        return 0.0
    if not re.match(allowed_chars, answer_content):
        return 0.0

    if "=" in answer_content:
        formula_sides = [
            side.strip()
            for side in answer_content.split("=")
            if side.strip()
        ]
        matching_sides = [
            side
            for side in formula_sides
            if re.match(formula_chars, side)
            and sorted(
                int(n) for n in re.findall(r"\d+", side)
            ) == sorted(numbers)
        ]
        if len(matching_sides) != 1:
            return 0.0
        answer_content = matching_sides[0]

    used_numbers = [
        int(n)
        for n in re.findall(r"\d+", answer_content)
    ]
    if sorted(used_numbers) != sorted(numbers):
        return 0.0

    try:
        result = eval(answer_content, {"__builtins__": None}, {})
        if abs(float(result) - float(target)) < 1e-5:
            return 1.0
    except Exception:
        return 0.0

    return 0.0


def reward_function(
    response: str,
    numbers: List[int] = None,
    target: int = None,
    end_token: str = None,
) -> Dict[str, Any]:
    """Exact RandOpt Countdown total reward."""
    format_reward = format_reward_function(response, end_token)
    answer_reward = answer_reward_function(response, numbers, target)

    return {
        "reward": format_reward * 0.1 + answer_reward,
        "reward_info": {
            "format_reward": format_reward,
            "answer_reward": answer_reward,
        },
    }




@register_reward("countdown_format")
def countdown_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    return float(
        format_reward_function(solution_str)
    )


@register_reward("countdown_correctness", execution="sandbox_required")
def countdown_correctness(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    return float(
        answer_reward_function(
            solution_str,
            ground_truth["numbers"],
            ground_truth["target"],
        )
    )


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('countdown', [
        {'name': 'countdown_format', 'weight': 0.1}, 
        {'name': 'countdown_correctness', 'weight': 1.0}
    ], normalize_weights=False)
