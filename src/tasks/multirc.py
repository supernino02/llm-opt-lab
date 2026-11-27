from typing import Dict, Any

from src.core.catalog import register_reward




@register_reward("multirc_format")
def multirc_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    output_val = str(solution_str).strip().casefold()
    accepted_responses = {
        str(value).strip().casefold()
        for value in ground_truth["accepted_responses"]
    }

    return float(output_val in accepted_responses)


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('multirc', [
        {'name': 'multirc_format', 'weight': 0.1}, 
        {'name': 'exact_match', 'weight': 1.0}
    ], normalize_weights=False)
