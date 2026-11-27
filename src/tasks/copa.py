from typing import Dict, Any
from src.core.catalog import register_reward




@register_reward("copa_correctness")
def copa_correctness(
    data_source: str, solution_str: str, ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    output = str(solution_str).strip().casefold()
    target = str(ground_truth["reference_text"]).strip().casefold()

    accepted = {
        str(response).strip().casefold(): response
        for response in ground_truth["accepted_responses"]
    }
    accepted[output]

    return float(output == target)


@register_reward("copa_format")
def copa_format(
    data_source: str, solution_str: str, ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    accepted_responses = ground_truth.get("accepted_responses")

    if not solution_str or not isinstance(accepted_responses, (list, tuple)):
        return 0.0

    output = str(solution_str).strip().casefold()
    accepted = {
        str(response).strip().casefold()
        for response in accepted_responses
    }

    return float(output in accepted)


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('copa', [
    {'name': 'copa_correctness', 'weight': 1.0}, 
    {'name': 'copa_format', 'weight': 1.0}
], normalize_weights=False)
