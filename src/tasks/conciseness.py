from typing import Any, Dict

from src.core.catalog import register_reward




@register_reward("conciseness")
def conciseness(
    data_source: str, solution_str: str, ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    reference = str(ground_truth["reference_text"])
    if not reference:
        raise ValueError(
            "conciseness requires a nonempty target.reference_text."
        )
    #full lenght computed char-wise (not token*wise)
    lenght = float(-abs(len(str(solution_str)) - len(reference)))
    #map [-2000,0] to [0,1] for consistency. original lenght is saved in the stats by design
    normalized_lenght = 1 + lenght / 2000
    return normalized_lenght

