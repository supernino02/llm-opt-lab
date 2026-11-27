import re
from typing import Any, Dict, List

from src.core.catalog import register_reward


SENTENCE_LABELS = ["A", "B", "C", "D", "E"]
VALID_LABELS = {"A", "B", "C", "D", "E"}
NUM_SENTENCES = 5
POSITION_WEIGHT = 0.6
ADJACENT_WEIGHT = 0.4


def extract_answer(response: str) -> str:
    response = str(response).strip().upper()

    match = re.search(
        r"([A-E])\s*,\s*([A-E])\s*,\s*([A-E])\s*,\s*"
        r"([A-E])\s*,\s*([A-E])",
        response,
    )
    if match:
        return ",".join(match.groups())

    match = re.search(
        r"([A-E])\s+([A-E])\s+([A-E])\s+([A-E])\s+([A-E])",
        response,
    )
    if match:
        return ",".join(match.groups())

    match = re.search(
        r"([A-E])([A-E])([A-E])([A-E])([A-E])",
        response,
    )
    if match:
        return ",".join(match.groups())

    letters = re.findall(r"[A-E]", response)
    if len(letters) >= NUM_SENTENCES:
        return ",".join(letters[:NUM_SENTENCES])

    return response


def parse_order(answer: str) -> List[str]:
    answer = answer.upper().replace(" ", "")
    if "," in answer:
        return [label.strip() for label in answer.split(",")]
    return list(answer)


def compute_order_score(
    pred_labels: List[str],
    gold_labels: List[str],
) -> float:
    position_score = (
        sum(
            pred == gold
            for pred, gold in zip(pred_labels, gold_labels)
        )
        / NUM_SENTENCES
    )

    pred_pos = {
        label: index
        for index, label in enumerate(pred_labels)
    }

    adjacent_score = (
        sum(
            pred_pos[gold_labels[i]] < pred_pos[gold_labels[i + 1]]
            for i in range(NUM_SENTENCES - 1)
        )
        / (NUM_SENTENCES - 1)
    )

    return (
        POSITION_WEIGHT * position_score
        + ADJACENT_WEIGHT * adjacent_score
    )




@register_reward("rocstories_format")
def rocstories_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    pred_labels = parse_order(extract_answer(solution_str))

    return float(
        len(pred_labels) == NUM_SENTENCES
        and set(pred_labels) == VALID_LABELS
    )


@register_reward("rocstories_correctness")
def rocstories_correctness(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    pred_labels = parse_order(extract_answer(solution_str))
    gold_labels = list(ground_truth["gold_labels"])

    # Intentionally no format validation here.
    # Invalid/malformed orders are allowed to fail naturally inside
    # compute_order_score and are handled by the evaluator sandbox.
    return compute_order_score(
        pred_labels=pred_labels,
        gold_labels=gold_labels,
    )


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('rocstories', [
        {'name': 'rocstories_format', 'weight': 0.1}, 
        {'name': 'rocstories_correctness', 'weight': 1.0}
    ], normalize_weights=False)
