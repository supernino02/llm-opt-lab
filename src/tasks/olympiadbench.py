import re
from typing import Any, Dict, Optional

from src.core.catalog import register_reward




def extract_solution(solution_str: str, method: str = "strict") -> Optional[str]:
    solution_str = solution_str[-500:]

    # Strict: final answer in \boxed{...}, with nested-brace support.
    boxed = []
    i = 0
    while i < len(solution_str):
        if solution_str[i:].startswith(r"\boxed{"):
            start = i + 7
            depth = 1
            j = start

            while depth > 0:
                if solution_str[j] == "{":
                    depth += 1
                elif solution_str[j] == "}":
                    depth -= 1
                j += 1

            boxed.append(solution_str[start:j - 1])
            i = j
        else:
            i += 1

    if boxed:
        return boxed[-1]

    if method == "strict":
        return None

    patterns = [
        r"is\s+\\\(([^)]+)\\\)\.?\s*$",
        r"is\s+\$([^$]+)\$\.?\s*$",
        r"=\s*\\\(([^)]+)\\\)\.?\s*$",
        r"=\s*\$([^$]+)\$\.?\s*$",
        r"answer\s+is\s*[:\s]*\**\\\(([^)]+)\\\)\**",
        r"answer\s+is\s*[:\s]*\**\$([^$]+)\$\**",
        r"answer\s+is\s*[:\s]*\**([^\n.*]+)\**",
        r"(?:therefore|thus|hence|so)\s*,?\s*(?:the\s+)?"
        r"(?:answer\s+is\s*)?[:\s]*\**([^\n.*]+)\**",
        r"(?:final\s+)?answer[:\s]+\**([^\n.*]+)\**",
        r"=\s*([^\n=]+)$",
    ]

    for pattern in patterns:
        matches = re.findall(
            pattern,
            solution_str,
            re.IGNORECASE | re.MULTILINE,
        )
        if matches:
            return matches[-1].strip()

    return None


def simplify_latex(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text).strip())
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\,", "").replace(r"\!", "")
    text = text.replace(r"\;", "").replace(r"\:", "")
    text = text.replace(r"\quad", " ").replace(r"\qquad", " ")
    text = text.replace(r"\text{", "{").replace(r"\mathrm{", "{")
    text = text.replace(r"\mathbf{", "{").replace(r"\textbf{", "{")
    text = text.replace(r"\dfrac", r"\frac")
    text = text.replace(r"\tfrac", r"\frac")
    text = text.replace(r"^{\circ}", r"^\circ")
    text = text.replace("°", r"^\circ")

    for _ in range(3):
        text = re.sub(r"(\d),(\d{3})", r"\1\2", text)

    return re.sub(r"\s+", " ", text).strip()


def answers_match(pred: str, target: str) -> bool:
    pred = re.sub(r"\s+", " ", pred.strip())
    target = re.sub(r"\s+", " ", target.strip())

    if pred == target or pred.replace(" ", "") == target.replace(" ", ""):
        return True

    pred = simplify_latex(pred)
    target = simplify_latex(target)

    if pred == target or pred.replace(" ", "") == target.replace(" ", ""):
        return True

    pred_comp = pred.replace(" ", "")
    target_comp = target.replace(" ", "")

    if not re.search(r"[\\{}^_]", pred_comp):
        pred_comp = pred_comp.lower()
    if not re.search(r"[\\{}^_]", target_comp):
        target_comp = target_comp.lower()

    if pred_comp == target_comp:
        return True

    number = r"-?\d+(?:\.\d+)?"
    fraction = rf"\\frac\{{({number})\}}\{{({number})\}}"

    def parse_number(value: str):
        value = value.strip()

        match = re.fullmatch(fraction, value)
        if match:
            denominator = float(match.group(2))
            if denominator == 0:
                return None
            return float(match.group(1)) / denominator

        if re.fullmatch(number, value):
            return float(value)

        return None

    pred_num = parse_number(pred)
    target_num = parse_number(target)

    if (
        pred_num is not None
        and target_num is not None
        and abs(pred_num - target_num) < 1e-9
    ):
        return True

    pred_coords = [
        float(x)
        for x in re.findall(r"-?\d+\.?\d*", pred.replace(" ", ""))
    ]
    target_coords = [
        float(x)
        for x in re.findall(r"-?\d+\.?\d*", target.replace(" ", ""))
    ]

    return (
        bool(pred_coords)
        and len(pred_coords) == len(target_coords)
        and all(
            abs(a - b) < 1e-9
            for a, b in zip(pred_coords, target_coords)
        )
    )




@register_reward("olympiadbench_format")
def olympiadbench_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    return float(
        extract_solution(solution_str, method="strict") is not None
    )


@register_reward("olympiadbench_correctness")
def olympiadbench_correctness(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    target = str(ground_truth["answer"])

    pred = extract_solution(solution_str, method="strict")
    if pred is not None and answers_match(pred, target):
        return 1.0

    pred = extract_solution(solution_str, method="flexible")
    return float(answers_match(pred, target))


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('olympiadbench',[
        {'name': 'olympiadbench_format', 'weight': 0.1}, 
        {'name': 'olympiadbench_correctness', 'weight': 1.0}
    ], normalize_weights=False)
