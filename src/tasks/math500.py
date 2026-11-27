from collections.abc import Sequence
import re
from typing import Dict, Any, Optional

from src.core.catalog import register_reward


def normalize_answer(answer: str) -> str:
    """Exact RandOpt math reward normalization."""
    if answer is None:
        return ""
    answer = answer.strip()
    answer = re.sub(r"\s+", " ", answer)
    return answer


def simplify_latex(s: str) -> str:
    """Exact RandOpt math reward LaTeX simplification."""
    if not s:
        return ""

    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "")
    s = s.replace(r"\!", "")
    s = s.replace(r"\;", "")
    s = s.replace(r"\:", "")
    s = s.replace(r"\ ", " ")
    s = s.replace(r"\quad", " ")
    s = s.replace(r"\qquad", " ")
    s = s.replace(r"\text{", "{")
    s = s.replace(r"\mathrm{", "{")
    s = s.replace(r"\mathbf{", "{")
    s = s.replace(r"\textbf{", "{")
    s = s.replace(r"\dfrac", r"\frac")
    s = s.replace(r"\tfrac", r"\frac")
    s = s.replace(r"^{\circ}", r"^\circ")
    s = s.replace("°", r"^\circ")
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def try_numeric_comparison(answer: str, truth: str) -> bool:
    """Exact RandOpt numeric comparison."""
    try:
        def parse_fraction(s):
            s = s.strip()
            frac_match = re.match(
                r"\\frac\{([^{}]+)\}\{([^{}]+)\}",
                s,
            )
            if frac_match:
                num = float(frac_match.group(1))
                denom = float(frac_match.group(2))
                return num / denom
            return float(s)

        ans_val = parse_fraction(answer)
        truth_val = parse_fraction(truth)
        return abs(ans_val - truth_val) < 1e-9
    except (ValueError, ZeroDivisionError):
        return False


def normalize_for_comparison(s: str) -> str:
    """Exact RandOpt final normalization."""
    if not s:
        return ""

    s = simplify_latex(s)
    s = s.replace(" ", "")

    if not re.search(r"[\\{}^_]", s):
        s = s.lower()

    return s


def try_coordinate_comparison(answer: str, truth: str) -> bool:
    """Exact RandOpt coordinate comparison."""
    def extract_coords(s):
        s = s.replace(" ", "")
        numbers = re.findall(r"-?\d+\.?\d*", s)
        return [float(n) for n in numbers] if numbers else None

    ans_coords = extract_coords(answer)
    truth_coords = extract_coords(truth)

    if (
        ans_coords
        and truth_coords
        and len(ans_coords) == len(truth_coords)
    ):
        return all(
            abs(a - t) < 1e-9
            for a, t in zip(ans_coords, truth_coords)
        )

    return False


def extract_solution(
    solution_str: str,
    method: str = "strict",
) -> Optional[str]:
    """Exact RandOpt MATH-500 extraction logic."""
    assert method in ["strict", "flexible"]

    if method == "strict":
        def extract_boxed_content(s):
            results = []
            i = 0

            while i < len(s):
                if s[i:].startswith(r"\boxed{"):
                    start = i + 7
                    depth = 1
                    j = start

                    while j < len(s) and depth > 0:
                        if s[j] == "{":
                            depth += 1
                        elif s[j] == "}":
                            depth -= 1
                        j += 1

                    if depth == 0:
                        results.append(s[start:j - 1])

                    i = j
                else:
                    i += 1

            return results

        matches = extract_boxed_content(solution_str)
        if matches:
            return matches[-1]

        boxed_pattern = r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
        matches = re.findall(boxed_pattern, solution_str)
        if matches:
            return matches[-1]

        simple_pattern = r"\\boxed\{([^}]+)\}"
        matches = re.findall(simple_pattern, solution_str)
        if matches:
            return matches[-1]

        return None

    answer = extract_solution(solution_str, method="strict")
    if answer is not None:
        return answer

    inline_math_patterns = [
        r"is\s+\\\(([^)]+)\\\)\.?\s*$",
        r"is\s+\$([^$]+)\$\.?\s*$",
        r"=\s*\\\(([^)]+)\\\)\.?\s*$",
        r"=\s*\$([^$]+)\$\.?\s*$",
    ]

    for pattern in inline_math_patterns:
        matches = re.findall(
            pattern,
            solution_str,
            re.IGNORECASE | re.MULTILINE,
        )
        if matches:
            return matches[-1].strip()

    patterns = [
        r"answer\s+is\s*[:\s]*\**\\\(([^)]+)\\\)\**",
        r"answer\s+is\s*[:\s]*\**\$([^$]+)\$\**",
        r"answer\s+is\s*[:\s]*\**([^\n.*]+)\**",
        r"(?:therefore|thus|hence|so)\s*,?\s*(?:the\s+)?"
        r"(?:answer\s+is\s*)?[:\s]*\**([^\n.*]+)\**",
        r"(?:final\s+)?answer[:\s]+\**([^\n.*]+)\**",
        r"=\s*([^\n=]+)$",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, solution_str, re.IGNORECASE)
        if matches:
            return matches[-1].strip()

    return None


def randopt_compute_score(
    solution_str: str,
    ground_truth: str,
    method: str = "strict",
    format_score: float = 0.0,
    score: float = 1.0,
) -> float:
    """Exact RandOpt MATH-500 compute_score logic."""
    answer = extract_solution(solution_str, method=method)
    if answer is None:
        return 0.0

    norm_answer = normalize_answer(answer)
    norm_truth = normalize_answer(ground_truth)

    if norm_answer == norm_truth:
        return score

    if norm_answer.replace(" ", "") == norm_truth.replace(" ", ""):
        return score

    simp_answer = simplify_latex(norm_answer)
    simp_truth = simplify_latex(norm_truth)

    if simp_answer == simp_truth:
        return score

    if simp_answer.replace(" ", "") == simp_truth.replace(" ", ""):
        return score

    final_answer = normalize_for_comparison(norm_answer)
    final_truth = normalize_for_comparison(norm_truth)

    if final_answer == final_truth:
        return score

    if try_numeric_comparison(simp_answer, simp_truth):
        return score

    if try_coordinate_comparison(simp_answer, simp_truth):
        return score

    return format_score




@register_reward("math500_format")
def math500_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    return float(extract_solution(solution_str, method="strict") is not None)


@register_reward("math500_correctness")
def math500_correctness(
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
    #not strict parsing
    if reward == 0:
        reward = randopt_compute_score(
            solution_str,
            target,
            method="flexible",
        )

    return float(reward)


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('math500', [
        {'name': 'math500_format', 'weight': 0.1}, 
        {'name': 'math500_correctness', 'weight': 1.0}
    ], normalize_weights=False)
