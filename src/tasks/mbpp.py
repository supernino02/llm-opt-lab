import re
from typing import Any, Dict

from src.core.catalog import register_reward


class _MBPPUtils:
    @staticmethod
    def extract_code(response: str) -> str:
        matches = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
        if matches:
            return matches[-1].strip()

        matches = re.findall(r"```python\n?(.*?)```", response, re.DOTALL)
        if matches:
            return matches[-1].strip()

        matches = re.findall(r"```\n?(.*?)```", response, re.DOTALL)
        if matches:
            return matches[-1].strip()

        return ""

    @staticmethod
    def normalize_setup_code(value: Any) -> str:
        if value is None:
            return ""
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, list):
            return "\n".join(str(x) for x in value if x)
        return str(value)


@register_reward("mbpp_format")
def mbpp_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    return float(bool(_MBPPUtils.extract_code(solution_str)))


@register_reward("mbpp_correctness", execution="sandbox_required")
def mbpp_correctness(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    code = _MBPPUtils.extract_code(solution_str)
    if not code:
        raise ValueError("No Python code found in the output.")

    setup_code = _MBPPUtils.normalize_setup_code(
        ground_truth.get("test_setup_code", "")
    )
    tests = ground_truth["test_list"]
    if hasattr(tests, "tolist"):
        tests = tests.tolist()

    namespace: Dict[str, Any] = {}
    source = (setup_code + "\n" if setup_code.strip() else "") + code
    exec(source, namespace)

    for test in tests:
        exec(str(test), namespace)

    return 1.0


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('mbpp', [
        {'name': 'mbpp_format', 'weight': 0.1}, 
        {'name': 'mbpp_correctness', 'weight': 1.0}
    ], normalize_weights=False)
