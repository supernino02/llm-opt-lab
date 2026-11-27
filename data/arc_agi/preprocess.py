"""Acquire and normalize arc_agi into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
import json
import hashlib
from typing import Any, Dict
from src.tasks.arc_agi import _validate_grid


def _grid_to_text(grid: list[list[int]]) -> str:
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)

def _validate_task_pairs(value: Any, *, name: str) -> list[dict[str, list[list[int]]]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must contain at least one pair")
    pairs = []
    for index, pair in enumerate(value):
        if not isinstance(pair, dict):
            raise ValueError(f"{name}[{index}] must be an object")
        pairs.append({
            "input": _validate_grid(pair.get("input"), name=f"{name}[{index}].input"),
            "output": _validate_grid(pair.get("output"), name=f"{name}[{index}].output"),
        })
    return pairs

def _build_prompt(demonstrations: list[dict], test_inputs: list[list[list[int]]]) -> str:
    sections = [
        "You are solving an ARC-AGI grid-transformation task.",
        "Infer the rule mapping each demonstration input grid to its output grid.",
        "Grid cells are integers from 0 to 9. Apply the same rule to every test input.",
        "",
        "Demonstration examples:",
    ]
    for index, pair in enumerate(demonstrations, start=1):
        sections.extend([
            f"Example {index} input:",
            _grid_to_text(pair["input"]),
            f"Example {index} output:",
            _grid_to_text(pair["output"]),
            "",
        ])
    sections.append("Test inputs:")
    for index, grid in enumerate(test_inputs, start=1):
        sections.extend([f"Test input {index}:", _grid_to_text(grid), ""])
    sections.extend([
        "Write exactly one Python implementation in a single ```python ... ``` block.",
        "It must define transform(grid), accepting one list of list of integers and returning one list of list of integers.",
        "Do not use imports, external state, file access, or network access.",
        "The evaluator will run transform on every demonstration input and every test input.",
    ])
    return "\n".join(sections)


class Preprocessor(TaskPreprocessor):
    data_source = "arc_agi"
    """Public ARC-AGI-1 puzzles, with 200 training and 200 evaluation tasks."""

    train_source = PreparationSource(file_name="train.jsonl",
        hf_repo="lordspline/arc-agi", hf_split="training[:200]",
        revision="f323416db0d359989e3e88630ca0c21911f31754")
    validation_source = PreparationSource(file_name="validation.jsonl",
        hf_repo="lordspline/arc-agi", hf_split="evaluation[:200]",
        revision="f323416db0d359989e3e88630ca0c21911f31754")

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        row_id = str(item.get("id") or hashlib.sha256(
            json.dumps(item, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:20]).strip()
        if not row_id:
            raise ValueError("ARC-AGI rows require a stable id.")
        demonstrations = _validate_task_pairs(item.get("train"), name="train")
        tests = _validate_task_pairs(item.get("test"), name="test")
        test_inputs = [pair["input"] for pair in tests]
        test_outputs = [pair["output"] for pair in tests]
        return self.make_record(
            prompt=_build_prompt(demonstrations, test_inputs),
            ground_truth={
                "reference_text": json.dumps(test_outputs, separators=(",", ":")),
                "demonstrations": demonstrations,
                "test_inputs": test_inputs,
                "test_outputs": test_outputs,
            },
            extra_info={"id": row_id},
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
