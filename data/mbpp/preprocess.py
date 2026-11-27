"""Acquire and normalize mbpp into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Any, Dict


class Preprocessor(TaskPreprocessor):
    data_source = "mbpp"

    # Preserve the released 200/764 partition; exclude the ten prompt examples.
    train_source = PreparationSource(
        file_name="train.jsonl", hf_repo="google-research-datasets/mbpp",
        hf_subset='full', hf_split="train[:200]",
    )
    validation_source = PreparationSource(
        file_name="validation.jsonl", hf_repo="google-research-datasets/mbpp",
        hf_subset='full', hf_split="test+validation+train[200:]",
    )


    system_prompt = (
        "You are a Python programming assistant. "
        "Write clean, correct Python code to solve the given problem."
    )

    prompt_template = (
        "{text}\n\n"
        "Your code should pass these tests:\n{tests}\n\n"
        "Think through your solution in <think> </think> tags.\n"
        "Return your final Python code in <answer> </answer> tags, e.g.:\n"
        "<answer>\n"
        "def solution(x):\n"
        "    return x + 1\n"
        "</answer>"
    )

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        text = str(item["text"]).strip()
        code = str(item["code"]).strip()
        test_list = list(item["test_list"])
        test_setup_code = item.get("test_setup_code", "")

        if not text:
            raise ValueError("MBPP rows require nonempty problem text.")
        if not code:
            raise ValueError("MBPP rows require nonempty reference code.")
        if not test_list:
            raise ValueError("MBPP rows require at least one test.")

        return self.make_record(
            prompt=self._default_format_prompt(
                self.prompt_template.format(
                    text=text,
                    tests="\n".join(str(test) for test in test_list[:3]),
                )
            ),
            ground_truth={
                "code": code,
                "test_list": test_list,
                "test_setup_code": test_setup_code,
                "reference_text": code,
            },
            extra_info={
                "task_id": item["task_id"],
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
