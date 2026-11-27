"""Acquire and normalize math500 into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from collections.abc import Sequence
from typing import Dict, Any


class Preprocessor(TaskPreprocessor):
    data_source = "math500"

    # Preserve the benchmark prefix partition: 200 train, 300 validation.
    train_source = PreparationSource(
        file_name="train.jsonl", hf_repo="HuggingFaceH4/MATH-500",
        hf_subset=None, hf_split="test[:200]",
    )
    validation_source = PreparationSource(
        file_name="validation.jsonl", hf_repo="HuggingFaceH4/MATH-500",
        hf_subset=None, hf_split="test[200:]",
    )


    system_prompt = (
        "Please reason step by step, and put your final answer within "
        "\\boxed{}."
    )

    @staticmethod
    def _answers(value: Any) -> list[str]:
        raw_answers = (
            value
            if isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            else [value]
        )

        answers = []
        for raw_answer in raw_answers:
            answer = str(raw_answer).strip()
            if answer and answer not in answers:
                answers.append(answer)

        if not answers:
            raise ValueError(
                "MATH rows require at least one nonempty answer."
            )

        return answers

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        problem = str(item["problem"]).strip()
        answers = self._answers(item["answer"])
        row_id = str(item.get("id") or f"math500:{item['unique_id']}")
        benchmark, separator, _ = row_id.partition(":")

        if not problem:
            raise ValueError("MATH rows require a nonempty problem.")
        if not separator or not benchmark:
            raise ValueError(
                "MATH row IDs must use the '<benchmark>:<row>' format."
            )

        return self.make_record(
            prompt=self._default_format_prompt(problem),
            ground_truth={
                "answer": answers[0],
                "answers": answers,
                "reference_text": answers[0],
            },
            extra_info={
                "id": row_id,
                "benchmark": benchmark,
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
