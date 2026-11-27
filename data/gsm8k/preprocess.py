"""Acquire and normalize gsm8k into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Dict, Any
from src.tasks.gsm8k import extract_solution


class Preprocessor(TaskPreprocessor):
    data_source = "gsm8k"

    train_source = PreparationSource(
        file_name="train.jsonl",
        hf_repo="openai/gsm8k",
        hf_split="train",
        hf_subset="main",
    )
    validation_source = PreparationSource(
        file_name="validation.jsonl",
        hf_repo="openai/gsm8k",
        hf_split="test",
        hf_subset="main",
    )


    system_prompt = (
        "Solve the mathematics problem step by step. "
        "End your response with the final answer in the format "
        "'#### <answer>'."
    )

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        question = str(item["question"]).strip()
        raw_answer = str(item["answer"]).strip()

        if not question:
            raise ValueError("GSM8K rows require a nonempty question.")
        if not raw_answer:
            raise ValueError("GSM8K rows require a nonempty answer.")

        # RandOpt's reward receives only the final numeric ground truth.
        answer = extract_solution(raw_answer, method="strict")
        if answer is None:
            answer = extract_solution(raw_answer, method="flexible")
        if answer is None:
            raise ValueError("Could not extract GSM8K ground-truth answer.")

        return self.make_record(
            prompt=self._default_format_prompt(question),
            ground_truth={
                "answer": answer,
                "reference_text": raw_answer, #IT HAS THE COT INSIDE
                "raw_answer": raw_answer,
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
