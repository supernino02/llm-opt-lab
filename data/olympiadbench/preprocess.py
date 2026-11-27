"""Acquire and normalize olympiadbench into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Any, Dict


def clean_ground_truth(answer: str) -> str:
    answer = str(answer).strip()
    if answer.startswith("$"):
        answer = answer[1:].strip()
    if answer.endswith("$"):
        answer = answer[:-1].strip()
    return answer


class Preprocessor(TaskPreprocessor):
    data_source = "olympiadbench"

    # English, text-only competition maths: 200 train, 474 validation.
    train_source = PreparationSource(
        file_name="train.jsonl", hf_repo="Hothan/OlympiadBench",
        hf_subset='OE_TO_maths_en_COMP', hf_split="train[:200]",
    )
    validation_source = PreparationSource(
        file_name="validation.jsonl", hf_repo="Hothan/OlympiadBench",
        hf_subset='OE_TO_maths_en_COMP', hf_split="train[200:]",
    )


    prompt_template = (
        "{question}\n\n"
        "Let’s think step by step and put the final answer within \\boxed{{}}."
    )

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        question = str(item["question"]).strip()

        final_answer = item["final_answer"]
        raw_answer = (
            final_answer[0]
            if isinstance(final_answer, (list, tuple)) and final_answer
            else final_answer
        )
        answer = clean_ground_truth(raw_answer)

        if not question:
            raise ValueError("OlympiadBench rows require a nonempty question.")
        if not answer:
            raise ValueError("OlympiadBench rows require a nonempty final answer.")

        return self.make_record(
            prompt=self.prompt_template.format(question=question),
            ground_truth={
                "answer": answer,
                "reference_text": answer,
            },
            extra_info={
                "ground_truth_raw": str(raw_answer),
                "subject": str(item.get("subject", "Math")),
                "subfield": str(item.get("subfield", "")),
                "answer_type": str(item.get("answer_type", "Numerical")),
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
