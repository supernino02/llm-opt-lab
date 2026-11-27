"""Acquire and normalize multirc into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Dict, Any


class Preprocessor(TaskPreprocessor):
    data_source = "multirc"
    balance_field = "target_id"

    train_source = PreparationSource(
        file_name="train.jsonl",
        hf_repo="aps/super_glue",
        hf_subset="multirc",
        hf_split="train",
    )

    validation_source = PreparationSource(
        file_name="validation.jsonl",
        hf_repo="aps/super_glue",
        hf_subset="multirc",
        hf_split="validation",
    )


    system_prompt = (
        "Read the paragraph, question, and proposed answer. "
        "Determine whether the proposed answer correctly answers the question. "
        "Answer with exactly one label: False or True."
    )

    prompt_template = (
        "Paragraph:\n{paragraph}\n"
        "Question:\n{question}\n"
        "Proposed answer:\n{answer}\n"
        "Answer:\n"
    )

    label_map = {
        0: "False",
        1: "True",
    }

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        label_id = int(item["label"])
        paragraph = str(item["paragraph"]).strip()
        question = str(item["question"]).strip()
        answer = str(item["answer"]).strip()

        if label_id not in self.label_map:
            raise ValueError(f"Invalid label_id {label_id} in MultiRC entry.")
        if not paragraph:
            raise ValueError("MultiRC entries require a nonempty paragraph.")
        if not question:
            raise ValueError("MultiRC entries require a nonempty question.")
        if not answer:
            raise ValueError("MultiRC entries require a nonempty proposed answer.")

        idx = item.get("idx")
        if not isinstance(idx, dict):
            raise ValueError("MultiRC entries require an 'idx' dictionary.")

        for key in ("paragraph", "question", "answer"):
            if key not in idx:
                raise ValueError(f"MultiRC idx is missing {key!r}.")

        return self.make_record(
            prompt=self._default_format_prompt(
                self.prompt_template.format(
                    paragraph=paragraph,
                    question=question,
                    answer=answer,
                )
            ),
            ground_truth={
                "target_id": label_id,
                "reference_text": self.label_map[label_id],
                "accepted_responses": list(self.label_map.values()),
            },
            extra_info={
                "paragraph_id": int(idx["paragraph"]),
                "question_id": int(idx["question"]),
                "answer_id": int(idx["answer"]),
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
