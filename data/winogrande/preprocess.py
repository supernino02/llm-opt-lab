"""Acquire and normalize winogrande into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Dict, Any


class Preprocessor(TaskPreprocessor):
    data_source = "winogrande"
    balance_field = "target_id"

    train_source = PreparationSource(
        file_name="train.jsonl",
        hf_repo="allenai/winogrande",
        hf_split="train",
        hf_subset="winogrande_m",
    )

    # The official validation split is labeled and is the split used by
    # ZO-Bench for evaluation.
    validation_source = PreparationSource(
        file_name="validation.jsonl",
        hf_repo="allenai/winogrande",
        hf_split="validation",
        hf_subset="winogrande_m",
    )


    system_prompt = (
        "Solve the WinoGrande commonsense reasoning problem. "
        "Choose the option that correctly fills the blank in the sentence. "
        "Answer with exactly one of the two provided option strings and nothing else."
    )

    prompt_template = (
        "Sentence:\n{sentence}\n"
        "Options:\n"
        "- {option1}\n"
        "- {option2}\n"
        "Answer:\n"
    )

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        sentence = str(item["sentence"]).strip()
        option1 = str(item["option1"]).strip()
        option2 = str(item["option2"]).strip()
        answer = str(item["answer"]).strip()

        if not sentence:
            raise ValueError("WinoGrande entries require a nonempty sentence.")
        if "_" not in sentence:
            raise ValueError("WinoGrande sentence must contain the '_' blank.")
        if not option1:
            raise ValueError("WinoGrande entries require a nonempty option1.")
        if not option2:
            raise ValueError("WinoGrande entries require a nonempty option2.")
        if answer not in {"1", "2"}:
            raise ValueError(
                f"WinoGrande answer must be '1' or '2', got {answer!r}."
            )

        target_id = int(answer) - 1
        choices = [option1, option2]
        reference_text = choices[target_id]

        return self.make_record(
            prompt=self.prompt_template.format(
                sentence=sentence,
                option1=option1,
                option2=option2,
            ),
            ground_truth={
                "target_id": target_id,
                "reference_text": reference_text,
                "accepted_responses": choices,
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
