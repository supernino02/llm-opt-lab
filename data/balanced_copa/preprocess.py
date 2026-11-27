"""Acquire and normalize balanced_copa into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Dict, Any


class Preprocessor(TaskPreprocessor):
    data_source = "balanced_copa"
    balance_field = "choice_index"
    train_source = PreparationSource(
        file_name="train.jsonl",
        hf_repo="pkavumba/balanced-copa",
        hf_split="train",
    )
    validation_source = PreparationSource(
        file_name="validation.jsonl",
        hf_repo="pkavumba/balanced-copa",
        hf_split="test",
    )
    system_prompt = (
        "Solve the COPA causal reasoning problem. "
        "Choose the more plausible alternative and respond with exactly one of "
        "the two provided choice strings and nothing else."
    )
    prompt_template = (
        "Premise: {premise}\n"
        "{question_text}\n\n"
        "Choices:\n"
        "- {choice1}\n"
        "- {choice2}\n\n"
        "Respond with exactly one of the two choices and nothing else."
    )

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        premise = str(item["premise"]).strip()
        question = str(item["question"]).strip().lower()
        choice1 = str(item["choice1"]).strip()
        choice2 = str(item["choice2"]).strip()

        try:
            label = int(item["label"])
        except (TypeError, ValueError) as exc:
            raise ValueError("COPA labels must be 0 or 1.") from exc

        if not premise:
            raise ValueError("COPA rows require a nonempty premise.")
        if question not in {"cause", "effect"}:
            raise ValueError("COPA question must be either 'cause' or 'effect'.")
        if not choice1 or not choice2:
            raise ValueError("COPA rows require two nonempty choices.")
        if label not in {0, 1}:
            raise ValueError("COPA labels must be 0 or 1.")
        if choice1.casefold() == choice2.casefold():
            raise ValueError("COPA choices must be distinct.")

        if question == "cause":
            question_text = "Which alternative is the more plausible cause of the premise?"
        else:
            question_text = "Which alternative is the more plausible effect of the premise?"

        choices = [choice1, choice2]
        correct_choice = choices[label]

        return self.make_record(
            prompt=self._default_format_prompt(
                self.prompt_template.format(
                    premise=premise,
                    question_text=question_text,
                    choice1=choice1,
                    choice2=choice2,
                )
            ),
            ground_truth={
                "reference_text": correct_choice,
                "accepted_responses": choices,
            },
            extra_info={
                "id": str(item["id"]),
                "question": question,
                "mirrored": bool(item["mirrored"]),
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
