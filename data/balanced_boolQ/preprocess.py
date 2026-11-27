"""Prepare Hugging Face BoolQ as balanced, strictly alternating canonical Parquet.

Both train.parquet and validation.parquet are written in True/False/True/False/...
order. The majority-class tail is dropped, so the complete exported split is
balanced and every even-length contiguous slice is exactly balanced.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor


class Preprocessor(TaskPreprocessor):
    """Canonical BoolQ recipe using the official Hugging Face train/validation splits."""

    data_source = "boolq"
    seed = 42
    balance_field = "target_id"

    def sources(self):
        return {
            "train": PreparationSource(
                file_name=None,
                hf_repo="google/boolq",
                hf_split="train",
            ),
            "validation": PreparationSource(
                file_name=None,
                hf_repo="google/boolq",
                hf_split="validation",
            ),
        }

    def parse_entry(self, item, *, raw_index):
        question = str(item["question"]).strip()
        passage = str(item["passage"]).strip()
        answer = bool(item["answer"])

        if not question.endswith("?"):
            question += "?"

        user = f"{passage}\nQuestion: {question}\nAnswer:"

        labels = ["no", "yes"]
        target_id = int(answer)
        target = {
            "target_id": target_id,
            "reference_text": labels[target_id],
            "accepted_responses": labels,
        }

        return self.make_record(
            prompt=[
                {
                    "role": "system",
                    "content": "Answer the yes/no question using the passage. Respond only with yes or no.",
                },
                {"role": "user", "content": user},
            ],
            ground_truth=target,
            extra_info={
                "question": item["question"],
                "passage": item["passage"],
                "answer": answer,
            },
        )

    @staticmethod
    def _target_id(record):
        return int(record["reward_model"]["ground_truth"]["target_id"])

    def normalize(self, rows, *, split, max_samples=-1):
        # Let the common preparation code parse and deterministically shuffle the
        # label buckets, but do not cap yet: capping must happen after we have
        # constructed the exactly balanced alternating sequence.
        records, rejected = super().normalize(rows, split=split, max_samples=-1)

        false_rows = []
        true_rows = []
        for record in records:
            target_id = self._target_id(record)
            if target_id == 0:
                false_rows.append(record)
            elif target_id == 1:
                true_rows.append(record)
            else:
                raise ValueError(f"Unexpected BoolQ target_id: {target_id!r}")

        # Drop the majority-class tail. This makes the *entire* saved split
        # balanced, not just its initial prefix.
        pairs = min(len(false_rows), len(true_rows))

        # Explicitly save in True, False, True, False, ... order.
        balanced = []
        for i in range(pairs):
            balanced.append(true_rows[i])
            balanced.append(false_rows[i])

        if max_samples >= 0:
            balanced = balanced[:max_samples]

        # Hard guarantee on the exported ordering. For an odd-length cap, exact
        # 50/50 balance is mathematically impossible, but alternation still holds.
        expected = 1
        for index, record in enumerate(balanced):
            target_id = self._target_id(record)
            if target_id != expected:
                raise AssertionError(
                    f"{split}: ordering failure at row {index}: "
                    f"expected target_id={expected}, got {target_id}"
                )
            expected = 1 - expected

        if len(balanced) % 2 == 0:
            n_true = sum(self._target_id(record) == 1 for record in balanced)
            n_false = len(balanced) - n_true
            if n_true != n_false:
                raise AssertionError(
                    f"{split}: expected an exactly balanced even-length split, "
                    f"got true={n_true}, false={n_false}"
                )

        return balanced, rejected


if __name__ == "__main__":
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
