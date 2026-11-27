"""Acquire and normalize countdown into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Dict, Any
from fractions import Fraction
from functools import lru_cache
from src.core.data.records import validate_sample_limit


@lru_cache(maxsize=4096)
def solve(numbers, target):
    """Find a reference expression using each number exactly once, with exact arithmetic."""
    def search(values):
        if len(values) == 1:
            return values[0][1] if values[0][0] == target else None
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                a, ae = values[i]
                b, be = values[j]
                rest = [value for k, value in enumerate(values) if k not in (i, j)]
                candidates = [(a + b, f"({ae}+{be})"), (a - b, f"({ae}-{be})"),
                              (b - a, f"({be}-{ae})"), (a * b, f"({ae}*{be})")]
                if b:
                    candidates.append((a / b, f"({ae}/{be})"))
                if a:
                    candidates.append((b / a, f"({be}/{ae})"))
                seen = set()
                for value, expression in candidates:
                    if value in seen:
                        continue
                    seen.add(value)
                    answer = search([*rest, (value, expression)])
                    if answer is not None:
                        return answer
        return None
    return search([(Fraction(number), str(number)) for number in numbers])


class Preprocessor(TaskPreprocessor):
    data_source = "countdown"
    balance_field = "number_count"

    train_source = PreparationSource(file_name="train.jsonl",
        hf_repo="predibase/countdown", hf_split="train+test",
        revision="d16111a35f02d746107d8424c4720161fd65c37a")
    validation_source = PreparationSource(file_name="validation.jsonl",
        hf_repo="predibase/countdown", hf_split="train+test",
        revision="d16111a35f02d746107d8424c4720161fd65c37a")


    system_prompt = (
        "You are a helpful assistant. You first think about the reasoning "
        "process in your mind and then provide the user with the answer."
    )

    prompt_template = (
        "Using the numbers {numbers}, create an equation that equals {target}. "
        "You can use basic arithmetic operations (+, -, *, /) and each number "
        "can only be used once. Show your work in <think> </think> tags. "
        "And return the final answer in <answer> </answer> tags, for example "
        "<answer> (1 + 2) / 3 </answer>."
    )

    split_sizes = {"train": 500, "validation": 500}

    def normalize(self, rows, *, split, max_samples=-1):
        validate_sample_limit(max_samples)
        # HF order is 1,000 training rows followed by 500 test rows. Keep the
        # output training set inside HF train. Prefer HF test for validation;
        # fill its missing four-number quota from unused HF training problems.
        groups = {3: [], 4: []}
        seen = set()
        for index, row in enumerate(rows):
            numbers = tuple(row.get("numbers", row.get("nums", [])))
            key = (tuple(sorted(numbers)), row["target"])
            if len(numbers) not in groups or key in seen:
                continue
            if solve(numbers, row["target"]) is None:
                continue
            seen.add(key)
            groups[len(numbers)].append((index, row))
        training, heldout = {}, {}
        for count, candidates in groups.items():
            training[count] = [pair for pair in candidates if pair[0] < 1000][:250]
            training_ids = {pair[0] for pair in training[count]}
            remaining = [pair for pair in candidates if pair[0] not in training_ids]
            remaining.sort(key=lambda pair: (pair[0] < 1000, pair[0]))
            heldout[count] = remaining[:250]
            if len(training[count]) != 250 or len(heldout[count]) != 250:
                raise ValueError(f"Countdown HF source lacks 500 distinct solvable {count}-number problems.")
        if split not in self.split_sizes:
            raise ValueError("Countdown declares only train and validation splits.")
        chosen = training if split == "train" else heldout
        limit = self.split_sizes[split] if max_samples == -1 else min(500, max_samples)
        if limit % 2:
            raise ValueError("Countdown --max-samples must be even to preserve the 50/50 balance.")
        selected = []
        for three, four in zip(chosen[3], chosen[4]):
            for index, row in (three, four):
                selected.append({**row, "id": index, "hf_partition": "train" if index < 1000 else "test"})
        return super().normalize(selected, split=split, max_samples=limit)

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        numbers = list(item.get("numbers", item.get("nums", [])))
        target = item["target"]
        solution = str(item.get("solution") or solve(tuple(numbers), target) or "").strip()

        if not numbers:
            raise ValueError("Countdown rows require a nonempty numbers list.")
        
        if not solution:
            raise ValueError("Countdown rows require a nonempty solution.")

        return self.make_record(
            prompt=self._default_format_prompt(
                self.prompt_template.format(
                    numbers=numbers,
                    target=target,
                )
            ),
            ground_truth={
                "numbers": numbers,
                "target": target,
                "reference_text": solution,
            },
            extra_info={
                "id": int(item.get("id", raw_index)),
                "hf_partition": str(item.get("hf_partition", "")),
                "number_count": len(numbers),
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
