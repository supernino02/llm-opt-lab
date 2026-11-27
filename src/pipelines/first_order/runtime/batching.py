"""Native dataset-to-TRL adapters and minibatch-local evaluation padding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from torch.utils.data import Dataset
from src.core.data.records import record_prompt, record_ground_truth, supervised_text


def grpo_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expose native dataset records to TRL's native GRPO collator."""
    output = []
    for index, record in enumerate(records):
        try:
            prompt = record_prompt(record)
            target = record_ground_truth(record)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(
                f"Normalized dataset record {index} requires prompt and target."
            ) from exc
        output.append({
            "prompt": prompt,
            "target": target,
            "sample_index": index,
        })
    return output


def sft_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build TRL's prompt-completion schema (and completion-only loss)."""
    output = []
    for index, record in enumerate(records):
        try:
            prompt = record_prompt(record)
            target = record_ground_truth(record)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(
                f"Normalized dataset record {index} requires prompt and target."
            ) from exc
        output.append({
            "prompt": prompt,
            "completion": supervised_text(target, index),
        })
    return output


class PromptDataset(Dataset):
    """Raw canonical records for deterministic evaluator passes.

    Tokenization happens in :class:`DynamicPromptCollator`, after the dataloader
    selects a minibatch. An outlier therefore affects only its own minibatch's width.
    """

    def __init__(self, records: Sequence[Mapping[str, Any]]) -> None:
        self.records = grpo_records(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return dict(self.records[index])


@dataclass
class DynamicPromptCollator:
    tokenizer: Any
    max_prompt_length: int
    pad_to_multiple_of: int | None = None

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty prompt minibatch.")
        prompts = [str(item["prompt"]) for item in batch]
        previous_padding_side = getattr(self.tokenizer, "padding_side", None)
        try:
            self.tokenizer.padding_side = "left"
            encoded = self.tokenizer(
                prompts,
                max_length=int(self.max_prompt_length),
                truncation=True,
                padding=True,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
            )
        finally:
            if previous_padding_side is not None:
                self.tokenizer.padding_side = previous_padding_side
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "indices": [int(item["sample_index"]) for item in batch],
            "prompts": prompts,
            "targets": [item["target"] for item in batch],
        }
