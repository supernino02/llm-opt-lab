"""Acquire and normalize rocstories into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Any, Dict
import hashlib
import random
import re
from src.tasks.rocstories import SENTENCE_LABELS, NUM_SENTENCES


class Preprocessor(TaskPreprocessor):
    data_source = "rocstories"

    train_source = PreparationSource(file_name="train.jsonl",
        hf_repo="hamishivi/ROCStories", hf_split="train",
        revision="cd2b3893a6ee30afada293d5a8f877c3023530e1")
    validation_source = PreparationSource(file_name="validation.jsonl",
        hf_repo="hamishivi/ROCStories", hf_split="test",
        revision="cd2b3893a6ee30afada293d5a8f877c3023530e1")


    system_prompt = (
        "You are a helpful assistant that excels at story comprehension and "
        "logical reasoning. Given shuffled sentences from a story, you carefully "
        "analyze the narrative flow and temporal cues to determine the correct "
        "chronological order."
    )

    prompt_template = (
        "Below are 5 sentences from a story, but they are in the wrong order.\n"
        "Please arrange them in the correct chronological order.\n\n"
        "Title: {title}\n\n"
        "{sentences_text}\n\n"
        "Output the correct order as comma-separated letters "
        "(e.g., B,A,D,E,C).\n"
        "Only output the letters, nothing else."
    )

    # The HF validation partition has only 7,852 stories. Use its disjoint test
    # partition to retain the previous 9,817-row held-out size.
    split_sizes = {"train": 200, "validation": 9817}

    def normalize(self, rows, *, split, max_samples=-1):
        from src.core.data.records import validate_record, validate_sample_limit
        validate_sample_limit(max_samples)
        size = self.split_sizes.get(split)
        selected = rows
        if size is not None:
            selected, valid = [], 0
            for raw_index, item in enumerate(rows):
                selected.append(item)
                try:
                    validate_record(self.parse_entry(item, raw_index=raw_index))
                except (ValueError, KeyError, TypeError):
                    continue
                valid += 1
                if valid == size:
                    break
            if valid != size:
                raise ValueError(f"ROCStories/{split}: expected {size} valid stories, got {valid}.")
        return super().normalize(selected, split=split, max_samples=max_samples)

    @staticmethod
    def ordering_entry(item):
        # This repository provides the first sentence and the remaining text.
        # Accept only continuations with four boundaries under the deterministic punctuation rule.
        continuation = str(item["continuation"]).strip()
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'])', continuation)
        if len(sentences) != 4 or any(not sentence.strip() for sentence in sentences):
            raise ValueError("ROCStories continuation must split into exactly four sentences.")
        sentences = [str(item["prompt"]).strip(), *sentences]
        if not sentences[0]:
            raise ValueError("ROCStories requires a nonempty first sentence.")
        story_id = hashlib.sha256(str(item["text"]).encode()).hexdigest()[:20]
        permutation = list(range(NUM_SENTENCES))
        random.Random(int(story_id, 16)).shuffle(permutation)
        if permutation == list(range(NUM_SENTENCES)):
            permutation = permutation[1:] + permutation[:1]
        return {"story_id": story_id, "title": "",
                "shuffled_sentences": [sentences[i] for i in permutation],
                "gold_order": [permutation.index(i) for i in range(NUM_SENTENCES)]}

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        if "shuffled_sentences" not in item:
            item = self.ordering_entry(item)
        title = str(item.get("title", "")).strip()
        shuffled_sentences = list(item["shuffled_sentences"])
        gold_order = [int(index) for index in item["gold_order"]]

        if len(shuffled_sentences) != NUM_SENTENCES:
            raise ValueError(
                "ROCStories rows require exactly 5 shuffled sentences."
            )
        if sorted(gold_order) != list(range(NUM_SENTENCES)):
            raise ValueError(
                "ROCStories gold_order must be a permutation of 0..4."
            )

        sentences_text = "\n".join(
            f"Sentence {SENTENCE_LABELS[i]}: {sentence}"
            for i, sentence in enumerate(shuffled_sentences)
        )

        gold_labels = [
            SENTENCE_LABELS[index]
            for index in gold_order
        ]
        gold_answer = ",".join(gold_labels)

        return self.make_record(
            prompt=self._default_format_prompt(
                self.prompt_template.format(
                    title=title,
                    sentences_text=sentences_text,
                )
            ),
            ground_truth={
                "gold_order": gold_order,
                "gold_labels": gold_labels,
                "gold_answer": gold_answer,
                "reference_text": gold_answer,
            },
            extra_info={
                "story_id": item.get("story_id", item.get("id", "")),
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
