"""Reproduce MeZO's tar-based splits and export canonical task records.

The upstream generator is intentionally unmodified, including its CoLA shuffle,
class shortages, and original (non-GLUE) SST-2 choice.
"""
from __future__ import annotations

import csv
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor, sha256_file

HERE = Path(__file__).resolve().parent
ARCHIVE_URL = "https://nlp.cs.princeton.edu/projects/lm-bff/datasets.tar"
ARCHIVE_SHA256 = "5d4632c81aabed2db0edcb1cd43e2cf03a35046d8d512cd0485760217d2f1249"
GENERATOR_SHA256 = "5ed0bae1742b4f72818e8142cce308d66cfcd91f7147d16ffafdf75d0249cae5"
SETTINGS = [(k, seed) for k in (16, 512) for seed in (100, 13, 21, 42, 87)]
CSV_TASKS = {"sst-5", "mr", "cr", "mpqa", "subj", "trec"}
REFERENCES = json.loads((HERE / "reference_split_hashes.json").read_text())


def cache_dir():
    from huggingface_hub.constants import HF_HOME
    return Path(HF_HOME) / "mezo_lm_bff"


def _raw_name(task, split):
    stem = {"validation": "dev_matched" if task == "MNLI" else "dev",
            "test": "test_matched" if task == "MNLI" else "test"}.get(split, split)
    return stem + (".csv" if task in CSV_TASKS else ".tsv")


def _verify_generated(directory):
    for key, expected in REFERENCES.items():
        task, setting, split = key.split("/")
        suffix = ".csv" if task in CSV_TASKS else ".tsv"
        file = directory / task / setting / (split + suffix)
        actual = sha256_file(file)
        if actual != expected:
            raise ValueError(f"Source reproduction mismatch: {key}: {actual} != {expected}")


@lru_cache(maxsize=1)
def ensure_generated():
    """Acquire one shared cached tar and reproduce all settings in original order."""
    import numpy
    import pandas
    directory = cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    generator = HERE / "_mezo_generate_k_shot_data.py"
    if sha256_file(generator) != GENERATOR_SHA256:
        raise ValueError("The vendored original MeZO generator was modified.")
    with (directory / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive = directory / "datasets.tar"
        if not archive.exists():
            temporary = directory / "datasets.tar.partial"
            try:
                with urlopen(ARCHIVE_URL, timeout=120) as response, temporary.open("wb") as output:
                    shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
                if sha256_file(temporary) != ARCHIVE_SHA256:
                    raise ValueError("Downloaded tar does not match the audited archive SHA-256.")
                temporary.replace(archive)
            finally:
                temporary.unlink(missing_ok=True)
        if sha256_file(archive) != ARCHIVE_SHA256:
            raise ValueError(f"Cached archive checksum mismatch: {archive}")
        extracted = directory / "extracted"
        extraction_marker = extracted / ".archive.sha256"
        if not extraction_marker.exists() or extraction_marker.read_text().strip() != ARCHIVE_SHA256:
            stage = Path(tempfile.mkdtemp(prefix="extract-", dir=directory))
            try:
                with tarfile.open(archive) as source:
                    for member in source:
                        path = PurePosixPath(member.name)
                        if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "original":
                            raise ValueError(f"Unexpected archive member: {member.name}")
                        destination = stage.joinpath(*path.parts)
                        if member.isdir():
                            destination.mkdir(parents=True, exist_ok=True)
                        elif member.isfile():
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            with source.extractfile(member) as stream, destination.open("wb") as output:
                                shutil.copyfileobj(stream, output)
                        else:
                            raise ValueError(f"Unsupported archive member type: {member.name}")
                (stage / ".archive.sha256").write_text(ARCHIVE_SHA256 + "\n")
                if extracted.exists():
                    shutil.rmtree(extracted)
                stage.replace(extracted)
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
        versions = {"numpy": numpy.__version__, "pandas": pandas.__version__}
        signature = hashlib.sha256(json.dumps({
            "archive": ARCHIVE_SHA256, "generator": GENERATOR_SHA256, **versions,
        }, sort_keys=True).encode()).hexdigest()[:16]
        generated = directory / ("generated-" + signature)
        if not generated.exists():
            stage = Path(tempfile.mkdtemp(prefix="generate-", dir=directory))
            try:
                for k in (16, 512):
                    # Do not narrow --task or --seed: CoLA mutates its source
                    # list across seeds, so full ordering is part of this recipe.
                    completed = subprocess.run([
                        sys.executable, str(generator), "--mode", "k-shot-1k-test",
                        "--k", str(k), "--data_dir", str(extracted / "original"),
                        "--output_dir", str(stage),
                    ], text=True, capture_output=True)
                    if completed.returncode:
                        raise RuntimeError(completed.stdout + completed.stderr)
                _verify_generated(stage / "k-shot-1k-test")
                (stage / "generation.json").write_text(json.dumps({
                    "archive_sha256": ARCHIVE_SHA256,
                    "generator_sha256": GENERATOR_SHA256,
                    "versions": versions, "verified_source_files": len(REFERENCES),
                    "sst2_source": "original/SST-2 (6920 training rows; no GLUE rename)",
                }, indent=2) + "\n")
                stage.replace(generated)
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
        _verify_generated(generated / "k-shot-1k-test")
    return generated / "k-shot-1k-test"


def source_rows(task, path):
    """Keep every source field, its order, and TSV spelling in provenance."""
    with path.open(encoding="utf-8", newline="") as stream:
        if task in CSV_TASKS:
            for fields in csv.reader(stream):
                yield {"fields": fields, "header": [], "source_line": ""}
        else:
            header = [] if task == "CoLA" else next(stream).rstrip("\r\n").split("\t")
            for line in stream:
                yield {"fields": line.rstrip("\r\n").split("\t"),
                       "header": header, "source_line": line}


def _json_source(task, k, seed, split):
    generated = ensure_generated()
    raw = generated / task / f"{k}-{seed}" / _raw_name(task, split)
    normalized_input = raw.with_name(raw.stem + ".source.jsonl")
    if not normalized_input.exists():
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=raw.parent,
                                         delete=False, suffix=".jsonl") as stream:
            temporary = Path(stream.name)
            for row in source_rows(task, raw):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(normalized_input)
    return PreparationSource(str(normalized_input)), raw


LABELS = {
    "SST-2": {0: "negative", 1: "positive"},
    "sst-5": {0: "very negative", 1: "negative", 2: "neutral", 3: "positive", 4: "very positive"},
    "mr": {0: "negative", 1: "positive"},
    "cr": {0: "negative", 1: "positive"},
    "mpqa": {0: "negative", 1: "positive"},
    "subj": {0: "subjective", 1: "objective"},
    "trec": {0: "Description", 1: "Entity", 2: "Expression", 3: "Human", 4: "Location", 5: "Number"},
    "CoLA": {0: "unacceptable", 1: "acceptable"},
    "MRPC": {0: "Not paraphrase", 1: "Paraphrase"},
    "QQP": {0: "Not paraphrase", 1: "Paraphrase"},
    "SNLI": {"entailment": "Entailment", "neutral": "Neutral", "contradiction": "Contradiction"},
    "MNLI": {"entailment": "Entailment", "neutral": "Neutral", "contradiction": "Contradiction"},
    "RTE": {"entailment": "Entailment", "not_entailment": "Not entailment"},
    "QNLI": {"entailment": "Yes", "not_entailment": "No"},
}
DATA_SOURCES = {"SST-2": "sst2", "sst-5": "sst5", "STS-B": "stsb"}


class TarPreprocessor(TaskPreprocessor):
    """Dataset recipe with canonical defaults plus all ten audited variants."""
    task: str
    k = 512
    seed = 42
    preserve_variants = True
    balance_field = "target_id"

    def __init__(self):
        if self.task == "STS-B":
            self.balance_field = None

    def sources(self):
        splits = ["train", "validation", "test"]
        return {split: _json_source(self.task, self.k, self.seed, split)[0] for split in splits}

    def parse_entry(self, item, *, raw_index):
        fields = item["fields"]
        header = [name.lstrip("\ufeff") for name in item["header"]]
        values = dict(zip(header, fields))
        if self.task in CSV_TASKS:
            label = int(fields[0])
            user = fields[1]
        elif self.task == "SST-2":
            label = int(fields[-1].strip())
            user = fields[0]
        elif self.task == "CoLA":
            label = int(fields[1])
            user = fields[3]
        elif self.task in {"SNLI", "MNLI", "RTE"}:
            label = fields[-1].strip()
            premise = values.get("sentence1", fields[-3] if self.task == "RTE" else fields[7])
            hypothesis = values.get("sentence2", fields[-2] if self.task == "RTE" else fields[8])
            user = f"Premise:\n{premise}\nHypothesis:\n{hypothesis}\nAnswer:\n"
        elif self.task == "QNLI":
            label = fields[-1].strip()
            user = f"Question:\n{fields[1]}\nSentence:\n{fields[2]}\nAnswer:\n"
        elif self.task in {"MRPC", "QQP", "STS-B"}:
            if self.task == "MRPC":
                label, first, second = int(fields[0]), fields[3], fields[4]
            elif self.task == "QQP":
                label, first, second = int(fields[-1]), fields[3], fields[4]
            else:
                label, first, second = float(fields[-1]), fields[7], fields[8]
            user = f"Sentence 1:\n{first}\nSentence 2:\n{second}\nAnswer:\n"
        else:
            raise ValueError(f"Unknown tar task: {self.task}")
        if self.task == "STS-B":
            instruction = "Rate the semantic similarity of the two sentences from 0 to 5. Respond only with the numeric score."
            target = {"target_value": label, "reference_text": fields[-1].strip()}
        else:
            labels = LABELS[self.task]
            if label not in labels:
                raise ValueError(f"Unknown label for {self.task}: {label!r}")
            choices = list(labels.values())
            if self.task in {"SNLI", "MNLI"}:
                instruction = "Classify the relationship as Entailment, Neutral, or Contradiction. Respond only with the label."
            elif self.task == "RTE":
                instruction = "Determine whether the hypothesis follows from the premise. Respond only with Entailment or Not entailment."
            elif self.task == "QNLI":
                instruction = "Determine whether the sentence answers the question. Respond only with Yes or No."
            elif self.task in {"MRPC", "QQP"}:
                instruction = "Determine whether the sentences express the same meaning. Respond only with Not paraphrase or Paraphrase."
            elif self.task == "CoLA":
                instruction = "Judge the grammatical acceptability of the sentence. Respond only with unacceptable or acceptable."
            elif self.task == "subj":
                instruction = "Classify the text as objective or subjective. Respond only with the label."
            elif self.task == "trec":
                instruction = "Classify the question type. Respond only with one of: " + ", ".join(choices) + "."
            else:
                instruction = "Classify the sentiment. Respond only with one of: " + ", ".join(choices) + "."
            target_id = label if isinstance(label, int) else list(labels).index(label)
            target = {"target_id": target_id, "reference_text": labels[label],
                      "accepted_responses": choices}
        return self.make_record(
            prompt=[{"role": "system", "content": instruction}, {"role": "user", "content": user}],
            ground_truth=target,
            extra_info={
                "source_fields": fields, "source_header": item["header"],
                "source_line": item["source_line"], "source_task": self.task,
                "k": self.k, "seed": self.seed,
            },
        )

    def normalize(self, rows, *, split, max_samples=-1):
        records, rejected = super().normalize(rows, split=split, max_samples=max_samples)
        if rejected:
            raise ValueError(f"Exact reproduction cannot reject source rows: {rejected[:5]}")
        return records, rejected

    def _export_one(self, split, output_dir, *, max_samples, overwrite):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unsupported prepared split: {split!r}.")
        source, raw = _json_source(self.task, self.k, self.seed, split)
        manifest = super().export(split, source, output_dir,
                                  max_samples=max_samples, overwrite=overwrite)
        manifest["source"].update({
            "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
            "generator_sha256": GENERATOR_SHA256,
            "raw_file": f"{self.task}/{self.k}-{self.seed}/{raw.name}",
            "raw_sha256": sha256_file(raw), "k": self.k, "seed": self.seed,
            "raw_sha256_matches_reference": True,
        })
        manifest["recipe"] = "original_mezo_k-shot-1k-test"
        manifest["canonical_records_sha256"] = canonical_hash(output_dir / f"{split}.parquet")
        (output_dir / f"{split}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest

    def export(self, split, source, output_dir, *, max_samples=-1, overwrite=False):
        if source.hf_repo:
            raise ValueError("This recipe reproduces the shared tar; HF split overrides are unsupported.")
        output_dir = Path(output_dir)
        if source != _json_source(self.task, self.k, self.seed, split)[0]:
            raise ValueError("Custom raw inputs cannot be declared exact audited tar reproductions.")
        if self.preserve_variants and not overwrite:
            for k, seed in SETTINGS:
                existing = output_dir / "variants" / f"{k}-{seed}" / f"{split}.parquet"
                if existing.exists():
                    raise FileExistsError(f"{existing} already exists; use --overwrite.")
        manifest = self._export_one(split, output_dir, max_samples=max_samples, overwrite=overwrite)
        if self.preserve_variants:
            for k, seed in SETTINGS:
                variant = type(self)()
                variant.k, variant.seed = k, seed
                variant.preserve_variants = False
                variant._export_one(split, output_dir / "variants" / f"{k}-{seed}",
                                    max_samples=max_samples, overwrite=overwrite)
        return manifest


def canonical_hash(path):
    from src.core.data.files import read_records
    digest = hashlib.sha256()
    for row in read_records(path):
        digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def run_recipe(preprocessor_type, *, default_output_dir):
    """Expose K/seed selection without changing the shared preparation CLI."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--k", type=int, choices=(16, 512), default=512)
    parser.add_argument("--seed", type=int, choices=(100, 13, 21, 42, 87), default=42)
    parser.add_argument("--no-variants", action="store_true")
    args, rest = parser.parse_known_args()
    class SelectedPreprocessor(preprocessor_type):
        k, seed = args.k, args.seed
        preserve_variants = not args.no_variants
    return run_preprocessor(SelectedPreprocessor, default_output_dir=default_output_dir, argv=rest)
