"""Offline task preparation: source acquisition, normalization and Parquet export.

Runtime datasets never import this module. Each data/<task>/preprocess.py defines
its sources and normalization; this module supplies common I/O and CLI behavior.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import random
from collections import defaultdict
from itertools import zip_longest
import sys
import tempfile
from abc import ABC, abstractmethod

from src.core.data.files import read_records
from src.core.data.records import make_record, validate_record, validate_sample_limit

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PreparationSource:
    file_name: str
    hf_repo: str | None = None
    hf_split: str | None = None
    hf_subset: str | None = None
    revision: str | None = None


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class TaskPreprocessor(ABC):
    data_source: str
    train_source: PreparationSource | None = None
    validation_source: PreparationSource | None = None
    test_source: PreparationSource | None = None
    system_prompt = ''
    balance_field = None
    ordering_seed = 42

    def sources(self):
        return {split: source for split in ('train', 'validation', 'test')
                if (source := getattr(self, f'{split}_source')) is not None}

    def make_record(self, prompt, ground_truth, extra_info=None):
        return make_record(self.data_source, prompt, ground_truth, extra_info)

    def _default_format_prompt(self, user_content):
        messages = []
        if self.system_prompt:
            messages.append({'role': 'system', 'content': self.system_prompt})
        messages.append({'role': 'user', 'content': user_content})
        return messages

    @abstractmethod
    def parse_entry(self, item, *, raw_index):
        """Convert a raw source row to semantic messages and its reference target."""

    def ordering_label(self, record):
        target = record['reward_model']['ground_truth']
        if self.balance_field == 'choice_index':
            return target['accepted_responses'].index(target['reference_text'])
        if self.balance_field == 'number_count':
            return len(target['numbers'])
        return target[self.balance_field] if self.balance_field is not None else None

    def order_records(self, records, *, split):
        """Shuffle reproducibly, then cycle categorical labels without resampling."""
        seed_text = f'{self.data_source}:{split}:{self.ordering_seed}'
        seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'big')
        rng = random.Random(seed)
        if self.balance_field is None:
            ordered = list(records)
            rng.shuffle(ordered)
            return ordered
        groups = defaultdict(list)
        for record in records:
            groups[self.ordering_label(record)].append(record)
        buckets = [groups[label] for label in sorted(groups, key=lambda label: json.dumps(label))]
        for bucket in buckets:
            rng.shuffle(bucket)
        return [record for cycle in zip_longest(*buckets) for record in cycle if record is not None]

    def ordering_metadata(self):
        return {'method': 'label_round_robin' if self.balance_field else 'shuffle',
                'balance_field': self.balance_field, 'seed': self.ordering_seed,
                'seed_scope': 'data_source:split:seed', 'cap_applied_after_ordering': True}

    def normalize(self, rows, *, split, max_samples=-1):
        validate_sample_limit(max_samples)
        records, rejected = [], []
        for raw_index, item in enumerate(rows):
            try:
                record = self.parse_entry(item, raw_index=raw_index)
                validate_record(record)
            except (ValueError, KeyError, TypeError) as exc:
                rejected.append({'index': raw_index, 'reason': str(exc)})
                continue
            if record['data_source'] != self.data_source:
                raise ValueError('Preprocessor returned an inconsistent data_source.')
            extra = dict(record.get('extra_info', {}))
            extra.setdefault('index', raw_index)
            extra['split'] = split
            content = json.dumps({'prompt': record['prompt'],
                                  'ground_truth': record['reward_model']['ground_truth']},
                                 sort_keys=True, ensure_ascii=False)
            digest = hashlib.sha256(content.encode()).hexdigest()[:20]
            extra.setdefault('sample_id', f'{self.data_source}:{split}:{digest}:{raw_index:08d}')
            record['extra_info'] = extra
            records.append(record)
        if not records:
            raise ValueError(f'{self.data_source}/{split}: no valid records; first errors: {rejected[:5]}')
        records = self.order_records(records, split=split)
        if max_samples != -1:
            records = records[:max_samples]
        return records, rejected

    def export(self, split, source, output_dir, *, max_samples=-1, overwrite=False):
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', split):
            raise ValueError('Split names must be simple file stems.')
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / f'{split}.parquet'
        if destination.exists() and not overwrite:
            raise FileExistsError(f'{destination} already exists; use --overwrite to regenerate it.')
        provenance = asdict(source)
        if source.hf_repo:
            from datasets import load_dataset
            if not source.hf_split:
                raise ValueError('Hugging Face sources require an explicit split.')
            rows = load_dataset(source.hf_repo, source.hf_subset,
                                split=source.hf_split, revision=source.revision)
            provenance['fingerprint'] = getattr(rows, '_fingerprint', None)
        else:
            raw_file = Path(source.file_name).expanduser()
            if not raw_file.is_absolute():
                raise ValueError('Local raw sources require an explicit absolute path; use --input SPLIT=FILE.')
            provenance['file_name'] = str(raw_file.resolve())
            provenance['sha256'] = sha256_file(raw_file)
            rows = read_records(raw_file)
        try:
            records, rejected = self.normalize(rows, split=split, max_samples=max_samples)
        finally:
            close = getattr(rows, 'close', None)
            if close is not None:
                close()
        table = pa.Table.from_pylist(records)
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix='.parquet', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            pq.write_table(table, temporary, compression='zstd')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        manifest = {
            'data_source': self.data_source, 'split': split, 'source': provenance,
            'records': len(records), 'rejected_count': len(rejected),
            'rejected_examples': rejected[:20], 'max_samples': max_samples,
            'sha256': sha256_file(destination),
            'schema': 'canonical_chat_v1',
            'ordering': self.ordering_metadata(),
        }
        (output_dir / f'{split}.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        return manifest


class PreparedFilesPreprocessor(TaskPreprocessor):
    """Check existing canonical files without reading raw inputs or changing files."""

    train_source = PreparationSource("train.parquet")
    validation_source = PreparationSource("validation.parquet")

    def parse_entry(self, item, *, raw_index):
        raise RuntimeError("This dataset is supplied as prepared Parquet files only.")

    def check_prepared(self, output_dir, splits=None):
        import pyarrow.parquet as pq
        manifests = {}
        for split in splits or self.sources():
            if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', split):
                raise ValueError("Split names must be simple file stems.")
            parquet, manifest_path = _split_files(output_dir, split)
            for path in (parquet, manifest_path):
                if not path.is_file():
                    raise FileNotFoundError(f"{path} must already exist; this recipe does not create files.")
            manifest = json.loads(manifest_path.read_text())
            if manifest.get('schema') != 'canonical_chat_v1' or manifest.get('data_source') != self.data_source or manifest.get('split') != split:
                raise ValueError(f"{manifest_path}: incompatible dataset manifest.")
            if sha256_file(parquet) != manifest.get('sha256'):
                raise ValueError(f"{parquet}: SHA256 does not match its manifest.")
            rows = pq.read_table(parquet).to_pylist()
            if len(rows) != manifest.get('records'):
                raise ValueError(f"{parquet}: record count does not match its manifest.")
            for record in rows:
                validate_record(record)
                if record['data_source'] != self.data_source:
                    raise ValueError(f"{parquet}: inconsistent data_source.")
            _log_preparation(self.data_source, f"VERIFIED {parquet}; existing files retained.")
            manifests[split] = manifest
        return manifests


def _assignments(values, label):
    result = {}
    for value in values:
        name, separator, item = value.partition('=')
        if not separator or not name or not item or name in result:
            raise ValueError(f'{label} expects unique SPLIT=VALUE entries.')
        result[name] = item
    return result


def _log_preparation(task, message):
    print(f'[{task}] {message}', file=sys.stderr, flush=True)


def _split_files(output_dir, split):
    return (output_dir / f'{split}.parquet', output_dir / f'{split}.manifest.json')


def run_preprocessor(preprocessor_type, *, default_output_dir, argv=None):
    parser = argparse.ArgumentParser(description='Prepare canonical task Parquet files once, before training.')
    parser.add_argument('--output-dir', type=Path, default=default_output_dir)
    parser.add_argument('--split', action='append', help='Output split to prepare; repeat for several.')
    parser.add_argument('--input', action='append', default=[], metavar='SPLIT=FILE',
                        help='Use a local raw file instead of the declared source, including custom splits.')
    parser.add_argument('--hf-split', action='append', default=[], metavar='OUTPUT=HF_SPLIT',
                        help='Map an output name to a Hugging Face split.')
    parser.add_argument('--hf-repo')
    parser.add_argument('--hf-subset')
    parser.add_argument('--revision')
    parser.add_argument('--max-samples', type=int, default=-1)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    validate_sample_limit(args.max_samples)
    preprocessor = preprocessor_type()
    if isinstance(preprocessor, PreparedFilesPreprocessor):
        if args.input or args.hf_split or args.hf_repo or args.hf_subset or args.revision:
            raise ValueError("Prepared-only recipes do not acquire or normalize source data.")
        # --overwrite and --max-samples never rewrite or truncate these files.
        return preprocessor.check_prepared(args.output_dir, args.split)
    sources = preprocessor.sources()
    local_inputs = _assignments(args.input, '--input')
    hf_splits = _assignments(args.hf_split, '--hf-split')
    if local_inputs.keys() & hf_splits.keys():
        raise ValueError('Choose either --input or --hf-split for each output split.')
    for split, file in local_inputs.items():
        sources[split] = PreparationSource(str(Path(file).expanduser().resolve()))
    for split, hf_split in hf_splits.items():
        base = sources.get(split) or preprocessor.train_source
        if base is None:
            base = PreparationSource(f'{split}.jsonl')
        repo = args.hf_repo or base.hf_repo
        if not repo:
            raise ValueError('--hf-split requires a declared HF repository or --hf-repo.')
        sources[split] = replace(base, hf_repo=repo, hf_split=hf_split)
    selected = args.split or list(sources)
    for split in ('train', 'validation', 'test'):
        if split not in sources and split not in selected:
            _log_preparation(preprocessor.data_source,
                             f'NOT REQUESTED {split}: no source declared by this recipe.')
    for split in selected:
        for path in _split_files(args.output_dir, split):
            if path.exists():
                reason = ('will overwrite if preparation succeeds' if args.overwrite else
                          'use --overwrite to regenerate' if path.suffix == '.parquet' else
                          'manifest will be replaced only if Parquet export succeeds')
                _log_preparation(preprocessor.data_source, f'ALREADY PRESENT {path}: {reason}.')
            else:
                _log_preparation(preprocessor.data_source, f'MISSING {path}: planned output.')
    manifests = {}
    for index, split in enumerate(selected):
        if split not in sources:
            raise ValueError(f'No source for {split!r}; declare --input or --hf-split.')
        source = sources[split]
        if args.hf_repo and split not in local_inputs:
            source = replace(source, hf_repo=args.hf_repo, hf_split=source.hf_split or split)
        if source.hf_repo:
            source = replace(source, hf_subset=args.hf_subset or source.hf_subset,
                             revision=args.revision or source.revision)
        paths = _split_files(args.output_dir, split)
        existed = {path: path.exists() for path in paths}
        _log_preparation(preprocessor.data_source,
                         f'PREPARING {split}: source={source.hf_repo or source.file_name}'
                         f'{f" (HF split={source.hf_split})" if source.hf_repo else ""}.')
        try:
            manifests[split] = preprocessor.export(split, source, args.output_dir,
                                                   max_samples=args.max_samples, overwrite=args.overwrite)
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
            for path in paths:
                if not path.exists():
                    status = 'NOT CREATED'
                elif not existed[path]:
                    status = 'CREATED BEFORE FAILURE'
                else:
                    status = 'PRESENT AFTER FAILURE'
                _log_preparation(preprocessor.data_source, f'{status} {path}: {reason}.')
            for pending in selected[index + 1:]:
                for path in _split_files(args.output_dir, pending):
                    status = 'ALREADY PRESENT' if path.exists() else 'NOT CREATED'
                    _log_preparation(preprocessor.data_source,
                                     f'{status} {path}: not attempted because {split} failed.')
            raise
        for path in paths:
            status = 'OVERWRITTEN' if existed[path] else 'CREATED'
            _log_preparation(preprocessor.data_source, f'{status} {path}.')
        _log_preparation(preprocessor.data_source,
                         f'{split}: {manifests[split]["records"]} records, '
                         f'{manifests[split]["rejected_count"]} rejected.')
        print(json.dumps(manifests[split]), flush=True)
    return manifests
