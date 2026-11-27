"""Minimal native reader for prepared, tokenizer-independent task records."""
from __future__ import annotations

import copy
from torch.utils.data import Dataset
from src.core.data.files import file_list, read_records
from src.core.data.records import validate_record, validate_sample_limit


class TaskDataset(Dataset):
    """Consume explicit files. Acquisition and task parsing happen in preprocess.py."""

    def __init__(self, data_files, *, data_source=None, max_samples=-1, split='train'):
        self.data_files = file_list(data_files)
        self.max_samples = validate_sample_limit(max_samples)
        self.split = split
        self.records = []
        for path in self.data_files:
            rows = read_records(path)
            try:
                for row in rows:
                    validate_record(row)
                    if data_source is not None and row['data_source'] != data_source:
                        raise ValueError(f'{path}: expected data_source={data_source!r}, '
                                         f'found {row["data_source"]!r}.')
                    extra = row.get('extra_info', {})
                    if 'index' not in extra or not extra.get('sample_id'):
                        raise ValueError(f'{path}: prepared records need index and sample_id metadata.')
                    self.records.append(row)
                    if self.max_samples != -1 and len(self.records) >= self.max_samples:
                        break
            finally:
                rows.close()
            if self.max_samples != -1 and len(self.records) >= self.max_samples:
                break
        if not self.records:
            raise ValueError('Prepared dataset contains no records.')
        self.dataset_name = data_source or self.records[0]['data_source']

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return copy.deepcopy(self.records[index])
