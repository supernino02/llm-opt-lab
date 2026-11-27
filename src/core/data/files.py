"""Local record-file I/O shared by preparation and runtime consumption."""
import json
from pathlib import Path


def read_records(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'Dataset file not found: {path}. Run its preprocess.py first.')
    if path.suffix == '.jsonl':
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == '.json':
        with path.open(encoding='utf-8') as stream:
            rows = json.load(stream)
        if not isinstance(rows, list):
            raise ValueError(f'{path} must contain a JSON array of records.')
        yield from rows
    elif path.suffix == '.parquet':
        import pyarrow.parquet as pq
        # Use Python's buffered file interface rather than Arrow's native file
        # reads: the latter failed with EFAULT on large BeeGFS column chunks.
        # A small decoded batch also avoids materializing 65K rows for a limit
        # of only a handful of records.
        with path.open('rb') as source:
            with pq.ParquetFile(source) as parquet:
                for batch in parquet.iter_batches(batch_size=4096, use_threads=False):
                    yield from batch.to_pylist()
    else:
        raise ValueError(f'Unsupported dataset file: {path}')


def file_list(value):
    if isinstance(value, (str, Path)):
        value = [value]
    if value is None:
        raise ValueError('Explicit dataset files are required; runtime loading never downloads data.')
    files = tuple(Path(path).expanduser() for path in value)
    if not files:
        raise ValueError('At least one dataset file is required.')
    return files
