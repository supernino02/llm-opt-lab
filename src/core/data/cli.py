"""Inspect prepared task records without acquiring or normalizing source data."""
import argparse
import json
from src.core.data.dataset import TaskDataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--files', nargs='+', required=True)
    parser.add_argument('--data-source', help='Require this data_source in every record.')
    parser.add_argument('--max-samples', type=int, default=3)
    args = parser.parse_args(argv)
    dataset = TaskDataset(args.files, data_source=args.data_source, max_samples=args.max_samples)
    for record in dataset:
        print(json.dumps(record, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
