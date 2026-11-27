"""Verify existing conciseness Parquet and manifest files; never generate data."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparedFilesPreprocessor, run_preprocessor


class Preprocessor(PreparedFilesPreprocessor):
    data_source = "conciseness"


if __name__ == "__main__":
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
