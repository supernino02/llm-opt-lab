"""Reproduce the audited MeZO QNLI tar splits as canonical Parquet."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.SUPER_GLUE._shared import TarPreprocessor, run_recipe


class Preprocessor(TarPreprocessor):
    task = 'QNLI'
    data_source = 'qnli'


if __name__ == "__main__":
    run_recipe(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
