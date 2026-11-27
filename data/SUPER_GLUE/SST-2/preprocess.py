"""Reproduce the audited MeZO SST-2 tar splits as canonical Parquet."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.SUPER_GLUE._shared import TarPreprocessor, run_recipe


class Preprocessor(TarPreprocessor):
    task = 'SST-2'
    data_source = 'sst2'


if __name__ == "__main__":
    run_recipe(Preprocessor, default_output_dir=Path(__file__).resolve().parent)
