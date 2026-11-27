"""Generate/check collection JSON Schema without GPU or evaluation work."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trajectory_density.run.configuration import ROOT, schema_text

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = ROOT / "configurations/schemas/collection.schema.json"
    expected = schema_text()
    if args.check:
        if not path.exists() or path.read_text() != expected:
            raise SystemExit("Collection schema is stale; run the exporter.")
    else:
        path.write_text(expected)
