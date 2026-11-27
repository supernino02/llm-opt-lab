"""Verify original split hashes, canonical records and optional repeat exports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.prepare_datasets import load_preprocessor
from data.SUPER_GLUE import _shared
from src.core.data.files import read_records
from src.core.data.preparation import sha256_file
from src.core.data.records import validate_record


def hash_records(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update(json.dumps(record, sort_keys=True, ensure_ascii=False,
                                 separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--reference-root", type=Path,
                        help="Optional original MeZO data/k-shot-1k-test directory.")
    parser.add_argument("--repeat-export", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    # A successful audit must use the already cached tar, never another download.
    def no_download(*unused, **keywords):
        raise RuntimeError("Verification unexpectedly attempted a download.")
    _shared.urlopen = no_download
    archive = _shared.cache_dir() / "datasets.tar"
    archive_stat = archive.stat()
    generated = _shared.ensure_generated()
    for key, expected in _shared.REFERENCES.items():
        task, setting, split = key.split("/")
        suffix = ".csv" if task in _shared.CSV_TASKS else ".tsv"
        raw = generated / task / setting / (split + suffix)
        assert sha256_file(raw) == expected, key
        if args.reference_root:
            original = args.reference_root / task / setting / raw.name
            assert sha256_file(original) == expected, str(original)

    results = []
    tasks = sorted({key.split("/")[0] for key in _shared.REFERENCES})
    for task in tasks:
        preprocessor_type = load_preprocessor("SUPER_GLUE/" + task)
        preprocessor = preprocessor_type()
        required = list(preprocessor.sources())
        for setting in [""] + [f"{k}-{seed}" for k, seed in _shared.SETTINGS]:
            directory = args.output_root / task
            if setting:
                directory = directory / "variants" / setting
            for split in required:
                assert (directory / f"{split}.parquet").is_file(), str(directory)
                assert (directory / f"{split}.manifest.json").is_file(), str(directory)

    with tempfile.TemporaryDirectory(prefix="mezo-canonical-replay-") as temporary:
        for file in sorted(args.output_root.rglob("*.parquet")):
            manifest = json.loads(file.with_suffix(".manifest.json").read_text())
            source = manifest["source"]
            task, setting, raw_name = source["raw_file"].split("/")
            raw_key = f"{task}/{setting}/{Path(raw_name).stem}"
            expected_sha = _shared.REFERENCES[raw_key]
            assert source["raw_sha256"] == expected_sha, str(file)
            assert sha256_file(file) == manifest["sha256"], str(file)
            assert manifest["schema"] == "canonical_chat_v1", str(file)
            assert manifest["rejected_count"] == 0, str(file)

            original = (args.reference_root or generated) / task / setting / raw_name
            raw_rows = list(_shared.source_rows(task, original))
            records = list(read_records(file))
            assert len(records) == len(raw_rows) == manifest["records"], str(file)
            source_indices = [record["extra_info"]["index"] for record in records]
            assert sorted(source_indices) == list(range(len(raw_rows))), str(file)
            for record in records:
                index = record["extra_info"]["index"]
                raw_row = raw_rows[index]
                validate_record(record)
                assert set(record) == {"data_source", "prompt", "reward_model", "extra_info"}
                assert record["reward_model"]["style"] == "rule"
                assert record["extra_info"]["index"] == index
                assert record["extra_info"]["split"] == manifest["split"]
                assert record["extra_info"]["sample_id"]
                for field in ("fields", "header", "source_line"):
                    stored = {"fields": "source_fields", "header": "source_header",
                              "source_line": "source_line"}[field]
                    assert record["extra_info"][stored] == raw_row[field], (str(file), index, field)

            preprocessor = load_preprocessor("SUPER_GLUE/" + task)()
            preprocessor.k, preprocessor.seed = source["k"], source["seed"]
            preprocessor.preserve_variants = False
            golden, rejected = preprocessor.normalize(raw_rows, split=manifest["split"])
            actual_hash = hash_records(records)
            assert not rejected
            assert actual_hash == hash_records(golden) == manifest["canonical_records_sha256"], str(file)
            repeat_sha = None
            if args.repeat_export:
                repeat_dir = Path(temporary) / file.parent.relative_to(args.output_root)
                repeated = preprocessor._export_one(
                    manifest["split"], repeat_dir, max_samples=-1, overwrite=False)
                repeat_sha = repeated["sha256"]
                assert repeat_sha == manifest["sha256"], str(file)
                assert repeated["canonical_records_sha256"] == actual_hash
            results.append({
                "file": str(file.relative_to(args.output_root)), "records": len(records),
                "raw_source_sha256": expected_sha, "parquet_sha256": manifest["sha256"],
                "canonical_records_sha256": actual_hash,
                "repeat_export_sha256": repeat_sha,
            })
            if len(results) % 50 == 0:
                print(f"Verified {len(results)} canonical files.", flush=True)

    expected_files = len(tasks) * 3 * (1 + len(_shared.SETTINGS))
    assert len(results) == expected_files, f"Expected {expected_files} complete canonical files, found {len(results)}."
    assert archive.stat().st_mtime_ns == archive_stat.st_mtime_ns
    assert archive.stat().st_size == archive_stat.st_size
    report = {
        "status": "passed", "raw_source_files_verified": len(_shared.REFERENCES),
        "canonical_files_verified": len(results),
        "rows_verified": sum(result["records"] for result in results),
        "original_reference_root": str(args.reference_root) if args.reference_root else None,
        "archive_sha256": _shared.ARCHIVE_SHA256,
        "generator_sha256": _shared.GENERATOR_SHA256,
        "top_level_setting": {"k": 512, "seed": 42},
        "cached_archive_reused_without_download": True,
        "repeat_exports_identical": args.repeat_export,
        "files": results,
    }
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
