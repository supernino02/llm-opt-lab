"""Run dataset-owned preparation recipes; no training/runtime dataset fallback."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_preprocessor(task):
    relative = Path(task)
    data_root = (ROOT / 'data').resolve()
    if relative.is_absolute() or not relative.parts or any(part in ('.', '..') for part in relative.parts):
        raise ValueError(f'Unknown preprocessing recipe {task!r}.')
    path = data_root / relative / 'preprocess.py'
    if not path.is_file() or not path.resolve().is_relative_to(data_root):
        raise ValueError(f'Unknown preprocessing recipe {task!r}.')
    name = 'task_preprocess_' + hashlib.sha256(relative.as_posix().encode()).hexdigest()[:20]
    if name in sys.modules:
        return sys.modules[name].Preprocessor
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module.Preprocessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', action='append', help='Repeat to select tasks; omitted means all recipes.')
    parser.add_argument('--max-samples', type=int, default=-1)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    tasks = args.task or sorted(path.parent.relative_to(ROOT / 'data').as_posix()
                               for path in (ROOT / 'data').rglob('preprocess.py'))
    results = {}
    from src.core.data.preparation import run_preprocessor
    for task in tasks:
        print(f'[{task}] Preparing datasets in {args.output_root/task}', file=sys.stderr, flush=True)
        try:
            argv = ['--max-samples', str(args.max_samples)]
            if args.overwrite:
                argv.append('--overwrite')
            results[task] = run_preprocessor(load_preprocessor(task),
                                            default_output_dir=args.output_root/task, argv=argv)
            print(f'[{task}] Completed {len(results[task])} split(s).', file=sys.stderr, flush=True)
        except Exception as exc:
            results[task] = {'error': f'{type(exc).__name__}: {exc}'}
            print(f'{task}: {results[task]["error"]}', file=sys.stderr, flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2)+'\n')
        print(f'Preparation report written: {args.report}', file=sys.stderr, flush=True)
    failures = sum('error' in value for value in results.values())
    print(f'Preparation finished: {len(results) - failures} task(s) completed, '
          f'{failures} failed.', file=sys.stderr, flush=True)
    return int(any('error' in value for value in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
