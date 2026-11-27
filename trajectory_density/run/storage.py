"""Minimal, atomic collection persistence using the shared RunStore."""
from contextlib import contextmanager
from pathlib import Path
import fcntl

from src.core.run.store import RunStore
from src.core.run.telemetry.sinks import LocalBinSink


@contextmanager
def output_lock(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    # Lock the directory itself: no permanent lock-file artifact or unlink race.
    with _directory_handle(path) as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another process is collecting into this directory") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def _directory_handle(path):
    import os
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield fd
    finally:
        os.close(fd)


class CollectionStore:
    def __init__(self, path, config, source):
        self.path = Path(path)
        self.store = RunStore(self.path, num_iterations=source.selected[-1])
        self.payload = config.model_dump(mode="json")
        self.source_replay = source.replay_settings()
        self.manifest = None

    def initialize(self):
        if (self.path / "manifest.json").exists():
            raise FileExistsError("collection already exists; choose a fresh output directory")
        unrelated = [p.name for p in self.path.iterdir() if p.name != "config.yaml" and not (p.name.startswith(".") and p.name.endswith(".tmp"))]
        if unrelated:
            raise ValueError(f"output directory is not a fresh collection: {unrelated}")
        self.store.write_yaml("config.yaml", self.payload)
        self.manifest = {"status": "running", "anchors": {}, "source_replay": self.source_replay}
        self.flush()

    def flush(self):
        self.store.write_json("manifest.json", self.manifest)

    def anchor_path(self, iteration):
        return Path("anchors") / f"anchor_{iteration:06d}"

    def save_evaluation(self, relative, metrics, *, verbose=False, source=None):
        if source is not None:
            self.store.write_json(relative / "source.json", source)
        if verbose:
            value = LocalBinSink._perturbation_verbose(metrics) if source is not None else dict(metrics)
            self.store.write_json(relative / "verbose.json", value)
        # Publish the commit record last. Preserve all shared recap metrics.
        self.store.write_json(relative / "recap.json", LocalBinSink._recap(metrics))
