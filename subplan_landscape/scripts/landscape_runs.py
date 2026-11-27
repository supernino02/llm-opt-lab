#!/usr/bin/env python3
"""Index, summarize and plot subplan_landscape runs.

This module is both a library (used by ``landscape_dashboard.py`` and
``plot_landscape.py``) and a CLI. It reads only ``config.yaml``,
``metadata.json``, ``grid.npz`` and Slurm status files. ``points.json`` (which
reaches several GB for large ``task.max_samples``) is never loaded.

Examples (from the repository root)::

    python subplan_landscape/scripts/landscape_runs.py list
    python subplan_landscape/scripts/landscape_runs.py list --filter trec --format csv
    python subplan_landscape/scripts/landscape_runs.py show 12345
    python subplan_landscape/scripts/landscape_runs.py show my-landscape --sort max
    python subplan_landscape/scripts/landscape_runs.py plot --missing
    python subplan_landscape/scripts/landscape_runs.py plot my-landscape --metric log_prob --per-basis

A RUN argument may be a path, a Slurm job id, or a substring of a run name.
Per-basis summaries are cached in ``~/.cache/subplan_landscape`` (override
with ``SUBPLAN_LANDSCAPE_CACHE``), keyed on each grid's mtime and size.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import getpass
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SUBPLAN_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOTS = (Path(os.environ.get("REALLMS_SLURM_ROOT", SUBPLAN_ROOT.parent / "artifacts" / "slurm")) / "landscape",)
ARTIFACT_SUBDIR = Path("artifacts") / "subplan_landscape"
AXIS_KEYS = ("axis", "x", "y")
CACHE_VERSION = 2


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #


@dataclass
class Basis:
    """One completed ``basis_<i>`` directory."""

    index: int
    path: Path
    seeds: list[int]
    dimension: int
    points_per_side: int
    geometry: str
    completed_points: int
    metrics: list[str]
    stats: dict[str, dict[str, Any]]
    rollouts_per_point: int | None = None
    pngs: list[str] = field(default_factory=list)

    @property
    def failure_fraction(self) -> float | None:
        """Mean fraction of failed rollouts per evaluated point."""
        mean_failures = self.stats.get("evaluation_failure_count", {}).get("mean")
        if mean_failures is None or not self.rollouts_per_point:
            return None
        return mean_failures / self.rollouts_per_point

    @property
    def grid_path(self) -> Path:
        return self.path / "grid.npz"

    def load_grid(self) -> dict[str, np.ndarray]:
        with np.load(self.grid_path, allow_pickle=False) as grid:
            return {key: grid[key] for key in grid.files}

    def label(self) -> str:
        seeds = ",".join(str(s) for s in self.seeds)
        return f"basis_{self.index} [{seeds}]"


@dataclass
class Run:
    """A run directory (Slurm copy-back or local output)."""

    name: str
    path: Path
    artifacts_dir: Path | None
    config: dict[str, Any]
    job_id: str | None
    job_status: dict[str, str]
    queue_state: str | None = None
    bases: list[Basis] = field(default_factory=list)

    # -- config accessors ------------------------------------------------- #
    def cfg(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.config
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def expected_bases(self) -> int | None:
        seeds = self.cfg("landscape.basis_seeds")
        return len(seeds) if isinstance(seeds, list) else None

    @property
    def scorers(self) -> str:
        scorers = self.cfg("evaluation.scorers") or []
        return "+".join(str(s.get("name", "?")) for s in scorers if isinstance(s, dict))

    @property
    def dimensions(self) -> list[int]:
        if self.bases:
            return sorted({b.dimension for b in self.bases})
        seeds = self.cfg("landscape.basis_seeds") or []
        return sorted({len(parse_seed_entry(s)) for s in seeds})

    @property
    def metrics(self) -> list[str]:
        names: set[str] = set()
        for basis in self.bases:
            names.update(basis.metrics)
        return sort_metrics(names)

    @property
    def status(self) -> str:
        if self.queue_state:
            return self.queue_state.lower()
        exit_code = self.job_status.get("exit_code")
        if exit_code not in (None, "0"):
            return f"failed({exit_code})"
        n, expected = len(self.bases), self.expected_bases
        if n == 0:
            return "no-output"
        if expected is not None and n < expected:
            return "incomplete"
        return "done"

    def overview_paths(self) -> list[Path]:
        if self.artifacts_dir is None or not self.artifacts_dir.is_dir():
            return []
        return sorted(self.artifacts_dir.glob("overview*.png"))

    def stat(self, metric: str, key: str) -> list[float]:
        values = []
        for basis in self.bases:
            value = basis.stats.get(metric, {}).get(key)
            if value is not None:
                values.append(value)
        return values

    def summary(self, metric: str = "reward") -> dict[str, Any]:
        """Flat, JSON-serializable row describing the run."""
        centers = self.stat(metric, "center")
        mins = self.stat(metric, "min")
        maxs = self.stat(metric, "max")
        center = float(np.median(centers)) if centers else None
        best = max(maxs) if maxs else None
        fails = [f for f in (b.failure_fraction for b in self.bases) if f is not None]
        return {
            "run": self.name,
            "job": self.job_id,
            "status": self.status,
            "task": self.cfg("task.name"),
            "split": self.cfg("task.split"),
            "n": self.cfg("task.max_samples"),
            "scorers": self.scorers,
            "length": self.cfg("landscape.total_length"),
            "geometry": self.cfg("landscape.geometry"),
            "pps": self.cfg("landscape.points_per_side"),
            "dtype": self.cfg("tensors.model_dtype"),
            "model": self.cfg("model.id"),
            "dims": "/".join(str(d) for d in self.dimensions),
            "bases": len(self.bases),
            "expected_bases": self.expected_bases,
            "points": sum(b.completed_points for b in self.bases),
            "metric": metric,
            "center": center,
            "min": min(mins) if mins else None,
            "max": best,
            "gain": (best - center) if best is not None and center is not None else None,
            # every basis evaluates the same unperturbed model at its center:
            # a non-zero spread means the center drifted between bases
            "spread": (max(centers) - min(centers)) if len(centers) > 1 else None,
            "fail%": (100.0 * float(np.mean(fails))) if fails else None,
            "pngs": sum(1 for b in self.bases if "landscape.png" in b.pngs),
            "overview": bool(self.overview_paths()),
            "partition": self.job_status.get("partition"),
            "compute_min": self.job_status.get("compute_time_minutes"),
            "finished_at": self.job_status.get("finished_at"),
            "path": str(self.path),
        }


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def parse_seed_entry(entry: Any) -> list[int]:
    """``'123 456'`` / ``[123, 456]`` / ``11`` -> list of ints."""
    if isinstance(entry, (list, tuple)):
        return [int(x) for x in entry]
    if isinstance(entry, int):
        return [entry]
    return [int(tok) for tok in re.split(r"[\s,]+", str(entry).strip()) if tok]


def sort_metrics(names: Iterable[str]) -> list[str]:
    order = {"reward": 0, "duration_s": 2, "evaluation_failure_count": 3, "evaluation_error_count": 4}
    return sorted(set(names), key=lambda n: (order.get(n, 1), n))


def resolve_metric(name: str, available: Sequence[str]) -> str:
    """Accept short names: ``log_prob`` -> ``component_reward__log_prob``."""
    if name in available:
        return name
    for candidate in (
        f"component_reward__{name}",
        f"evaluation_{name}_count",
        f"evaluation_{name}",
    ):
        if candidate in available:
            return candidate
    raise KeyError(f"metric {name!r} not found; available: {', '.join(available) or '(none)'}")


def short_metric(name: str) -> str:
    return name.removeprefix("component_reward__")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _read_key_values(path: Path) -> dict[str, str]:
    text = _read_text(path)
    if not text:
        return {}
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    text = _read_text(path)
    if not text:
        return {}
    import yaml

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def _basis_number(path: Path) -> int:
    match = re.search(r"(\d+)$", path.name)
    return int(match.group(1)) if match else -1


# --------------------------------------------------------------------------- #
# Basis summaries (+ cache)
# --------------------------------------------------------------------------- #


def center_index(dimension: int, points_per_side: int) -> tuple[int, ...]:
    return (points_per_side // 2,) * dimension


def grid_axis(grid: dict[str, np.ndarray]) -> np.ndarray:
    for key in ("axis", "x"):
        if key in grid:
            return np.asarray(grid[key], dtype=np.float64)
    reward = grid["reward"]
    return np.arange(reward.shape[0], dtype=np.float64) - reward.shape[0] // 2


def compute_stats(grid: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """min/max/mean/center/argmax per metric over evaluated points.

    The evaluated mask comes from ``reward`` (NaN outside a hypersphere);
    integer arrays are zero-filled there, so they must share that mask.
    """
    reward = np.asarray(grid["reward"], dtype=np.float64)
    valid = np.isfinite(reward)
    axis = grid_axis(grid)
    center = center_index(reward.ndim, reward.shape[0])
    stats: dict[str, dict[str, Any]] = {}
    for key, raw in grid.items():
        if key in AXIS_KEYS:
            continue
        values = np.asarray(raw, dtype=np.float64)
        if values.shape != reward.shape:
            continue
        mask = valid & np.isfinite(values)
        if not mask.any():
            stats[key] = {"center": None, "min": None, "max": None, "mean": None, "argmax": None, "valid": 0}
            continue
        selected = np.where(mask, values, -np.inf)
        flat_arg = int(np.argmax(selected))
        arg_idx = np.unravel_index(flat_arg, values.shape)
        center_value = values[center] if mask[center] else None
        stats[key] = {
            "center": None if center_value is None else float(center_value),
            "min": float(values[mask].min()),
            "max": float(values[mask].max()),
            "mean": float(values[mask].mean()),
            "argmax": [float(axis[i]) for i in arg_idx],
            "valid": int(mask.sum()),
        }
    return stats


def peek_rollouts_per_point(points_path: Path, nbytes: int = 16384) -> int | None:
    """Read ``evaluation_rollout_count`` from the first point without parsing the file."""
    try:
        with open(points_path, "rb") as handle:
            head = handle.read(nbytes).decode("utf-8", errors="ignore")
    except OSError:
        return None
    match = re.search(r'"evaluation_rollout_count":\s*(\d+)', head)
    return int(match.group(1)) if match else None


def summarize_basis(basis_dir: Path) -> Basis:
    """Build a :class:`Basis` directly from disk (no cache)."""
    grid_path = basis_dir / "grid.npz"
    with np.load(grid_path, allow_pickle=False) as npz:
        grid = {key: npz[key] for key in npz.files}
    meta_text = _read_text(basis_dir / "metadata.json")
    meta: dict[str, Any] = json.loads(meta_text) if meta_text else {}
    reward = grid["reward"]
    stats = compute_stats(grid)
    return Basis(
        index=int(meta.get("basis_index", _basis_number(basis_dir))),
        path=basis_dir,
        seeds=[int(s) for s in meta.get("basis_seeds", [])],
        dimension=int(meta.get("dimension", reward.ndim)),
        points_per_side=int(meta.get("points_per_side", reward.shape[0])),
        geometry=str(meta.get("geometry", "unknown")),
        completed_points=int(meta.get("completed_points", stats["reward"]["valid"])),
        metrics=sort_metrics(k for k in grid if k not in AXIS_KEYS),
        stats=stats,
        rollouts_per_point=peek_rollouts_per_point(basis_dir / "points.json"),
    )


class SummaryCache:
    """JSON cache of basis summaries keyed by grid path + (mtime_ns, size)."""

    def __init__(self, path: Path | None = None, enabled: bool = True):
        default = Path(os.environ.get("SUBPLAN_LANDSCAPE_CACHE", Path.home() / ".cache" / "subplan_landscape"))
        self.path = path or default / "basis_summaries.json"
        self.enabled = enabled
        self.entries: dict[str, Any] = {}
        self.dirty = False
        if enabled:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if data.get("version") == CACHE_VERSION:
                    self.entries = data.get("entries", {})
            except (OSError, ValueError):
                pass

    def get(self, grid_path: Path, key: list[int]) -> Basis | None:
        entry = self.entries.get(str(grid_path))
        if not entry or entry.get("key") != key:
            return None
        data = dict(entry["basis"])
        data["path"] = Path(data["path"])
        return Basis(**data)

    def put(self, grid_path: Path, key: list[int], basis: Basis) -> None:
        data = asdict(basis)
        data["path"] = str(basis.path)
        data["pngs"] = []
        self.entries[str(grid_path)] = {"key": key, "basis": data}
        self.dirty = True

    def save(self) -> None:
        if not (self.enabled and self.dirty):
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"version": CACHE_VERSION, "entries": self.entries}, handle)
            os.replace(tmp, self.path)
            self.dirty = False
        except OSError:
            pass


def _load_basis(basis_dir: Path, cache: SummaryCache) -> Basis | None:
    try:
        names = os.listdir(basis_dir)
    except OSError:
        return None
    if "grid.npz" not in names:
        return None
    grid_path = basis_dir / "grid.npz"
    try:
        st = grid_path.stat()
    except OSError:
        return None
    key = [st.st_mtime_ns, st.st_size]
    basis = cache.get(grid_path, key)
    if basis is None:
        try:
            basis = summarize_basis(basis_dir)
        except Exception as exc:  # corrupt / partially copied grid
            print(f"warning: cannot read {grid_path}: {exc}", file=sys.stderr)
            return None
        cache.put(grid_path, key, basis)
    basis.pngs = sorted(n for n in names if n.endswith(".png"))
    return basis


# --------------------------------------------------------------------------- #
# Run discovery
# --------------------------------------------------------------------------- #


def find_artifacts_dir(run_dir: Path) -> Path | None:
    nested = run_dir / ARTIFACT_SUBDIR
    if nested.is_dir():
        return nested
    if any(run_dir.glob("basis_*/grid.npz")):
        return run_dir
    return None


def is_run_dir(path: Path) -> bool:
    if not path.is_dir() or path.name.startswith("basis_"):
        return False
    return (
        (path / ARTIFACT_SUBDIR).is_dir()
        or (path / "meta" / "slurm_job_id.txt").is_file()
        or (path / "slurm_job_id.txt").is_file()
        or any(path.glob("basis_*/grid.npz"))
    )


def _run_candidates(targets: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    found: list[Path] = []
    for target in targets:
        target = Path(target).expanduser()
        if target.name.startswith("basis_") and (target / "grid.npz").is_file():
            target = target.parent
        if target.name == "subplan_landscape" and target.parent.name == "artifacts":
            target = target.parent.parent
        if is_run_dir(target):
            children = [target]
        elif target.is_dir():
            children = sorted(p for p in target.iterdir() if is_run_dir(p))
        else:
            continue
        for child in children:
            resolved = child.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(child)
    return found


def _read_job_info(run_dir: Path) -> tuple[str | None, dict[str, str], dict[str, Any]]:
    status = _read_key_values(run_dir / "logs" / "job_status.txt") or _read_key_values(run_dir / "job_status.txt")
    job_id = None
    for candidate in (run_dir / "meta" / "slurm_job_id.txt", run_dir / "slurm_job_id.txt"):
        text = _read_text(candidate)
        if text and text.strip():
            job_id = text.strip()
            break
    job_id = job_id or status.get("slurm_job_id")
    if job_id is None:
        match = re.search(r"_(\d{5,})$", run_dir.name)
        job_id = match.group(1) if match else None
    artifacts = find_artifacts_dir(run_dir)
    config: dict[str, Any] = {}
    for candidate in (
        artifacts / "config.yaml" if artifacts else None,
        run_dir / "meta" / "config.yaml",
        run_dir / "config.yaml",
    ):
        if candidate is not None and candidate.is_file():
            config = _load_yaml(candidate)
            if config:
                break
    return job_id, status, config


def slurm_queue_states() -> dict[str, str]:
    """``{job_id: STATE}`` for the current user's queued jobs ({} if unavailable)."""
    try:
        result = subprocess.run(
            ["squeue", "-h", "-u", getpass.getuser(), "-o", "%i|%T"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    states = {}
    for line in result.stdout.splitlines():
        job, _, state = line.partition("|")
        if job and state:
            states[job.strip()] = state.strip()
    return states


def _parallel_map(fn, items: Sequence[Any]) -> list[Any]:
    """Thread-pool map for latency-bound file reads.

    Login nodes cap threads per user (``ulimit -u``) and other sessions may
    already use most of them, so fall back to a sequential map when a worker
    thread cannot be started.
    """
    items = list(items)
    workers = int(os.environ.get("SUBPLAN_LANDSCAPE_IO_WORKERS", "8"))
    if workers > 1 and len(items) > 1:
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
                return list(pool.map(fn, items))
        except RuntimeError as exc:
            if "thread" not in str(exc):
                raise
    return [fn(item) for item in items]


def discover_runs(
    targets: Iterable[Path] | None = None,
    *,
    use_cache: bool = True,
    query_slurm: bool = True,
) -> list[Run]:
    """Find runs under ``targets`` (run dirs or directories containing runs)."""
    candidates = _run_candidates(targets or DEFAULT_ROOTS)
    cache = SummaryCache(enabled=use_cache)
    infos = _parallel_map(_read_job_info, candidates)
    runs = [
        Run(
            name=run_dir.name,
            path=run_dir,
            artifacts_dir=find_artifacts_dir(run_dir),
            config=config,
            job_id=job_id,
            job_status=status,
        )
        for run_dir, (job_id, status, config) in zip(candidates, infos)
    ]
    work = [
        (run, basis_dir)
        for run in runs
        if run.artifacts_dir is not None
        for basis_dir in sorted(run.artifacts_dir.glob("basis_*"), key=_basis_number)
    ]
    loaded = _parallel_map(lambda item: _load_basis(item[1], cache), work)
    for (run, _), basis in zip(work, loaded):
        if basis is not None:
            run.bases.append(basis)
    for run in runs:
        run.bases.sort(key=lambda b: b.index)
    cache.save()
    if query_slurm:
        states = slurm_queue_states()
        for run in runs:
            if run.job_id in states:
                run.queue_state = states[run.job_id]
    return runs


def select_runs(runs: Sequence[Run], query: str) -> list[Run]:
    """Match a path, an exact job id, an exact name, or a name substring."""
    path = Path(query).expanduser()
    if path.exists():
        resolved = path.resolve()
        hits = [r for r in runs if r.path.resolve() == resolved]
        if hits:
            return hits
    for predicate in (
        lambda r: r.job_id == query,
        lambda r: r.name == query,
        lambda r: query in r.name,
    ):
        hits = [r for r in runs if predicate(r)]
        if hits:
            return hits
    return []


# --------------------------------------------------------------------------- #
# Plotting (matplotlib; imported lazily)
# --------------------------------------------------------------------------- #


def _pyplot():
    cache_root = Path(tempfile.gettempdir()) / f"reallms-plot-{os.getuid()}"
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def center_slices(values: np.ndarray) -> list[np.ndarray]:
    """1D slices through the grid center along each axis."""
    c = values.shape[0] // 2
    out = []
    for dim in range(values.ndim):
        index = [c] * values.ndim
        index[dim] = slice(None)
        out.append(values[tuple(index)])
    return out


def center_plane(values: np.ndarray, x_dim: int = 0, y_dim: int = 1) -> np.ndarray:
    """2D slice through the center over (x_dim, y_dim); result is indexed [x, y]."""
    c = values.shape[0] // 2
    index: list[Any] = [c] * values.ndim
    index[x_dim] = slice(None)
    index[y_dim] = slice(None)
    plane = values[tuple(index)]
    return plane if x_dim < y_dim else plane.T


def _masked(values: np.ndarray, reward: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    out[~np.isfinite(reward)] = np.nan
    return out


def _heatmap(ax, axis: np.ndarray, plane_xy: np.ndarray, *, cmap: str = "viridis", vmin=None, vmax=None):
    # grid arrays are indexed [x, y]; pcolormesh expects C[y, x]
    image = ax.pcolormesh(
        axis, axis, np.ma.masked_invalid(plane_xy.T), shading="nearest", cmap=cmap, vmin=vmin, vmax=vmax
    )
    ax.scatter(0.0, 0.0, marker="+", s=80, linewidths=2.0, color="red")
    ax.set_aspect("equal", adjustable="box")
    ax.locator_params(axis="both", nbins=5)
    ax.ticklabel_format(style="sci", scilimits=(-3, 3))
    return image


def _draw_slices(ax, axis: np.ndarray, values: np.ndarray, label: str) -> None:
    for d, line in enumerate(center_slices(values)):
        ax.plot(axis, line, marker="o" if len(axis) <= 41 else None, ms=3, lw=1.2, label=f"direction {d + 1}")
    ax.axvline(0.0, color="red", lw=0.8, ls="--")
    ax.set_xlabel("coefficient (other directions at 0)")
    ax.set_ylabel(label)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)


def _save(fig, output: Path, title: str) -> Path:
    fig.suptitle(title, fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return output


def plot_grid(
    grid: dict[str, np.ndarray],
    output: Path,
    *,
    metric: str = "reward",
    title: str | None = None,
    cmap: str = "viridis",
) -> Path:
    """Render one basis grid of any dimension to ``output``."""
    plt = _pyplot()
    metric = resolve_metric(metric, [k for k in grid if k not in AXIS_KEYS])
    values = _masked(grid[metric], grid["reward"])
    axis = grid_axis(grid)
    label = short_metric(metric)
    dim = values.ndim

    if dim == 1:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.plot(axis, values, lw=1.4)
        ax.axvline(0.0, color="red", lw=0.8, ls="--", label="model center")
        ax.set_xlabel("coefficient")
        ax.set_ylabel(label)
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
    elif dim == 2:
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        image = _heatmap(ax, axis, values, cmap=cmap)
        ax.set_xlabel("noise direction 1")
        ax.set_ylabel("noise direction 2")
        fig.colorbar(image, ax=ax, label=label)
    else:
        fig, (ax_lines, ax_plane) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        _draw_slices(ax_lines, axis, values, label)
        image = _heatmap(ax_plane, axis, center_plane(values), cmap=cmap)
        ax_plane.set_xlabel("direction 1")
        ax_plane.set_ylabel("direction 2")
        ax_plane.set_title("center slice (other directions at 0)", fontsize=9)
        fig.colorbar(image, ax=ax_plane, label=label)
    return _save(fig, output, title or f"{label} ({dim}D)")


def run_title(run: Run) -> str:
    parts = [
        f"{run.cfg('task.name', '?')} ({run.cfg('task.split', '?')}, n={run.cfg('task.max_samples', '?')})",
        run.scorers or "?",
        f"L={run.cfg('landscape.total_length', '?')}",
        f"{run.cfg('landscape.geometry', '?')} {run.cfg('landscape.points_per_side', '?')}/side",
        str(run.cfg("tensors.model_dtype", "")),
    ]
    return f"{run.name}\n" + " | ".join(p for p in parts if p)


def plot_basis(run: Run, basis: Basis, metric: str = "reward", output: Path | None = None) -> Path:
    metric = resolve_metric(metric, basis.metrics)
    suffix = "" if metric == "reward" else f"_{short_metric(metric)}"
    output = output or basis.path / f"landscape{suffix}.png"
    title = f"{run_title(run)}\n{basis.label()}"
    return plot_grid(basis.load_grid(), output, metric=metric, title=title)


def overview_name(metric: str, dim: int | None = None) -> str:
    name = "overview"
    if metric != "reward":
        name += f"_{short_metric(metric)}"
    if dim is not None:
        name += f"_{dim}d"
    return name + ".png"


def plot_overview(
    run: Run,
    metric: str = "reward",
    out_dir: Path | None = None,
    *,
    max_panels: int = 16,
) -> list[Path]:
    """One summary figure per basis dimension present in the run.

    1D: all curves + median/10-90% band, and a bases x coefficient heatmap.
    2D: heatmap grid with a shared color scale.
    ND: per basis, center slices along each direction + center plane.
    """
    plt = _pyplot()
    if not run.bases:
        return []
    metric = resolve_metric(metric, run.metrics)
    out_dir = Path(out_dir or run.artifacts_dir or run.path)
    groups: dict[int, list[Basis]] = {}
    for basis in run.bases:
        if metric in basis.metrics:
            groups.setdefault(basis.dimension, []).append(basis)
    written = []
    for dim, bases in sorted(groups.items()):
        output = out_dir / overview_name(metric, dim if len(groups) > 1 else None)
        shown = bases if dim == 1 else bases[: (max_panels if dim == 2 else max(1, max_panels // 2))]
        if dim == 1:
            fig = _overview_1d(plt, shown, metric)
        elif dim == 2:
            fig = _overview_2d(plt, shown, metric)
        else:
            fig = _overview_nd(plt, shown, metric)
        title = run_title(run) + f"\n{short_metric(metric)} - {len(bases)} basis(es), {dim}D"
        if len(shown) < len(bases):
            title += f" (first {len(shown)} shown)"
        written.append(_save(fig, output, title))
    return written


def stack_1d(bases: Sequence[Basis], metric: str) -> tuple[np.ndarray, np.ndarray]:
    """(axis, curves[n_bases, n_points]) for 1D bases sharing one axis."""
    grids = [b.load_grid() for b in bases]
    axis = grid_axis(grids[0])
    curves = []
    for grid in grids:
        if grid_axis(grid).shape != axis.shape or not np.allclose(grid_axis(grid), axis):
            raise ValueError("1D bases do not share a common axis")
        curves.append(_masked(grid[metric], grid["reward"]))
    return axis, np.vstack(curves)


def _overview_1d(plt, bases: Sequence[Basis], metric: str):
    axis, curves = stack_1d(bases, metric)
    label = short_metric(metric)
    fig, (ax_lines, ax_map) = plt.subplots(
        2, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [3, 2]}, sharex=True, layout="constrained"
    )
    alpha = max(0.08, min(0.8, 4.0 / len(bases)))
    for curve in curves:
        ax_lines.plot(axis, curve, color="tab:blue", lw=0.7, alpha=alpha)
    if len(bases) >= 3:
        lo, med, hi = np.nanpercentile(curves, [10, 50, 90], axis=0)
        ax_lines.fill_between(axis, lo, hi, color="tab:orange", alpha=0.25, label="10-90% over bases")
        ax_lines.plot(axis, med, color="tab:orange", lw=2.0, label="median over bases")
    ax_lines.axvline(0.0, color="red", lw=0.8, ls="--", label="model center")
    ax_lines.set_ylabel(label)
    ax_lines.grid(alpha=0.3)
    ax_lines.legend(loc="best", fontsize=8)

    image = ax_map.imshow(
        curves,
        aspect="auto",
        interpolation="nearest",
        extent=(axis[0], axis[-1], len(bases) - 0.5, -0.5),
        cmap="viridis",
    )
    ax_map.axvline(0.0, color="red", lw=0.8, ls="--")
    ax_map.set_ylabel("basis index")
    if len(bases) <= 24:
        ax_map.set_yticks(range(len(bases)))
        ax_map.set_yticklabels([b.label() for b in bases], fontsize=6)
    ax_map.set_xlabel("coefficient")
    fig.colorbar(image, ax=ax_map, label=label, location="bottom", shrink=0.6, aspect=40)
    return fig


def _overview_2d(plt, bases: Sequence[Basis], metric: str):
    grids = [b.load_grid() for b in bases]
    planes = [_masked(g[metric], g["reward"]) for g in grids]
    finite = np.concatenate([p[np.isfinite(p)] for p in planes])
    vmin, vmax = (float(finite.min()), float(finite.max())) if finite.size else (None, None)
    cols = min(4, len(bases))
    rows = math.ceil(len(bases) / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(max(7.0, 4.5 * cols), 4.2 * rows + 0.8), squeeze=False, layout="constrained"
    )
    image = None
    for ax, basis, grid, plane in zip(axes.flat, bases, grids, planes):
        image = _heatmap(ax, grid_axis(grid), plane, vmin=vmin, vmax=vmax)
        ax.set_title(basis.label(), fontsize=8)
        ax.set_xlabel("direction 1")
        ax.set_ylabel("direction 2")
    for ax in list(axes.flat)[len(bases):]:
        ax.axis("off")
    if image is not None:
        fig.colorbar(image, ax=axes, label=short_metric(metric), shrink=0.8)
    return fig


def _overview_nd(plt, bases: Sequence[Basis], metric: str):
    label = short_metric(metric)
    fig, axes = plt.subplots(
        len(bases), 2, figsize=(12, 4.5 * len(bases) + 0.8), squeeze=False, layout="constrained"
    )
    for (ax_lines, ax_plane), basis in zip(axes, bases):
        grid = basis.load_grid()
        values = _masked(grid[metric], grid["reward"])
        axis = grid_axis(grid)
        _draw_slices(ax_lines, axis, values, label)
        ax_lines.set_title(basis.label(), fontsize=8)
        image = _heatmap(ax_plane, axis, center_plane(values))
        ax_plane.set_title("center plane, directions 1-2", fontsize=8)
        fig.colorbar(image, ax=ax_plane, label=label)
    return fig


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

LIST_COLUMNS = (
    "run", "job", "status", "task", "n", "scorers", "length", "geometry", "pps",
    "dims", "bases", "center", "spread", "min", "max", "gain", "fail%", "plots",
)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    cells = [[_fmt(row.get(c)) for c in columns] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in cells]
    return "\n".join(lines)


def _list_row(run: Run, metric: str) -> dict[str, Any]:
    try:
        metric = resolve_metric(metric, run.metrics) if run.bases else metric
    except KeyError:
        pass
    row = run.summary(metric)
    expected = row["expected_bases"]
    row["bases"] = f"{row['bases']}/{expected}" if expected is not None else str(row["bases"])
    row["plots"] = f"{row['pngs']}" + ("+ov" if row["overview"] else "")
    return row


def _emit(rows: list[dict[str, Any]], columns: Sequence[str], fmt: str) -> None:
    if fmt == "json":
        print(json.dumps(rows, indent=2, default=str))
    elif fmt == "csv":
        keys = list(rows[0]) if rows else list(columns)
        writer = csv.DictWriter(sys.stdout, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    else:
        print(_table(rows, columns))


def cmd_list(args, runs: list[Run]) -> int:
    if args.filter:
        runs = [r for r in runs if all(tok in r.name for tok in args.filter)]
    if args.status:
        runs = [r for r in runs if r.status.startswith(args.status)]
    rows = [_list_row(r, args.metric) for r in runs]
    _emit(rows, LIST_COLUMNS, args.format)
    if args.format == "table":
        print(f"\n{len(rows)} run(s); metric={args.metric}; center = median center value over bases; "
              "spread = max-min center value over bases (should be 0); gain = best grid value - center; "
              "fail% = failed rollouts per point")
    return 0


def _resolve_one(runs: list[Run], query: str) -> Run:
    hits = select_runs(runs, query)
    if not hits:
        raise SystemExit(f"no run matches {query!r}")
    if len(hits) > 1:
        names = "\n  ".join(r.name for r in hits)
        raise SystemExit(f"{query!r} is ambiguous:\n  {names}")
    return hits[0]


def cmd_show(args, runs: list[Run]) -> int:
    run = _resolve_one(runs, args.run)
    summary = run.summary()
    if args.format == "json":
        payload = {"summary": summary, "config": run.config, "job_status": run.job_status,
                   "bases": [{**asdict(b), "path": str(b.path)} for b in run.bases]}
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print(f"run        {run.name}")
    print(f"path       {run.path}")
    print(f"status     {run.status}   job={run.job_id}   partition={summary['partition']}   "
          f"compute={summary['compute_min']} min   finished={summary['finished_at']}")
    print(f"task       {summary['task']} ({summary['split']}, n={summary['n']})   scorers={summary['scorers']}   "
          f"model={summary['model']} ({summary['dtype']})")
    print(f"landscape  L={summary['length']}  {summary['geometry']}  {summary['pps']}/side   "
          f"bases={len(run.bases)}/{run.expected_bases}  dims={summary['dims']}")
    print(f"metrics    {', '.join(short_metric(m) for m in run.metrics) or '-'}")
    for path in run.overview_paths():
        print(f"overview   {path}")
    if not run.bases:
        return 0
    metric = resolve_metric(args.metric, run.metrics)
    rows = []
    for basis in run.bases:
        s = basis.stats.get(metric, {})
        rows.append({
            "basis": basis.index,
            "seeds": ",".join(map(str, basis.seeds)),
            "dim": basis.dimension,
            "points": basis.completed_points,
            "center": s.get("center"),
            "min": s.get("min"),
            "max": s.get("max"),
            "mean": s.get("mean"),
            "argmax": None if s.get("argmax") is None else "(" + ", ".join(f"{v:.3g}" for v in s["argmax"]) + ")",
            "fail%": None if basis.failure_fraction is None else 100.0 * basis.failure_fraction,
            "pngs": " ".join(basis.pngs) or "-",
        })
    if args.sort:
        rows.sort(key=lambda r: (r[args.sort] is None, -(r[args.sort] or 0)))
    print(f"\nper-basis {short_metric(metric)}:")
    print(_table(rows, list(rows[0])))
    return 0


def cmd_plot(args, runs: list[Run]) -> int:
    if args.runs:
        selected: list[Run] = []
        for query in args.runs:
            hits = select_runs(runs, query)
            if not hits:
                print(f"warning: no run matches {query!r}", file=sys.stderr)
            selected += [h for h in hits if h not in selected]
    elif args.missing or args.all:
        selected = list(runs)
    else:
        raise SystemExit("give RUN(s), --missing or --all")
    selected = [r for r in selected if r.bases]
    status = 0
    for run in selected:
        try:
            metric = resolve_metric(args.metric, run.metrics)
        except KeyError as exc:
            print(f"skip {run.name}: {exc}", file=sys.stderr)
            continue
        out_dir = Path(args.out_dir) / run.name if args.out_dir else None
        suffix = "" if metric == "reward" else f"_{short_metric(metric)}"
        target_dir = out_dir or run.artifacts_dir or run.path
        stem = overview_name(metric)[: -len(".png")]
        pattern = re.compile(rf"^{re.escape(stem)}(_\d+d)?\.png$")
        has_overview = target_dir.is_dir() and any(pattern.match(p.name) for p in target_dir.iterdir())
        if args.force or not (args.missing and has_overview):
            try:
                for path in plot_overview(run, metric, out_dir):
                    print(path)
            except Exception as exc:
                status = 1
                print(f"error: overview for {run.name}: {exc}", file=sys.stderr)
        if args.per_basis:
            for basis in run.bases:
                target = (out_dir / basis.path.name if out_dir else basis.path) / f"landscape{suffix}.png"
                if target.exists() and not args.force:
                    continue
                try:
                    print(plot_basis(run, basis, metric, target))
                except Exception as exc:
                    status = 1
                    print(f"error: {run.name}/{basis.path.name}: {exc}", file=sys.stderr)
    return status


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", action="append", type=Path, default=None,
                        help="run directory or directory of runs (repeatable; default: landscape runs under the Slurm results root)")
    common.add_argument("--no-cache", action="store_true", help="ignore and do not update the summary cache")
    common.add_argument("--no-slurm", action="store_true", help="do not query squeue")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", parents=[common], help="one row per run")
    p_list.add_argument("--filter", nargs="+", default=None, help="keep runs whose name contains all tokens")
    p_list.add_argument("--status", default=None, help="keep runs whose status starts with this (done, pending, ...)")
    p_list.add_argument("--metric", default="reward")
    p_list.add_argument("--format", choices=("table", "csv", "json"), default="table")

    p_show = sub.add_parser("show", parents=[common], help="config, job status and per-basis stats of one run")
    p_show.add_argument("run", help="path, job id or name substring")
    p_show.add_argument("--metric", default="reward")
    p_show.add_argument("--sort", choices=("max", "min", "mean", "center", "fail%"), default=None)
    p_show.add_argument("--format", choices=("table", "json"), default="table")

    p_plot = sub.add_parser("plot", parents=[common], help="write overview (and optionally per-basis) PNGs")
    p_plot.add_argument("runs", nargs="*", help="paths, job ids or name substrings")
    p_plot.add_argument("--metric", default="reward", help="reward, duration_s, log_prob, exact_match, ...")
    p_plot.add_argument("--missing", action="store_true", help="every run without an overview yet")
    p_plot.add_argument("--all", action="store_true", help="every run with results")
    p_plot.add_argument("--per-basis", action="store_true", help="also write basis_*/landscape[_metric].png")
    p_plot.add_argument("--force", action="store_true", help="overwrite existing PNGs")
    p_plot.add_argument("--out-dir", default=None, help="write under DIR/<run>/ instead of inside the run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # `show PATH` / `plot PATH` also work on run directories outside the roots.
    queries = [getattr(args, "run", None), *getattr(args, "runs", [])]
    extra = [Path(q).expanduser() for q in queries if q and Path(q).expanduser().is_dir()]
    targets = [*(args.root or DEFAULT_ROOTS), *extra]
    runs = discover_runs(targets, use_cache=not args.no_cache, query_slurm=not args.no_slurm)
    handler = {"list": cmd_list, "show": cmd_show, "plot": cmd_plot}[args.command]
    return handler(args, runs)


if __name__ == "__main__":
    sys.exit(main())
