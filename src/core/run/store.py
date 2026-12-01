"""Canonical run identity and durable experiment artifacts."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


class RunStore:
    """Own one non-resumable run directory and its atomic metadata."""

    CONFIG_NAME = "config.yaml"
    MANIFEST_NAME = "manifest.json"

    def __init__(self, path: Path, *, num_iterations: int) -> None:
        self.path = Path(path).expanduser().resolve()
        self.iteration_width = max(3, len(str(int(num_iterations))))

    @property
    def run_id(self) -> str:
        return self.path.name

    @property
    def iterations(self) -> Path:
        return self.directory("iterations")

    @property
    def trainer(self) -> Path:
        return self.directory("trainer")

    @property
    def artifacts(self) -> Path:
        return self.directory("assets")

    def directory(self, *parts: str) -> Path:
        target = self.path.joinpath(*parts)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def iteration_name(self, iteration: int) -> str:
        return f"iteration_{int(iteration):0{self.iteration_width}d}"

    def iteration_path(self, iteration: int) -> Path:
        return self.path / "iterations" / self.iteration_name(iteration)

    def write_json(self, relative_path: str | Path, value: Any) -> Path:
        target = self.path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(
                value,
                stream,
                indent=2,
                allow_nan=False,
                default=self._json_default,
            )
            stream.write("\n")
        os.replace(temporary, target)
        return target

    def write_yaml(self, relative_path: str | Path, value: Any) -> Path:
        target = self.path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(self._json_value(value), stream, sort_keys=False)
        os.replace(temporary, target)
        return target

    def update_manifest(self, **values: Any) -> None:
        current: dict[str, Any] = {}
        path = self.path / self.MANIFEST_NAME
        if path.is_file():
            with path.open("r", encoding="utf-8") as stream:
                current = json.load(stream)
        current.update(values)
        self.write_json(self.MANIFEST_NAME, current)

    def replace_link(self, name: str, target: Path | None) -> None:
        self.replace_relative_link(Path(name), target)

    def replace_relative_link(
        self,
        relative_path: str | Path,
        target: Path | None,
        *,
        target_is_directory: bool = True,
    ) -> None:
        link = self.path / relative_path
        link.parent.mkdir(parents=True, exist_ok=True)
        temporary = link.with_name(f".{link.name}.{uuid.uuid4().hex}.tmp")
        if temporary.exists() or temporary.is_symlink():
            temporary.unlink()
        if target is None:
            if link.exists() or link.is_symlink():
                link.unlink()
            return
        relative = os.path.relpath(Path(target).resolve(), start=link.parent)
        temporary.symlink_to(relative, target_is_directory=target_is_directory)
        os.replace(temporary, link)

    @classmethod
    def open(
        cls,
        root: Path,
        *,
        config: Any,
        experiment_name: str,
        num_iterations: int,
    ) -> "RunStore":
        """Create the one canonical local or launcher-prepared run."""
        explicit = os.environ.get("LLM_OPT_RUN_DIR")
        if explicit:
            path = Path(explicit).expanduser().resolve()
            path.mkdir(parents=True, exist_ok=True)
        else:
            root = Path(root).expanduser().resolve()
            group = root / cls._slug(experiment_name)
            group.mkdir(parents=True, exist_ok=True)
            path = group / cls._new_run_id()
            while path.exists():
                path = group / cls._new_run_id()
            path.mkdir()
        store = cls(path, num_iterations=num_iterations)
        store.directory("iterations")
        store.directory("execution")
        materialized = (
            config.model_dump(mode="json")
            if hasattr(config, "model_dump")
            else config
        )
        store.write_yaml(cls.CONFIG_NAME, materialized)
        store.update_manifest(
            run_id=store.run_id,
            experiment_name=experiment_name,
            status="running",
            created_at=cls._timestamp(),
        )
        return store

    @staticmethod
    def _slug(value: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-_.")
        return cleaned[:120] or "experiment"

    @staticmethod
    def _new_run_id() -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"{timestamp}-{uuid.uuid4().hex[:8]}"

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @classmethod
    def _json_value(cls, value: Any) -> Any:
        return json.loads(json.dumps(value, default=cls._json_default))

    @staticmethod
    def _json_default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "tolist"):
            return value.tolist()
        if hasattr(value, "item"):
            return value.item()
        if isinstance(value, (set, frozenset, tuple)):
            return list(value)
        raise TypeError(f"Cannot serialize {type(value).__name__}.")
