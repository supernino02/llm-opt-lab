"""In-memory runtime-created telemetry bins."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Mapping


class BinStore:
    """Owns the bins accumulated since the last flush."""

    def __init__(self) -> None:
        self._bins: dict[str, dict[str, Any]] = {}

    def add(self, bin_name: str, payload: Mapping[str, Any]) -> None:
        name = self._validate_name(bin_name)
        if not isinstance(payload, Mapping):
            raise TypeError("Telemetry bin payloads must be mappings.")
        incoming = dict(payload)
        current = self._bins.setdefault(name, {})
        duplicates = sorted(set(current).intersection(incoming), key=str)
        if duplicates:
            rendered = ", ".join(repr(key) for key in duplicates)
            raise ValueError(
                f"Telemetry bin {name!r} already contains key(s): {rendered}."
            )
        current.update(incoming)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {name: dict(payload) for name, payload in self._bins.items()}

    def discard(self) -> None:
        self._bins.clear()

    def __bool__(self) -> bool:
        return bool(self._bins)

    @staticmethod
    def _validate_name(value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("A telemetry bin name must be a nonempty string.")
        name = value.strip().replace("\\", "/")
        path = PurePosixPath(name)
        if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError(f"Unsafe telemetry bin name {value!r}.")
        return path.as_posix()
