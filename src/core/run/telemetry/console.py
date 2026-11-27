"""Application console logging and formatting."""

from __future__ import annotations

import inspect
import logging
from typing import Any, Optional


class ComponentFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "component"):
            record.component = record.name
        return super().format(record)


class Console:
    """Owns the optimizer-platform logger without owning library policy."""

    def __init__(self) -> None:
        self.enable_stdout = True
        self.logger = logging.getLogger("optimizer_platform")
        self.configure(True)

    def configure(self, enabled: bool) -> None:
        self.enable_stdout = bool(enabled)
        self.logger.handlers.clear()
        self.logger.propagate = False
        self.logger.setLevel(logging.DEBUG)
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO if enabled else logging.ERROR)
        handler.setFormatter(
            ComponentFormatter("%(levelname)-8s [%(component)s] %(message)s")
        )
        self.logger.addHandler(handler)

    def emit(
        self,
        level: int,
        message: str,
        *args: Any,
        component: Optional[str] = None,
        exc_info: Any = None,
    ) -> None:
        self.logger.log(
            level,
            message,
            *args,
            extra={"component": self.component(component)},
            exc_info=exc_info,
            stacklevel=4,
        )

    def is_enabled_for(self, level: int) -> bool:
        return self.logger.isEnabledFor(level) and (
            self.enable_stdout or level >= logging.ERROR
        )

    @staticmethod
    def component(explicit: Optional[str] = None) -> str:
        if explicit:
            return explicit
        frame = inspect.currentframe()
        try:
            frame = frame.f_back if frame else None
            while frame:
                module_name = frame.f_globals.get("__name__", "application")
                if not module_name.startswith("src.core.run.telemetry"):
                    owner = frame.f_locals.get("self") or frame.f_locals.get("cls")
                    if owner is not None:
                        owner_type = owner if isinstance(owner, type) else type(owner)
                        return f"{module_name.rsplit('.', 1)[-1]}.{owner_type.__name__}"
                    return module_name.rsplit(".", 1)[-1]
                frame = frame.f_back
        finally:
            del frame
        return "application"
