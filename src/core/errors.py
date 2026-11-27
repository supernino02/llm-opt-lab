"""User-facing platform errors."""


TEMPORARY_FAILURE_EXIT_CODE = 75


class CLIArgumentError(ValueError):
    """A configuration error that entrypoints report without a traceback."""


class TransientRuntimeError(RuntimeError):
    """A startup failure for which restarting the process is safe."""
