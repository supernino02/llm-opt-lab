import os
import random
import signal as sys_signal
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import ray
import torch
from ray.util.placement_group import placement_group, remove_placement_group

from src.core.errors import TransientRuntimeError
from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order import ZO_CUDA_ALLOC_CONF


RAY_AGENT_REGISTER_TIMEOUT_MS = 300_000
RAY_STARTUP_TIMEOUT_MESSAGE = "The current node timed out during startup"


class EnvManager:
    """Owns Ray resources and applies the selected reproducibility policy."""

    _placement_groups = []
    _owns_ray_runtime = False
    _controller_pid = None
    _shutdown_in_progress = False
    _previous_signal_handlers = {}
    _termination_deferrals = 0
    _deferred_termination_signal = None

    @staticmethod
    def preflight_physical_gpus(physical_gpus) -> tuple:
        """Verifies requested host GPU ids without initializing a CUDA context."""
        requested = tuple(int(gpu_id) for gpu_id in physical_gpus)
        if not requested:
            raise ValueError("At least one physical GPU id is required.")
        if any(gpu_id < 0 for gpu_id in requested):
            raise ValueError("Physical GPU ids cannot be negative.")
        if len(set(requested)) != len(requested):
            raise ValueError("Physical GPU ids cannot contain duplicates.")
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Cannot verify GPU ids because nvidia-smi is unavailable."
            ) from exc
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            raise RuntimeError(f"nvidia-smi GPU preflight failed: {detail.strip()}") from exc

        try:
            available = {
                int(line.strip())
                for line in completed.stdout.splitlines()
                if line.strip()
            }
        except ValueError as exc:
            raise RuntimeError(
                "nvidia-smi returned GPU ids in an unsupported format."
            ) from exc
        missing = sorted(set(requested).difference(available))
        if missing:
            raise ValueError(
                f"Requested physical GPU ids do not exist: {missing}; "
                f"available ids: {sorted(available)}."
            )
        return requested

    @classmethod
    def initialize_cluster(
        cls,
        global_seed: int,
        num_physical_cpus: int,
        num_physical_gpus: int = 1,
        physical_gpus=None,
        ray_temp_dir: Optional[str] = None,
        ray_object_store_memory: Optional[int] = None,
        deterministic: bool = True,
    ) -> list:
        """Starts and owns a local Ray runtime; attaching to a cluster is not supported."""
        if physical_gpus is not None:
            cls.preflight_physical_gpus(physical_gpus)
            if len(physical_gpus) != num_physical_gpus:
                raise ValueError(
                    "num_physical_gpus must match the number of selected physical_gpus."
                )
        current_pid = os.getpid()
        if cls._controller_pid is None:
            cls._controller_pid = current_pid
        elif cls._controller_pid != current_pid:
            raise RuntimeError("Ray environment initialization must be owned by one controller process.")

        cls.set_global_determinism(global_seed, deterministic=deterministic)

        if ray.is_initialized():
            Logger.info("Using the Ray runtime already initialized by this process.")
        else:
            runtime_env = cls._runtime_environment(
                global_seed,
                deterministic,
            )
            init_kwargs = {
                "include_dashboard": False,
                "ignore_reinit_error": True,
                "runtime_env": runtime_env,
            }
            # Ray task failures still propagate through ObjectRef even when the
            # resolved policy disables worker console forwarding.
            init_kwargs.update(Logger.ray_init_options())
            # An inherited address would silently attach this run to somebody else's
            # cluster, so the environment is cleared before every local start.
            for variable in ("RAY_ADDRESS", "RAY_HEAD_IP", "RAY_GCS_SERVER_ADDRESS"):
                os.environ.pop(variable, None)
            os.environ.setdefault("RAY_agent_register_timeout_ms", str(RAY_AGENT_REGISTER_TIMEOUT_MS))
            os.environ.setdefault("RAY_enable_worker_prestart", "0")
            init_kwargs.update({
                "address": "local",
                "num_gpus": num_physical_gpus,
                "num_cpus": num_physical_cpus,
                # Franklin's dashboard agent probes nvidia-smi during startup.
                # Ray's 30-second Linux default is too short when that probe is
                # delayed, so give both Ray agents time to publish their ports.
                "_system_config": {
                    "agent_register_timeout_ms": RAY_AGENT_REGISTER_TIMEOUT_MS,
                },
                # Each controller owns a private session directory: sequential runs
                # reusing one path inherit the previous raylet's sockets and stale
                # session state, which makes the new node time out during startup.
                "_temp_dir": str(
                    Path(ray_temp_dir or tempfile.gettempdir(), f"llm_opt_ray_{current_pid}")
                ),
                "object_store_memory": ray_object_store_memory,
                "include_dashboard":False
            })

            ray_started = time.perf_counter()
            try:
                ray.init(**init_kwargs)
            except Exception as exc:
                if RAY_STARTUP_TIMEOUT_MESSAGE not in str(exc):
                    raise
                raise TransientRuntimeError(
                    "Ray timed out while starting the local node."
                ) from exc
            cls._owns_ray_runtime = True
            Logger.info(
                "(%.2fs) Ray cluster initialized.",
                time.perf_counter() - ray_started,
            )

        if cls._placement_groups:
            return cls._placement_groups

        # One engine per GPU: each placement group reserves a whole device, so a
        # requested layout is either schedulable outright or rejected by Ray, never
        # left pending on an unsatisfiable fractional split.
        placement_started = time.perf_counter()
        cls._placement_groups = [
            placement_group([{"GPU": 1, "CPU": 0}], strategy="PACK")
            for _ in range(num_physical_gpus)
        ]
        ray.get([group.ready() for group in cls._placement_groups])
        Logger.info(
            "(%.2fs) Provisioned %d engine placement groups with one whole GPU each.",
            time.perf_counter() - placement_started,
            num_physical_gpus,
        )

        cls._install_signal_handlers()
        return cls._placement_groups

    @classmethod
    def _install_signal_handlers(cls) -> None:
        """Installs controller handlers without replacing a caller's handlers permanently."""
        if cls._previous_signal_handlers:
            return
        try:
            for signum in (sys_signal.SIGINT, sys_signal.SIGTERM):
                cls._previous_signal_handlers[signum] = sys_signal.getsignal(signum)
                sys_signal.signal(signum, cls._handle_termination_signal)
        except ValueError:
            # Python permits signal registration only from the main thread.
            cls._restore_signal_handlers()
            Logger.warning("Ray cleanup signal handlers were not installed outside the main thread.")

    @classmethod
    def _handle_termination_signal(cls, signum, frame) -> None:
        """Unwinds only the controller; inherited children must not manage its Ray runtime."""
        del frame
        if os.getpid() == cls._controller_pid:
            if cls._termination_deferrals:
                if cls._deferred_termination_signal is None:
                    cls._deferred_termination_signal = int(signum)
                Logger.warning(
                    "Received signal %s during an ZO anchor commit; "
                    "deferring shutdown until the anchor is durable.",
                    signum,
                )
                return
            Logger.warning("Received signal %s; unwinding the controller for cleanup.", signum)
        raise SystemExit(128 + int(signum))

    @classmethod
    @contextmanager
    def defer_termination(cls):
        """Finish one controller-owned anchor commit before honoring a stop signal."""
        cls._termination_deferrals += 1
        try:
            yield
        finally:
            cls._termination_deferrals -= 1
            if cls._termination_deferrals == 0 and cls._deferred_termination_signal is not None:
                signum = cls._deferred_termination_signal
                cls._deferred_termination_signal = None
                raise SystemExit(128 + signum)

    @classmethod
    def _restore_signal_handlers(cls) -> None:
        if os.getpid() != cls._controller_pid:
            return
        handlers = cls._previous_signal_handlers
        cls._previous_signal_handlers = {}
        for signum, handler in handlers.items():
            try:
                sys_signal.signal(signum, handler)
            except ValueError:
                # A library caller may request shutdown from a non-main thread.
                # The process-global handler remains valid for the main thread.
                pass

    @staticmethod
    def _runtime_environment(
        seed: int,
        deterministic: bool,
    ) -> dict:
        # Workers import modules through the top-level ``src`` package, so the
        # repository root—not ``src/pipelines``—must be on their import path.
        workspace_root = str(Path(__file__).resolve().parents[4])
        inherited_pythonpath = os.environ.get("PYTHONPATH")
        worker_pythonpath = os.pathsep.join(
            path for path in (workspace_root, inherited_pythonpath) if path
        )
        env_vars = {
            "PYTHONPATH": worker_pythonpath,
            "PYTHONHASHSEED": str(seed),
            "PYTORCH_CUDA_ALLOC_CONF": ZO_CUDA_ALLOC_CONF,
        }
        env_vars.update(Logger.worker_environment())
        if os.environ.get("VLLM_ATTENTION_BACKEND"):
            env_vars["VLLM_ATTENTION_BACKEND"] = os.environ["VLLM_ATTENTION_BACKEND"]
        if deterministic:
            env_vars["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        return {"env_vars": env_vars}

    @classmethod
    def set_global_determinism(cls, seed: int, deterministic: bool = True) -> None:
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
        else:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.use_deterministic_algorithms(False)

    @classmethod
    def shutdown_cluster(cls) -> None:
        if cls._controller_pid is not None and os.getpid() != cls._controller_pid:
            return
        if cls._shutdown_in_progress:
            return

        cls._shutdown_in_progress = True
        groups = list(cls._placement_groups)
        cls._placement_groups.clear()
        owns_runtime = cls._owns_ray_runtime
        cls._owns_ray_runtime = False
        try:
            for group in groups:
                try:
                    remove_placement_group(group)
                except Exception as exc:
                    Logger.warning("Could not remove a placement group: %s", exc)

            if owns_runtime and ray.is_initialized():
                ray.shutdown()
                Logger.info("Owned Ray runtime shut down.")
        finally:
            cls._restore_signal_handlers()
            cls._controller_pid = None
            cls._shutdown_in_progress = False
            cls._termination_deferrals = 0
            cls._deferred_termination_signal = None

    @staticmethod
    def get_ip() -> str:
        return ray.util.get_node_ip_address()

    @staticmethod
    def get_open_port() -> int:
        """Returns one free port for the single inter-engine NCCL rendezvous."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("", 0))
            return sock.getsockname()[1]
