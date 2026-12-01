from typing import Any, Dict, List, Sequence

try:
    import ray
except ModuleNotFoundError:  # Registration and config parsing remain usable without runtime extras.
    ray = None

from src.core.run.telemetry import Logger
from src.pipelines.zeroth_order.model_tree import ModelTransaction
from src.pipelines.zeroth_order.sampling import Perturbation, PopulationMember
from src.pipelines.zeroth_order.strategies import EvolutionStrategy, OptimizerUpdate, Population


def _ray_runtime():
    if ray is None:
        raise RuntimeError("Ray is required to execute distributed perturbation operations.")
    return ray


class PerturbationExecutor:
    """Drives candidate movement, evaluation, update, and broadcast on the workers.

    By default engines move between candidates in place. Optional model-dtype anchors
    let the controller rebuild each candidate from an exact committed copy.

    Every engine owns one whole GPU, so engines never share a device and the
    synchronization topology is flat: a single NCCL group spanning all engines, or no
    group at all for a single-engine run.
    """

    def __init__(
        self,
        engines: List[Any],
        chunk_size: int = 1_000_000,
    ):
        self.engines = engines
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError("chunk_size must be an integer number of elements.")
        self.chunk_size = chunk_size
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if not self.engines:
            raise ValueError("A perturbation executor requires at least one engine.")
        self._synchronization_initialized = len(self.engines) == 1

    def initialize_synchronization(
        self,
        master_address: str,
        master_port: int,
    ) -> None:
        if self._synchronization_initialized:
            return
        _ray_runtime().get([
            engine.collective_rpc.remote(
                "init_inter_engine_group",
                args=(master_address, master_port, engine_idx, len(self.engines)),
            )
            for engine_idx, engine in enumerate(self.engines)
        ])
        self._synchronization_initialized = True
        Logger.info(
            "Inter-engine NCCL group initialized across %d engine(s).",
            len(self.engines),
        )

    @staticmethod
    def _worker_call(engine: Any, method: str, args=()):
        results = _ray_runtime().get(engine.collective_rpc.remote(method, args=args))
        if not isinstance(results, list) or len(results) != 1:
            result_count = len(results) if isinstance(results, list) else "a non-list result"
            raise RuntimeError(
                f"ZO inference engines must own exactly one vLLM worker; "
                f"{method} returned {result_count}."
            )
        return results[0]

    def adopt_strategy(self, strategy: EvolutionStrategy) -> None:
        """Installs the strategy on every worker before any state is created."""
        if not isinstance(strategy, EvolutionStrategy):
            raise TypeError("strategy must be an EvolutionStrategy.")
        _ray_runtime().get([
            engine.collective_rpc.remote(
                "adopt_evolution_strategy",
                args=(strategy,),
            )
            for engine in self.engines
        ])

    def initialize_state(self) -> None:
        """Allocate the strategy's declared state independently on every worker."""
        for engine in self.engines:
            self._worker_call(engine, "initialize_evolution_state")
        Logger.info(
            "Evolution state initialized on %d engine(s).",
            len(self.engines),
        )

    def measure_subspace_basis(self, basis_seeds: Sequence[int]) -> tuple[dict, ...]:
        """Measure the fixed basis concurrently on every inference worker."""
        seeds = tuple(int(seed) for seed in basis_seeds)
        results = _ray_runtime().get([
            engine.collective_rpc.remote(
                "measure_subspace_basis",
                args=(seeds, self.chunk_size),
            )
            for engine in self.engines
        ])
        reports = []
        for result in results:
            if not isinstance(result, list) or len(result) != 1:
                raise RuntimeError(
                    "ZO inference engines must own exactly one vLLM worker when "
                    "measuring a subspace basis."
                )
            report = result[0]
            if not isinstance(report, dict):
                raise TypeError("Subspace basis measurements must be dictionaries.")
            reports.append(report)
        return tuple(reports)

    def get_current_model_node(self, engine: Any) -> str:
        current = self._worker_call(engine, "get_current_model_node")
        if not isinstance(current, str) or not current:
            raise TypeError("Worker current model node must be a nonempty string.")
        return current

    def load_transaction(self, engine: Any, transaction: ModelTransaction) -> None:
        """Move one live engine between two nodes described by the model tree."""
        if not isinstance(transaction, ModelTransaction):
            raise TypeError("transaction must be a ModelTransaction.")
        self._worker_call(
            engine,
            "load_model_transaction",
            (transaction, self.chunk_size),
        )

    def load_transactions(
        self,
        moves: Sequence[tuple[Any, ModelTransaction]],
    ) -> None:
        """Move several engines concurrently, preserving each transaction boundary."""
        moves = tuple(moves)
        if any(not isinstance(transaction, ModelTransaction) for _, transaction in moves):
            raise TypeError("Every engine move must carry a ModelTransaction.")
        _ray_runtime().get([
            engine.collective_rpc.remote(
                "load_model_transaction",
                args=(transaction, self.chunk_size),
            )
            for engine, transaction in moves
        ])

    def load_perturbation(
        self,
        engine: Any,
        perturbation: Perturbation,
        *,
        optimizer_updates: Sequence[OptimizerUpdate | None] | None = None,
        populations: Sequence[Population | None] | None = None,
    ) -> None:
        """Replay a persisted one/multi-step committed perturbation."""
        if not isinstance(perturbation, Perturbation):
            raise TypeError("perturbation must be a Perturbation.")
        packed_updates = None if optimizer_updates is None else tuple(optimizer_updates)
        packed_populations = None if populations is None else tuple(populations)
        self._worker_call(
            engine,
            "load_perturbation",
            (perturbation, self.chunk_size, packed_updates, packed_populations),
        )

    def restore_anchor(self, engine: Any, expected_node: str) -> None:
        self._worker_call(engine, "restore_anchor", (expected_node,))

    def refresh_anchors(self, expected_node: str) -> None:
        for engine in self.engines:
            self._worker_call(engine, "refresh_anchor", (expected_node,))

    def refresh_state(self, expected_node: str) -> None:
        """Checks every engine is at a clean committed-model iteration boundary."""
        _ray_runtime().get([
            engine.collective_rpc.remote(
                "refresh_evolution_state",
                args=(str(expected_node),),
            )
            for engine in self.engines
        ])

    def apply_update(
        self,
        target_engine: Any,
        perf_by_seed: Dict[int, Dict[str, Any]],
        perturbations: Sequence[PopulationMember],
        source_iteration: int,
        *,
        collect_step_statistics: bool = False,
    ) -> dict:
        """Executes one complete model and state step using the adopted strategy."""
        terms_by_key = {
            int(perturbation.key): dict(perturbation.terms)
            for perturbation in perturbations
        }
        args = (perf_by_seed, terms_by_key, int(source_iteration), self.chunk_size)
        if collect_step_statistics:
            args += (True,)
        result = self._worker_call(
            target_engine,
            "apply_evolution_step",
            args,
        )
        if not isinstance(result, dict):
            raise TypeError("Worker evolution update must return a record dictionary.")
        return result

    def collect_state_statistics(
        self, engine: Any, expected_node: str, *, include_parameters: bool = True,
        histogram_variables: list[str] | None = None,
    ) -> dict:
        """Read compact diagnostics from the worker owning the latest update."""
        return self._worker_call(
            engine,
            "collect_state_statistics",
            (str(expected_node), self.chunk_size, include_parameters, histogram_variables),
        )

    def broadcast_all_weights(
        self,
        source_engine_idx: int = 0,
        target_iteration: int | None = None,
        target_node: str | None = None,
        state_refs: dict[str, str] | None = None,
    ) -> None:
        """Publishes the updated model and strategy state from one engine to the rest.

        The receiving engines may still be at candidate nodes. Overwriting their weights
        discards those candidates, and the workers advance their model-tree cursors to the
        committed anchor as part of the same call.
        """
        if target_iteration is None:
            raise ValueError("target_iteration is required when broadcasting an ZO update.")
        if target_node is None or state_refs is None:
            raise ValueError(
                "target_node and state_refs are required when broadcasting an ZO update."
            )
        if len(self.engines) < 2:
            return
        if not self._synchronization_initialized:
            raise RuntimeError("The inter-engine NCCL group has not been initialized.")
        if source_engine_idx < 0 or source_engine_idx >= len(self.engines):
            raise IndexError("The synchronization source engine index is out of range.")

        _ray_runtime().get([
            engine.collective_rpc.remote(
                "broadcast_all_weights",
                args=(
                    int(source_engine_idx),
                    int(target_iteration),
                    str(target_node),
                    dict(state_refs),
                ),
            )
            for engine in self.engines
        ])
