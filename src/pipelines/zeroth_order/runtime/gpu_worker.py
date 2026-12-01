import gc
import hashlib
import json
import math
import os
from pathlib import Path
from dataclasses import replace
from src.pipelines.zeroth_order.blocks import iter_blocks
from src.pipelines.zeroth_order.runtime.block_execution import BlockExecutionMixin
from src.pipelines.zeroth_order.state_values import (
    clone_value, encode_value, decode_value, materialize_value, tensor_leaves, validate_like,
)
from src.pipelines.zeroth_order.operators import OperatorReference
from typing import Iterable, Tuple

import torch
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.utils import StatelessProcessGroup

from src.pipelines.zeroth_order.model_tree import (
    IDENTITY_TENSOR,
    ExperimentModelTree,
    ModelTransaction,
)
from src.pipelines.zeroth_order.runtime.noise import build_noise_source
from src.pipelines.zeroth_order.sampling import Perturbation, PerturbationStep, PopulationMember
from src.pipelines.zeroth_order.state_statistics import tensor_statistics_by_family
from src.pipelines.zeroth_order.step_statistics import StepStatistics
from src.pipelines.zeroth_order.tensor_layout import TensorSelectionConfig, model_catalog, resolve_layout
from src.pipelines.zeroth_order.strategies import (
    Birth,
    EvolutionState,
    EvolutionStateSnapshot,
    EvolutionStrategy,
    EvolutionUpdate,
    OptimizerChunkContext,
    Population,
    StateScope,
    weights_document,
)


_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
UNIT_COEFFICIENT_EPSILON = 1e-4


def _is_unit_coefficient(value: float) -> bool:
    """Treat numerically equivalent unit coefficients as the zero-copy fast path."""
    return abs(float(value) - 1.0) <= UNIT_COEFFICIENT_EPSILON


def _torch_dtype(name: str) -> torch.dtype:
    try:
        return _TORCH_DTYPES[str(name).strip().lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported ZO tensor dtype {name!r}.") from exc


class WorkerExtension(BlockExecutionMixin):
    """Methods dynamically inherited by vLLM workers for ZO weight operations.

    Evolved parameters are assumed dense, contiguous, floating point, and enumerated in
    the same order whenever seeded noise is regenerated.
    """

    def _zo_device(self) -> torch.device:
        return torch.device(self.device)

    def _iter_available_tensors(self) -> Iterable[Tuple[str, torch.Tensor]]:
        yield from self.model_runner.model.named_parameters()

    def _iter_evolved_tensors(self) -> Iterable[Tuple[str, torch.Tensor]]:
        layout = getattr(self, "_zo_layout", None)
        if layout is None:
            yield from self._iter_available_tensors()
        else:
            yield from ((entry.runtime_name, entry.tensor) for entry in layout.tensors)

    def configure_tensor_layout(self, selection=None, indexing="identity", adapter_scope=None, chunk_size=None, noise_sharing="shared") -> dict:
        selection = TensorSelectionConfig.model_validate(selection or {})
        adapter_scope = tuple(sorted(adapter_scope)) if adapter_scope is not None else None
        existing = getattr(self, "_zo_layout", None)
        if existing is not None:
            if (existing.selection == selection and existing.indexing == indexing
                    and existing.adapter_scope == adapter_scope and existing.chunk_size == chunk_size
                    and existing.noise_sharing == noise_sharing):
                return existing.document()
            raise RuntimeError("The tensor layout is frozen for this worker")
        model = self.model_runner.model
        catalog = model_catalog(model, self._iter_available_tensors(),
                                strict=not selection.unrestricted or indexing != "identity" or adapter_scope is not None)
        self._zo_layout = resolve_layout(
            catalog, selection, indexing,
            num_layers=getattr(getattr(model, "config", None), "num_hidden_layers", None),
            adapter_scope=adapter_scope, chunk_size=chunk_size, noise_sharing=noise_sharing,
        )
        return self._zo_layout.document()

    def _tensor_layout(self):
        if not hasattr(self, "_zo_layout"):
            self.configure_tensor_layout()
        return self._zo_layout

    def _coordinate_tensors(self):
        layout = self._tensor_layout()
        for group in layout.groups:
            index = group[0]
            yield index, layout.tensors[index].tensor, len(group)

    def _add_model_direction(self, tensor_index, start, chunk, direction):
        layout = self._tensor_layout()
        group = layout.groups[layout.tensor_to_group[tensor_index]]
        # Keep exactly the original in-place writeback in the identity case.
        chunk.add_(direction)
        for index in group[1:]:
            self._slice_like(layout.tensors[index].tensor, start, chunk).add_(direction)


    def _synchronize(self) -> None:
        torch.cuda.synchronize(self._zo_device())

    def configure_noise_generation(
        self,
        noise_generation: str = "device",
        state_dtype: str = "float32",
        buffer_dtype: str = "float32",
        noise_dtype: str | None = None,
        anchor_model: bool = False,
    ) -> bool:
        """Install the selected tensor types and seeded-noise implementation."""
        # vLLM 0.11 allocates this request-indexed buffer using max_model_len.
        # Wide minibatches can schedule more requests than context tokens.
        runner = self.model_runner
        sampled_ids = getattr(runner, "sampled_token_ids_pinned_cpu", None)
        if sampled_ids is not None and sampled_ids.shape[0] < runner.max_num_reqs:
            runner.sampled_token_ids_pinned_cpu = torch.empty(
                (runner.max_num_reqs, *sampled_ids.shape[1:]),
                dtype=sampled_ids.dtype,
                device=sampled_ids.device,
                pin_memory=sampled_ids.is_pinned(),
            )
        self._zo_state_dtype = _torch_dtype(state_dtype)
        self._zo_buffer_dtype = _torch_dtype(buffer_dtype)
        self._zo_noise_dtype = _torch_dtype(noise_dtype or buffer_dtype)
        self._zo_anchor_model = bool(anchor_model)
        self._zo_noise_source = build_noise_source(
            self._zo_device(),
            noise_generation,
            self._zo_noise_dtype,
        )
        self._zo_model_iteration = 0
        self._zo_model_node = ExperimentModelTree.anchor_id(0)
        self._zo_state_refs = {}
        return True

    def _noise_source(self):
        source = getattr(self, "_zo_noise_source", None)
        if source is None:
            self.configure_noise_generation()
            source = self._zo_noise_source
        return source

    def _noise_generator(self, seed: int):
        """Create the configured RNG stream for one perturbation basis seed."""
        return self._noise_source().generator(seed)

    def _noise_for_chunk(
        self,
        chunk: torch.Tensor,
        generator,
    ) -> torch.Tensor:
        """Extracts the next noise-dtype Gaussian chunk from a basis RNG stream."""
        sampler = getattr(getattr(self, "_zo_strategy", None), "sample_noise", None)
        if sampler is not None:
            return sampler(chunk, generator)
        return self._noise_source().chunk(chunk, generator)

    def measure_subspace_basis(
        self,
        basis_seeds: tuple[int, ...],
        chunk_size: int = 1_000_000,
    ) -> dict:
        """Measure fixed seeded directions without materializing model-sized vectors."""
        seeds = tuple(int(seed) for seed in basis_seeds)
        tensors = tuple(self._iter_evolved_tensors())
        if not tensors:
            raise RuntimeError("Cannot normalize an empty evolved-parameter space.")

        layout = tuple(
            (name, tuple(tensor.shape), str(tensor.dtype))
            for name, tensor in tensors
        )
        parameter_count = sum(tensor.numel() for _, tensor in tensors)
        fingerprint = hashlib.sha256(
            json.dumps(layout, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        fingerprint = self._tensor_layout().document()["fingerprint"]
        norms = []
        with torch.inference_mode():
            for seed in seeds:
                generator = self._noise_generator(seed)
                squared_norm = torch.zeros(
                    (),
                    dtype=torch.float64,
                    device=self._zo_device(),
                )
                for block in self._execution_blocks(chunk_size):
                    if self._tensor_layout().noise_sharing == "shared":
                        use = block.representative
                        noise = self._noise_for_chunk(self._use_view(use), generator).reshape(-1)
                        for physical in block.uses:
                            squared_norm.add_(torch.linalg.vector_norm(noise[:physical.count], dtype=torch.float64).square())
                    else:
                        for use in block.uses:
                            noise = self._noise_for_chunk(self._use_view(use), generator)
                            squared_norm.add_(torch.linalg.vector_norm(noise, dtype=torch.float64).square())
                norm = math.sqrt(float(squared_norm.item()))
                if not math.isfinite(norm) or norm <= 0.0:
                    raise RuntimeError(
                        f"Subspace basis seed {seed} produced an invalid norm."
                    )
                norms.append(norm)

        return {
            "basis_seeds": list(seeds),
            "basis_norms": norms,
            "evolved_parameter_count": int(parameter_count),
            "layout_fingerprint": fingerprint,
            "buffer_dtype": str(self._zo_buffer_dtype),
            "noise_dtype": str(self._zo_noise_dtype),
        }

    @staticmethod
    def _iter_tensor_chunks(tensor: torch.Tensor, chunk_size: int):
        """Yields ``(start, view)`` for bounded runs of one evolved tensor.

        ``start`` is the run's offset in the tensor's flat layout, which is everything
        the noise generator and ``_slice_like()`` need.
        """
        numel = tensor.numel()
        if numel <= chunk_size:
            yield 0, tensor
            return
        flat = tensor.view(-1)
        for start in range(0, numel, chunk_size):
            yield start, flat.narrow(0, start, min(chunk_size, numel - start))

    @staticmethod
    def _slice_like(source: torch.Tensor, start: int, chunk: torch.Tensor):
        """Takes the same run out of a tensor shaped like the evolved tensor."""
        return source.reshape(-1).narrow(0, start, chunk.numel()).view(chunk.shape)

    def adopt_evolution_strategy(self, strategy: EvolutionStrategy) -> bool:
        """Install the strategy that defines this worker's state and equations."""
        if not hasattr(self, "_zo_state_dtype"):
            self.configure_noise_generation()
        strategy.validate_layout(self._tensor_layout())
        if self._tensor_layout().indexing != "identity" and any(variable.model_derived for variable in strategy.state_spec):
            raise ValueError("Model-derived state initialization does not support coordinate sharing")
        self._zo_strategy = strategy
        return True

    def _state_births(self, *, meta=False):
        layout = self._tensor_layout()
        budget = layout.chunk_size or 1_000_000
        for owner, group in enumerate(layout.groups):
            index = max(group, key=lambda i: layout.tensors[i].numel) if layout.indexing == "global" else group[0]
            source = layout.tensors[index].tensor
            shape = (layout.stored_elements,) if layout.indexing == "global" else source.shape
            width = self._zo_strategy.block_width(shape, budget)
            theta = torch.empty(shape, device="meta", dtype=source.dtype) if meta else source.reshape(-1)[:layout.stored_elements] if layout.indexing == "global" else source
            block_widths = tuple(min(width, theta.numel()-start) for start in range(0, theta.numel(), width))
            yield Birth(theta, index, self._zo_strategy.settings, block_widths,
                        self._zo_state_dtype, owner, tuple(group), layout.tensors[index].logical_shapes)

    def initialize_evolution_state(self) -> bool:
        """Factories own value shapes; ownership controls only allocation count."""
        strategy = self._zo_strategy
        births = tuple(self._state_births())
        slots = {}
        for variable in strategy.state_spec:
            contexts = births[:1] if variable.scope is StateScope.GLOBAL else births
            values = tuple(strategy.initialize_variable(variable, birth) for birth in contexts)
            slots[variable.name] = values[0] if variable.scope is StateScope.GLOBAL else values
        self._zo_state = EvolutionStateSnapshot(slots)
        self._zo_state_statistics_cache = {}
        self._zo_model_iteration = 0
        self._zo_model_node = ExperimentModelTree.anchor_id(0)
        self._zo_state_refs = {
            variable.name: ExperimentModelTree.state_reference(variable.name, 0)
            for variable in strategy.state_spec
        }
        if self._zo_anchor_model:
            self.refresh_anchor(self._zo_model_node)
        return True

    def refresh_anchor(self, expected_anchor_node: str) -> bool:
        """Allocate once, then refresh exact model-dtype committed parameters."""
        if not self._zo_anchor_model:
            raise RuntimeError("Model anchors are disabled.")
        if (self._zo_model_node != expected_anchor_node or
                expected_anchor_node != ExperimentModelTree.anchor_id(self._zo_model_iteration)):
            raise RuntimeError("Anchor refresh requires the committed model node.")
        with torch.inference_mode():
            if not hasattr(self, "_zo_anchor"):
                self._zo_anchor = tuple(
                    parameter.detach().clone()
                    for _, parameter in self._iter_evolved_tensors()
                )
            else:
                for (_, parameter), anchor in zip(self._iter_evolved_tensors(), self._zo_anchor):
                    anchor.copy_(parameter)
        self._zo_anchor_node = expected_anchor_node
        self._synchronize()
        return True

    def restore_anchor(self, expected_anchor_node: str) -> bool:
        """Restore the committed parameters exactly, including their model-tree cursor."""
        if not self._zo_anchor_model or not hasattr(self, "_zo_anchor"):
            raise RuntimeError("No model anchor is allocated.")
        if expected_anchor_node != self._zo_anchor_node:
            raise RuntimeError("Requested anchor is not the resident committed anchor.")
        with torch.inference_mode():
            for (_, parameter), anchor in zip(self._iter_evolved_tensors(), self._zo_anchor):
                parameter.copy_(anchor)
        self._synchronize()
        self._zo_model_node = expected_anchor_node
        return True

    def refresh_evolution_state(self, expected_node: str) -> bool:
        """Validate the iteration boundary; persistent state is never weight-refreshed."""
        expected_node = str(expected_node)
        if self._zo_model_node != expected_node:
            raise RuntimeError(
                f"Engine is at model node {self._zo_model_node!r}, not "
                f"the expected iteration boundary {expected_node!r}."
            )
        return True

    def _export_evolution_state(self) -> EvolutionStateSnapshot:
        """Exports an owning CPU copy of every slot."""
        return EvolutionStateSnapshot(clone_value(self._zo_state.slots, device="cpu"))

    def collect_state_statistics(
        self,
        expected_node: str,
        chunk_size: int = 1_000_000,
        include_parameters: bool = True,
        histogram_variables: list[str] | None = None,
    ) -> dict:
        """Inspect committed state and selected weights without affecting updates."""
        if self._zo_model_node != str(expected_node):
            raise RuntimeError("State statistics require the expected committed anchor.")
        strategy = self._zo_strategy
        state_names = {variable.name for variable in strategy.state_spec}
        # An initial setting must not stand in for a changing state variable
        # when that variable's tensor snapshot is not scheduled.
        report = {
            "settings": {name: value for name, value in strategy.settings.items()
                         if name not in state_names},
            "variables": {},
        }
        cache = self._zo_state_statistics_cache
        layout = self._tensor_layout()
        for variable in strategy.state_spec:
            value = self._zo_state.value_for(variable.name)
            leaves = tensor_leaves(value)
            is_scalar = isinstance(value, torch.Tensor) and value.numel() == 1
            if (leaves and not is_scalar and histogram_variables is not None
                    and variable.name not in histogram_variables):
                # Do not reduce tensors or re-emit cached plots between snapshots.
                continue
            reference = self._zo_state_refs[variable.name]
            cached = cache.get(variable.name)
            if cached is None or cached[0] != reference:
                if is_scalar:
                    statistics = value.detach().item()
                elif leaves:
                    if variable.scope is StateScope.GLOBAL or layout.indexing == "global":
                        entries = (("global", tensor) for tensor in leaves)
                    else:
                        entries = ((layout.tensors[layout.representatives[i]].family, tensor)
                                   for i, owned in enumerate(value) for tensor in tensor_leaves(owned))
                    statistics = tensor_statistics_by_family(entries, chunk_size)
                else:
                    statistics = {"entries": len(value) if hasattr(value, "__len__") else 1}
                cached = (reference, statistics)
                cache[variable.name] = cached
            report["variables"][variable.name] = cached[1]
        if include_parameters:
            # Every selected physical weight counts, even when state/noise coordinates
            # are shared. Read current weights on demand; state references do not
            # track model changes, and rewinding can revisit the same model node.
            report["parameters"] = tensor_statistics_by_family(
                ((descriptor.family, descriptor.tensor) for descriptor in layout.tensors),
                chunk_size,
            )
        return report

    def _state_chunk(
        self,
        strategy: EvolutionStrategy,
        state: EvolutionStateSnapshot,
        tensor_index: int,
        start: int,
        theta_chunk: torch.Tensor,
    ) -> EvolutionState:
        """Builds the state view matching one model chunk."""
        values = {}
        for variable in strategy.state_spec:
            if variable.scope is StateScope.GLOBAL:
                values[variable.name] = state.value_for(variable.name)
            else:
                source = state.value_for(variable.name)[self._tensor_layout().tensor_to_group[tensor_index]]
                values[variable.name] = source
        return EvolutionState(values)

    def zo_memory_report(
        self,
        persistent_model_copies: int,
        chunk_size: int,
        chunk_buffer_count: int,
        strategy=None,
    ) -> dict:
        """Measures real headroom against the exact evolution state this worker will hold.

        Called after vLLM has finished allocating and before any state exists, so
        ``free_bytes`` is precisely what the utilization fraction left behind and
        ``evolved_bytes`` is the resident parameter size. Factories plan persistent
        state on meta tensors; operator/update scratch includes declared estimates.
        """
        tensors = [tensor for _, tensor in self._iter_evolved_tensors()]
        if not tensors:
            raise RuntimeError(
                "This worker exposes no evolved tensors, so its evolution state cannot "
                "be measured. A LoRA run must materialize its adapter first."
            )
        evolved_elements = sum(tensor.numel() for tensor in tensors)
        evolved_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
        # A tensor at or below the chunk size is yielded whole by _iter_tensor_chunks, and
        # the scratch buffers are sized from the chunk actually produced. Chunks are walked
        # one at a time, so the peak is the largest single chunk rather than the configured
        # cap; charging the cap overstates a LoRA run by orders of magnitude.
        largest_chunk = min(int(chunk_size), max(tensor.numel() for tensor in tensors))
        state_copy_bytes = (
            self._tensor_layout().stored_elements
            * torch.empty((), dtype=self._zo_state_dtype).element_size()
        )
        state_bytes = int(persistent_model_copies) * state_copy_bytes
        workspace_bytes = (
            largest_chunk * (
                (int(chunk_buffer_count) - 3)
                * torch.empty((), dtype=self._zo_noise_dtype).element_size()
                + 3 * torch.empty((), dtype=self._zo_buffer_dtype).element_size()
            )
        )
        strategy = strategy or getattr(self, "_zo_strategy", None)
        if strategy is not None:
            from src.pipelines.zeroth_order.state_allocation import estimate_strategy_storage
            state_bytes, extra_workspace = estimate_strategy_storage(
                strategy, replace(self._tensor_layout(), chunk_size=chunk_size), self._zo_state_dtype)
            # Counts, directions for active prefixes, and independent-use accumulation.
            workspace_bytes += extra_workspace + largest_chunk * (
                8 + 2 * torch.empty((), dtype=self._zo_buffer_dtype).element_size())
        anchor_bytes = evolved_bytes if self._zo_anchor_model else 0
        required_bytes = state_bytes + anchor_bytes + workspace_bytes

        device = self._zo_device()
        with torch.cuda.device(device):
            free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
            "evolved_bytes": int(evolved_bytes),
            "state_copy_bytes": int(state_copy_bytes),
            "evolved_elements": evolved_elements,
            "stored_elements": self._tensor_layout().stored_elements,
            "anchor_bytes": int(anchor_bytes),
            "workspace_bytes": int(workspace_bytes),
            "state_bytes": int(state_bytes),
            "required_bytes": int(required_bytes),
        }

    def init_inter_engine_group(
        self,
        master_address: str,
        master_port: int,
        engine_idx: int,
        num_engines: int,
    ) -> bool:
        device = self._zo_device()
        with torch.cuda.device(device):
            process_group = StatelessProcessGroup.create(
                host=master_address,
                port=int(master_port),
                rank=int(engine_idx),
                world_size=int(num_engines),
            )
            self._zo_host_group = process_group
            self._zo_engine_rank = int(engine_idx)
            self.inter_pg = PyNcclCommunicator(process_group, device=device)
        return True

    def shutdown_zo_worker(self) -> bool:
        """Releases ZO and vLLM distributed resources before the actor exits."""
        if getattr(self, "_zo_shutdown_complete", False):
            return True
        communicator = getattr(self, "inter_pg", None)
        if communicator is not None:
            del self.inter_pg
            destroy = getattr(communicator, "destroy", None)
            if callable(destroy):
                destroy()
        for attribute in (
            "_zo_state",
            "_zo_layout",
            "_zo_strategy",
            "_zo_model_iteration",
            "_zo_model_node",
            "_zo_state_refs",
            "_zo_host_group",
            "_zo_engine_rank",
            "_zo_state_dtype",
            "_zo_buffer_dtype",
            "_zo_noise_source",
            "_zo_noise_dtype",
            "_zo_anchor_model",
            "_zo_anchor",
            "_zo_anchor_node",
        ):
            if hasattr(self, attribute):
                delattr(self, attribute)

        # vLLM owns the model-parallel process groups, so its cleanup helper
        # must destroy them instead of application code manipulating torch PGs.
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
        cleanup_dist_env_and_memory(shutdown_ray=False)
        self._zo_shutdown_complete = True
        return True

    def get_current_model_node(self) -> str:
        """Returns the exact model-tree node currently resident on this worker."""
        return self._zo_model_node

    def load_model_transaction(self, transaction, chunk_size=1_000_000):
        """Keep the training transaction's single compact numerical writeback."""
        if not isinstance(transaction, ModelTransaction):
            raise TypeError("transaction must be a ModelTransaction.")
        if transaction.source != self._zo_model_node:
            raise ValueError(f"Engine is at {self._zo_model_node!r}, transaction starts at {transaction.source!r}.")
        edges = transaction.compacted_edges
        if edges:
            self._apply_chunk_operations([self._transaction_chunk_operation(edges)], chunk_size)
            self._synchronize()
        self._zo_model_node = transaction.target
        return transaction.execution_operation(chunk_size)

    def load_perturbation(
        self,
        perturbation: Perturbation,
        chunk_size: int = 1_000_000,
        optimizer_updates: tuple | None = None,
        populations: tuple | None = None,
    ) -> bool:
        """Replay one or more committed anchor transitions and optimizer inputs."""
        if not isinstance(perturbation, Perturbation):
            raise TypeError("perturbation must be a Perturbation.")
        expected_anchor = ExperimentModelTree.anchor_id(self._zo_model_iteration)
        if self._zo_model_node != expected_anchor:
            raise RuntimeError("Committed perturbations require an anchor model node.")
        if perturbation.source_iteration != self._zo_model_iteration:
            raise ValueError(
                f"Model is at iteration {self._zo_model_iteration}, but perturbation "
                f"starts at {perturbation.source_iteration}."
            )
        if optimizer_updates is None:
            optimizer_updates = (None,) * len(perturbation.steps)
        if populations is None:
            populations = (None,) * len(perturbation.steps)
        if len(optimizer_updates) != len(perturbation.steps) or len(populations) != len(
            perturbation.steps
        ):
            raise ValueError("Replay optimizer instructions must align one-for-one with steps.")
        declared = set(self._zo_state_refs)
        for step, optimizer, population in zip(
            perturbation.steps,
            optimizer_updates,
            populations,
        ):
            updated = () if optimizer is None else optimizer.updated_state_variables
            unknown = sorted(set(updated) - declared)
            if unknown:
                raise ValueError(
                    f"Optimizer updates undeclared state variable(s): {', '.join(unknown)}."
                )
            self._apply_evolution_update(
                EvolutionUpdate(step, optimizer),
                population,
                chunk_size,
            )
            self._zo_model_iteration = step.target_iteration
            for name in updated:
                self._zo_state_refs[name] = ExperimentModelTree.state_reference(
                    name,
                    step.target_iteration,
                )
            self._zo_model_node = ExperimentModelTree.anchor_id(step.target_iteration)
        self._synchronize()
        if self._zo_anchor_model:
            self.refresh_anchor(self._zo_model_node)
        return True

    def apply_evolution_step(
        self,
        perf_by_seed: dict,
        perturbations_by_key: dict,
        source_iteration: int,
        chunk_size: int = 1_000_000,
        collect_step_statistics: bool = False,
    ) -> dict:
        """Build and execute one strategy facade update, returning its exact record."""
        expected_anchor = ExperimentModelTree.anchor_id(self._zo_model_iteration)
        if self._zo_model_node != expected_anchor:
            raise RuntimeError("Evolution updates require an anchor model node.")
        if int(source_iteration) != self._zo_model_iteration:
            raise ValueError(
                f"Model is at iteration {self._zo_model_iteration}, not {source_iteration}."
            )
        strategy = self._zo_strategy
        entries = perturbations_by_key.items()
        if not getattr(strategy, "preserve_population_order", False):
            entries = sorted(entries)
        members = tuple(
            PopulationMember(int(key), terms)
            for key, terms in entries
        )
        if {member.key for member in members} != {
            int(key) for key in perf_by_seed
        }:
            raise ValueError("Reward and perturbation maps must contain identical keys.")
        if getattr(strategy, "preserve_population_order", False):
            # Mean reduction order matters for exact author-code rounding too.
            perf_by_seed = {member.key: perf_by_seed[member.key] for member in members}
        prepared = strategy.prepare_with_state(perf_by_seed, self._zo_state)
        if not isinstance(prepared, dict):
            raise TypeError("EvolutionStrategy.prepare() must return a dictionary.")
        update = strategy.update(int(source_iteration), members, prepared, self._zo_state)
        updated_state_variables = update.updated_state_variables
        unknown_state = sorted(
            set(updated_state_variables) - set(self._zo_state_refs)
        )
        if unknown_state:
            raise ValueError(
                "Optimizer updates undeclared state variable(s): "
                f"{', '.join(unknown_state)}."
            )
        population = Population(members, strategy.weigh(prepared))
        execution_population = population if update.optimizer is not None else None
        statistics = None
        if collect_step_statistics:
            statistics = StepStatistics(
                self._zo_device(), (entry.family for entry in self._tensor_layout().tensors))
            self._preview_evolution_update(
                update, execution_population, chunk_size, statistics.observe_range)
            statistics.freeze()
            self._apply_evolution_update(
                update, execution_population, chunk_size, observer=statistics.observe_histogram)
        else:
            self._apply_evolution_update(update, execution_population, chunk_size)
        self._zo_model_iteration = update.model.target_iteration
        for name in updated_state_variables:
            self._zo_state_refs[name] = ExperimentModelTree.state_reference(
                name,
                update.model.target_iteration,
            )
        self._zo_model_node = ExperimentModelTree.anchor_id(
            update.model.target_iteration
        )
        self._synchronize()
        record = {
            "model_perturbation": Perturbation.single(update.model).to_document(),
            "prepared": prepared,
            "weights": weights_document(population.weights),
            "updated_state_variables": list(updated_state_variables),
        }
        if statistics is not None:
            record["step_statistics"] = statistics.report()
        return record

    def broadcast_all_weights(
        self,
        src_engine_idx: int,
        target_iteration: int,
        target_node: str,
        state_refs: dict,
    ) -> bool:
        """Broadcasts the model and every state slot in identical collective order."""
        device = self._zo_device()
        if str(target_node) != ExperimentModelTree.anchor_id(target_iteration):
            raise ValueError("Broadcast target is not the requested anchor")
        if set(state_refs) != set(self._zo_state_refs):
            raise ValueError("Broadcast state references do not match strategy state")
        for _, tensor in self._iter_evolved_tensors():
            self.inter_pg.broadcast(
                tensor,
                src=int(src_engine_idx),
                stream=torch.cuda.current_stream(device=device),
            )
        # Metadata contains tensor descriptors, never tensor data. The host group
        # handles variable-length Python values before the ordered NCCL transfers.
        source = int(src_engine_idx)
        rank = self._zo_engine_rank
        leaves = tensor_leaves(self._zo_state.slots)
        document = None
        if rank == source:
            document = encode_value(self._zo_state.slots, lambda t: (tuple(t.shape), str(t.dtype).removeprefix("torch.")))
        document = self._zo_host_group.broadcast_obj(document, src=source)
        if rank != source:
            described = decode_value(document, lambda d: torch.empty(d[0], dtype=getattr(torch, d[1]), device="meta"))
            validate_like(described, self._zo_state.slots)
            self._zo_state = EvolutionStateSnapshot(
                materialize_value(described, self._zo_state.slots, device))
            leaves = tensor_leaves(self._zo_state.slots)
        for entry in leaves:
            self.inter_pg.broadcast(entry, src=source, stream=torch.cuda.current_stream(device=device))
        self._zo_model_iteration = int(target_iteration)
        expected_node = ExperimentModelTree.anchor_id(target_iteration)
        if str(target_node) != expected_node:
            raise ValueError(
                f"Broadcast target node must be {expected_node!r}, not {target_node!r}."
            )
        normalized_refs = {
            str(name): str(reference) for name, reference in state_refs.items()
        }
        if set(normalized_refs) != set(self._zo_state_refs):
            raise ValueError("Broadcast state tensor references do not match strategy state.")
        self._zo_state_refs = normalized_refs
        self._zo_model_node = expected_node
        self._synchronize()
        return True

    def _evolved_state_dict(self) -> dict:
        """Creates an owning CPU snapshot suitable for Ray host fan-out."""
        self._synchronize()
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in self._iter_evolved_tensors()
        }

    def _checkpoint_layout(self):
        layout = self._tensor_layout()
        # Version-4 checkpoint keys remain stable for archived-run replay.
        return {"tensor_layout": layout.document(), "es_format_version": 4}

    def save_zo_checkpoint(
        self,
        model_path: str | None,
        optimizer_path: str | None,
    ) -> bool:
        """Persist model and declared strategy state as independent payloads."""
        strategy = self._zo_strategy
        if model_path is None and optimizer_path is None:
            raise ValueError("at least one ZO checkpoint payload is required")

        def save(payload, raw_path: str) -> None:
            target = Path(raw_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(f"{target.suffix}.tmp")
            try:
                torch.save(payload, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)

        state_dict = None
        if model_path is not None:
            state_dict = self._evolved_state_dict()
            save({"model_state": state_dict, **self._checkpoint_layout()}, model_path)
        if optimizer_path is not None:
            save({
                "evolution_strategy": strategy.strategy_name,
                "es_state_schema": strategy.state_schema(),
                "es_state": encode_value(self._export_evolution_state().slots),
                **self._checkpoint_layout(),
            }, optimizer_path)
        del state_dict
        gc.collect()
        return True


class LoRaWorkerExtension(WorkerExtension):
    """Worker extension that evolves only materialized vLLM LoRA tensors."""

    @staticmethod
    def _iter_stacked(value):
        if isinstance(value, torch.Tensor):
            yield 0, value
        elif isinstance(value, (list, tuple)):
            for index, tensor in enumerate(value):
                if isinstance(tensor, torch.Tensor):
                    yield index, tensor

    def _iter_available_tensors(self) -> Iterable[Tuple[str, torch.Tensor]]:
        for module_name, module in self.model_runner.model.named_modules():
            for attribute in ("lora_a_stacked", "lora_b_stacked"):
                value = getattr(module, attribute, None)
                for index, tensor in self._iter_stacked(value):
                    yield f"{module_name}.{attribute}.{index}", tensor
