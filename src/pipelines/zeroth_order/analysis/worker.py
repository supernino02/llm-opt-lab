"""Shared frozen-anchor operations and recorded model/optimizer replay."""
import torch
from src.pipelines.zeroth_order.catalog import canonical_strategy_name
from src.pipelines.zeroth_order.state_values import encode_value, decode_value, clone_value, validate_like, map_value
import copy
import json
from pathlib import Path
from src.pipelines.zeroth_order.model_tree import PerturbationEdge
from src.pipelines.zeroth_order.runtime.gpu_worker import WorkerExtension, LoRaWorkerExtension
from src.pipelines.zeroth_order.sampling import PerturbationStep, PopulationMember
from src.pipelines.zeroth_order.strategies import EvolutionUpdate, Population, EvolutionStateSnapshot


class AnalysisWorkerMixin:
    def analysis_inventory(self):
        """Small, stable description of the evolved parameter/state coordinate space."""
        tensors = [{"name": name, "shape": list(t.shape), "numel": t.numel(),
                    "dtype": str(t.dtype)} for name, t in self._iter_evolved_tensors()]
        fields = [{"name": v.name, "scope": v.scope.value, "operator": None if v.operator is None else v.operator.name}
                  for v in self._zo_strategy.state_spec]
        return {"tensors": tensors, "optimizer_fields": fields, "tensor_layout": self._tensor_layout().document()}

    def analysis_values(self):
        """Scalar slots and non-tensor history; perturbations inherit parent state."""
        return {"values": encode_value(self._export_evolution_state().slots)}

    def analysis_chunk(self, field, tensor_index, start, count):
        """Export only one bounded chunk, without changing state or replay provenance."""
        tensors = tuple(self._iter_evolved_tensors())
        if not 0 <= tensor_index < len(tensors) or start < 0 or count <= 0:
            raise ValueError("Invalid analysis tensor/chunk coordinates")
        if field == "weights":
            tensor = tensors[tensor_index][1]
        elif field.startswith("optimizer."):
            name = field.removeprefix("optimizer.")
            variable = self._zo_strategy.declared_variable(name)
            if variable.scope.value != "per_tensor":
                raise ValueError("Only per-element state can be read as tensor chunks")
            tensor = self._zo_state.slots[name][self._tensor_layout().tensor_to_group[tensor_index]]
            if not isinstance(tensor, torch.Tensor):
                raise ValueError("Structured optimizer values must be read through analysis_values")
        else:
            raise ValueError("Unknown analysis field")
        if start + count > tensor.numel():
            raise ValueError("Analysis chunk exceeds tensor bounds")
        # Evolved parameters are contiguous in the supported replay backend.
        # view prevents silently allocating another whole model-sized tensor.
        # Moving to CPU in native device precision transfers 2x-4x fewer bytes across PCIe
        # before converting to float64 on the host for reductions.
        return (
            tensor.detach()
            .view(-1)[start:start + count]
            .to(device="cpu")
            .to(dtype=torch.float64)
            .numpy()
        )

    def collection_parameter_bytes(self):
        return sum(t.numel() * t.element_size() for _, t in self._iter_evolved_tensors())

    def collection_release_snapshot(self):
        self.__dict__.pop("_collection_anchor", None)
        self.__dict__.pop("_collection_node", None)
        self.__dict__.pop("_collection_cursor", None)
        return True

    def collection_snapshot(self):
        if self._zo_anchor_model:
            if self._zo_anchor_node != self._zo_model_node:
                raise RuntimeError("Collection requires a refreshed committed anchor.")
            self._collection_node = self._zo_anchor_node
            self._collection_cursor = copy.deepcopy(getattr(self, "_analysis_cursor", None))
            return self.collection_parameter_bytes()
        self._collection_anchor = self._evolved_state_dict()
        self._collection_node = self._zo_model_node
        self._collection_cursor = copy.deepcopy(getattr(self, "_analysis_cursor", None))
        return sum(t.numel() * t.element_size() for t in self._collection_anchor.values())

    def collection_restore(self):
        self._analysis_cursor = copy.deepcopy(getattr(self, "_collection_cursor", None))
        if self._zo_anchor_model:
            return self.restore_anchor(self._collection_node)
        with torch.inference_mode():
            for name, tensor in self._iter_evolved_tensors():
                tensor.copy_(self._collection_anchor[name])
        self._zo_model_node = self._collection_node
        self._synchronize()
        return True

    def collection_sample(self, seed, sigma, chunk_size):
        self.collection_restore()
        if self._analysis_cursor is not None:
            self._analysis_cursor["clean"] = False
        # Reuse the source RNG and tensor traversal, without the seeded update
        # algebra's coefficient-pruning cutoff on very small fixed sigmas.
        if sigma is None:
            step = self._zo_strategy.explore(self._zo_model_iteration, {int(seed): 1.0})
        else:
            step = PerturbationStep(self._zo_model_iteration, {int(seed): float(sigma)}, None, state_timing="before")
        self._apply_evolution_update(EvolutionUpdate(step), None, chunk_size)
        self._synchronize()
        return True

    @staticmethod
    def _checked_tensor(source, target, name):
        if not isinstance(source, torch.Tensor) or source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(f"checkpoint tensor shape/dtype mismatch: {name}")
        return source

    def _collection_payloads(self, model_path, optimizer_path):
        # weights_only loads native tensor/dict payloads without arbitrary pickle code.
        model = torch.load(model_path, map_location="cpu", weights_only=True) if model_path else None
        optimizer = torch.load(optimizer_path, map_location="cpu", weights_only=True) if optimizer_path else None
        expected_layout = self._checkpoint_layout()
        for payload in (model, optimizer):
            if payload is not None and payload.get("es_format_version") != 4:
                raise ValueError("Unsupported ZO checkpoint format; expected version 4")
        for payload in (model, optimizer):
            if payload is not None and payload.get("tensor_layout") != expected_layout.get("tensor_layout"):
                raise ValueError("checkpoint tensor selection/indexing layout mismatch")
        layout_keys = set(expected_layout)
        if model is not None:
            if set(model) != {"model_state"} | layout_keys:
                raise ValueError("invalid model checkpoint payload")
            tensors = dict(self._iter_evolved_tensors())
            if set(model["model_state"]) != set(tensors):
                raise ValueError("checkpoint model parameter names do not match")
            for name, target in tensors.items():
                self._checked_tensor(model["model_state"][name], target, name)
        if optimizer is not None:
            if set(optimizer) != {"evolution_strategy", "es_state_schema", "es_state"} | layout_keys:
                raise ValueError("invalid optimizer checkpoint payload")
            if canonical_strategy_name(optimizer["evolution_strategy"]) != self._zo_strategy.strategy_name or tuple(map(tuple, optimizer["es_state_schema"])) != self._zo_strategy.state_schema():
                raise ValueError("checkpoint optimizer strategy/schema mismatch")
            slots = decode_value(optimizer["es_state"])
            validate_like(slots, self._zo_state.slots)
            optimizer = dict(optimizer, es_state=slots)
        return model, optimizer

    def collection_advance(self, record, chunk_size):
        step = record["step"]
        if self._zo_model_node != f"anchor/{step.source_iteration}" or self._zo_model_iteration != step.source_iteration:
            raise ValueError("collection replay must start at the preceding clean anchor")
        if set(record["state_refs"]) != set(self._zo_state.slots):
            raise ValueError("tree optimizer state schema mismatch")
        # Validate both payloads before mutating any live tensor.
        model, optimizer = self._collection_payloads(record["model"], record["optimizer"])
        update = EvolutionUpdate(step)
        population = None
        if record["updated"] and (model is None or optimizer is None):
            cached = record["cached"]
            if cached is None:
                cached = json.loads(Path(record["cached_path"]).read_text())
            members = tuple(PopulationMember(key, terms) for key, terms in record["members"])
            population = Population(members, {entry["key"]: entry["weight"] for entry in cached["weights"]})
            update = self._zo_strategy.update(step.source_iteration, members, cached["prepared"], self._zo_state)
            if set(update.updated_state_variables) != set(record["updated"]) or update.model != step:
                raise ValueError("Cached state/model transition does not match strategy")
            # Cached weights are strategy.weigh() (model weights), while an
            # optimizer hook can use different weights, e.g. unscaled SNES utilities.
            expected = Population(members, self._zo_strategy.weigh(cached["prepared"])).weights
            if dict(population.weights) != dict(expected):
                raise ValueError("cached population weights disagree with prepared inputs")
        if model is None or optimizer is None:
            operations = []
            # Earlier transaction blocks used pre-update scalar state across the
            # entire model. A later evolution block may mutate scalar slots per chunk.
            transaction_state = EvolutionStateSnapshot({
                k: clone_value(v) if self._zo_strategy.declared_variable(k).scope.value == "global" else v
                for k, v in self._zo_state.slots.items()
            })
            if record.get("mode", "recorded") == "recorded":
                if record.get("execution") is None:
                    raise ValueError("Recorded replay requires materialized execution history")
                sizes = {block["chunk_size"] for block in record["execution"]}
                if len(sizes) != 1:
                    raise ValueError("A recorded segment must use one chunk layout")
                chunk_size = sizes.pop()
                for block in record["execution"]:
                    if block["kind"] == "transaction":
                        operations.append(self._transaction_chunk_operation(tuple(
                            PerturbationEdge.from_document(edge) for edge in block["edges"]), transaction_state))
            # Replay the original update even when one component will be replaced by
            # its checkpoint: optimizer traversal determines model accumulation order.
            operations.append(self._evolution_chunk_operation(update, population))
            self._apply_chunk_operations(operations, chunk_size)
        with torch.inference_mode():
            if model is not None:
                for name, target in self._iter_evolved_tensors():
                    target.copy_(model["model_state"][name])
            if optimizer is not None:
                self._zo_state = EvolutionStateSnapshot(map_value(
                    optimizer["es_state"], lambda t: t.to(device=self._zo_device()).clone()))
        self._zo_model_iteration = step.target_iteration
        self._zo_model_node = f"anchor/{step.target_iteration}"
        self._zo_state_refs = dict(record["state_refs"])
        if getattr(self, "_analysis_cursor", None) is not None:
            self._analysis_cursor.update(anchor=step.target_iteration, clean=True,
                mode="recorded" if model is not None and optimizer is not None else record.get("mode", "recorded"))
        self._synchronize()
        return True

    def analysis_bind(self, source):
        layout_path = Path(source) / "assets" / "tensor_layout.json"
        if layout_path.is_file():
            saved = json.loads(layout_path.read_text())
            if saved["layout"] != self._tensor_layout().document():
                raise ValueError("Source run tensor layout differs from replay worker")
        elif not self._tensor_layout().legacy:
            raise ValueError("Selected/shared replay requires the source tensor layout manifest")
        if self._zo_model_iteration != 0 or self._zo_model_node != "anchor/0":
            raise ValueError("Bind replay while the original initialized model is resident")
        if getattr(self, "_analysis_cursor", None) is not None:
            if self._analysis_cursor["source"] != source:
                raise ValueError("Engine is already bound to another source")
            return True
        self._analysis_initial = self._evolved_state_dict()
        self._analysis_strategy = copy.deepcopy(self._zo_strategy)
        self._analysis_cursor = {"source": source, "anchor": 0, "clean": True, "mode": "recorded"}
        return True

    def analysis_cursor(self):
        return copy.deepcopy(getattr(self, "_analysis_cursor", None))

    def analysis_reset(self):
        with torch.inference_mode():
            for name, tensor in self._iter_evolved_tensors():
                tensor.copy_(self._analysis_initial[name])
        self.adopt_evolution_strategy(copy.deepcopy(self._analysis_strategy))
        self.initialize_evolution_state()
        self._analysis_cursor.update(anchor=0, clean=True, mode="recorded")
        self._synchronize()
        return True

    def analysis_load_anchor(self, record):
        model, optimizer = self._collection_payloads(record["model"], record["optimizer"])
        if model is None or optimizer is None:
            raise ValueError("Direct anchor loading requires both checkpoint components")
        with torch.inference_mode():
            for name, tensor in self._iter_evolved_tensors():
                tensor.copy_(model["model_state"][name])
            self._zo_state = EvolutionStateSnapshot(map_value(
                optimizer["es_state"], lambda t: t.to(device=self._zo_device()).clone()))
        step = record["step"]
        self._zo_model_iteration = step.target_iteration
        self._zo_model_node = f"anchor/{step.target_iteration}"
        self._zo_state_refs = dict(record["state_refs"])
        self._analysis_cursor.update(anchor=step.target_iteration, clean=True, mode="recorded")
        self._synchronize()
        return True

    def analysis_candidate(self, node_id, blocks, chunk_size):
        if blocks and "chunk_size" in blocks[0]:
            sizes = {block["chunk_size"] for block in blocks}
            if len(sizes) != 1:
                raise ValueError("A recorded segment must use one chunk layout")
            chunk_size = sizes.pop()
        self._analysis_cursor["clean"] = False
        operations = [self._transaction_chunk_operation(tuple(PerturbationEdge.from_document(e)
                      for e in block["edges"])) for block in blocks]
        self._apply_chunk_operations(operations, chunk_size)
        self._zo_model_node = node_id
        self._synchronize()
        return True


class AnalysisWorker(AnalysisWorkerMixin, WorkerExtension):
    pass


class AnalysisLoRaWorker(AnalysisWorkerMixin, LoRaWorkerExtension):
    pass
