"""Runtime model lineage and seeded-noise transaction algebra for ZO runs."""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from src.core.run.store import RunStore
from src.pipelines.zeroth_order.sampling import PerturbationStep, PopulationMember
from src.pipelines.zeroth_order.sampling.base import ZERO_COEFFICIENT_THRESHOLD


IDENTITY_TENSOR = "identity"
MODEL_TREE_NAME = "model_tree.json"
NODE_KINDS = frozenset({"anchor", "perturbation"})


class FrozenStateReferences(Mapping[str, str]):
    """Small immutable mapping used by persisted model nodes."""

    __slots__ = ("_items",)

    def __init__(self, values=()):
        source = values.items() if isinstance(values, Mapping) else values
        normalized = []
        for raw_name, raw_reference in source:
            name = str(raw_name)
            reference = str(raw_reference)
            if not name or not name.isidentifier():
                raise ValueError(f"State tensor name {name!r} must be an identifier.")
            if not reference:
                raise ValueError("State tensor references cannot be empty.")
            normalized.append((name, reference))
        names = [name for name, _ in normalized]
        if len(names) != len(set(names)):
            raise ValueError("State tensor names must be unique.")
        object.__setattr__(self, "_items", tuple(sorted(normalized)))

    def __setattr__(self, name, value) -> None:
        del name, value
        raise AttributeError("State tensor references are immutable.")

    def __getitem__(self, key: str) -> str:
        for name, reference in self._items:
            if name == key:
                return reference
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __reduce__(self):
        return type(self), (self._items,)

    def items(self):
        return self._items


@dataclass(frozen=True)
class PerturbationEdge:
    """An operator on seeded noise, or a stored direction when seed is None."""

    seed: int | None
    scalar: float
    tensor: str
    inverse: bool = False

    def __post_init__(self) -> None:
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer))):
            raise TypeError("Perturbation edge seeds must be integers.")
        if self.seed is None and (self.inverse or self.tensor == IDENTITY_TENSOR):
            raise ValueError("State-direction edges require a direct state reference")
        scalar = float(self.scalar)
        if not math.isfinite(scalar):
            raise ValueError("Perturbation edge scalars must be finite.")
        tensor = str(self.tensor)
        if not tensor:
            raise ValueError("Perturbation edge tensor references cannot be empty.")
        if not isinstance(self.inverse, bool):
            raise TypeError("Perturbation edge inverse must be a boolean.")
        object.__setattr__(self, "seed", None if self.seed is None else int(self.seed))
        object.__setattr__(self, "scalar", scalar)
        object.__setattr__(self, "tensor", tensor)

    def __neg__(self) -> "PerturbationEdge":
        return PerturbationEdge(self.seed, -self.scalar, self.tensor, self.inverse)

    def to_document(self) -> dict[str, Any]:
        document = {
            "seed": self.seed,
            "scalar": self.scalar,
            "tensor": self.tensor,
        }
        if self.inverse:
            document["inverse"] = True
        return document

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "PerturbationEdge":
        if not isinstance(document, Mapping):
            raise TypeError("A perturbation edge must be a JSON object.")
        required = {"seed", "scalar", "tensor"}
        allowed = required | {"inverse"}
        unknown = sorted(set(document) - allowed)
        missing = sorted(required - set(document))
        if unknown:
            raise ValueError(f"Unknown perturbation edge field(s): {', '.join(unknown)}.")
        if missing:
            raise ValueError(f"Missing perturbation edge field(s): {', '.join(missing)}.")
        return cls(
            document["seed"], document["scalar"], document["tensor"],
            document.get("inverse", False),
        )


@dataclass(frozen=True)
class ModelNode:
    """One model and the additive edges connecting it to its parent model."""

    node_id: str
    kind: str
    iteration: int
    parent: str | None
    state_refs: Mapping[str, str]
    edges: Sequence[PerturbationEdge]
    population_index: int | None = None
    key: int | None = None
    execution: str | None = None
    step: PerturbationStep | None = None

    def __post_init__(self) -> None:
        node_id = str(self.node_id)
        if not node_id:
            raise ValueError("Model node ids cannot be empty.")
        if self.kind not in NODE_KINDS:
            raise ValueError(f"Unsupported model node kind {self.kind!r}.")
        if (
            isinstance(self.iteration, bool)
            or not isinstance(self.iteration, (int, np.integer))
            or int(self.iteration) < 0
        ):
            raise ValueError("Model node iterations must be non-negative integers.")
        parent = None if self.parent is None else str(self.parent)
        if parent == "":
            raise ValueError("Model node parent ids cannot be empty.")
        edges = tuple(self.edges)
        if not all(isinstance(edge, PerturbationEdge) for edge in edges):
            raise TypeError("Model node edges must be PerturbationEdge values.")
        state_refs = (
            self.state_refs
            if isinstance(self.state_refs, FrozenStateReferences)
            else FrozenStateReferences(self.state_refs)
        )
        if self.kind == "anchor":
            if self.population_index is not None or self.key is not None:
                raise ValueError("Anchor nodes cannot have population metadata.")
            if parent is None:
                if self.step is not None:
                    raise ValueError("The root anchor cannot have a committed step")
            elif not isinstance(self.step, PerturbationStep):
                raise ValueError("A non-root anchor requires its complete committed step")
        else:
            if self.step is not None:
                raise ValueError("Candidate nodes cannot have committed steps")
            if (
                isinstance(self.population_index, bool)
                or not isinstance(self.population_index, (int, np.integer))
                or int(self.population_index) < 0
            ):
                raise ValueError(
                    "Perturbation nodes require a non-negative population index."
                )
            if isinstance(self.key, bool) or not isinstance(self.key, (int, np.integer)):
                raise TypeError("Perturbation nodes require an integer population key.")
            object.__setattr__(self, "population_index", int(self.population_index))
            object.__setattr__(self, "key", int(self.key))
        object.__setattr__(self, "node_id", node_id)
        object.__setattr__(self, "iteration", int(self.iteration))
        object.__setattr__(self, "parent", parent)
        object.__setattr__(self, "state_refs", state_refs)
        object.__setattr__(self, "edges", edges)

    def to_document(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "id": self.node_id,
            "kind": self.kind,
            "iteration": self.iteration,
            "parent": self.parent,
            "state_refs": dict(self.state_refs.items()),
            "edges": [edge.to_document() for edge in self.edges],
            "execution": self.execution,
            "step": None if self.step is None else self.step.to_document(),
        }
        if self.kind == "perturbation":
            document["population_index"] = self.population_index
            document["key"] = self.key
        return document

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "ModelNode":
        if not isinstance(document, Mapping):
            raise TypeError("A model node must be a JSON object.")
        allowed = {
            "id",
            "kind",
            "iteration",
            "parent",
            "state_refs",
            "edges",
            "population_index",
            "key",
            "execution",
            "step",
        }
        required = {"id", "kind", "iteration", "parent", "state_refs", "edges", "execution", "step"}
        unknown = sorted(set(document) - allowed)
        missing = sorted(required - set(document))
        if unknown:
            raise ValueError(f"Unknown model node field(s): {', '.join(unknown)}.")
        if missing:
            raise ValueError(f"Missing model node field(s): {', '.join(missing)}.")
        state_refs = document["state_refs"]
        edges = document["edges"]
        if not isinstance(state_refs, Mapping):
            raise TypeError("Model node state_refs must be a JSON object.")
        if not isinstance(edges, list):
            raise TypeError("Model node edges must be a JSON array.")
        kind = document["kind"]
        population_fields = {"population_index", "key"}
        if kind == "anchor" and population_fields.intersection(document):
            raise ValueError("Anchor node documents cannot contain population metadata.")
        missing_population = population_fields - set(document)
        if kind == "perturbation" and missing_population:
            raise ValueError(
                "Missing perturbation node field(s): "
                f"{', '.join(sorted(missing_population))}."
            )
        return cls(
            node_id=document["id"],
            kind=document["kind"],
            iteration=document["iteration"],
            parent=document["parent"],
            state_refs=state_refs,
            edges=tuple(PerturbationEdge.from_document(edge) for edge in edges),
            population_index=document.get("population_index"),
            key=document.get("key"),
            execution=document["execution"],
            step=None if document["step"] is None else PerturbationStep.from_document(document["step"]),
        )


@dataclass(frozen=True)
class TransactionStep:
    """One signed chronological tree edge traversed by a model transaction."""

    through: str
    edges: Sequence[PerturbationEdge]

    def __post_init__(self) -> None:
        through = str(self.through)
        edges = tuple(self.edges)
        if not through:
            raise ValueError("Transaction step node ids cannot be empty.")
        if not all(isinstance(edge, PerturbationEdge) for edge in edges):
            raise TypeError("Transaction step edges must be PerturbationEdge values.")
        object.__setattr__(self, "through", through)
        object.__setattr__(self, "edges", edges)


@dataclass(frozen=True)
class ModelTransaction:
    """A source-to-target path with ordered and algebraically compact views."""

    source: str
    target: str
    steps: Sequence[TransactionStep]

    def __post_init__(self) -> None:
        source = str(self.source)
        target = str(self.target)
        steps = tuple(self.steps)
        if not source or not target:
            raise ValueError("Transaction source and target ids cannot be empty.")
        if not all(isinstance(step, TransactionStep) for step in steps):
            raise TypeError("Transaction steps must be TransactionStep values.")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "steps", steps)

    @property
    def ordered_edges(self) -> tuple[tuple[PerturbationEdge, ...], ...]:
        return tuple(step.edges for step in self.steps if step.edges)

    @property
    def compacted_edges(self) -> tuple[PerturbationEdge, ...]:
        merged: dict[tuple[str, bool, int], float] = {}
        for step in self.steps:
            for edge in step.edges:
                key = (edge.tensor, edge.inverse, edge.seed)
                merged[key] = merged.get(key, 0.0) + edge.scalar
        return tuple(
            PerturbationEdge(seed, scalar, tensor, inverse)
            for (tensor, inverse, seed), scalar in sorted(
                merged.items(), key=lambda item: (item[0][0], item[0][1], -1 if item[0][2] is None else item[0][2]))
            if abs(scalar) > ZERO_COEFFICIENT_THRESHOLD
        )

    def execution_operation(self, chunk_size=1_000_000):
        return {"kind": "transaction", "chunk_size": int(chunk_size), "edges": [edge.to_document() for edge in self.compacted_edges]}

    def to_document(self, *, compact: bool = True) -> dict[str, Any]:
        steps = (
            [{
                "through": self.target,
                "edges": [edge.to_document() for edge in self.compacted_edges],
            }]
            if compact
            else [
                {
                    "through": step.through,
                    "edges": [edge.to_document() for edge in step.edges],
                }
                for step in self.steps
            ]
        )
        return {"source": self.source, "target": self.target, "steps": steps}


class ExperimentModelTree:
    """Keep a training iteration resident, or load a complete tree for analysis."""

    def __init__(
        self,
        root: str,
        nodes: Sequence[ModelNode],
        *,
        executions: Sequence[Mapping[str, Any]] = (),
        run_store: RunStore | None = None,
        state_schema: Sequence = (),
    ) -> None:
        packed_nodes = tuple(nodes)
        self.root = str(root)
        self.state_schema = tuple(tuple(entry) for entry in state_schema)
        self._nodes = {node.node_id: node for node in packed_nodes}
        if len(self._nodes) != len(packed_nodes):
            raise ValueError("Model node ids must be unique.")
        self._executions = {record["id"]: dict(record) for record in executions}
        if len(self._executions) != len(executions):
            raise ValueError("Duplicate execution ids")
        self.run_store = run_store
        self._dirty = False
        self._iteration: int | None = None
        self._iteration_anchor = self.root
        self._next_execution_id = len(self._executions)
        self._validate()

    @classmethod
    def create(
        cls,
        state_names: Sequence[str],
        *,
        run_store: RunStore | None = None,
        state_schema: Sequence = (),
    ) -> "ExperimentModelTree":
        state_refs = {
            str(name): cls.state_reference(str(name), 0) for name in state_names
        }
        root = ModelNode(
            node_id=cls.anchor_id(0),
            kind="anchor",
            iteration=0,
            parent=None,
            state_refs=state_refs,
            edges=(),
        )
        tree = cls(root.node_id, (root,), run_store=run_store, state_schema=state_schema)
        if run_store is not None:
            tree._iteration = 0
        tree._dirty = True
        tree.flush()
        return tree

    def _begin_iteration(self, iteration: int) -> None:
        """Persist the previous window before retaining only its committed anchor."""
        if self._iteration is None or iteration == self._iteration:
            return
        if iteration != self._iteration + 1:
            raise ValueError("Training tree iterations must be consecutive.")
        anchor = self.node(self.anchor_id(iteration - 1))
        self.flush()
        self._nodes = {anchor.node_id: anchor}
        self._executions = {}
        self._iteration_anchor = anchor.node_id
        self._iteration = iteration

    @staticmethod
    def anchor_id(iteration: int) -> str:
        return f"anchor/{int(iteration)}"

    @staticmethod
    def perturbation_id(iteration: int, population_index: int) -> str:
        return f"perturbation/{int(iteration)}/p_{int(population_index):03d}"

    @staticmethod
    def state_reference(name: str, anchor_iteration: int) -> str:
        return f"{name}@anchor/{int(anchor_iteration)}"

    @property
    def nodes(self) -> tuple[ModelNode, ...]:
        return tuple(self._nodes.values())

    def node(self, node_id: str) -> ModelNode:
        try:
            return self._nodes[str(node_id)]
        except KeyError as exc:
            raise KeyError(f"Unknown model node {node_id!r}.") from exc

    def _edges_for_step(
        self,
        state_refs: Mapping[str, str],
        step: PerturbationStep,
    ) -> tuple[PerturbationEdge, ...]:
        tensor = (
            IDENTITY_TENSOR
            if step.scale is None
            else state_refs[step.scale_variable]
        )
        if step.state_coefficient is not None:
            return (PerturbationEdge(None, step.state_coefficient, tensor),)
        return tuple(
            PerturbationEdge(
                seed, scalar, tensor,
                inverse=step.scale is not None and step.scale.startswith("inv("),
            )
            for seed, scalar in step.terms.items()
        )

    def add_perturbations(
        self,
        *,
        iteration: int,
        parent: str,
        population: Sequence[PopulationMember],
        scale: str | None,
    ) -> tuple[ModelNode, ...]:
        parent_node = self.node(parent)
        if int(iteration) != parent_node.iteration + 1:
            raise ValueError("Perturbation iteration must immediately follow its parent.")
        self._begin_iteration(int(iteration))
        additions = tuple(
            ModelNode(
                node_id=self.perturbation_id(iteration, index),
                kind="perturbation",
                iteration=iteration,
                parent=parent_node.node_id,
                state_refs=parent_node.state_refs,
                edges=self._edges_for_step(
                    parent_node.state_refs,
                    PerturbationStep(parent_node.iteration, member.noise, scale, state_timing="before"),
                ),
                population_index=index,
                key=member.key,
            )
            for index, member in enumerate(population)
        )
        self.add_nodes(additions)
        return additions

    def add_anchor(
        self,
        step: PerturbationStep,
        *,
        updated_state_variables: Sequence[str] = (),
    ) -> ModelNode:
        node = self.build_anchor(
            step,
            updated_state_variables=updated_state_variables,
        )
        self.add_node(node)
        return node

    def build_anchor(
        self,
        step: PerturbationStep,
        *,
        updated_state_variables: Sequence[str] = (),
    ) -> ModelNode:
        """Build an anchor node so a broadcast can commit it before publication."""
        self._begin_iteration(step.target_iteration)
        parent = self.node(self.anchor_id(step.source_iteration))
        target_iteration = step.target_iteration
        state_refs = dict(parent.state_refs.items())
        for name in updated_state_variables:
            name = str(name)
            if name not in state_refs:
                raise ValueError(f"Optimizer updated undeclared state tensor {name!r}.")
            state_refs[name] = self.state_reference(name, target_iteration)
        if step.state_timing == "after" and step.scale_variable not in updated_state_variables:
            raise ValueError("After-state model operator must have a newly committed state")
        return ModelNode(
            node_id=self.anchor_id(target_iteration),
            kind="anchor",
            iteration=target_iteration,
            parent=parent.node_id,
            state_refs=state_refs,
            edges=self._edges_for_step(
                state_refs if step.state_timing == "after" else parent.state_refs, step),
            step=step,
        )

    def add_node(self, node: ModelNode) -> None:
        self.add_nodes((node,))

    def add_nodes(self, additions: Sequence[ModelNode]) -> None:
        additions = tuple(additions)
        if self._iteration is not None and additions:
            iterations = {node.iteration for node in additions}
            if len(iterations) != 1:
                raise ValueError("A training tree mutation must belong to one iteration.")
            self._begin_iteration(next(iter(iterations)))
        new_ids = [node.node_id for node in additions]
        if len(new_ids) != len(set(new_ids)):
            raise ValueError("One tree mutation cannot contain duplicate model node ids.")
        collisions = sorted(set(new_ids).intersection(self._nodes))
        if collisions:
            raise ValueError(f"Model node already exists: {', '.join(collisions)}.")
        candidate = dict(self._nodes)
        candidate.update((node.node_id, node) for node in additions)
        previous = self._nodes
        self._nodes = candidate
        try:
            self._validate()
        except BaseException:
            self._nodes = previous
            raise
        self._dirty = True
        self.flush()

    def record_execution(self, previous, engine, operation):
        """Append one successful numerical worker call, never an algebraic path."""
        if previous not in self._executions and (previous not in self._nodes or self.node(previous).kind != "anchor"):
            raise ValueError("Execution must follow an operation or committed anchor")
        if set(operation) & {"id", "previous", "engine"}:
            raise ValueError("Operation cannot override execution identity")
        record = {"id": f"execution/{self._next_execution_id}", "previous": previous,
                  "engine": int(engine), **operation}
        self._validate_operation(record)
        self._executions[record["id"]] = record
        self._next_execution_id += 1
        self._dirty = True
        return record["id"]

    def attach_execution(self, node_id, execution):
        node = self.node(node_id)
        if node.execution is not None:
            raise ValueError("A materialized node's execution cannot be replaced")
        self._nodes[node_id] = replace(node, execution=execution)
        try:
            self.execution_chain(node_id)
        except ValueError:
            self._nodes[node_id] = node
            raise
        self._dirty = True

    @staticmethod
    def _validate_operation(record):
        base = {"id", "previous", "engine", "kind", "chunk_size"}
        kind = record.get("kind")
        fields = {"edges"} if kind == "transaction" else {"iteration"} if kind == "evolution_update" else set()
        if not fields or set(record) != base | fields:
            raise ValueError("Invalid execution operation fields")
        if not isinstance(record["chunk_size"], int) or record["chunk_size"] < 1:
            raise ValueError("Invalid execution chunk size")
        if not isinstance(record["engine"], int) or record["engine"] < 0:
            raise ValueError("Invalid execution engine")
        if kind == "transaction":
            if not isinstance(record["edges"], list):
                raise ValueError("Execution edges must be a list")
            for edge in record["edges"]:
                PerturbationEdge.from_document(edge)
        elif not isinstance(record["iteration"], int) or record["iteration"] < 1:
            raise ValueError("Invalid evolution iteration")

    def execution_chain(self, node_id):
        node = self.node(node_id)
        if node.parent is None:
            if node.execution is not None:
                raise ValueError("The initial anchor cannot have execution history")
            return ()
        if node.execution is None:
            raise ValueError(f"Model {node_id} was not materialized")
        chain, seen, cursor = [], set(), node.execution
        while cursor in self._executions:
            if cursor in seen:
                raise ValueError("Cyclic execution history")
            seen.add(cursor)
            record = self._executions[cursor]
            self._validate_operation(record)
            chain.append(record)
            cursor = record["previous"]
        if cursor != node.parent:
            raise ValueError("Execution history must originate at the node's parent anchor")
        chain.reverse()
        if len({item["engine"] for item in chain}) != 1:
            raise ValueError("Execution history must belong to one engine")
        evolution = [i for i, item in enumerate(chain) if item["kind"] == "evolution_update"]
        if node.kind == "anchor":
            if evolution != [len(chain) - 1] or chain[-1]["iteration"] != node.iteration:
                raise ValueError("Anchor history must end with its evolution update")
        elif evolution:
            raise ValueError("Candidate history cannot update optimizer state")
        allowed = set(self.node(node.parent).state_refs.values()) | {IDENTITY_TENSOR}
        for item in chain:
            if item["kind"] == "transaction" and any(edge["tensor"] not in allowed for edge in item["edges"]):
                raise ValueError("Execution uses unavailable optimizer state")
        return tuple(chain)

    def transaction(self, source: str, target: str) -> ModelTransaction:
        source_node = self.node(source)
        target_node = self.node(target)
        left, right = source_node, target_node
        steps = []
        target_path = []
        while left.node_id != right.node_id:
            if left.iteration >= right.iteration:
                if left.parent is None:
                    raise RuntimeError("Model tree nodes do not share the declared root.")
                steps.append(TransactionStep(
                    left.node_id, tuple(-edge for edge in left.edges)
                ))
                left = self.node(left.parent)
            else:
                if right.parent is None:
                    raise RuntimeError("Model tree nodes do not share the declared root.")
                target_path.append(right)
                right = self.node(right.parent)
        for node in reversed(target_path):
            steps.append(TransactionStep(node.node_id, node.edges))
        return ModelTransaction(source_node.node_id, target_node.node_id, tuple(steps))

    def perturbation_step(self, value: str | ModelNode) -> PerturbationStep:
        """Read the committed step, including operators on zero model updates."""
        node = value if isinstance(value, ModelNode) else self.node(value)
        if node.kind != "anchor" or node.parent is None:
            raise ValueError("Only non-root anchor nodes have committed perturbation steps.")
        return node.step

    def to_document(self) -> dict[str, Any]:
        return {
            "format_version": 4,
            "state_schema": self.state_schema,
            "root": self.root,
            "nodes": [node.to_document() for node in self._nodes.values()],
            "executions": list(self._executions.values()),
        }

    @classmethod
    def from_document(
        cls,
        document: Mapping[str, Any],
        *,
        run_store: RunStore | None = None,
    ) -> "ExperimentModelTree":
        if not isinstance(document, Mapping):
            raise TypeError("A model tree must be a JSON object.")
        allowed = {"format_version", "state_schema", "root", "nodes", "executions"}
        if document.get("format_version") != 4:
            raise ValueError("Unsupported ZO model tree format; expected version 4")
        unknown = sorted(set(document) - allowed)
        missing = sorted(allowed - set(document))
        if unknown:
            raise ValueError(f"Unknown model tree field(s): {', '.join(unknown)}.")
        if missing:
            raise ValueError(f"Missing model tree field(s): {', '.join(missing)}.")
        if not isinstance(document["nodes"], list):
            raise TypeError("Model tree nodes must be a JSON array.")
        return cls(
            document["root"],
            tuple(ModelNode.from_document(node) for node in document["nodes"]),
            executions=document["executions"],
            run_store=run_store,
            state_schema=document["state_schema"],
        )

    def flush(self) -> Path | None:
        if not self._dirty or self.run_store is None:
            return None
        document = self.to_document()
        relative = Path(MODEL_TREE_NAME)
        if self._iteration is not None:
            # The incoming anchor is already stored in the previous fragment.
            document["nodes"] = [
                node for node in document["nodes"]
                if node["iteration"] == self._iteration
            ]
            relative = (
                Path("iterations") / self.run_store.iteration_name(self._iteration)
                / "tree.json"
            )
        path = self.run_store.write_json(relative, document)
        self._dirty = False
        return path

    def finalize(self) -> Path | None:
        """Merge iteration fragments without loading the complete history into RAM."""
        self.flush()
        if self.run_store is None:
            return None
        if self._iteration is None:
            return self.save()
        target = self.run_store.path / MODEL_TREE_NAME
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write('{\n  "format_version": 4,\n  "state_schema": ')
                json.dump(self.state_schema, stream)
                stream.write(',\n  "root": ')
                json.dump(self.root, stream)
                for field in ("nodes", "executions"):
                    stream.write(f',\n  "{field}": [')
                    separator = ""
                    for iteration in range(self._iteration + 1):
                        path = self.run_store.iteration_path(iteration) / "tree.json"
                        # An interruption can precede the active iteration's first write.
                        if iteration == self._iteration and not path.is_file():
                            continue
                        with path.open("r", encoding="utf-8") as fragment:
                            document = json.load(fragment)
                        for record in document[field]:
                            stream.write(separator + "\n")
                            json.dump(record, stream, indent=2, allow_nan=False)
                            separator = ","
                    stream.write("\n  ]")
                stream.write("\n}\n")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def save(self, run_store: RunStore | None = None) -> Path:
        """Persist the current tree even when no mutation is pending."""
        if run_store is not None:
            self.run_store = run_store
        if self.run_store is None:
            raise ValueError("Saving a model tree requires a RunStore.")
        if self._iteration is not None:
            return self.finalize()
        self._dirty = True
        path = self.flush()
        assert path is not None
        return path

    @classmethod
    def load(cls, source: RunStore | str | Path) -> "ExperimentModelTree":
        if isinstance(source, RunStore):
            run_store = source
            path = source.path / MODEL_TREE_NAME
        else:
            run_store = None
            path = Path(source)
            if path.is_dir():
                path = path / MODEL_TREE_NAME
        with path.open("r", encoding="utf-8") as stream:
            document = json.load(stream)
        return cls.from_document(document, run_store=run_store)

    def _validate(self) -> None:
        for record in self._executions.values():
            self._validate_operation(record)
            seen, cursor = set(), record["id"]
            while cursor in self._executions:
                if cursor in seen:
                    raise ValueError("Cyclic execution history")
                seen.add(cursor)
                cursor = self._executions[cursor]["previous"]
            if cursor not in self._nodes or self._nodes[cursor].kind != "anchor":
                raise ValueError("Unknown execution origin")
        for node in self._nodes.values():
            if node.execution is not None and node.node_id != self._iteration_anchor:
                self.execution_chain(node.node_id)

        if self._iteration_anchor not in self._nodes:
            raise ValueError("The declared model-tree root does not exist.")
        root = self._nodes[self._iteration_anchor]
        if self.root != self.anchor_id(0):
            raise ValueError("The model-tree root id must be 'anchor/0'.")
        if self._iteration_anchor == self.root:
            if root.parent is not None or root.kind != "anchor" or root.iteration != 0:
                raise ValueError("The model-tree root must be the parentless iteration-0 anchor.")
            if root.edges:
                raise ValueError("The model-tree root cannot have incoming perturbation edges.")
            if root.execution is not None:
                raise ValueError("The initial anchor cannot have execution history")
        root_names = set(root.state_refs)
        if self._iteration_anchor == self.root:
            expected_root_state = {
                name: self.state_reference(name, 0) for name in root_names
            }
            if dict(root.state_refs) != expected_root_state:
                raise ValueError("Root state tensors must use iteration-0 tensor identities.")

        population_coordinates = set()
        population_keys = set()
        for node in self._nodes.values():
            if node.node_id == self._iteration_anchor:
                continue
            if node.parent not in self._nodes:
                raise ValueError(
                    f"Model node {node.node_id!r} has unknown parent {node.parent!r}."
                )
            parent = self._nodes[node.parent]
            if set(node.state_refs) != root_names:
                raise ValueError("Every model node must declare the root state tensors.")
            if node.iteration != parent.iteration + 1:
                raise ValueError("Every model node must immediately follow its parent iteration.")
            if parent.kind != "anchor":
                raise ValueError("Only anchor nodes can own child model nodes.")
            if node.kind == "anchor":
                if node.node_id != self.anchor_id(node.iteration):
                    raise ValueError("Anchor node ids must match their iteration.")
                for name, reference in node.state_refs.items():
                    allowed = {
                        parent.state_refs[name],
                        self.state_reference(name, node.iteration),
                    }
                    if reference not in allowed:
                        raise ValueError(
                            f"Anchor state tensor {name!r} has an invalid identity."
                        )
                if node.step.source_iteration != parent.iteration:
                    raise ValueError("Committed step must start at its parent model")
                if node.step.scale_variable is not None and node.step.scale_variable not in root_names:
                    raise ValueError("Committed step uses an undeclared operator")
                refs = parent.state_refs
                if node.step.state_timing == "after":
                    name = node.step.scale_variable
                    if node.state_refs[name] == parent.state_refs[name]:
                        raise ValueError("After-state step requires an updated operator reference")
                    refs = node.state_refs
                if node.edges != self._edges_for_step(refs, node.step):
                    raise ValueError("Anchor edges disagree with the recorded step and state timing")
            else:
                if node.node_id != self.perturbation_id(
                    node.iteration,
                    node.population_index,
                ):
                    raise ValueError(
                        "Perturbation node ids must match their iteration and population index."
                    )
                if node.state_refs != parent.state_refs:
                    raise ValueError(
                        "Perturbation nodes must inherit their parent's state tensors."
                    )
                coordinate = (node.iteration, node.population_index)
                keyed = (node.iteration, node.key)
                if coordinate in population_coordinates or keyed in population_keys:
                    raise ValueError(
                        "Population indices and keys must be unique within an iteration."
                    )
                population_coordinates.add(coordinate)
                population_keys.add(keyed)
            references = set(
                node.state_refs.values()
                if node.kind == "anchor" and node.step.state_timing == "after"
                else parent.state_refs.values()
            ) | {IDENTITY_TENSOR}
            unknown = sorted({edge.tensor for edge in node.edges} - references)
            if unknown:
                raise ValueError(
                    f"Model node {node.node_id!r} uses unknown tensor reference(s): "
                    f"{', '.join(unknown)}."
                )

        # Existing parents and strictly increasing child iterations already establish
        # ancestry and exclude cycles; repeated walks to the root are unnecessary.
