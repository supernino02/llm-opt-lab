"""Read recorded source artifacts, trusting the supplied run's consistency."""
from dataclasses import dataclass
from pathlib import Path
import json
import yaml

from src.pipelines.zeroth_order.config import ZOExperimentSpec
from src.pipelines.zeroth_order.catalog import load_evolution_strategies
from src.pipelines.zeroth_order.model_tree import ExperimentModelTree
from src.core.configuration import canonical_config_payload
from src.core.lora import GENERATED_ADAPTER_DIRNAME


@dataclass
class SourceRun:
    root: Path
    spec: ZOExperimentSpec
    tree: ExperimentModelTree
    selected: tuple[int, ...]
    transitions: dict
    adapter: Path | None
    stop: int

    def replay_settings(self):
        raw = canonical_config_payload(self.spec)
        return {
            "initialization_seed": self.spec.experiment.seed,
            "model": raw["model"],
            "strategy": {"name": self.spec.algorithm.name, "settings": raw["algorithm"]["configs"][self.spec.algorithm.name]},
            "replay_basis_size": (
                len(self.spec.algorithm.sampling.subspace.basis_seeds)
                or self.spec.algorithm.sampling.subspace.basis_size
            ),
            "tensors": raw["tensors"],
            "runtime": {key: raw["runtime"][key] for key in ("noise_generation", "deterministic")},
        }


def load_source(run_dir, *, start=0, stop=None, stride=1, prefer_saved_checkpoints=True):
    if run_dir is None:
        raise ValueError("source.run_dir is required")
    root = Path(run_dir).expanduser().resolve()
    registry = load_evolution_strategies()
    raw = yaml.safe_load((root / "config.yaml").read_text())
    spec = ZOExperimentSpec.model_validate(raw)
    recorded_base = None
    layout = None
    if (not spec.tensors.selection.unrestricted or spec.tensors.indexing != "identity"
            or spec.model.lora is not None):
        layout_path = root / "assets" / "tensor_layout.json"
        if not layout_path.is_file():
            raise ValueError("Selected/shared replay requires the source tensor layout manifest")
        document = json.loads(layout_path.read_text())
        layout = document["layout"]
        if (layout["selection"] != spec.tensors.selection.model_dump(mode="json")
                or layout["indexing"] != spec.tensors.indexing):
            raise ValueError("Source configuration and tensor layout disagree")
        recorded_base = document.get("base_model", {})
        pinned = recorded_base.get("path")
        if not pinned or not (Path(pinned) / "config.json").is_file():
            raise ValueError("Selected/shared replay requires the recorded original base model snapshot")
        if spec.tensors.selection.uses_percentages:
            base_config = json.loads((Path(pinned) / "config.json").read_text())
            layers = base_config.get("num_hidden_layers")
            resolved = spec.tensors.selection.resolve_depths(layers).model_dump(mode="json")
            if layout.get("num_hidden_layers") != layers or layout.get("resolved_selection") != resolved:
                raise ValueError("Source percentage depth resolution and base model disagree")
        spec = spec.model_copy(update={"model": spec.model.model_copy(update={"id": pinned})})
    tree = ExperimentModelTree.load(root)
    manifest = json.loads((root / "manifest.json").read_text())
    last = int(manifest["completed_iteration"])
    stop = last if stop is None else stop
    if stride < 1 or not 0 <= start <= stop <= last:
        raise ValueError("requested anchors exceed committed source trajectory")
    selected = tuple(range(start, stop + 1, stride))
    strategy = registry[spec.algorithm.name](**dict(spec.algorithm.configs[spec.algorithm.name]))
    if tree.state_schema and tree.state_schema != strategy.state_schema():
        raise ValueError("Recorded operator/state schema differs from the replay strategy")
    tree.node("anchor/0")
    transitions = {}
    populations = {}
    for node in tree.nodes:
        if node.kind == "perturbation":
            populations.setdefault(node.iteration, []).append(node)
    checkpoint_dirs = {}
    for directory in (root / "iterations").glob("iteration_*/checkpoint"):
        iteration = int(directory.parent.name.split("_")[-1])
        if iteration in checkpoint_dirs:
            raise ValueError(f"ambiguous source checkpoint directory at iteration {iteration}")
        checkpoint_dirs[iteration] = directory
    for iteration in range(1, selected[-1] + 1):
        node = tree.node(tree.anchor_id(iteration))
        parent = tree.node(tree.anchor_id(iteration - 1))
        if node.parent != parent.node_id:
            raise ValueError(f"non-contiguous source anchor {iteration}")
        # Source RunStore uses a width based on the full run length.
        checkpoint = checkpoint_dirs.get(
            iteration, root / "iterations" / f"iteration_{iteration:03d}" / "checkpoint"
        )
        paths = {}
        for component in ("model", "optimizer"):
            path = checkpoint / f"{component}.pt"
            paths[component] = str(path) if prefer_saved_checkpoints and path.is_file() else None
        emergency = checkpoint / "emergency.json"
        if emergency.is_file() and not spec.tensors.anchor_model:
            if not json.loads(emergency.read_text())["reused_existing_payload"]:
                # The emergency unwind can return approximately from a candidate.
                # Such weights are not the committed anchor recorded in the tree.
                paths["model"] = None
        updated = tuple(name for name, ref in node.state_refs.items() if ref != parent.state_refs[name])
        cached = None
        if updated and (paths["optimizer"] is None or paths["model"] is None):
            path = checkpoint / "cached_state.json"
            cached = json.loads(path.read_text())
            if set(cached["updated_state_variables"]) != set(updated):
                raise ValueError(f"cached optimizer state does not match tree at anchor {iteration}")
        population = sorted(populations.get(iteration, ()), key=lambda n: n.key)
        if cached is not None:
            expected_tensor = parent.state_refs.get(strategy.exploration_scale, "identity")
            for member in population:
                if member.parent != parent.node_id or any(e.tensor != expected_tensor or e.inverse for e in member.edges):
                    raise ValueError("source population does not match the optimizer exploration scale")
        transitions[iteration] = {
            "step": tree.perturbation_step(node),
            "members": [(n.key, {e.seed: e.scalar for e in n.edges}) for n in population],
            "cached": cached,
            "execution": tree.execution_chain(node.node_id) if node.execution is not None else None,
            "cached_path": str(checkpoint / "cached_state.json"),
            "state_refs": dict(node.state_refs),
            "updated": updated,
            **paths,
        }
    adapter = None
    if spec.model.lora is not None:
        if recorded_base is not None:
            pinned_adapter = recorded_base.get("adapter_path")
            adapter = (root / pinned_adapter).resolve() if pinned_adapter else None
            if adapter is None or not (adapter / "adapter_config.json").is_file():
                raise ValueError("Selected/shared replay requires the recorded original LoRA adapter")
        elif spec.model.lora.path is not None:
            adapter = (root / spec.model.lora.path).resolve()
        else:
            adapter = root / "assets" / GENERATED_ADAPTER_DIRNAME
            if not adapter.exists():
                # Retain the recorded initialization, never regenerate a random adapter.
                raise ValueError(f"source generated LoRA initialization is missing: {adapter}")
        if layout is not None:
            from src.core.lora.selection import read_adapter_scope
            base_config = json.loads((Path(spec.model.id) / "config.json").read_text())
            if list(read_adapter_scope(adapter, base_config)) != layout.get("adapter_scope"):
                raise ValueError("Source adapter coverage and tensor layout disagree")
    return SourceRun(root, spec, tree, selected, transitions, adapter, stop)
