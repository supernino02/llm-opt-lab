import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np
import ray

from src.core.data.batching import BatchedDataset
from src.core.evaluation.evaluator import Evaluator
from src.core.run.checkpointing import CheckpointManager
from src.core.run.telemetry import Logger
from src.core.seeding import draw_seed, draw_unique_seeds
from src.pipelines.zeroth_order.evaluation_runner import EvaluationRunner
from src.pipelines.zeroth_order.metrics import zo_iteration_result
from src.pipelines.zeroth_order.model_tree import ExperimentModelTree, ModelNode
from src.pipelines.zeroth_order.perturbation import PerturbationExecutor
from src.pipelines.zeroth_order.profiler import create_profiler
from src.pipelines.zeroth_order.runtime.inference import InferenceEngine
from src.pipelines.zeroth_order.sampling import Perturbation, PerturbationStep, PopulationMember, Sampler
from src.pipelines.zeroth_order.strategies import EvolutionStrategy


@dataclass
class _EngineGroupCursor:
    """Claims whole scheduling groups, then serves their members consecutively."""

    group_iterator: Any
    current_group: tuple = ()
    index: int = 0

    def next(self) -> PopulationMember:
        if self.index >= len(self.current_group):
            self.current_group = next(self.group_iterator)
            self.index = 0
        member = self.current_group[self.index]
        self.index += 1
        return member


@dataclass(frozen=True)
class _PopulationPlan:
    """Immutable perturbations and engine cursors for one iteration."""

    step_index: int
    perturbations: tuple
    model_node_ids: tuple
    perturb_cursors: tuple
    data_seed: int
    training_batches: tuple

    @property
    def perturbation_keys(self) -> tuple:
        return tuple(member.key for member in self.perturbations)

    def node_for_key(self, key: int) -> str:
        for member, node_id in zip(self.perturbations, self.model_node_ids):
            if member.key == int(key):
                return node_id
        raise KeyError(f"Population plan has no perturbation key {key!r}.")


class ZOTrainer:
    """Coordinates population perturbation, inference, evaluation, and ZO updates."""

    def __init__(
        self,
        global_seed: int,
        data_handler: BatchedDataset,
        evaluator: Evaluator,
        inference_engine: InferenceEngine,
        perturbation_executor: PerturbationExecutor,
        evolution_strategy: EvolutionStrategy,
        ckpt_manager: CheckpointManager,
        population_size: int,
        sampler: Sampler,
        model_tree: ExperimentModelTree,
        profile_mode: str = "no",
        training_batch_interval: int = 0,
        validation_interval: int = 0,
        validation_max_samples: int = -1,
        validation_seed: Optional[int] = None,
        deterministic: bool = True,
        env_manager=None,
        trained_parameters_interval: int = 0,
        state_histogram_interval: int = 0,
        state_histogram_intervals: dict[str, int] | None = None,
        step_interval: int = 0,
    ):
        initialization_started = time.perf_counter()
        self.data = data_handler
        self.evaluator = evaluator
        self.engine = inference_engine
        self.anchor_model = bool(getattr(inference_engine, "anchor_model", False))
        self.perturbation = perturbation_executor
        self.strategy = evolution_strategy
        if not isinstance(model_tree, ExperimentModelTree):
            raise TypeError("model_tree must be an ExperimentModelTree.")
        self.model_tree = model_tree
        self.ckpt_manager = ckpt_manager
        self.population_size = population_size
        if not isinstance(sampler, Sampler):
            raise TypeError("sampler must implement the ZO Sampler contract.")
        self.sampler = sampler
        self.deterministic = bool(deterministic)
        self.global_seed = global_seed
        # Resolved once: an unprofiled run holds an inert profiler instead of a
        # flag every call site would have to test.
        self.profiler = create_profiler(
            enabled=profile_mode != "no",
            verbose=profile_mode == "verbose",
        )
        self.trained_parameters_interval = trained_parameters_interval
        self.step_interval = step_interval
        self.state_histogram_interval = state_histogram_interval
        self.state_histogram_intervals = dict(state_histogram_intervals or {})
        self.training_batch_interval = int(training_batch_interval)
        self.validation_interval = int(validation_interval)
        self.validation_max_samples = validation_max_samples
        self.validation_seed = (
            global_seed if validation_seed is None else int(validation_seed)
        )
        self.env_manager = env_manager
        self.evaluation_runner = EvaluationRunner(
            data_handler,
            evaluator,
            inference_engine,
            inference_callback=self._record_inference,
        )
        self.training_seeds_rng = np.random.default_rng(global_seed)
        self.current_iteration = 1
        self.total_perturbations_explored = 0
        self._iteration_perturbations_explored = 0
        self._engine_nodes = [self.model_tree.root] * len(self.engine.engines)
        self._engine_executions = list(self._engine_nodes)
        preload_started = time.perf_counter()
        preloaded_workers = self.evaluator.preload()
        Logger.info(
            "(%.2fs) Preloaded %d evaluator worker process(es) before ZO timing.",
            time.perf_counter() - preload_started,
            preloaded_workers,
        )
        Logger.info(
            "(%.2fs) Trainer initialized at iteration %d with global seed %d.",
            time.perf_counter() - initialization_started,
            self.current_iteration,
            global_seed,
        )

    def _record_inference(self, engine_idx, phase: str, outputs, actor_duration) -> None:
        """Adapts shared evaluation events to the trainer's profiler."""
        if engine_idx is None:
            return
        self.profiler.record_engine_duration(engine_idx, phase, actor_duration)
        if phase.endswith("generation"):
            scope = (
                "validation"
                if phase.startswith("validation_")
                else "training_batch"
                if phase.startswith("train_")
                else "perturbations"
            )
            self.profiler.record_generation(
                engine_idx,
                outputs,
                scope=scope,
            )

    def _start_perturbation_on_engine(
        self,
        engine,
        engine_idx: int,
        perturbation: PopulationMember,
        plan: _PopulationPlan,
        inflight_gpu: dict,
    ) -> None:
        minibatches = iter(plan.training_batches)
        try:
            indices, prompts, targets = next(minibatches)
        except StopIteration as exc:
            raise ValueError("The selected iteration batch is empty.") from exc

        if self.anchor_model:
            self._restore_engine_anchor(
                engine_idx, self.model_tree.anchor_id(self.current_iteration - 1)
            )
        with self.profiler.engine_phase(engine_idx, "parameter_prepare"):
            target_node = plan.node_for_key(perturbation.key)
            transaction = self.model_tree.transaction(
                self._engine_nodes[engine_idx],
                target_node,
            )
            self.perturbation.load_transaction(engine, transaction)
            self._record_engine_move(engine_idx, transaction)
            self.model_tree.attach_execution(target_node, self._engine_executions[engine_idx])
            self._engine_nodes[engine_idx] = target_node
        self.profiler.record_optimizer_unit(engine_idx)
        perturbation_key = perturbation.key
        runtime = self.evaluation_runner.dispatch_batch(
            engine,
            perturbation_key,
            (indices, prompts, targets),
            engine_index=engine_idx,
        )

        inflight_gpu[runtime.generation_future] = {
            "engine": engine,
            "engine_idx": engine_idx,
            "perturbation_key": perturbation_key,
            "minibatches": minibatches,
            "runtime": runtime,
        }

    def _prepare_population_plan(self, iteration_seed: int) -> _PopulationPlan:
        step_index = self.current_iteration
        # Assert every engine still holds the committed model before sampling candidates.
        source_anchor = self.model_tree.anchor_id(step_index - 1)
        if any(node_id != source_anchor for node_id in self._engine_nodes):
            raise RuntimeError(
                "A perturbation iteration must start with every engine at its anchor."
            )
        self.perturbation.refresh_state(source_anchor)
        self.profiler.start_iteration(
            iteration=step_index,
            iteration_seed=iteration_seed,
            num_engines=len(self.engine.engines),
        )
        self._iteration_perturbations_explored = 0
        rng = np.random.default_rng(iteration_seed)
        perturbations = self.sampler.sample(rng, iteration_seed, self.population_size)
        if tuple(member.key for member in perturbations) != tuple(
            sorted(member.key for member in perturbations)
        ):
            raise RuntimeError("A sampler must emit perturbation keys in ascending order.")
        # Anchor restoration makes every candidate independent of its predecessor.
        perturb_groups = (
            tuple((member,) for member in perturbations)
            if self.anchor_model
            else self.sampler.groups(perturbations)
        )
        if tuple(member for group in perturb_groups for member in group) != perturbations:
            raise RuntimeError(
                "Sampler groups must contain every perturbation once in population order."
            )
        if self.deterministic:
            group_iterators = tuple(
                iter(perturb_groups[engine_idx::len(self.engine.engines)])
                for engine_idx in range(len(self.engine.engines))
            )
        else:
            shared_iterator = iter(perturb_groups)
            group_iterators = (shared_iterator,) * len(self.engine.engines)
        perturb_cursors = tuple(
            _EngineGroupCursor(group_iterator)
            for group_iterator in group_iterators
        )
        data_seed = draw_seed(rng)
        training_batches = tuple(
            self.data.get_iteration_batches(
                seed=data_seed,
                order_by_prompt_length=True,
            )
        )
        if not training_batches:
            raise ValueError("The selected iteration batch is empty.")
        model_nodes = self.model_tree.add_perturbations(
            iteration=step_index,
            parent=source_anchor,
            population=perturbations,
            scale=self.strategy.exploration_scale,
        )
        return _PopulationPlan(
            step_index=step_index,
            perturbations=perturbations,
            model_node_ids=tuple(node.node_id for node in model_nodes),
            perturb_cursors=perturb_cursors,
            data_seed=data_seed,
            training_batches=training_batches,
        )

    def _start_next_perturbation(
        self,
        engine,
        engine_idx: int,
        plan: _PopulationPlan,
        inflight_gpu: dict,
    ) -> bool:
        try:
            perturbation = plan.perturb_cursors[engine_idx].next()
        except StopIteration:
            return False
        self._start_perturbation_on_engine(
            engine,
            engine_idx,
            perturbation,
            plan,
            inflight_gpu,
        )
        self.total_perturbations_explored += 1
        self._iteration_perturbations_explored += 1
        Logger.log_live({
            "iteration": int(plan.step_index),
            "debug/perturbations_explored_total": self.total_perturbations_explored,
            "debug/perturbations_explored_iteration": (
                self._iteration_perturbations_explored
            ),
        })
        return True

    def _continue_perturbation_minibatches(
        self,
        metadata: dict,
        inflight_gpu: dict,
    ) -> bool:
        try:
            indices, prompts, targets = next(metadata["minibatches"])
        except StopIteration:
            return False
        runtime = self.evaluation_runner.dispatch_batch(
            metadata["engine"],
            metadata["perturbation_key"],
            (indices, prompts, targets),
            engine_index=metadata["engine_idx"],
        )
        inflight_gpu[runtime.generation_future] = {
            **metadata,
            "runtime": runtime,
        }
        return True

    def _handle_completed_generation(
        self,
        metadata: dict,
        plan: _PopulationPlan,
        inflight_gpu: dict,
        evaluation_handles: dict,
    ) -> None:
        perturbation_key = metadata["perturbation_key"]
        future_map = self.evaluation_runner.evaluate_dispatched(metadata["runtime"])
        evaluation_handles[perturbation_key].append(future_map)
        if self._continue_perturbation_minibatches(metadata, inflight_gpu):
            return

        # One candidate owns one cache scope spanning all of its minibatches. The
        # final generation and optional prompt-logprob request have completed here,
        # so clear the scope before this engine restores or perturbs its weights.
        self.engine.reset_prefix_caches([metadata["engine"]])
        engine_idx = metadata["engine_idx"]
        self._start_next_perturbation(
            metadata["engine"],
            engine_idx,
            plan,
            inflight_gpu,
        )

    def _run_population_pipeline(self, plan: _PopulationPlan) -> dict:
        inflight_gpu = {}
        evaluation_handles = {key: [] for key in plan.perturbation_keys}
        with self.profiler.phase("inference_pipeline"):
            for engine_idx, engine in enumerate(self.engine.engines):
                if not self._start_next_perturbation(
                    engine,
                    engine_idx,
                    plan,
                    inflight_gpu,
                ):
                    break

            while inflight_gpu:
                completed, _ = ray.wait(list(inflight_gpu), num_returns=1)
                metadata = inflight_gpu.pop(completed[0])
                self._handle_completed_generation(
                    metadata,
                    plan,
                    inflight_gpu,
                    evaluation_handles,
                )
        return evaluation_handles

    def _aggregate_population_metrics(
        self,
        plan: _PopulationPlan,
        evaluation_handles: dict,
    ) -> dict:
        with self.profiler.phase("evaluation_wait"):
            metrics_by_perturb = {
                seed: self.evaluation_runner.aggregate(
                    minibatch_handles=handles,
                    model_seed=seed,
                    iteration_seed=plan.data_seed,
                )
                for seed, handles in evaluation_handles.items()
            }
        if any(not handles for handles in evaluation_handles.values()):
            raise RuntimeError("At least one perturbation completed without evaluation results.")
        failure_count = sum(
            metrics.get("evaluation_failure_count", 0)
            for metrics in metrics_by_perturb.values()
        )
        if failure_count:
            rollout_count = sum(
                metrics.get("evaluation_rollout_count", 0)
                for metrics in metrics_by_perturb.values()
            )
            Logger.warning(
                "Evaluation produced %d failed prompt-rollouts out of %d across %d perturbations; ",
                failure_count,
                rollout_count,
                len(metrics_by_perturb),
            )
        return metrics_by_perturb

    def _record_engine_move(self, engine_idx, transaction):
        self._engine_executions[engine_idx] = self.model_tree.record_execution(
            self._engine_executions[engine_idx], engine_idx, transaction.execution_operation(self.perturbation.chunk_size))

    def _restore_engine_anchor(self, engine_idx: int, target_node: str) -> None:
        with self.profiler.engine_phase(engine_idx, "anchor_restore"):
            self.perturbation.restore_anchor(self.engine.engines[engine_idx], target_node)
        self._engine_nodes[engine_idx] = target_node
        self._engine_executions[engine_idx] = target_node

    def _move_engine_to_node(self, engine_idx: int, target_node: str) -> None:
        source_node = self._engine_nodes[engine_idx]
        if source_node == target_node:
            return
        transaction = self.model_tree.transaction(source_node, target_node)
        self.perturbation.load_transaction(
            self.engine.engines[engine_idx],
            transaction,
        )
        self._record_engine_move(engine_idx, transaction)
        self._engine_nodes[engine_idx] = target_node

    def _move_all_engines_to_node(self, target_node: str) -> None:
        moves = []
        moved_indices = []
        for engine_idx, (engine, source_node) in enumerate(
            zip(self.engine.engines, self._engine_nodes)
        ):
            if source_node == target_node:
                continue
            moves.append((engine, self.model_tree.transaction(source_node, target_node)))
            moved_indices.append(engine_idx)
        if not moves:
            return
        self.perturbation.load_transactions(moves)
        for engine_idx, (_, transaction) in zip(moved_indices, moves):
            self._record_engine_move(engine_idx, transaction)
            self._engine_nodes[engine_idx] = target_node

    def _apply_update_and_commit(
        self,
        metrics_by_perturb: dict,
        perturbations: tuple[PopulationMember, ...],
        source_iteration: int,
    ) -> tuple[float, dict, ModelNode]:
        with self.profiler.phase("model_update"):
            source_anchor = self.model_tree.anchor_id(source_iteration)
            if self.anchor_model:
                # This restore is outside inference_pipeline; model_update owns its time.
                self.perturbation.restore_anchor(self.engine.engines[0], source_anchor)
                self._engine_nodes[0] = source_anchor
                self._engine_executions[0] = source_anchor
            else:
                self._move_engine_to_node(0, source_anchor)
            update_record = self.perturbation.apply_update(
                self.engine.engines[0],
                metrics_by_perturb,
                perturbations,
                source_iteration,
                **({"collect_step_statistics": True}
                   if self.step_interval > 0 and (source_iteration + 1) % self.step_interval == 0
                   else {}),
            )
        required = {
            "model_perturbation",
            "prepared",
            "weights",
            "updated_state_variables",
        }
        if not required <= set(update_record) <= required | {"step_statistics"}:
            raise ValueError(
                "Worker update record must contain model_perturbation, prepared, weights, "
                "and updated_state_variables."
            )
        model_perturbation = Perturbation.from_document(
            update_record["model_perturbation"]
        )
        if len(model_perturbation) != 1:
            raise ValueError("One training iteration must produce one model transition.")
        anchor_node = self.model_tree.build_anchor(
            model_perturbation.steps[0],
            updated_state_variables=update_record["updated_state_variables"],
        )
        execution = self.model_tree.record_execution(
            self._engine_executions[0], 0,
            {"kind": "evolution_update", "iteration": source_iteration + 1, "chunk_size": self.perturbation.chunk_size})
        anchor_node = replace(anchor_node, execution=execution)
        # Publish the updated model to every other engine before anything reads it.
        with self.profiler.phase("broadcast"):
            self.perturbation.broadcast_all_weights(
                source_engine_idx=0,
                target_iteration=source_iteration + 1,
                target_node=anchor_node.node_id,
                state_refs=dict(anchor_node.state_refs),
            )
            if self.anchor_model:
                self.perturbation.refresh_anchors(anchor_node.node_id)
        self._engine_nodes = [anchor_node.node_id] * len(self.engine.engines)
        self._engine_executions = list(self._engine_nodes)

        rewards = [metrics.get("avg_reward", 0.0) for metrics in metrics_by_perturb.values()]
        mean_reward = float(np.mean(rewards))
        return mean_reward, update_record, anchor_node

    def _record_update_inputs(
        self,
        iteration: int,
        metrics_by_perturb: dict,
        perturbations: tuple[PopulationMember, ...],
        update_record: dict,
        anchor_node: ModelNode,
    ) -> None:
        """Record controller-owned update inputs without worker RPC or GPU work."""
        perturbation_by_key = {int(item.key): item for item in perturbations}
        if set(perturbation_by_key) != {int(key) for key in metrics_by_perturb}:
            raise ValueError("Perturbation sources and metrics must have identical keys.")
        advantages = {
            int(key): float(value)
            for key, value in update_record["prepared"]["advantages"].items()
        }
        if set(advantages) != set(perturbation_by_key):
            raise ValueError("Strategy advantages and perturbations must have identical keys.")
        population = []
        for index, (seed, metrics) in enumerate(metrics_by_perturb.items()):
            node = self.model_tree.node(
                self.model_tree.perturbation_id(iteration, index)
            )
            member = perturbation_by_key[int(seed)]
            if node.key != member.key:
                raise ValueError("Tree population order does not match evaluated perturbations.")
            node_terms = {edge.seed: edge.scalar for edge in node.edges}
            if node_terms != dict(member.terms):
                raise ValueError("Tree perturbation edges do not match the sampled member.")
            population.append({
                "population_index": index,
                "key": int(seed),
                "absolute_reward": float(metrics.get("avg_reward", 0.0)),
                "advantage": advantages[int(seed)],
                "node_id": node.node_id,
                "parent": node.parent,
                "terms": {
                    int(basis_seed): float(coefficient)
                    for basis_seed, coefficient in node_terms.items()
                },
            })
        Logger.add(
            "perturbation_sources",
            {
                "iteration": int(iteration),
                "anchor_model": self.anchor_model,
                "candidate_origin": "committed_anchor" if self.anchor_model else "previous_candidate",
                "population": population,
            },
        )
        self.ckpt_manager.write_cached_state(
            iteration,
            {
                "prepared": update_record["prepared"],
                "weights": update_record["weights"],
                "updated_state_variables": update_record["updated_state_variables"],
            },
        )
        projected = Perturbation.single(
            self.model_tree.perturbation_step(anchor_node)
        ).to_document()
        self.ckpt_manager.write_model_perturbation(
            iteration,
            projected,
        )
        self.model_tree.add_node(anchor_node)

    def _save_checkpoint_payload(self, model_path, optimizer_path) -> None:
        engine = self.engine.engines[0]
        ray.get(engine.collective_rpc.remote(
            "save_zo_checkpoint",
            args=(
                None if model_path is None else str(model_path),
                None if optimizer_path is None else str(optimizer_path),
            ),
        ))

    def _collect_state_statistics(self, iteration: int) -> dict | None:
        """Inspect scalars every iteration and tensor diagnostics on their own schedules."""
        def due(interval: int) -> bool:
            return interval > 0 and iteration % interval == 0

        histogram_variables = [
            variable.name for variable in self.strategy.state_spec
            if due(self.state_histogram_intervals.get(
                variable.name, self.state_histogram_interval
            ))
        ]
        with self.profiler.phase("state_statistics"):
            try:
                return self.perturbation.collect_state_statistics(
                    self.engine.engines[0],
                    self.model_tree.anchor_id(iteration),
                    include_parameters=due(self.trained_parameters_interval),
                    histogram_variables=histogram_variables,
                )
            except Exception as exc:
                Logger.warning(
                    "Skipping state statistics at iteration %d: %s.", iteration, exc
                )
                return None

    def _latest_committed_anchor(self) -> ModelNode:
        return max(
            (node for node in self.model_tree.nodes if node.kind == "anchor"),
            key=lambda node: node.iteration,
        )

    def _save_emergency_checkpoint(self, reason: str) -> None:
        if not self.ckpt_manager.enabled or not self.engine.engines:
            return
        engine = self.engine.engines[0]
        self.engine.cancel_pending_generations()
        # This queued actor call is also a barrier: it runs only after a cancelled
        # generation has aborted its vLLM requests and released the actor.
        self.engine.reset_prefix_caches([engine])
        anchor = self._latest_committed_anchor()
        actual_node = self.perturbation.get_current_model_node(engine)
        if self.anchor_model:
            self.perturbation.restore_anchor(engine, anchor.node_id)
        elif actual_node != anchor.node_id:
            self.perturbation.load_transaction(
                engine,
                self.model_tree.transaction(actual_node, anchor.node_id),
            )
        self._engine_nodes[0] = anchor.node_id
        if self.perturbation.get_current_model_node(engine) != anchor.node_id:
            raise RuntimeError("Engine 0 did not reach the latest committed anchor.")
        self.ckpt_manager.process_emergency(
            iteration=anchor.iteration,
            reason=reason,
            save_payload=self._save_checkpoint_payload,
        )

    def _run_post_update_evaluations(
        self,
        plan: _PopulationPlan,
        completed_iteration: int,
        *,
        force_monitor: bool = False,
    ):
        training_due = bool(
            self.training_batch_interval
            and completed_iteration % self.training_batch_interval == 0
        ) or (
            force_monitor
            and self.ckpt_manager.monitor == "training_batch.reward_mean"
        )
        validation_due = bool(
            self.validation_interval
            and completed_iteration % self.validation_interval == 0
        ) or (
            force_monitor
            and self.ckpt_manager.monitor == "validation.reward_mean"
        )
        if training_due or validation_due:
            self._move_all_engines_to_node(
                self.model_tree.anchor_id(completed_iteration)
            )
        train_metrics = None
        validation_metrics = None
        if training_due:
            with self.profiler.phase("train_evaluation"):
                train_metrics = self.evaluation_runner.run_batches(
                    iter(plan.training_batches),
                    split="training_batch",
                    seed=plan.data_seed,
                    phase_prefix="train_",
                )
        if validation_due:
            with self.profiler.phase("validation_evaluation"):
                validation_metrics = self.evaluation_runner.run(
                    split="validation",
                    max_samples=self.validation_max_samples,
                    seed=self.validation_seed,
                )
        return train_metrics, validation_metrics

    def _step(self, iteration_seed: int, *, final: bool = False) -> None:
        plan = self._prepare_population_plan(iteration_seed)
        evaluation_handles = self._run_population_pipeline(plan)
        metrics_by_perturb = self._aggregate_population_metrics(
            plan,
            evaluation_handles,
        )
        termination_scope = (
            self.env_manager.defer_termination()
            if self.env_manager is not None
            else nullcontext()
        )
        with termination_scope:
            _, update_record, anchor_node = self._apply_update_and_commit(
                metrics_by_perturb,
                plan.perturbations,
                plan.step_index - 1,
            )
            self._record_update_inputs(
                plan.step_index,
                metrics_by_perturb,
                plan.perturbations,
                update_record,
                anchor_node,
            )
        completed_iteration = self.current_iteration
        train_metrics, validation_metrics = self._run_post_update_evaluations(
            plan,
            completed_iteration,
            force_monitor=final and self.ckpt_manager.enabled,
        )
        state_statistics = self._collect_state_statistics(completed_iteration)
        score = None
        if self.ckpt_manager.monitor == "validation.reward_mean" and validation_metrics:
            score = float(validation_metrics.get("avg_reward", 0.0))
        elif self.ckpt_manager.monitor == "training_batch.reward_mean" and train_metrics:
            score = float(train_metrics.get("avg_reward", 0.0))
        with self.profiler.phase("checkpoint"):
            self.ckpt_manager.process_iteration(
                iteration=completed_iteration,
                score=score,
                save_payload=self._save_checkpoint_payload,
                final=final,
            )
        profile_result = self.profiler.finalize()
        result = zo_iteration_result(
            iteration=completed_iteration,
            population=metrics_by_perturb,
            advantages=update_record["prepared"]["advantages"],
            state_statistics=state_statistics,
            step_statistics=update_record.get("step_statistics"),
            training_batch=train_metrics,
            validation=validation_metrics,
            profile=profile_result,
        )
        result = replace(
            result,
            metrics={
                **result.metrics,
                "debug/perturbations_explored_total": float(
                    self.total_perturbations_explored
                ),
                "debug/perturbations_explored_iteration": float(
                    self._iteration_perturbations_explored
                ),
            },
        )
        Logger.log_iteration(result)
        Logger.flush(completed_iteration)
        self.current_iteration += 1

    def _evaluate_before_training(self) -> None:
        """Score validation and an equally sized train sample as iteration 0."""
        # No population exists yet, so this idempotent move only asserts the root anchor.
        self._move_all_engines_to_node(self.model_tree.anchor_id(0))
        with self.profiler.phase("validation_evaluation"):
            validation_metrics = self.evaluation_runner.run(
                split="validation",
                max_samples=self.validation_max_samples,
                seed=self.validation_seed,
            )
        with self.profiler.phase("train_evaluation"):
            training_metrics = self.evaluation_runner.run(
                split="train",
                max_samples=validation_metrics["evaluation_sample_count"],
                seed=self.validation_seed,
            )
        Logger.log_iteration(
            zo_iteration_result(
                iteration=0,
                population={},
                training_batch=training_metrics,
                validation=validation_metrics,
                state_statistics=self._collect_state_statistics(0),
            )
        )
        Logger.flush(0)

    def train(self, num_iterations: int) -> None:
        try:
            if self.validation_interval or num_iterations == 0:
                self._evaluate_before_training()
            else:
                statistics = self._collect_state_statistics(0)
                if statistics is not None:
                    Logger.log_iteration(zo_iteration_result(
                        iteration=0, population={}, state_statistics=statistics,
                    ))
                    Logger.flush(0)
            iteration_seeds = draw_unique_seeds(
                self.training_seeds_rng,
                num_iterations,
            )
            for index, iteration_seed in enumerate(iteration_seeds):
                self._step(iteration_seed, final=index == num_iterations - 1)
        except Exception:
            Logger.discard()
            Logger.exception("Training terminated after an unrecoverable error.")
            raise
        finally:
            active_failure = sys.exc_info()[0] is not None
            if active_failure:
                try:
                    failure = sys.exc_info()[1]
                    self._save_emergency_checkpoint(type(failure).__name__)
                except Exception:
                    Logger.exception(
                        "The latest committed ZO anchor did not checkpoint cleanly."
                    )
            try:
                self.model_tree.finalize()
            except Exception:
                Logger.exception("The ZO model tree did not flush cleanly.")
                if not active_failure:
                    raise
