"""Streaming ZO execution over logical state blocks and their physical uses."""
from dataclasses import replace

import torch

from src.pipelines.zeroth_order.blocks import iter_blocks
from src.pipelines.zeroth_order.model_tree import IDENTITY_TENSOR
from src.pipelines.zeroth_order.operators import OperatorContext, OperatorReference
from src.pipelines.zeroth_order.runtime.preview import OwnerStateBackup, block_state_views, preserve_rng
from src.pipelines.zeroth_order.state_values import validate_like
from src.pipelines.zeroth_order.strategies import EvolutionState, OptimizerChunkContext, StateScope


class BlockExecutionMixin:
    def _execution_blocks(self, chunk_size):
        return iter_blocks(self._tensor_layout(), chunk_size, getattr(self, "_zo_strategy", None))

    def _use_view(self, use):
        tensor = self._tensor_layout().tensors[use.tensor_index].tensor
        if use.start == 0 and use.count == tensor.numel():
            return tensor
        return tensor.view(-1).narrow(0, use.start, use.count)

    def _block_context(self, block, state=None, use=None):
        use = use or block.representative
        theta = self._use_view(use)
        strategy = getattr(self, "_zo_strategy", None)
        values = (self._state_chunk(strategy, state or self._zo_state,
                                   use.tensor_index, block.start, theta)
                  if strategy is not None else EvolutionState({}))
        return OptimizerChunkContext(
            theta, values,
            use.tensor_index, block.start, self._zo_buffer_dtype,
            owner=block.owner, block_index=block.index,
        )

    def _operator_direction(self, direction, scale, context):
        reference = OperatorReference.parse(scale)
        if reference.name is None:
            return direction
        operator = self._zo_strategy.scale_operator(reference.name)
        if operator is None:
            raise ValueError(f"State {reference.name!r} has no declared operator adapter")
        op_context = OperatorContext(context.start, direction.numel(), context.block_index)
        value = getattr(context.state, reference.name)
        return operator.apply(value, op_context, direction, reference.inverse)

    def _state_direction(self, name, coefficient, context, *, value=None, noise_for_seed=None):
        operator = self._zo_strategy.declared_variable(name).operator
        op_context = OperatorContext(context.start, context.theta.numel(), context.block_index)
        value = getattr(context.state, name) if value is None else value
        if callable(getattr(operator, "direction_from_seeds", None)):
            if noise_for_seed is None:
                raise ValueError("A seeded state direction requires a streaming noise source")
            value = operator.direction_from_seeds(value, op_context, noise_for_seed)
        elif callable(getattr(operator, "direction", None)):
            value = operator.direction(value, op_context)
        else:
            raise ValueError(f"State {name!r} does not declare a stored direction")
        result = value * coefficient
        if not getattr(operator, "preserve_direction_dtype", False):
            result = result.to(context.buffer_dtype)
        return result.view(context.theta.shape)

    def _state_direction_operation(self):
        """Keep one PRNG stream per seed and state reference across all chunks."""
        generators = {}

        def direction(name, coefficient, context, *, value=None, stream_key=None):
            def noise_for_seed(seed):
                key = (name if stream_key is None else stream_key, seed)
                if key not in generators:
                    generators[key] = self._noise_generator(seed)
                return self._noise_for_chunk(context.theta, generators[key])
            return self._state_direction(name, coefficient, context, value=value,
                                         noise_for_seed=noise_for_seed)
        return direction

    def _apply_chunk_operations(self, operations, chunk_size):
        with torch.inference_mode():
            for block in self._execution_blocks(chunk_size):
                for operation in operations:
                    operation(block)
            for operation in operations:
                finish = getattr(operation, "finish", None)
                if finish is not None:
                    finish()

    def _apply_evolution_update(self, update, population, chunk_size, *, observer=None):
        self._apply_chunk_operations([
            self._evolution_chunk_operation(update, population, observer=observer)
        ], chunk_size)

    def _preview_evolution_update(self, update, population, chunk_size, observer):
        """Run normal hooks with device-local rollback, without model writes."""
        with torch.inference_mode(), preserve_rng(self._zo_device()):
            operation = self._evolution_chunk_operation(
                update, population, observer=observer, commit_model=False)
            backup, owner, values = None, None, None
            block_local = False
            names = () if update.optimizer is None else update.optimizer.updated_state_variables
            try:
                for block in self._execution_blocks(chunk_size):
                    if owner != block.owner:
                        # end_owner must run before restoring the previous owner.
                        operation.finish_owner()
                        if backup is not None:
                            backup.restore()
                            backup = None
                        owner = block.owner
                        if names:
                            values = {
                                name: self._zo_state.slots[name][owner] for name in names
                            }
                            shape = self._tensor_layout().tensors[block.representative.tensor_index].shape
                            # A global layout stores only one shared coordinate block.
                            if self._tensor_layout().indexing == "global":
                                shape = (self._tensor_layout().stored_elements,)
                            block_local = (
                                update.optimizer.update_boundary == "block"
                                and block_state_views(values, shape, block.start, block.width) is not None
                            )
                            if not block_local:
                                backup = OwnerStateBackup(values)
                    if block_local:
                        backup = OwnerStateBackup(block_state_views(values, shape, block.start, block.width))
                    operation(block)
                    if block_local:
                        backup.restore()
                        backup = None
                operation.finish_owner()
            finally:
                if backup is not None:
                    backup.restore()
            # Global replacements, model cursors, and state references are only
            # committed by the real pass. Do not call operation.finish() here.

    def _evolution_chunk_operation(self, update, population, *, observer=None, commit_model=True):
        optimizer, step = update.optimizer, update.model
        stored_direction = self._state_direction_operation()
        global_direction = (step.state_timing == "after"
                            and step.scale_variable in update.global_replacements)
        if global_direction:
            if optimizer is not None or step.state_coefficient is None:
                raise ValueError("A replaced global direction requires a stored step without a block optimizer")
        elif step.state_timing == "after":
            if (optimizer is None or optimizer.update_boundary != "block"
                    or self._tensor_layout().indexing != "identity"):
                raise ValueError("After-state model steps require an identity layout and a block optimizer")
            if step.scale_variable not in optimizer.updated_state_variables:
                raise ValueError("After-state model operator must be updated by the block optimizer")
            if step.scale_variable in update.global_replacements:
                raise ValueError("After-state model steps cannot use deferred global replacements")
        if optimizer is not None:
            if population is None:
                raise ValueError("An optimizer update requires its source population")
            if self._tensor_layout().indexing != "identity" and not optimizer.supports_coordinate_sharing:
                raise ValueError("Optimizer hooks must explicitly support coordinate sharing")
            if optimizer.update_boundary not in ("block", "owner"):
                raise ValueError("Optimizer update_boundary must be block or owner")
            for name in optimizer.updated_state_variables:
                if self._zo_strategy.declared_variable(name).scope is not StateScope.PER_TENSOR:
                    raise ValueError("Streaming updates must use tensor-owned state; use global_replacements for global state")
        for name, value in update.global_replacements.items():
            if self._zo_strategy.declared_variable(name).scope is not StateScope.GLOBAL:
                raise ValueError(f"Global replacement refers to tensor-owned state {name}")
            validate_like(value, self._zo_state.slots[name], name)
        members = population.members if optimizer is not None and optimizer.requires_memberwise_noise else ()
        if optimizer is not None and set(optimizer.weights) != {m.key for m in members}:
            raise ValueError("Optimizer weights and population keys must match")
        seeds = sorted(set(step.terms).union(*(set(m.terms) for m in members)))
        generators = {seed: self._noise_generator(seed) for seed in seeds}
        owner_context, owner_scratch = None, None

        def model_direction(context, value):
            if observer is not None:
                observer(self._tensor_layout().tensors[context.tensor_index].family,
                         value, context.theta.numel())
            if commit_model and value is not None:
                context.theta.add_(value)

        def finish_owner():
            nonlocal owner_context, owner_scratch
            if owner_context is not None:
                optimizer.end_owner(owner_context, owner_scratch)
                owner_context, owner_scratch = None, None

        def draw(context, scratch):
            """Retain a basis only while another population member needs it."""
            direction = torch.zeros_like(context.theta, dtype=self._zo_buffer_dtype) if step.terms else None
            cache, drawn = {}, set()
            remaining = {seed: sum(seed in m.terms for m in members) for seed in seeds}

            def basis_for(seed):
                if seed not in cache:
                    noise = self._noise_for_chunk(context.theta, generators[seed])
                    cache[seed] = noise
                    drawn.add(seed)
                    if direction is not None and step.terms.get(seed, 0):
                        direction.add_(noise, alpha=step.terms[seed])
                return cache[seed]

            for member in members:
                if len(member.terms) == 1:
                    seed, coefficient = next(iter(member.terms.items()))
                    noise = basis_for(seed)
                    remaining[seed] -= 1
                    # Hooks may modify their input. Borrow only on its final use.
                    if (noise.dtype != self._zo_buffer_dtype
                            and not getattr(optimizer, "preserve_noise_dtype", False)):
                        realized = noise.to(self._zo_buffer_dtype)
                    elif remaining[seed] == 0:
                        realized = noise
                    else:
                        realized = noise.clone()
                    if coefficient != 1:
                        realized.mul_(coefficient)
                    if remaining[seed] == 0:
                        cache.pop(seed)
                else:
                    realized = torch.zeros_like(context.theta, dtype=self._zo_buffer_dtype)
                    for seed, coefficient in member.terms.items():
                        realized.add_(basis_for(seed), alpha=coefficient)
                        remaining[seed] -= 1
                        if remaining[seed] == 0:
                            cache.pop(seed)
                optimizer.observe_member(context, scratch, member, optimizer.weight_for(member), realized)
            cache.clear()
            for seed in step.terms:
                if seed not in drawn:
                    basis_for(seed)
                    cache.pop(seed)
            return direction

        def apply(block):
            nonlocal owner_context, owner_scratch
            if not seeds and optimizer is None and step.state_coefficient is None:
                if observer is not None:
                    for use in block.uses:
                        model_direction(self._block_context(block, use=use), None)
                return
            context = self._block_context(block)
            counts = torch.zeros(block.width, device=context.theta.device, dtype=torch.int64)
            context = replace(context, counts=counts)
            if step.state_timing == "after" and not global_direction:
                # Identity blocks have exactly one physical use. Retain the raw
                # model direction while the optimizer commits its new diagonal.
                counts.add_(1)
                scratch = optimizer.begin_chunk(context)
                direction = draw(context, scratch)
                optimizer.end_chunk(context, scratch)
                if direction is not None:
                    model_direction(context, self._operator_direction(direction, step.scale, context))
                if step.state_coefficient is not None:
                    model_direction(context, stored_direction(step.scale_variable, step.state_coefficient, context))
                elif direction is None:
                    model_direction(context, None)
                return
            if optimizer is not None and optimizer.update_boundary == "owner":
                if owner_context is None or owner_context.owner != block.owner:
                    finish_owner()
                    owner_context = context
                    owner_scratch = optimizer.begin_owner(context)
                scratch = owner_scratch
            else:
                scratch = optimizer.begin_chunk(context) if optimizer is not None else None
            shared = self._tensor_layout().noise_sharing == "shared"
            if shared:
                counts.add_(1)
                direction = draw(context, scratch)
                if direction is not None:
                    # Transform each active prefix, not a prefix of a full product.
                    for use in block.uses:
                        use_context = self._block_context(block, use=use)
                        value = direction.reshape(-1)[:use.count].view(use_context.theta.shape)
                        model_direction(use_context, self._operator_direction(value, step.scale, use_context))
                elif step.state_coefficient is None and observer is not None:
                    for use in block.uses:
                        model_direction(self._block_context(block, use=use), None)
            else:
                for use in block.uses:
                    counts[:use.count].add_(1)
                    use_context = replace(self._block_context(block, use=use), counts=counts)
                    direction = draw(use_context, scratch)
                    if direction is not None:
                        model_direction(use_context, self._operator_direction(direction, step.scale, use_context))
                    elif step.state_coefficient is None:
                        model_direction(use_context, None)
            if step.state_coefficient is not None:
                # Stored directions are tensor-owned; sharing would change their meaning.
                if self._tensor_layout().indexing != "identity":
                    raise ValueError("State directions require identity indexing")
                model_direction(context, stored_direction(
                    step.scale_variable, step.state_coefficient, context,
                    value=update.global_replacements[step.scale_variable] if global_direction else None))
            if optimizer is not None and optimizer.update_boundary == "block":
                optimizer.end_chunk(context, scratch)

        def finish():
            finish_owner()
            for name, value in update.global_replacements.items():
                old = self._zo_state.slots[name]
                if isinstance(old, torch.Tensor) and isinstance(value, torch.Tensor) and old.shape == value.shape and old.dtype == value.dtype:
                    old.copy_(value)
                else:
                    self._zo_state.slots[name] = value

        apply.finish = finish
        apply.finish_owner = finish_owner
        return apply

    def _transaction_chunk_operation(self, edges, state_override=None):
        stored_direction = self._state_direction_operation()
        refs = getattr(self, "_zo_state_refs", {})
        names = {ref: name for name, ref in refs.items()}
        unavailable = {edge.tensor for edge in edges} - set(names) - {IDENTITY_TENSOR}
        if unavailable:
            raise ValueError(f"Transaction requires state not resident on this engine: {sorted(unavailable)}")
        if getattr(getattr(self, "_zo_strategy", None), "sequential_transactions", False):
            return self._sequential_transaction_operation(edges, names, state_override)
        terms = {}
        for edge in edges:
            terms.setdefault((edge.tensor, edge.inverse), {})[edge.seed] = edge.scalar
        seeds = sorted({edge.seed for edge in edges if edge.seed is not None})
        generators = {seed: self._noise_generator(seed) for seed in seeds}

        def draw(context):
            directions = {key: torch.zeros_like(context.theta, dtype=self._zo_buffer_dtype)
                          for key, coefficients in terms.items() if any(seed is not None for seed in coefficients)}
            for seed in seeds:
                noise = self._noise_for_chunk(context.theta, generators[seed])
                for key in directions:
                    coefficients = terms[key]
                    if coefficients.get(seed, 0):
                        directions[key].add_(noise, alpha=coefficients[seed])
            return directions

        def commit(context, directions):
            total = None
            for (ref, inverse), direction in directions.items():
                value = direction.reshape(-1)[:context.theta.numel()].view(context.theta.shape)
                scale = None if ref == IDENTITY_TENSOR else OperatorReference(names[ref], inverse).expression()
                value = self._operator_direction(value, scale, context)
                total = value.clone() if total is None else total.add_(value)
            for (ref, inverse), coefficients in terms.items():
                if None in coefficients:
                    value = stored_direction(names[ref], coefficients[None], context, stream_key=ref)
                    total = value if total is None else total.add_(value)
            if total is not None:
                context.theta.add_(total)

        def apply(block):
            if not edges:
                return
            if self._tensor_layout().noise_sharing == "shared":
                directions = draw(self._block_context(block, state_override))
                for use in block.uses:
                    commit(self._block_context(block, state_override, use), directions)
            else:
                for use in block.uses:
                    context = self._block_context(block, state_override, use)
                    commit(context, draw(context))
        return apply

    def _sequential_transaction_operation(self, edges, names, state_override):
        """Keep per-edge in-place rounding for author-compatible optimizers."""
        generators = {e.seed: self._noise_generator(e.seed) for e in edges if e.seed is not None}
        stored_direction = self._state_direction_operation()

        def apply(block):
            for use in block.uses:
                context = self._block_context(block, state_override, use)
                initial_states = {}
                for edge in edges:
                    name = None if edge.tensor == IDENTITY_TENSOR else names[edge.tensor]
                    if edge.seed is None:
                        context.theta.add_(stored_direction(name, edge.scalar, context, stream_key=edge.tensor))
                        continue
                    generator = generators[edge.seed]
                    if edge.seed in initial_states:
                        # Replay the same draw without advancing its main stream twice.
                        generator = torch.Generator(device=generator.device)
                        generator.set_state(initial_states[edge.seed])
                    else:
                        initial_states[edge.seed] = generator.get_state()
                    noise = self._noise_for_chunk(context.theta, generator)
                    if name is None:
                        context.theta.add_(noise, alpha=edge.scalar)
                        continue
                    operator = self._zo_strategy.declared_variable(name).operator
                    op_context = OperatorContext(context.start, context.theta.numel(), context.block_index)
                    add_to = getattr(operator, "add_to", None)
                    if add_to is not None:
                        add_to(getattr(context.state, name), op_context, context.theta,
                               noise, edge.scalar, edge.inverse)
                    else:
                        scale = OperatorReference(name, edge.inverse).expression()
                        context.theta.add_(self._operator_direction(noise, scale, context), alpha=edge.scalar)
        return apply
