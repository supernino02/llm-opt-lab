"""Plan strategy storage on the meta device before allocating real state."""
from dataclasses import replace

import torch

from src.pipelines.zeroth_order.strategies.base import Birth, StateScope
from src.pipelines.zeroth_order.state_values import tensor_bytes


def allocation_births(layout, state_dtype, strategy=None):
    budget = layout.chunk_size or 1_000_000
    for owner, group in enumerate(layout.groups):
        index = (max(group, key=lambda i: layout.tensors[i].numel)
                 if layout.indexing == "global" else group[0])
        descriptor = layout.tensors[index]
        shape = (layout.stored_elements,) if layout.indexing == "global" else descriptor.shape
        width = budget if strategy is None else strategy.block_width(shape, budget)
        theta = torch.empty(shape, device="meta", dtype=getattr(torch, descriptor.dtype))
        widths = tuple(min(width, theta.numel() - start) for start in range(0, theta.numel(), width))
        yield Birth(theta, index, block_widths=widths, state_dtype=state_dtype,
                    owner=owner, tensor_indices=group, logical_shapes=descriptor.logical_shapes)


def estimate_strategy_storage(strategy, layout, state_dtype):
    strategy.validate_layout(layout)
    births = tuple(allocation_births(layout, state_dtype, strategy))
    persistent, workspace = 0, 0
    for variable in strategy.state_spec:
        for birth in births[:1] if variable.scope is StateScope.GLOBAL else births:
            birth = replace(birth, settings=strategy.settings,
                            state_dtype=variable.dtype or birth.state_dtype)
            if variable.estimate_bytes is not None:
                estimate = variable.estimate_bytes(birth)
            else:
                try:
                    estimate = tensor_bytes(strategy.initialize_variable(variable, birth))
                except Exception as exc:
                    raise ValueError(f"State factory {variable.name!r} must support meta planning or declare estimate_bytes") from exc
            if type(estimate) is not int or estimate < 0:
                raise ValueError(f"Invalid allocation estimate for {variable.name}")
            persistent += estimate
            estimator = getattr(variable.operator, "workspace_bytes", None)
            if estimator is not None:
                workspace = max(workspace, int(estimator(birth)))
    extra = strategy.extra_workspace_bytes(births)
    if type(extra) is not int or extra < 0:
        raise ValueError("extra_workspace_bytes must return a nonnegative integer")
    workspace += extra
    return persistent, workspace
