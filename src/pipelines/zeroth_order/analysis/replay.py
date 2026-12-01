"""Forward reconstruction from the newest usable resident or saved anchor."""


def reconstruct(source, target_node, perturbation, actor, *, mode="recorded", reuse_resident_anchor=True):
    if mode not in ("recorded", "algebraic"):
        raise ValueError("Replay mode must be recorded or algebraic")
    target = source.tree.node(target_node)
    end = target.iteration if target.kind == "anchor" else target.iteration - 1
    if end > source.selected[-1]:
        raise ValueError("Source replay plan does not include the target's anchor")
    if mode == "recorded" and target.parent is not None:
        source.tree.execution_chain(target_node)
    call = lambda method, *args: perturbation._worker_call(actor, method, args)
    cursor = call("analysis_cursor")
    if cursor is None:
        call("analysis_bind", str(source.root))
        cursor = call("analysis_cursor")
    if cursor["source"] != str(source.root):
        raise ValueError("Resident state belongs to another source run")
    resident = cursor["anchor"] if (reuse_resident_anchor and cursor["clean"] and
        cursor["anchor"] <= end and (mode == "algebraic" or cursor["mode"] == "recorded")) else -1
    saved = max((i for i, record in source.transitions.items()
                 if i <= end and record["model"] and record["optimizer"]), default=0)
    if saved > resident and saved:
        call("analysis_load_anchor", source.transitions[saved])
        start = saved
        origin = "checkpoint"
    elif resident >= 0:
        start = resident
        origin = "resident" if start else "initialization"
    else:
        call("analysis_reset")
        start = 0
        origin = "initialization"
    for iteration in range(start + 1, end + 1):
        record = source.transitions[iteration] | {"mode": mode}
        if mode == "algebraic":
            record = record | {"model": None, "optimizer": None}
        call("collection_advance", record, perturbation.chunk_size)
    if target.kind == "perturbation":
        blocks = (source.tree.execution_chain(target_node) if mode == "recorded" else
                  ({"kind": "transaction", "edges": [edge.to_document() for edge in target.edges]},))
        call("analysis_candidate", target_node, blocks, perturbation.chunk_size)
    components = {name: origin if start == end else
                  "checkpoint" if mode == "recorded" and source.transitions[end][name] else "replay"
                  for name in ("model", "optimizer")}
    return {"started_at": start, "target": target_node, "mode": mode, **components}
