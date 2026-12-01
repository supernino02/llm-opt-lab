#!/usr/bin/env bash
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
case "${1:-}" in
    zo) pipeline=src.pipelines.zeroth_order ;;
    fo) pipeline=src.pipelines.first_order ;;
    -h|--help|"")
        printf 'Usage: scripts/launch.sh zo|fo [pipeline arguments]\n'
        printf 'Activate your Conda environment first, then pass the normal YAML and dotted overrides.\n'
        exit 0 ;;
    *) echo 'Use zo or fo to select a pipeline.' >&2; exit 2 ;;
esac
shift
export PYTHONPATH="${repo}${PYTHONPATH:+:${PYTHONPATH}}"
export LLM_OPT_ARTIFACT_ROOT="${LLM_OPT_ARTIFACT_ROOT:-${repo}/artifacts/runs}"
if [[ "$pipeline" == src.pipelines.first_order && -z "${RANK:-}" ]]; then
    # Colocated GRPO needs a distributed rank even on one GPU. Preflight and
    # help do not start a trainer, so neither needs a rendezvous process.
    for arg in "$@"; do
        case "$arg" in -h|--help|--help-config|--smoke-run) exec "${PYTHON:-python}" -m "$pipeline" "$@" ;; esac
    done
    exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nnodes=1 \
        --nproc-per-node=1 --module "$pipeline" "$@"
fi
exec "${PYTHON:-python}" -m "$pipeline" "$@"
