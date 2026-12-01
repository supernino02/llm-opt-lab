#!/usr/bin/env bash

configure_model_cache() {
    [[ -n "${LLM_OPT_HF_CACHE_ROOT:-}" ]] || return 0
    if [[ "$LLM_OPT_HF_CACHE_ROOT" != /* ]]; then
        echo "LLM_OPT_HF_CACHE_ROOT must be an absolute path." >&2
        return 1
    fi
    export HF_HOME="$LLM_OPT_HF_CACHE_ROOT"
    mkdir -p -- "$HF_HOME"
}

activate_conda_environment() {
    local name="$1" base="${CONDA_BASE:-}"
    if [[ -x "${CONDA_PREFIX:-}/bin/python" ]] &&
        [[ "${CONDA_DEFAULT_ENV:-}" == "$name" || "${CONDA_PREFIX:-}" == "$name" ]]; then
        if [[ "${PATH%%:*}" != "${CONDA_PREFIX}/bin" ]]; then
            export PATH="${CONDA_PREFIX}/bin:${PATH}"
        fi
        return 0
    fi
    if [[ -z "$base" ]]; then
        if [[ -x "${CONDA_EXE:-}" ]]; then
            base="$("$CONDA_EXE" info --base)"
        elif command -v conda >/dev/null 2>&1; then
            base="$(conda info --base)"
        fi
    fi
    if [[ -z "$base" || ! -f "$base/etc/profile.d/conda.sh" ]]; then
        echo "Activate Conda first or set CONDA_BASE to its installation directory." >&2
        return 1
    fi
    export CONDA_BASE="$base"
    set +u
    if ! source "$base/etc/profile.d/conda.sh" || ! conda activate "$name"; then
        set -u
        echo "Cannot activate Conda environment: $name" >&2
        return 1
    fi
    set -u
    if [[ ! -x "${CONDA_PREFIX:-}/bin/python" ]]; then
        echo "Conda environment has no Python interpreter: $name" >&2
        return 1
    fi
}
