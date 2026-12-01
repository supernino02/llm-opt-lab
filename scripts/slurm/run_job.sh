#!/usr/bin/env bash
set -euo pipefail


# Clear any lingering caller CPU binding or step state.
unset -v ${!SLURM_CPU_BIND_@} SLURM_CPU_BIND ${!SLURM_STEP_@} SLURM_STEPID



# ---------------------------------------------------------------------------
# Internal arguments supplied by submit.sh
# ---------------------------------------------------------------------------

RUNS_ROOT="$1"
RUN_UID="$2"
JOB_NAME="$3"
PIPELINE_NAME="$4"
CONDA_ENV_NAME="$5"
ENTRYPOINT="$6"
NUM_CPUS="$7"
NUM_GPUS="$8"
ALLOCATION_WALLTIME_SECONDS="$9"
COPY_BACK_RESERVE_SECONDS="${10}"

shift 10

PROJECT_DIR="$(pwd -P)"
source "$PROJECT_DIR/scripts/slurm/common.sh"
configure_model_cache

ALLOCATION_SCRIPT_STARTED_EPOCH="$(date +%s)"

[[ "$ALLOCATION_WALLTIME_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
    echo "Internal error: allocation walltime must be positive seconds." >&2
    exit 1
}
[[ "$COPY_BACK_RESERVE_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
    echo "Internal error: copy-back reserve must be positive seconds." >&2
    exit 1
}

if [[ "${1:-}" != "--" ]]; then
    echo "Internal error: expected -- before pipeline arguments." >&2
    exit 1
fi

shift

PIPELINE_ARGS=("$@")

TEMPORARY_FAILURE_EXIT_CODE=75
MAX_TRANSIENT_ATTEMPTS=3
TRANSIENT_RETRY_DELAY_SECONDS="${LLM_OPT_TRANSIENT_RETRY_DELAY_SECONDS:-5}"
ATTEMPT_COUNT=0

[[ "$TRANSIENT_RETRY_DELAY_SECONDS" =~ ^[0-9]+$ ]] || {
    echo "Transient retry delay must be a non-negative integer." >&2
    exit 1
}

# ---------------------------------------------------------------------------
# Reject launcher-owned arguments again inside the allocation
# ---------------------------------------------------------------------------

# Pipeline entrypoints accept only configuration inputs. Tests retain their two
# allocation-owned output/resource arguments.
for ARG in "${PIPELINE_ARGS[@]}"; do
    case "$ARG" in
        --artifacts-dir|--artifacts-dir=*)
            if [[ "$ENTRYPOINT" == tests ]]; then
                echo "Do not pass --artifacts-dir; the Slurm launcher owns it in tests mode." >&2
                exit 1
            fi
            ;;
        --available-gpus|--available-gpus=*)
            if [[ "$ENTRYPOINT" == tests ]]; then
                echo "Do not pass --available-gpus; it is forced from the allocation in tests mode." >&2
                exit 1
            fi
            ;;
    esac
done

: "${SLURM_JOB_ID:?SLURM_JOB_ID is not defined}"

FINAL_RUN_DIR="${RUNS_ROOT}/${JOB_NAME}_${SLURM_JOB_ID}"

[[ -d "$FINAL_RUN_DIR" ]] || {
    echo "Prepared results directory does not exist: $FINAL_RUN_DIR" >&2
    exit 1
}

case "$PIPELINE_NAME" in
    ZO)
        PIPELINE="src.pipelines.zeroth_order"
        ;;

    FO)
        PIPELINE="src.pipelines.first_order"
        ;;

    *)
        echo "Unknown pipeline: $PIPELINE_NAME" >&2
        exit 1
        ;;
esac

case "$ENTRYPOINT" in
    pipeline|tests|command) ;;
    *) echo "Unknown entrypoint: $ENTRYPOINT" >&2; exit 1 ;;
esac

if [[ "$ENTRYPOINT" != pipeline ]]; then
    PIPELINE="$ENTRYPOINT"
fi


# ---------------------------------------------------------------------------
# Scratch layout
# ---------------------------------------------------------------------------

scratch_root="${LLM_OPT_SCRATCH_ROOT:-${SLURM_TMPDIR:-${SLURM_SCRATCHDIR:-${TMPDIR:-/tmp}}}}"
if [[ ! -d "$scratch_root" || ! -w "$scratch_root" ]]; then
    echo "Scratch directory is missing or unwritable: $scratch_root" >&2
    exit 1
fi
command -v rsync >/dev/null 2>&1 || {
    echo "The compute node needs rsync for result copy-back." >&2
    exit 1
}
scratch_root="$(cd -- "$scratch_root" && pwd -P)"
SCRATCH_RUN="$(mktemp -d -- "${scratch_root%/}/llm-opt-${SLURM_JOB_ID}.XXXXXX")"
PIPELINE_RUN_DIR="${SCRATCH_RUN}/run-slurm-${SLURM_JOB_ID}"
SHORT_ROOT="$(mktemp -d -- /tmp/llm.XXXXXX)"
TMPDIR_LINK="${SHORT_ROOT}/t"
RAY_TEMP_LINK="${SHORT_ROOT}/r"
mkdir -p "${SCRATCH_RUN}/tmp" "${SCRATCH_RUN}/ray"
ln -s "${SCRATCH_RUN}/tmp" "$TMPDIR_LINK"
ln -s "${SCRATCH_RUN}/ray" "$RAY_TEMP_LINK"
export TMPDIR="$TMPDIR_LINK"

# Keep stdout/stderr inherited from Slurm. submit.sh points those descriptors at
# FINAL_RUN_DIR/slurm.out and FINAL_RUN_DIR/slurm.err, so both files remain
# observable while the job is running instead of appearing only at finalization.


# ---------------------------------------------------------------------------
# Persistent copy-back
# ---------------------------------------------------------------------------

finalize() {

    EXIT_CODE=$?

    trap - EXIT INT TERM
    set +e
    copy_failed=0

    {
        echo "exit_code=${EXIT_CODE}"
        echo "finished_at=$(date --iso-8601=seconds)"
        echo "slurm_job_id=${SLURM_JOB_ID:-unknown}"
        echo "host=$(hostname)"
        echo "environment=${CONDA_ENV_NAME}"
        echo "entrypoint=${ENTRYPOINT}"
        echo "pipeline=${PIPELINE}"
        echo "partition=${SLURM_JOB_PARTITION:-unknown}"
        echo "cpus=${NUM_CPUS}"
        echo "gpus=${NUM_GPUS}"
        echo "allocation_walltime_seconds=${ALLOCATION_WALLTIME_SECONDS}"
        echo "copy_back_reserve_seconds=${COPY_BACK_RESERVE_SECONDS}"
        echo "staging_elapsed_seconds=${STAGING_ELAPSED_SECONDS:-unknown}"
        echo "compute_time_minutes=${COMPUTE_TIME_MINUTES:-unknown}"
        echo "attempt_count=${ATTEMPT_COUNT}"
        echo "max_attempts=${MAX_TRANSIENT_ATTEMPTS}"

    } > "${SCRATCH_RUN}/job_status.txt"


    mkdir -p "${FINAL_RUN_DIR}"


    # -----------------------------------------------------------------------
    # Canonical pipeline run
    # -----------------------------------------------------------------------

    if [[ -d "${PIPELINE_RUN_DIR}" ]]; then
        mkdir -p "${FINAL_RUN_DIR}/run"

        # The -m flag prunes empty directories to keep the final output tidy
        # (e.g., skips copying the empty 'execution/' folder if wandb is off).
        rsync -am \
            "${PIPELINE_RUN_DIR}/" \
            "${FINAL_RUN_DIR}/run/" || copy_failed=1

    fi


    # -----------------------------------------------------------------------
    # Test-suite artifacts
    # -----------------------------------------------------------------------

    # Linked artifacts are written directly to shared storage by the entrypoint.
    # Do not create the link target early or merge scratch files into it.
    if [[ -d "${SCRATCH_RUN}/artifacts" && ! -L "${FINAL_RUN_DIR}/artifacts" ]]; then

        mkdir -p "${FINAL_RUN_DIR}/artifacts"

        # -m prunes empty directories
        rsync -am \
            "${SCRATCH_RUN}/artifacts/" \
            "${FINAL_RUN_DIR}/artifacts/" || copy_failed=1

    fi


    # -----------------------------------------------------------------------
    # W&B local state
    # -----------------------------------------------------------------------

    if [[ -d "${SCRATCH_RUN}/wandb" ]]; then

        mkdir -p "${FINAL_RUN_DIR}/wandb"

        # -m prunes empty directories
        rsync -am \
            "${SCRATCH_RUN}/wandb/" \
            "${FINAL_RUN_DIR}/wandb/" || copy_failed=1

    fi


    # -----------------------------------------------------------------------
    # Ray logs
    #
    # Ray runtime temp remains on node-local scratch. We retain the logs,
    # rather than copying transient sockets/object-store/runtime state.
    # -----------------------------------------------------------------------

    if [[ "$PIPELINE_NAME" == "ZO" && -d "${SCRATCH_RUN}/ray" ]]; then

        mkdir -p "${FINAL_RUN_DIR}/ray"

        for LOG_DIR in "${SCRATCH_RUN}"/ray/llm_opt_ray_*/session_[0-9]*/logs; do

            [[ -d "$LOG_DIR" ]] || continue

            SESSION_NAME="$(
                basename "$(dirname "$LOG_DIR")"
            )"

            mkdir -p \
                "${FINAL_RUN_DIR}/ray/${SESSION_NAME}/logs"

            # -m prunes empty directories
            rsync -am \
                "${LOG_DIR}/" \
                "${FINAL_RUN_DIR}/ray/${SESSION_NAME}/logs/" || copy_failed=1

        done

    fi


    rm -f -- "$RAY_TEMP_LINK" "$TMPDIR_LINK"
    rmdir -- "$SHORT_ROOT"


    # -----------------------------------------------------------------------
    # Slurm / launcher metadata
    # -----------------------------------------------------------------------

    mkdir -p "${FINAL_RUN_DIR}/logs" "${FINAL_RUN_DIR}/meta"

    for file in job_status.txt environment.txt command.sh; do
        if [[ -f "${SCRATCH_RUN}/${file}" ]]; then
            cp -- "${SCRATCH_RUN}/${file}" "${FINAL_RUN_DIR}/logs/${file}" || copy_failed=1
        fi
    done

    if (( copy_failed )); then
        echo "Copy-back failed. Scratch retained at ${SCRATCH_RUN}." >&2
        printf 'copy_back_failed=1\n' >> "${FINAL_RUN_DIR}/logs/job_status.txt"
        if (( EXIT_CODE == 0 )); then EXIT_CODE=1; fi
    else
        rm -rf -- "$SCRATCH_RUN"
    fi

    exit "$EXIT_CODE"
}


trap finalize EXIT
trap 'exit 143' TERM
trap 'exit 130' INT


# ---------------------------------------------------------------------------
# Run from the submitted project; only the environment and runtime use scratch
# ---------------------------------------------------------------------------

echo "Using project directly: ${PROJECT_DIR}"


# ---------------------------------------------------------------------------
# Conda environment
# ---------------------------------------------------------------------------

ENV_ARCHIVE=""
if [[ -n "${LLM_OPT_ENV_ARCHIVE_DIR:-}" ]]; then
    archive_name="${CONDA_ENV_NAME##*/}"
    for suffix in tar tar.gz; do
        candidate="${LLM_OPT_ENV_ARCHIVE_DIR}/${archive_name}.${suffix}"
        if [[ -f "$candidate" ]]; then
            ENV_ARCHIVE="$candidate"
            break
        fi
    done
fi
if [[ -n "$ENV_ARCHIVE" ]]; then
    export CONDA_PREFIX="${SCRATCH_RUN}/environment"
    export CONDA_DEFAULT_ENV="$CONDA_ENV_NAME"
    mkdir -p "$CONDA_PREFIX"
    tar -xf "$ENV_ARCHIVE" -C "$CONDA_PREFIX"
    export PATH="${CONDA_PREFIX}/bin:${PATH}"
    if [[ -f "$CONDA_PREFIX/bin/activate" ]]; then
        source "$CONDA_PREFIX/bin/activate"
    fi
    if [[ -x "$CONDA_PREFIX/bin/conda-unpack" ]]; then
        "$CONDA_PREFIX/bin/conda-unpack"
    fi
else
    activate_conda_environment "$CONDA_ENV_NAME"
fi


# ---------------------------------------------------------------------------
# Runtime / logging directories
# ---------------------------------------------------------------------------

export TMPDIR="${TMPDIR_LINK:-${SCRATCH_RUN}/tmp}"

# Slurm writes stdout/stderr directly to the persistent run directory. Disable
# Python's block buffering so application output reaches those files promptly.
export PYTHONUNBUFFERED=1


# A pipeline entrypoint writes one canonical run on node-local scratch. Finalization
# copies its contents into run/ below the job-id-named persistent directory. Test
# entrypoints own an artifacts tree and may launch nested pipelines with their own
# storage roots, so the launcher override must not leak into them.
#
# WANDB_DIR points to the canonical run directory, so W&B's normal "wandb/"
# directory becomes:
#
#   ${FINAL_RUN_DIR}/run/wandb/
#
if [[ "$ENTRYPOINT" == pipeline ]]; then
    export LLM_OPT_RUN_DIR="${PIPELINE_RUN_DIR}"
    export WANDB_DIR="${FINAL_RUN_DIR}/run"
else
    unset LLM_OPT_RUN_DIR
    export WANDB_DIR="${FINAL_RUN_DIR}"
fi

export WANDB_CACHE_DIR="${WANDB_DIR}/wandb/cache"
export WANDB_CONFIG_DIR="${WANDB_DIR}/wandb/config"
export WANDB_DATA_DIR="${WANDB_DIR}/wandb/data"
export WANDB_ARTIFACT_DIR="${WANDB_DIR}/wandb/artifacts"


mkdir -p \
    "${WANDB_DIR}/wandb/cache" \
    "${WANDB_DIR}/wandb/config" \
    "${WANDB_DIR}/wandb/data" \
    "${WANDB_DIR}/wandb/artifacts"

if [[ "$ENTRYPOINT" == pipeline ]]; then
    mkdir -p "${PIPELINE_RUN_DIR}"
else
    mkdir -p "${SCRATCH_RUN}/artifacts"
fi


# ---------------------------------------------------------------------------
# Effective CPU and thread budgets
# ---------------------------------------------------------------------------

# Pipeline allocations reserve two logical CPUs in addition to the effective
# worker budget declared in YAML. Test entrypoints retain their fixed launcher
# allocation convention.
if [[ "$ENTRYPOINT" == pipeline ]]; then
    EFFECTIVE_CPUS=$(( NUM_CPUS - 2 ))
else
    EFFECTIVE_CPUS=$(( NUM_CPUS / 2 ))
fi
if (( EFFECTIVE_CPUS < 1 )); then
    EFFECTIVE_CPUS=1
fi

# FO multi-GPU uses one Accelerate process per GPU.
#
# Give each process an equal CPU thread budget.
#
# ZO manages CPU resources through Ray, so we deliberately do not force a
# large OMP/MKL/OpenBLAS thread count there.

if [[ "$PIPELINE_NAME" == "FO" ]]; then

    if (( NUM_GPUS > 1 )); then
        CPUS_PER_PROCESS=$(( EFFECTIVE_CPUS / NUM_GPUS ))
    else
        CPUS_PER_PROCESS="$EFFECTIVE_CPUS"
    fi

    export OMP_NUM_THREADS="$CPUS_PER_PROCESS"
    export MKL_NUM_THREADS="$CPUS_PER_PROCESS"
    export OPENBLAS_NUM_THREADS="$CPUS_PER_PROCESS"

fi

# Every ZO process launched inside this allocation must share the short Ray
# runtime path.  This includes test entrypoints, which can spawn pipeline
# subprocesses of their own.
if [[ "$PIPELINE_NAME" == "ZO" ]]; then
    export LLM_OPT_RAY_TEMP_DIR="$RAY_TEMP_LINK"
    export RAY_TMPDIR="$RAY_TEMP_LINK"
    export RAY_agent_register_timeout_ms="${RAY_agent_register_timeout_ms:-600000}"
    export RAY_enable_worker_prestart="${RAY_enable_worker_prestart:-0}"
fi


# ===========================================================================
# GPU test module
# ===========================================================================

if [[ "$ENTRYPOINT" == "command" ]]; then
    # Generic allocated CPU checks retain the normal scratch/copy-back lifecycle.
    # Commands receive the artifact path only where explicitly requested.
    CMD=("${PIPELINE_ARGS[@]}")
elif [[ "$ENTRYPOINT" == "tests" ]]; then

    CMD=(
        python
        "${PIPELINE_ARGS[@]}"
        --artifacts-dir
        "${SCRATCH_RUN}/artifacts"
        --available-gpus
        "$NUM_GPUS"
    )


# ===========================================================================
# ZO
# ===========================================================================

elif [[ "$PIPELINE_NAME" == "ZO" ]]; then

    CMD=(
        python
        -m
        src.pipelines.zeroth_order

        "${PIPELINE_ARGS[@]}"
    )


# ===========================================================================
# FO — one GPU, same process setup as local training
# ===========================================================================

elif (( NUM_GPUS == 1 )); then

    CMD=(
        "$PROJECT_DIR/scripts/launch.sh" fo
        "${PIPELINE_ARGS[@]}"
    )


# ===========================================================================
# FO — multiple GPUs, Accelerate
# ===========================================================================

else

    CMD=(
        python
        -m
        accelerate.commands.launch

        --multi_gpu

        --num_processes
        "$NUM_GPUS"

        --num_machines
        1

        --mixed_precision
        no

        --dynamo_backend
        no

        --module
        src.pipelines.first_order

        "${PIPELINE_ARGS[@]}"
    )

fi

for index in "${!CMD[@]}"; do
    CMD[index]="${CMD[index]//\{artifacts\}/${SCRATCH_RUN}/artifacts}"
    CMD[index]="${CMD[index]//\{meta_dir\}/${FINAL_RUN_DIR}/meta}"
    CMD[index]="${CMD[index]//\{logs_dir\}/${FINAL_RUN_DIR}/logs}"
    CMD[index]="${CMD[index]//\{run_dir\}\/config.yaml/${FINAL_RUN_DIR}/meta/config.yaml}"
    CMD[index]="${CMD[index]//\{run_dir\}/${FINAL_RUN_DIR}}"
done


# Recompute the job-step limit before every attempt so retries cannot consume
# the allocation time reserved for final copy-back.
remaining_compute_minutes() {
    local elapsed_seconds remaining_seconds

    elapsed_seconds=$(( $(date +%s) - ALLOCATION_SCRIPT_STARTED_EPOCH ))
    remaining_seconds=$((
        ALLOCATION_WALLTIME_SECONDS - COPY_BACK_RESERVE_SECONDS - elapsed_seconds
    ))
    (( remaining_seconds >= 60 )) || return 1
    echo $(( remaining_seconds / 60 ))
}

STAGING_ELAPSED_SECONDS=$(( $(date +%s) - ALLOCATION_SCRIPT_STARTED_EPOCH ))
if ! COMPUTE_TIME_MINUTES="$(remaining_compute_minutes)"; then
    echo "Insufficient allocation time remains after staging and copy-back reserve." >&2
    exit 1
fi


# ---------------------------------------------------------------------------
# Initialize the executed-command record
# ---------------------------------------------------------------------------

echo '#!/usr/bin/env bash' > "${SCRATCH_RUN}/command.sh"


# ---------------------------------------------------------------------------
# Environment metadata
# ---------------------------------------------------------------------------

{
    echo "run_uid=${RUN_UID}"
    echo "slurm_job_id=${SLURM_JOB_ID}"
    echo "host=$(hostname)"

    echo "project_dir=${PROJECT_DIR}"

    echo "scratch_run=${SCRATCH_RUN}"
    echo "final_run_dir=${FINAL_RUN_DIR}"

    echo "environment=${CONDA_ENV_NAME}"
    echo "entrypoint=${ENTRYPOINT}"
    echo "pipeline=${PIPELINE}"

    echo "partition=${SLURM_JOB_PARTITION:-unknown}"
    echo "account=${SLURM_JOB_ACCOUNT:-unset}"
    echo "qos=${SLURM_JOB_QOS:-unset}"

    echo "requested_cpus=${NUM_CPUS}"
    echo "requested_gpus=${NUM_GPUS}"
    echo "allocation_walltime_seconds=${ALLOCATION_WALLTIME_SECONDS}"
    echo "copy_back_reserve_seconds=${COPY_BACK_RESERVE_SECONDS}"
    echo "staging_elapsed_seconds=${STAGING_ELAPSED_SECONDS}"
    echo "compute_time_minutes=${COMPUTE_TIME_MINUTES}"

    [[ "$PIPELINE_NAME" == "ZO" ]] && \
        echo "effective_cpus=${EFFECTIVE_CPUS}"

    echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"

    echo "conda_prefix=${CONDA_PREFIX:-unset}"

    echo "python=$(command -v python)"

} > "${SCRATCH_RUN}/environment.txt"


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------

echo "============================================================"
echo "Launching llm-opt-lab"
echo "============================================================"

echo "Run UID:                ${RUN_UID}"
echo "Environment:            ${CONDA_ENV_NAME}"
echo "Entrypoint:             ${ENTRYPOINT}"
echo "Pipeline:               ${PIPELINE}"
echo "Partition:              ${SLURM_JOB_PARTITION:-unknown}"

echo "CPUs:                   ${NUM_CPUS}"
echo "GPUs:                   ${NUM_GPUS}"

if [[ "$PIPELINE_NAME" == "ZO" ]]; then
    echo "Effective CPU workers:  ${EFFECTIVE_CPUS}"
fi

echo "Project:                ${PROJECT_DIR}"
echo "Scratch:                ${SCRATCH_RUN}"
echo "Persistent:             ${FINAL_RUN_DIR}"
echo "Compute step:           ${COMPUTE_TIME_MINUTES} minute(s)"
echo "Copy-back reserve:      ${COPY_BACK_RESERVE_SECONDS} second(s)"

echo

PIPELINE_STATUS=0
while (( ATTEMPT_COUNT < MAX_TRANSIENT_ATTEMPTS )); do
    ATTEMPT_COUNT=$((ATTEMPT_COUNT + 1))

    if ! ATTEMPT_TIME_MINUTES="$(remaining_compute_minutes)"; then
        PIPELINE_STATUS="$TEMPORARY_FAILURE_EXIT_CODE"
        echo "Insufficient allocation time remains for another attempt." >&2
        break
    fi

    EXEC_CMD=(
        srun
        --cpu-bind=none
        --ntasks=1
        --nodes=1
        --cpus-per-task="$NUM_CPUS"
        --time="$ATTEMPT_TIME_MINUTES"
        "${CMD[@]}"
    )

    {
        echo
        printf '# attempt %d/%d\n' "$ATTEMPT_COUNT" "$MAX_TRANSIENT_ATTEMPTS"
        printf '%q ' "${EXEC_CMD[@]}"
        echo
    } >> "${SCRATCH_RUN}/command.sh"

    printf 'ATTEMPT %d/%d: ' "$ATTEMPT_COUNT" "$MAX_TRANSIENT_ATTEMPTS"
    printf '%q ' "${EXEC_CMD[@]}"
    echo
    echo

    set +e
    "${EXEC_CMD[@]}"
    PIPELINE_STATUS=$?
    set -e

    if (( PIPELINE_STATUS == 0 )); then
        break
    fi
    if (( PIPELINE_STATUS != TEMPORARY_FAILURE_EXIT_CODE )); then
        break
    fi
    if (( ATTEMPT_COUNT == MAX_TRANSIENT_ATTEMPTS )); then
        echo "Temporary failure persisted after ${MAX_TRANSIENT_ATTEMPTS} attempts." >&2
        break
    fi

    echo "Temporary failure (exit ${TEMPORARY_FAILURE_EXIT_CODE}); retrying in ${TRANSIENT_RETRY_DELAY_SECONDS}s." >&2
    sleep "$TRANSIENT_RETRY_DELAY_SECONDS"
done

echo
exit "$PIPELINE_STATUS"
