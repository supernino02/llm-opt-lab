#!/usr/bin/env bash
set -euo pipefail

ORIGINAL_ARGS=("$@")
SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
    pwd -P
)"
SUBMIT_SCRIPT_PATH="${SCRIPT_DIR}/$(basename -- "${BASH_SOURCE[0]}")"

source "$SCRIPT_DIR/common.sh"

usage() {
    cat <<'EOF'
Usage: scripts/slurm/submit.sh [options] -- [pipeline arguments]

  --pipeline zo|fo           Pipeline to run (default: zo)
  --env NAME                 Conda environment or prefix (default: ES)
  --partition NAME           Slurm partition (default: scheduler default)
  --account NAME             Slurm account
  --qos NAME                 Slurm QoS
  --gres-type TYPE           GPU type for the Slurm GRES request
  --gpus N / --cpus N        Assert the resource request for a pipeline;
                             select resources for a command job
  --mem SIZE                 Slurm memory (default: 16G)
  --time TIME                Slurm walltime (default: 04:00:00)
  --job-name NAME            Job name
  --copy-back-dir DIR        Results root (default: artifacts/slurm under the repo)
  --entrypoint MODE          pipeline, command, or tests (default: pipeline)
  --artifacts-link DIR       Link shared output into a tests-mode results directory
  --output-format text|json  Submission receipt format
  --save-config-yaml FILE    Preserve an auxiliary command configuration
  --save-smoke-json FILE     Preserve an auxiliary command preflight report
  --no-smoke                 Resolve and freeze YAML without loading model/data
  --dependency SPEC          Slurm dependency specification
  --promote                  Request queue promotion with scontrol top

Pipeline settings after -- use the normal YAML and dotted override interface.
The launcher derives GPU count from runtime.gpus and allocates runtime.cpus + 2
logical CPUs. Slurm controls GPU visibility. Command jobs take their command
after -- and can refer to {artifacts}, {meta_dir}, and {logs_dir} in arguments.

Set LLM_OPT_SLURM_ROOT to change the base results directory and
LLM_OPT_HF_CACHE_ROOT to override the Hugging Face cache root.
EOF
}

PIPELINE_NAME="ZO"
CONDA_ENV_NAME="ES"
PARTITION=""
NUM_GPUS="0"
NUM_CPUS="1"
GPUS_EXPLICIT=0
CPUS_EXPLICIT=0
GRES_TYPE=""
MEMORY="16G"
WALLTIME=""
ACCOUNT=""
QOS=""
JOB_NAME="llm-opt"
ENTRYPOINT="pipeline"
OUTPUT_FORMAT="text"
SAVE_CONFIG_YAML=""
SAVE_SMOKE_JSON=""
NO_SMOKE=0
PROMOTE_JOB=0
ARTIFACTS_LINK=""
SLURM_DEPENDENCY=""

PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
SLURM_ROOT="${LLM_OPT_SLURM_ROOT:-${PROJECT_DIR}/artifacts/slurm}"
COPY_BACK_DIR="$SLURM_ROOT"
PIPELINE_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pipeline|--env|--partition|--gpus|--gres-type|--cpus|--mem|--time|--account|--qos|--job-name|--copy-back-dir|--artifacts-link|--entrypoint|--output-format|--save-config-yaml|--save-smoke-json|--dependency)
            (( $# > 1 )) && [[ -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
            ;;
    esac
    case "$1" in
        --pipeline)        PIPELINE_NAME="${2^^}"; shift 2 ;;
        --env)             CONDA_ENV_NAME="$2"; shift 2 ;;
        --partition)       PARTITION="$2"; shift 2 ;;
        --gpus)            NUM_GPUS="$2"; GPUS_EXPLICIT=1; shift 2 ;;
        --gres-type)       GRES_TYPE="$2"; shift 2 ;;
        --cpus)            NUM_CPUS="$2"; CPUS_EXPLICIT=1; shift 2 ;;
        --mem)             MEMORY="$2"; shift 2 ;;
        --time)            WALLTIME="$2"; shift 2 ;;
        --account)         ACCOUNT="$2"; shift 2 ;;
        --qos)             QOS="$2"; shift 2 ;;
        --job-name)        JOB_NAME="$2"; shift 2 ;;
        --copy-back-dir)   COPY_BACK_DIR="$2"; shift 2 ;;
        --artifacts-link)  ARTIFACTS_LINK="$2"; shift 2 ;;
        --entrypoint)      ENTRYPOINT="$2"; shift 2 ;;
        --output-format)   OUTPUT_FORMAT="$2"; shift 2 ;;
        --save-config-yaml) SAVE_CONFIG_YAML="$2"; shift 2 ;;
        --save-smoke-json)  SAVE_SMOKE_JSON="$2"; shift 2 ;;
        --no-smoke)        NO_SMOKE=1; shift ;;
        --promote)         PROMOTE_JOB=1; shift ;;
        --dependency)      SLURM_DEPENDENCY="$2"; shift 2 ;;
        --)                shift; PIPELINE_ARGS=("$@"); break ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "Unknown launcher argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [[ -n "$SAVE_CONFIG_YAML" && ! -f "$SAVE_CONFIG_YAML" ]]; then
    echo "Specified --save-config-yaml file does not exist: $SAVE_CONFIG_YAML" >&2
    exit 1
fi

if [[ -n "$SAVE_SMOKE_JSON" && ! -f "$SAVE_SMOKE_JSON" ]]; then
    echo "Specified --save-smoke-json file does not exist: $SAVE_SMOKE_JSON" >&2
    exit 1
fi

if [[ "$(pwd -P)" != "$PROJECT_DIR" ]]; then
    echo "Run this launcher from the repository root: $PROJECT_DIR" >&2
    exit 1
fi
if [[ "$SLURM_ROOT" != /* ]]; then
    echo "LLM_OPT_SLURM_ROOT must be an absolute path." >&2
    exit 1
fi
if [[ "$COPY_BACK_DIR" != /* ]]; then
    COPY_BACK_DIR="${SLURM_ROOT}/${COPY_BACK_DIR}"
fi

case "$PIPELINE_NAME" in
    ZO|FO) ;;
    *) echo "--pipeline must be zo or fo" >&2; exit 1 ;;
esac
[[ "$JOB_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || {
    echo "--job-name must use letters, numbers, dots, underscores, or hyphens." >&2
    exit 1
}

case "$ENTRYPOINT" in
    pipeline|tests|command) ;;
    *) echo "--entrypoint must be pipeline, tests or command" >&2; exit 1 ;;
esac

if [[ -n "$ARTIFACTS_LINK" ]]; then
    [[ "$ENTRYPOINT" == tests ]] || {
        echo "--artifacts-link requires --entrypoint tests" >&2
        exit 1
    }
    ARTIFACTS_LINK="$(realpath -m -- "$ARTIFACTS_LINK")"
fi

command -v jq >/dev/null 2>&1 || {
    echo "The Slurm launcher requires jq." >&2
    exit 1
}

# Resolve the launcher-owned persistent root before smoke validation.
# The same root is forced into the effective pipeline configuration below.
configure_model_cache
mkdir -p -- "$COPY_BACK_DIR"
COPY_BACK_DIR="$(
    cd -- "$COPY_BACK_DIR" >/dev/null 2>&1
    pwd -P
)"

rewrite_artifact_root_override() {
    local quoted_root
    quoted_root="$(jq -cn --arg root "$COPY_BACK_DIR" '$root')"
    PIPELINE_ARGS+=("storage.artifact_root=${quoted_root}")
}

preflight_vram_gib() {
    local partition="$1"
    local gres_type="$2"
    local gres_rows=""
    local matching_rows=""
    local detected=""
    local minimum=""

    # Slurm's controller can be temporarily unavailable. Keep the metadata lookup
    # bounded so an advisory preflight cannot hang an otherwise valid submission.
    [[ -n "$partition" ]] || return 0
    gres_rows="$(timeout 10s sinfo -p "$partition" -N -h -o '%G' 2>/dev/null || true)"
    if [[ -n "$gres_type" ]]; then
        matching_rows="$(grep -Fi -- "$gres_type" <<< "$gres_rows" || true)"
        gres_rows="$matching_rows"
    fi

    while IFS= read -r detected; do
        detected="${detected%%g*}"
        [[ "$detected" =~ ^[1-9][0-9]*$ ]] || continue
        if [[ -z "$minimum" ]] || (( detected < minimum )); then
            minimum="$detected"
        fi
    done < <(
        tr '[:upper:]' '[:lower:]' <<< "$gres_rows" |
            grep -oE '[1-9][0-9]*g(b)?' || true
    )

    if [[ -n "$minimum" ]]; then
        printf '%s\n' "$minimum"
        return
    fi

}

if [[ "$ENTRYPOINT" == pipeline ]]; then
    case "$PIPELINE_NAME" in
        ZO) PIPELINE_MODULE="src.pipelines.zeroth_order" ;;
        FO) PIPELINE_MODULE="src.pipelines.first_order" ;;
    esac
    activate_conda_environment "$CONDA_ENV_NAME"
    SMOKE_PYTHON="${CONDA_PREFIX}/bin/python"
    if [[ "$PIPELINE_NAME" == ZO && -z "${LLM_OPT_PREFLIGHT_VRAM_GB:-}" ]]; then
        vram_gib="$(preflight_vram_gib "$PARTITION" "$GRES_TYPE")"
        if [[ -n "$vram_gib" ]]; then
            export LLM_OPT_PREFLIGHT_VRAM_GB="$vram_gib"
        fi
    fi
    rewrite_artifact_root_override
    if (( NO_SMOKE )); then
        # Resolve configuration only: no model, tokenizer, dataset or hardware
        # preflight. Even --no-smoke jobs must freeze their replay arguments.
        SMOKE_OUTPUT="$("$SMOKE_PYTHON" -c '
import importlib, json, sys
module = importlib.import_module(sys.argv[1] + ".main")
parse = module.parse_global_arguments if sys.argv[1] == "src.pipelines.zeroth_order" else module.parse_arguments
config, _ = parse(sys.argv[2:])
payload = config.serialized_config()
print(json.dumps({
    "status": "ok", "config": payload,
    "runtime": {"effective_cpus": payload["runtime"]["cpus"],
                "gpus": payload["runtime"]["gpus"]},
}))
' "$PIPELINE_MODULE" "${PIPELINE_ARGS[@]}")" || {
            echo "Configuration resolution failed; no Slurm job was submitted." >&2
            exit 1
        }
    else
        SMOKE_OUTPUT="$(LLM_OPT_ARTIFACT_ROOT="$COPY_BACK_DIR" \
            "$SMOKE_PYTHON" -m "$PIPELINE_MODULE" \
            "${PIPELINE_ARGS[@]}" --smoke-run --output-format json)" || {
            echo "Configuration smoke run failed; no Slurm job was submitted." >&2
            exit 1
        }
    fi
    SMOKE_JSON="$(printf '%s\n' "$SMOKE_OUTPUT" | tail -n 1)"
    jq -e '.status == "ok" and (.config | type == "object")' \
        <<< "$SMOKE_JSON" >/dev/null || {
        echo "Configuration smoke run returned malformed JSON." >&2
        exit 1
    }
    if [[ "$(jq -r '.config.runtime.gpu_ids == null' <<< "$SMOKE_JSON")" != true ]]; then
        echo "Slurm configuration requires runtime.gpu_ids: null; the scheduler owns CUDA visibility." >&2
        exit 1
    fi
    CONFIG_CPUS="$(jq -r '.runtime.effective_cpus' <<< "$SMOKE_JSON")"
    CONFIG_GPUS="$(jq -r '.runtime.gpus' <<< "$SMOKE_JSON")"
    [[ "$CONFIG_CPUS" =~ ^[1-9][0-9]*$ && "$CONFIG_GPUS" =~ ^[1-9][0-9]*$ ]] || {
        echo "Configuration smoke run returned invalid runtime resources." >&2
        exit 1
    }
    DERIVED_CPUS=$(( CONFIG_CPUS + 2 ))
    if (( CPUS_EXPLICIT )) && [[ "$NUM_CPUS" != "$DERIVED_CPUS" ]]; then
        echo "--cpus=${NUM_CPUS} disagrees with runtime.cpus + 2 = ${DERIVED_CPUS}." >&2
        exit 1
    fi
    if (( GPUS_EXPLICIT )) && [[ "$NUM_GPUS" != "$CONFIG_GPUS" ]]; then
        echo "--gpus=${NUM_GPUS} disagrees with runtime.gpus=${CONFIG_GPUS}." >&2
        exit 1
    fi
    NUM_CPUS="$DERIVED_CPUS"
    NUM_GPUS="$CONFIG_GPUS"
    RESOLVED_CONFIG="$(jq -c --arg artifact_root "$COPY_BACK_DIR" \
        '.config | .storage.artifact_root = $artifact_root' <<< "$SMOKE_JSON")"
    # Keep each top-level section in one argument, including lists and nulls.
    mapfile -t PIPELINE_ARGS < <(
        jq -r 'to_entries[] | .key + "=" + (.value | tojson)' <<< "$RESOLVED_CONFIG"
    )
else
    if (( ${#PIPELINE_ARGS[@]} == 0 )); then
        echo "Supply a command after --." >&2
        exit 1
    fi
    SMOKE_JSON=""
fi

case "$OUTPUT_FORMAT" in
    text|json) ;;
    *) echo "--output-format must be text or json" >&2; exit 1 ;;
esac

if [[ -n "$GRES_TYPE" && ! "$GRES_TYPE" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "--gres-type contains unsupported characters" >&2
    exit 1
fi

[[ "$NUM_GPUS" =~ ^[0-9]+$ ]] || {
    echo "--gpus must be a nonnegative integer" >&2
    exit 1
}

if [[ "$ENTRYPOINT" == pipeline ]] && (( NUM_GPUS == 0 )); then
    echo "Training pipelines require at least one GPU." >&2
    exit 1
fi

[[ "$NUM_CPUS" =~ ^[1-9][0-9]*$ ]] || {
    echo "--cpus must be a positive integer" >&2
    exit 1
}

if (( NUM_CPUS < NUM_GPUS )); then
    echo "--cpus must be >= --gpus" >&2
    exit 1
fi

if [[ "$PIPELINE_NAME" == "FO" ]] && (( NUM_GPUS > 1 )); then
    FO_CPU_BUDGET="$NUM_CPUS"
    if [[ "$ENTRYPOINT" == pipeline ]]; then
        FO_CPU_BUDGET=$(( NUM_CPUS - 2 ))
    fi
    if (( FO_CPU_BUDGET % NUM_GPUS != 0 )); then
        echo "For multi-GPU FO, effective runtime.cpus must be divisible by --gpus." >&2
        echo "Effective runtime.cpus=${FO_CPU_BUDGET}, requested cpus=${NUM_CPUS}, gpus=${NUM_GPUS}" >&2
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# Reject conflicting caller arguments before submission (test entrypoints only)
# ---------------------------------------------------------------------------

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
                echo "Do not pass --available-gpus; it is forced from --gpus in tests mode." >&2
                exit 1
            fi
            ;;
    esac
done


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
    pwd -P
)"

JOB_SCRIPT="${SCRIPT_DIR}/run_job.sh"

[[ -f "$JOB_SCRIPT" ]] || {
    echo "Cannot find job runner: $JOB_SCRIPT" >&2
    exit 1
}


SCHEDULER_OPTIONS=()
if [[ -n "$PARTITION" ]]; then SCHEDULER_OPTIONS+=(--partition="$PARTITION"); fi
if [[ -n "$QOS" ]]; then SCHEDULER_OPTIONS+=(--qos="$QOS"); fi
if [[ -n "$ACCOUNT" ]]; then SCHEDULER_OPTIONS+=(--account="$ACCOUNT"); fi
WALLTIME="${WALLTIME:-04:00:00}"

COPY_BACK_RESERVE_SECONDS=180

slurm_time_seconds() {
    local value="$1" days=0 hours=0 minutes=0 seconds=0 rest fields
    rest="$value"
    local has_days=0
    if [[ "$rest" == *-* ]]; then
        has_days=1
        days="${rest%%-*}"
        rest="${rest#*-}"
    fi
    IFS=: read -r -a fields <<< "$rest"
    case "${#fields[@]}" in
        3) hours="${fields[0]}"; minutes="${fields[1]}"; seconds="${fields[2]}" ;;
        2) if (( has_days )); then hours="${fields[0]}"; minutes="${fields[1]}"
           else minutes="${fields[0]}"; seconds="${fields[1]}"; fi ;;
        1) if (( has_days )); then hours="${fields[0]}"; else minutes="${fields[0]}"; fi ;;
        *) return 1 ;;
    esac
    for value in "$days" "$hours" "$minutes" "$seconds"; do
        [[ "$value" =~ ^[0-9]+$ ]] || return 1
    done
    printf '%s\n' "$((10#$days * 86400 + 10#$hours * 3600 + 10#$minutes * 60 + 10#$seconds))"
}

WALLTIME_SECONDS="$(slurm_time_seconds "$WALLTIME")" || {
    echo "Invalid --time value: $WALLTIME" >&2
    exit 1
}

if (( WALLTIME_SECONDS <= COPY_BACK_RESERVE_SECONDS )); then
    echo "--time must exceed the 3-minute copy-back reserve" >&2
    exit 1
fi

GRES_ARGS=()
GRES_SPEC=""
if (( NUM_GPUS > 0 )); then
    GRES_SPEC="gpu:${GRES_TYPE:+${GRES_TYPE}:}${NUM_GPUS}"
    GRES_ARGS=(--gres="$GRES_SPEC")
elif [[ -n "$GRES_TYPE" ]]; then
    echo "--gres-type requires a positive GPU count." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Submission identity and persistent root
# ---------------------------------------------------------------------------

RUN_UID="$(date +'%Y%m%d_%H%M%S_%N')"
SUBMITTED_AT="$(date --iso-8601=seconds)"
RUNS_ROOT="${COPY_BACK_DIR}"

mkdir -p "$RUNS_ROOT"

SUBMIT_ERR="${RUNS_ROOT}/.sbatch_submit_${RUN_UID}.err"
JOB_ID=""
JOB_RELEASED=0

cancel_held_job_on_error() {
    status=$?
    trap - EXIT

    if (( status != 0 )) && [[ -n "$JOB_ID" && "$JOB_RELEASED" == 0 ]]; then
        scancel "$JOB_ID" >/dev/null 2>&1 || true
    fi

    exit "$status"
}

trap cancel_held_job_on_error EXIT

PACK_DEP_JOB=""
PACK_DEPENDENCY_ARGS=()
if [[ "${LLM_OPT_AUTO_PACK:-0}" == 1 ]]; then
    export LLM_OPT_ENV_ARCHIVE_DIR="${LLM_OPT_ENV_ARCHIVE_DIR:-${SLURM_ROOT}/envs}"
    PACK_OPTIONS=(--submit --parsable --auto-if-stale --env "$CONDA_ENV_NAME")
    if [[ -n "${LLM_OPT_PACK_PARTITION:-}" ]]; then
        PACK_OPTIONS+=(--partition "$LLM_OPT_PACK_PARTITION")
    fi
    if [[ -n "$ACCOUNT" ]]; then PACK_OPTIONS+=(--account "$ACCOUNT"); fi
    PACK_DEP_JOB="$("${SCRIPT_DIR}/pack_env.sh" "${PACK_OPTIONS[@]}")"
    if [[ -n "$PACK_DEP_JOB" ]]; then
        PACK_DEPENDENCY_ARGS=(--dependency="afterok:${PACK_DEP_JOB}")
    fi
fi

if [[ -n "$SLURM_DEPENDENCY" ]]; then
    if [[ -n "$PACK_DEP_JOB" ]]; then
        PACK_DEPENDENCY_ARGS=(--dependency="${SLURM_DEPENDENCY},afterok:${PACK_DEP_JOB}")
    else
        PACK_DEPENDENCY_ARGS=(--dependency="${SLURM_DEPENDENCY}")
    fi
fi

if ! SBATCH_RESULT="$(
    slurm_conf="${SLURM_CONF:-}"
    unset -v ${!SLURM_@} ${!CUDA_@} ${!ROCR_@} ${!HIP_@} ${!OMPI_@} ${!PRTE_@} ${!PMIX_@}
    [[ -n "$slurm_conf" ]] && export SLURM_CONF="$slurm_conf"

    sbatch \
        --parsable \
        --hold \
        --job-name="$JOB_NAME" \
        "${SCHEDULER_OPTIONS[@]}" \
        "${PACK_DEPENDENCY_ARGS[@]}" \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task="$NUM_CPUS" \
        --mem="$MEMORY" \
        "${GRES_ARGS[@]}" \
        --time="$WALLTIME" \
        --chdir="$PROJECT_DIR" \
        --output="${RUNS_ROOT}/%x_%j/logs/slurm.out" \
        --error="${RUNS_ROOT}/%x_%j/logs/slurm.err" \
        "$JOB_SCRIPT" \
        "$RUNS_ROOT" \
        "$RUN_UID" \
        "$JOB_NAME" \
        "$PIPELINE_NAME" \
        "$CONDA_ENV_NAME" \
        "$ENTRYPOINT" \
        "$NUM_CPUS" \
        "$NUM_GPUS" \
        "$WALLTIME_SECONDS" \
        "$COPY_BACK_RESERVE_SECONDS" \
        -- \
        "${PIPELINE_ARGS[@]}" \
        2>"$SUBMIT_ERR"
)"; then

    echo "Slurm submission failed. See: $SUBMIT_ERR" >&2
    exit 1
fi

JOB_ID="${SBATCH_RESULT%%;*}"

[[ "$JOB_ID" =~ ^[0-9]+$ ]] || {
    echo "Slurm returned an invalid job id: $SBATCH_RESULT" >&2
    exit 1
}

FINAL_RUN_DIR="${RUNS_ROOT}/${JOB_NAME}_${JOB_ID}"
ARCHIVED_RUN_DIR=""

if [[ -e "$FINAL_RUN_DIR" || -L "$FINAL_RUN_DIR" ]]; then
    ARCHIVE_INDEX=1

    while [[ -e "${RUNS_ROOT}/${JOB_NAME}_old_${ARCHIVE_INDEX}_${JOB_ID}" \
        || -L "${RUNS_ROOT}/${JOB_NAME}_old_${ARCHIVE_INDEX}_${JOB_ID}" ]]; do
        ((ARCHIVE_INDEX += 1))
    done

    ARCHIVED_RUN_DIR="${RUNS_ROOT}/${JOB_NAME}_old_${ARCHIVE_INDEX}_${JOB_ID}"
    mv -T -- "$FINAL_RUN_DIR" "$ARCHIVED_RUN_DIR"
    if [[ "$OUTPUT_FORMAT" == json ]]; then
        echo "Archived existing results directory: $ARCHIVED_RUN_DIR" >&2
    else
        echo "Archived existing results directory: $ARCHIVED_RUN_DIR"
    fi
fi

mkdir -p "${FINAL_RUN_DIR}/meta" "${FINAL_RUN_DIR}/logs"

if [[ -n "$ARTIFACTS_LINK" ]]; then
    ln -s -- "$ARTIFACTS_LINK" "${FINAL_RUN_DIR}/artifacts"
fi

if [[ -n "${SAVE_CONFIG_YAML:-}" && -f "$SAVE_CONFIG_YAML" ]]; then
    cp "$SAVE_CONFIG_YAML" "${FINAL_RUN_DIR}/meta/config.yaml"
elif [[ "$ENTRYPOINT" == pipeline ]]; then
    jq '.' <<< "$RESOLVED_CONFIG" > "${FINAL_RUN_DIR}/meta/config.yaml"
fi

if [[ -n "${SAVE_SMOKE_JSON:-}" && -f "$SAVE_SMOKE_JSON" ]]; then
    cp "$SAVE_SMOKE_JSON" "${FINAL_RUN_DIR}/meta/smoke_run.json"
elif [[ -n "$SMOKE_JSON" ]]; then
    jq '.' <<< "$SMOKE_JSON" > "${FINAL_RUN_DIR}/meta/smoke_run.json"
fi

{
    echo "run_uid=${RUN_UID}"
    echo "submitted_at=${SUBMITTED_AT}"
    echo "slurm_job_id=${JOB_ID}"
    echo "project_dir=${PROJECT_DIR}"
    echo "copy_back_dir=${COPY_BACK_DIR}"
    echo "final_run_dir=${FINAL_RUN_DIR}"
    [[ -n "$ARCHIVED_RUN_DIR" ]] && \
        echo "previous_run_archived_to=${ARCHIVED_RUN_DIR}"
    echo "environment=${CONDA_ENV_NAME}"
    echo "pipeline=${PIPELINE_NAME,,}"
    echo "entrypoint=${ENTRYPOINT}"
    echo "partition=${PARTITION}"
    echo "qos=${QOS}"
    echo "account=${ACCOUNT}"
    echo "gpus=${NUM_GPUS}"
    echo "gres=${GRES_SPEC}"
    echo "cpus=${NUM_CPUS}"
    echo "memory=${MEMORY}"
    echo "walltime=${WALLTIME}"
    echo "walltime_seconds=${WALLTIME_SECONDS}"
    echo "copy_back_reserve_seconds=${COPY_BACK_RESERVE_SECONDS}"
    echo "job_name=${JOB_NAME}"
    [[ -n "$PACK_DEP_JOB" ]] && echo "depends_on_pack_job=${PACK_DEP_JOB}"

    echo
    echo "entrypoint_arguments:"

    printf '  %q' "${PIPELINE_ARGS[@]}"
    echo

} > "${FINAL_RUN_DIR}/meta/submission.txt"

echo "$JOB_ID" \
    > "${FINAL_RUN_DIR}/meta/slurm_job_id.txt"

if [[ -s "$SUBMIT_ERR" ]]; then
    mv "$SUBMIT_ERR" "${FINAL_RUN_DIR}/meta/sbatch_submit.err"
else
    rm -f "$SUBMIT_ERR"
fi

clean_shell_quote() {
    local s="$1"
    if [[ "$s" =~ ^[a-zA-Z0-9_./=:@-]+$ ]]; then
        printf "%s" "$s"
    else
        local q="'"
        local repl="'\\''"
        local escaped="${s//$q/$repl}"
        printf "'%s'" "$escaped"
    fi
}

REPLAY_SCRIPT="${FINAL_RUN_DIR}/submit_replay.sh"
{
    echo "#!/usr/bin/env bash"
    echo "set -euo pipefail"
    echo ""
    echo "# Replay submission for Slurm run: ${JOB_NAME}"
    echo "# Original Slurm job ID: ${JOB_ID}"
    echo "# Submitted at: ${SUBMITTED_AT}"
    if [[ -n "${LLM_OPT_CALLER_COMMAND:-}" ]]; then
        printf '# Originally called via: %q\n' "$LLM_OPT_CALLER_COMMAND"
    fi
    echo ""
    echo "cd $(clean_shell_quote "$PROJECT_DIR")"
    echo ""
    echo "exec $(clean_shell_quote "$SUBMIT_SCRIPT_PATH") \\"

    if [[ "$ENTRYPOINT" == pipeline ]]; then
        i=0
        while (( i < ${#ORIGINAL_ARGS[@]} )); do
            arg="${ORIGINAL_ARGS[i]}"
            if [[ "$arg" == "--" ]]; then
                break
            fi
            if [[ "$arg" == "--save-config-yaml" ]] && (( i + 1 < ${#ORIGINAL_ARGS[@]} )); then
                printf "  --save-config-yaml %s \\\\\n" "$(clean_shell_quote "${FINAL_RUN_DIR}/meta/config.yaml")"
                (( i += 2 ))
            elif [[ "$arg" == "--save-smoke-json" ]] && (( i + 1 < ${#ORIGINAL_ARGS[@]} )); then
                printf "  --save-smoke-json %s \\\\\n" "$(clean_shell_quote "${FINAL_RUN_DIR}/meta/smoke_run.json")"
                (( i += 2 ))
            elif [[ "$arg" =~ ^-[a-zA-Z0-9_-]+$ ]] && (( i + 1 < ${#ORIGINAL_ARGS[@]} )) && [[ ! "${ORIGINAL_ARGS[i+1]}" =~ ^- ]]; then
                next_arg="${ORIGINAL_ARGS[i+1]}"
                printf "  %s %s \\\\\n" "$(clean_shell_quote "$arg")" "$(clean_shell_quote "$next_arg")"
                (( i += 2 ))
            else
                printf "  %s \\\\\n" "$(clean_shell_quote "$arg")"
                (( i += 1 ))
            fi
        done

        if (( ${#PIPELINE_ARGS[@]} > 0 )); then
            echo "  -- \\"
            for (( j=0; j < ${#PIPELINE_ARGS[@]}; j++ )); do
                if (( j + 1 < ${#PIPELINE_ARGS[@]} )); then
                    printf "  %s \\\\\n" "$(clean_shell_quote "${PIPELINE_ARGS[j]}")"
                else
                    printf "  %s\n" "$(clean_shell_quote "${PIPELINE_ARGS[j]}")"
                fi
            done
        else
            echo "  --"
        fi
    else
        i=0
        while (( i < ${#ORIGINAL_ARGS[@]} )); do
            arg="${ORIGINAL_ARGS[i]}"
            if [[ "$arg" == "--save-config-yaml" ]] && (( i + 1 < ${#ORIGINAL_ARGS[@]} )); then
                printf "  --save-config-yaml %s" "$(clean_shell_quote "${FINAL_RUN_DIR}/meta/config.yaml")"
                (( i += 2 ))
            elif [[ "$arg" == "--save-smoke-json" ]] && (( i + 1 < ${#ORIGINAL_ARGS[@]} )); then
                printf "  --save-smoke-json %s" "$(clean_shell_quote "${FINAL_RUN_DIR}/meta/smoke_run.json")"
                (( i += 2 ))
            elif [[ "$arg" != "--" && "$arg" =~ ^-[a-zA-Z0-9_-]+$ ]] && (( i + 1 < ${#ORIGINAL_ARGS[@]} )) && [[ ! "${ORIGINAL_ARGS[i+1]}" =~ ^- ]]; then
                next_arg="${ORIGINAL_ARGS[i+1]}"
                printf "  %s %s" "$(clean_shell_quote "$arg")" "$(clean_shell_quote "$next_arg")"
                (( i += 2 ))
            else
                printf "  %s" "$(clean_shell_quote "$arg")"
                (( i += 1 ))
            fi

            if (( i < ${#ORIGINAL_ARGS[@]} )); then
                echo " \\"
            else
                echo
            fi
        done
    fi
} > "$REPLAY_SCRIPT"
chmod +x "$REPLAY_SCRIPT"

if ! scontrol release "$JOB_ID"; then
    echo "Failed to release held Slurm job: $JOB_ID" >&2
    exit 1
fi

JOB_RELEASED=1
trap - EXIT

if (( PROMOTE_JOB == 1 )); then
    scontrol top "$JOB_ID" >&2 || true
fi

if [[ "$OUTPUT_FORMAT" == json ]]; then
    jq -n \
        --arg job_id "$JOB_ID" --arg run_directory "$FINAL_RUN_DIR" \
        --arg project_directory "$PROJECT_DIR" --arg copy_back_directory "$COPY_BACK_DIR" \
        --arg entrypoint "$ENTRYPOINT" --arg environment "$CONDA_ENV_NAME" --arg pipeline "${PIPELINE_NAME,,}" \
        --arg partition "$PARTITION" --arg qos "$QOS" --arg account "$ACCOUNT" \
        --arg gpus "$NUM_GPUS" --arg cpus "$NUM_CPUS" --arg memory "$MEMORY" \
        --arg walltime "$WALLTIME" --arg gres "$GRES_SPEC" \
        --arg replay_script "$REPLAY_SCRIPT" \
        '{job_id:$job_id, run_directory:$run_directory,
          project_directory:$project_directory, copy_back_directory:$copy_back_directory,
          entrypoint:$entrypoint, pipeline:$pipeline, replay_script:$replay_script,
          resources:{environment:$environment, partition:$partition, qos:$qos,
                     account:$account, gpus:($gpus|tonumber), cpus:($cpus|tonumber),
                     memory:$memory, walltime:$walltime, gres:$gres}}'
else
    echo "Submitted Slurm job: ${JOB_ID}"
    echo "Run UID:             ${RUN_UID}"
    echo "Project directory:   ${PROJECT_DIR}"
    echo "Copy-back directory: ${COPY_BACK_DIR}"
    echo "Entrypoint:           ${ENTRYPOINT}"
    echo "Walltime:            ${WALLTIME}"
    echo "Results directory:   ${FINAL_RUN_DIR}"
    echo "Replay script:       ${FINAL_RUN_DIR}/submit_replay.sh"
fi
