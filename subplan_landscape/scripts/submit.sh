#!/usr/bin/env bash
set -euo pipefail

ORIGINAL_CALLER_ARGS=("$0" "$@")

PARTITION="${PARTITION:-}"
CPUS="${CPUS:-16}"
GPUS="${GPUS:-1}"
MEMORY="${MEMORY:-32G}"
WALLTIME="${WALLTIME:-04:00:00}"
JOB_NAME="${JOB_NAME:-landscape}"
CONDA_ENV_NAME="ES"

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
    pwd -P
)"
SUBPLAN_DIR="$(
    cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1
    pwd -P
)"
REPOSITORY_ROOT="$(
    cd -- "${SUBPLAN_DIR}/.." >/dev/null 2>&1
    pwd -P
)"

LANDSCAPE_CONFIG="${LANDSCAPE_CONFIG:-${SUBPLAN_DIR}/configurations/examples/multibasis.yaml}"
if [[ "$LANDSCAPE_CONFIG" != /* ]]; then
    if [[ -f "${SUBPLAN_DIR}/${LANDSCAPE_CONFIG}" ]]; then
        LANDSCAPE_CONFIG="${SUBPLAN_DIR}/${LANDSCAPE_CONFIG}"
    elif [[ -f "${PWD}/${LANDSCAPE_CONFIG}" ]]; then
        LANDSCAPE_CONFIG="${PWD}/${LANDSCAPE_CONFIG}"
    fi
fi
COPY_BACK_DIR="${COPY_BACK_DIR:-${LLM_OPT_SLURM_ROOT:-${REPOSITORY_ROOT}/artifacts/slurm}/landscape}"
source "$REPOSITORY_ROOT/scripts/slurm/common.sh"

cd -- "$REPOSITORY_ROOT"

EXTRA_OPTS=()
CONFIG_FILES=()
CPUS_EXPLICIT=0
GPUS_EXPLICIT=0
ACCOUNT="${ACCOUNT:-}"
QOS="${QOS:-}"
GRES_TYPE="${GRES_TYPE:-}"
OUTPUT_FORMAT="json"
NO_SMOKE=""
PROMOTE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env)           CONDA_ENV_NAME="$2"; shift 2 ;;
        --help|-h)
            echo 'Usage: subplan_landscape/scripts/submit.sh [--env ES] [Slurm options] [--config FILE] [--smoke-only|--no-smoke] [landscape arguments]'
            exit 0 ;;
        --partition)     PARTITION="$2"; shift 2 ;;
        --gpus)          GPUS="$2"; GPUS_EXPLICIT=1; shift 2 ;;
        --cpus)          CPUS="$2"; CPUS_EXPLICIT=1; shift 2 ;;
        --mem)           MEMORY="$2"; shift 2 ;;
        --time)          WALLTIME="$2"; shift 2 ;;
        --account)       ACCOUNT="$2"; shift 2 ;;
        --qos)           QOS="$2"; shift 2 ;;
        --gres-type)     GRES_TYPE="$2"; shift 2 ;;
        --job-name)      JOB_NAME="$2"; shift 2 ;;
        --copy-back-dir) COPY_BACK_DIR="$2"; shift 2 ;;
        --output-format) OUTPUT_FORMAT="$2"; shift 2 ;;
        --config)        CONFIG_FILES+=("$2"); shift 2 ;;
        --smoke-only)    SMOKE_ONLY=1; shift ;;
        --no-smoke)      NO_SMOKE=1; shift ;;
        --promote)       PROMOTE=1; shift ;;
        --)              shift; EXTRA_OPTS+=("$@"); break ;;
        *)               EXTRA_OPTS+=("$1"); shift ;;
    esac
done

if (( ${#CONFIG_FILES[@]} == 0 )); then
    CONFIG_FILES+=("$LANDSCAPE_CONFIG")
fi

RESOLVED_CONFIGS=()
for cfg in "${CONFIG_FILES[@]}"; do
    resolved="$cfg"
    if [[ "$cfg" != /* ]]; then
        for d in "$PWD" "$SUBPLAN_DIR" "$SUBPLAN_DIR/configurations" "$SUBPLAN_DIR/configurations/examples"; do
            if [[ -f "$d/$cfg" ]]; then
                resolved="$d/$cfg"
                break
            fi
        done
    fi
    RESOLVED_CONFIGS+=("$resolved")
done

CONFIG_ARGS=()
for cfg in "${RESOLVED_CONFIGS[@]}"; do
    CONFIG_ARGS+=(--config "$cfg")
done

if [[ -n "$NO_SMOKE" && "${SMOKE_ONLY:-0}" == 1 ]]; then
    echo "Cannot specify both --no-smoke and --smoke-only." >&2
    exit 1
fi

TEMP_DIR=""
cleanup() {
    if [[ -n "$TEMP_DIR" && -d "$TEMP_DIR" ]]; then
        rm -rf -- "$TEMP_DIR"
    fi
}
trap cleanup EXIT INT TERM

activate_conda_environment "$CONDA_ENV_NAME"
configure_model_cache
PYTHON_BIN="${PYTHON:-${CONDA_PREFIX}/bin/python}"
if [[ "${SMOKE_ONLY:-0}" == 1 ]]; then
    exec "$PYTHON_BIN" "$SUBPLAN_DIR/run" "${EXTRA_OPTS[@]}" "${CONFIG_ARGS[@]}" \
        --smoke-run --output-format "${SMOKE_OUTPUT_FORMAT:-text}"
fi
TEMP_DIR="$(mktemp -d -t subplan_landscape_submit.XXXXXX)"
SAVE_ARGS=(--save-config-yaml "${TEMP_DIR}/config.yaml")
if [[ -n "$NO_SMOKE" ]]; then
    "$PYTHON_BIN" -c '
import sys
sys.path.insert(0, sys.argv[1])
from run.executor import build_parser
from run.landscape_configuration import load_landscape_spec
args = build_parser().parse_intermixed_args(sys.argv[2:])
spec = load_landscape_spec(config=args.config, config_yaml=args.config_yaml)
print(spec.model_dump_json())
' "$SUBPLAN_DIR" "${EXTRA_OPTS[@]}" "${CONFIG_ARGS[@]}" > "${TEMP_DIR}/config.yaml"
else
    export LLM_OPT_ARTIFACT_ROOT="${LLM_OPT_ARTIFACT_ROOT:-$COPY_BACK_DIR}"
    SMOKE_OUTPUT="$("$PYTHON_BIN" "$SUBPLAN_DIR/run" "${EXTRA_OPTS[@]}" "${CONFIG_ARGS[@]}" --smoke-run --output-format json)"
    tail -n 1 <<< "$SMOKE_OUTPUT" > "${TEMP_DIR}/smoke_run.json"
    jq -e 'select(.status == "ok") | .config | select(type == "object")' \
        "${TEMP_DIR}/smoke_run.json" > "${TEMP_DIR}/config.yaml"
    SAVE_ARGS+=(--save-smoke-json "${TEMP_DIR}/smoke_run.json")
fi
jq -e '.runtime.gpu_ids == null' "${TEMP_DIR}/config.yaml" >/dev/null || {
    echo "Slurm controls GPU visibility. Set runtime.gpu_ids to null." >&2; exit 1
}
DERIVED_CPUS="$(jq -er '.runtime.cpus + 2' "${TEMP_DIR}/config.yaml")"
CONFIG_GPUS="$(jq -er '.runtime.gpus' "${TEMP_DIR}/config.yaml")"
if (( CPUS_EXPLICIT )) && [[ "$CPUS" != "$DERIVED_CPUS" ]]; then
    echo "--cpus=${CPUS} disagrees with runtime.cpus + 2 = ${DERIVED_CPUS}." >&2; exit 1
fi
if (( GPUS_EXPLICIT )) && [[ "$GPUS" != "$CONFIG_GPUS" ]]; then
    echo "--gpus=${GPUS} disagrees with runtime.gpus=${CONFIG_GPUS}." >&2; exit 1
fi
CPUS="$DERIVED_CPUS"
GPUS="$CONFIG_GPUS"
SUBMIT_RUN_ARGS=(--config "{meta_dir}/config.yaml")

caller_cmd=""
for arg in "${ORIGINAL_CALLER_ARGS[@]}"; do
    if [[ "$arg" =~ ^[a-zA-Z0-9_./=:@-]+$ ]]; then
        caller_cmd+="${caller_cmd:+ }${arg}"
    else
        caller_cmd+="${caller_cmd:+ }'${arg//\'/\'\\\'\'}'"
    fi
done
export LLM_OPT_CALLER_COMMAND="$caller_cmd"

SLURM_OPTIONS=()
if [[ -n "$PARTITION" ]]; then SLURM_OPTIONS+=(--partition "$PARTITION"); fi
if [[ -n "$ACCOUNT" ]]; then SLURM_OPTIONS+=(--account "$ACCOUNT"); fi

scripts/slurm/submit.sh \
    --env "$CONDA_ENV_NAME" \
    "${SLURM_OPTIONS[@]}" \
    --gpus "$GPUS" \
    --cpus "$CPUS" \
    --mem "$MEMORY" \
    --time "$WALLTIME" \
    ${QOS:+--qos "$QOS"} \
    ${GRES_TYPE:+--gres-type "$GRES_TYPE"} \
    --job-name "$JOB_NAME" \
    --copy-back-dir "$COPY_BACK_DIR" \
    --entrypoint tests \
    --output-format "$OUTPUT_FORMAT" \
    ${NO_SMOKE:+--no-smoke} \
    ${PROMOTE:+--promote} \
    "${SAVE_ARGS[@]}" \
    -- "$SUBPLAN_DIR/run" \
    "${SUBMIT_RUN_ARGS[@]}"
