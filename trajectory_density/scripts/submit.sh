#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SUBPLAN_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
REPOSITORY_ROOT="$(cd -- "$SUBPLAN_DIR/.." && pwd -P)"
source "$REPOSITORY_ROOT/scripts/slurm/common.sh"
CONDA_ENV_NAME="ES"
caller_cmd="$0"
for arg in "$@"; do
    if [[ "$arg" =~ ^[a-zA-Z0-9_./=:@-]+$ ]]; then
        caller_cmd+=" $arg"
    else
        caller_cmd+=" '${arg//\'/\'\\\'\'}'"
    fi
done
export LLM_OPT_CALLER_COMMAND="$caller_cmd"

PARTITION=""
WALLTIME=""
MEMORY=32G
ACCOUNT=""
QOS=""
GRES_TYPE=""
COPY_BACK_DIR="${LLM_OPT_SLURM_ROOT:-${REPOSITORY_ROOT}/artifacts/slurm}/trajectory"
JOB_NAME=trajectory-density
OUTPUT_DIR=""
INSPECT=0
SMOKE_RUN=0
PIPELINE_ARGS=()
while (( $# )); do
    case "$1" in
        --env=*|--partition=*|--time=*|--mem=*|--account=*|--qos=*|--gres-type=*|--copy-back-dir=*|--job-name=*|--output-dir=*)
            set -- "${1%%=*}" "${1#*=}" "${@:2}"
            continue ;;
        --env|--partition|--time|--mem|--account|--qos|--gres-type|--copy-back-dir|--job-name|--output-dir)
            if (( $# < 2 )); then echo "Missing value for $1" >&2; exit 2; fi
            case "$1" in
                --env) CONDA_ENV_NAME="$2" ;;
                --partition) PARTITION="$2" ;;
                --time) WALLTIME="$2" ;;
                --mem) MEMORY="$2" ;;
                --account) ACCOUNT="$2" ;;
                --qos) QOS="$2" ;;
                --gres-type) GRES_TYPE="$2" ;;
                --copy-back-dir) COPY_BACK_DIR="$2" ;;
                --job-name) JOB_NAME="$2" ;;
                --output-dir) OUTPUT_DIR="$2" ;;
            esac
            shift 2 ;;
        --inspect) INSPECT=1; shift ;;
        --smoke-run) SMOKE_RUN=1; shift ;;
        --help|-h)
            echo 'Usage: trajectory_density/scripts/submit.sh [--env ES] [Slurm options] [--inspect] [trajectory arguments]'
            echo 'See python -m trajectory_density.run --help for trajectory options.'
            exit 0 ;;
        *) PIPELINE_ARGS+=("$1"); shift ;;
    esac
done
WALLTIME="${WALLTIME:-04:00:00}"
activate_conda_environment "$CONDA_ENV_NAME"
configure_model_cache
PYTHON_BIN="${PYTHON:-${CONDA_PREFIX}/bin/python}"
# The execution CLI owns configuration/source inspection; all scheduler logic stays here.
# Inspect before changing directories so relative CLI paths retain their meaning.
REPORT="$("$PYTHON_BIN" "$SUBPLAN_DIR/run" "${PIPELINE_ARGS[@]}" --inspect)"
CONFIG="$(jq -ce '.config | select(type == "object")' <<< "$REPORT")"
SOURCE_DIR="$(jq -r '.source' <<< "$REPORT")"
if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$SOURCE_DIR/.trajectory_density/$(jq -r '.experiment.name' <<< "$CONFIG")"
fi
OUTPUT_DIR="$(realpath -m -- "$OUTPUT_DIR")"
COPY_BACK_DIR="$(realpath -m -- "$COPY_BACK_DIR")"
if [[ "$OUTPUT_DIR" == "$SOURCE_DIR" || "$OUTPUT_DIR" == "$SOURCE_DIR/"* ]] &&
    [[ "$OUTPUT_DIR" != "$SOURCE_DIR/.trajectory_density/"* ]]; then
    echo "Output inside the source experiment must be beneath .trajectory_density/" >&2; exit 2
fi
CPUS="$(jq -r '.runtime.cpus + 2' <<< "$CONFIG")"
GPUS="$(jq -r '.runtime.gpus' <<< "$CONFIG")"
# JSON encoding preserves each structured value as one argument; never eval it.
mapfile -t FROZEN < <(jq -r 'to_entries[] | .key + "=" + (.value | tojson)' <<< "$CONFIG")
COMMAND=(bash scripts/slurm/submit.sh --env "$CONDA_ENV_NAME"
    --gpus "$GPUS" --cpus "$CPUS" --mem "$MEMORY" --time "$WALLTIME"
    --copy-back-dir "$COPY_BACK_DIR" --job-name "$JOB_NAME"
    --artifacts-link "$OUTPUT_DIR"
    --entrypoint tests --output-format json --no-smoke)
[[ -z "$PARTITION" ]] || COMMAND+=(--partition "$PARTITION")
[[ -z "$ACCOUNT" ]] || COMMAND+=(--account "$ACCOUNT")
[[ -z "$QOS" ]] || COMMAND+=(--qos "$QOS")
[[ -z "$GRES_TYPE" ]] || COMMAND+=(--gres-type "$GRES_TYPE")
COMMAND+=(-- -m trajectory_density.run --output-dir "$OUTPUT_DIR" "${FROZEN[@]}")
(( ! SMOKE_RUN )) || COMMAND+=(--smoke-run)
if (( INSPECT )); then
    jq -n --argjson config "$CONFIG" --args '{config: $config, command: $ARGS.positional}' -- "${COMMAND[@]}"
    exit 0
fi
cd -- "$REPOSITORY_ROOT"
exec "${COMMAND[@]}"
