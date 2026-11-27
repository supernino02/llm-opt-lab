#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# Slurm runs a spooled copy of this script. The submitted working directory
# still points to the shared checkout.
if [[ ! -f "$script_dir/common.sh" && -n "${SLURM_JOB_ID:-}" ]]; then
    script_dir="$(pwd -P)/scripts/slurm"
fi
repo="$(cd -- "$script_dir/../.." && pwd -P)"
source "$script_dir/common.sh"

environment=ES
output=""
format=tar
threads=4
mode=auto
parsable=0
check_stale=0
auto_if_stale=0
slurm_options=()
while (( $# )); do
    case "$1" in
        --env|--output|--format|--threads|--cpus|--partition|--account|--qos|--time|--mem)
            (( $# > 1 )) && [[ -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
            ;;
    esac
    case "$1" in
        --env) environment="$2"; shift 2 ;;
        --output) output="$2"; shift 2 ;;
        --format) format="$2"; shift 2 ;;
        --threads|--cpus) threads="$2"; shift 2 ;;
        --partition|--account|--qos|--time|--mem) slurm_options+=("$1=$2"); shift 2 ;;
        --local) mode=local; shift ;;
        --submit) mode=submit; shift ;;
        --parsable) parsable=1; shift ;;
        --check-stale) check_stale=1; shift ;;
        --auto-if-stale) auto_if_stale=1; shift ;;
        -h|--help)
            cat <<'EOF'
Usage: scripts/slurm/pack_env.sh [options]
  --env NAME             Conda environment or prefix (default: ES)
  --output FILE          Archive path (default: artifacts/slurm/envs/NAME.tar)
  --format tar|tar.gz     Relocatable archive format
  --threads N            Packing workers (default: 4)
  --local                Pack in the current allocation using conda-pack
  --submit               Submit packaging to Slurm
  --auto-if-stale        Only pack a missing or outdated archive
  --check-stale          Print STALE or UP_TO_DATE
  --parsable             Print only the Slurm job ID in submit mode
  --partition, --account, --qos, --time, --mem
                         Optional scheduler parameters for the packing job

REALLMS_ENV_ARCHIVE_DIR overrides the default archive directory. When no mode
is specified, packing runs inside the current Slurm allocation or is submitted
as a separate job.
EOF
            exit 0 ;;
        *) echo "Unknown packaging argument: $1" >&2; exit 2 ;;
    esac
done
[[ "$format" == tar || "$format" == tar.gz ]] || { echo 'Use tar or tar.gz.' >&2; exit 2; }
[[ "$threads" =~ ^[1-9][0-9]*$ ]] || { echo 'Threads must be a positive integer.' >&2; exit 2; }
environment="${environment%/}"
archive_dir="${REALLMS_ENV_ARCHIVE_DIR:-${REALLMS_SLURM_ROOT:-${repo}/artifacts/slurm}/envs}"
output="$(realpath -m -- "${output:-${archive_dir}/${environment##*/}.${format}}")"

activate_conda_environment "$environment"
archive_is_stale() {
    [[ -f "$output" ]] || return 0
    local source
    for source in "$CONDA_PREFIX"/conda-meta/history "$CONDA_PREFIX"/bin "$CONDA_PREFIX"/lib/python*/site-packages; do
        if [[ "$source" -nt "$output" ]]; then return 0; fi
    done
    return 1
}
if (( check_stale )); then
    if archive_is_stale; then echo STALE; exit 0; fi
    echo UP_TO_DATE
    exit 1
fi
if (( auto_if_stale )) && ! archive_is_stale; then
    if (( ! parsable )); then echo "Archive is current: $output"; fi
    exit 0
fi

mkdir -p -- "$(dirname -- "$output")"
if [[ "$mode" == submit || ( "$mode" == auto && -z "${SLURM_JOB_ID:-}" ) ]]; then
    archive_id="$(printf '%s' "$output" | sha256sum)"
    job_name="pack-${archive_id:0:12}"
    active_job="$(squeue --noheader --user "$(id -un)" --name "$job_name" --format '%i' | head -n 1 || true)"
    if [[ -z "$active_job" ]]; then
        receipt="$(sbatch --parsable --job-name="$job_name" --cpus-per-task="$threads" \
            --time=01:00:00 --mem=16G "${slurm_options[@]}" --chdir="$repo" --output="${output}.%j.log" \
            "$script_dir/pack_env.sh" --local --env "$environment" --output "$output" \
            --threads "$threads" --format "$format")"
        active_job="${receipt%%;*}"
    fi
    [[ "$active_job" =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm job ID: $active_job" >&2; exit 1; }
    if (( parsable )); then echo "$active_job"; else echo "Conda packing job: $active_job"; fi
    exit 0
fi

packer="$(command -v conda-pack || true)"
if [[ -z "$packer" && -n "${CONDA_EXE:-}" && -x "${CONDA_EXE%/*}/conda-pack" ]]; then
    packer="${CONDA_EXE%/*}/conda-pack"
fi
if [[ -z "$packer" ]]; then
    echo 'A relocatable archive requires conda-pack in the selected environment or Conda base.' >&2
    exit 1
fi

temporary="$(mktemp -d -- "$(dirname -- "$output")/.conda-pack.XXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT
"$packer" -p "$CONDA_PREFIX" -o "$temporary/environment.$format" --format "$format" --n-threads "$threads"
mv -f -- "$temporary/environment.$format" "$output"
echo "Conda archive: $output"
