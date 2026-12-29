#!/bin/bash
# UAI 2027 campaign: run with bash, not sbatch, on a login node in the repository root.
#   bash queue.sh smoke [--dry-run]                      every unit once, tiny settings, one GPU
#   bash queue.sh essential|full|optional [--dry-run]    submit what is missing; repeat to resume
#   bash queue.sh status [essential|full|optional]       finished records, failures, queued jobs
#   bash queue.sh analyze [--dry-run]                    tables and figures on a CPU node
# Leonardo is the default. Set ACCOUNT, PARTITION, QOS, SMOKE_QOS, ANALYSIS_PARTITION, THROTTLE,
# VENV_PATH, UAI_RESULTS or UAI_CACHE to change it; an empty value drops the Slurm option.
# See experiments/uai2027/README.md. Everything below is for sbatch and works as before.
#
# Classical forgetting (default), archived apple tasks; King's CREATE or CINECA Leonardo.
# Download once on a network-enabled node:
#   python -m experiments.configs.classical_unlearning --download
# Submit from the repository root, with the cluster's own options on the command line:
#   CREATE:   sbatch --partition=gpu queue.sh
#   Leonardo: sbatch --account=CASD_prod --partition=boost_usr_prod --qos=boost_qos_lprod queue.sh
# Modules: CINECA's profile/deeplrn + cineca-ai where profile/deeplrn exists; on CREATE
# none unless PYTHON_MODULE / CUDA_MODULE name one. Pass VENV_PATH if venv/ is elsewhere.
# Classical tasks always keep initialization/original/gold checkpoints.
# For the old apple tasks only: KEEP_CHECKPOINTS=1 keeps *.pt; KEEP_SCORES=1
# also keeps full per-coordinate scores (~165 MB per seed).
#
# Array map:
#   0-2    pilot seeds 3000-3002: controls on the existing job-38148587 checkpoints
#          (c5 c1 c2 diagonal c4 at ranks 20/40/80), then audit, compact, delete *.pt.
#          Completed in job 64858158; the pilot checkpoints are deleted, so the default
#          array below excludes all completed apple tasks.
#   3-14   seeds 3003-3014, standard recipe: train; core, orange-swap, cross-superclass
#          swap, leverage and random arms; controls c5 c1 c2 diagonal c4 (ranks 40/80);
#          audit, compact, delete *.pt.
#   15-17  seeds 3003-3005, regularized recipe (augmentation + weight decay 5e-4):
#          train; main arms; controls c5 c2; audit, compact, delete *.pt.
#   18-19  CIFAR-10 class 5 deletion: core / diagonal
#   20-21  CIFAR-10 random-client deletion: core / diagonal
#   22-23  CIFAR-10 Dirichlet(alpha=0.8)-client deletion: core / diagonal
# Classical: 12 seeds (4000-4011), ten clients, gold + matched random + fine-tuning,
# 64 shared LiRA shadows per task; see analysis/tmlr_review_2026-11-23/classical_protocol.md.
# Classical wall time has not been measured; trial one task before the full batch.
# Old apple tasks can be selected explicitly with --array; their data require
# python -m experiments.configs.cifar100_within_class --download.
#
# PRE-SPECIFIED PRIMARY CONTRAST, fixed 2026-11-13; amended 2026-11-20 (seeds 3003-3009
# -> 3003-3014, nothing else) before any confirmatory seed was trained. Source of
# truth: PRIMARY_CONTRAST in experiments/configs/cifar100_within_class.py.
#   endpoint  apple accuracy closure (NFS_TargetAcc, paper Eq. 55)
#   contrast  core at 10% minus layer-matched random interpolated, within each seed,
#             to core's retained test accuracy (random at 8/10/15/20/30/40%;
#             no extrapolation: unbracketed seeds are excluded and reported)
#   test      two-sided one-sample t-test over seeds 3003-3014 (standard recipe),
#             alpha 0.05; exact sign-flip test as a robustness check.
#   Pilot seeds 3000-3002, the regularized runs and all other contrasts are descriptive.

#SBATCH --job-name=classical_unlearn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=18-23%3
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail

PILOT_SEEDS=(3000 3001 3002)
NEW_SEEDS=(3003 3004 3005 3006 3007 3008 3009 3010 3011 3012 3013 3014)
REGULARIZED_SEEDS=(3003 3004 3005)
PILOT_JOB="${PILOT_JOB:-38148587}"
OUTPUT_ROOT="${OUTPUT_ROOT:-stat_tests/CIFAR100_within_class}"
REGULARIZED_ROOT="${REGULARIZED_ROOT:-stat_tests/CIFAR100_within_class_regularized}"
MODULE="experiments.configs.cifar100_within_class"
CLASSICAL_MODULE="experiments.configs.classical_unlearning"
CLASSICAL_ROOT="${CLASSICAL_ROOT:-stat_tests/Classical_unlearning}"

snapshot_source() {  # Record exactly the code this task runs, untracked files included.
    local dir="$1"
    git rev-parse HEAD > "${dir}/source_revision.txt"
    git status --short > "${dir}/source_status.txt"
    local files
    files="$({ git ls-files --cached --others --exclude-standard -- experiments fisherunlearn analysis validation queue.sh \
               | grep -E '\.(py|sh)$' || true; } | while read -r file; do
                   if [[ -e "${file}" ]]; then echo "${file}"; fi  # skip tracked files deleted locally
               done)"
    {
        git diff HEAD
        { git ls-files --others --exclude-standard -- experiments fisherunlearn analysis validation \
            | grep -E '\.py$' || true; } | while read -r file; do
            git diff --no-index -- /dev/null "${file}" || true
        done
    } > "${dir}/source.diff"
    printf '%s\n' "${files}" | tar -czf "${dir}/source.tar.gz" -T -
}

# ---------------------------------------------------------------- UAI 2027 campaign, login node
# Account, partition and QoS are those of the sbatch line above. The serial partition (4 cores,
# 30 GB, 4 h, no GPU) and the debug QoS (30 min) are in CINECA's Leonardo documentation.
ACCOUNT="${ACCOUNT-CASD_prod}"
PARTITION="${PARTITION-boost_usr_prod}"
QOS="${QOS-boost_qos_lprod}"
SMOKE_QOS="${SMOKE_QOS-boost_qos_dbg}"
ANALYSIS_PARTITION="${ANALYSIS_PARTITION-lrd_all_serial}"
THROTTLE="${THROTTLE:-12}"  # running tasks per array, one GPU each
UAI_LOGS="${UAI_RESULTS:-stat_tests/UAI2027}/logs/slurm"
UAI_PYTHON="${VENV_PATH:-venv}/bin/python"

plan() {  # standard library only: the system Python will do if the venv needs modules to start
    if "${UAI_PYTHON}" -c pass 2>/dev/null; then
        "${UAI_PYTHON}" -m experiments.configs.uai2027 "$@"
    else
        python3 -m experiments.configs.uai2027 "$@"
    fi
}

submit() {  # submit NAME STAGE OPTION...: queue one campaign job and print its id
    local name="uai_$1" stage="$2" id
    shift 2
    # --wrap keeps this file's #SBATCH header (its array, GPU and wall time) out of the campaign.
    local command=(sbatch --parsable --job-name="${name}" --nodes=1 --ntasks=1 --requeue --open-mode=append
        ${ACCOUNT:+--account="${ACCOUNT}"} --export="ALL,UAI_STAGE=${stage},UAI_MODE=${MODE}" "$@"
        --wrap="bash queue.sh")
    if [[ -n "${DRY_RUN}" ]]; then
        { printf '%q ' "${command[@]}"; echo; } >&2
        echo "<${name}>"
        return
    fi
    id="$("${command[@]}")" || return
    echo "submitted ${name}: job ${id%%;*}" >&2
    echo "${id%%;*}"
}

campaign() {
    local verb="$1" MODE="essential" DRY_RUN="" golds seeds queued source_dir dependency="" seed_time="04:00:00"
    shift
    case "${verb}" in
        essential) ;;
        full|optional) MODE="${verb}"; seed_time="08:00:00" ;;
        status) if (( $# )); then MODE="$1"; shift; fi ;;
        smoke|analyze) ;;
        *) sed -n '2,9p' queue.sh >&2; return 2 ;;
    esac
    if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
    if (( $# )); then sed -n '2,9p' queue.sh >&2; return 2; fi

    if [[ "${verb}" == status ]]; then
        plan status "${MODE}"
        if command -v squeue >/dev/null; then
            squeue --user="$(id -un)" --name=uai_smoke,uai_golds,uai_seeds,uai_analysis \
                --format='%.20i %.14j %.10T %.12M %R'
        fi
        return
    fi

    # A dry run reports every problem and still shows the commands; a real one stops at the first.
    if [[ ! -x "${UAI_PYTHON}" ]]; then
        echo "ERROR: no Python environment at ${VENV_PATH:-venv}; set VENV_PATH" >&2
        [[ -n "${DRY_RUN}" ]] || return 2
    fi
    if [[ "${verb}" != analyze ]]; then
        plan preflight "${MODE}" || [[ -n "${DRY_RUN}" ]] || return 2
    fi
    [[ -n "${DRY_RUN}" ]] || mkdir -p "${UAI_LOGS}"

    local gpu=(--partition="${PARTITION}" --gres=gpu:1 --cpus-per-task=8 --mem=120G)
    local analysis=(analysis analyze ${ANALYSIS_PARTITION:+--partition="${ANALYSIS_PARTITION}"}
        --cpus-per-task=4 --mem=16G --time=01:00:00 --output="${UAI_LOGS}/%x-%j.out")
    if [[ "${verb}" == smoke ]]; then
        submit smoke smoke "${gpu[@]}" ${SMOKE_QOS:+--qos="${SMOKE_QOS}"} --time=00:30:00 \
            --output="${UAI_LOGS}/%x-%j.out" >/dev/null
        return
    elif [[ "${verb}" == analyze ]]; then
        submit "${analysis[@]}" >/dev/null
        return
    fi

    if [[ -z "${DRY_RUN}" ]]; then
        queued="$(squeue --noheader --user="$(id -un)" --name=uai_golds,uai_seeds --format='%i %j %T')"
        if [[ -n "${queued}" ]]; then
            printf 'Campaign jobs are still queued; two copies would write the same records:\n%s\n' "${queued}" >&2
            return 2
        fi
        plan freeze
        source_dir="${UAI_RESULTS:-stat_tests/UAI2027}/source/$(date +%Y%m%dT%H%M%S)"
        mkdir -p "${source_dir}"
        snapshot_source "${source_dir}"
    fi
    plan estimate "${MODE}"
    golds="$(plan pending --stage golds)"
    seeds="$(plan pending "${MODE}" --stage seeds)"
    # Golds and seed jobs share nothing, so both arrays run at once. The analysis waits for both to
    # end, whatever their outcome, and reports what is still missing.
    if [[ -n "${golds}" ]]; then
        dependency+=":$(submit golds golds "${gpu[@]}" ${QOS:+--qos="${QOS}"} --time=02:00:00 \
            --array="${golds}%${THROTTLE}" --output="${UAI_LOGS}/%x-%A_%a.out")"
    fi
    if [[ -n "${seeds}" ]]; then
        dependency+=":$(submit seeds seeds "${gpu[@]}" ${QOS:+--qos="${QOS}"} --time="${seed_time}" \
            --array="${seeds}%${THROTTLE}" --output="${UAI_LOGS}/%x-%A_%a.out")"
    fi
    submit "${analysis[@]}" ${dependency:+--dependency="afterany${dependency}"} >/dev/null
}

if (( $# )); then
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        echo "sbatch queue.sh takes no arguments. For the campaign: bash queue.sh $*" >&2
        exit 2
    fi
    cd "${PROJECT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"
    campaign "$@"
    exit
fi

if [[ -z "${UAI_STAGE:-}" ]]; then  # submit() sets it for campaign jobs
    TASK="${SLURM_ARRAY_TASK_ID:?Submit as an array job; the header sets --array}"
    if [[ ! "${TASK}" =~ ^([0-9]|1[0-9]|2[0-3])$ ]]; then
        echo "Array index ${TASK} must be in 0-23." >&2
        exit 2
    fi
fi

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
cd "${PROJECT_DIR}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${OMP_NUM_THREADS}"
export PYTHONUNBUFFERED=1

module purge
CINECA_TORCHVISION_ROOT=""
if module is-avail profile/deeplrn; then  # CINECA Leonardo
    module load profile/deeplrn
    module load "${CINECA_AI_MODULE:-cineca-ai}"
    # Preserve cineca-ai's nonstandard torchvision source directory.
    CINECA_TORCHVISION_ROOT="$(python - <<'PY'
from pathlib import Path
import torchvision
print(Path(torchvision.__file__).resolve().parent.parent)
PY
)"
else  # King's CREATE (AlmaLinux 10): no modules by default; pip's torch bundles CUDA
    if [[ -n "${PYTHON_MODULE:-}" ]]; then module load "${PYTHON_MODULE}"; fi
    if [[ -n "${CUDA_MODULE:-}" ]]; then module load "${CUDA_MODULE}"; fi
fi

VENV_PATH="${VENV_PATH:-${PROJECT_DIR}/venv}"
if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
    echo "Python environment not found at ${VENV_PATH}." >&2
    exit 2
fi
source "${VENV_PATH}/bin/activate"
PYTHON="${VENV_PATH}/bin/python"
if [[ -n "${CINECA_TORCHVISION_ROOT}" ]]; then
    export PYTHONPATH="${CINECA_TORCHVISION_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi

if [[ "${UAI_STAGE:-}" == analyze ]]; then  # CPU node, no torch needed
    "${PYTHON}" -u -m experiments.uai2027.report
    exit
fi

"${PYTHON}" - <<'PY'
import torch
import torchvision
import backpack
import sklearn
from experiments.configs.cifar100_within_class import (
    CONFIRMATORY_SEEDS, PILOT_SEEDS, PRIMARY_CONTRAST, REGULARIZED_SEEDS)
assert torch.cuda.is_available(), 'PyTorch cannot access the allocated GPU'
assert PILOT_SEEDS == (3000, 3001, 3002) and CONFIRMATORY_SEEDS == tuple(range(3003, 3015))
assert REGULARIZED_SEEDS == (3003, 3004, 3005)
assert PRIMARY_CONTRAST['seeds'] == list(CONFIRMATORY_SEEDS), 'pre-specified seeds changed'
PY

if [[ -n "${UAI_STAGE:-}" ]]; then
    export SRUN_CPUS_PER_TASK="${OMP_NUM_THREADS}"  # since Slurm 22.05 srun ignores SLURM_CPUS_PER_TASK
    if [[ "${UAI_STAGE}" == smoke ]]; then
        srun "${PYTHON}" -u -m experiments.uai2027.campaign smoke
        UAI_RESULTS=stat_tests/UAI2027_smoke "${PYTHON}" -u -m experiments.uai2027.report
    else
        srun "${PYTHON}" -u -m experiments.uai2027.campaign "${UAI_STAGE}" \
            --task "${SLURM_ARRAY_TASK_ID}" --mode "${UAI_MODE}"
    fi
    exit
fi

finalize() {  # Audit and compact; delete *.pt only after every check passed.
    local flags=(--delete-checkpoints)
    if [[ "${KEEP_CHECKPOINTS:-0}" == 1 ]]; then
        flags=()
    fi
    if [[ "${KEEP_SCORES:-0}" == 1 ]]; then  # full float32 score vectors, ~165 MB per seed
        flags+=(--keep-scores)
    fi
    srun "${PYTHON}" -u -m experiments.within_class_finalize --experiment "$1" --controls "$2" \
        --device cuda ${flags[@]+"${flags[@]}"}
}

pilot_controls() {
    local seed="$1"
    local job_dir="${OUTPUT_ROOT}/seed_${seed}_job_${PILOT_JOB}"
    local experiment="${job_dir}/experiment"
    for file in original.pt initial.pt scores.pt core_10_mask.pt results.json; do
        if [[ ! -f "${experiment}/${file}" ]]; then
            echo "Pilot artifact missing: ${experiment}/${file}" >&2
            exit 2
        fi
    done
    local controls_job="${job_dir}/controls_job_${SLURM_ARRAY_JOB_ID}"
    if [[ -e "${controls_job}" ]]; then
        echo "Output directory already exists: ${controls_job}." >&2
        exit 2
    fi
    mkdir -p "${controls_job}"
    snapshot_source "${controls_job}"
    srun "${PYTHON}" -u -m "${MODULE}" --seed "${seed}" --preflight
    # Rank 20 is recomputed for the cross-superclass control at the source rank.
    srun "${PYTHON}" -u -m experiments.within_class_controls --source "${experiment}" \
        --output "${controls_job}/controls" --stages c5 c1 c2 diagonal c4 --ranks 20 40 80 --device cuda
    finalize "${experiment}" "${controls_job}/controls"
}

new_seed() {
    local variant="$1" seed="$2" root="$3"
    shift 3
    local job_dir="${root}/seed_${seed}_job_${SLURM_ARRAY_JOB_ID}"
    if [[ -e "${job_dir}" ]]; then
        echo "Output directory already exists: ${job_dir}. Choose a new output root." >&2
        exit 2
    fi
    mkdir -p "${job_dir}"
    snapshot_source "${job_dir}"
    "${PYTHON}" -m "${MODULE}" --seed "${seed}" --variant "${variant}" --save-models --describe \
        > "${job_dir}/protocol.json"
    # Compute nodes are offline; check all cached data before any long training.
    srun "${PYTHON}" -u -m "${MODULE}" --seed "${seed}" --preflight
    srun "${PYTHON}" -u -m "${MODULE}" --seed "${seed}" --smoke --device cuda
    srun "${PYTHON}" -u -m "${MODULE}" --seed "${seed}" --variant "${variant}" --save-models \
        --device cuda --output "${job_dir}/experiment"
    srun "${PYTHON}" -u -m experiments.within_class_controls --source "${job_dir}/experiment" \
        --output "${job_dir}/controls" "$@" --device cuda
    finalize "${job_dir}/experiment" "${job_dir}/controls"
}

classical_suite() {
    local suite job_dir
    suite="$("${PYTHON}" -m "${CLASSICAL_MODULE}" --name "$((TASK - 18))")"
    job_dir="${CLASSICAL_ROOT}/${suite}_job_${SLURM_ARRAY_JOB_ID}"
    if [[ -e "${job_dir}" ]]; then
        echo "Output directory already exists: ${job_dir}. Choose a new output root." >&2
        exit 2
    fi
    mkdir -p "${job_dir}"
    snapshot_source "${job_dir}"
    "${PYTHON}" -m "${CLASSICAL_MODULE}" --suite "${suite}" --save-models --describe \
        > "${job_dir}/protocol.json"
    # Smoke also verifies that CIFAR-10 is cached before any shadow training.
    srun "${PYTHON}" -u -m "${CLASSICAL_MODULE}" --suite "${suite}" --smoke --device cuda
    srun "${PYTHON}" -u -m "${CLASSICAL_MODULE}" --suite "${suite}" --save-models \
        --output "${job_dir}"
    # The runner catches individual case failures; audit completeness before success.
    # Slow unlearning is a scientific outcome, not grounds for rejecting a run.
    srun "${PYTHON}" -u validation/accuracy_audit/analyze_saved_cifar.py \
        --input "${job_dir}/${suite}" --output "${job_dir}/audit" --allow-inefficient
    touch "${job_dir}/COMPLETE"
}

if (( TASK >= 18 )); then
    classical_suite
elif (( TASK <= 2 )); then
    pilot_controls "${PILOT_SEEDS[TASK]}"
elif (( TASK <= 14 )); then
    new_seed standard "${NEW_SEEDS[TASK - 3]}" "${OUTPUT_ROOT}" \
        --stages c5 c1 c2 diagonal c4 --ranks 40 80
else
    new_seed regularized "${REGULARIZED_SEEDS[TASK - 15]}" "${REGULARIZED_ROOT}" --stages c5 c2
fi
