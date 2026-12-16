#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

M="${M:-12800}"
N="${N:-19200}"
MAX_ITERS="${MAX_ITERS:-10}"

MPI_MODULE="${MPI_MODULE:-SpectrumMPI}"
WALLTIME="${WALLTIME:-00:15}"
CPU_QUEUE="${CPU_QUEUE:-short}"
GPU_QUEUE="${GPU_QUEUE:-short}"

mkdir -p lsf_jobs logs

submit_job() {
    local MODE="$1"   # seq | omp | mpi | hybrid | gpu
    local P="$2"      # MPI-процессов
    local T="$3"      # OpenMP-нитей
    local G="$4"      # GPU (0, 1 или 2)
    local EXE="$5"    # путь к бинарнику

    local TAG="${MODE}_M${M}_N${N}_P${P}_T${T}_G${G}_I${MAX_ITERS}"
    local LSF_FILE="$SCRIPT_DIR/lsf_jobs/${TAG}.lsf"
    local OUT_FILE="$SCRIPT_DIR/logs/${TAG}.%J.out"
    local ERR_FILE="$SCRIPT_DIR/logs/${TAG}.%J.err"

    local QUEUE="$CPU_QUEUE"
    local EXTRA_BSUB=""
    local RUN_CMD=""

    if [[ "$MODE" == "gpu" ]]; then
        QUEUE="$GPU_QUEUE"
        EXTRA_BSUB+=$'#BSUB -gpu "num='"${G}"$':mode=exclusive_process"\n'
        RUN_CMD="export OMP_NUM_THREADS=1; mpiexec \"${SCRIPT_DIR}/${EXE}\" ${M} ${N} none ${MAX_ITERS}"
    elif [[ "$MODE" == "seq" ]]; then
        EXTRA_BSUB+=$'#BSUB -R "affinity[core(1)]"\n'
        RUN_CMD="\"${SCRIPT_DIR}/${EXE}\" ${M} ${N} none ${MAX_ITERS}"
    elif [[ "$MODE" == "omp" ]]; then
        EXTRA_BSUB+=$'#BSUB -R "affinity[core('"${T}"$')]"\n'
        RUN_CMD="export OMP_NUM_THREADS=${T}; mpiexec --bind-to none --report-bindings -np 1 \"${SCRIPT_DIR}/${EXE}\" ${M} ${N} none ${MAX_ITERS}"
    elif [[ "$MODE" == "mpi" ]]; then
        EXTRA_BSUB+=$'#BSUB -R "affinity[core(1)]"\n'
        RUN_CMD="export OMP_NUM_THREADS=1; mpiexec --bind-to core --report-bindings -np ${P} \"${SCRIPT_DIR}/${EXE}\" ${M} ${N} none ${MAX_ITERS}"
    elif [[ "$MODE" == "hybrid" ]]; then
        EXTRA_BSUB+=$'#BSUB -R "affinity[core(1)]"\n'
        RUN_CMD="export OMP_NUM_THREADS=${T}; mpiexec --bind-to core --report-bindings -np ${P} \"${SCRIPT_DIR}/${EXE}\" ${M} ${N} none ${MAX_ITERS}"
    fi

    cat > "$LSF_FILE" <<EOF
#!/bin/bash -l
#BSUB -J "${TAG}"
#BSUB -n ${P}
#BSUB -R "span[hosts=1]"
${EXTRA_BSUB}#BSUB -q ${QUEUE}
#BSUB -W ${WALLTIME}
#BSUB -o "${OUT_FILE}"
#BSUB -e "${ERR_FILE}"

set -eo pipefail
cd "${SCRIPT_DIR}"

if type module >/dev/null 2>&1; then
    module load ${MPI_MODULE}
elif [[ -r /polusfs/setenv/setup.SMPI ]]; then
    source /polusfs/setenv/setup.SMPI
fi

${RUN_CMD}
EOF

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "=== ${TAG} ==="
        cat "$LSF_FILE"
    else
        bsub < "$LSF_FILE"
    fi
}

# 1. Последовательная
# submit_job seq    1  1  0 ./solver_seq

# 2. CPU
#submit_job omp    1  20 0 ./solver_hybrid
#submit_job mpi    20 1  0 ./solver_mpi
#submit_job hybrid 20 8  0 ./solver_hybrid

# 3. GPU
#submit_job gpu    1  1  1 ./solver_gpu
submit_job gpu    2  1  2 ./solver_gpu