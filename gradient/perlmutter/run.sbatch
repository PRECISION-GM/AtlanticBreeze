#!/bin/bash
#SBATCH --job-name=ena-fp32
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --no-requeue
#SBATCH --output=%x-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
src="$PWD/gradient/perlmutter"
mode=${1:?Expected gradient, short, or day}
input=$(realpath -e "${2:?Expected prepared input directory}")
out="${SCRATCH:?}/atlantic-$mode-$SLURM_JOB_ID"
mkdir "$out"
echo "Output $out"
case "$mode" in
    gradient) driver=atlantic_breeze_gradient_test.jl ;;
    short)    driver=calibrate_fp32.jl ;;
    day)      driver=calibrate_day_128.jl ;;
    *) echo "Choose gradient, short, or day" >&2; exit 2 ;;
esac
if [[ $mode != gradient ]]; then
    export ATL_DIRECTION
    ATL_DIRECTION=$(realpath -e "${3:?Expected a saved gradient.jls}")
    sha256sum "$ATL_DIRECTION" > "$out/direction.sha256"
fi
if [[ $mode != day ]]; then
    export ATLANTIC_WINDOW_STATE="${ATLANTIC_WINDOW_STATE:-$input/cloudy128.jls}"
    test -s "$ATLANTIC_WINDOW_STATE"
fi
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JULIA_LOAD_PATH="@:@stdlib" JULIA_PKG_PRECOMPILE_AUTO=0
export XLA_REACTANT_GPU_PREALLOCATE=false XLA_REACTANT_GPU_MEM_FRACTION=0.90
export XLA_FLAGS=--xla_disable_hlo_passes=multi_output_fusion
export ATL_PASS_SET=oa+deadresult ATL_BREEZE="$out/Breeze"
if [[ -n ${SLURM_JOB_END_TIME:-} ]]; then export ATL_END_TIME="$SLURM_JOB_END_TIME"; fi
if [[ $mode == gradient ]]; then
    export ATLANTIC_CHECK_GRADIENT="${ATLANTIC_CHECK_GRADIENT:-true}"
    if [[ ${ATL_DUMP_XLA:-false} == true ]]; then
        export XLA_FLAGS="$XLA_FLAGS --xla_dump_to=$out/xla-gradient --xla_dump_hlo_module_re=.*reactant_cost.*"
    fi
fi
mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sed -n '1p')
export ATL_DEVICE_BYTES=$((mib * 1024 * 1024))
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/hardware.csv"
step=(srun -n1 -c "$SLURM_CPUS_PER_TASK" --gpus-per-task=1)
julia=("${JULIA:-julia}" -O0 --startup-file=no)
"${step[@]}" "${julia[@]}" --project="$src" "$src/prepare_breeze.jl" "$out"
"${step[@]}" "${julia[@]}" --project="$out/environment" "$src/$driver" "$input" "$out"
