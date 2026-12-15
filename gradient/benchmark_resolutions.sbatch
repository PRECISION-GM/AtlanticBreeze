#!/bin/bash
# One allocation keeps the GPU model, node and CPU allocation fixed across resolutions.
# Setup Julia 1.13.5 and its isolated environment before submitting this job.
#SBATCH --job-name=atl-resolution
#SBATCH --partition=gpua100largex4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --time=1-04:00:00
#SBATCH --no-requeue

set -euo pipefail
R=${ATLANTIC_BENCHMARK_ROOT:?Set the isolated benchmark root}
S=${ATLANTIC_BENCHMARK_SOURCE:?Set the immutable source directory}
O="$R/runs/resolution-$SLURM_JOB_ID"
mkdir -p "$O"
test -f "$R/SETUP_PASSED"
test -f "$S/PREFLIGHT_PASSED"
source /shared/greg_aeolus_earth/compile-src/upstream-c02c14b5/env.sh
export JULIA_DEPOT_PATH="$R/depot:$JULIA_DEPOT_PATH"
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
export REACTANT_TINY_CACHE=1 REACTANT_TINY_HOST=1 REACTANT_DEDUPE_RAISED=1
export REACTANT_PASS_TIMING=1 ATL_PASS_SET=oa+deadresult
export XLA_REACTANT_GPU_PREALLOCATE=false
export XLA_FLAGS=--xla_disable_hlo_passes=multi_output_fusion
unset REACTANT_DUMP_BC MLIR_DUMP_DIR
J=( "$HOME/.juliaup/bin/julia" +1.13.5 -O0 --startup-file=no --project="$R/env" --compiled-modules=existing )
G="$S/gradient"
INPUT=${ATLANTIC_INPUT:-$HOME/AtlanticBreeze-data/interval-v2}
STATE=/shared/greg_aeolus_earth/AtlanticBreeze-restored-ic-20261212/window_state_n128_4fe67da.jls
STATE_SHA=0ea44d22145dcff382f974b5e12c6be41c2e2ad29cd51af87182470e2dabfeb5

"${J[@]}" "$G/prepare_resolution_states.jl" "$STATE" "$STATE_SHA" "$O/states" > "$O/state_setup.log" 2>&1
hostname > "$O/hardware.txt"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv >> "$O/hardware.txt"
lscpu >> "$O/hardware.txt"
cp "$R/environment.sha256" "$R/manifest.diff" "$S/source_commit.txt" "$S/source.sha256" "$O/"
sha256sum "$INPUT"/{interval.toml,faces.csv,initial.csv,forcing.csv} > "$O/inputs.sha256"

# A fresh process for each arm excludes executable reuse. Package caches were built in setup.
# Fixed 12.8 km domain, 155 levels, dt=1 s, 620 steps, 17 warm-rain controls and the same observations.
result=0
for nx in 16 32 64 128; do
    tag="nx${nx}-minutes10-budget16"
    "${J[@]}" -e 'using TOML; s=TOML.parsefile(ARGS[1])[ARGS[2]]; println(s["path"]); println(s["sha256"]); println(s["dx_m"])' \
        "$O/states/states.toml" "$nx" > "$O/state-$tag.txt"
    mapfile -t state < "$O/state-$tag.txt"
    export ATLANTIC_WINDOW_STATE="${state[0]}"
    export ATLANTIC_WINDOW_STATE_SHA256="${state[1]}"
    export ATLANTIC_DX="${state[2]}"
    export ATLANTIC_TIMING_FILE="$O/timing-$tag.toml"
    export ATLANTIC_CHECK_GRADIENT=true
    nvidia-smi > "$O/placement-$tag.txt"
    # Each case has a six-hour cap. Preserve a completed compile even if later execution fails.
    set +e
    /usr/bin/time -v timeout --signal=TERM --kill-after=120s 6h \
        "${J[@]}" -L "$U/assert_lib.jl" "$G/atlantic_breeze_gradient_test.jl" "$INPUT" "$nx" 16 10 \
        > "$O/$tag.log" 2>&1
    status=$?
    set -e
    printf '%s\t%s\n' "$tag" "$status" >> "$O/exit_codes.tsv"
    if [ "$status" -ne 0 ]; then result=1; fi
done
exit "$result"
