#!/usr/bin/env bash
set -euo pipefail

# Run from a configured build directory.
source ./ci/toolchain_env.sh
unset DEBUG
export CCACHE_DIR="${CCACHE_DIR:-$PWD/.ccache}"
export THREADS="${THREADS:-2}"

app=tests/regression/sgemm_tcu_op
logs="$PWD/$app/multicore_logs"
mkdir -p "$logs"
../configure

run_case() {
  local cores=$1 m=$2 n=$3 mode=$4
  local dxa_units=${DXA_UNITS:-$cores}
  local name="${cores}c_${dxa_units}dxa_${m}x${n}x256_s${mode}"
  local hardware="-DNUM_CORES=$cores -DNUM_DXA_UNITS=$dxa_units -DNUM_WARPS=4 -DNUM_THREADS=32 -DEXT_TCU_ENABLE -DTCU_TYPE_DPI -DTCU_OP -DEXT_DXA_ENABLE"
  local config="$hardware -DITYPE=fp16 -DOTYPE=fp32 -DSGEMM_CONST_M=$m -DSGEMM_CONST_N=$n -DSGEMM_CONST_K=256 -DSGEMM_CONST_SPARSITY=$mode"
  echo "Running $name"
  make -C "$app" clean > "$logs/$name.build.log" 2>&1
  CONFIGS="$config" make -C "$app" >> "$logs/$name.build.log" 2>&1
  CONFIGS="$hardware" ./ci/blackbox.sh --driver=xrt --app=sgemm_tcu_op \
    --args="-m$m -n$n -k256 -s$mode -a0.5 -b0.5" > "$logs/$name.log" 2>&1
  local tiles=$(( (m / 32) * (n / 32) ))
  local groups=$(( cores < tiles ? cores : tiles ))
  awk -v expected="$groups" '
    /^Workgroup / {
      ++count;
      split($3, cycles, "=");
      split($4, instructions, "=");
      if (cycles[2] + 0 <= 0 || instructions[2] + 0 <= 0) bad = 1;
    }
    END { exit (bad || count != expected); }
  ' "$logs/$name.log"
  grep -E 'Workgroup |Participating cores:|Kernel body cycles:|PASSED' "$logs/$name.log"
}

if (( $# == 0 )); then
  set -- 2 1
fi
for cores in "$@"; do
  for mode in 0 1 2; do
    run_case "$cores" 64 64 "$mode"
  done
done

for mode in 0 2; do
  run_case 2 32 96 "$mode"
  run_case 2 32 32 "$mode"
done
