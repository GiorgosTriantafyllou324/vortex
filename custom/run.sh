#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
MAKE_LOCK_FILE="${MAKE_LOCK_FILE:-}"
export MAKE_LOCK_FILE

TOOLCHAIN_ENV="${BUILD_DIR}/ci/toolchain_env.sh"
if [[ ! -f "${TOOLCHAIN_ENV}" ]]; then
  echo "Missing configured toolchain environment: ${TOOLCHAIN_ENV}" >&2
  exit 1
fi
source "${TOOLCHAIN_ENV}"

CCACHE_DIR="${CCACHE_DIR:-${BUILD_DIR}/.ccache}"
mkdir -p "${CCACHE_DIR}"
export CCACHE_DIR

# Verilator can exit with status 255 when all host CPUs are used for this build.
THREADS="${THREADS:-${RTLSIM_BUILD_THREADS:-1}}"
export THREADS

M=64
N=64
K=64
SPARSITY=2
A_SPARSITY=0.5
B_SPARSITY=0.5
NUM_THREADS=32
ITYPE=fp16
OTYPE=fp32
WARPS=2
TESTS=sgemm_tcu_op
BLOCK_M=2
BLOCK_N=16
NUM_MULS=32
TILE_SIZE="${TILE_SIZE:-TILE_32_32}"
TCU_OP_MEM="${TCU_OP_MEM:-TCU_OP_MEM_SMEM}"
STEP_SKIPPING="${STEP_SKIPPING:-HW_STEPS}"
XBAR_QUEUE_DEPTH=2
PERF_CLASS=2
DEBUG_LEVEL=1
LOG_FILE=run.log
EXACT_LOG=0
DO_CLEAN=1
EXTRA_BUILD_CONFIGS=""
EXTRA_APP_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./custom/run.sh [options] [-- extra app args]

Options:
  -m <value>   Matrix M dimension (default: 64)
  -n <value>   Matrix N dimension (default: 64)
  -k <value>   Matrix K dimension (default: 64)
  -s <value>   Sparsity mode: 0, 1, or 2 (default: 2)
  -a <value>   A sparsity ratio in [0.0, 1.0] (default: 0.5)
  -b <value>   B sparsity ratio in [0.0, 1.0] (default: 0.5)
  -t <value>   Tests to run: sgemm_tcu_op, sgemm_tcu, sgemm_tcu_sp, or all (default: sgemm_tcu_op)
  -T <value>   NUM_THREADS compile-time constant (default: 32)
  -i <value>   ITYPE compile-time type (default: fp16)
  -o <value>   OTYPE compile-time type (default: fp32)
  -w <value>   blackbox --warps value (default: 2)
  -M <value>   FEOP BLOCK_M override (default: 2)
  -N <value>   FEOP BLOCK_N override (default: 16)
  -u <value>   FEOP multiplier count (default: 32)
  -z <value>   OP tile geometry (TILE_32_32 or TILE_16_16)
  -S <value>   OP step scheduling (HW_STEPS or SW_STEPS)
  -E <value>   OP memory path (TCU_OP_MEM_SMEM or TCU_OP_MEM_RF)
  -Q <value>   FEOP XBAR_QUEUE_DEPTH override (default: 2)
  -p <value>   blackbox --perf class (default: 2)
  -d <value>   blackbox --debug level (default: 1)
  -l <path>    blackbox log file relative to build/ (default: run.log)
  -L           Use the exact -l filename for a single test
  -C           Skip make clean
  -h           Show this help

Examples:
  ./custom/run.sh
  ./custom/run.sh -m 128 -n 64 -k 64 -s 1 -a 0.25 -b 0.5
  ./custom/run.sh -t all -m 32 -n 32 -k 64 -i fp8 -o fp32
  ./custom/run.sh -m 32 -n 32 -k 64 -s 0 -- -x
EOF
}

normalize_long_options() {
  local args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --all-tests)
        TESTS=all
        shift
        ;;
      --tests=*)
        TESTS="${1#*=}"
        shift
        ;;
      --tests)
        if [[ $# -lt 2 ]]; then
          echo "Missing argument for --tests" >&2
          usage >&2
          exit 1
        fi
        TESTS="$2"
        shift 2
        ;;
      --threads=*)
        args+=("-T" "${1#*=}")
        shift
        ;;
      --threads)
        if [[ $# -lt 2 ]]; then
          echo "Missing argument for --threads" >&2
          usage >&2
          exit 1
        fi
        args+=("-T" "$2")
        shift 2
        ;;
      --debug=*)
        args+=("-d" "${1#*=}")
        shift
        ;;
      --debug)
        if [[ $# -lt 2 ]]; then
          echo "Missing argument for --debug" >&2
          usage >&2
          exit 1
        fi
        args+=("-d" "$2")
        shift 2
        ;;
      --help)
        usage
        exit 0
        ;;
      --)
        args+=("$@")
        break
        ;;
      *)
        args+=("$1")
        shift
        ;;
    esac
  done

  set -- "${args[@]}"
  NORMALIZED_ARGS=("$@")
}

make_suffixed_log() {
  local log_file="$1"
  local suffix="$2"
  local dir base stem ext

  dir="$(dirname "${log_file}")"
  base="$(basename "${log_file}")"
  if [[ "${base}" == *.* ]]; then
    stem="${base%.*}"
    ext=".${base##*.}"
  else
    stem="${base}"
    ext=""
  fi

  if [[ "${dir}" == "." ]]; then
    printf '%s%s%s\n' "${stem}" "${suffix}" "${ext}"
  else
    printf '%s/%s%s%s\n' "${dir}" "${stem}" "${suffix}" "${ext}"
  fi
}

run_locked_make() {
  if [[ -n "${MAKE_LOCK_FILE}" ]]; then
    flock "${MAKE_LOCK_FILE}" "$@"
  else
    "$@"
  fi
}

run_ip_test() {
  local app="$1"
  local log_file="$2"
  local app_build_dir="tests/regression/${app}"

  if [[ ! -d "${app_build_dir}" ]]; then
    echo "Missing build wrapper: ${BUILD_DIR}/${app_build_dir}" >&2
    echo "Expected out-of-tree build directory for ${app} is not present." >&2
    exit 1
  fi

  if [[ "${DO_CLEAN}" -eq 1 ]]; then
    run_locked_make make -C "${app_build_dir}" clean || return $?
  fi

  local ip_build_configs="-DNUM_THREADS=${NUM_THREADS} -DITYPE=${ITYPE} -DOTYPE=${OTYPE}"
  local ip_runtime_configs="-DNUM_THREADS=${NUM_THREADS} -DEXT_TCU_ENABLE"
  local ip_app_args="-m${M} -n${N} -k${K}"

  echo "Build CONFIGS (${app}): ${ip_build_configs}"
  run_locked_make env CONFIGS="${ip_build_configs}" make -C "${app_build_dir}" || return $?

  echo "Runtime args (${app}): ${ip_app_args}"
  echo "Writing log (${app}): ${log_file}"
  local blackbox_cmd=(
    ./ci/blackbox.sh
    --driver=rtlsim \
    --app="${app}" \
    --warps="${WARPS}" \
    --log="${log_file}" \
    --args="${ip_app_args}"
  )

  blackbox_cmd+=(--perf="${PERF_CLASS}")

  if [[ "${DEBUG_LEVEL}" -ne 0 ]]; then
    blackbox_cmd+=(--debug="${DEBUG_LEVEL}")
  fi

  if [[ "${DEBUG_LEVEL}" -eq 0 ]]; then
    CONFIGS="${ip_runtime_configs}" "${blackbox_cmd[@]}" > "${log_file}" 2>&1 || return $?
  else
    CONFIGS="${ip_runtime_configs}" "${blackbox_cmd[@]}" || return $?
  fi
}

select_tests() {
  RUN_TCU_OP=0
  RUN_SGEMM_TCU=0
  RUN_SGEMM_TCU_SP=0

  local list="${TESTS//,/ }"
  local test

  for test in ${list}; do
    case "${test}" in
      all)
        RUN_TCU_OP=1
        RUN_SGEMM_TCU=1
        RUN_SGEMM_TCU_SP=1
        ;;
      sgemm_tcu_op|tcu_op|op)
        RUN_TCU_OP=1
        ;;
      sgemm_tcu|ip)
        RUN_SGEMM_TCU=1
        ;;
      sgemm_tcu_sp|ip_sp)
        RUN_SGEMM_TCU_SP=1
        ;;
      *)
        echo "Unsupported test: ${test}. Expected sgemm_tcu_op, sgemm_tcu, sgemm_tcu_sp, or all." >&2
        exit 1
        ;;
    esac
  done
}

NORMALIZED_ARGS=()
normalize_long_options "$@"
set -- "${NORMALIZED_ARGS[@]}"

while getopts ":m:n:k:s:a:b:t:T:i:o:w:M:N:u:z:E:S:Q:p:d:l:LCh" opt; do
  case "${opt}" in
    m) M="${OPTARG}" ;;
    n) N="${OPTARG}" ;;
    k) K="${OPTARG}" ;;
    s) SPARSITY="${OPTARG}" ;;
    a) A_SPARSITY="${OPTARG}" ;;
    b) B_SPARSITY="${OPTARG}" ;;
    t) TESTS="${OPTARG}" ;;
    T) NUM_THREADS="${OPTARG}" ;;
    i) ITYPE="${OPTARG}" ;;
    o) OTYPE="${OPTARG}" ;;
    w) WARPS="${OPTARG}" ;;
    M) BLOCK_M="${OPTARG}" ;;
    N) BLOCK_N="${OPTARG}" ;;
    u) NUM_MULS="${OPTARG}" ;;
    z) TILE_SIZE="${OPTARG}" ;;
    S) STEP_SKIPPING="${OPTARG}" ;;
    E) TCU_OP_MEM="${OPTARG}" ;;
    Q) XBAR_QUEUE_DEPTH="${OPTARG}" ;;
    p) PERF_CLASS="${OPTARG}" ;;
    d) DEBUG_LEVEL="${OPTARG}" ;;
    l) LOG_FILE="${OPTARG}" ;;
    L) EXACT_LOG=1 ;;
    C) DO_CLEAN=0 ;;
    h)
      usage
      exit 0
      ;;
    :)
      echo "Missing argument for -${OPTARG}" >&2
      usage >&2
      exit 1
      ;;
    \?)
      echo "Unknown option: -${OPTARG}" >&2
      usage >&2
      exit 1
      ;;
  esac
done

shift $((OPTIND - 1))

if [[ $# -gt 0 ]]; then
  if [[ "$1" == "--" ]]; then
    shift
  fi
  EXTRA_APP_ARGS=("$@")
fi

case "${SPARSITY}" in
  0|1|2) ;;
  *)
    echo "Unsupported sparsity mode: ${SPARSITY}. Expected 0, 1, or 2." >&2
    exit 1
    ;;
esac

if (( BLOCK_M <= 0 || BLOCK_N <= 0 || NUM_MULS <= 0 || XBAR_QUEUE_DEPTH <= 0 )); then
  echo "BLOCK_M, BLOCK_N, NUM_MULS, and XBAR_QUEUE_DEPTH must be positive integers." >&2
  exit 1
fi

case "${TILE_SIZE}" in
  TILE_32_32) tile_dim=32 ;;
  TILE_16_16) tile_dim=16 ;;
  *)
    echo "TILE_SIZE must be TILE_32_32 or TILE_16_16." >&2
    exit 1
    ;;
esac

if (( tile_dim % BLOCK_M != 0 || tile_dim % BLOCK_N != 0 )); then
  echo "BLOCK_M and BLOCK_N must divide the ${tile_dim}x${tile_dim} FEOP tile dimensions." >&2
  exit 1
fi

if (( (BLOCK_M & (BLOCK_M - 1)) != 0 || (BLOCK_N & (BLOCK_N - 1)) != 0 )); then
  echo "BLOCK_M and BLOCK_N must be powers of two." >&2
  exit 1
fi

if (( BLOCK_M * BLOCK_N != NUM_MULS )); then
  echo "BLOCK_M * BLOCK_N must equal NUM_MULS." >&2
  exit 1
fi

BUILD_CONFIGS=(
  "-DTCU_OP"
  "-DTCU_OP_MEM=${TCU_OP_MEM}"
  "-DSTEP_SKIPPING=${STEP_SKIPPING}"
  "-DTILE_SIZE=${TILE_SIZE}"
  "-DNUM_THREADS=${NUM_THREADS}"
  "-DITYPE=${ITYPE}"
  "-DOTYPE=${OTYPE}"
  "-DSGEMM_CONST_M=${M}"
  "-DSGEMM_CONST_N=${N}"
  "-DSGEMM_CONST_K=${K}"
  "-DSGEMM_CONST_SPARSITY=${SPARSITY}"
  "-DSGEMM_CONST_A_SPARSITY=${A_SPARSITY}f"
  "-DSGEMM_CONST_B_SPARSITY=${B_SPARSITY}f"
  "-DTCU_FEOP_BLOCK_M_OVERRIDE=${BLOCK_M}"
  "-DTCU_FEOP_BLOCK_N_OVERRIDE=${BLOCK_N}"
  "-DTCU_FEOP_NUM_MULS_OVERRIDE=${NUM_MULS}"
  "-DTCU_FEOP_XBAR_QUEUE_DEPTH_OVERRIDE=${XBAR_QUEUE_DEPTH}"
)

RUNTIME_ARGS=(
  "-m${M}"
  "-n${N}"
  "-k${K}"
  "-s${SPARSITY}"
  "-a${A_SPARSITY}"
  "-b${B_SPARSITY}"
)

if [[ ${#EXTRA_APP_ARGS[@]} -gt 0 ]]; then
  RUNTIME_ARGS+=("${EXTRA_APP_ARGS[@]}")
fi

CONFIGS_STR="${BUILD_CONFIGS[*]}"
APP_ARGS_STR="${RUNTIME_ARGS[*]}"

cd "${BUILD_DIR}"

select_tests

if (( EXACT_LOG && RUN_TCU_OP + RUN_SGEMM_TCU + RUN_SGEMM_TCU_SP != 1 )); then
  echo "-L requires exactly one test." >&2
  exit 1
fi

STATUS=0

if [[ "${RUN_TCU_OP}" -eq 1 ]]; then
  case "${TCU_OP_MEM}" in
    TCU_OP_MEM_SMEM) ;;
    TCU_OP_MEM_RF)
      if [[ "${TILE_SIZE}" != TILE_16_16 || "${NUM_THREADS}" != 32 ]]; then
        echo "TCU_OP_MEM_RF requires TILE_SIZE=TILE_16_16 and 32 threads." >&2
        exit 1
      fi
      ;;
    *)
      echo "TCU_OP_MEM must be TCU_OP_MEM_SMEM or TCU_OP_MEM_RF." >&2
      exit 1
      ;;
  esac

  case "${STEP_SKIPPING}" in
    HW_STEPS) ;;
    SW_STEPS)
      if [[ "${TCU_OP_MEM}" != TCU_OP_MEM_RF ]]; then
        echo "SW_STEPS requires TCU_OP_MEM_RF." >&2
        exit 1
      fi
      ;;
    *)
      echo "STEP_SKIPPING must be HW_STEPS or SW_STEPS." >&2
      exit 1
      ;;
  esac

  APP_BUILD_DIR="tests/regression/sgemm_tcu_op"

  if [[ ! -d "${APP_BUILD_DIR}" ]]; then
    echo "Missing build wrapper: ${BUILD_DIR}/${APP_BUILD_DIR}" >&2
    echo "Expected out-of-tree build directory for sgemm_tcu_op is not present." >&2
    exit 1
  fi

  TCU_OP_READY=1

  if [[ "${DO_CLEAN}" -eq 1 ]]; then
    run_locked_make make -C "${APP_BUILD_DIR}" clean || {
      STATUS=$?
      TCU_OP_READY=0
    }
  fi

  echo "Build CONFIGS: ${CONFIGS_STR}"
  if [[ "${TCU_OP_READY}" -eq 1 ]]; then
    run_locked_make env CONFIGS="${CONFIGS_STR}" make -C "${APP_BUILD_DIR}" || {
      STATUS=$?
      TCU_OP_READY=0
    }
  fi

  echo "Runtime args: ${APP_ARGS_STR}"
  echo "Writing log (sgemm_tcu_op): ${LOG_FILE}"
  BLACKBOX_CMD=(
    ./ci/blackbox.sh
    --driver=rtlsim
    --app=sgemm_tcu_op
    --warps="${WARPS}"
    --log="${LOG_FILE}"
    --args="${APP_ARGS_STR}"
  )

  BLACKBOX_CMD+=(--perf="${PERF_CLASS}")

  if [[ "${DEBUG_LEVEL}" -ne 0 ]]; then
    BLACKBOX_CMD+=(--debug="${DEBUG_LEVEL}")
  fi

  if [[ "${TCU_OP_READY}" -eq 1 ]]; then
    if [[ "${DEBUG_LEVEL}" -eq 0 ]]; then
      CONFIGS="-DNUM_THREADS=${NUM_THREADS} -DEXT_TCU_ENABLE -DTCU_TYPE_DPI -DTCU_OP -DTCU_OP_MEM=${TCU_OP_MEM} -DSTEP_SKIPPING=${STEP_SKIPPING} -DTILE_SIZE=${TILE_SIZE} -DEXT_DXA_ENABLE -DTCU_FEOP_NUM_MULS_OVERRIDE=${NUM_MULS} -DTCU_FEOP_BLOCK_M_OVERRIDE=${BLOCK_M} -DTCU_FEOP_BLOCK_N_OVERRIDE=${BLOCK_N} -DTCU_FEOP_XBAR_QUEUE_DEPTH_OVERRIDE=${XBAR_QUEUE_DEPTH}" \
      "${BLACKBOX_CMD[@]}" > "${LOG_FILE}" 2>&1 || STATUS=$?
    else
      CONFIGS="-DNUM_THREADS=${NUM_THREADS} -DEXT_TCU_ENABLE -DTCU_TYPE_DPI -DTCU_OP -DTCU_OP_MEM=${TCU_OP_MEM} -DSTEP_SKIPPING=${STEP_SKIPPING} -DTILE_SIZE=${TILE_SIZE} -DEXT_DXA_ENABLE -DTCU_FEOP_NUM_MULS_OVERRIDE=${NUM_MULS} -DTCU_FEOP_BLOCK_M_OVERRIDE=${BLOCK_M} -DTCU_FEOP_BLOCK_N_OVERRIDE=${BLOCK_N} -DTCU_FEOP_XBAR_QUEUE_DEPTH_OVERRIDE=${XBAR_QUEUE_DEPTH}" \
      "${BLACKBOX_CMD[@]}" || STATUS=$?
    fi
  fi
fi

if [[ "${RUN_SGEMM_TCU}" -eq 1 ]]; then
  test_log="${LOG_FILE}"
  if (( ! EXACT_LOG )); then
    test_log="$(make_suffixed_log "${LOG_FILE}" "_ip")"
  fi
  run_ip_test "sgemm_tcu" "${test_log}" || STATUS=$?
fi

if [[ "${RUN_SGEMM_TCU_SP}" -eq 1 ]]; then
  test_log="${LOG_FILE}"
  if (( ! EXACT_LOG )); then
    test_log="$(make_suffixed_log "${LOG_FILE}" "_ip_sp")"
  fi
  run_ip_test "sgemm_tcu_sp" "${test_log}" || STATUS=$?
fi

exit "${STATUS:-0}"
