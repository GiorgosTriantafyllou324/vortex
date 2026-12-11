#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=build/feop_area32
/home/geo/tools/sv2v/bin/sv2v --top="$1" \
 -DSYNTHESIS -DASIC -DYOSYS -DNDEBUG -DXLEN_32 -DNUM_THREADS=32 -DEXT_TCU_ENABLE -DTCU_TYPE_BHF -DTCU_OP \
 -Ibuild/hw -Ihw/rtl -Ihw/rtl/libs -Ihw/dpi -Ihw/rtl/tcu -Ithird_party/hardfloat/source/RISCV -Ithird_party/hardfloat/source \
 hw/rtl/VX_gpu_pkg.sv hw/rtl/tcu/VX_tcu_pkg.sv \
 hw/rtl/libs/*.sv hw/rtl/tcu/bhf/*.sv third_party/hardfloat/source/*.v third_party/hardfloat/source/RISCV/*.v \
 "${2:-hw/rtl/tcu/$1.sv}" > "$out/$1.v"
