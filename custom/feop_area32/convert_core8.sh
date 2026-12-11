#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
out=build/feop_area32
mkdir -p "$out/core8"
# Keep the known FEOP reset-driver correction isolated from repository RTL.
python3 - <<'PY'
from pathlib import Path
s = Path('hw/rtl/tcu/VX_tcu_feop.sv').read_text()
old = "            feop_output [N-1:0] <= '{default:'0};"
if s.count(old) != 1:
    raise SystemExit('Expected one conflicting FEOP reset assignment; inspect RTL before proceeding.')
Path('build/feop_area32/core8/VX_tcu_feop.sv').write_text(s.replace(old, '            // Area-estimation copy: conflicting reset driver removed.'))
PY
/home/geo/tools/sv2v/bin/sv2v --top=VX_tcu_op_core_area \
 -DSYNTHESIS -DASIC -DYOSYS -DNDEBUG -DXLEN_32 -DNUM_THREADS=32 \
 -DEXT_TCU_ENABLE -DTCU_TYPE_BHF -DTCU_OP \
 -DTCU_FEOP_NUM_MULS_OVERRIDE=8 -DTCU_FEOP_BLOCK_M_OVERRIDE=2 -DTCU_FEOP_BLOCK_N_OVERRIDE=4 \
 -Ibuild/hw -Ihw/rtl -Ihw/rtl/libs -Ihw/dpi -Ihw/rtl/tcu \
 -Ithird_party/hardfloat/source/RISCV -Ithird_party/hardfloat/source \
 hw/rtl/VX_gpu_pkg.sv hw/rtl/tcu/VX_tcu_pkg.sv \
 hw/rtl/interfaces/VX_execute_if.sv hw/rtl/interfaces/VX_result_if.sv \
 hw/rtl/interfaces/VX_txbar_bus_if.sv hw/rtl/mem/VX_lsu_mem_if.sv \
 hw/rtl/libs/*.sv hw/rtl/tcu/bhf/*.sv \
 third_party/hardfloat/source/*.v third_party/hardfloat/source/RISCV/*.v \
 hw/rtl/tcu/*_way_sorter.sv hw/rtl/tcu/VX_tcu_lod4.sv \
 "$out/core8/VX_tcu_feop.sv" hw/rtl/tcu/VX_tcu_feop_accu.sv \
 hw/rtl/tcu/VX_tcu_op_core.sv custom/feop_area32/VX_tcu_op_core_area.sv \
 > "$out/VX_tcu_op_core_area.v"
echo "Converted 8-MUL (2x4) TCU core to $out/VX_tcu_op_core_area.v"
