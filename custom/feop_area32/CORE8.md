# Whole TCU OP core: 8 multiply lanes

Run from the repository root:

```bash
bash custom/feop_area32/convert_core8.sh
bash custom/feop_area32/synth.sh tcu_op_core_m2_n4 VX_tcu_op_core_area ''
bash custom/feop_area32/verify.sh tcu_op_core_m2_n4 VX_tcu_op_core_area
cat build/feop_area32/tcu_op_core_m2_n4.stat
```

The overrides are applied during conversion: NUM_MULS=8, BLOCK_M=2,
BLOCK_N=4. NUM_THREADS=32 and XLEN=32; SYNTHESIS, ASIC, YOSYS, NDEBUG,
EXT_TCU_ENABLE, TCU_OP, and TCU_TYPE_BHF are defined. Format selection
remains dynamic. The wrapper instantiates the complete VX_tcu_op_core,
including two 4-lane FEOP instances, its accumulator, sorters, queues, and
control. External memory/cache and register-file hardware are outside this
module. The empty final synth.sh argument is intentional: the core geometry
is already selected by package macros during conversion.

Two explicit area-estimation accommodations are applied without modifying
repository RTL: an isolated FEOP copy removes its conflicting clocked reset
assignment to feop_output; the wrapper drives the core's undriven result
header.bytesel to zero (the core disables result register writeback).
These are conditional area estimates, not synthesis results for untouched RTL.

Area uses Nangate45 typical standard cells, memory mapped into flip-flops and
logic, no SRAM macros, and no placement/routing or timing target. The scripts
require generated build/hw configuration headers and the local sv2v and Yosys
installations used by the earlier FEOP estimates.
