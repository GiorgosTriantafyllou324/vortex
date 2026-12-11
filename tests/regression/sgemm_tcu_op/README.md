# Multicore TCU_OP GEMM

The host launches `min(device cores, output tiles)` persistent, single-warp
workgroups. Each reserves the entire per-core shared memory, keeping its TCU
accumulator and two DXA staging buffers exclusive. Workgroups split the row-major
32x32 output tiles into contiguous ranges, with tile counts differing by at most
one. Each computes the full K reduction for its tiles; no cross-core reduction
or synchronization is needed.

Metrics are stored per workgroup. Reported kernel cycles are the maximum across
workgroups, and instructions are summed. Workgroup IDs are not physical core IDs.

TCU memory responses carry their matrix identifier in the functional tag value.
The LSU interface reserves four bits for this identifier when `TCU_OP` is enabled,
independent of debug UUID width. This also keeps response packing from combining
lanes belonging to different matrices.

The kernel specializes on `SGEMM_CONST_M`, `SGEMM_CONST_N`, `SGEMM_CONST_K`, and
`SGEMM_CONST_SPARSITY`; rebuild it with values matching the application's
`-m`, `-n`, `-k`, and `-s` arguments. Pass the same architecture configuration to
the app build and driver build. This checkout uses `-DNUM_CORES=2` (or blackbox's
`--cores=2`), without a `VX_CFG_` prefix.

From the configured `build/` directory, run:

```sh
bash ../tests/regression/sgemm_tcu_op/test_multicore.sh
```

This runs XRT RTL simulation with one and two cores, four warps per core, 32
threads per warp, one DXA engine per core, and FP16 inputs / FP32 outputs.
Set `DXA_UNITS=1` to test the default shared DXA configuration instead.
It checks 64x64x256 dense,
sparse-B, and sparse-A+B products against the CPU reference, with 50% sparsity
in sparse operands. Two-core edge cases cover three output tiles and a single
output tile. Logs are saved under `tests/regression/sgemm_tcu_op/multicore_logs/`
in the build directory. Pass `2` to skip the one-core comparison.
