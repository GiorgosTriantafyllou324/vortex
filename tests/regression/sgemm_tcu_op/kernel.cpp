#include "common.h"
#include <vx_spawn2.h>
#include <vx_barrier.h>
#include <vx_dxa.h>
#include <vx_tensor.h>

#include <VX_config.h>
#include <vx_intrinsics.h>
#include <vx_print.h>
#include <stdint.h>

#ifndef SGEMM_CONST_M
#define SGEMM_CONST_M 32
#endif

#ifndef SGEMM_CONST_N
#define SGEMM_CONST_N 32
#endif

#ifndef SGEMM_CONST_K
#define SGEMM_CONST_K 32
#endif

#ifndef SGEMM_CONST_SPARSITY
#define SGEMM_CONST_SPARSITY 0
#endif

#define MARKER 0x12345678
#define BLUE_MARKER 0x12345677
#define GREEN_MARKER 0x12345676
#define PRE_TCU_MARKER 0x12345679

#ifndef SGEMM_TRACE_MARKERS
#define SGEMM_TRACE_MARKERS 1
#endif

#ifndef SGEMM_TRACE_STAGE_PLAN_MARKERS
#define SGEMM_TRACE_STAGE_PLAN_MARKERS 0
#endif

#if SGEMM_TRACE_MARKERS
#define TRACE_STORE(ptr, value) (*(ptr) = (value))
#else
#define TRACE_STORE(ptr, value) ((void)0)
#endif

#if SGEMM_TRACE_STAGE_PLAN_MARKERS
#define TRACE_STAGE_PLAN_STORE(ptr, value) TRACE_STORE(ptr, value)
#else
#define TRACE_STAGE_PLAN_STORE(ptr, value) ((void)0)
#endif

namespace vt = vortex::tensor;
using ctx = vt::wmma_context<NUM_THREADS, vt::ITYPE, vt::OTYPE>;
static constexpr uint32_t kDescA = 0;
static constexpr uint32_t kDescB = 1;
static constexpr uint32_t kDescC = 2;
static constexpr uint32_t kDescABitmap = 3;
static constexpr uint32_t kDescBBitmap = 4;

#undef __local_mem
#define __local_mem(size) \
  (void*)(csr_read(VX_CSR_CTA_LMEM_ADDR))

static constexpr uint32_t clog2_constexpr(uint32_t value) {
  return (value <= 1) ? 0 : 1 + clog2_constexpr((value + 1) >> 1);
}

template <uint32_t Divisor>
static constexpr uint32_t div_up(uint32_t value) {
  static_assert(Divisor != 0, "Divisor must be non-zero");
  static_assert((Divisor & (Divisor - 1)) == 0, "Divisor must be a power of two");
  return (value + Divisor - 1) >> clog2_constexpr(Divisor);
}

static constexpr uint32_t div_up_constexpr(uint32_t value, uint32_t divisor) {
  return (value + divisor - 1) / divisor;
}



#if defined(TCU_OP) && TCU_OP_MEM == TCU_OP_MEM_RF
#if STEP_SKIPPING == SW_STEPS
#ifndef TCU_FEOP_BLOCK_M_OVERRIDE
#define TCU_FEOP_BLOCK_M_OVERRIDE 2
#endif
#ifndef TCU_FEOP_BLOCK_N_OVERRIDE
#define TCU_FEOP_BLOCK_N_OVERRIDE 16
#endif

static __attribute__((always_inline)) void mma_rf_step(uint32_t command) {
  asm volatile(".insn r %[opcode], 4, 2, x0, %[command], x0"
               :: [opcode]"i"(RISCV_CUSTOM0), [command]"r"(command));
}

template <uint32_t Sparsity>
static __attribute__((always_inline)) void issue_rf_steps(uint32_t a_mask_word, uint32_t b_mask_word) {
  constexpr uint32_t chunk_k = rf_chunk_k(sizeof(ctx::input_t), Sparsity);
  constexpr uint32_t block_m = TCU_FEOP_BLOCK_M_OVERRIDE;
  constexpr uint32_t block_n = TCU_FEOP_BLOCK_N_OVERRIDE;
  constexpr uint32_t last_in_set = 1u << 16;
  constexpr uint32_t flush_only = 1u << 17;
  bool needs_flush = false;

  for (uint32_t k = 0; k < chunk_k; ++k) {
    uint32_t rows = kOpTileSize;
    uint32_t cols = kOpTileSize;
    if constexpr (Sparsity != 0) {
      rows = __builtin_popcount(vx_shfl_idx(a_mask_word, k, 31, 0) & 0xffffu);
      cols = __builtin_popcount(vx_shfl_idx(b_mask_word, k, 31, 0) & 0xffffu);
      needs_flush = rows == 0 || cols == 0;
      if (needs_flush)
        continue;
    }
    for (uint32_t m = 0; m < rows; m += block_m) {
      for (uint32_t n = 0; n < cols; n += block_n) {
        const uint32_t flags = (m + block_m >= rows && n + block_n >= cols) ? last_in_set : 0;
        mma_rf_step(flags | (k << 8) | (n << 4) | m);
      }
    }
  }
  if constexpr (Sparsity != 0) {
    if (needs_flush)
      mma_rf_step(flush_only | (chunk_k << 8));
  }
}
#endif

template <uint32_t Sparsity>
static __attribute__((always_inline)) void mma_op_rf(std::array<float, kRfRegisters>& acc,
                                                     const std::array<float, kRfRegisters>& a,
                                                     const std::array<float, kRfRegisters>& b) {
  register float c0 __asm__("f0") = acc[0];
  register float c1 __asm__("f1") = acc[1];
  register float c2 __asm__("f2") = acc[2];
  register float c3 __asm__("f3") = acc[3];
  register float c4 __asm__("f4") = acc[4];
  register float c5 __asm__("f5") = acc[5];
  register float c6 __asm__("f6") = acc[6];
  register float c7 __asm__("f7") = acc[7];
  register float a0 __asm__("f10") = a[0];
  register float a1 __asm__("f11") = a[1];
  register float a2 __asm__("f12") = a[2];
  register float a3 __asm__("f13") = a[3];
  register float a4 __asm__("f14") = a[4];
  register float a5 __asm__("f15") = a[5];
  register float a6 __asm__("f16") = a[6];
  register float a7 __asm__("f17") = a[7];
  register float b0 __asm__("f24") = b[0];
  register float b1 __asm__("f25") = b[1];
  register float b2 __asm__("f26") = b[2];
  register float b3 __asm__("f27") = b[3];
  register float b4 __asm__("f28") = b[4];
  register float b5 __asm__("f29") = b[5];
  register float b6 __asm__("f30") = b[6];
  register float b7 __asm__("f31") = b[7];

  __asm__ volatile(".insn r %[opcode], 3, 2, x%[dst], x%[src], x%[sparse]"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
      : [opcode]"i"(RISCV_CUSTOM0), [dst]"i"(vt::OTYPE::id), [src]"i"(vt::ITYPE::id),
        [sparse]"i"(Sparsity),
        "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(a4), "f"(a5), "f"(a6), "f"(a7),
        "f"(b0), "f"(b1), "f"(b2), "f"(b3), "f"(b4), "f"(b5), "f"(b6), "f"(b7));
#if STEP_SKIPPING == SW_STEPS
  issue_rf_steps<Sparsity>(__builtin_bit_cast(uint32_t, a[0]), __builtin_bit_cast(uint32_t, b[0]));
#endif
  acc[0] = c0;
  acc[1] = c1;
  acc[2] = c2;
  acc[3] = c3;
  acc[4] = c4;
  acc[5] = c5;
  acc[6] = c6;
  acc[7] = c7;
}
#endif

extern "C" void kernel_main(kernel_arg_t *__UNIFORM__ arg) 
{
  const uint64_t instret_begin = vx_rdinstret_local();
  const __rdcycle_time cycle_begin = vx_rdcycle_sync_begin();

#if defined(TCU_OP) && TCU_OP_MEM == TCU_OP_MEM_RF
  static_assert(vt::ITYPE::bits >= 8 && sizeof(ctx::output_t) == sizeof(uint32_t));
  constexpr uint32_t sparsity = SGEMM_CONST_SPARSITY;
#if SGEMM_CONST_SPARSITY == 0
  auto pA = reinterpret_cast<const ctx::input_t*>(arg->A_addr);
  auto pB = reinterpret_cast<const ctx::input_t*>(arg->B_addr);
  auto pD = reinterpret_cast<ctx::output_t*>(arg->D_addr);
  const uint32_t tile_row = blockIdx.y * ctx::tileM;
  const uint32_t tile_col = blockIdx.x * ctx::tileN;
  ctx::fragment_a fragA;
  ctx::fragment_b fragB;
  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);
  for (uint32_t k = 0; k < arg->K; k += ctx::tileK) {
    ctx::load_matrix_sync(fragA, pA + tile_row * arg->K + k, arg->K);
    ctx::load_matrix_sync(fragB, pB + k * arg->N + tile_col, arg->N);
    mma_op_rf<sparsity>(fragC.data, fragA.data, fragB.data);
  }
  ctx::store_matrix_sync(pD + tile_row * arg->N + tile_col, fragC, arg->N);
  const uint32_t block_tile_id = blockIdx.y * gridDim.x + blockIdx.x;
#else
  const uint32_t tiles_n = arg->N / kOpTileSize;
  const uint32_t total_tiles = (arg->M / kOpTileSize) * tiles_n;
  const uint32_t k_chunks = arg->K / rf_chunk_k(sizeof(ctx::input_t), sparsity);
  const uint32_t block_tile_id = blockIdx.x;
  const uint32_t first_tile = total_tiles * block_tile_id / gridDim.x;
  const uint32_t end_tile = total_tiles * (block_tile_id + 1) / gridDim.x;
  const uint32_t lane = vx_thread_id();
  auto a_words = reinterpret_cast<const uint32_t*>(arg->A_addr);
  auto b_words = reinterpret_cast<const uint32_t*>(arg->B_addr);
  auto d_words = reinterpret_cast<uint32_t*>(arg->D_addr);

  for (uint32_t tile = first_tile; tile < end_tile; ++tile) {
    const uint32_t tile_row = tile / tiles_n;
    const uint32_t tile_col = tile % tiles_n;
    std::array<float, kRfRegisters> acc = {};
    for (uint32_t chunk = 0; chunk < k_chunks; ++chunk) {
      auto a_tile = a_words + (tile_row * k_chunks + chunk) * kRfFragmentWords;
      auto b_tile = b_words + (tile_col * k_chunks + chunk) * kRfFragmentWords;
      std::array<float, kRfRegisters> a, b;
#pragma unroll
      for (uint32_t r = 0; r < kRfRegisters; ++r) {
        a[r] = __builtin_bit_cast(float, a_tile[r * kRfLanes + lane]);
        b[r] = __builtin_bit_cast(float, b_tile[r * kRfLanes + lane]);
      }
      mma_op_rf<sparsity>(acc, a, b);
    }
#pragma unroll
    for (uint32_t r = 0; r < kRfRegisters; ++r)
      d_words[tile * kRfFragmentWords + r * kRfLanes + lane] = __builtin_bit_cast(uint32_t, acc[r]);
  }
#endif
#else
  auto pA = reinterpret_cast<uint32_t *>(arg->A_addr);
  auto pB = reinterpret_cast<uint32_t *>(arg->B_addr);
  auto pC = reinterpret_cast<uint32_t *>(arg->C_addr);
  auto pD = reinterpret_cast<uint32_t *>(arg->D_addr);
  auto pA_bitmap = reinterpret_cast<const uint32_t *>(arg->A_bitmap_addr);
  auto pB_bitmap = reinterpret_cast<const uint32_t *>(arg->B_bitmap_addr);

  const uint32_t max_a_blocks = arg->max_a_blocks;
  const uint32_t max_b_blocks = arg->max_b_blocks;
  static constexpr uint32_t M = SGEMM_CONST_M;
  static constexpr uint32_t N = SGEMM_CONST_N;
  static constexpr uint32_t K = SGEMM_CONST_K;
  const uint8_t sparsity = arg->sparsity;
  static constexpr uint8_t kConstSparsity = SGEMM_CONST_SPARSITY;
  static constexpr bool kDense = (kConstSparsity == 0);
  static constexpr bool kSparseA = (kConstSparsity == 2);
  static constexpr bool kSparseB = (kConstSparsity >= 1);

  static constexpr uint32_t i_ratio = sizeof(uint32_t) / sizeof(ctx::input_t);
  static constexpr uint32_t o_ratio = sizeof(uint32_t) / sizeof(ctx::output_t);

  static constexpr uint32_t tile_M = kOpTileSize;
  static constexpr uint32_t tile_N = kOpTileSize;
  static constexpr uint32_t tile_K = 16 * i_ratio * 2;
  static constexpr uint32_t tiles_n = (N / tile_N);
  static constexpr uint32_t tiles_m = (M / tile_M);
  static constexpr uint32_t tiles_k = (K / tile_K);
  static constexpr uint32_t total_tiles = tiles_n * tiles_m;
  const uint32_t block_tile_id = blockIdx.y * gridDim.x + blockIdx.x;
  const uint32_t num_blocks = gridDim.x * gridDim.y;
  const uint32_t first_tile = total_tiles * block_tile_id / num_blocks;
  const uint32_t end_tile = total_tiles * (block_tile_id + 1) / num_blocks;

  static constexpr uint32_t num_warps_per_cta = 1;
  vortex::barrier load_bar[2] = { vortex::barrier(0, num_warps_per_cta), vortex::barrier(1, num_warps_per_cta) };
  vortex::barrier tcu_bar[2]  = { vortex::barrier(2, num_warps_per_cta), vortex::barrier(3, num_warps_per_cta) };

  static_assert (LMEM_ENABLED);

  static constexpr uint32_t tileC_regs = tile_M * tile_N / o_ratio;
  static constexpr uint32_t tileD_regs = tile_M * tile_N / o_ratio;
  static constexpr uint32_t lmem_capacity_bytes = (1u << LMEM_LOG_SIZE);
  static constexpr uint32_t half_lmem_bytes = lmem_capacity_bytes >> 1;
  static constexpr uint32_t dense_a_tile_regs = tile_M * tile_K / i_ratio;
  static constexpr uint32_t dense_b_tile_regs = tile_K * tile_N / i_ratio;
  
  uint32_t* lmem_base = reinterpret_cast<uint32_t *>(__local_mem(lmem_capacity_bytes));
  uint32_t* half0_base = lmem_base;
  uint32_t* half1_base = half0_base + (half_lmem_bytes / sizeof(uint32_t));
  static constexpr uint32_t half_lmem_regs = half_lmem_bytes / sizeof(uint32_t);
  // uint32_t* half0_C_base = half0_base + half_lmem_regs - tileC_regs;
  // uint32_t* half1_C_base = half1_base + half_lmem_regs - tileC_regs;
  // uint32_t* C_lmem = half0_C_base;
  // auto pA_gmem = reinterpret_cast<ctx::input_t *>(pA);
  // auto pB_gmem = reinterpret_cast<ctx::input_t *>(pB);
  // const uint32_t gtid = vx_thread_id();
  // const bool lane0 = (gtid == 0);
  // const bool is_dxa_quad = (gtid < 4);
  const bool __UNIFORM__ is_dxa_warp = (csr_read(VX_CSR_CTA_RANK) == 0);


  uint32_t current_stage = 0;
  uint32_t next_stage = 0;
  uintptr_t pending_rs1_val = 0;
  uintptr_t pending_rs2_val = 0;

  /* Lambda function is optimized by the compiler */
  auto launch_pending_mma = [&]() __attribute__((always_inline)) {
    tcu_bar[current_stage].arrive_and_wait();
    load_bar[next_stage].arrive_and_wait();

    ctx::mma_op(pending_rs1_val, pending_rs2_val);

    current_stage = next_stage;
    next_stage ^= 1u;
  };


  if constexpr (kDense) 
  {
    uint32_t* A_lmem[2] = {half0_base, half1_base};
    uint32_t* B_lmem[2] = {A_lmem[0] + dense_a_tile_regs, A_lmem[1] + dense_a_tile_regs};

    for (uint32_t tile_id = first_tile; tile_id < end_tile; ++tile_id) {
      const uint32_t tile_row_idx = tile_id / tiles_n;
      const uint32_t tile_col_idx = tile_id % tiles_n;
      const uintptr_t mma_D_addr = static_cast<uintptr_t>(arg->D_addr) + static_cast<uintptr_t>(tile_id) * tileD_regs * sizeof(uint32_t);
      uint32_t* mma_D = reinterpret_cast<uint32_t*>(mma_D_addr);


      // const uint32_t* pC_tile = pC + tile_id * tileC_regs;

      static constexpr uint32_t kDenseLaunches = div_up_constexpr(K, tile_K);
#pragma unroll
      for (uint32_t dense_iter = 0; dense_iter < kDenseLaunches; ++dense_iter)
      {
        const uint32_t k_offset = dense_iter * tile_K;
        const uint32_t k_tile_idx = k_offset / tile_K;
        // const uint32_t* mma_C = reinterpret_cast<const uint32_t *>(use_half0 ? half0_C_base : half1_C_base);

        const uint32_t k_remaining = K - k_offset;
        uint32_t curr_k = std::min(k_remaining, tile_K);

        const uint32_t flags_chunk = (uint32_t(dense_iter == 0) << 1) | uint32_t(dense_iter == (kDenseLaunches - 1));

        tcu_bar[current_stage].arrive_and_wait();

        /* In the very first execution, no data are ready so skip the mma_op */
        if (tile_id != first_tile || dense_iter != 0) {
          launch_pending_mma();
        }

        if (is_dxa_warp) {
          // if (first_dense_launch) {
          //   vx_dxa_issue_2d_wg(kDescC, load_bar[next_stage].id(), mma_C, 0, tile_id);
          // }
          // tcu_bar[next_stage].arrive_and_wait();
          vx_dxa_issue_2d_wg(kDescA, load_bar[next_stage].id(), A_lmem[next_stage], 0, tile_row_idx * tiles_k + k_tile_idx);
          vx_dxa_issue_2d_wg(kDescB, load_bar[next_stage].id(), B_lmem[next_stage], 0, tile_col_idx * tiles_k + k_tile_idx);
        }

        uintptr_t rs1_val = 0;
        uintptr_t rs2_val = 0;

        if (is_dxa_warp) {
          rs1_val = (uintptr_t)vx_wgather(
                    (size_t)(uintptr_t)A_lmem[next_stage],
                    (size_t)(uintptr_t)B_lmem[next_stage],
                    (size_t)(uintptr_t)nullptr /* mma_C */,
                    (size_t)(uintptr_t)mma_D_addr);

          rs2_val = (uintptr_t)vx_wgather(
                    (size_t)(uintptr_t)nullptr /*mma_A_bitmap*/,
                    (size_t)(uintptr_t)nullptr /*mma_B_bitmap*/,
                    (size_t)tcu_bar[next_stage].id(),
                    (size_t)((curr_k << 24) /*| (a_blocks << 18) | (b_blocks << 12)*/ | (vt::OTYPE::id << 8) |
                             (vt::ITYPE::id << 4) | (kConstSparsity << 2) | flags_chunk));
        }

        pending_rs1_val = rs1_val;
        pending_rs2_val = rs2_val;
      }
    }

    launch_pending_mma();
    tcu_bar[current_stage].arrive_and_wait();
  } 
  
  else {

    /* Constants for the sparse case only */
    static constexpr uint32_t bitmap_tile_regs = tile_K * kBitmapBitsPerSet / 32;
    constexpr uint32_t b_bitmap_skew_regs = 16;
    constexpr uint32_t b_tile_align_regs = 16;

    uint32_t a_blocks = 0;
    if constexpr (kSparseA) 
    {
      a_blocks = max_a_blocks;
    }
    const uint32_t b_blocks = max_b_blocks;

    /* LMEM  */
    uint32_t* A_bitmap_lmem[2] = {nullptr, nullptr};
    uint32_t* A_lmem[2]        = {nullptr, nullptr};
    uint32_t* B_bitmap_lmem[2] = {nullptr, nullptr};
    uint32_t* B_lmem[2]        = {nullptr, nullptr};

    if constexpr (kConstSparsity == 2)
    {
      /* LMEM Packing in s = 2 case:
      ||--A_bitmap--|----A_tile----|--(free space)--||--B_skew_regs--|--B_bitmap--|--B_align_regs--|----B_tile----|--(free space)--||
      */
      A_bitmap_lmem[0] = half0_base;
      A_bitmap_lmem[1] = half1_base;
      A_lmem[0] = A_bitmap_lmem[0] + bitmap_tile_regs;
      A_lmem[1] = A_bitmap_lmem[1] + bitmap_tile_regs;
      B_bitmap_lmem[0] = half0_base + dense_a_tile_regs + b_bitmap_skew_regs;
      B_bitmap_lmem[1] = half1_base + dense_a_tile_regs + b_bitmap_skew_regs;
      B_lmem[0] = B_bitmap_lmem[0] + bitmap_tile_regs + b_tile_align_regs;
      B_lmem[1] = B_bitmap_lmem[1] + bitmap_tile_regs + b_tile_align_regs;
    }
    else /* kConstSparsity == 1 */
    {
      /* LMEM Packing in s = 1 case:
      ||----A_tile----|--B_bitmap--|----B_tile----|--(free space)--||
      */
      A_lmem[0] = half0_base;
      A_lmem[1] = half1_base;
      B_bitmap_lmem[0] = half0_base + dense_a_tile_regs;
      B_bitmap_lmem[1] = half1_base + dense_a_tile_regs;
      B_lmem[0] = B_bitmap_lmem[0] + bitmap_tile_regs;
      B_lmem[1] = B_bitmap_lmem[1] + bitmap_tile_regs;
    }
    
    for (uint32_t tile_id = first_tile; tile_id < end_tile; ++tile_id) {
      const uint32_t tile_row_idx = tile_id / tiles_n;
      const uint32_t tile_col_idx = tile_id % tiles_n;
      const uintptr_t mma_D_addr = static_cast<uintptr_t>(arg->D_addr) + static_cast<uintptr_t>(tile_id) * tileD_regs * sizeof(uint32_t);
      uint32_t* mma_D = reinterpret_cast<uint32_t*>(mma_D_addr);


      // const uint32_t* pC_tile = pC + tile_id * tileC_regs;

      static constexpr uint32_t kDenseLaunches = div_up_constexpr(K, tile_K);
#pragma unroll
      for (uint32_t dense_iter = 0; dense_iter < kDenseLaunches; ++dense_iter)
      {
        const uint32_t k_offset = dense_iter * tile_K;
        const uint32_t k_tile_idx = k_offset / tile_K;
        // const uint32_t* mma_C = reinterpret_cast<const uint32_t *>(use_half0 ? half0_C_base : half1_C_base);

        const uint32_t k_remaining = K - k_offset;
        uint32_t curr_k = std::min(k_remaining, tile_K);

        const uint32_t flags_chunk = (uint32_t(dense_iter == 0) << 1) | uint32_t(dense_iter == (kDenseLaunches - 1));

        tcu_bar[current_stage].arrive_and_wait();

        /* In the very first execution, no data are ready so skip the mma_op */
        if (tile_id != first_tile || dense_iter != 0)
        {
          launch_pending_mma();
        }

        if (is_dxa_warp) {
          if constexpr (kSparseA) {
            const uint32_t a_bitmap_start = tile_row_idx * K + k_offset;
            vx_dxa_issue_1d_wg(kDescABitmap, load_bar[next_stage].id(), A_bitmap_lmem[next_stage], a_bitmap_start);
            vx_dxa_issue_2d_wg(kDescA, load_bar[next_stage].id(), A_lmem[next_stage], 0, tile_row_idx * tiles_k + k_tile_idx);
          } else {
            vx_dxa_issue_2d_wg(kDescA, load_bar[next_stage].id(), A_lmem[next_stage], 0, tile_row_idx * tiles_k + k_tile_idx);
          }

          const uint32_t b_bitmap_start = tile_col_idx * K + k_offset;
          vx_dxa_issue_1d_wg(kDescBBitmap, load_bar[next_stage].id(), B_bitmap_lmem[next_stage], b_bitmap_start);
          vx_dxa_issue_2d_wg(kDescB, load_bar[next_stage].id(), B_lmem[next_stage], 0, tile_col_idx * tiles_k + k_tile_idx);
        }

        uintptr_t rs1_val = 0;
        uintptr_t rs2_val = 0;

        if (is_dxa_warp) {
          rs1_val = (uintptr_t)vx_wgather(
                    (size_t)(uintptr_t)A_lmem[next_stage],
                    (size_t)(uintptr_t)B_lmem[next_stage],
                    (size_t)(uintptr_t)nullptr /* mma_C */,
                    (size_t)(uintptr_t)mma_D_addr);
          rs2_val = (uintptr_t)vx_wgather(
                    (size_t)(uintptr_t)A_bitmap_lmem[next_stage],
                    (size_t)(uintptr_t)B_bitmap_lmem[next_stage],
                    (size_t)tcu_bar[next_stage].id(),
                    (size_t)((curr_k << 24)       |
                            (a_blocks << 18)      |
                            (b_blocks << 12)      |
                            (vt::OTYPE::id << 8)  |
                            (vt::ITYPE::id << 4)  |
                            (kConstSparsity << 2) |
                            flags_chunk));
        }

        pending_rs1_val = rs1_val;
        pending_rs2_val = rs2_val;
      }
    }

    launch_pending_mma();

    tcu_bar[current_stage].arrive_and_wait();
  }

#endif

  const __rdcycle_time cycle_end = vx_rdcycle_sync_end();
  const uint64_t instret_end = vx_rdinstret_local();
  [[maybe_unused]] const uint64_t total_cycles = vx_rdcycle_sync_diff(cycle_begin, cycle_end);
  const uint64_t total_instructions = instret_end - instret_begin;

  if (vx_thread_id() == 0) {
    uint64_t* metrics = reinterpret_cast<uint64_t*>(arg->metrics_addr);
#if defined(TCU_OP) && TCU_OP_MEM == TCU_OP_MEM_RF && SGEMM_CONST_SPARSITY == 0
    metrics[3 * block_tile_id] = (uint64_t(cycle_begin.hi) << 32) | cycle_begin.lo;
    metrics[3 * block_tile_id + 1] = (uint64_t(cycle_end.hi) << 32) | cycle_end.lo;
    metrics[3 * block_tile_id + 2] = total_instructions;
#else
    metrics[2 * block_tile_id] = total_cycles;
    metrics[2 * block_tile_id + 1] = total_instructions;
#endif
  }
}
