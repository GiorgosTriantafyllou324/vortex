#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#ifndef NUM_THREADS
#define NUM_THREADS 4
#endif

#ifndef ITYPE
#define ITYPE fp16
#endif

#ifndef OTYPE
#define OTYPE fp32
#endif

#define TILE_32_32 32
#define TILE_16_16 16

#ifndef TILE_SIZE
#define TILE_SIZE TILE_32_32
#endif

static_assert(TILE_SIZE == TILE_32_32 || TILE_SIZE == TILE_16_16,
              "TILE_SIZE must select TILE_32_32 or TILE_16_16");
static constexpr uint32_t kOpTileSize = TILE_SIZE;
// Sparse bitmap transfers use one 32-bit word per K index.
static constexpr uint32_t kBitmapBitsPerSet = 32;

#define TCU_OP_MEM_SMEM 0
#define TCU_OP_MEM_RF 1

#ifndef TCU_OP_MEM
#define TCU_OP_MEM TCU_OP_MEM_SMEM
#endif

#define HW_STEPS 0
#define SW_STEPS 1

#ifndef STEP_SKIPPING
#define STEP_SKIPPING HW_STEPS
#endif

#ifdef TCU_OP
static_assert(STEP_SKIPPING == HW_STEPS
              || (STEP_SKIPPING == SW_STEPS && TCU_OP_MEM == TCU_OP_MEM_RF),
              "SW_STEPS requires TCU_OP_MEM_RF");
#endif

#if defined(TCU_OP) && TCU_OP_MEM == TCU_OP_MEM_RF
static_assert(kOpTileSize == 16 && NUM_THREADS == 32,
              "TCU_OP_MEM_RF requires a 16x16 tile and 32 threads");
static constexpr uint32_t kRfRegisters = 8;
static constexpr uint32_t kRfLanes = 32;
static constexpr uint32_t kRfFragmentWords = kRfRegisters * kRfLanes;

static constexpr uint32_t rf_chunk_k(uint32_t input_bytes, uint32_t sparsity) {
  return (sparsity ? 8 : 16) * sizeof(uint32_t) / input_bytes;
}
#endif

typedef struct {
  uint32_t M, N, K;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
  uint64_t D_addr;
  uint64_t A_bitmap_addr;
  uint64_t B_bitmap_addr;
  uint32_t max_a_blocks;
  uint32_t max_b_blocks;
  uint8_t  sparsity;            
  uint64_t metrics_addr;
} kernel_arg_t;

#endif
