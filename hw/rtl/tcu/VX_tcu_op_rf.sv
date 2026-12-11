// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

`include "VX_define.vh"

module VX_tcu_op_rf import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    parameter `STRING INSTANCE_ID = ""
) (
    `SCOPE_IO_DECL
    input wire clk,
    input wire reset,
    VX_execute_if.slave execute_if,
    VX_result_if.master result_if
);
    `STATIC_ASSERT((TCU_TC_M_OP == TILE_16_16 && `NUM_THREADS == 32
        && `NUM_LSU_LANES == 32 && `XLEN == 32),
        ("TCU_OP_MEM_RF requires a 16x16 tile, 32 lanes and XLEN=32"))

    `SCOPE_IO_SWITCH (1);

    localparam REG_COUNT = 8;
    localparam WORDS_PER_REG = 32;
    localparam [31:0] BUFFER_BASE = 32'(`LMEM_BASE_ADDR);

    typedef logic [REG_COUNT-1:0][WORDS_PER_REG-1:0][31:0] fragment_t;
    fragment_t frag_a [`NUM_WARPS];
    fragment_t frag_b [`NUM_WARPS];
    fragment_t frag_cd [`NUM_WARPS];
    tcu_header_t headers [`NUM_WARPS][REG_COUNT];
    logic [3:0] input_fmt [`NUM_WARPS];
    logic [3:0] output_fmt [`NUM_WARPS];
    logic [1:0] sparsity [`NUM_WARPS];

    logic [`NUM_WARPS-1:0] pending;
    logic [NW_WIDTH-1:0] active_warp;
    logic [2:0] result_reg;
    typedef enum logic [1:0] {IDLE, LAUNCH, EXECUTE, WRITEBACK} state_t;
    state_t state;
    wire [NW_WIDTH-1:0] input_warp = execute_if.data.header.wid;
    wire [2:0] input_reg = execute_if.data.op_args.tcu.step_k[2:0];

    wire [NW_WIDTH-1:0] next_warp;
    VX_priority_encoder #(.N(`NUM_WARPS)) ready_warp (
        .data_in(pending),
        .index_out(next_warp),
        `UNUSED_PIN(onehot_out),
        `UNUSED_PIN(valid_out)
    );

    VX_execute_if #(.data_t(tcu_execute_t)) core_execute();
    VX_result_if #(.data_t(tcu_result_t)) core_result();
    VX_txbar_bus_if core_bar();
    VX_lsu_mem_if #(
        .NUM_LANES(WORDS_PER_REG),
        .DATA_SIZE(LSU_WORD_SIZE),
        .TAG_WIDTH(LSU_TAG_WIDTH),
        .FLAGS_WIDTH(MEM_FLAGS_WIDTH)
    ) fragment_io();

    wire is_step = (TCU_STEP_MODE == SW_STEPS) && (execute_if.data.op_type == INST_TCU_MMA_STEP);
    wire step_ready;
    logic step_ack_valid;
    tcu_header_t step_ack_header;
    wire accept_step = is_step && (state == EXECUTE) && (input_warp == active_warp)
        && (!step_ack_valid || result_if.ready);

    VX_tcu_op_core #(.INSTANCE_ID(INSTANCE_ID)) core (
        `SCOPE_IO_BIND (0)
        .clk(clk),
        .reset(reset),
        .execute_if(core_execute),
        .tcu_lsu_mem_if(fragment_io),
        .txbar_bus_if(core_bar),
        .sw_step_valid(execute_if.valid && accept_step),
        .sw_step_cmd(execute_if.data.rs1_data[0][17:0]),
        .sw_step_ready(step_ready),
        .result_if(core_result)
    );

    assign core_bar.ready = 1'b1;
    `UNUSED_VAR({core_bar.valid, core_bar.data, core_result.data})
    assign core_result.ready = 1'b1;
    assign core_execute.valid = (state == LAUNCH);

    wire [1:0] active_sparse = sparsity[active_warp];
    wire [3:0] active_fmt = input_fmt[active_warp];
    logic [7:0] chunk_k;
    always_comb begin
        case (active_fmt)
            TCU_FP16_ID, TCU_BF16_ID: chunk_k = active_sparse != 0 ? 8'd16 : 8'd32;
            TCU_FP8_ID, TCU_BF8_ID, TCU_MXFP8_ID, TCU_I8_ID, TCU_U8_ID:
                chunk_k = active_sparse != 0 ? 8'd32 : 8'd64;
            default: chunk_k = active_sparse != 0 ? 8'd8 : 8'd16;
        endcase
    end

    // Sparse fragments store K masks in register 0. Its first word also
    // carries the number of packed payload registers above the 16-bit mask.
    always_comb begin
        core_execute.data = '0;
        core_execute.data.header = headers[active_warp][0];
        core_execute.data.op_type = INST_TCU_MMA_OP;
        core_execute.data.rs1_data[0] = BUFFER_BASE + ((active_sparse == 2 || (TCU_STEP_MODE == SW_STEPS && active_sparse == 1)) ? 32'd128 : 32'd0);
        core_execute.data.rs1_data[1] = BUFFER_BASE + (active_sparse != 0 ? 32'd128 : 32'd0);
        core_execute.data.rs1_data[2] = BUFFER_BASE;
        core_execute.data.rs1_data[3] = BUFFER_BASE;
        core_execute.data.rs2_data[0] = BUFFER_BASE;
        core_execute.data.rs2_data[1] = BUFFER_BASE;
        core_execute.data.rs2_data[3] = {chunk_k,
            active_sparse == 2 ? frag_a[active_warp][0][0][21:16] : 6'd0,
            active_sparse != 0 ? frag_b[active_warp][0][0][21:16] : 6'd0,
            output_fmt[active_warp], active_fmt, active_sparse, 2'b11};
    end

    assign execute_if.ready = is_step ? (accept_step && step_ready) : !pending[input_warp];
    assign result_if.valid = step_ack_valid || (state == WRITEBACK);
    assign result_if.data.header = step_ack_valid ? step_ack_header : headers[active_warp][result_reg];
    assign result_if.data.data = step_ack_valid ? '0 : frag_cd[active_warp][result_reg];

    function automatic logic [7:0] accumulator_index(input logic [7:0] row_major_idx);
        // WMMA's accumulator registers are ordered by 8x4 micro-tile.
        return {row_major_idx[7], row_major_idx[3:2],
                row_major_idx[6:4], row_major_idx[1:0]};
    endfunction

    logic [1:0] lg_element_bytes;
    always_comb begin
        case (active_fmt)
            TCU_FP16_ID, TCU_BF16_ID: lg_element_bytes = 1;
            TCU_FP8_ID, TCU_BF8_ID, TCU_MXFP8_ID, TCU_I8_ID, TCU_U8_ID: lg_element_bytes = 0;
            default: lg_element_bytes = 2;
        endcase
    end

    // Serve the OP core's block interface directly from captured registers.
    // Dense fragments have the same register layout as WMMA. Reorder them
    // into the OP core's K-major stream and FEOP accumulator block order.
    wire fragment_fire = fragment_io.req_valid && fragment_io.req_ready;
    assign fragment_io.req_ready = !fragment_io.rsp_valid || fragment_io.rsp_ready;
    `UNUSED_VAR({fragment_io.req_data.flags, fragment_io.req_data.byteen})

    logic [WORDS_PER_REG-1:0][31:0] read_words;
    for (genvar lane = 0; lane < WORDS_PER_REG; ++lane) begin : g_word
        wire [7:0] word_idx = fragment_io.req_data.addr[lane][7:0];
        wire [2:0] reg_idx = word_idx[7:5];
        wire [4:0] lane_idx = word_idx[4:0];
        wire [7:0] c_block = 8'(int'(word_idx) / TCU_FEOP_NUM_MULS);
        wire [7:0] c_elem = 8'(int'(word_idx) % TCU_FEOP_NUM_MULS);
        wire [7:0] c_row = 8'((int'(c_block) / TCU_FEOP_N_STEPS) * TCU_FEOP_BLOCK_M_SIZE
                            + int'(c_elem) / TCU_FEOP_BLOCK_N_SIZE);
        wire [7:0] c_col = 8'((int'(c_block) % TCU_FEOP_N_STEPS) * TCU_FEOP_BLOCK_N_SIZE
                            + int'(c_elem) % TCU_FEOP_BLOCK_N_SIZE);
        wire [7:0] c_row_major = 8'(int'(c_row) * TCU_TC_N_OP + int'(c_col));
        wire [7:0] c_idx = active_sparse != 0 ? c_row_major : accumulator_index(c_row_major);
        wire [3:0] k_word = word_idx[7:4];
        wire [31:0] dense_a_word, dense_b_word;

        for (genvar b = 0; b < 4; ++b) begin : g_dense_byte
            wire [9:0] stream_byte = {word_idx, 2'(b)};
            wire [3:0] mn = 4'(stream_byte >> lg_element_bytes);
            wire [1:0] byte_mask = (2'd1 << lg_element_bytes) - 2'd1;
            wire [1:0] word_byte = (stream_byte[5:4] & ~byte_mask)
                | (stream_byte[1:0] & byte_mask);
            // A is distributed by 8 rows and B by 8 columns per register.
            assign dense_a_word[b*8 +: 8] = frag_a[active_warp]
                [{mn[3], k_word[3:2]}][{mn[2:0], k_word[1:0]}][word_byte*8 +: 8];
            assign dense_b_word[b*8 +: 8] = frag_b[active_warp]
                [{k_word[3:2], mn[3]}][{mn[2:0], k_word[1:0]}][word_byte*8 +: 8];
        end

        always_comb begin
            case (fragment_io.req_data.tag.value)
                1: begin
                    if (active_sparse == 2 && lane < WORDS_PER_REG / 2)
                        read_words[lane] = {16'b0, frag_a[active_warp][0][lane_idx][15:0]};
                    else
                        read_words[lane] = {16'b0, frag_b[active_warp][0][lane_idx][15:0]};
                end
                2: read_words[lane] = active_sparse == 0 ? dense_a_word : frag_a[active_warp][reg_idx][lane_idx];
                4: read_words[lane] = active_sparse == 0 ? dense_b_word : frag_b[active_warp][reg_idx][lane_idx];
                8: read_words[lane] = frag_cd[active_warp][c_idx[7:5]][c_idx[4:0]];
                default: read_words[lane] = '0;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            pending <= '0;
            active_warp <= '0;
            result_reg <= '0;
            fragment_io.rsp_valid <= 1'b0;
            step_ack_valid <= 1'b0;
        end else begin
            if (result_if.ready)
                step_ack_valid <= 1'b0;
            if (execute_if.valid && execute_if.ready && is_step) begin
                step_ack_valid <= 1'b1;
                step_ack_header <= execute_if.data.header;
            end
            if (execute_if.valid && execute_if.ready && !is_step) begin
                frag_a[input_warp][input_reg] <= execute_if.data.rs1_data;
                frag_b[input_warp][input_reg] <= execute_if.data.rs2_data;
                frag_cd[input_warp][input_reg] <= execute_if.data.rs3_data;
                headers[input_warp][input_reg] <= execute_if.data.header;
                if (input_reg == 3'd7) begin
                    pending[input_warp] <= 1'b1;
                    input_fmt[input_warp] <= execute_if.data.op_args.tcu.fmt_s;
                    output_fmt[input_warp] <= execute_if.data.op_args.tcu.fmt_d;
                    sparsity[input_warp] <= execute_if.data.op_args.tcu.step_m[1:0];
                end
            end

            if (fragment_io.rsp_ready)
                fragment_io.rsp_valid <= 1'b0;
            if (fragment_fire) begin
                if (fragment_io.req_data.rw) begin
                    for (int lane = 0; lane < WORDS_PER_REG; ++lane) begin
                        logic [7:0] row_major_idx, dst_idx;
                        row_major_idx = fragment_io.req_data.addr[lane][7:0];
                        dst_idx = active_sparse != 0 ? row_major_idx : accumulator_index(row_major_idx);
                        if (fragment_io.req_data.mask[lane])
                            frag_cd[active_warp][dst_idx[7:5]][dst_idx[4:0]] <= fragment_io.req_data.data[lane];
                    end
                end else begin
                    fragment_io.rsp_data.data <= read_words;
                    fragment_io.rsp_data.tag <= fragment_io.req_data.tag;
                    fragment_io.rsp_data.mask <= fragment_io.req_data.mask;
                    fragment_io.rsp_valid <= 1'b1;
                end
            end

            case (state)
                IDLE: if (|pending) begin
                    active_warp <= next_warp;
                    state <= LAUNCH;
                end
                LAUNCH: if (core_execute.ready) state <= EXECUTE;
                EXECUTE: if (core_result.valid) begin
                    result_reg <= '0;
                    state <= WRITEBACK;
                end
                WRITEBACK: if (result_if.ready && !step_ack_valid) begin
                    if (result_reg == 3'd7) begin
                        pending[active_warp] <= 1'b0;
                        state <= IDLE;
                    end else begin
                        result_reg <= result_reg + 1'b1;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
