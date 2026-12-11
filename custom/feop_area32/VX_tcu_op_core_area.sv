`include "VX_define.vh"

module VX_tcu_op_core_area import VX_gpu_pkg::*, VX_tcu_pkg::*; #(
    localparam REQ_WIDTH = `NUM_LSU_LANES * (1 + LSU_ADDR_WIDTH + `XLEN + LSU_WORD_SIZE + MEM_FLAGS_WIDTH) + 1 + LSU_TAG_WIDTH,
    localparam RSP_WIDTH = `NUM_LSU_LANES * (1 + `XLEN) + LSU_TAG_WIDTH
) (
    input wire clk,
    input wire reset,
    input wire execute_valid,
    input tcu_execute_t execute_data,
    output wire execute_ready,
    output wire result_valid,
    output tcu_result_t result_data,
    input wire result_ready,
    output wire mem_req_valid,
    output wire [REQ_WIDTH-1:0] mem_req_data,
    input wire mem_req_ready,
    input wire mem_rsp_valid,
    input wire [RSP_WIDTH-1:0] mem_rsp_data,
    output wire mem_rsp_ready,
    output wire txbar_valid,
    output txbar_t txbar_data,
    input wire txbar_ready
);
    VX_execute_if #(.data_t(tcu_execute_t)) execute_if();
    VX_result_if #(.data_t(tcu_result_t)) result_if();
    VX_lsu_mem_if #(
        .NUM_LANES (`NUM_LSU_LANES),
        .DATA_SIZE (LSU_WORD_SIZE),
        .TAG_WIDTH (LSU_TAG_WIDTH)
    ) mem_if();
    VX_txbar_bus_if txbar_if();

    assign execute_if.valid = execute_valid;
    assign execute_if.data = execute_data;
    assign execute_ready = execute_if.ready;
    assign result_valid = result_if.valid;
    // The core disables register writeback and leaves bytesel undriven.
    assign result_if.data.header.bytesel = '0;
    assign result_data = result_if.data;
    assign result_if.ready = result_ready;
    assign mem_req_valid = mem_if.req_valid;
    assign mem_req_data = mem_if.req_data;
    assign mem_if.req_ready = mem_req_ready;
    assign mem_if.rsp_valid = mem_rsp_valid;
    assign mem_if.rsp_data = mem_rsp_data;
    assign mem_rsp_ready = mem_if.rsp_ready;
    assign txbar_valid = txbar_if.valid;
    assign txbar_data = txbar_if.data;
    assign txbar_if.ready = txbar_ready;

    VX_tcu_op_core dut (
        .clk(clk),
        .reset(reset),
        .execute_if(execute_if),
        .result_if(result_if),
        .tcu_lsu_mem_if(mem_if),
        .txbar_bus_if(txbar_if)
    );
endmodule
