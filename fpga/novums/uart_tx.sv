// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Minimal Synthesizable 8N1 UART Transmitter (115200 baud default at 100 MHz)
// =============================================================================
`timescale 1ns/1ps

module uart_tx #(
    parameter int CLKS_PER_BIT = 868 // 100_000_000 / 115_200 = 868
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] tx_data,
    input  logic       tx_valid,
    output logic       tx_ready,
    output logic       tx_pin
);
    typedef enum logic [1:0] {
        U_IDLE  = 2'd0,
        U_START = 2'd1,
        U_DATA  = 2'd2,
        U_STOP  = 2'd3
    } ustate_t;

    ustate_t     st;
    logic [15:0] clk_cnt;
    logic [2:0]  bit_idx;
    logic [7:0]  shift_reg;

    assign tx_ready = (st == U_IDLE);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st        <= U_IDLE;
            clk_cnt   <= 16'd0;
            bit_idx   <= 3'd0;
            shift_reg <= 8'd0;
            tx_pin    <= 1'b1;
        end else begin
            unique case (st)
                U_IDLE: begin
                    tx_pin <= 1'b1;
                    if (tx_valid) begin
                        shift_reg <= tx_data;
                        clk_cnt   <= 16'd0;
                        bit_idx   <= 3'd0;
                        st        <= U_START;
                    end
                end
                U_START: begin
                    tx_pin <= 1'b0;
                    if (clk_cnt == CLKS_PER_BIT[15:0] - 16'd1) begin
                        clk_cnt <= 16'd0;
                        st      <= U_DATA;
                    end else begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end
                end
                U_DATA: begin
                    tx_pin <= shift_reg[bit_idx];
                    if (clk_cnt == CLKS_PER_BIT[15:0] - 16'd1) begin
                        clk_cnt <= 16'd0;
                        if (bit_idx == 3'd7) begin
                            st <= U_STOP;
                        end else begin
                            bit_idx <= bit_idx + 3'd1;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end
                end
                U_STOP: begin
                    tx_pin <= 1'b1;
                    if (clk_cnt == CLKS_PER_BIT[15:0] - 16'd1) begin
                        clk_cnt <= 16'd0;
                        st      <= U_IDLE;
                    end else begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end
                end
            endcase
        end
    end
endmodule
