// qa_lane.v -- Feldspar select-add PE, candidate A (bit-plane lane).
// Structural mirror of the qk_ref algebra: per cycle, one 64-bit word of one
// activation bit-plane against one row's plus/minus planes:
//   contrib = ( popcount(P & X) - popcount(M & X) ) << plane
// accumulated in int32 across all (plane, word) pairs of a row.
// Multiplier-free: AND, popcount adder tree, shift, add.
// Exactness contract: bit-identical to qk_gemv_ref for any traversal order
// of a row's (plane, word) pairs with row_start on the first and row_end on
// the last beat.

module qa_lane (
    input             clk,
    input             rst,
    input             valid,       // beat carries data
    input             row_start,   // first beat of a row
    input             row_end,     // last beat of a row
    input      [2:0]  plane,       // activation bit index b
    input      [63:0] pw,          // plus-plane word
    input      [63:0] mw,          // minus-plane word
    input      [63:0] xw,          // activation-plane word
    output reg signed [31:0] y,
    output reg        y_valid
);

    function [6:0] pc64;
        input [63:0] v;
        integer i;
        begin
            pc64 = 7'd0;
            for (i = 0; i < 64; i = i + 1)
                pc64 = pc64 + {6'd0, v[i]};
        end
    endfunction

    wire [6:0] cp = pc64(pw & xw);
    wire [6:0] cm = pc64(mw & xw);
    wire signed [8:0]  d       = $signed({2'b00, cp}) - $signed({2'b00, cm});
    wire signed [31:0] contrib = $signed({{23{d[8]}}, d}) <<< plane;

    reg signed [31:0] acc;
    wire signed [31:0] sum = (row_start ? 32'sd0 : acc) + contrib;

    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) begin
            acc <= 32'sd0;
        end else if (valid) begin
            if (row_end) begin
                y       <= sum;
                y_valid <= 1'b1;
                acc     <= 32'sd0;
            end else begin
                acc <= sum;
            end
        end
    end

endmodule
