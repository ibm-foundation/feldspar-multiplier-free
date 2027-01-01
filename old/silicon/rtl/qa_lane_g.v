// qa_lane_g.v -- ganged candidate A: W 64-bit words per beat, one shared
// accumulator and control. Same semantics as qa_lane, W*64 weight positions
// per beat = 8*W MAC-equivalents/cycle. Zero-padded tail beats are exact.
module qa_lane_g #(parameter W = 2) (
    input clk, input rst, input valid,
    input row_start, input row_end,
    input [2:0] plane,
    input [W*64-1:0] pw, input [W*64-1:0] mw, input [W*64-1:0] xw,
    output reg signed [31:0] y, output reg y_valid
);
    integer i;
    reg [12:0] cp, cm;   // up to W=32 headroom
    always @* begin
        cp = 13'd0; cm = 13'd0;
        for (i = 0; i < W*64; i = i + 1) begin
            cp = cp + {12'd0, pw[i] & xw[i]};
            cm = cm + {12'd0, mw[i] & xw[i]};
        end
    end
    wire signed [14:0] d = $signed({2'b00,cp}) - $signed({2'b00,cm});
    wire signed [31:0] contrib = $signed({{17{d[14]}}, d}) <<< plane;
    reg signed [31:0] acc;
    wire signed [31:0] sum = (row_start ? 32'sd0 : acc) + contrib;
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) acc <= 32'sd0;
        else if (valid) begin
            if (row_end) begin y <= sum; y_valid <= 1'b1; acc <= 32'sd0; end
            else acc <= sum;
        end
    end
endmodule
