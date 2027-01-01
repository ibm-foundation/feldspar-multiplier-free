// mac8_gang.v -- fair throughput-matched baseline: 8 parallel int8 x u8
// products, shared adder tree, single int32 accumulator. 8 MACs/cycle,
// matching qa_lane's 8 MAC-equivalents/cycle with shared accumulation.
module mac8_gang (
    input clk, input rst, input valid, input row_start, input row_end,
    input [63:0] w_flat,   // 8 x signed int8
    input [63:0] x_flat,   // 8 x u8
    output reg signed [31:0] y, output reg y_valid
);
    wire signed [16:0] p0 = $signed(w_flat[ 7: 0]) * $signed({1'b0,x_flat[ 7: 0]});
    wire signed [16:0] p1 = $signed(w_flat[15: 8]) * $signed({1'b0,x_flat[15: 8]});
    wire signed [16:0] p2 = $signed(w_flat[23:16]) * $signed({1'b0,x_flat[23:16]});
    wire signed [16:0] p3 = $signed(w_flat[31:24]) * $signed({1'b0,x_flat[31:24]});
    wire signed [16:0] p4 = $signed(w_flat[39:32]) * $signed({1'b0,x_flat[39:32]});
    wire signed [16:0] p5 = $signed(w_flat[47:40]) * $signed({1'b0,x_flat[47:40]});
    wire signed [16:0] p6 = $signed(w_flat[55:48]) * $signed({1'b0,x_flat[55:48]});
    wire signed [16:0] p7 = $signed(w_flat[63:56]) * $signed({1'b0,x_flat[63:56]});
    wire signed [19:0] s = p0+p1+p2+p3+p4+p5+p6+p7;
    reg  signed [31:0] acc;
    wire signed [31:0] sum = (row_start ? 32'sd0 : acc) + {{12{s[19]}},s};
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) acc <= 32'sd0;
        else if (valid) begin
            if (row_end) begin y <= sum; y_valid <= 1'b1; acc <= 32'sd0; end
            else acc <= sum;
        end
    end
endmodule
