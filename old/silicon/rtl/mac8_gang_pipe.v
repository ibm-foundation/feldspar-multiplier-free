// mac8_gang_pipe.v -- fairness twin of qa_lane_pipe: 8 int8xu8 products
// registered (stage 1), shared tree + accumulate (stage 2). Latency +1.
module mac8_gang_pipe (
    input clk, input rst, input valid, input row_start, input row_end,
    input [63:0] w_flat, input [63:0] x_flat,
    output reg signed [31:0] y, output reg y_valid
);
    reg signed [16:0] p [0:7];
    reg v1, rs1, re1;
    integer i;
    always @(posedge clk) begin
        if (rst) v1 <= 1'b0;
        else begin
            v1 <= valid; rs1 <= row_start; re1 <= row_end;
            for (i=0;i<8;i=i+1)
                p[i] <= $signed(w_flat[i*8 +: 8]) * $signed({1'b0, x_flat[i*8 +: 8]});
        end
    end
    wire signed [19:0] s = p[0]+p[1]+p[2]+p[3]+p[4]+p[5]+p[6]+p[7];
    reg signed [31:0] acc;
    wire signed [31:0] sum = (rs1 ? 32'sd0 : acc) + {{12{s[19]}},s};
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) acc <= 32'sd0;
        else if (v1) begin
            if (re1) begin y <= sum; y_valid <= 1'b1; acc <= 32'sd0; end
            else acc <= sum;
        end
    end
endmodule
