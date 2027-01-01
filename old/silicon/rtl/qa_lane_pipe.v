// qa_lane_pipe.v -- candidate A, 3-stage pipelined. Same exactness contract
// as qa_lane (any traversal order of a row's (plane, word) beats), results
// identical, latency +2 cycles. Pipeline registers double as glitch
// barriers: no combinational path exceeds ~1/3 of the flat lane's depth.
// S1: select + per-16b chunk popcounts (registered)
// S2: chunk merge -> cp, cm; d = cp - cm (registered)
// S3: shift by plane; accumulate; emit on row_end.
module qa_lane_pipe (
    input clk, input rst, input valid,
    input row_start, input row_end,
    input [2:0] plane,
    input [63:0] pw, input [63:0] mw, input [63:0] xw,
    output reg signed [31:0] y, output reg y_valid
);
    function [4:0] pc16; input [15:0] v; integer i; begin
        pc16=5'd0; for(i=0;i<16;i=i+1) pc16=pc16+{4'd0,v[i]};
    end endfunction

    wire [63:0] pa = pw & xw;
    wire [63:0] ma = mw & xw;

    // ---- stage 1 registers ----
    reg [4:0] p0,p1,p2,p3, m0,m1,m2,m3;
    reg       v1, rs1, re1; reg [2:0] b1;
    always @(posedge clk) begin
        if (rst) v1 <= 1'b0;
        else begin
            v1 <= valid; rs1 <= row_start; re1 <= row_end; b1 <= plane;
            p0 <= pc16(pa[15:0]);  p1 <= pc16(pa[31:16]);
            p2 <= pc16(pa[47:32]); p3 <= pc16(pa[63:48]);
            m0 <= pc16(ma[15:0]);  m1 <= pc16(ma[31:16]);
            m2 <= pc16(ma[47:32]); m3 <= pc16(ma[63:48]);
        end
    end

    // ---- stage 2 registers ----
    wire [6:0] cp = {2'd0,p0}+{2'd0,p1}+{2'd0,p2}+{2'd0,p3};
    wire [6:0] cm = {2'd0,m0}+{2'd0,m1}+{2'd0,m2}+{2'd0,m3};
    reg signed [8:0] d2; reg v2, rs2, re2; reg [2:0] b2;
    always @(posedge clk) begin
        if (rst) v2 <= 1'b0;
        else begin
            v2 <= v1; rs2 <= rs1; re2 <= re1; b2 <= b1;
            d2 <= $signed({2'b00,cp}) - $signed({2'b00,cm});
        end
    end

    // ---- stage 3: shift + accumulate ----
    wire signed [31:0] contrib = $signed({{23{d2[8]}},d2}) <<< b2;
    reg signed [31:0] acc;
    wire signed [31:0] sum = (rs2 ? 32'sd0 : acc) + contrib;
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) acc <= 32'sd0;
        else if (v2) begin
            if (re2) begin y <= sum; y_valid <= 1'b1; acc <= 32'sd0; end
            else acc <= sum;
        end
    end
endmodule
