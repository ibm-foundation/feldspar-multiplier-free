// qa_lane_pipe_f.v -- formal copy of qa_lane_pipe with an overflow-freedom
// proof: for any input sequence with rows of at most MAXBEATS beats,
// |acc| <= beats_so_far * 8192 at all times (k-induction invariant), hence
// no int32 overflow for K <= 4096 with margin factor 256.
module qa_lane_pipe_f (
    input clk, input rst, input valid,
    input row_start, input row_end,
    input [2:0] plane,
    input [63:0] pw, input [63:0] mw, input [63:0] xw,
    output reg signed [31:0] y, output reg y_valid
);
    localparam MAXBEATS = 512;   // 8 planes x 64 words = K=4096
    function [4:0] pc16; input [15:0] v; integer i; begin
        pc16=5'd0; for(i=0;i<16;i=i+1) pc16=pc16+{4'd0,v[i]};
    end endfunction
    wire [63:0] pa = pw & xw;
    wire [63:0] ma = mw & xw;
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
`ifdef FORMAL
    reg f_past_valid; initial f_past_valid = 0;
    always @(posedge clk) f_past_valid <= 1'b1;
    initial assume (rst);
    always @(*) if (!f_past_valid) assume (rst);

    reg [10:0] c; initial c = 0;
    always @(posedge clk) begin
        if (rst) c <= 0;
        else if (v2) begin
            if (re2) c <= 0;
            else if (rs2) c <= 1;
            else c <= c + 1;
        end
    end
    always @(*) assume (c <= MAXBEATS);

    // inductive chain, phase-gated:
    // v1 => chunk counts were written from real (bounded) selects
    always @(*) if (f_past_valid && v1)
        assert (p0<=5'd16 && p1<=5'd16 && p2<=5'd16 && p3<=5'd16
             && m0<=5'd16 && m1<=5'd16 && m2<=5'd16 && m3<=5'd16);
    // v2 => d2 was computed from bounded chunk sums
    always @(*) if (f_past_valid && v2)
        assert (d2 <= 9'sd64 && d2 >= -9'sd64);
    // main invariant: |acc| <= beats x 8192
    always @(*) if (f_past_valid && !rst)
        assert (acc <= ($signed({21'd0,c}) <<< 13)
             && acc >= -($signed({21'd0,c}) <<< 13));
`endif
endmodule
