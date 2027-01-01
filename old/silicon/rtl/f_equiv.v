// f_equiv.v -- formal wrapper: qa_lane_pipe vs qa_lane, all inputs symbolic.
// Flat lane receives the same beat stream delayed 2 cycles, so both emit
// y_valid on the same cycle; assert stream equality + internal bounds.
module f_equiv (
    input clk,
    input valid, input row_start, input row_end,
    input [2:0] plane,
    input [63:0] pw, input [63:0] mw, input [63:0] xw
);
    // formal reset: one cycle at start, then released; asserts after warmup
    reg [2:0] warm = 0;
    always @(posedge clk) if (warm != 3'd7) warm <= warm + 1;
    wire rst_w = (warm == 3'd0);

    // pipelined DUT on live inputs
    wire signed [31:0] yp; wire vp;
    qa_lane_pipe P (.clk(clk), .rst(rst_w), .valid(valid && !rst_w),
        .row_start(row_start), .row_end(row_end), .plane(plane),
        .pw(pw), .mw(mw), .xw(xw), .y(yp), .y_valid(vp));

    // 2-cycle input delay line into the flat reference
    reg v_d1=0, rs_d1=0, re_d1=0; reg [2:0] b_d1=0; reg [63:0] pw_d1=0, mw_d1=0, xw_d1=0;
    reg v_d2=0, rs_d2=0, re_d2=0; reg [2:0] b_d2=0; reg [63:0] pw_d2=0, mw_d2=0, xw_d2=0;
    always @(posedge clk) begin
        v_d1<=valid && !rst_w; rs_d1<=row_start; re_d1<=row_end; b_d1<=plane; pw_d1<=pw; mw_d1<=mw; xw_d1<=xw;
        v_d2<=v_d1;  rs_d2<=rs_d1;    re_d2<=re_d1;   b_d2<=b_d1;  pw_d2<=pw_d1; mw_d2<=mw_d1; xw_d2<=xw_d1;
    end
    wire signed [31:0] yf; wire vf;
    qa_lane F (.clk(clk), .rst(rst_w), .valid(v_d2 && !rst_w),
        .row_start(rs_d2), .row_end(re_d2), .plane(b_d2),
        .pw(pw_d2), .mw(mw_d2), .xw(xw_d2), .y(yf), .y_valid(vf));

    // equivalence: same valid stream, same values when valid
    always @(posedge clk) if (warm >= 3'd4) begin
        assert (vp == vf);
        if (vp) assert (yp == yf);
    end

    // combinational structural bounds inside the pipe (re-derived here)
    wire [63:0] pa = pw & xw, ma = mw & xw;
    integer i; reg [6:0] cpa, cma;
    always @* begin
        cpa=0; cma=0;
        for (i=0;i<64;i=i+1) begin cpa=cpa+{6'd0,pa[i]}; cma=cma+{6'd0,ma[i]}; end
        assert (cpa <= 7'd64);
        assert (cma <= 7'd64);
    end
endmodule
