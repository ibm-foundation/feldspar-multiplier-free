// f_equiv16.v -- width-reduced structural twins (16b words, same
// architecture: select/AND -> chunk popcounts -> merge -> subtract ->
// shift -> shared accumulator; pipe = 3-stage with control-in-pipe).
module lane16 (
    input clk, input rst, input valid, input row_start, input row_end,
    input [2:0] plane, input [15:0] pw, input [15:0] mw, input [15:0] xw,
    output reg signed [31:0] y, output reg y_valid
);
    integer i; reg [4:0] cp, cm;
    wire [15:0] pa=pw&xw, ma=mw&xw;
    always @* begin
        cp=0; cm=0;
        for(i=0;i<16;i=i+1) begin cp=cp+{4'd0,pa[i]}; cm=cm+{4'd0,ma[i]}; end
    end
    wire signed [6:0] d = $signed({2'b00,cp}) - $signed({2'b00,cm});
    wire signed [31:0] contrib = $signed({{25{d[6]}},d}) <<< plane;
    reg signed [31:0] acc;
    wire signed [31:0] sum = (row_start ? 32'sd0 : acc) + contrib;
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) acc <= 0;
        else if (valid) begin
            if (row_end) begin y<=sum; y_valid<=1'b1; acc<=0; end
            else acc<=sum;
        end
    end
endmodule
module lane16_pipe (
    input clk, input rst, input valid, input row_start, input row_end,
    input [2:0] plane, input [15:0] pw, input [15:0] mw, input [15:0] xw,
    output reg signed [31:0] y, output reg y_valid
);
    function [2:0] pc4; input [3:0] v; integer i; begin
        pc4=0; for(i=0;i<4;i=i+1) pc4=pc4+{2'd0,v[i]};
    end endfunction
    wire [15:0] pa=pw&xw, ma=mw&xw;
    reg [2:0] p0,p1,p2,p3,m0,m1,m2,m3; reg v1,rs1,re1; reg [2:0] b1;
    always @(posedge clk) begin
        if (rst) v1<=0;
        else begin
            v1<=valid; rs1<=row_start; re1<=row_end; b1<=plane;
            p0<=pc4(pa[3:0]); p1<=pc4(pa[7:4]); p2<=pc4(pa[11:8]); p3<=pc4(pa[15:12]);
            m0<=pc4(ma[3:0]); m1<=pc4(ma[7:4]); m2<=pc4(ma[11:8]); m3<=pc4(ma[15:12]);
        end
    end
    wire [4:0] cp={2'd0,p0}+{2'd0,p1}+{2'd0,p2}+{2'd0,p3};
    wire [4:0] cm={2'd0,m0}+{2'd0,m1}+{2'd0,m2}+{2'd0,m3};
    reg signed [6:0] d2; reg v2,rs2,re2; reg [2:0] b2;
    always @(posedge clk) begin
        if (rst) v2<=0;
        else begin v2<=v1; rs2<=rs1; re2<=re1; b2<=b1;
            d2<=$signed({2'b00,cp})-$signed({2'b00,cm}); end
    end
    wire signed [31:0] contrib = $signed({{25{d2[6]}},d2}) <<< b2;
    reg signed [31:0] acc;
    wire signed [31:0] sum = (rs2 ? 32'sd0 : acc) + contrib;
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) acc<=0;
        else if (v2) begin
            if (re2) begin y<=sum; y_valid<=1'b1; acc<=0; end
            else acc<=sum;
        end
    end
endmodule
module f_equiv16 (
    input clk, input valid, input row_start, input row_end,
    input [2:0] plane, input [15:0] pw, input [15:0] mw, input [15:0] xw
);
    reg [2:0] warm=0;
    always @(posedge clk) if (warm!=3'd7) warm<=warm+1;
    wire rst_w = (warm==3'd0);
    wire gv = valid && !rst_w;
    wire signed [31:0] yp; wire vp;
    lane16_pipe P (.clk(clk),.rst(rst_w),.valid(gv),.row_start(row_start),.row_end(row_end),
                   .plane(plane),.pw(pw),.mw(mw),.xw(xw),.y(yp),.y_valid(vp));
    reg v1=0,rs1=0,re1=0; reg [2:0] b1_=0; reg [15:0] pw1=0,mw1=0,xw1=0;
    reg v2=0,rs2=0,re2=0; reg [2:0] b2_=0; reg [15:0] pw2=0,mw2=0,xw2=0;
    always @(posedge clk) begin
        v1<=gv; rs1<=row_start; re1<=row_end; b1_<=plane; pw1<=pw; mw1<=mw; xw1<=xw;
        v2<=v1; rs2<=rs1; re2<=re1; b2_<=b1_; pw2<=pw1; mw2<=mw1; xw2<=xw1;
    end
    wire signed [31:0] yf; wire vf;
    lane16 F (.clk(clk),.rst(rst_w),.valid(v2),.row_start(rs2),.row_end(re2),
              .plane(b2_),.pw(pw2),.mw(mw2),.xw(xw2),.y(yf),.y_valid(vf));
    always @(posedge clk) if (warm>=3'd4) begin
        assert (vp==vf);
        if (vp) assert (yp==yf);
    end
endmodule
