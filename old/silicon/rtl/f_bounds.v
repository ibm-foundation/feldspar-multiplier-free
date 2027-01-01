// f_bounds.v -- combinational structural bounds at FULL width (64b).
module f_bounds (input [63:0] pw, input [63:0] mw, input [63:0] xw, input [2:0] plane);
    wire [63:0] pa = pw & xw, ma = mw & xw;
    integer i; reg [6:0] cp, cm;
    always @* begin
        cp=0; cm=0;
        for (i=0;i<64;i=i+1) begin cp=cp+{6'd0,pa[i]}; cm=cm+{6'd0,ma[i]}; end
        assert (cp <= 7'd64);
        assert (cm <= 7'd64);
    end
    wire signed [8:0] d = $signed({2'b00,cp}) - $signed({2'b00,cm});
    wire signed [31:0] contrib = $signed({{23{d[8]}},d}) <<< plane;
    always @* begin
        assert (d >= -9'sd64 && d <= 9'sd64);
        assert (contrib >= -32'sd8192 && contrib <= 32'sd8192);
    end
endmodule
