// fp16lite_mac.v -- fp16 x fp16 multiply, fp32-accumulate baseline tile.
// "lite": truncating rounding, no denormals/NaN/Inf handling -- this UNDER-
// counts real fp16 FMA area, so ratios against it are conservative.
module fp16lite_mac (
    input clk, input rst, input valid, input row_start, input row_end,
    input [15:0] a, input [15:0] b,
    output reg [31:0] y, output reg y_valid
);
    // fp16 fields
    wire sa = a[15], sb = b[15];
    wire [4:0] ea = a[14:10], eb = b[14:10];
    wire [10:0] ma = {1'b1, a[9:0]}, mb = {1'b1, b[9:0]};
    // product: sign, exp, 22-bit mantissa
    wire sp = sa ^ sb;
    wire [21:0] mp = ma * mb;
    wire nrm = mp[21];
    wire [8:0] ep = {4'd0,ea} + {4'd0,eb} - 9'd15 + {8'd0, nrm} + 9'd112; // rebias to fp32(127)
    wire [23:0] mpn = nrm ? {mp[21:0], 2'b00} >> 1 : {mp[21:0], 2'b00}; // 1.23
    // accumulator in fp32-like (s, e[7:0], m 1.23 in [26:3] guard)
    reg        as_; reg [7:0] ae; reg [26:0] am; // 1.23 + 3 guard
    wire       ps_ = sp; wire [7:0] pe = ep[7:0]; wire [26:0] pm = {mpn, 3'b000};
    // align smaller operand
    wire a_big = (ae > pe) || (ae == pe && am >= pm);
    wire [7:0] ediff = a_big ? (ae - pe) : (pe - ae);
    wire [26:0] big_m = a_big ? am : pm;
    wire [26:0] sml_m = (ediff > 8'd26) ? 27'd0 : ((a_big ? pm : am) >> ediff);
    wire        big_s = a_big ? as_ : ps_;
    wire        sml_s = a_big ? ps_ : as_;
    wire [27:0] mag = (big_s == sml_s) ? ({1'b0,big_m} + {1'b0,sml_m})
                                       : ({1'b0,big_m} - {1'b0,sml_m});
    wire [7:0]  be  = a_big ? ae : pe;
    // leading-zero normalize (28-bit)
    integer i; reg [4:0] lz;
    always @* begin
        lz = 5'd28;
        for (i = 27; i >= 0; i = i - 1)
            if (mag[i] && lz == 5'd28) lz = 5'd27 - i[4:0];
    end
    wire [27:0] mn = mag << lz;
    wire [7:0]  en = be + 8'd1 - {3'd0, lz};
    wire zero = (mag == 28'd0);
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) begin as_ <= 1'b0; ae <= 8'd0; am <= 27'd0; end
        else if (valid) begin
            if (row_start) begin as_ <= ps_; ae <= pe; am <= pm; end
            else begin
                as_ <= big_s;
                ae  <= zero ? 8'd0 : en;
                am  <= zero ? 27'd0 : mn[27:1];
            end
            if (row_end) begin
                y <= {big_s, (zero?8'd0:en), (zero?23'd0:mn[26:4])};
                y_valid <= 1'b1;
                as_ <= 1'b0; ae <= 8'd0; am <= 27'd0;
            end
        end
    end
endmodule
