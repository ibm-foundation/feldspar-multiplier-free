// mac_gang_p.v -- parameterized int8 MAC gang, N products, shared tree+acc.
module mac_gang_p #(parameter N = 16) (
    input clk, input rst, input valid, input row_start, input row_end,
    input [N*8-1:0] w_flat, input [N*8-1:0] x_flat,
    output reg signed [31:0] y, output reg y_valid
);
    integer i;
    reg signed [31:0] s;
    always @* begin
        s = 32'sd0;
        for (i = 0; i < N; i = i + 1)
            s = s + $signed(w_flat[i*8 +: 8]) * $signed({1'b0, x_flat[i*8 +: 8]});
    end
    reg signed [31:0] acc;
    wire signed [31:0] sum = (row_start ? 32'sd0 : acc) + s;
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) acc <= 32'sd0;
        else if (valid) begin
            if (row_end) begin y <= sum; y_valid <= 1'b1; acc <= 32'sd0; end
            else acc <= sum;
        end
    end
endmodule
