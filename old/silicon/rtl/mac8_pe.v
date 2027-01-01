// mac8_pe.v -- baseline PE: one signed-int8 x u8 MAC per cycle into int32.
// Same accumulate/handshake discipline as qa_lane so the comparison is
// pipeline-fair. Throughput matching for the density ratio: qa_lane retires
// 64 weight positions per beat across 8 planes = 8 MAC-equivalents/cycle,
// so the matched baseline is EIGHT of these tiles (methodology in
// docs/RESULTS).

module mac8_pe (
    input             clk,
    input             rst,
    input             valid,
    input             row_start,
    input             row_end,
    input signed [7:0] w,
    input        [7:0] x,
    output reg signed [31:0] y,
    output reg        y_valid
);

    wire signed [16:0] p   = w * $signed({1'b0, x});
    reg  signed [31:0] acc;
    wire signed [31:0] sum = (row_start ? 32'sd0 : acc)
                             + {{15{p[16]}}, p};

    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) begin
            acc <= 32'sd0;
        end else if (valid) begin
            if (row_end) begin
                y       <= sum;
                y_valid <= 1'b1;
                acc     <= 32'sd0;
            end else begin
                acc <= sum;
            end
        end
    end

endmodule
