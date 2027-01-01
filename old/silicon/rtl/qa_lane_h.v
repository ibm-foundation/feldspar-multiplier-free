// qa_lane_h.v -- candidate A, Horner variant. Traversal contract: planes in
// DESCENDING order (b = 7 .. 0), words in any order within a plane;
// plane_last marks the final word of each plane; row_start on the first
// beat of the row, row_end on the last. Between planes the accumulator
// doubles (free wiring); per-beat arithmetic is a narrow 16-bit add.
// No barrel shifter, no per-beat 32-bit carry propagate.
module qa_lane_h (
    input clk, input rst, input valid,
    input row_start, input row_end, input plane_last,
    input [63:0] pw, input [63:0] mw, input [63:0] xw,
    output reg signed [31:0] y, output reg y_valid
);
    function [6:0] pc64; input [63:0] v; integer i; begin
        pc64 = 7'd0;
        for (i = 0; i < 64; i = i + 1) pc64 = pc64 + {6'd0, v[i]};
    end endfunction

    wire [6:0] cp = pc64(pw & xw);
    wire [6:0] cm = pc64(mw & xw);
    wire signed [8:0] d = $signed({2'b00, cp}) - $signed({2'b00, cm});

    reg  signed [15:0] part;              // per-plane partial (narrow)
    reg  signed [31:0] acc;               // folded once per plane
    wire signed [15:0] part_sum = (row_start | plane_start) ? {{7{d[8]}},d}
                                                            : part + {{7{d[8]}},d};
    reg  plane_start;                     // next beat begins a new plane
    wire signed [31:0] fold = ((row_start ? 32'sd0 : acc) <<< 1) + 32'sd0; // placeholder
    // acc update: on plane_last, acc <- (acc<<1 for all but... ) see below
    wire signed [31:0] acc_folded = ( (first_plane ? 32'sd0 : (acc <<< 1)) )
                                    + {{16{part_sum[15]}}, part_sum};
    reg first_plane;
    always @(posedge clk) begin
        y_valid <= 1'b0;
        if (rst) begin
            acc <= 32'sd0; part <= 16'sd0; plane_start <= 1'b1; first_plane <= 1'b1;
        end else if (valid) begin
            if (row_start) first_plane <= 1'b1;
            if (plane_last) begin
                acc  <= acc_folded;
                part <= 16'sd0;
                plane_start <= 1'b1;
                if (!row_start) first_plane <= 1'b0;
                else            first_plane <= 1'b0;
                if (row_end) begin y <= acc_folded; y_valid <= 1'b1;
                                   acc <= 32'sd0; first_plane <= 1'b1; end
            end else begin
                part <= part_sum;
                plane_start <= 1'b0;
            end
        end
    end
endmodule
