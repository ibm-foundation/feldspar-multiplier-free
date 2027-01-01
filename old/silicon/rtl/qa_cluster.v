// qa_cluster.v -- P pipelined lanes with independent beat ports. The
// weight-port bandwidth budget and scheduling policy live in the driver;
// the RTL measures real pipeline fill/drain and per-tile completion.
module qa_cluster #(parameter P=4) (
    input clk, input rst,
    input  [P-1:0]    valid,
    input  [P-1:0]    row_start,
    input  [P-1:0]    row_end,
    input  [P*3-1:0]  plane_flat,
    input  [P*64-1:0] pw_flat,
    input  [P*64-1:0] mw_flat,
    input  [P*64-1:0] xw_flat,
    output [P*32-1:0] y_flat,
    output [P-1:0]    y_valid
);
    genvar g;
    generate for (g=0; g<P; g=g+1) begin : LANES
        qa_lane_pipe u (
            .clk(clk), .rst(rst),
            .valid(valid[g]), .row_start(row_start[g]), .row_end(row_end[g]),
            .plane(plane_flat[g*3 +: 3]),
            .pw(pw_flat[g*64 +: 64]), .mw(mw_flat[g*64 +: 64]),
            .xw(xw_flat[g*64 +: 64]),
            .y(y_flat[g*32 +: 32]), .y_valid(y_valid[g])
        );
    end endgenerate
endmodule
