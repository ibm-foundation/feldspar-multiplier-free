`timescale 1ns/1ps
module tb;
  reg clk=0, rst=1;
  reg [203:0] v;
  reg [203:0] vec [0:511];
  reg [31:0] yref [0:3];
  reg valid, row_start, row_end; reg [2:0] plane; reg [63:0] pw,mw,xw;
  wire signed [31:0] y; wire y_valid;
  qa_lane_pipe dut(.clk(clk),.rst(rst),.valid(valid),.row_start(row_start),.row_end(row_end),
              .plane(plane),.pw(pw),.mw(mw),.xw(xw),.y(y),.y_valid(y_valid));
  integer i, ri, fails;
  always #100 clk=~clk;
  initial begin
    $dumpfile("pipe_sdf.vcd"); $dumpvars(1,dut); $sdf_annotate("results/qa_lane_pipe.sdf", dut);
    $sdf_annotate("results/qa_lane_pipe.sdf", dut);
    $readmemh("tb/lane_vec.hex",vec); $readmemh("tb/yref.hex",yref);
    valid=0; row_start=0; row_end=0; plane=0; pw=0; mw=0; xw=0;
    ri=0; fails=0;
    repeat(2) @(negedge clk); rst=0;
    for (i=0;i<512;i=i+1) begin
      @(negedge clk);
      v = vec[i];
      valid=v[200]; row_start=v[199]; row_end=v[198];
      plane=v[194:192]; pw=v[191:128]; mw=v[127:64]; xw=v[63:0];
    end
    @(negedge clk); valid=0;
    repeat(6) @(negedge clk);
    if (fails==0) $display("PIPE SDF SIM: PASS exact (%0d rows)", ri);
    else $display("PIPE SDF SIM: FAIL %0d", fails);
    $finish;
  end
  always @(posedge clk) if (y_valid) begin
    if (y !== $signed(yref[ri])) begin fails=fails+1; $display("row %0d got %0d want %0d",ri,y,$signed(yref[ri])); end
    ri=ri+1;
  end
endmodule
