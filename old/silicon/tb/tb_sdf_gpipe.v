`timescale 1ns/1ps
module tb;
  reg clk=0, rst=1;
  reg [135:0] v; reg [135:0] vec [0:511]; reg [31:0] yref [0:3];
  reg valid,row_start,row_end; reg [63:0] w_flat,x_flat;
  wire signed [31:0] y; wire y_valid;
  mac8_gang_pipe dut(.clk(clk),.rst(rst),.valid(valid),.row_start(row_start),.row_end(row_end),
                .w_flat(w_flat),.x_flat(x_flat),.y(y),.y_valid(y_valid));
  integer i, ri, fails;
  always #100 clk=~clk;
  initial begin
    $dumpfile("gpipe_sdf.vcd"); $dumpvars(1,dut); $sdf_annotate("results/mac8_gang_pipe.sdf", dut);
    $sdf_annotate("results/mac8_gang_pipe.sdf", dut);
    $readmemh("tb/gang_vec.hex",vec); $readmemh("tb/yref.hex",yref);
    valid=0;row_start=0;row_end=0;w_flat=0;x_flat=0; ri=0; fails=0;
    repeat(2) @(negedge clk); rst=0;
    for (i=0;i<512;i=i+1) begin
      @(negedge clk);
      v=vec[i];
      valid=v[132]; row_start=v[131]; row_end=v[130];
      w_flat=v[127:64]; x_flat=v[63:0];
    end
    @(negedge clk); valid=0; repeat(6) @(negedge clk);
    if (fails==0) $display("GPIPE SDF SIM: PASS exact (%0d rows)", ri); else $display("GPIPE SDF SIM: FAIL %0d",fails);
    $finish;
  end
  always @(posedge clk) if (y_valid) begin
    if (y !== $signed(yref[ri])) begin fails=fails+1; end
    ri=ri+1;
  end
endmodule
