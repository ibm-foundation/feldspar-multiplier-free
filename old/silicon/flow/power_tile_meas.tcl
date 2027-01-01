read_lef /tmp/orfs/flow/platforms/sky130hd/lef/sky130_fd_sc_hd.tlef
read_lef /tmp/orfs/flow/platforms/sky130hd/lef/sky130_fd_sc_hd_merged.lef
read_liberty /tmp/sky130.lib
read_verilog $::env(SRC)
link_design $::env(TOP)
initialize_floorplan -utilization 60 -aspect_ratio 1.0 -core_space 2 -site unithd
make_tracks
place_pins -hor_layers met3 -ver_layers met2
global_placement -density 0.75
detailed_placement
create_clock -name clk -period 10 [get_ports clk]
if {[catch {global_route} e]} { puts "GRT-FALLBACK" }
if {[catch {estimate_parasitics -global_routing} e2]} { estimate_parasitics -placement }
# measured input-port activities
set_power_activity -input -activity 0.45
if {$::env(TOP) eq "qa_lane"} {
  set_power_activity -input_ports {pw} -activity 0.451
  set_power_activity -input_ports {mw} -activity 0.453
  set_power_activity -input_ports {xw} -activity 0.504
} else {
  set_power_activity -input_ports {w_flat} -activity 0.440
  set_power_activity -input_ports {x_flat} -activity 0.490
}
set_power_activity -input_ports {valid} -activity 0.02
set_power_activity -input_ports {rst} -activity 0.0
# measured per-pin activities (from gate-level VCD of this exact netlist)
source $::env(ACT)
report_power
exit
