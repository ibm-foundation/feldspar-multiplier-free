# usage: openroad power_tile.tcl with env TOP, SRC, ACTW, ACTX (and lane extras)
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
if {[catch {global_route} err]} { puts "GRT-FALLBACK: $err" }
if {[catch {estimate_parasitics -global_routing} err2]} {
  puts "PARA-FALLBACK: $err2"
  estimate_parasitics -placement
}
report_checks -path_delay max -digits 3
# measured input activities (per-port), clock activity implicit
set_power_activity -input -activity 0.45
if {$::env(TOP) eq "qa_lane"} {
  set_power_activity -input_ports {pw} -activity $::env(A1)
  set_power_activity -input_ports {mw} -activity $::env(A2)
  set_power_activity -input_ports {xw} -activity $::env(A3)
} else {
  set_power_activity -input_ports {w_flat} -activity $::env(A1)
  set_power_activity -input_ports {x_flat} -activity $::env(A2)
}
set_power_activity -input_ports {valid} -activity 0.02
set_power_activity -input_ports {rst} -activity 0.0
report_power
exit
