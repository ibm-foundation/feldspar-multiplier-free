read_lef /tmp/orfs/flow/platforms/sky130hd/lef/sky130_fd_sc_hd.tlef
read_lef /tmp/orfs/flow/platforms/sky130hd/lef/sky130_fd_sc_hd_merged.lef
read_liberty /tmp/sky130.lib
read_verilog mapped_qa_lane_pnr.v
link_design qa_lane
initialize_floorplan -utilization 60 -aspect_ratio 1.0 -core_space 2 -site unithd
make_tracks
place_pins -hor_layers met3 -ver_layers met2
global_placement -density 0.75
detailed_placement
check_placement
create_clock -name clk -period 8 [get_ports clk]
estimate_parasitics -placement
report_checks -path_delay max -digits 3 -format full_clock_expanded > results/place_timing.txt
report_design_area
write_def results/qa_lane_placed.def
exit
