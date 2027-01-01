read_lef /tmp/orfs/flow/platforms/sky130hd/lef/sky130_fd_sc_hd.tlef
read_lef /tmp/orfs/flow/platforms/sky130hd/lef/sky130_fd_sc_hd_merged.lef
read_liberty /tmp/sky130.lib
read_verilog mapped_qa_lane_pnr.v
link_design qa_lane
initialize_floorplan -utilization 55 -aspect_ratio 1.0 -core_space 2 -site unithd
make_tracks
place_pins -hor_layers met3 -ver_layers met2
global_placement -density 0.7
detailed_placement
create_clock -name clk -period 8 [get_ports clk]
report_checks -path_delay max -digits 3 > results/pnr_timing.txt
set_routing_layers -signal met1-met5

# drop synthetic constant nets if they carry no instance terminals
set blk [ord::get_db_block]
foreach nname {zero_ one_} {
  set n [$blk findNet $nname]
  if {$n ne "NULL"} {
    puts "net $nname iterms: [llength [$n getITerms]]"
    if {[llength [$n getITerms]] == 0} { odb::dbNet_destroy $n } else {
      $n setSpecial
      $n setSigType GROUND
    }
  }
}
global_route
detailed_route -verbose 0
write_def results/qa_lane_routed.def
report_design_area
exit
