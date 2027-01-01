all:
	@echo "targets: verify synth"
verify:
	./tb_run && ./tbh_run
synth:
	./flow/synth.sh qa_lane rtl/qa_lane.v && ./flow/synth.sh mac8_gang rtl/mac8_gang.v
