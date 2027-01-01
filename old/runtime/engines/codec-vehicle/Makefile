CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

# Standalone tools only. The engine build (fcs_hooks.c + codec_vehicle.c +
# the shared codec in runtime/codec/) is driven by the runtime Makefile:
#   make -C ../.. ENGINE=feldspar FELDSPAR_CANDIDATE=codec-vehicle
# Tool mains live in tools/ so the candidate wildcard never links them.
#
# The codec selftest moved with the codec it tests:
#   make -C ../../codec test

CODEC := ../../codec

fcs_bench: tools/fcs_bench.c $(CODEC)/fcs_kernel.c $(CODEC)/fcs_kernel.h
	$(CC) $(CFLAGS) -I$(CODEC) -o $@ tools/fcs_bench.c $(CODEC)/fcs_kernel.c

.PHONY: bench clean
bench: fcs_bench
	./fcs_bench

clean:
	rm -f fcs_bench
