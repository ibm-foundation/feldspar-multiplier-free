# Base-beta^2 carry-save GEMV harness (Metal, Apple silicon).
# Kernel source is compiled at runtime (no offline metal toolchain needed).
csa_gemv: csa_gemv.m csa_gemv.metal csa_table.h
	clang -O2 -fobjc-arc -framework Foundation -framework Metal \
	    -o $@ csa_gemv.m

.PHONY: run clean
run: csa_gemv
	./csa_gemv

clean:
	rm -f csa_gemv
