# runtime/codec — the shared .fs3 codec implementation.
#
#   make test     fcs_selftest: goldens + oracle + every stream class,
#                 bit-exact. Required before any commit that touches
#                 fcs_read.c, fcs_kernel.c, or the golden generators.
#
# Goldens are GENERATED from the Python reference
# (reference/v3/gen_golden.py, gen_stream_golden.py) and never
# hand-edited — normative vectors come from the reference implementation.

CC     ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

fcs_selftest: tests/fcs_selftest.c fcs_kernel.c fcs_read.c fcs_kernel.h \
              fcs_read.h fcs_golden.h fcs_stream_golden.h
	$(CC) $(CFLAGS) -I. -o $@ tests/fcs_selftest.c fcs_kernel.c fcs_read.c

test: fcs_selftest
	./fcs_selftest

clean:
	rm -f fcs_selftest

.PHONY: test clean
