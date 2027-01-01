# kernels/neon-bitsliced — bit-sliced ternary GEMV: build, verify, measure.
#   make            # fk_test + fk_bench for the native (or CC=) target
#   make test       # 36-case exactness suite vs naive ground truth
#   make bench      # single-core GMAC/s + EOR3 / CSA-vs-direct ratios
#   ./run_qemu.sh   # cross-compile + qemu, SHA3 and pre-SHA3 CPU models
#
# fk_neon.c is pinned to -march=armv8.2-a+nosha3 (the explicit +nosha3
# matters: Apple clang keeps the native CPU's SHA3 feature under a plain
# -march=armv8.2-a and will fuse eor+eor into eor3) and fk_neon_sha3.c to
# -march=armv8.2-a+sha3; runtime dispatch keeps the latter off pre-SHA3 parts.

CC      ?= cc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra
LDFLAGS ?=

TARGET := $(shell $(CC) -dumpmachine 2>/dev/null)
ifneq (,$(findstring aarch64,$(TARGET))$(findstring arm64,$(TARGET)))
  ARCH_GENERIC := -march=armv8.2-a+nosha3
  ARCH_SHA3    := -march=armv8.2-a+sha3
endif

OBJS = fk_pack.o fk_ref.o fk_neon.o fk_neon_sha3.o fk_dispatch.o

all: fk_test fk_bench

fk_test: $(OBJS) fk_test.o
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ fk_test.o $(OBJS)

fk_bench: $(OBJS) fk_bench.o
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ fk_bench.o $(OBJS)

fk_neon.o: fk_neon.c fk_gemv.h fk_internal.h
	$(CC) $(CFLAGS) $(ARCH_GENERIC) -c $< -o $@

fk_neon_sha3.o: fk_neon_sha3.c fk_gemv.h fk_internal.h
	$(CC) $(CFLAGS) $(ARCH_SHA3) -c $< -o $@

%.o: %.c fk_gemv.h fk_internal.h
	$(CC) $(CFLAGS) -c $< -o $@

test: fk_test
	./fk_test

bench: fk_bench
	./fk_bench

clean:
	rm -f *.o fk_test fk_bench

.PHONY: all test bench clean
