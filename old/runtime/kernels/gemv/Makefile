# fc_gemv kernel layer — build and verify.
#
#   make test                     native build, all kernels bit-exact vs ref
#   make bench                    + the GEMV microbenchmark
#   make portability              compile every non-native ISA backend
#   make ISA=avx2 test            force an ISA on a native-capable host
#
# `portability` is the honest substitute for running on hardware we do not
# have: it proves the x86 / POWER / Z backends COMPILE for their targets
# with real vector instructions emitted. It does NOT prove they execute
# correctly — that needs the hardware, and until then those rows are
# reported as not-run, never as measured (CLAUDE.md reporting rule 1).

CC      ?= cc
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra
CODEC   := ../../codec
SRC     := fc_registry.c fc_cpu.c fc_gemv_ref.c fc_gemv_lut.c fc_gemv_trit.c fc_gemv_trit_simd.c \
           fc_gemv_dq.c fc_gemv_dqx.c fc_gemv_amx.c fc_gemv_accel.c fc_gemv_simd.c fc_gemv_pkpack.c fc_gemv_pk.c $(CODEC)/fcs_kernel.c $(CODEC)/fcs_read.c
TARGETM := $(shell $(CC) -dumpmachine 2>/dev/null)

# Native ISA flags: opt in to the widest baseline the host can run.
ifneq (,$(findstring aarch64,$(TARGETM))$(findstring arm64,$(TARGETM)))
  ISAFLAGS ?=
endif

# Apple GPU kernel (dq-metal): macOS only, opt-in at runtime.
# Apple AMX-coprocessor kernel (dq-accel, exact-in-fp32 limbs via
# Accelerate sgemm): macOS arm64 only, opt-in by name (rank below auto).
ifneq (,$(findstring apple,$(TARGETM)))
  SRC      += fc_gemv_metal.m
  CFLAGS   += -DFC_METAL -DFC_ACCEL
  LDEXTRA  += -framework Metal -framework Foundation -framework Accelerate
else
  # glibc hides clock_gettime/CLOCK_MONOTONIC under strict -std=c11;
  # Darwin exposes them (its ncurses cflags add _DARWIN_C_SOURCE).
  CFLAGS   += -D_GNU_SOURCE
endif

# NVIDIA GPU kernels (dq-cuda, dq-cuda-c16): build with `make CUDA=1`
# where nvcc exists (H100 nodes). Static cudart so the test
# binary runs without LD_LIBRARY_PATH gymnastics.
ifeq ($(CUDA),1)
  NVCC     ?= nvcc
  NVARCH   ?= -arch=native
  CFLAGS   += -DFC_CUDA
  CUDA_OBJ := fc_gemv_cuda.o
  LDEXTRA  += fc_gemv_cuda.o -lcudart_static -ldl -lrt -lpthread -lstdc++
  ifneq ($(CUDA_HOME),)
    LDEXTRA += -L$(CUDA_HOME)/lib64
  endif

fc_gemv_cuda.o: fc_gemv_cuda.cu fc_gemv_int.h fc_gemv.h
	$(NVCC) -O3 $(NVARCH) -c fc_gemv_cuda.cu -o $@

cuda_profile_bench: cuda_profile_bench.cu
	$(NVCC) -O3 $(NVARCH) -o $@ cuda_profile_bench.cu
endif
CUDA_OBJ ?=
ifneq (,$(findstring x86_64,$(TARGETM)))
  ISAFLAGS ?= -mavx2
endif
ifneq (,$(findstring powerpc64,$(TARGETM)))
  ISAFLAGS ?= -mvsx -mcpu=power9
endif
ifneq (,$(findstring s390x,$(TARGETM)))
  ISAFLAGS ?= -mzvector -march=z14
endif
ISAFLAGS ?=

ifeq ($(ISA),avx2)
  ISAFLAGS := -mavx2
endif
ifeq ($(ISA),avx512)
  ISAFLAGS := -mavx512f -mavx512bw -mavx512vl
endif

fc_gemv_test: fc_gemv_test.c $(SRC) fc_gemv.h fc_gemv_int.h $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(ISAFLAGS) -o $@ fc_gemv_test.c $(SRC) $(LDEXTRA)

test: fc_gemv_test
	./fc_gemv_test

bench: fc_gemv_test
	./fc_gemv_test --bench

# --- cross-target compile verification --------------------------------
# Every backend must at least COMPILE for its ISA on every commit, so a
# change to the shared code cannot quietly break a platform we cannot run
# here. -ffreestanding keeps clang off the missing target libc; these
# kernels need no libc.
#
# TWO TIERS, and the script says which one it used, because they are not
# the same evidence:
#   codegen  (-c)             front end AND backend: real instructions were
#                             selected for the target.
#   syntax   (-fsyntax-only)  front end only: the intrinsics exist and
#                             type-check, but no instruction was emitted.
# Apple's clang ships AArch64 and X86 backends only, so a stock macOS host
# gets codegen for x86 and syntax-only for POWER and Z. Installing a
# full-target LLVM (brew install llvm) upgrades those two to codegen; the
# Makefile picks it up automatically.
PORT_CC := $(shell test -x /opt/homebrew/opt/llvm/bin/clang && \
                   echo /opt/homebrew/opt/llvm/bin/clang || echo clang)
PORT_TGTS := $(shell $(PORT_CC) -print-targets 2>/dev/null | awk '{print $$1}')
XBASE   := -O2 -std=c11 -Wall -Wextra -ffreestanding
XCODEGEN := $(XBASE) -c -o /dev/null
XSYNTAX  := $(XBASE) -fsyntax-only

# $(call xcheck,<pretty name>,<llvm target name>,<flags>)
define xcheck
	@if echo "$(PORT_TGTS)" | tr ' ' '\n' | grep -qx '$(2)'; then \
	  echo "== $(1): codegen =="; \
	  $(PORT_CC) $(3) $(XCODEGEN) fc_gemv_simd.c; \
	  $(PORT_CC) $(3) $(XCODEGEN) fc_gemv_trit_simd.c; \
	else \
	  echo "== $(1): SYNTAX ONLY (this clang has no $(2) backend) =="; \
	  $(PORT_CC) $(3) $(XSYNTAX) fc_gemv_simd.c; \
	  $(PORT_CC) $(3) $(XSYNTAX) fc_gemv_trit_simd.c; \
	fi
endef

portability:
	$(call xcheck,x86-64 AVX2,x86-64,-target x86_64-linux-gnu -mavx2)
	$(call xcheck,x86-64 AVX-512,x86-64,-target x86_64-linux-gnu -mavx512f -mavx512bw -mavx512vl)
	$(call xcheck,POWER9 VSX (ppc64le),ppc64le,-target powerpc64le-linux-gnu -mvsx -mcpu=power9)
	$(call xcheck,IBM Z z14 vector (s390x),systemz,-target s390x-linux-gnu -mzvector -march=z14)
	$(call xcheck,AArch64 NEON,aarch64,-target aarch64-linux-gnu)
	@echo
	@echo "compiled for target -- NOT EXECUTED. Execution on x86/POWER/Z"
	@echo "needs those machines; until then those rows report not-run."

# Prove real vector instructions came out, not a scalar fallback. Needs a
# backend for the target, so it is silent where only syntax was checked.
PORT_ASM := $(XBASE) -S -o -
portability-asm:
	@echo "-- avx2:   $$($(PORT_CC) -target x86_64-linux-gnu -mavx2 $(PORT_ASM) fc_gemv_simd.c 2>/dev/null | grep -c vpmaddwd) vpmaddwd"
	@echo "-- avx512: $$($(PORT_CC) -target x86_64-linux-gnu -mavx512f -mavx512bw -mavx512vl $(PORT_ASM) fc_gemv_simd.c 2>/dev/null | grep -c 'zmm') zmm operands"
	@echo "-- vsx:    $$($(PORT_CC) -target powerpc64le-linux-gnu -mvsx -mcpu=power9 $(PORT_ASM) fc_gemv_simd.c 2>/dev/null | grep -c vmsumshm) vmsumshm"
	@echo "-- zvec:   $$($(PORT_CC) -target s390x-linux-gnu -mzvector -march=z14 $(PORT_ASM) fc_gemv_simd.c 2>/dev/null | grep -cE 'vm(a?)(e|o)h') vm[a]eh/vm[a]oh (the backend fuses our add into multiply-and-add)"
	@echo "-- neon:   $$($(PORT_CC) -target aarch64-linux-gnu $(PORT_ASM) fc_gemv_simd.c 2>/dev/null | grep -cE 'smlal|smull') smlal/smull"
	@echo "-- ternary select-add (fc_gemv_trit_simd.c): the datapath must be compare/and/add only --"
	@echo "-- trit avx512: $$($(PORT_CC) -target x86_64-linux-gnu -mavx512f -mavx512bw -mavx512vl $(PORT_ASM) fc_gemv_trit_simd.c 2>/dev/null | grep -cE 'vpcmpgt|vpadd|vpsub|vpternlog|vpand') cmp/add/sub/ternlog/and on $$($(PORT_CC) -target x86_64-linux-gnu -mavx512f -mavx512bw -mavx512vl $(PORT_ASM) fc_gemv_trit_simd.c 2>/dev/null | grep -c zmm) zmm operands; $$($(PORT_CC) -target x86_64-linux-gnu -mavx512f -mavx512bw -mavx512vl $(PORT_ASM) fc_gemv_trit_simd.c 2>/dev/null | grep -cE 'vpmul|vpmadd') vector multiplies (must be 0)"
	@echo "-- trit neon:   $$($(PORT_CC) -target aarch64-linux-gnu $(PORT_ASM) fc_gemv_trit_simd.c 2>/dev/null | grep -cE '\bcm(gt|lt)\b') cmgt/cmlt; $$($(PORT_CC) -target aarch64-linux-gnu $(PORT_ASM) fc_gemv_trit_simd.c 2>/dev/null | grep -cE '\b(smull|smlal|sdot|mla)\b') vector multiplies (must be 0)"

clean:
	rm -f fc_gemv_test

.PHONY: test bench portability portability-asm clean
