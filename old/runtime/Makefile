# feldspar-chat — engine selection at build time:
#   make                                     # stub engine (no deps)
#   make ENGINE=llamacpp LLAMA=~/llama.cpp   # real inference (build llama.cpp first)
#   make ENGINE=feldspar FELDSPAR_CANDIDATE=example
#   make ENGINE=feldspar FELDSPAR_CANDIDATE=<name>   # your kernel in
#                                                # engines/<name>/
# Targets: feldspar-chat (TUI), fc_bench (headless harness), test, clean.
# llama.cpp GPU (Metal/CUDA) is a property of the llama.cpp build; the
# ^B toggle / --backend gpu probe it at runtime.

CC      ?= cc
ENGINE  ?= stub
# Where rustup puts the host toolchain; cargo needs its bin dir on PATH
# or the build dies with "could not execute process rustc -vV".
RUST_BIN := $(HOME)/.rustup/toolchains/stable-$(shell uname -m | \
              sed 's/arm64/aarch64/')-apple-darwin/bin
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra -pthread
CFLAGS  += -Isrc
NCURSES := $(shell pkg-config --libs ncursesw 2>/dev/null || \
             pkg-config --libs ncurses 2>/dev/null || echo -lncurses)
NCFLAGS := $(shell pkg-config --cflags ncursesw 2>/dev/null)
# glibc hides clock_gettime & friends under strict -std=c11; Darwin gets
# _DARWIN_C_SOURCE via the ncursesw cflags above, Linux gets this.
ifeq (,$(findstring apple,$(shell $(CC) -dumpmachine 2>/dev/null)))
  CFLAGS += -D_GNU_SOURCE
endif
LDLIBS  := -lpthread -lm

ifeq ($(ENGINE),llamacpp)
  LLAMA   ?= $(HOME)/llama.cpp
  ENG_SRC := engines/llamacpp/engine_llamacpp.c
  CFLAGS  += -I$(LLAMA)/include -I$(LLAMA)/ggml/include
  LDLIBS  += -L$(LLAMA)/build/bin -lllama -lggml -lggml-base \
             -Wl,-rpath,$(LLAMA)/build/bin
else ifeq ($(ENGINE),feldspar)
  FELDSPAR_CANDIDATE ?= example
  CAND_DIR := engines/$(FELDSPAR_CANDIDATE)
  CAND_SRC := $(wildcard $(CAND_DIR)/*.c)
  ifeq ($(CAND_SRC),)
    $(error no candidate sources in $(CAND_DIR))
  endif
  # candidates link the bit-sliced kernel library; the two NEON TUs keep
  # their arch pins (see kernels/neon-bitsliced/Makefile for why +nosha3)
  QK_DIR  := kernels/neon-bitsliced
  QK_SRC  := $(QK_DIR)/fk_pack.c $(QK_DIR)/fk_ref.c $(QK_DIR)/fk_neon.c \
             $(QK_DIR)/fk_neon_sha3.c $(QK_DIR)/fk_dispatch.c
  # Current-line candidates link the shared codec (stream reader + ladder
  # datapath). codec-vehicle stops there — it has no LM graph.
  ifeq ($(FELDSPAR_CANDIDATE),codec-vehicle)
    CAND_SRC += codec/fcs_kernel.c codec/fcs_read.c
  endif
  # LM candidates additionally link the multi-ISA coded-GEMV kernel layer
  # and the shared transformer core. The datapath is then a RUNTIME choice
  # (FC_KERNEL), not a build-time fork; ISA backends compile in when the
  # build target supports them.
  LM_CANDIDATES := llama mup
  ifneq (,$(filter $(FELDSPAR_CANDIDATE),$(LM_CANDIDATES)))
    GEMV_DIR := kernels/gemv
    CAND_SRC += codec/fcs_kernel.c codec/fcs_read.c \
                $(GEMV_DIR)/fc_registry.c $(GEMV_DIR)/fc_cpu.c \
                $(GEMV_DIR)/fc_gemv_ref.c $(GEMV_DIR)/fc_gemv_lut.c \
                $(GEMV_DIR)/fc_gemv_dq.c $(GEMV_DIR)/fc_gemv_dqx.c $(GEMV_DIR)/fc_gemv_amx.c $(GEMV_DIR)/fc_gemv_accel.c $(GEMV_DIR)/fc_gemv_simd.c \
                $(GEMV_DIR)/fc_gemv_pkpack.c $(GEMV_DIR)/fc_gemv_pk.c \
                $(GEMV_DIR)/fc_gemv_trit.c $(GEMV_DIR)/fc_gemv_trit_simd.c \
                lm/lm_arch.c lm/lm_json.c lm/tok.c
    # The transformer core has two implementations behind one header.
    # LM_IMPL=c   lm/lm_model.c
    # LM_IMPL=rust runtime/lm-rs, a staticlib exporting the same lm.h
    #             symbols, so the engines link against it unchanged. The
    #             codec, the coded-GEMV kernels, the arch parser and the
    #             tokenizer stay C in BOTH configurations — the parallel
    #             implementation replaces the model layer only, which is
    #             where every memory bug of this line has been.
    # Both are judged by the same three suites; nothing switches over on
    # the strength of "it compiles".
    # DEFAULT since 2026-08-16. The Rust core is bit-identical to the C
    # one on every family and kernel (runtime/lm/test_cores.sh) and passes
    # the same suites, so the default moves to the implementation whose
    # class of bug is checked by the compiler rather than by luck.
    # LM_IMPL=c remains fully supported and is the fallback if Rust is
    # unavailable — but that has to be asked for, never silently
    # substituted: a build that quietly served a different core than the
    # one requested is precisely the failure this tree keeps hitting.
    LM_IMPL ?= rust
    ifeq ($(LM_IMPL),rust)
      ifeq (,$(wildcard $(RUST_BIN)/cargo)$(shell command -v cargo 2>/dev/null))
        $(error LM_IMPL=rust (the default) needs a Rust toolchain, and none \
was found. Install one (brew install rustup && rustup toolchain install \
stable), or build the C core explicitly with LM_IMPL=c)
      endif
      CFLAGS  += -DLM_IMPL_RUST
      LM_RSLIB := lm-rs/target/release/liblm_rs.a
      LDLIBS  += $(abspath $(LM_RSLIB))
    else
      CAND_SRC += lm/lm_model.c
    endif
    # PIN FLOATING-POINT CONTRACTION OFF for the LM core.
    #
    # C compilers may contract `h += m * x` into an FMA; whether they do is
    # a property of the compiler, its flags and the target ISA. So the
    # declared-fp path was NOT reproducible across platforms — the same C
    # source could give different logits on aarch64 and x86, which quietly
    # undercuts the multi-ISA story. The Rust core never contracts, and
    # that disagreement is exactly how this surfaced: llama matched
    # bit-for-bit (all its muP scalars are 1.0, where fma(1,x,h) == h+x)
    # while every MuP family differed by ~1e-7.
    #
    # Turning contraction off makes the fp path defined by the source
    # rather than by the toolchain, on every target, in both cores. It
    # does not touch the codec path, which is integer and exact by
    # construction.
    CFLAGS += -ffp-contract=off
    CFLAGS += -I$(GEMV_DIR) -Ilm
    TGT := $(shell $(CC) -dumpmachine 2>/dev/null)
    # Apple GPU kernel (dq-metal): macOS only, opt-in at runtime
    # (FC_KERNEL=dq-metal; auto never selects it). dq-accel (Apple AMX
    # coprocessor via Accelerate, exact-in-fp32 limbs) rides the same
    # branch — fc_gemv_accel.c is in CAND_SRC unconditionally but its
    # whole TU is guarded by FC_ACCEL, defined only here.
    ifneq (,$(findstring apple,$(TGT)))
      CAND_SRC += $(GEMV_DIR)/fc_gemv_metal.m
      CFLAGS   += -DFC_METAL -DFC_ACCEL
      LDLIBS   += -framework Metal -framework Foundation -framework Accelerate
    endif
    # NVIDIA GPU kernels (dq-cuda, dq-cuda-c16): `make CUDA=1` where
    # nvcc exists (H100 nodes). Opt-in at runtime like dq-metal.
    ifeq ($(CUDA),1)
      NVCC   ?= nvcc
      NVARCH ?= -arch=native
      CFLAGS += -DFC_CUDA
      EXTRA_OBJ += build/fc_gemv_cuda.o build/lm_gpu.o
      LDLIBS += -lcudart_static -ldl -lrt -lpthread -lstdc++
      ifneq ($(CUDA_HOME),)
        LDLIBS += -L$(CUDA_HOME)/lib64
      endif
build/fc_gemv_cuda.o: $(GEMV_DIR)/fc_gemv_cuda.cu | build
	$(NVCC) -O3 $(NVARCH) -I$(GEMV_DIR) -c $< -o $@

build/lm_gpu.o: lm/lm_gpu.cu | build
	$(NVCC) -O3 $(NVARCH) -c $< -o $@
    endif
    ifneq (,$(findstring x86_64,$(TGT)))
      CFLAGS += -mavx2
    endif
    ifneq (,$(findstring powerpc64,$(TGT)))
      CFLAGS += -mvsx -mcpu=power9
    endif
    ifneq (,$(findstring s390x,$(TGT)))
      CFLAGS += -mzvector -march=z14
    endif
  endif
  ENG_SRC := src/engine_feldspar.c $(CAND_SRC) $(QK_SRC)
  CFLAGS  += -DFC_ENGINE_FELDSPAR -DFC_FELDSPAR_MAPPED -I$(CAND_DIR) -I$(QK_DIR)
  TARGETM := $(shell $(CC) -dumpmachine 2>/dev/null)
  ifneq (,$(findstring aarch64,$(TARGETM))$(findstring arm64,$(TARGETM)))
    build/fk_neon.o:      CFLAGS += -O3 -march=armv8.2-a+nosha3
    build/fk_neon_sha3.o: CFLAGS += -O3 -march=armv8.2-a+sha3
  endif
  # feldspar-v1 (exact Boolean) and feldspar-dq (dequant control) both link
  # the kernels/feldspar core; FS_SHAPE=3b selects the 3B-MoE-class
  # shapes (default: pythia-70m)
  ifneq (,$(filter $(FELDSPAR_CANDIDATE),feldspar-v1 feldspar-dq moe-swa-v1 archive/feldspar-v1 archive/feldspar-dq))
    # QZCORE holds the chat-only extensions (algos, attn, gen2); the shared
    # exact-Boolean core (feldspar.c/.h, feldspar_gen.h) is DEDUPED — it lives in
    # the research tree's canonical core module. Override QZCORE_CANON
    # to build this subtree standalone against a copy elsewhere.
    QZCORE       := kernels/feldspar
    QZCORE_CANON ?= ../reference/v2
    ENG_SRC += $(QZCORE_CANON)/feldspar.c $(QZCORE)/feldspar_algos.c $(QZCORE)/feldspar_attn.c
    CFLAGS  += -I$(QZCORE) -I$(QZCORE_CANON)
    ifeq ($(FS_SHAPE),3b)
      CFLAGS += -DFV_SHAPE_3B
    endif
    build/feldspar.o build/feldspar_algos.o build/feldspar_attn.o: CFLAGS += -O3
  endif
else
  ENG_SRC := engines/stub/engine_stub.c
endif

ENG_OBJ  := $(patsubst %.m,build/%.o,$(patsubst %.c,build/%.o,$(notdir $(ENG_SRC)))) $(EXTRA_OBJ)
APP_OBJ  := build/fc_main.o build/fc_telemetry.o $(ENG_OBJ)
BENCH_OBJ:= build/fc_bench.o build/fc_telemetry.o $(ENG_OBJ)

VPATH := src:harness:engines/stub:engines/llamacpp:engines:$(CAND_DIR):codec:lm:kernels/gemv:$(QK_DIR):$(QZCORE):$(QZCORE_CANON)

all: feldspar-chat fc_bench

# Switching ENGINE / FELDSPAR_CANDIDATE MUST rebuild. Without this stamp,
# make finds the existing fc_bench newer than every object it knows about
# and declares it up to date — leaving you running the PREVIOUS engine
# while believing you built the one you asked for. That is a silently
# wrong binary, which is worse than a build error, and it hid a real
# candidate mismatch until the suite check caught it. The stamp name
# encodes the selection, and creating it removes the others, so any
# change to the selection makes every object out of date.
# LM_IMPL belongs in this id for the same reason ENGINE and the candidate
# do: it changes which objects are linked. Leaving it out let `make
# LM_IMPL=rust` keep a binary built from the C core, so a run could
# measure one core while reporting the other — the same silently-stale
# build this stamp exists to prevent.
CAND_ID    := $(ENGINE)-$(subst /,_,$(FELDSPAR_CANDIDATE))-$(LM_IMPL)
CAND_STAMP := build/.selection-$(CAND_ID)

$(CAND_STAMP): | build
	@rm -f build/.selection-*
	@touch $@

feldspar-chat: $(APP_OBJ)
	$(CC) $(CFLAGS) -o $@ $(APP_OBJ) $(NCURSES) $(LDLIBS)

fc_bench: $(BENCH_OBJ) $(LM_RSLIB)
	$(CC) $(CFLAGS) -o $@ $(BENCH_OBJ) $(LDLIBS)

# Rust core. CARGO is resolved from the rustup toolchain if it is not on
# PATH, so a plain `make LM_IMPL=rust` works without shell setup.
# cargo finds rustc on PATH, so pointing at cargo alone is not enough —
# the toolchain's bin directory has to be on PATH or the build dies with
# "could not execute process rustc -vV".
CARGO_ENV := PATH="$(RUST_BIN):$$PATH"
CARGO ?= cargo
# Depend on the actual sources: a rule with no prerequisites is never
# out of date, so editing the Rust and rebuilding would have linked the
# PREVIOUS staticlib without a word. cargo would have got this right if
# it had been asked; it was not being asked.
LM_RS_SRC := $(wildcard lm-rs/src/*.rs) $(wildcard lm-rs/coded/src/*.rs) lm-rs/Cargo.toml lm-rs/coded/Cargo.toml
.PHONY: lm-rs
lm-rs:
	cd lm-rs && $(CARGO_ENV) $(CARGO) build --release
lm-rs/target/release/liblm_rs.a: $(LM_RS_SRC)
	cd lm-rs && $(CARGO_ENV) $(CARGO) build --release

build/%.o: %.c src/fc_engine.h src/fc_telemetry.h src/fc_flags.h $(CAND_STAMP) | build
	$(CC) $(CFLAGS) $(NCFLAGS) -c $< -o $@

# Objective-C sources (the Apple-GPU kernel); same flags, same stamp.
build/%.o: %.m src/fc_engine.h src/fc_telemetry.h src/fc_flags.h $(CAND_STAMP) | build
	$(CC) $(CFLAGS) $(NCFLAGS) -c $< -o $@

build:
	mkdir -p build

test: feldspar-chat
	./feldspar-chat --selftest $(MODEL)
	python3 tests/tui_test.py ./feldspar-chat $(MODEL)

# machine-verifies the §7.5 QK identity + skeleton reduction (spec §11.4
# style) for the exported exact scorer, across dims/grids/exponents
# The coded-QK identity proof. It pointed at ../code/core/, a path that
# stopped existing at the 2026-08-12 reorg, so this target had been
# unbuildable — and a proof that cannot run is how working code comes to
# be treated as unwritten. The core now lives in reference/v2/.
test-qk: | build
	$(CC) -O2 -std=c11 -Wall -Wextra -Ikernels/feldspar -I../reference/v2 \
	  -o build/test_qk tests/test_qk_exact.c ../reference/v2/feldspar.c \
	  kernels/feldspar/feldspar_attn.c -lm
	./build/test_qk

clean:
	rm -rf build feldspar-chat fc_bench

.PHONY: all test test-qk clean
