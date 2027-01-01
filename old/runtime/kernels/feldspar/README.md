# Feldspar — C implementation package

Reference and optimized C implementations of the Feldspar exact Boolean
execution model (companion to `feldspar-exact-boolean-execution-proposal`
v0.2.0 and lab-notebook entries B3 and B11). feldspar-experimental; no
production-repo contact.

## Contents

| File | What it is |
|---|---|
| `feldspar.h` / `feldspar.c` | Core library: exact Hurwitz arithmetic, activation/weight packing, scalar exact GEMV, bit-sliced GEMV, write-side factorization, self-test with golden vectors from the verified Python reference |
| `feldspar_gen.h` | Generated: scalar tables (label multiply, conjugation, coordinates, Re-class) + the staged bit-sliced plane circuit (from `gen_c.py`) |
| `feldspar_gen2.h` | Generated: vperm stage tables (psi 32B, phi/cocycle/trit-add 16B, reclass 64B) + the collapse-plane flat ANF (from `gen_c2.py`) |
| `feldspar_algos.c` | The three interchangeable skeleton-GEMV kernels (see below) sharing the exponent-bucket accumulator and residual tail |
| `feldspar_attn.c` | Attention on the format: QK via the two-path inner product (both operands coded), ROM-free dyadic softmax, shift-add AV mixing with zero-weight skip, plus an independent integer reference for exactness checks |
| `bench.c` | B3 harness: linear-path decode benchmark (pythia-70m shapes), int8/fp32 baselines, occupancy sweep |
| `bench2.c` | B11 harness: three-algorithm cross-verification, attention exactness, full-decode-block benchmark |
| `dbg_vperm.c` | Single-pair pinpoint test for the vperm block |
| `gen_c.py` / `gen_c2.py` | Codegen (require `feldspar_boolean.py`, the machine-verified Python reference, on the path). NOTE: `gen_c2.py` is NOT currently in the tree (only `code/core/gen_c.py` is); `feldspar_gen2.h` is the committed generated artifact and cannot be regenerated until the generator is recovered — known gap, docs/engine-parity.md |

## The three kernel algorithms

All three compute identical results (verified bit-exact against the scalar
table path on every row) and differ only in how the label-multiply-and-classify
step is realized:

1. **bitsliced** — the staged plane circuit derived from the subgroup tower
   ({±1} ◁ Q8 ◁ 2T ◁ 2O): 111 bit-plane ops per 64-lane plane set. Fastest on
   every ISA tested; 64 lanes per operation.
2. **vperm** — byte-per-lane labels with the stage tables applied as
   in-register permutes, written once with GCC `__builtin_shuffle` and lowered
   by the compiler to `pshufb`/`vpshufb` (x86), `TBL` (arm64), `vperm`
   (POWER), `vperm` (s390x) — confirmed by disassembly on all four. 16 lanes
   per operation at 128-bit vectors; widening the vector type to 32/64 bytes
   (AVX2 `vpshufb`, AVX-512 `vpermb`/`vpermw`) is the direct upgrade path.
3. **bitsliced-w** — the identical staged circuit on GCC/clang generic
   vectors (`vector_size`): 128 lanes/op via NEON at 16 bytes; the same
   source lowers to AVX2/AVX-512 at 32/64 bytes on x86 (including
   vpternlogq fusion) with no code change. Added 2026-07-23 alongside:
   branchless NEON select-add for the residual tail (the lossless-mode
   bottleneck), and TBL2/TBL4 wide-table permutes in the vperm block.
   All cross-verified bit-exact against the scalar path, including a
   residual-occupied corpus.
4. **collapse** — flat two-level ANF for exactly the planes the accumulator
   consumes (k, half, one, sign) as functions of the 12 input label bits,
   with no intermediate product label. Don't-cares filled by staged-circuit
   extension. Term counts (1, 34, 366, 1220) vs the tower's 111 staged ops
   quantify that the subgroup tower *is* the compressed form of these
   functions; measured ~14x slower than bitsliced, included as the measured
   negative.

## Attention (B11)

Because attention weights are powers of two (B10), the exp table collapses:
`exp2(scaled integer score)` **is** a shift, so the softmax boundary is
subtract-max, one constant fixed-point multiply (CSD shift-adds in hardware),
clamp, and a shift-only sum normalization. No ROM. AV mixing is shift-and-add
over the value chunks with a free skip on clamped-to-zero weights. QK scores
reuse the existing kernel verbatim (both operands coded). The K cache holds
skeleton triples; V is cached as quarter-unit integers.

## Building

Native x86:            `gcc -O3 -march=native -funroll-loops -o bench2 feldspar.c feldspar_algos.c feldspar_attn.c bench2.c`
arm64 (cross):         `aarch64-linux-gnu-gcc -O3 -static ...`
POWER (cross):         `powerpc64le-linux-gnu-gcc -O3 -static ...`
s390x (cross):         `s390x-linux-gnu-gcc -O3 -march=z13 -static ...`  (z13+ for the vector facility)

Run `./bench2 verify` (full cross-verification, all algorithms + attention)
or `./bench2 bench [0|1|2]`.

## Measured (native x86, Xeon 2.1 GHz, single thread; qemu runs are
correctness-only)

GEMV path, pythia-70m shapes, skeleton operating point:
bitsliced 4.52 ms/token (4.18 GMAC/s), vperm 18.2, collapse 62.2.
Apple M3 (native arm64, single thread, 2026-07-23): bitsliced 8.68
GMAC/s, bitsliced-w 12.19, vperm 3.59, collapse 1.09.
Attention path (16 heads x 6 layers, ctx 96): 0.19 ms/token — ~4% of the
linear path. Correctness: VERIFY PASS on x86-64, arm64, ppc64le, s390x
(big-endian; the byte-to-bit gather in the vperm lane packer is
endian-guarded, which the s390x run caught).
