# neon-bitsliced — structural NEON MAC engine

Bit-sliced ternary × u8 GEMV in NEON intrinsics: the Boolean reduction
core (AND sign stage → 3:2 carry-save compression → CNT popcounts) that
the feldspar kernels build on. The sign stage here is a plain AND; the
feldspar plane circuits replace that stage when the verified algebra
lands, inheriting the CSA/CNT reduction and the dispatch scaffolding
unchanged.

## Algebra

Weights `w ∈ {-1,0,+1}` are stored as two K-bit planes per row (`plus`,
`minus`); activations `x ∈ u8` are bit-sliced into 8 K-bit planes.
Exactly, in int32:

    y[r] = Σ_b 2^b · ( pc(plus_r & x_b) − pc(minus_r & x_b) )  =  Σ_k w[r][k]·x[k]

At 2 bits/weight this is the storage format the sub-2-bit story
compresses from, and popcount-of-AND is the whole MAC.

## Variants (exact-equivalent, selected via `fk_variants[]`)

| name       | reduction                                                        |
|------------|------------------------------------------------------------------|
| `ref`      | portable u64 + `__builtin_popcountll` — anchor, any host         |
| `direct`   | AND → CNT → UADALP per 128-bit chunk (one CNT per product)       |
| `csa`      | Harley-Seal 3:2 carry-save, one CNT per 4 products (eor+eor+bsl) |
| `csa_eor3` | same tree, 3-op full adder `eor3 + eor + bit` (FEAT_SHA3)        |

`csa_eor3` lives in its own translation unit compiled
`-march=armv8.2-a+sha3`; `fk_neon.c` is pinned to `-march=armv8.2-a` so
the compiler cannot fuse `eor+eor` into `eor3` in the generic variant.
Runtime dispatch (`fk_has_sha3`: `getauxval` on Linux, `sysctl` on
macOS) keeps SHA3 instructions off pre-SHA3 parts; `QK_NO_SHA3=1`
forces the generic arm for testing.

## Build, verify, measure

    make test        # 36 randomized cases + adversarial rows/activations,
                     # exact int32 match vs a naive raw-array ground truth
    make bench       # single-core GMAC/s per variant, plus:
                     #   EOR3 factor   = csa_eor3 / csa
                     #   CSA-vs-direct = csa / direct  (does carry-save still
                     #                   win where CNT is full-rate?)
    ./run_qemu.sh    # cross-compile + qemu-aarch64, -cpu max (SHA3) and
                     # -cpu cortex-a57 (pre-SHA3): both dispatch arms with
                     # no arm hardware in the loop

`fk_bench` counts one MAC per weight×activation pair (zeros included —
they are part of the format) and keeps activation slicing outside the
timed region, since it amortizes across the M rows of a real GEMV.

## Files

    fk_gemv.h         interface: pack / slice / variants / dispatch
    fk_pack.c         bitplane packing + activation slicing (scalar, cold)
    fk_ref.c          portable u64 anchor
    fk_neon.c         direct + csa (generic NEON, no-SHA3 arch-pinned)
    fk_neon_sha3.c    csa_eor3 (own TU, -march=+sha3, dispatch-gated)
    fk_dispatch.c     FEAT_SHA3 detection + variant table
    fk_test.c         exactness suite        fk_bench.c   GMAC/s + ratios
    run_qemu.sh       both CPU models under qemu-user
