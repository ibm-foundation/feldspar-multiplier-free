# feldspar-v1 — decode on the exact Boolean execution model

The first candidate running the actual feldspar algebra (kernels/feldspar):
every linear layer is a coded GEMV — label multiply via the staged plane
circuit (or vperm/collapse, FS_ALGO), exponent-bucket popcount
accumulation, residual tail — with Hurwitz write-side factorization
re-coding activations between layers, a KV cache of skeleton triples,
and B10/B11 attention: scalar QK on the format, ROM-free dyadic softmax
(exp2 of a scaled integer score IS a shift), shift-add AV mixing with
zero-weight skip.

    make ENGINE=feldspar FELDSPAR_CANDIDATE=feldspar-v1 && ./feldspar-chat
    ./fc_bench --runs 3               # measured end-to-end decode

`fs_selftest()` (circuit vs tables, 2304/2304 + golden vectors from the
Python reference) runs at load and refuses a broken build.

Shapes are the bench2/B3 harness shapes (pythia-70m: D 512, FFN 2048,
6 layers, 16 heads x dh 32) plus a 32768-row coded lm_head. Exponent
ledger: per-tensor ebase carried through writeside; cross-token drift in
the KV cache is reconciled by dyadic shifts clamped to the same W=8
window the design already imposes (counted as window events).

**Default operating point: lossless.** Activations are represented, not
quantized — writeside carries the exact odd-norm residual through every
layer, and QK runs the two-path inner product with exact residual
pairing (verified: at rho=1 it reproduces fs_attend's token stream
bit-identically). The only truncation is dyadic renormalization when a
tensor's coordinate width would overflow int64 (FV_YCAP), acting on fine
residual bits only; saturations, window clamps, and companding events
are counted and reported at close. `FS_SKELETON=1` selects the
rho-dropped skeleton point for the speed/rate comparison.

Weight storage: 6-bit labels per 4-weight chunk = **1.5 bpw** stored
(entropy is log2(48)/4 = 1.40 bpw; the per-row dyadic scale adds <0.01).
The C harness keeps an additional byte-label copy resident (2.0 bpw)
for the residual tail and vperm paths — format traffic is the 1.5.
Activation format: skeleton is ~2.4 bits/activation (label + exponent
over 4 coords); lossless adds the carried residual width on occupied
lanes, which is the rate dial.

Floats exist only in the softmax-sampling head, outside the exact path.
Weights are fs_mat_init seeded-random labels: the algebra is real and
self-verifying; no trained checkpoint has been mapped onto the format
yet, so the output stream is measurement, not language.

GEMV rows and attention heads fan out across a spin pool
(FC_THREADS, default 4); partitions write disjoint outputs, so
threading leaves every stream bit-identical (verified 1T vs 4T).
FS_ALGO defaults to the wide-vector kernel (3).

Measured on Apple M3, 128-token generations (2026-07-23, after the
wide-circuit / branchless-residual-tail / threading work):
lossless 222 tok/s at 4 threads, 77 at 1 (was 3.6 serial-scalar —
~100% residual occupancy is the unstructured worst case and is now
branchless NEON instead of branchy scalar);
skeleton 653 tok/s at 4 threads, 352 at 1 (was 276).
Trained, residual-regularized activations concentrate onto the
skeleton, which moves occupancy — and with it the operating point —
between these endpoints.
