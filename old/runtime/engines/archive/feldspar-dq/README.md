# feldspar-dq — dequant control for the feldspar format

The same seeded weight labels feldspar-v1 runs (identical fs_mat_init seed
and call order — bit-identical tensors), consumed the conventional way:
decode on the fly, MAC numerically. Format-as-codec, against
feldspar-v1's format-as-execution-model, on identical weights.

Kernel: 6-bit labels -> four TBL4 permutes against the 64x4 FS_ELT
coordinate tables -> vst4 interleave to chunk-major int8 weights in
{0,±1,±2} -> SDOT (signed x signed, so activations are plain absmax
int8 with no zero point) -> one dyadic row scale 2^(kw-1). Decode+MAC
is verified against a scalar FS_ELT reference at every load.

Harness mirrors the feldspar block structurally (no norm layers, no RoPE,
sequential q/k/v -> attention -> wo -> up -> down; per-tensor rms
rescale standing in for the exponent window; fp32 softmax over 48
heads x 32 at the 3b shapes; fp16 KV) but is numeric: fp32 activations
quantized per linear layer. Surrendered vs feldspar-v1: activation
representation (back to quantize-per-layer), the residual/rate dial,
multiplier-free execution. Kept: the 1.5 bpw weight format.

Two loaders (FS_DQ_PACKED, default 1):
- **packed** — labels stored 6-bit packed, 4 per 3 bytes: resident
  weights are truly **1.5 bpw** (byte labels and unused bitplanes are
  freed after packing). A base64-style TBL+shift unpack (12 bytes ->
  16 labels) runs in front of the TBL4 decode; pack round-trip and
  packed GEMV are self-checked at load.
- **bytes** (FS_DQ_PACKED=0) — resident byte labels, 2.0 bpw, no
  unpack stage.

    make ENGINE=feldspar FELDSPAR_CANDIDATE=feldspar-dq [FS_SHAPE=3b]

Measured on Apple M3, 128-token generations (2026-07-23), 3B-class
(535M active), 4 threads: bytes 162 tok/s (~87 GMAC/s effective),
packed 130 (~70 GMAC/s; the unpack costs ~20% here because these runs
are compute-bound — the 25% traffic saving pays only in bandwidth-
bound regimes). 70m shapes: 1759 tok/s (bytes). Same weights, same
machine: feldspar-v1 skeleton 65.2, lossless 15.8. The 2-2.5x over the
Boolean skeleton is the price of index-space execution on a core with
fat int8 multipliers — the Boolean path's case lives on multiplier-
less substrates, activation exactness, and the rate dial, none of
which this control has.

NOTE (2026-07-25): this candidate remains the NON-conformant fp-transformer
dequant control (fp attention/rescales; bit_exact=partial). The CONFORMANT
dequant strategy now lives in feldspar-v1 as `FS_ALGO=4` (sdot): same coded
datapath, ledger, writeside, and attention; TBL+SDOT integer-multiply GEMV;
stream-verified bit-identical vs the bitops kernels at the same renorm cap
(FS_YCAP<=6). It declares strategy=dequant-x1, bit_exact=yes,
multiplier_free=no — the spec sec 10/11 point that dequant is a valid
variant iff bit-exact, realized in code.
