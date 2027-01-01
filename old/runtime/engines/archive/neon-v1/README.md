# neon-v1 — full transformer decode over the bit-sliced kernel

The first real feldspar candidate: a complete decode path — RMSNorm, RoPE,
multi-head attention with fp32 KV cache (matches the declaration; the
former fp16 cache was an ad-hoc third numeric, removed), SwiGLU FFN,
ternary lm_head,
temperature sampling — where every matmul is a bit-sliced ternary GEMV
through kernels/neon-bitsliced (csa_eor3 by runtime dispatch, csa on
pre-SHA3 parts). Rows fan out across a spin pool (FC_THREADS, default 4);
attention heads split across the same pool.

Sized to the 3B-MoE active path: d 1536, 22 layers, 12 heads x 128,
ffn 4096, vocab 32768 = 673M ternary MACs/token. Weight storage: two
bitplanes = **2.0 bpw** (+32-bit row sum and fp32 scale per row,
~0.02 bpw at these widths); ternary entropy at P(+-1)=1/4 is 1.5 bpw,
so 2.0 is the uncoded plane format.

    make ENGINE=feldspar FELDSPAR_CANDIDATE=neon-v1 && ./feldspar-chat
    ./fc_bench --runs 3            # measured end-to-end decode tok/s

**What is real:** all compute, the memory traffic, quantization
(u8 absmax, zero-point 128 corrected by precomputed row sums),
cancellation, and streaming. **What is not:** the weights. No trained
.fs exists yet, so `fs_hook_load` synthesizes seeded-random ternary
(P(+-1)=1/4) and the sampled syllable stream is gibberish by
construction. The measured tok/s is the honest end-to-end cost of this
architecture on this kernel; the .fs loader drops into `fs_hook_load`
without touching anything else.

Measured on Apple M3 (2026-07, 128-token generations): 83 tok/s at 4
threads, 31 tok/s single-thread — ~80% of the MAC-only ceiling, the
rest being attention, quantize/slice, and softmax, which are included
here and excluded from fk_bench projections.
