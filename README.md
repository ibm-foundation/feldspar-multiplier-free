<p align="center">
  <img src="paper/figures/twindragon_glyph.png" alt="Twindragon emblem" width="180" />
</p>

<h1 align="center">Twindragon</h1>

<p align="center">
  <strong>A radix <code>−(1 + i)</code> Hurwitz quaternion number system for bit-exact, multiplier-free LLMs from 1.5 to 5.25 bits per weight.</strong>
</p>

<p align="center">
  <a href="paper/part1.pdf">Part 1: H-Twist &amp; Runtime</a> ·
  <a href="paper/part2.pdf">Part 2: Regular 4-Polytopes (&lt;2 bpw)</a> ·
  <a href="paper/part3.pdf">Part 3: Zero-Float Transformers</a> ·
  <a href="paper/part4.pdf">Part 4: Multiplier-Free RTL</a> ·
  <a href="SPEC.md">SPEC</a> ·
  <a href="docs/DATA_GUIDE.md">Data Guide</a>
</p>

---

## Headline Results

- **A 235B frontier model on a single 80 GiB H100 — and on a Mac Studio.** Refined `Qwen3-235B-A22B` checkpoints (`48.5–62.0 GB` at `1.79–2.27` whole-file bpw) run on **one 80 GiB H100 at `105 tok/s`** where every tested `vLLM` quantization (`BF16`, `FP8`, `MXFP4`) OOMs; stream live on a **128 GiB Apple M4 Max at `32.6 tok/s`** (`+44%` over `llama.cpp Q3_K_M`, where `Q4_K_M` OOMs); and run on a **16-core ARM Graviton4 server CPU with zero GPUs** (`4.74×` faster prefill, `+22%` faster decode than `Q3_K_M`).
- **Dominates sub-2.3-bit quantization on real code and math.** On `Qwen3-235B-A22B`, **Twindragon-24 (`1.79 bpw`, `48.5 GB`)** beats `llama.cpp IQ1_M` by **+28.6 pts on MBPP+** (`74.9%` vs `46.3%`), **+6.2 pts on MATH-500** (`86.6%` vs `80.4%`), **`100%` RULER**, and **`4.5×` faster H200 prefill** (`4,007` vs `882 tok/s`). **Twindragon-600 (`2.27 bpw`, `62.0 GB`)** beats `IQ2_XS` by **+18.5 pts on MBPP+** (`77.5%` vs `59.0%`) and **`2.5×` faster H200 prefill** (`4,208` vs `1,662 tok/s`).
- **Faster than `llama.cpp`, `vLLM`, and `mlx-lm` in single-stream decode across silicon.** Beats `llama.cpp` and `vLLM` in single-stream `Qwen3-30B-A3B` decode across **all five NVIDIA GPU tiers (`L4`–`H200`)**; beats `Q4_K_M` by **`2.03×`** on 96-core AMD Zen 5; beats both `llama.cpp Q4_K_M` and Apple `mlx-lm 4bit` on identical WikiText-2 natural text on M4 Max (`1,706` pp / `111.3` tg vs `1,566` / `94.4` and `1,633` / `95.1`); and drives **dense `Llama-3.3-70B-Instruct`** live on M4 Max at **`13.6 tok/s` single-stream (`+20%` vs `Q4_K_M`, `+14%` vs `mlx-lm 4bit`) and `63.3 tok/s` batched (`b=32`)**.
- **Full-test-set statistical proof.** On `Qwen3-30B-A3B` full ~298k-token WikiText-2, `Td-h3` (`12.8 GiB`) beats both `llama.cpp Q4_K_M` (`17.3 GiB`, `7.8196` vs `7.8389`) and `mlx-lm 4bit` (`8.5580` vs `8.8861`). On the **entire `GSM8K` test set (`n = 1,319`)**, `Td-h2` (`2.48 bpw`, `90.67%`) is statistically indistinguishable from `Td-h3` (`3.45 bpw`, `90.98%`, exact McNemar `p = 0.760`), while `Td-24` (`1.75 bpw`) holds `82.64%`.
- **Bit-exact `int64` inner products — zero DSPs in real FPGA silicon.** Every Twindragon codeword decodes to an exact integer 4-vector `w ∈ [-62, +62]⁴`, making inner products associative and **bit-identical across AVX2, AVX-512, Arm NEON, CUDA, Metal, and SystemVerilog RTL**. Place-and-route on AMD `XCVU47P` (`Vivado 2025.2`, live AWS F2 AFI `agfi-08859392178899d76`) closes at **`272.6 MHz`** with **`0 / 9,024 DSP48E2`** (`2.1×` fewer `CARRY8` chains than LUT-MAC) and **`0` bit errors** in Verilator co-simulation against Rust.
- **Zero external Cargo dependencies.** The entire Rust engine — core algebra, AVX2/AVX-512/NEON/AMX kernels, CUDA & Metal GPU runtimes, streaming HuggingFace-to-GGUF/TDGN quantizer, OpenAI-compatible HTTP server, split-plane NVMe & nested `H4 ⊃ H2` streaming, and from-scratch training engine — compiles with **zero third-party Rust crates**.

*(Scope notes: on `H100`/`H200`, `vLLM` still leads on long 2,048-token prefill and batch-32 serving; in 4D, Twindragon trails 8D/trellis codes like `E8P`/`QTIP` by `0.5–1.6 dB` on i.i.d. Gaussian SQNR in exchange for exact integer arithmetic and zero-multiply evaluation; and below `3.5 bpw`, quality relies on our offline KL distillation stage.)*

---

## What Is This All About?

Low-bit LLM quantization usually forces an ugly trade-off:
- **Scalar / micro-scaled grids** (`Q4_K_M`, `MXFP4`, `AWQ`, `GPTQ`) run fast on MAC pipelines, but waste capacity on hypercube corners and collapse below 3 bits per weight.
- **High-dimensional lattice / trellis codes** (`QuIP#`, `QTIP`, `AQLM`) get close to the rate–distortion bound, but decode to floating-point weights, forfeit associative determinism, and require expensive tables or trellis sweeps.

**Twindragon replaces unstructured codebooks with a 4-dimensional positional number system over the Hurwitz quaternion integers $\mathcal{H} = \mathbb{Z}^4 \cup (\mathbb{Z} + \tfrac{1}{2})^4$:**

1. **H-Twist (`Td-h2`–`Td-h5`, `2.25–5.25` base bpw — Part 1):** Every 4-weight chunk is encoded in base-2 nibble planes with one $\beta$-twist bit ($t \in \{0,1\}$, $\beta = -(1+i)$, $|\beta|^2 = 2$):
   $$w(t, h_0, \dots, h_{K-1}) = \beta^t \sum_{k=0}^{K-1} 2^k h_k \in \mathbb{Z}^4, \qquad h_k \in \{(\pm 1, \pm 1, \pm 1, \pm 1)\}.$$
   This is a **zero-collision bijection** onto $2^{4K+1}$ integer 4-vectors split across two $45^\circ$-rotated, $\sqrt{2}$-scaled grids — beating a matched-rate $D_4^*$ box code by $+0.12$ to $+0.94\text{ dB}$ on Gaussians. By the multiplier-free adjoint identity $\langle \beta u, x \rangle = \langle u, \bar{\beta} x \rangle$, both grids fold into **one 16-entry select-add lookup table ($T_{16}$)** built in 16 additions and zero multiplies.
2. **Regular 4-Polytopes (`Td-24` & `Td-600`, `1.50–2.00` base bpw — Part 2):** Below 2.25 bpw, the exact same 256-weight super-block container and exact `int64` arithmetic extend to the exceptional finite subgroups of $\mathrm{SU}(2) \cong S^3$:
   - **`Twindragon-24` (`1.50` base bpw, `64` vectors in $[-2,+2]^4$):** Dual 24-cells ($2T \cup \beta \cdot 2T = 2O$) plus an inner half-octave shell, evaluated via a 24-entry zero-multiply table ($T_{24}$).
   - **`Twindragon-600` (`2.00` base bpw, `1 B / 4 weights`):** Two Fibonacci $(8,5,3,0)$ 600-cell ($2I$) shells plus an inner tesseract (`10.03 dB` Gaussian SQNR, 1 KB `int8x4` LUT with zero bit-unpacking shifts).
3. **One Bit-Exact Arithmetic, Every Backend (Parts 1–4):** On CPUs and GPUs (where MACs are sunk silicon), the exact `int8` weight vectors unpack directly into `NEON sdot`/`i8mm`, `AVX2`/`AVX-512 VNNI+VBMI`, Apple `AMX`, CUDA `__dp4a` / zero-weight-SMEM `m16n8k32` INT8 Tensor Cores, and Metal `simdgroup_matrix`. On custom/FPGA silicon (Part 4), the same representation runs natively through a unified zero-DSP $T_{16}+T_{24}$ select-add datapath — and because $\frac{1}{2}U_{\text{half}}$ is closed under quaternion conjugation, supports zero-repack transposed backward passes.
4. **Zero-Runtime-Overhead Refinement:** Round-to-nearest + online block-64 Randomized Hadamard Transform (RHT) already beats `OCP MXFP4` zero-calibration at `3.76 bpw`; below `3.5 bpw`, closed-form Cauchy–Schwarz gauge rescaling, Hessian-weighted LDLQ, blockwise 4D coordinate descent, and end-to-end KL distillation push quality right up to the frontier with **zero extra runtime cost**.

---

## Where Does the Name "Twindragon" Come From?

In 1965, Walter Penney introduced positional binary arithmetic for the complex plane in prime radix $-1 + i$. Chandler Davis and Donald Knuth (*The Art of Computer Programming*, Vol. 2) showed that the set of fractional numbers representable in base $-1 + i$,

$$\mathcal{T} = \left\{\sum_{k \ge 1} d_k (-1 + i)^{-k} \;:\; d_k \in \{0, 1\}\right\} \subset \mathbb{C},$$

forms the **Davis–Knuth twindragon** — a self-similar fractal made of two interlocking Heighway dragon curves joined head-to-tail that tiles the complex plane without gaps or overlaps.

Twindragon's prime radix $\beta = -(1 + i) = -1 - i$ is its complex conjugate ($\bar{\beta} = -1 + i$, $|\beta|^2 = 2$, $2 = \beta^2(-i)$). Lifting radix-$\beta$ positional coding from $\mathbb{C}$ into the 4D Hurwitz quaternions $\mathcal{H}$ gives H-Twist its two interleaved, $45^\circ$-rotated grids — represented visually by the two interlocking faceted dragons in the emblem above.

---

## Selected Benchmarks

All numbers below are measured end-to-end through real compiled engines (zero fake-quantization) and backed by canonical JSON logs indexed in [`docs/DATA_GUIDE.md`](docs/DATA_GUIDE.md).

### Frontier 235B & 30B MoE — Quality + Speed

| Model & Hardware | Format / Engine | bpw (Size) | Coding / Math | Prefill | Decode |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-235B-A22B`** · 1× H100 80G | **Twindragon `Td-24`** | `1.79` (`48.5 GB`) | `74.9%` MBPP+ · `86.6%` MATH-500 · `100%` RULER | — | **`105 tok/s`** *(vLLM OOM)* |
| **`Qwen3-235B-A22B`** · 1× H200 141G | **Twindragon `Td-24`** vs `IQ1_M` | `1.79` vs `1.81` | **+28.6 pts** MBPP+ · **+6.2 pts** MATH-500 | **`4,007`** vs `882` (**4.5×**) | `98.8` vs `99.6` |
| **`Qwen3-235B-A22B`** · 1× H200 141G | **Twindragon `Td-600`** vs `IQ2_XS` | `2.27` vs `2.23` | **+18.5 pts** MBPP+ (`77.5%` vs `59.0%`) | **`4,208`** vs `1,662` (**2.5×**) | **`97.7`** vs `92.4` |
| **`Qwen3-235B-A22B`** · M4 Max 128G | **Twindragon `Td-h2`** vs `Q3_K_M` | `2.54` (`68.8 GiB`) | — *(Q4_K_M OOMs)* | `207.5` (`pp8192` I8 KV) | **`32.6`** vs `22.6` (**+44%**) |
| **`Qwen3-235B-A22B`** · Graviton4 16c | **Twindragon `Td-h3`** vs `Q3_K_M` | `3.48` (`95.3 GiB`) | — *(0 GPUs, 128 GiB RAM)* | **`32.2`** vs `6.8` (**4.74×**) | **`9.0`** vs `7.4` (**+22%**) |
| **`Qwen3-30B-A3B`** · M4 Max 128G | **Twindragon `Td-h2`** vs `Q4_K_M` / `MLX` | `2.54` (`9.43 GiB`) | `90.67%` GSM8K (`n=1,319`) · `8.14` WT2 | **`1,706`** vs `1,566` / `1,633` | **`111.3`** vs `94.4` / `95.1` |
| **`Llama-3.3-70B-Inst`** · M4 Max 128G | **Twindragon `Td-h2`** vs `Q4_K_M` / `MLX` | `2.55` (`23.0 GiB`) | `6.35` WT2 (`Td-h3`: `4.80` vs MLX `4.64`) | `91.8` (`pp512`) | **`13.6`** (`b=1`) · **`63.3`** (`b=32`) |

### Synthesizable Hardware (`Part 4` — AMD `XCVU47P` / AWS F2)

| Design (`XCVU47P`, 128-lane iso-throughput) | `DSP48E2` | `CARRY8` | Post-Route `Fmax` | Co-Sim Bit Errors | Artifact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`cl_twindragon` v3** (`H-Twist + Td-24`, `A8`) | **`0 / 9,024`** | **`2.1×` fewer** vs LUT-MAC | **`272.6 MHz`** | **`0`** (Verilator vs Rust) | AWS F2 AFI `agfi-08859392178899d76` |
| Iso-throughput INT4×INT8 DSP-MAC baseline | `512` | — | `250 MHz` | — | `fpga/rtl/mac_baseline/` |

---

## The Four-Part Paper Series (`paper/` & `scholium/`)

- **Part 1** ([`paper/part1.pdf`](paper/part1.pdf) · [`paper/part1.tex`](paper/part1.tex) · [`scholium/part1.dj`](scholium/part1.dj)): *Twindragon, part 1: A radix $-(1+i)$ Hurwitz number system for LLMs* — H-Twist ($2.25$–$5.25$ base bpw), refinement pipeline, and cross-hardware CPU/GPU/Apple Silicon runtimes.
- **Part 2** ([`paper/part2.pdf`](paper/part2.pdf) · [`paper/part2.tex`](paper/part2.tex) · [`scholium/part2.dj`](scholium/part2.dj)): *Twindragon, part 2: Regular 4-polytopes for 1.5- and 2-bit LLMs* — `Twindragon-24` ($2T/2O$) and `Twindragon-600` ($2I$) extending the exact same container below 2 bpw.
- **Part 3** ([`paper/part3.pdf`](paper/part3.pdf) · [`paper/part3.tex`](paper/part3.tex) · [`scholium/part3.dj`](scholium/part3.dj)): *Twindragon, part 3: End-to-end zero-float radix $-(1+i)$ transformers* — activations, attention and non-linearities without floating point, and the $E_8$-glued `Oct1.5` codes (`Td-C2g-O15`, `Td-C3g-O15`).
- **Part 4** ([`paper/part4.pdf`](paper/part4.pdf) · [`paper/part4.tex`](paper/part4.tex) · [`scholium/part4.dj`](scholium/part4.dj)): *Twindragon, part 4: Multiplier-free, floating-point-free RTL for LLM inference* — SystemVerilog datapaths, Verilator co-simulation, Vivado 2025.2 place-and-route, and AWS F2 AFI.
- **Talk, Poster & Website**: Prebuilt Scholium PDFs in [`scholium/_pdfs/`](scholium/_pdfs/) (papers, profile guide, 18-slide talk, 48×36" poster) and the [project website](https://davidcox.github.io/twindragon-engine/), published from [`docs/`](docs/).

---

## Quickstart

Requires only a standard Rust toolchain (`cargo` / `rustc`, **zero external crates**). Apple Silicon Metal builds automatically on macOS; NVIDIA CUDA builds automatically on Linux when `nvcc` is present.

```bash
# 1. Run the bit-exact workspace test suite (CPU, plus Metal/CUDA when present)
cargo test --release --workspace
#    Two tests compare this engine with twindragon.cpp and are skipped until that is built:
#    (cd twindragon.cpp && cmake -B build && cmake --build build -j --target test-twindragon-stage2)

# 2. Stream-pull & quantize a HuggingFace model directly into Twindragon-GGUF (.gguf) or native .tdgn
#    (shard-by-shard HTTP streaming — zero full-BF16 disk blowup!)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p twindragon-runtime -- \
    pull Qwen/Qwen3-30B-A3B --out qwen3-30b-moe-h34.gguf --profile moe-h34

# 3. Generate text or launch an interactive chat session (add --gpu for Metal/CUDA)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p twindragon-runtime -- \
    chat qwen3-30b-moe-h34.gguf --gpu --kv i8

# 4. Serve an OpenAI-compatible HTTP API (/v1/chat/completions, tool calling, streaming SSE)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p twindragon-runtime -- \
    serve qwen3-30b-moe-h34.gguf --gpu --host 127.0.0.1 --port 8080

# 5. Benchmark GPU single-stream, batched serving, and KV compression
RUSTFLAGS="-C target-cpu=native" cargo run --release -p twindragon-runtime -- \
    bench-gpu qwen3-30b-moe-h34.gguf --pp-lens 128,512,2048 --batches 8,16,32 --kv i8

# 6. Run synthetic SIMD + rate-distortion showdown (NEON / AVX2 / AVX-512 vs Q4_K_M)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p twindragon-cli -- all

# 7. Run from-scratch CPU pretraining benchmarks (Isoclinic H-Twist, P^1(F_p) sparse, Muon/Lion/AdamW)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p twindragon-train -- --algo-steps 500 --lm-steps 300
```

> **Checkpoint compatibility:** `twindragon-runtime` defaults to Twindragon-GGUF (`.gguf`, wire-compatible with `GGML_TYPE_TD_*`) and native `.tdgn` (`TDGN0004`), while transparently auto-detecting and reading legacy `.fspr` (`FSPR0001`–`FSPR0004`) checkpoints.

---

## Repository Layout

| Path | Contents |
| :--- | :--- |
| [`SPEC.md`](SPEC.md) | Mathematical and binary storage specification (H-Twist, Twindragon-24, Twindragon-600, `.tdgn`, `GGML_TYPE_TD_*`). |
| [`crates/twindragon-core`](crates/twindragon-core) | Exact Hurwitz arithmetic, $T_{16}$/$T_{24}$ tables, H-Twist & 4-polytope codebooks, FWHT/RHT, $4\times 4$ isoclinic transpose tiles, and reference evaluators. |
| [`crates/twindragon-kernels`](crates/twindragon-kernels) | Bit-exact `AVX2`, `AVX-512 VNNI+VBMI`, `Arm NEON` (`sdot`/`i8mm`/`vqtbl4q`), Apple `AMX`, nested `H4 ⊃ H2` SoA kernels, and authentic `Q4_K`/`Q6_K`/`Q8_K` baselines. |
| [`crates/twindragon-ptq`](crates/twindragon-ptq) | Block-4 Hessian LDLQ, Cauchy–Schwarz gauge rescaling, RHT incoherence, and 4D coordinate descent. |
| [`crates/twindragon-runtime`](crates/twindragon-runtime) | Full zero-dependency Transformer engine (`pull`, `quantize`, `run`, `chat`, `serve`, `bench`, `bench-gpu`, `eval-worker`), Metal & CUDA GPU backends, GGUF/TDGN streaming, nested CPU & split-plane NVMe. |
| [`crates/twindragon-train`](crates/twindragon-train) | Pure-Rust from-scratch Transformer training engine with zero-repack $4\times 4$ isoclinic `H-Twist` backward passes and `Muon`/`Lion`/`AdamW`. |
| [`crates/twindragon-cli`](crates/twindragon-cli), [`crates/twindragon-eval`](crates/twindragon-eval) | Microbenchmark showdown CLI and standalone safetensors/BPE evaluator. |
| [`cuda/`](cuda/), [`metal/`](metal/) | Native CUDA (`__dp4a`, zero-W-SMEM `m16n8k32` INT8 Tensor Cores, CUDA Graphs) and Apple Metal (`simdgroup_matrix`, FlashAttention-2, RHT-I8/Q4 KV) GPU runtimes. |
| [`fpga/`](fpga/) | Synthesizable SystemVerilog RTL (`cl_twindragon`, unified $T_{16}+T_{24}$ PE, 7-cycle `twindragon_rht64`), Verilator testbenches, Yosys/Vivado scripts, and AWS F2 post-route reports. |
| [`python/`](python/), [`scripts/`](scripts/) | GPU PTQ / E2E-KL refinement scripts, `.tdgn` exporter (`export_tdgn.py`), real-engine evaluation driver (`twindragon_eval_driver.py`), and Modal/AWS sweep harnesses. |
| [`twindragon.cpp/`](twindragon.cpp/) | Fork of `llama.cpp` with the Twindragon weight types. It reads and writes the same GGUF files as the Rust engine. |
| [`old/`](old/) | Code, specifications and design notes from before the project was renamed from Feldspar. Kept for reference. |
| [`paper/`](paper/), [`scholium/`](scholium/) | Four-part arXiv LaTeX manuscripts, figure generators, and native Scholium Djot sources/PDFs. |
| [`docs/DATA_GUIDE.md`](docs/DATA_GUIDE.md), [`hardware-sweep/`](hardware-sweep/) | Complete guide to every verified JSON benchmark and accuracy evaluation committed to `main`. |

## Authors

David Cox and Daniel Weidele.

## License

Copyright IBM Corp. 2026. Apache-2.0 — see [`LICENSE`](LICENSE). The `twindragon.cpp/` directory is a fork of `llama.cpp` and keeps its MIT license — see [`twindragon.cpp/LICENSE`](twindragon.cpp/LICENSE).
