# feldspar-chat

An ncurses chat TUI plus benchmark/profiling harness for comparing
inference engines on the same hardware, built around a small C engine
interface (`src/fc_engine.h`). The intended endpoint is head-to-head
measurement of feldspar kernel candidates (sub-2-bit lattice-quantized
decode) against llama.cpp baselines — CPU (NEON) vs GPU (Metal) — with
live utilization, decode tok/s, and energy per token.

```
src/                  TUI (fc_main.c), telemetry, engine interface
engines/stub/         canned-token engine; zero deps; develops the UI
engines/llamacpp/     real inference over llama.cpp (CPU + Metal/CUDA)
engines/<name>/       feldspar candidates (a dir with fs_hook_load is a
                      candidate; select via FELDSPAR_CANDIDATE=<name>);
                      engines/feldspar/candidates/ holds the interface
                      README only. Current-line candidates:
                      codec-vehicle (GEMV vehicle, no LM graph),
                      llama, mup.
codec/                the shared .fs3 codec: stream reader, positional
                      ladder datapath, generated goldens, typed
                      attention vocabulary. `make -C codec test`
harness/              fc_bench (headless) + run_matrix.sh
profiling/            perf (Linux) / powermetrics (macOS) wrappers
kernels/gemv/         multi-ISA coded-GEMV layer; datapath is a runtime
                      flag (FC_KERNEL). `make -C kernels/gemv test`
kernels/              NEON kernel candidates with tests + microbench
tests/                pty-driven TUI test (pyte)
docs/                 versioned design documents
results/              benchmark CSVs (gitignored)
```

## Merged into feldspar-multiplier-free (2026-07-23)

This project was subtree-merged under `deploy/` of the feldspar research repo.
The shared exact-Boolean C core (`feldspar.c`, `feldspar.h`, `feldspar_gen.h`) is
**deduped**: it is no longer vendored here but sourced from the canonical
`code/core/` module (the build points at it via `QZCORE_CANON`,
default `../code/core` — the Makefile resolves it relative to
`runtime/`). Only the chat-specific extensions
(`feldspar_algos.c`, `feldspar_attn.c`, `feldspar_gen2.h`) remain under
`kernels/feldspar/`. To build this subtree standalone (outside the research
tree), set `QZCORE_CANON=<path-to-a-copy>`. The overflow guard this fork
added to `feldspar.c` was folded upstream into the canonical copy.

## Quick start

```sh
make && ./feldspar-chat            # stub engine, no dependencies
make test                        # selftest + pty-driven TUI test
```

## Real inference

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cd ../feldspar-chat
make ENGINE=llamacpp LLAMA=../llama.cpp
./feldspar-chat dense-model
```

On Apple silicon the default llama.cpp build includes Metal: `^B` in the
TUI toggles real CPU(NEON) <-> GPU(Metal) execution (model reload), and
the title bar reports decode-only tok/s.

## Feldspar candidates

A candidate is a folder under `engines/<name>/`
providing three hooks (see the README there). Build and run any
candidate through the identical UI and harness:

```sh
make ENGINE=feldspar FELDSPAR_CANDIDATE=example && ./feldspar-chat   # pipeline check
make ENGINE=feldspar FELDSPAR_CANDIDATE=neon-v1 && ./feldspar-chat   # full decode path
```

`neon-v1` is a complete transformer decode (attention + fp16 KV, RoPE,
SwiGLU, sampling) with every matmul running through the bit-sliced
ternary kernel — 673M active MACs/token, seeded-random weights until a
trained .fs lands (real compute, gibberish text).

## Benchmarking

```sh
make ENGINE=llamacpp LLAMA=../llama.cpp fc_bench
./fc_bench model.gguf --backend neon --runs 3 --csv results/neon.csv
./harness/run_matrix.sh model.gguf ../llama.cpp   # full engine x backend matrix
```

`fc_bench` reports prefill ms, decode tok/s, inter-token p50/p95, and —
on Linux where powercap is readable — measured mJ/token via RAPL.

## Profiling

```sh
./profiling/profile.sh stat   ./fc_bench model.gguf     # counters / IPC
./profiling/profile.sh record ./fc_bench model.gguf     # hotspots
./profiling/profile.sh power  ./fc_bench model.gguf     # measured energy
```

On macOS, `power` samples package power with `powermetrics` (sudo) for
measured mJ/token; `record` points at `xctrace` for Instruments traces.

## Kernels

`kernels/neon-bitsliced/` is the structural NEON MAC engine: bit-sliced
ternary GEMV with 3:2 carry-save full adders (EOR3+BSL on FEAT_SHA3
parts, runtime-dispatched) terminating in CNT popcounts, exact-integer
verified against a naive ground truth (36 randomized cases, run under
qemu for both SHA3 and pre-SHA3 CPU models in CI-less environments).
`fk_bench` measures single-core GMAC/s per variant and two ratios the
roofline ledger cares about: the EOR3 factor and CSA-vs-direct on
full-rate-CNT parts. See kernels/neon-bitsliced/README.md.

## Keys

Enter submit · ^B backend toggle · ^C cancel (twice: exit) · ^L clear ·
^X exit · PgUp/PgDn scroll

## Env

`FC_THREADS` `FC_CTX` (4096) `FC_MAX_TOKENS` (256) `FC_TEMP` (0.7)
`FC_STUB_TOKPS_NEON`/`_GPU` (stub pacing)

License: TBD.
