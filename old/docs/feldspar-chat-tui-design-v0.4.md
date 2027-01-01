# feldspar-chat — ncurses chat TUI for the 3B-MoE checkpoint
Version 0.4 — 2026-07-22 — status: implemented and verified (repo + kernel)

## Purpose
A single-binary terminal chat client that (1) runs interactive chat against a
Feldspar `.fs` 3B-MoE checkpoint, (2) shows rolling CPU and GPU utilization
history inline, and (3) lets the user toggle the execution backend between
NEON (CPU) and GPU (Metal) at runtime. Doubles as the demo vehicle for the
laptop-decode story and as instrumentation for the three queued
microbenchmarks (sustained clock, CPU-reachable bandwidth, occupancy).

## Scope and non-goals
In scope: chat loop, streaming token display, telemetry strip, backend
toggle, per-response tok/s and mJ/token estimate in the status line.
Non-goals: sampling-strategy UI, multi-session management, model
conversion, any kernel work. The utility links against the engine; it never
reimplements it.

## UI layout (nano-style)
```
┌──────────────────────────────────────────────────────────────┐
│ feldspar-chat        3B-MoE        backend: NEON   812 tok/s │  title bar
├──────────────────────────────────────────────────────────────┤
│ you> explain the 24-cell in two sentences                    │
│ qz>  The 24-cell is a self-dual regular 4-polytope whose ... │  chat pane
│                                                              │  (scrollback)
├──────────────────────────────────────────────────────────────┤
│ CPU ▂▃▅▇▇▆▅▃▂▁▂▃▅▇█▇▅▃  62%   GPU ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁  0%     │  telemetry
├──────────────────────────────────────────────────────────────┤
│ > _                                                          │  input line
├──────────────────────────────────────────────────────────────┤
│ ^B Backend  ^L Clear  ^C Cancel gen  ^X Exit                 │  menu bar
└──────────────────────────────────────────────────────────────┘
```
Telemetry strip: 60-sample ring buffer per counter, rendered as a block-glyph
sparkline (▁–█), sampled at 500 ms. Falls back to ASCII (`.:-=#`) when the
locale lacks the glyphs.

## Keybindings
Enter submits; ^B toggles NEON↔GPU; ^C cancels in-flight generation (second
^C exits, matching terminal habit); ^L clears scrollback; ^X exits; PgUp/PgDn
scroll history. All bindings shown in the bottom menu bar, nano-style.

## Engine abstraction
```c
typedef enum { FC_BACKEND_NEON, FC_BACKEND_GPU } fc_backend;
typedef struct fc_engine fc_engine;

fc_engine *fc_open(const char *fs_path, fc_backend b, char *err, size_t n);
int  fc_generate(fc_engine *, const char *prompt,
                 void (*on_tok)(const char *piece, void *ud), void *ud);
void fc_cancel(fc_engine *);
fc_stats fc_last_stats(fc_engine *);   /* tokens, wall_ms, engine-reported counters */
void fc_close(fc_engine *);
```
Three link-time implementations:
1. **`engine_feldspar.c`** — thin shim over `feldspar.c` / the `.fs` loader,
   compiled in when `FELDSPAR_SRC` is provided to the Makefile. GPU backend
   returns `ENOSYS` with a status-line message until a Metal kernel exists —
   the toggle is wired now so the UI is ready the day the backend is.
2. **`engine_llamacpp.c`** — real inference over llama.cpp
   (`make ENGINE=llamacpp LLAMA=/path/to/llama.cpp`). Real checkpoint,
   real tokens, real load on the strips. On Apple silicon builds the ^B
   toggle maps to genuinely different execution: CPU (NEON kernels) vs
   Metal (full GPU offload), via model reload since llama.cpp binds
   device at load. Multi-turn chat: full history is re-templated and
   prefilled per turn, KV cleared between turns. Cancel is wired into
   the ggml abort callback so even a long prefill aborts promptly.
   tok/s in the title is decode-only (prefill excluded), matching how
   decode throughput is quoted throughout the program. Nearest real
   analog of the 3B-MoE config: dense-model GGUF,
   until the feldspar shim is mapped.
3. **`engine_stub.c`** — default build. Emits canned token streams at
   configurable rates (defaults: 800 tok/s NEON, 1,200 tok/s GPU, per the
   forecast table) and burns a calibrated busy-loop so the CPU sparkline
   shows realistic load. Lets the whole TUI be developed and reviewed with
   zero dependency on the checkpoint or kernels.

Toggle semantics: ^B during generation cancels the in-flight response, then
switches. The `.fs` weight blob is shared state; no reload on switch.

## Telemetry sources
CPU — portable and uncontroversial: `host_processor_info` (macOS) /
`/proc/stat` (Linux) for system-wide, `getrusage` delta for process share.
GPU — the constraint, stated once: macOS has no public unprivileged
GPU-utilization API; `powermetrics` needs sudo and IOReport is private.
Design input, not a wall: the engine itself is the best counter — the shim
reports busy-time between command-buffer completion handlers, which is both
public API and *more* relevant than system GPU load (it measures our
occupancy, feeding the third microbenchmark directly). Until the Metal
backend exists the GPU sparkline reads 0%, which is truthful.
Status line additionally shows per-response tok/s (measured) and mJ/token
(estimated from a per-machine watts table; marked `est.`).

## Build and file layout
```
feldspar-chat/
  Makefile            # cc -O2 -lncurses; FELDSPAR_SRC= optional
  fc_main.c           # ncurses UI, event loop (poll: stdin + engine pipe + timer)
  fc_engine.h
  engine_stub.c
  engine_feldspar.c     # only compiled with FELDSPAR_SRC
  fc_telemetry.c/.h   # samplers + ring buffers
```
C11, ncurses only, no other dependencies. Builds on macOS (arm64) and Linux.
Threading: generation runs on a worker thread; tokens cross to the UI thread
over a self-pipe so the ncurses loop stays single-threaded.

## Open questions (for approval)
1. Stub-first delivery OK? (UI fully reviewable before any kernel linkage.)
2. mJ/token in the status line: keep, or measured-only until per-machine
   power tables are validated?
3. Chat history persistence across sessions: none / plain-text log?

## Repo structure & harness (v0.3)
Tree: src/ (UI, telemetry, engine interface), engines/{stub,llamacpp,
feldspar}/ with engines/<name>/ as kernel drop-points
selected via FELDSPAR_CANDIDATE (an `example` pipeline-validation
candidate proves the path), harness/ (fc_bench + run_matrix.sh),
profiling/ (perf on Linux, powermetrics measured-energy on macOS),
tests/ (pty-driven pyte TUI test), docs/, results/ (gitignored).

fc_bench drives any engine headlessly through the same interface:
prefill ms, decode-only tok/s, inter-token p50/p95 from per-token
timestamps, RAPL mJ/token on Linux where powercap is readable, CSV
output. run_matrix.sh sweeps stub + llamacpp(neon,+gpu if the build
offloads) + every candidate folder into a dated results CSV. Interface
gained fc_stats.prefill_ms and fc_reset() (independent bench turns);
the feldspar shim now counts emissions via a trampoline so stats are
truthful for candidates that don't self-report. Shelved candidates
keep their folder plus a REGIME.md recording the failed gate value and
regime, per program convention.

## NEON kernel (v0.4)
kernels/neon-bitsliced/: bit-sliced ternary x u8 GEMV in NEON
intrinsics. Four exact-equivalent variants (ref, direct AND+CNT, CSA,
CSA-EOR3); the SHA3 variant lives in its own translation unit compiled
-march=armv8.2-a+sha3 with runtime dispatch (getauxval on Linux,
sysctl on macOS) so no SHA3 instruction reaches pre-SHA3 parts.
Emitted-code audit confirms the 3-op full adder (eor3 + eor + bit).
Verified by cross-compile + qemu on both -cpu max (SHA3) and
cortex-a57 (no SHA3): 36 randomized cases, adversarial rows, exact
int32 match against a raw-array ground truth. fk_bench measures
GMAC/s per variant, the EOR3 factor, and CSA-vs-direct — the latter
resolving per part whether CSA-before-popcount wins where CNT is
full-rate. Scope stated plainly: this is the structural MAC engine
(sign stage = AND); the feldspar plane circuits replace that stage when
the verified algebra lands, inheriting the CSA/CNT reduction and the
dispatch scaffolding unchanged.

## Changelog
0.4 — neon-bitsliced kernel: CSA/EOR3 GEMV, qemu-verified both CPU
      models, GMAC/s microbench with EOR3 and CSA-vs-direct ratios.
0.3 — repo layout for first commit; fc_bench harness; matrix runner;
      profiling wrappers; candidate drop-point with example; interface:
      prefill_ms + fc_reset; shim token counting fix.
0.2 — added engine_llamacpp.c (real inference backend); decode-only
      tok/s; abort-callback cancellation; multi-turn history. Resolved
      open questions: stub-first delivery (yes, then superseded by
      llamacpp), mJ/token estimate retained with est. marker, history
      persistence deferred.
0.1 — initial design.
