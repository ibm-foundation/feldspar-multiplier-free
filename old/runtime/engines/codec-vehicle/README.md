# codec-vehicle — the positional datapath as a harness candidate

Conforms to the current codec spec; the version is asserted once, in
`spec/conformance.map`. Not related to the v2-era engines in the sibling
directories. Formerly `feldspar-v3` — see runtime/codec/DESIGN.md §5 for
why that name went.

Status: **selectable harness candidate** —
`make ENGINE=feldspar FELDSPAR_CANDIDATE=codec-vehicle`. Loads a single
`.fs3` stream or an `fsc` container directory (legacy `fs3c` read-only) (manifest.tsv; coded
streams executed, declared-fp32 sidecars reported and skipped). One
emitted token = one tensor GEMV sweep on deterministic integer
activations: a **codec vehicle, not an LM** — tok/s is tensor-GEMV
throughput and is declared as such in the conformance line. The LM
graph (embeddings, attention, sampling) does not exist in this line
yet; the PTQ quality protocol lives Python-side
(`code/spec_v3/eval_ptq_gpt2.py`).

- `fs3_kernel.{h,c}` — the §8 datapath: butterfly ladder
  `y[m] = β̄^m x` (2 adds + 2 subs per level) and per-chunk inner product
  as select-add against ladder levels, `<<(e+o)` binade shift. Select,
  add, subtract, shift, compare only; accumulators int64 (conservative
  until G4 closes). Results are doubled (`2*<V,x>`) to keep half-integer
  units exact; the `>>1` belongs to the row-exponent epilogue.
- `fs3_golden.h` — GENERATED from the Python reference
  (`code/spec_v3/gen_golden.py`); do not edit.
- `fs3_selftest.c` — bit-exactness: golden vectors + 100k random symbols
  against an integer-quaternion oracle (the oracle multiplies; it is test
  scaffolding, never datapath).

```bash
make test
```

Conformance (kernel scope): codec_read fs3-3.0, strategy
ladder-select-add, weight/activation paths exact, bit-exact yes,
attention **none — not implemented**, multiplier-free yes for the kernel.
