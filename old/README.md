# Feldspar

Feldspar is the earlier name of Twindragon. This directory holds the code, format specifications and design notes written under that name. It is kept for reference, is not maintained, and is not needed to use anything else in this repository.

| Directory | Contents |
| :--- | :--- |
| `spec/` | Specifications of the Feldspar codec, with earlier versions in `spec/archive/` |
| `reference/` | Python reference implementations of the codec, and exact arithmetic on the number system in `reference/gosper/` |
| `runtime/` | C and Rust inference engines and kernels |
| `tools/` | Quantization, training and evaluation tools |
| `flow/` | Training without full-precision master weights |
| `silicon/` | RTL, synthesis and place-and-route experiments |
| `paper/` | Papers and the longer exposition |
| `docs/` | Design notes and proposals |

Some files refer to directories, models and data that are not included, and names such as `example-org/dense-model` and `/path/to/checkpoints` are placeholders. Some tests will not run for that reason.

Copyright IBM Corp. 2026. Apache-2.0—see [`LICENSE`](../LICENSE). `tools/ptq/ref_gptq/` contains code from other authors under its own license.
