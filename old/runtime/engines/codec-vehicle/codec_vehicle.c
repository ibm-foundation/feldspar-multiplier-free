/* codec_vehicle.c — conformance declarations for the codec vehicle.
 * Entry points live in fcs_hooks.c (the five-candidate-hook contract of
 * engine_feldspar.c); this TU keeps the declarations in one place.
 */
#include "../../src/fc_engine.h"
#include "../../codec/fcs_conformance.h"

/* Typed attention declaration (closed vocabulary; see fcs_conformance.h).
 * FCS_ATTN_NONE is the explicit "no attention path exists" statement for
 * this no-LM codec vehicle, not a default. */
const fcs_attn_conformance fcs_attn = {
    .qk = FCS_ATTN_NONE,
    .av = FCS_ATTN_NONE,
    .kv = FCS_ATTN_NONE,
    .mf_covers_attn = 0,
    .note = "codec GEMV vehicle; no LM graph, no attention tensors",
};

const fc_conformance fcs_conformance = {
    .codec_read       = "fs3-3.1 (real .fs3 stream, all rate classes + "
                        "glue + X1 attn record)",
    .strategy         = "ladder-select-add",
    .strategy_version = "v3.1-r1",
    .weight_path      = "exact (positional codewords, full decode)",
    .activation_path  = "exact (integer lattice in, exact ladder)",
    .bit_exact        = "yes: selftest vs Python-reference golden vectors, "
                        "integer-quaternion oracle, and per-class stream "
                        "GEMV cross-check",
    .attn             = "none: no LM graph, no attention path — codec GEMV "
                        "vehicle; tok/s is tensor-GEMV throughput, not LM "
                        "decode speed",
    .multiplier_free  = "yes (weight GEMV path): select/add/sub/shift/"
                        "compare only",
    .residency        = "per selected kernel (GEMV sweeps print the kernel; dq family = materialized-decoded int16, ladder family = ladder)",
};
