# feldspar kernel candidates

Each folder here is one candidate implementation of the feldspar engine.
Select at build time:

    make ENGINE=feldspar FELDSPAR_CANDIDATE=<folder>

A candidate provides three hooks (declared in ../engine_feldspar.c):

    void *fs_hook_load(const char *path);            // load/mmap the .fs
    int   fs_hook_decode(void *h, const char *prompt,
                         void (*emit)(const char *, void *), void *ud,
                         volatile int *cancel_flag); // stream pieces; poll cancel
    void  fs_hook_free(void *h);                     // teardown

plus two declaration hooks (weak defaults exist, but the defaults label the
run "undeclared" — a real candidate overrides both):

    const char *fs_hook_name(void);                  // true model/shape name
    const fc_conformance *fs_hook_conformance(void); // spec sec 11.3 declaration:

and one optional state hook (weak no-op default):

    void fs_hook_reset(void *h);   // clear KV/position state so bench
                                   // runs are independent (fc_reset)

NOTE: candidates live at engines/<name>/, NOT in this directory — this
folder holds only this interface note. A directory is a candidate iff it
defines fs_hook_load (run_matrix.sh discovers candidates that way).
        // codec_read, strategy(+version), weight_path, activation_path,
        // bit_exact, attention (QK / AV / KV cache — never an unstated
        // exception), multiplier_free. See feldspar-codec-spec-v2 sec 11;
        // snapping and fp fallbacks must be declared here, not discovered
        // in the code. Conformance IS bit_exact: any datapath (shift-add,
        // integer multiply, SDOT) conforms if it produces bit-exact outputs
        // to the same inputs; multiplier_free is a declared property the
        // codec enables, not a requirement. Snapping is never bit-exact.
        // Non-conforming modes are fine if clearly stated, never silent.

Everything else — TUI, fc_bench, run_matrix, profiling — comes for free
through the fc_engine interface. `example/` is a pipeline-validation
candidate (no inference) proving the build path; drop kernel candidates
as siblings: e.g. `neon-v1/` wrapping the bit-sliced NEON kernel,
`portable-u64/` wrapping the portable anchor, and run_matrix.sh will
pick up every folder automatically.

Convention for shelved candidates: keep the folder, add a REGIME.md
noting the gate value it failed and the regime (hardware, binding
ceiling) it failed in, so a regime flip means re-run, not re-derive.
