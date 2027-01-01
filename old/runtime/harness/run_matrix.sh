#!/usr/bin/env bash
# harness/run_matrix.sh — run fc_bench across every available engine and
# backend, writing results/<date>/matrix.csv plus a console summary.
#   ./harness/run_matrix.sh <model.gguf> [llama.cpp dir]
# Engines: llamacpp (neon, +gpu if the llama.cpp build supports offload),
# every folder under engines/feldspar/candidates/, and stub (sanity floor).
set -u
MODEL="${1:-}"
LLAMA="${2:-$HOME/llama.cpp}"
STAMP=$(date +%Y%m%d-%H%M%S)
OUT="results/$STAMP"
mkdir -p "$OUT"
CSV="$OUT/matrix.csv"
RUNS="${RUNS:-3}"
MAXTOK="${MAXTOK:-128}"

bench() {  # bench <label> <make-args...> -- <bench-args...>
    local label="$1"; shift
    local makeargs=() benchargs=()
    local sep=0
    for a in "$@"; do
        if [ "$a" = "--" ]; then sep=1; continue; fi
        if [ $sep -eq 0 ]; then makeargs+=("$a"); else benchargs+=("$a"); fi
    done
    echo "=== $label ==="
    make clean >/dev/null 2>&1
    if ! make fc_bench "${makeargs[@]}" >/dev/null 2>&1; then
        echo "    build failed — skipped"; return
    fi
    ./fc_bench "${benchargs[@]}" --runs "$RUNS" --max-tokens "$MAXTOK" --csv "$CSV"
}

# stub: sanity floor for the harness itself
bench "stub" ENGINE=stub --

if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
    bench "llamacpp / neon" ENGINE=llamacpp "LLAMA=$LLAMA" -- "$MODEL" --backend neon
    # gpu row only if this llama.cpp build can offload
    make clean >/dev/null 2>&1
    if make fc_bench ENGINE=llamacpp "LLAMA=$LLAMA" >/dev/null 2>&1 \
       && ./fc_bench "$MODEL" --probe-gpu >/dev/null 2>&1; then
        bench "llamacpp / gpu" ENGINE=llamacpp "LLAMA=$LLAMA" -- "$MODEL" --backend gpu
    else
        echo "=== llamacpp / gpu === no offload in this build — skipped"
    fi
else
    echo "no model given: skipping llamacpp rows"
fi

# candidates live at engines/<name>/ (a dir is a candidate iff it
# defines fs_hook_load); the old engines/feldspar/candidates/* layout
# matched nothing and silently benched no candidate at all. An engine
# that cannot read $MODEL's format fails loudly at fc_open — that is
# honest, not a matrix bug (e.g. codec-vehicle wants a .fs3 stream).
for cand in engines/*/; do
    name=$(basename "$cand")
    grep -qs fs_hook_load "$cand"*.c 2>/dev/null || continue
    bench "feldspar / $name" ENGINE=feldspar "FELDSPAR_CANDIDATE=$name" -- "$MODEL"
done

echo
echo "results: $CSV"
[ -f "$CSV" ] && column -s, -t "$CSV" | head -40
