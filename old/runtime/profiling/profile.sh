#!/usr/bin/env bash
# profiling/profile.sh — wrap fc_bench with the OS-appropriate profiler.
#   ./profiling/profile.sh [stat|record|power] <fc_bench args...>
#
# Linux:
#   stat    perf stat: cycles, instructions, IPC, LLC misses — the compute-
#           ceiling counters (Boolean issue rate shows up as IPC here)
#   record  perf record -g + report: hotspot attribution inside the kernel
#   power   RAPL is read inside fc_bench itself (mJ/tok column); this mode
#           just runs bench and reminds you of that
# macOS:
#   stat    /usr/bin/time -l (instructions/cycles retired where reported)
#   record  hint for xctrace (Instruments CLI); not run automatically
#   power   sudo powermetrics sampling CPU+GPU package power in the
#           background during the run -> MEASURED mJ/token, replacing the
#           TUI's watts-table estimate. Requires sudo.
set -u
MODE="${1:-stat}"; shift || true
OS=$(uname -s)

if [ "$OS" = "Linux" ]; then
    case "$MODE" in
      stat)
        if command -v perf >/dev/null; then
            perf stat -e cycles,instructions,cache-references,cache-misses \
                ./fc_bench "$@"
        else
            echo "perf not installed; running unprofiled"; ./fc_bench "$@"
        fi ;;
      record)
        perf record -g -o results/perf.data ./fc_bench "$@" \
          && perf report -i results/perf.data --stdio | head -40 ;;
      power)
        echo "RAPL energy is reported by fc_bench directly (mJ/tok column)."
        ./fc_bench "$@" ;;
      *) echo "unknown mode $MODE"; exit 1 ;;
    esac
elif [ "$OS" = "Darwin" ]; then
    case "$MODE" in
      stat)
        /usr/bin/time -l ./fc_bench "$@" ;;
      record)
        echo "run: xctrace record --template 'CPU Profiler' --launch ./fc_bench $*"
        echo "then open the .trace in Instruments" ;;
      power)
        PLOG=$(mktemp /tmp/fc_power.XXXX)
        echo "sampling package power via powermetrics (needs sudo)..."
        sudo powermetrics --samplers cpu_power,gpu_power -i 500 \
             > "$PLOG" 2>/dev/null &
        PMPID=$!
        T0=$(date +%s)
        ./fc_bench "$@"
        T1=$(date +%s)
        sudo kill $PMPID 2>/dev/null
        # average of sampled combined power * wall time -> joules
        AVG_MW=$(awk '/Combined Power/ {sum+=$4; n++} END {if(n)print sum/n; else print 0}' "$PLOG")
        WALL=$((T1 - T0))
        echo "avg combined power: ${AVG_MW} mW over ${WALL}s"
        echo "-> multiply (avg mW * decode_s / tokens) for measured mJ/token;"
        echo "   decode_ms and tokens are in the fc_bench table above."
        rm -f "$PLOG" ;;
      *) echo "unknown mode $MODE"; exit 1 ;;
    esac
else
    echo "unsupported OS: $OS"; exit 1
fi
