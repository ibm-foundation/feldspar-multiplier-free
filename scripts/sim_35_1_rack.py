#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Discrete-event simulation of realistic enterprise coding-agent traffic on:
  - 36/0 Pure CPU Rack (36x 1P EPYC 9455P)
  - 35/1 Hybrid Rack   (35x 1P EPYC 9455P + 1x Stateless Dual-GPU Prefill Box on 100GbE)
  - 35/1 Failover Test (GPU prefill box reboots for 120s mid-peak-hour)

Supports both:
  1. Qwen3-30B-A3B  (local per-node decode + Dual-L40S prefill appliance)
  2. Qwen3-235B-A22B (8x 4-node CPU pipeline rings + Dual-H200 prefill appliance)
"""

import heapq
import math
import random
import statistics
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class RackConfig:
    name: str
    model: str  # "30B" or "235B"
    num_cpu_nodes: int
    ring_size: int  # 1 for 30B local, 4 for 235B pipeline ring
    cpu_pp_tps: float  # local/ring CPU prefill tok/s
    cpu_tg_b1: float  # single-stream decode tok/s
    kv_kib_per_tok: float  # i8 KV bytes/tok (in KiB)
    num_prefill_gpus: int  # 0 for pure CPU, 2 for dual-L40S or dual-H200
    gpu_pp_tps_each: float  # prefill tok/s per GPU
    offload_threshold: int  # offload prefill to GPU when new_tokens >= threshold
    net_gbps_sust: float = 80.0  # 100GbE sustained = 80 Gbps = 10 GB/s
    gpu_outage_window: Optional[Tuple[float, float]] = None  # (start_s, end_s)
    max_gpu_queue_wait_s: float = 8.0  # fallback to CPU if GPU queue wait > this


@dataclass
class TurnRecord:
    session_id: int
    turn_idx: int
    is_cold: bool
    prefix_toks: int
    new_toks: int
    out_toks: int
    offloaded: bool
    fallback_to_cpu: bool
    gpu_queue_s: float
    tx_s: float
    prefill_s: float
    ttft_s: float
    decode_s: float
    tpot_ms: float
    tool_s: float
    turn_wall_s: float


def moe_batch_scaling(b: int, model: str) -> float:
    """
    Effective aggregate decode throughput multiplier at batch size b on CPU MoE.
    Accounts for dense/shared-expert amortization + skewed Zipfian MoE expert union.
    Returns total_tps / b1_tps.
    """
    if b <= 1:
        return 1.0
    # E=128, top-8, realistic skewed routing (~0.65x uniform expansion beyond k)
    E, k = 128, 8
    unif = E * (1.0 - (1.0 - k / E) ** b)
    skew = k + 0.65 * (unif - k)
    # ~20% dense/attn/shared, ~80% routed experts
    bw_mult = 0.20 + 0.80 * (skew / k)
    # Aggregate throughput = b / bw_mult (capped by compute/cache around 3.5x on 48c CPU)
    agg = b / bw_mult
    cap = 3.5 if model == "30B" else 3.2
    return min(agg, cap)


def simulate(
    cfg: RackConfig,
    num_devs: int,
    mode: str = "interactive",  # "interactive" or "swarm"
    duration_s: float = 3600.0,
    seed: int = 42,
):
    rng = random.Random(seed)
    num_cells = cfg.num_cpu_nodes // cfg.ring_size  # 35 for 30B, 8 for 235B (32 nodes)

    # Track per-cell active thinkers, active tool runners, and KV memory
    cell_active_decode = [0] * num_cells
    cell_active_tools = [0] * num_cells
    cell_kv_gib = [0.0] * num_cells
    peak_cell_kv_gib = [0.0] * num_cells
    peak_cell_decode = [0] * num_cells

    # Track GPU prefill workers (next free time per GPU)
    gpu_free_at = [0.0] * cfg.num_prefill_gpus
    gpu_busy_time = [0.0] * cfg.num_prefill_gpus

    # Track network link (100GbE into/out of GPU box) busy time & bytes
    net_free_at = 0.0
    net_bytes_total = 0.0
    # Track CPU time spent on inference (prefill + decode) vs tool exec
    cell_inf_busy_s = [0.0] * num_cells
    cell_tool_busy_s = [0.0] * num_cells

    # Event priority queue: (time, seq_num, event_type, payload)
    ev_seq = 0
    pq = []

    def push(t, etype, payload):
        nonlocal ev_seq
        ev_seq += 1
        heapq.heappush(pq, (t, ev_seq, etype, payload))

    # Session state
    sessions = {}
    records: List[TurnRecord] = []

    # Generate initial developer/agent sessions staggered over warmup + peak hour
    # In interactive mode: each dev starts a session every ~15-25 min on avg,
    # ~40% of devs are actively in an agent session at peak workday hour.
    if mode == "interactive":
        # Active developers launch sessions; when a session finishes, dev starts another after idle gap
        for dev_id in range(num_devs):
            start_t = rng.uniform(0.0, 600.0) if rng.random() < 0.65 else rng.uniform(600.0, 2400.0)
            push(start_t, "START_SESSION", {"dev_id": dev_id})
    else:
        # Autonomous CI/SWE swarm: `num_devs` concurrent always-on agents
        for agent_id in range(num_devs):
            start_t = rng.uniform(0.0, 120.0)
            push(start_t, "START_SESSION", {"dev_id": agent_id})

    next_sid = 0

    def sample_cold_prompt() -> int:
        # Log-normal cold repo/system prompt: median ~10k, p90 ~28k, capped [2k, 64k]
        val = int(rng.lognormvariate(math.log(10000), 0.75))
        return max(2048, min(65536, val))

    def sample_turn_new_toks() -> int:
        # 85% normal iterative tool output (300 - 1,800 tok), 15% heavy file/log dump (4k - 16k tok)
        if rng.random() < 0.85:
            val = int(rng.lognormvariate(math.log(750), 0.55))
            return max(200, min(2500, val))
        else:
            val = int(rng.lognormvariate(math.log(7500), 0.50))
            return max(3000, min(20000, val))

    def sample_out_toks() -> int:
        val = int(rng.lognormvariate(math.log(360), 0.45))
        return max(80, min(1200, val))

    def sample_tool_s() -> float:
        # Build / pytest / cargo / grep: median ~12s, heavy tail up to 45s
        val = rng.lognormvariate(math.log(12.0), 0.65)
        return max(2.0, min(60.0, val))

    def sample_human_pause_s() -> float:
        if mode == "swarm":
            return 0.0
        # 35% of turns involve a human glancing/approving/typing a follow-up (15-90s)
        if rng.random() < 0.35:
            return rng.uniform(15.0, 90.0)
        return rng.uniform(0.5, 3.0)

    def pick_cell() -> int:
        # Simple stateless placement: pick cell with fewest active sessions/KV
        return min(range(num_cells), key=lambda c: cell_kv_gib[c] + 0.5 * cell_active_decode[c])

    # Run discrete-event loop (collect stats after 300s warmup up to duration_s)
    warmup_s = 300.0
    sim_end_s = duration_s + warmup_s

    while pq:
        t, _, etype, p = heapq.heappop(pq)
        if t > sim_end_s:
            break

        if etype == "START_SESSION":
            sid = next_sid
            next_sid += 1
            cell = pick_cell()
            n_turns = rng.randint(8, 22)
            sessions[sid] = {
                "dev_id": p["dev_id"],
                "cell": cell,
                "turn": 0,
                "max_turns": n_turns,
                "ctx": 0,
                "kv_gib": 0.0,
            }
            push(t, "START_TURN", {"sid": sid})

        elif etype == "START_TURN":
            sid = p["sid"]
            s = sessions[sid]
            cell = s["cell"]
            is_cold = s["turn"] == 0
            prefix_toks = s["ctx"]
            new_toks = sample_cold_prompt() if is_cold else sample_turn_new_toks()
            out_toks = sample_out_toks()

            # Decide GPU offload vs local CPU prefill
            gpu_online = cfg.num_prefill_gpus > 0
            if gpu_online and cfg.gpu_outage_window is not None:
                o_start, o_end = cfg.gpu_outage_window
                if o_start <= t <= o_end:
                    gpu_online = False

            wants_offload = (cfg.num_prefill_gpus > 0) and (new_toks >= cfg.offload_threshold)
            offloaded = False
            fallback = False
            gpu_queue_s = 0.0
            tx_s = 0.0

            if wants_offload:
                if not gpu_online:
                    fallback = True
                else:
                    # Pick earliest-free GPU
                    best_g = min(range(cfg.num_prefill_gpus), key=lambda g: gpu_free_at[g])
                    est_wait = max(0.0, gpu_free_at[best_g] - t)
                    if est_wait > cfg.max_gpu_queue_wait_s:
                        fallback = True
                    else:
                        offloaded = True
                        # Uplink prior KV if turn > 0 + downlink new delta KV
                        uplink_bytes = (prefix_toks * cfg.kv_kib_per_tok * 1024.0) if (not is_cold) else 0.0
                        downlink_bytes = new_toks * cfg.kv_kib_per_tok * 1024.0
                        total_bytes = uplink_bytes + downlink_bytes
                        net_bps = cfg.net_gbps_sust * 1e9 / 8.0

                        # Network serialization (shared 100GbE port on the GPU prefill box)
                        tx_start = max(t, net_free_at)
                        tx_dur = total_bytes / net_bps
                        net_free_at = tx_start + tx_dur
                        if t >= warmup_s:
                            net_bytes_total += total_bytes

                        # GPU compute (starts after uplink arrives & GPU free)
                        uplink_done = tx_start + (uplink_bytes / net_bps)
                        gpu_start = max(uplink_done, gpu_free_at[best_g])
                        # Prefill compute (with mild long-ctx attention factor)
                        ctx_factor = 1.0 + 0.15 * ((prefix_toks + new_toks) / 32768.0)
                        gpu_comp_s = (new_toks / cfg.gpu_pp_tps_each) * ctx_factor
                        gpu_done = gpu_start + gpu_comp_s
                        gpu_free_at[best_g] = gpu_done
                        if t >= warmup_s:
                            gpu_busy_time[best_g] += gpu_comp_s

                        # Downlink overlaps layer-by-layer with last ~20% of GPU prefill; add conservative residual tail
                        downlink_tail_s = 0.25 * (downlink_bytes / net_bps)
                        prefill_done = max(gpu_done + downlink_tail_s, net_free_at)
                        gpu_queue_s = max(0.0, gpu_start - t)
                        tx_s = tx_dur
                        prefill_s = gpu_comp_s
                        ttft_s = prefill_done - t

            if not offloaded:
                # Local CPU (or ring) prefill
                # Mild contention factor if other decoders/tools are active on the same cell
                active_load = cell_active_decode[cell] + 0.35 * cell_active_tools[cell]
                contention = 1.0 + 0.12 * active_load
                ctx_factor = 1.0 + 0.15 * ((prefix_toks + new_toks) / 32768.0)
                prefill_s = (new_toks / cfg.cpu_pp_tps) * contention * ctx_factor
                # Add pipeline ring latency overhead if ring_size > 1 (0.21ms/chunk)
                ttft_s = prefill_s + (0.002 if cfg.ring_size > 1 else 0.0)
                prefill_done = t + ttft_s
                if t >= warmup_s:
                    cell_inf_busy_s[cell] += min(prefill_s, sim_end_s - t)

            # Update session KV footprint in cell DRAM
            new_kv_gib = ((prefix_toks + new_toks + out_toks) * cfg.kv_kib_per_tok) / (1024.0 * 1024.0)
            delta_kv = new_kv_gib - s["kv_gib"]
            s["kv_gib"] = new_kv_gib
            cell_kv_gib[cell] += delta_kv
            if cell_kv_gib[cell] > peak_cell_kv_gib[cell]:
                peak_cell_kv_gib[cell] = cell_kv_gib[cell]

            push(
                prefill_done,
                "START_DECODE",
                {
                    "sid": sid,
                    "t_turn_start": t,
                    "is_cold": is_cold,
                    "prefix_toks": prefix_toks,
                    "new_toks": new_toks,
                    "out_toks": out_toks,
                    "offloaded": offloaded,
                    "fallback": fallback,
                    "gpu_queue_s": gpu_queue_s,
                    "tx_s": tx_s,
                    "prefill_s": prefill_s,
                    "ttft_s": ttft_s,
                },
            )

        elif etype == "START_DECODE":
            sid = p["sid"]
            s = sessions[sid]
            cell = s["cell"]
            cell_active_decode[cell] += 1
            if cell_active_decode[cell] > peak_cell_decode[cell]:
                peak_cell_decode[cell] = cell_active_decode[cell]

            # Effective per-stream decode speed:
            # In a pipeline ring of size R, up to R streams run in parallel with zero bubble (1 per stage)!
            # Beyond R streams, stages micro-batch at b_stage = active / R.
            active_b = cell_active_decode[cell]
            effective_stage_b = max(1, math.ceil(active_b / cfg.ring_size))
            agg_mult = moe_batch_scaling(effective_stage_b, cfg.model)
            per_stream_tps = cfg.cpu_tg_b1 * (agg_mult / effective_stage_b)

            # Mild noisy-neighbor penalty from active build/test tools on the cell (~4% per tool with cgroups)
            tool_penalty = 1.0 + 0.04 * (cell_active_tools[cell] / cfg.ring_size)
            # Mild KV bandwidth penalty at longer contexts
            ctx_total = p["prefix_toks"] + p["new_toks"] + p["out_toks"]
            kv_penalty = 1.0 + 0.08 * (ctx_total / 32768.0)
            # Ring hop overhead (0.21ms for 4-node ring)
            hop_ms = 0.21 if cfg.ring_size == 4 else 0.0
            tpot_ms = (1000.0 / (per_stream_tps / (tool_penalty * kv_penalty))) + hop_ms
            decode_s = p["out_toks"] * (tpot_ms / 1000.0)

            if t >= warmup_s:
                # Fractional node-seconds consumed (in a ring, 1 stream uses 1/R of the ring)
                cell_inf_busy_s[cell] += min(decode_s / cfg.ring_size, sim_end_s - t)

            p["decode_s"] = decode_s
            p["tpot_ms"] = tpot_ms
            push(t + decode_s, "END_DECODE", p)

        elif etype == "END_DECODE":
            sid = p["sid"]
            s = sessions[sid]
            cell = s["cell"]
            cell_active_decode[cell] -= 1
            s["ctx"] = p["prefix_toks"] + p["new_toks"] + p["out_toks"]

            tool_s = sample_tool_s()
            cell_active_tools[cell] += 1
            if t >= warmup_s:
                cell_tool_busy_s[cell] += min(tool_s / (cfg.ring_size * 4.0), sim_end_s - t)

            turn_wall_s = p["ttft_s"] + p["decode_s"] + tool_s
            if p["t_turn_start"] >= warmup_s:
                records.append(
                    TurnRecord(
                        session_id=sid,
                        turn_idx=s["turn"],
                        is_cold=p["is_cold"],
                        prefix_toks=p["prefix_toks"],
                        new_toks=p["new_toks"],
                        out_toks=p["out_toks"],
                        offloaded=p["offloaded"],
                        fallback_to_cpu=p["fallback"],
                        gpu_queue_s=p["gpu_queue_s"],
                        tx_s=p["tx_s"],
                        prefill_s=p["prefill_s"],
                        ttft_s=p["ttft_s"],
                        decode_s=p["decode_s"],
                        tpot_ms=p["tpot_ms"],
                        tool_s=tool_s,
                        turn_wall_s=turn_wall_s,
                    )
                )

            push(t + tool_s, "END_TOOL", {"sid": sid})

        elif etype == "END_TOOL":
            sid = p["sid"]
            s = sessions[sid]
            cell = s["cell"]
            cell_active_tools[cell] -= 1
            s["turn"] += 1

            if s["turn"] < s["max_turns"]:
                pause = sample_human_pause_s()
                push(t + pause, "START_TURN", {"sid": sid})
            else:
                # Session finished: free KV cache, schedule next session for this dev/agent
                cell_kv_gib[cell] = max(0.0, cell_kv_gib[cell] - s["kv_gib"])
                dev_id = s["dev_id"]
                del sessions[sid]
                gap = rng.uniform(120.0, 600.0) if mode == "interactive" else rng.uniform(5.0, 30.0)
                push(t + gap, "START_SESSION", {"dev_id": dev_id})

    # Compute summary metrics
    def pct(vals, p):
        if not vals:
            return 0.0
        sv = sorted(vals)
        idx = min(len(sv) - 1, int(len(sv) * p / 100.0))
        return sv[idx]

    ttfts = [r.ttft_s for r in records]
    cold_ttfts = [r.ttft_s for r in records if r.is_cold]
    warm_ttfts = [r.ttft_s for r in records if not r.is_cold]
    tpots = [r.tpot_ms for r in records]
    walls = [r.turn_wall_s for r in records]
    off_pct = 100.0 * sum(1 for r in records if r.offloaded) / max(1, len(records))
    fb_cnt = sum(1 for r in records if r.fallback_to_cpu)
    gpu_util = [100.0 * b / duration_s for b in gpu_busy_time] if cfg.num_prefill_gpus > 0 else [0.0]
    avg_net_gbps = (net_bytes_total * 8.0 / 1e9) / duration_s
    tot_out_toks = sum(r.out_toks for r in records)
    tot_in_toks = sum(r.new_toks for r in records)
    avg_cpu_util = 100.0 * sum(cell_inf_busy_s[c] + cell_tool_busy_s[c] for c in range(num_cells)) / (num_cells * duration_s)
    max_kv_per_node = max(peak_cell_kv_gib) / cfg.ring_size

    return {
        "name": cfg.name,
        "turns": len(records),
        "in_tps": tot_in_toks / duration_s,
        "out_tps": tot_out_toks / duration_s,
        "ttft_p50": pct(ttfts, 50),
        "ttft_p95": pct(ttfts, 95),
        "ttft_p99": pct(ttfts, 99),
        "cold_p50": pct(cold_ttfts, 50),
        "cold_p95": pct(cold_ttfts, 95),
        "warm_p50": pct(warm_ttfts, 50),
        "tpot_p50": pct(tpots, 50),
        "tpot_p95": pct(tpots, 95),
        "tok_s_p50": 1000.0 / pct(tpots, 50) if tpots else 0,
        "tok_s_p95": 1000.0 / pct(tpots, 95) if tpots else 0,
        "wall_p50": pct(walls, 50),
        "offload_pct": off_pct,
        "fallbacks": fb_cnt,
        "gpu_util": sum(gpu_util) / len(gpu_util),
        "net_gbps": avg_net_gbps,
        "cpu_util": avg_cpu_util,
        "max_kv_node": max_kv_per_node,
        "max_cell_b": max(peak_cell_decode),
    }


def print_table(title, results):
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Scenario':34s} | {'Turns/hr':>8s} | {'Cold TTFT p50/p95':>17s} | {'All TTFT p50/p95/p99':>20s} | "
        f"{'Decode p50/p95':>14s} | {'Offld':>5s} | {'GPU%':>5s} | {'100GbE':>7s} | {'MaxKV/nd':>8s} | {'FB':>3s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r['name']:34s} | {r['turns']:8d} | "
            f"{r['cold_p50']:6.2f}s / {r['cold_p95']:6.2f}s | "
            f"{r['ttft_p50']:5.2f}/{r['ttft_p95']:5.2f}/{r['ttft_p99']:5.2f}s | "
            f"{r['tok_s_p50']:5.0f}/{r['tok_s_p95']:4.0f} t/s | "
            f"{r['offload_pct']:4.1f}% | {r['gpu_util']:4.1f}% | "
            f"{r['net_gbps']:5.2f}G | {r['max_kv_node']:6.1f}GB | {r['fallbacks']:3d}"
        )


if __name__ == "__main__":
    # --- Suite 1: Qwen3-30B-A3B (35x EPYC 9455P local + 1x Dual-L40S prefill) ---
    s30_results = []
    for devs, mode, label in [
        (250, "interactive", "250 devs"),
        (500, "interactive", "500 devs"),
        (100, "swarm", "100-agent CI swarm"),
    ]:
        # Pure CPU 36/0
        c0 = RackConfig(
            name=f"36/0 Pure CPU ({label})",
            model="30B",
            num_cpu_nodes=36,
            ring_size=1,
            cpu_pp_tps=650.0,
            cpu_tg_b1=160.0,
            kv_kib_per_tok=48.0,
            num_prefill_gpus=0,
            gpu_pp_tps_each=0.0,
            offload_threshold=999999,
        )
        s30_results.append(simulate(c0, devs, mode=mode))

        # 35/1 Hybrid (Dual-L40S, threshold=2048 tok)
        c1 = RackConfig(
            name=f"35/1 Dual-L40S ({label})",
            model="30B",
            num_cpu_nodes=35,
            ring_size=1,
            cpu_pp_tps=650.0,
            cpu_tg_b1=160.0,
            kv_kib_per_tok=48.0,
            num_prefill_gpus=2,
            gpu_pp_tps_each=4200.0,
            offload_threshold=2048,
        )
        s30_results.append(simulate(c1, devs, mode=mode))

    # Add mid-peak 120s GPU prefill box reboot test on 500 devs!
    c_fail = RackConfig(
        name="35/1 Dual-L40S (500d + 2m reboot)",
        model="30B",
        num_cpu_nodes=35,
        ring_size=1,
        cpu_pp_tps=650.0,
        cpu_tg_b1=160.0,
        kv_kib_per_tok=48.0,
        num_prefill_gpus=2,
        gpu_pp_tps_each=4200.0,
        offload_threshold=2048,
        gpu_outage_window=(1800.0, 1920.0),
    )
    s30_results.append(simulate(c_fail, 500, mode="interactive"))

    print_table("Suite 1: Qwen3-30B-A3B on 36/0 Pure CPU vs. 35/1 Hybrid (1x Dual-L40S Prefill, 1 Peak Hour)", s30_results)

    # --- Suite 2: Qwen3-235B-A22B (8x 4-node EPYC rings = 32 nodes + 1x Dual-H200 prefill) ---
    s235_results = []
    for devs, mode, label in [
        (250, "interactive", "250 devs"),
        (500, "interactive", "500 devs"),
        (64, "swarm", "64-agent CI swarm"),
    ]:
        c0 = RackConfig(
            name=f"36/0 Pure CPU rings ({label})",
            model="235B",
            num_cpu_nodes=36,
            ring_size=4,
            cpu_pp_tps=220.0,   # 4x 48c pipelined chunked prefill
            cpu_tg_b1=30.0,
            kv_kib_per_tok=94.0,
            num_prefill_gpus=0,
            gpu_pp_tps_each=0.0,
            offload_threshold=999999,
        )
        s235_results.append(simulate(c0, devs, mode=mode))

        c1 = RackConfig(
            name=f"32+1 Dual-H200 ({label})",
            model="235B",
            num_cpu_nodes=32,
            ring_size=4,
            cpu_pp_tps=220.0,
            cpu_tg_b1=30.0,
            kv_kib_per_tok=94.0,
            num_prefill_gpus=2,
            gpu_pp_tps_each=4000.0,
            offload_threshold=2048,
        )
        s235_results.append(simulate(c1, devs, mode=mode))

    print_table("Suite 2: Qwen3-235B-A22B on 4-Node CPU Pipeline Rings vs. +1x Dual-H200 Prefill (1 Peak Hour)", s235_results)
