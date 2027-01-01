// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency persistent spin-barrier thread pool for low-latency LLM decode.
//!
//! Eliminates per-matvec `pthread_create`/`pthread_join` overhead (~50–80 µs per call × 84–200 calls/token
//! = 4–12 ms/token wasted in `std::thread::scope`) by keeping only the requested worker threads alive
//! (lazily spawned up to `num_threads - 1` so unused threads never spin or spill onto Efficiency cores)
//! and synchronizing via lock-free atomic generation counters.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

/// Adaptive worker spin budget: high (`500_000`) during low-latency token decode so workers stay
/// hot across norms/attention, and low (`0`) during Apple Accelerate AMX `cblas_sgemm` prefill so
/// pool threads yield immediately to GCD/AMX without P-core contention.
static WORKER_SPIN_LIMIT: AtomicU32 = AtomicU32::new(500_000);

/// RAII guard that temporarily sets the thread-pool worker spin limit (e.g. `0` around AMX GEMM).
pub struct SpinLimitGuard {
    prev: u32,
}

impl SpinLimitGuard {
    #[inline]
    pub fn set(limit: u32) -> Self {
        let prev = WORKER_SPIN_LIMIT.swap(limit, Ordering::Relaxed);
        Self { prev }
    }
}

impl Drop for SpinLimitGuard {
    #[inline]
    fn drop(&mut self) {
        WORKER_SPIN_LIMIT.store(self.prev, Ordering::Relaxed);
    }
}

type JobFn = unsafe fn(*const (), usize, usize);

#[repr(align(128))]
struct DispatchLine {
    /// Atomically packs `(gen << 16) | active_workers` so inactive workers waking late from a
    /// smaller wave can NEVER observe the next wave's `active_workers` with the previous wave's
    /// generation/job pointers.
    state: AtomicU64,
    job_fn: AtomicUsize,
    job_ctx: AtomicUsize,
}

#[repr(align(128))]
struct DoneLine {
    done_count: AtomicUsize,
}

#[repr(align(128))]
struct ParkLine {
    parked_workers: AtomicUsize,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

struct SharedState {
    dispatch: DispatchLine,
    done: DoneLine,
    park: ParkLine,
}

struct ThreadPool {
    max_threads: usize,
    spawned: AtomicUsize, // total threads including main (starts at 1)
    shared: &'static SharedState,
    /// Serialize outer `parallel_run` callers (standard for single-stream LLM decode).
    dispatch_lock: Mutex<()>,
}

impl ThreadPool {
    fn new(max_threads: usize) -> Self {
        let n = max_threads.max(1);
        let shared: &'static SharedState = Box::leak(Box::new(SharedState {
            dispatch: DispatchLine {
                state: AtomicU64::new(1), // gen=0, active_workers=1
                job_fn: AtomicUsize::new(0),
                job_ctx: AtomicUsize::new(0),
            },
            done: DoneLine {
                done_count: AtomicUsize::new(0),
            },
            park: ParkLine {
                parked_workers: AtomicUsize::new(0),
                park_lock: Mutex::new(()),
                park_cv: Condvar::new(),
            },
        }));

        Self {
            max_threads: n,
            spawned: AtomicUsize::new(1),
            shared,
            dispatch_lock: Mutex::new(()),
        }
    }

    fn ensure_workers(&self, n: usize) {
        let cur = self.spawned.load(Ordering::Relaxed);
        if cur >= n {
            return;
        }
        let shared = self.shared;
        let init_gen = shared.dispatch.state.load(Ordering::Acquire) >> 16;
        for tid in cur..n {
            thread::spawn(move || {
                let mut seen_gen = init_gen;
                loop {
                    let mut st = shared.dispatch.state.load(Ordering::Acquire);
                    let mut cur_gen = st >> 16;
                    let spin_limit = WORKER_SPIN_LIMIT.load(Ordering::Relaxed);
                    if spin_limit > 0 {
                        let mut spins = 0u32;
                        while cur_gen == seen_gen && spins < spin_limit {
                            std::hint::spin_loop();
                            st = shared.dispatch.state.load(Ordering::Acquire);
                            cur_gen = st >> 16;
                            spins += 1;
                        }
                    }
                    if cur_gen == seen_gen {
                        let mut guard = shared.park.park_lock.lock().unwrap();
                        shared.park.parked_workers.fetch_add(1, Ordering::SeqCst);
                        loop {
                            st = shared.dispatch.state.load(Ordering::SeqCst);
                            cur_gen = st >> 16;
                            if cur_gen != seen_gen {
                                break;
                            }
                            let (g, _) = shared
                                .park
                                .park_cv
                                .wait_timeout(guard, std::time::Duration::from_millis(2))
                                .unwrap();
                            guard = g;
                        }
                        shared.park.parked_workers.fetch_sub(1, Ordering::SeqCst);
                    }
                    seen_gen = cur_gen;

                    let active = (st & 0xFFFF) as usize;
                    if tid < active {
                        let f_ptr = shared.dispatch.job_fn.load(Ordering::Relaxed);
                        let ctx = shared.dispatch.job_ctx.load(Ordering::Relaxed) as *const ();
                        let f: JobFn = unsafe { std::mem::transmute(f_ptr) };
                        unsafe { f(ctx, tid, active) };
                        shared.done.done_count.fetch_add(1, Ordering::Release);
                    }
                }
            });
        }
        self.spawned.store(n, Ordering::Release);
    }

    fn execute<F>(&self, num_threads: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let n = num_threads.max(1).min(self.max_threads);
        if n == 1 {
            f(0, 1);
            return;
        }

        let _guard = self.dispatch_lock.lock().unwrap();
        self.ensure_workers(n);

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            total: usize,
        ) {
            let func = &*(ctx as *const F);
            func(tid, total);
        }

        self.shared.done.done_count.store(0, Ordering::Relaxed);
        self.shared
            .dispatch
            .job_fn
            .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
        self.shared
            .dispatch
            .job_ctx
            .store(&f as *const F as usize, Ordering::Relaxed);

        let prev_gen = self.shared.dispatch.state.load(Ordering::Relaxed) >> 16;
        let next_state = ((prev_gen + 1) << 16) | (n as u64 & 0xFFFF);
        if WORKER_SPIN_LIMIT.load(Ordering::Relaxed) == 0
            || self.shared.park.parked_workers.load(Ordering::SeqCst) > 0
        {
            let _g = self.shared.park.park_lock.lock().unwrap();
            self.shared.dispatch.state.store(next_state, Ordering::SeqCst);
            self.shared.park.park_cv.notify_all();
        } else {
            self.shared.dispatch.state.store(next_state, Ordering::SeqCst);
            if self.shared.park.parked_workers.load(Ordering::SeqCst) > 0 {
                let _g = self.shared.park.park_lock.lock().unwrap();
                self.shared.park.park_cv.notify_all();
            }
        }

        // Caller executes slice 0 immediately.
        f(0, n);

        // Spin-wait briefly for the `n - 1` workers to finish, then yield if any worker was preempted
        // by the OS scheduler (prevents 100ms livelock / priority inversion on macOS and reduces
        // cross-CCD coherence polling on >16-core servers).
        let target = n - 1;
        let max_caller_spins = if n > 16 { 16_384u32 } else { 65_536u32 };
        let mut spins = 0u32;
        while self.shared.done.done_count.load(Ordering::Acquire) < target {
            if spins < max_caller_spins {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

fn global_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        ThreadPool::new(cores)
    })
}

// ============================================================================
// NUMA / L3-CCD Topology Detection & Prefill Thread Budgeting
// ============================================================================

/// Detected CPU L3-cache / chiplet (CCD) topology used to cap prefill threads before
/// cross-CCD coherence, spin-barrier contention, and activation-broadcast traffic degrade
/// throughput on 64-96+ core servers (AMD Zen 5 EPYC, AWS Graviton4).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    /// Total logical CPUs visible to the process.
    pub total_cpus: usize,
    /// Number of logical CPUs sharing a single L3 cache / CCD domain.
    pub ccd_threads: usize,
    /// Number of distinct L3 / CCD domains.
    pub num_ccds: usize,
}

/// Parse a Linux sysfs CPU list string (e.g. `"0-7"`, `"0-7,96-103"`, `"0,2,4-5"`) into sorted
/// unique CPU IDs.
pub fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                if lo <= hi && (hi - lo) <= 4096 {
                    for id in lo..=hi {
                        out.push(id);
                    }
                }
            }
        } else if let Ok(id) = p.parse::<usize>() {
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Infer [`CpuTopology`] from a collection of sysfs `index3/shared_cpu_list` strings.
pub fn detect_topology_from_lists(total_cpus: usize, shared_lists: &[String]) -> CpuTopology {
    let total = total_cpus.max(1);
    let mut domains: Vec<Vec<usize>> = Vec::new();
    for raw in shared_lists {
        let list = parse_cpu_list(raw);
        if !list.is_empty() && !domains.contains(&list) {
            domains.push(list);
        }
    }
    if !domains.is_empty() {
        let num_ccds = domains.len().max(1);
        let ccd_threads = domains
            .iter()
            .map(|d| d.len())
            .min()
            .unwrap_or(total)
            .min(total)
            .max(1);
        return CpuTopology {
            total_cpus: total,
            ccd_threads,
            num_ccds,
        };
    }
    // Portable fallback when sysfs L3 info is unavailable (macOS, containers without sysfs):
    let ccd_threads = if total >= 32 { 8 } else { total };
    let num_ccds = (total + ccd_threads - 1) / ccd_threads;
    CpuTopology {
        total_cpus: total,
        ccd_threads,
        num_ccds,
    }
}

fn detect_cpu_topology_uncached() -> CpuTopology {
    let total_cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    if let Ok(val) = std::env::var("TWINDRAGON_CCD_THREADS") {
        if let Ok(ccd) = val.trim().parse::<usize>() {
            if ccd > 0 {
                let ccd_threads = ccd.min(total_cpus).max(1);
                let num_ccds = (total_cpus + ccd_threads - 1) / ccd_threads;
                return CpuTopology {
                    total_cpus,
                    ccd_threads,
                    num_ccds,
                };
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        let mut lists = Vec::new();
        for cpu in 0..total_cpus {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
            if let Ok(text) = std::fs::read_to_string(&path) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    lists.push(trimmed.to_string());
                }
            }
        }
        return detect_topology_from_lists(total_cpus, &lists);
    }

    #[cfg(not(target_os = "linux"))]
    {
        detect_topology_from_lists(total_cpus, &[])
    }
}

/// Return the cached host [`CpuTopology`] (detected once via Linux sysfs L3 shared CPU lists
/// or `TWINDRAGON_CCD_THREADS`).
#[inline]
pub fn cpu_topology() -> CpuTopology {
    static TOPO: OnceLock<CpuTopology> = OnceLock::new();
    *TOPO.get_or_init(detect_cpu_topology_uncached)
}

#[inline]
fn env_prefill_max_threads() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("TWINDRAGON_PREFILL_MAX_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
    })
}

/// Deterministic topology-aware prefill thread budget for GEMM / linear projections of shape
/// `(work_rows x cols)` across `batch_tokens` tokens.
///
/// Caps active workers to an L3/CCD-local ceiling (default 32T = 4 CCDs on 96-core Zen 5 or
/// 32T sweet-spot on 96-core Graviton4; overridable via `TWINDRAGON_PREFILL_MAX_THREADS`) and
/// enforces cache-line-aligned minimum row and MAC-per-thread floors so small projections never
/// bounce cache lines across CCDs.
pub fn prefill_effective_threads_with_topology(
    total_threads: usize,
    work_rows: usize,
    batch_tokens: usize,
    cols: usize,
    topo: CpuTopology,
    env_max_threads: Option<usize>,
) -> usize {
    let req = total_threads.max(1);
    if req <= 1 || work_rows == 0 || batch_tokens == 0 {
        return 1;
    }

    // 1) Topology / L3-CCD ceiling
    let topo_cap = if let Some(cap) = env_max_threads {
        cap.max(1)
    } else if topo.num_ccds > 1 {
        let ccd = topo.ccd_threads.max(1);
        let max_ccd_threads = ccd.saturating_mul(4).min(32).max(ccd);
        let capped = req.min(max_ccd_threads);
        if capped > ccd {
            (capped / ccd) * ccd
        } else {
            capped
        }
    } else {
        req.min(32)
    };

    // 2) Minimum row granularity floor (protects 64-row L2 blocks and 64 B output cache lines)
    let min_rows_per_t = if batch_tokens >= 64 { 32 } else { 64 };
    let row_cap = if work_rows < min_rows_per_t {
        if work_rows >= 32 && batch_tokens >= 16 {
            2
        } else {
            1
        }
    } else {
        work_rows / min_rows_per_t
    };

    // 3) Minimum compute floor per thread to amortize spin-barrier overhead
    const MIN_MACS_PER_THREAD: usize = 65_536;
    let total_macs = work_rows
        .saturating_mul(batch_tokens)
        .saturating_mul(cols.max(1));
    let mac_cap = (total_macs / MIN_MACS_PER_THREAD).max(1);

    req.min(topo_cap).min(row_cap).min(mac_cap).max(1)
}

/// Compute the L3/CCD-aware effective thread count for batched prefill GEMM/linear work on the
/// current host.
#[inline]
pub fn prefill_effective_threads(
    total_threads: usize,
    work_rows: usize,
    batch_tokens: usize,
    cols: usize,
) -> usize {
    prefill_effective_threads_with_topology(
        total_threads,
        work_rows,
        batch_tokens,
        cols,
        cpu_topology(),
        env_prefill_max_threads(),
    )
}

/// Deterministic topology-aware thread budget for memory-bound elementwise / per-token prefill
/// kernels (RMSNorm, QK-Norm+RoPE, SwiGLU, residual add, MoE reduction).
pub fn prefill_elementwise_threads_with_topology(
    total_threads: usize,
    items: usize,
    elems_per_item: usize,
    topo: CpuTopology,
    env_max_threads: Option<usize>,
) -> usize {
    let req = total_threads.max(1);
    if req <= 1 || items <= 1 {
        return 1;
    }
    let topo_cap = if let Some(cap) = env_max_threads {
        cap.max(1)
    } else if topo.num_ccds > 1 {
        let ccd = topo.ccd_threads.max(1);
        ccd.saturating_mul(2).min(16).max(ccd)
    } else {
        req.min(16)
    };
    let total_elems = items.saturating_mul(elems_per_item.max(1));
    let work_cap = (total_elems / 16_384).max(1);
    req.min(topo_cap).min(items).min(work_cap).max(1)
}

/// Compute the L3/CCD-aware effective thread count for elementwise / per-token prefill work on
/// the current host.
#[inline]
pub fn prefill_elementwise_threads(
    total_threads: usize,
    items: usize,
    elems_per_item: usize,
) -> usize {
    prefill_elementwise_threads_with_topology(
        total_threads,
        items,
        elems_per_item,
        cpu_topology(),
        env_prefill_max_threads(),
    )
}

/// Largest number of slices [`parallel_run`] executes concurrently on this host. A job that waits on
/// its own slices (an internal barrier) must not ask for more than this, or it deadlocks.
#[inline]
pub fn max_parallel_slices() -> usize {
    global_pool().max_threads
}

/// Execute `f(thread_id, num_threads)` across `num_threads` persistent workers (zero OS thread spawn).
#[inline]
pub fn parallel_run<F: Fn(usize, usize) + Sync>(num_threads: usize, f: F) {
    if num_threads <= 1 {
        f(0, 1);
        return;
    }
    let pool = global_pool();
    let cap = pool.max_threads;
    if num_threads > cap {
        // Fewer workers than requested slices: run every requested slice, striped over the workers.
        let want = num_threads;
        pool.execute(cap, |tid, total| {
            let mut v = tid;
            while v < want {
                f(v, want);
                v += total;
            }
        });
        return;
    }
    pool.execute(num_threads, f);
}

struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

/// Split `out` across up to `num_threads` persistent workers in disjoint chunks aligned to `align`.
/// Calls `f(r0, r1, out_slice)` for each non-empty `[r0, r1)` range.
#[inline]
pub fn parallel_for_mut<T: Send, F: Fn(usize, usize, &mut [T]) + Sync>(
    out: &mut [T],
    align: usize,
    num_threads: usize,
    f: F,
) {
    let len = out.len();
    if len == 0 {
        return;
    }
    let align = align.max(1);
    let total_units = (len + align - 1) / align;
    let threads = num_threads.max(1).min(total_units);
    if threads <= 1 {
        f(0, len, out);
        return;
    }
    let units_per_t = (total_units + threads - 1) / threads;
    let elems_per_t = units_per_t * align;
    let actual_threads = (len + elems_per_t - 1) / elems_per_t;
    let base_ptr = SyncMutPtr(out.as_mut_ptr());

    parallel_run(actual_threads, |t, _| {
        let r0 = t * elems_per_t;
        if r0 < len {
            let r1 = (r0 + elems_per_t).min(len);
            let slice =
                unsafe { std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(r0), r1 - r0) };
            f(r0, r1, slice);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_sysfs_cpu_list_parsing_and_topology_detection() {
        assert_eq!(parse_cpu_list("0-3"), vec![0, 1, 2, 3]);
        assert_eq!(parse_cpu_list("0-7,96-103"), vec![0, 1, 2, 3, 4, 5, 6, 7, 96, 97, 98, 99, 100, 101, 102, 103]);
        assert_eq!(parse_cpu_list("8, 10-12"), vec![8, 10, 11, 12]);

        // Simulated 96-core AMD EPYC Zen 5 (12 CCDs x 8 cores/CCD)
        let zen5_lists: Vec<String> = (0..96)
            .map(|c| {
                let ccd = c / 8;
                format!("{}-{}", ccd * 8, ccd * 8 + 7)
            })
            .collect();
        let zen5_topo = detect_topology_from_lists(96, &zen5_lists);
        assert_eq!(
            zen5_topo,
            CpuTopology {
                total_cpus: 96,
                ccd_threads: 8,
                num_ccds: 12,
            }
        );

        // Simulated 96-core AWS Graviton4 (unified LLC domain 0-95)
        let grav4_lists = vec!["0-95".to_string(); 96];
        let grav4_topo = detect_topology_from_lists(96, &grav4_lists);
        assert_eq!(
            grav4_topo,
            CpuTopology {
                total_cpus: 96,
                ccd_threads: 96,
                num_ccds: 1,
            }
        );
    }

    #[test]
    fn verify_prefill_effective_threads_zen5_96c_and_graviton4_96c() {
        let zen5 = CpuTopology {
            total_cpus: 96,
            ccd_threads: 8,
            num_ccds: 12,
        };
        let grav4 = CpuTopology {
            total_cpus: 96,
            ccd_threads: 96,
            num_ccds: 1,
        };
        let small4 = CpuTopology {
            total_cpus: 4,
            ccd_threads: 4,
            num_ccds: 1,
        };

        // 96-core Zen 5: capped to 32T (4 CCDs x 8T) for large MLP/QKV projections -> eliminates >32T cliff
        assert_eq!(prefill_effective_threads_with_topology(96, 4096, 128, 4096, zen5, None), 32);
        assert_eq!(prefill_effective_threads_with_topology(64, 4096, 128, 4096, zen5, None), 32);
        // Whole-CCD alignment when crossing >1 CCD (e.g. 28T -> 24T = 3 full CCDs)
        assert_eq!(prefill_effective_threads_with_topology(28, 4096, 128, 4096, zen5, None), 24);
        assert_eq!(prefill_effective_threads_with_topology(16, 4096, 128, 4096, zen5, None), 16);
        assert_eq!(prefill_effective_threads_with_topology(8, 4096, 128, 4096, zen5, None), 8);

        // Small GQA k_proj/v_proj (512 rows, B=32): capped by row floor (512 / 64 = 8T = 1 single CCD!)
        assert_eq!(prefill_effective_threads_with_topology(96, 512, 32, 4096, zen5, None), 8);
        // Tiny matrix (16 rows, B=8): stays single-threaded (0 cross-CCD barrier overhead!)
        assert_eq!(prefill_effective_threads_with_topology(96, 16, 8, 256, zen5, None), 1);

        // 96-core Graviton4: capped to 32T sweet-spot on large layers, respects row floor on small layers
        assert_eq!(prefill_effective_threads_with_topology(96, 4096, 128, 4096, grav4, None), 32);
        assert_eq!(prefill_effective_threads_with_topology(96, 512, 32, 4096, grav4, None), 8);
        assert_eq!(prefill_effective_threads_with_topology(32, 4096, 128, 4096, grav4, None), 32);

        // Env override TWINDRAGON_PREFILL_MAX_THREADS respected
        assert_eq!(prefill_effective_threads_with_topology(96, 4096, 128, 4096, zen5, Some(48)), 48);
        assert_eq!(prefill_effective_threads_with_topology(96, 4096, 128, 4096, grav4, Some(16)), 16);

        // Small 4-core host: uses all 4 cores on real layers
        assert_eq!(prefill_effective_threads_with_topology(4, 512, 32, 512, small4, None), 4);
        assert_eq!(prefill_effective_threads_with_topology(1, 512, 32, 512, small4, None), 1);

        // Elementwise ops stay within <= 2 CCDs (16T) and scale with memory footprint
        assert_eq!(prefill_elementwise_threads_with_topology(96, 64, 2048, zen5, None), 8);
        assert_eq!(prefill_elementwise_threads_with_topology(96, 256, 4096, zen5, None), 16);
        assert_eq!(prefill_elementwise_threads_with_topology(96, 8, 512, grav4, None), 1);
    }
}
