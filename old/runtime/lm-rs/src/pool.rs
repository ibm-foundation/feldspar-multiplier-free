//! A fork-join pool for splitting one coded GEMV across cores.
//!
//! THE CONTRACT, which is the whole reason this is safe: `fc_gemv_rows`
//! only READS the prepared kernel state, writes `acc` strictly inside
//! `[r0, r1)`, and keeps every mutable working buffer in the `scratch`
//! the caller hands it. So N threads may share one context provided the
//! ranges are disjoint and each has its own scratch. Both conditions are
//! established here and nowhere else.
//!
//! The consequence is the property worth having: **thread count changes
//! how long a GEMV takes and never what it computes.** Each row is
//! accumulated by exactly one thread in exactly the order the
//! single-threaded path would use, so results are bit-identical for any
//! thread count — the same contract the kernel choice already has, and
//! `test_threads.sh` checks it the same way.
//!
//! Threads are spawned once and parked on a condvar. Spawning per GEMV
//! would cost more than the work: a decode step issues thousands of them.
//!
//! TWO barrier implementations, selected once at Pool::new:
//!  - LEGACY (default): a single shared condvar the caller notify_all's
//!    every dispatch, and every worker re-locks one shared mutex to read
//!    the job. MEASURED at ~205 us/dispatch (job 1442627) = ~53% of the
//!    decode wall — a full condvar sleep->wake round-trip per dispatch,
//!    plus 32-way mutex contention. This is the decode bottleneck.
//!  - LOCK-FREE (FC_POOL_LOCKFREE=1): each worker spins on its OWN
//!    cache-line-isolated generation word (no shared-line coherence
//!    storm — that storm is why a global spin was measured 2.8x WORSE,
//!    job 1442453), reads the job through an atomic pointer (no mutex),
//!    and falls back to thread::park() only after a bounded spin. The
//!    caller publishes the job, bumps each worker's word, and unpark()s
//!    only the workers that actually parked. Back-to-back dispatches (the
//!    intra-layer GEMV bursts) are caught by the spin with zero syscalls;
//!    genuine idle gaps still sleep. Bit-exactness is untouched — only
//!    the wakeup/handoff mechanism changes, never the row slicing or
//!    accumulation order.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::ffi::{fc_gemv_rows, FcKctx};

/// Raw pointers crossing to workers. Send is asserted, not derived, so
/// the justification lives next to the assertion: `ctx` and `x` are read
/// concurrently (kernel state is const during a call), `acc` is written
/// only within a thread's own disjoint row range, and each thread indexes
/// a distinct slice of `scratch`.
#[derive(Clone, Copy)]
struct Job {
    ctx: *mut FcKctx,
    x: *const i32,
    acc: *mut i64,
    rows: u32,
    nthreads: usize,
    scratch: *mut u8,
    stride: usize,
}
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// Cache-line padding so per-worker signal words never share a line (false
/// sharing between two workers' words would recreate the very coherence
/// contention the lock-free path exists to avoid).
#[repr(align(128))]
struct Padded<T>(T);

struct Shared {
    state: Mutex<State>,
    have_job: Condvar,
    done: Condvar,
    remaining: AtomicUsize,
    // Lock-free mirrors for the spin phase of the LEGACY barrier
    // (published AFTER the mutex-guarded fields they mirror; Acquire
    // pairs with the Release stores).
    generation_a: AtomicU64,
    stop_a: AtomicBool,
    // --- lock-free path (FC_POOL_LOCKFREE) ---
    // One generation word per worker index (index 0 = caller, unused).
    // Each worker spins on ITS OWN word: no shared line, so no coherence
    // storm. Sized `threads` at construction.
    go: Vec<Padded<AtomicU64>>,
    // Per-worker "I am parked" flag: the caller unpark()s a worker only
    // when it set this, so back-to-back dispatches pay no syscall.
    parked: Vec<Padded<AtomicBool>>,
    // The current job, published lock-free; workers read it after they
    // see their `go` word advance. Held alive by the submitting call
    // until every worker reports done (same discipline as the raw ptrs).
    job_ptr: AtomicPtr<JobKind>,
    // Caller-park backstop (oversubscription safety): after a bounded
    // done-spin the caller PARKS instead of burning a core the workers
    // need (the contended-node t48 regression, job 1442749). The LAST
    // worker to decrement `remaining` unparks it. Same SeqCst Dekker
    // handshake as the worker side (caller writes caller_parked + reads
    // remaining; last worker writes remaining + reads caller_parked).
    caller_parked: AtomicBool,
    // The caller's thread handle, published before it parks so the last
    // worker can unpark it. Locked only on the park path (rare); the
    // fast path where the caller's spin catches `remaining==0` never
    // touches it.
    caller: Mutex<Option<std::thread::Thread>>,
}

/* Spin-then-yield-then-sleep barrier (LEGACY path; pattern from Daniel
 * Weidele's fg_mt.c, re-derived for this pool; his measured lessons
 * carried over): spin briefly — back-to-back GEMV dispatches arrive
 * within microseconds, and sleeping between them pays a wake per
 * dispatch — then a SHORT yield ladder that does NOT reset the spin
 * counter (his first version burned 6M spins/core on the multiplicative
 * form), then the condvar sleep. Budgets are runtime knobs
 * (FC_POOL_SPIN / FC_POOL_YIELD, read once) so arms A/B without
 * rebuilds; 0/0 = the pre-change condvar-only behavior.
 *
 * MEASURED VERDICT (2026-08-24, job 1105796; re-confirmed 2026-09-06,
 * job 1442453 spin=20000 -> 2.57 vs 7.18 tok/s baseline): nonzero spin
 * on the SHARED generation_a word is net-NEGATIVE — 32 workers reading
 * one line in a tight loop stall the caller's release store on it.
 * DEFAULTS ARE 0/0. The lock-free path solves this structurally with
 * per-worker words; the legacy spin knobs stay only for the record. */
fn spin_budget() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_POOL_SPIN").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(0))
}
fn yield_budget() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_POOL_YIELD").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(0))
}

/// Lock-free path selection (read once). Default ON since 2026-09-06:
/// measured to dominate the legacy condvar barrier at EVERY thread count
/// on a dedicated node (bit-exact throughout, job 1444942) — t32
/// 7.18->9.49, t48 7.13->11.92, t64 6.61->12.51, t96 5.54->6.20; best
/// 12.51 tok/s = 1.74x, and it SCALES past 32 where legacy is flat. The
/// spin/yield/park ladder + caller-park backstop make it degrade
/// gracefully under contention (yield hands the core to competitors on a
/// shared node; the OS does the load-sensing). Opt OUT with
/// FC_POOL_LOCKFREE=0 (the legacy condvar barrier) if a truly contended
/// shared node ever behaves worse — that case is not empirically
/// reproduced (exclusive-node measurement only), so the opt-out stays.
fn lockfree() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_POOL_LOCKFREE").map(|s| s != "0").unwrap_or(true))
}
/// Wait-ladder budgets (worker AND caller share the same shape). The
/// ladder is spin -> yield -> park, and it is load-adaptive WITHOUT a
/// static core-count guess:
///   phase 1 (0..FAST): pure spin_loop — catches the intra-layer
///     back-to-back dispatch bursts (dispatches arrive us apart) with
///     ZERO syscalls, which is what preserves dedicated-node speed.
///   phase 2 (FAST..FAST+YIELD): spin + yield_now — for the longer
///     waits (ms-scale serial gaps norm/rotor between GEMV bursts).
///     yield is near-free on a dedicated node (nothing else runnable)
///     but hands the core to a competitor on a CONTENDED node, so the
///     OS scheduler does the load-sensing for us — no burning a core
///     other jobs need (the contended-node t48 regression class).
///   phase 3 (>=FAST+YIELD): park — stop burning entirely on genuine
///     idle; woken by the peer's unpark.
/// FAST is generous (32k ~ tens of us) so an intra-burst wait never
/// parks mid-burst (the 8k budget did, costing dedicated 11.84->9.97).
fn lf_fast_spin() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_POOL_LF_SPIN").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(32_000))
}
fn lf_yield_span() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_POOL_LF_YIELD").ok()
        .and_then(|s| s.parse().ok()).unwrap_or(64_000))
}

/// A generic row-range job: workers call `f(thread_idx, r0, r1)` on
/// their proportional slice. The pointer is only dereferenced between
/// the generation bump and the done-notify, while the submitting
/// `run_custom` call keeps the borrow alive — same discipline as Job's
/// raw pointers.
#[derive(Clone, Copy)]
struct Custom {
    f: *const (dyn Fn(usize, u32, u32) + Sync),
    rows: u32,
    nthreads: usize,
}
unsafe impl Send for Custom {}
unsafe impl Sync for Custom {}

#[derive(Clone, Copy)]
enum JobKind {
    Gemv(Job),
    Custom(Custom),
}

/// Run the body of one job for worker index `i`. Shared by both barrier
/// paths so the actual work — and its bit-exact row slicing — is
/// identical regardless of how the worker was woken.
#[inline]
fn run_job(job: &JobKind, i: usize) {
    match job {
        JobKind::Gemv(j) => {
            let (r0, r1) = slice_of(j.rows, i, j.nthreads);
            if r1 > r0 {
                // SAFETY: disjoint row range, own scratch slice, read-only
                // shared state. See the module note.
                unsafe {
                    fc_gemv_rows(
                        j.ctx, j.x, j.acc, r0, r1,
                        j.scratch.add(i * j.stride) as *mut _,
                    );
                }
            }
        }
        JobKind::Custom(c) => {
            // c.nthreads is the EFFECTIVE worker count (capped at rows).
            // Workers beyond it idle but still report done so the barrier
            // completes.
            let (r0, r1) = if i < c.nthreads {
                slice_of(c.rows, i, c.nthreads)
            } else { (0, 0) };
            if r1 > r0 {
                // SAFETY: borrow held by the submitting call until every
                // worker reports done; disjoint range.
                unsafe { (&*c.f)(i, r0, r1) }
            }
        }
    }
}

struct State {
    job: Option<JobKind>,
    generation: u64,
    stop: bool,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    threads: usize,
    scratch: Vec<u8>,
    stride: usize,
    lockfree: bool,
    // Reused across dispatches: the job the caller published this round,
    // kept alive on the caller's stack frame by pinning it here for the
    // duration of the barrier. Only the lock-free path uses it.
    cur_job: Box<JobKind>,
}

/// Pin the calling thread to one logical core (Linux only; no-op
/// elsewhere and unless FC_POOL_PIN=1). Pinning changes only WHERE a
/// thread runs, never the row-slicing or accumulation order.
fn pool_pin() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FC_POOL_PIN").map(|s| s == "1").unwrap_or(false))
}

#[cfg(target_os = "linux")]
fn pin_to_core(core: usize) {
    if !pool_pin() { return; }
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    }
    // 1024-bit cpu_set_t (kernel ABI); set exactly the target bit.
    let mut mask = [0u64; 16];
    if core / 64 >= mask.len() { return; }
    mask[core / 64] = 1u64 << (core % 64);
    // SAFETY: pid 0 = current thread; mask is a valid 128-byte buffer.
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()); }
}
#[cfg(not(target_os = "linux"))]
fn pin_to_core(_core: usize) {}

fn slice_of(rows: u32, i: usize, n: usize) -> (u32, u32) {
    let a = (rows as u64 * i as u64 / n as u64) as u32;
    let b = (rows as u64 * (i as u64 + 1) / n as u64) as u32;
    (a, b)
}

impl Pool {
    /// `threads` total workers including the calling thread; `stride` is
    /// the per-thread scratch size (the max over every matrix).
    pub fn new(threads: usize, stride: usize) -> Pool {
        let threads = threads.max(1);
        let lf = lockfree();
        let mut go = Vec::with_capacity(threads);
        let mut parked = Vec::with_capacity(threads);
        for _ in 0..threads {
            go.push(Padded(AtomicU64::new(0)));
            parked.push(Padded(AtomicBool::new(false)));
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                job: None,
                generation: 0,
                stop: false,
            }),
            have_job: Condvar::new(),
            done: Condvar::new(),
            remaining: AtomicUsize::new(0),
            generation_a: AtomicU64::new(0),
            stop_a: AtomicBool::new(false),
            go,
            parked,
            job_ptr: AtomicPtr::new(std::ptr::null_mut()),
            caller_parked: AtomicBool::new(false),
            caller: Mutex::new(None),
        });
        let scratch = vec![0u8; stride * threads];
        pin_to_core(0);           // the calling thread runs slice 0
        let mut workers = Vec::new();
        // Worker i handles slice i; the CALLING thread takes slice 0, so
        // no core sits idle waiting for the others.
        for i in 1..threads {
            let sh = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                pin_to_core(i);   // worker i -> core i (NUMA-deterministic)
                if lf {
                    worker_loop_lockfree(&sh, i);
                } else {
                    worker_loop_legacy(&sh, i);
                }
            }));
        }
        Pool {
            shared,
            workers,
            threads,
            scratch,
            stride,
            lockfree: lf,
            cur_job: Box::new(JobKind::Custom(Custom {
                f: std::ptr::null::<fn(usize, u32, u32)>() as *const (dyn Fn(usize, u32, u32) + Sync),
                rows: 0,
                nthreads: 0,
            })),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Per-thread scratch this pool was built for. A rebind to a kernel
    /// wanting more must rebuild the pool, not reuse it.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Publish `job` to all workers and run slice 0 on the caller, then
    /// wait for every worker to report done. Shared by gemv/run_custom.
    /// `eff_note` is only used for the Custom nthreads bookkeeping the
    /// caller already put in the JobKind.
    fn dispatch(&mut self, job: JobKind, rows: u32, eff: usize) {
        if self.lockfree {
            self.dispatch_lockfree(job, rows, eff);
        } else {
            self.dispatch_legacy(job, rows, eff);
        }
    }

    fn dispatch_legacy(&mut self, job: JobKind, rows: u32, eff: usize) {
        self.shared.remaining.store(self.threads - 1, Ordering::Release);
        {
            let mut st = self.shared.state.lock().unwrap();
            st.job = Some(job);
            st.generation += 1;
            self.shared.generation_a.store(st.generation, Ordering::Release);
            self.shared.have_job.notify_all();
        }
        // This thread takes slice 0 rather than idling.
        run_job(&job, 0);
        let _ = (rows, eff);
        // Caller-side barrier: spin then yield on the atomic before the
        // condvar sleep.
        let mut sp = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if sp < spin_budget() {
                std::hint::spin_loop();
            } else if sp < spin_budget() + yield_budget() {
                std::thread::yield_now();
            } else {
                break;
            }
            sp += 1;
        }
        let mut st = self.shared.state.lock().unwrap();
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            st = self.shared.done.wait(st).unwrap();
        }
    }

    fn dispatch_lockfree(&mut self, job: JobKind, rows: u32, eff: usize) {
        let _ = (rows, eff);
        // Publish the job where workers can read it without a lock. The
        // Box lives in the Pool, so the pointer stays valid across this
        // call; we overwrite its contents each dispatch.
        *self.cur_job = job;
        let jp: *mut JobKind = &mut *self.cur_job;
        self.shared.remaining.store(self.threads - 1, Ordering::Release);
        self.shared.job_ptr.store(jp, Ordering::Release);
        // Bump each worker's own generation word (Release publishes the
        // job_ptr and remaining stores above), then wake only workers
        // that actually parked — a spinning worker sees the store with no
        // syscall.
        let gen = self.shared.generation_a.fetch_add(1, Ordering::AcqRel) + 1;
        // SeqCst on the go-store / parked-load pair (and its worker-side
        // mirror) is LOAD-BEARING: they form a Dekker handshake (caller
        // writes go + reads parked; worker writes parked + reads go).
        // With only Release/Acquire the caller could read a stale
        // parked=false, skip the unpark, and a just-parked worker would
        // sleep through the dispatch forever. SeqCst's total order
        // guarantees at least one side observes the other.
        for i in 1..self.threads {
            self.shared.go[i].0.store(gen, Ordering::SeqCst);
        }
        for i in 1..self.threads {
            if self.shared.parked[i].0.load(Ordering::SeqCst) {
                self.workers[i - 1].thread().unpark();
            }
        }
        // Caller runs slice 0.
        run_job(&job, 0);
        // Caller-side barrier: bounded spin on the atomic counter (no
        // mutex), then PARK — woken by the last worker. Spinning catches
        // fast workers with zero syscalls on a dedicated node; parking
        // stops the caller burning a core the workers need under
        // oversubscription (the contended-node regression). The
        // caller_parked/remaining pair is a SeqCst Dekker handshake with
        // the last worker's fetch_sub/caller_parked-load — same litmus,
        // same fix as the worker side (Wry's review).
        let fast = lf_fast_spin();
        let yield_end = fast.saturating_add(lf_yield_span());
        let mut sp = 0u32;
        loop {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                break;
            }
            if sp < fast {
                std::hint::spin_loop();
                sp += 1;
            } else if sp < yield_end {
                std::thread::yield_now();
                sp += 1;
            } else {
                // Publish our handle, announce parked, RE-CHECK, then park.
                *self.shared.caller.lock().unwrap() = Some(std::thread::current());
                self.shared.caller_parked.store(true, Ordering::SeqCst);
                if self.shared.remaining.load(Ordering::SeqCst) != 0 {
                    std::thread::park();
                }
                self.shared.caller_parked.store(false, Ordering::SeqCst);
                // park() may return spuriously; the loop re-checks.
            }
        }
        // Retire the job pointer so a late/buggy read can't see stale work.
        self.shared.job_ptr.store(std::ptr::null_mut(), Ordering::Release);
    }

    /// Run one GEMV across the pool. Returns false if it declined (single
    /// thread), so the caller can take the plain path.
    pub fn gemv(&mut self, ctx: *mut FcKctx, x: &[i32], acc: &mut [i64], rows: u32) -> bool {
        if self.threads <= 1 || rows < self.threads as u32 {
            return false;
        }
        let job = Job {
            ctx,
            x: x.as_ptr(),
            acc: acc.as_mut_ptr(),
            rows,
            nthreads: self.threads,
            scratch: self.scratch.as_mut_ptr(),
            stride: self.stride,
        };
        self.dispatch(JobKind::Gemv(job), rows, self.threads);
        true
    }

    /// Run a generic row-range job across the pool: `f(thread_idx, r0,
    /// r1)` on proportional slices, calling thread takes slice 0.
    /// Returns false if declined (single thread or too few rows) so the
    /// caller can take its plain path. The borrow of `f` outlives the
    /// job by protocol: this call returns only after every worker has
    /// reported done.
    pub fn run_custom(&mut self, rows: u32, f: &(dyn Fn(usize, u32, u32) + Sync)) -> bool {
        // Cap effective parallelism at `rows` instead of DECLINING when
        // rows < threads: the decline silently ran the 40-head attention
        // SEQUENTIALLY on any pool wider than 40 (the t48 decode collapse,
        // job 1439426). Now eff = min(threads, rows) workers do the work;
        // the rest idle but still report done, so the barrier is unchanged.
        if self.threads <= 1 || rows < 2 {
            return false;
        }
        let eff = (self.threads as u32).min(rows) as usize;
        // SAFETY of the lifetime erasure: the pointer is dereferenced
        // only between publication and the last worker's done-report, and
        // this function does not return until that report — the borrow of
        // `f` strictly outlives every use.
        let f_erased: *const (dyn Fn(usize, u32, u32) + Sync) = unsafe {
            std::mem::transmute::<
                &(dyn Fn(usize, u32, u32) + Sync),
                &'static (dyn Fn(usize, u32, u32) + Sync),
            >(f)
        };
        let c = Custom { f: f_erased, rows, nthreads: eff };
        self.dispatch(JobKind::Custom(c), rows, eff);
        true
    }
}

/// LEGACY worker loop: shared condvar + shared job mutex. See module note.
fn worker_loop_legacy(sh: &Arc<Shared>, i: usize) {
    let mut seen = 0u64;
    loop {
        // Barrier phase 1+2: spin then yield on the lock-free mirrors;
        // falls through to the condvar sleep only when the next dispatch
        // is not imminent. (counter deliberately NOT named `i`.)
        let mut sp = 0u32;
        while sh.generation_a.load(Ordering::Acquire) == seen
            && !sh.stop_a.load(Ordering::Acquire)
        {
            if sp < spin_budget() {
                std::hint::spin_loop();
            } else if sp < spin_budget() + yield_budget() {
                std::thread::yield_now();
            } else {
                break;
            }
            sp += 1;
        }
        let job = {
            let mut st = sh.state.lock().unwrap();
            while !st.stop && st.generation == seen {
                st = sh.have_job.wait(st).unwrap();
            }
            if st.stop {
                return;
            }
            seen = st.generation;
            st.job
        };
        if let Some(j) = job {
            run_job(&j, i);
        }
        if sh.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = sh.state.lock().unwrap();
            sh.done.notify_all();
        }
    }
}

/// LOCK-FREE worker loop: each worker spins on its OWN generation word,
/// reads the job through the atomic pointer, and parks only after a
/// bounded spin. No shared mutex, no shared spin line — the structural
/// fix for the ~205 us/dispatch condvar barrier (job 1442627).
fn worker_loop_lockfree(sh: &Arc<Shared>, i: usize) {
    let mut seen = 0u64;
    let fast = lf_fast_spin();
    let yield_end = fast.saturating_add(lf_yield_span());
    loop {
        // Wait for this worker's own generation word to advance.
        let mut sp = 0u32;
        loop {
            if sh.stop_a.load(Ordering::Acquire) {
                return;
            }
            if sh.go[i].0.load(Ordering::Acquire) != seen {
                break;
            }
            if sp < fast {
                std::hint::spin_loop();
                sp += 1;
            } else if sp < yield_end {
                std::thread::yield_now();
                sp += 1;
            } else {
                // Announce we are about to park, then RE-CHECK before
                // parking. This is the WORKER half of the Dekker handshake
                // and BOTH ops MUST be SeqCst (Wry's review, 2026-09-06):
                // parked.store(Release) + go.load(Acquire) is the store-
                // buffer litmus — x86-TSO reorders StoreLoad, so the
                // worker could read a stale go (skip the wakeup) while the
                // caller reads a stale parked=false (skip the unpark),
                // parking the worker forever and hanging the dispatch. The
                // caller's SeqCst alone cannot forbid it; only both sides
                // in the single SeqCst total order do.
                sh.parked[i].0.store(true, Ordering::SeqCst);
                if sh.go[i].0.load(Ordering::SeqCst) == seen
                    && !sh.stop_a.load(Ordering::Acquire)
                {
                    std::thread::park();
                }
                sh.parked[i].0.store(false, Ordering::Release);
                // park() can return spuriously; loop re-checks the word.
            }
        }
        if sh.stop_a.load(Ordering::Acquire) {
            return;
        }
        seen = sh.go[i].0.load(Ordering::Acquire);
        // Read the published job. Acquire pairs with the caller's Release
        // store of job_ptr, which happened-before the go-word bump.
        let jp = sh.job_ptr.load(Ordering::Acquire);
        if !jp.is_null() {
            // SAFETY: the submitting dispatch keeps *jp alive until
            // remaining hits 0, which is strictly after our fetch_sub.
            let job = unsafe { *jp };
            run_job(&job, i);
        }
        // SeqCst so the last worker's caller_parked-load pairs with the
        // caller's caller_parked-store in one total order (Dekker: either
        // the caller's remaining-load saw 0 and it never parked, or this
        // load sees parked=true and we unpark it — no lost wakeup).
        if sh.remaining.fetch_sub(1, Ordering::SeqCst) == 1
            && sh.caller_parked.load(Ordering::SeqCst)
        {
            // Bind the clone and drop the guard BEFORE unpark (Wry's nit):
            // the if-let scrutinee temporary would otherwise hold the lock
            // across unpark(). unpark never blocks, but this keeps the
            // "mutex touched only on the slow path, never held across a
            // call" invariant exactly true.
            let t = sh.caller.lock().unwrap().clone();
            if let Some(t) = t {
                t.unpark();
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap();
            st.stop = true;
            self.shared.stop_a.store(true, Ordering::Release);
            self.shared.have_job.notify_all();
        }
        // Lock-free workers may be parked; wake them so they see stop.
        if self.lockfree {
            for w in &self.workers {
                w.thread().unpark();
            }
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Thread count: FC_THREADS, else one per available core, capped at 16.
/// Capped because the coded GEMVs in an LM decode step are small enough
/// that beyond a point the fork-join barrier costs more than the rows
/// saved; the cap is a default, not a limit, and FC_THREADS overrides it.
pub fn want_threads() -> usize {
    if let Ok(v) = std::env::var("FC_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.max(1);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1)
}
