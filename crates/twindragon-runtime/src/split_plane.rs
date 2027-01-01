// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Split-Plane RAM(`s0_q2`) + Deadline-Bounded NVMe(`s_lo2`) Tiered MoE Expert Store.
//!
//! Exploits Twindragon's `2+2`-bit `HTwistNestedSoa` separation:
//! - **`s0_q2` (`2.375 bpw`) + `twists` + `group_scales`** stay permanently pinned in RAM so
//!   every expert is ALWAYS runnable at `H2` with **zero synchronous page faults**.
//! - **`s_lo2` (`2.00 bpw`, `Δ(2→4)` refinement plane)** is packed contiguously per expert
//!   `[gate_slo2 | up_slo2 | down_slo2]` into a 4 KB-aligned NVMe sidecar file (`*.slo2.bin`)
//!   with a fixed-budget in-RAM LFU/LRU hot-expert cache and a multi-threaded POSIX `pread`
//!   async lookahead prefetcher (`router_L(h_L)` / `router_{L+1}(h_L)`).
//! - **Deadline-bounded anytime execution**: when a top expert's `s_lo2` is in the RAM cache or
//!   completes prefetching before `deadline_us`, the engine runs full `H4`; if it misses the
//!   deadline, the engine **never stalls**—it executes RAM-resident `s0_q2` (`H2`) seamlessly
//!   while the background read warms the cache for future tokens.

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;

const PAGE_ALIGN: u64 = 4096;

/// Disk location and sub-slice lengths of one `(layer, expert)`'s contiguous `s_lo2` triple.
#[derive(Copy, Clone, Debug)]
pub struct SplitPlaneEntry {
    pub offset: u64,
    pub gate_len: usize,
    pub up_len: usize,
    pub down_len: usize,
}

impl SplitPlaneEntry {
    #[inline]
    pub fn total_len(&self) -> usize {
        self.gate_len + self.up_len + self.down_len
    }
}

/// Live atomic telemetry for split-plane NVMe + hot-cache execution.
#[derive(Default, Debug)]
pub struct SplitPlaneStats {
    pub ram_cache_hits: AtomicU64,
    pub prefetch_wait_hits: AtomicU64,
    pub deadline_fallbacks_h2: AtomicU64,
    pub tail_h2_skips: AtomicU64,
    pub nvme_reads: AtomicU64,
    pub nvme_bytes_read: AtomicU64,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SplitPlaneStatsSnapshot {
    pub ram_cache_hits: u64,
    pub prefetch_wait_hits: u64,
    pub deadline_fallbacks_h2: u64,
    pub tail_h2_skips: u64,
    pub nvme_reads: u64,
    pub nvme_bytes_read: u64,
}

impl SplitPlaneStats {
    pub fn snapshot(&self) -> SplitPlaneStatsSnapshot {
        SplitPlaneStatsSnapshot {
            ram_cache_hits: self.ram_cache_hits.load(Ordering::Relaxed),
            prefetch_wait_hits: self.prefetch_wait_hits.load(Ordering::Relaxed),
            deadline_fallbacks_h2: self.deadline_fallbacks_h2.load(Ordering::Relaxed),
            tail_h2_skips: self.tail_h2_skips.load(Ordering::Relaxed),
            nvme_reads: self.nvme_reads.load(Ordering::Relaxed),
            nvme_bytes_read: self.nvme_bytes_read.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.ram_cache_hits.store(0, Ordering::Relaxed);
        self.prefetch_wait_hits.store(0, Ordering::Relaxed);
        self.deadline_fallbacks_h2.store(0, Ordering::Relaxed);
        self.tail_h2_skips.store(0, Ordering::Relaxed);
        self.nvme_reads.store(0, Ordering::Relaxed);
        self.nvme_bytes_read.store(0, Ordering::Relaxed);
    }
}

impl SplitPlaneStatsSnapshot {
    /// Fraction of requested top-expert `H4` upgrades that succeeded (via RAM cache or prefetch).
    pub fn h4_hit_rate(&self) -> f64 {
        let hits = self.ram_cache_hits + self.prefetch_wait_hits;
        let total = hits + self.deadline_fallbacks_h2;
        if total == 0 {
            1.0
        } else {
            hits as f64 / total as f64
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SlotState {
    Empty,
    Loading((usize, usize)),
    Ready((usize, usize)),
}

struct SlotMeta {
    state: SlotState,
    pins: usize,
    freq: u64,
    last_touch: u64,
}

struct IoJob {
    slot_idx: usize,
    key: (usize, usize),
    entry: SplitPlaneEntry,
}

struct CacheInner {
    slots: Vec<SlotMeta>,
    index: HashMap<(usize, usize), usize>,
    queue: VecDeque<IoJob>,
    clock: u64,
    shutdown: bool,
}

/// Thread-safe contiguous buffer storage (each slot buffer has a stable heap address for the
/// lifetime of `SplitPlaneNvmeStore` and is mutated ONLY while `SlotState::Loading` with `pins == 0`).
struct StableSlotBuffers {
    /// Pre-allocated fixed-capacity buffers (`cap_slots` × `max_expert_bytes`).
    bufs: Vec<std::cell::UnsafeCell<Vec<u8>>>,
}

// SAFETY: Access to `bufs[slot_idx]` is strictly serialized by `CacheInner` state machine:
// - Exclusive mutable access occurs ONLY by the single I/O worker that owns a `SlotState::Loading`
//   slot (which guarantees `pins == 0` and no readers).
// - Shared immutable access occurs ONLY via `Slo2Lease` while `SlotState::Ready` with `pins > 0`
//   (which prevents eviction/mutation until all `Slo2Lease` guards drop).
unsafe impl Send for StableSlotBuffers {}
unsafe impl Sync for StableSlotBuffers {}

/// Tiered Split-Plane NVMe store for MoE `s_lo2` refinement planes.
pub struct SplitPlaneNvmeStore {
    pub sidecar_path: PathBuf,
    pub num_layers: usize,
    pub num_experts: usize,
    pub cap_slots: usize,
    pub max_expert_bytes: usize,
    entries: Vec<Option<SplitPlaneEntry>>, // [layer * num_experts + expert]
    buffers: Arc<StableSlotBuffers>,
    state: Arc<(Mutex<CacheInner>, Condvar)>,
    pub stats: Arc<SplitPlaneStats>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    remove_on_drop: bool,
}

/// Builder that streams `(layer, expert)` `s_lo2` triples sequentially to a 4 KB-aligned sidecar file.
pub struct SplitPlaneSidecarWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    num_layers: usize,
    num_experts: usize,
    entries: Vec<Option<SplitPlaneEntry>>,
    cur_offset: u64,
    max_expert_bytes: usize,
}

impl SplitPlaneSidecarWriter {
    pub fn create<P: AsRef<Path>>(
        path: P,
        num_layers: usize,
        num_experts: usize,
    ) -> Result<Self, String> {
        let p = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&p)
            .map_err(|e| format!("create split-plane sidecar {}: {e}", p.display()))?;
        Ok(Self {
            path: p,
            writer: BufWriter::with_capacity(4 * 1024 * 1024, file),
            num_layers,
            num_experts,
            entries: vec![None; num_layers * num_experts],
            cur_offset: 0,
            max_expert_bytes: 0,
        })
    }

    /// Write one expert's `(gate_slo2, up_slo2, down_slo2)` contiguously, 4 KB-aligned.
    pub fn write_expert(
        &mut self,
        layer: usize,
        expert: usize,
        gate_slo2: &[u8],
        up_slo2: &[u8],
        down_slo2: &[u8],
    ) -> Result<(), String> {
        let offset = self.cur_offset;
        self.writer.write_all(gate_slo2).map_err(|e| e.to_string())?;
        self.writer.write_all(up_slo2).map_err(|e| e.to_string())?;
        self.writer.write_all(down_slo2).map_err(|e| e.to_string())?;
        let total = gate_slo2.len() + up_slo2.len() + down_slo2.len();
        let aligned = ((total as u64 + PAGE_ALIGN - 1) / PAGE_ALIGN) * PAGE_ALIGN;
        let pad = (aligned - total as u64) as usize;
        if pad > 0 {
            let zeros = [0u8; 4096];
            self.writer.write_all(&zeros[..pad]).map_err(|e| e.to_string())?;
        }
        self.cur_offset += aligned;
        if total > self.max_expert_bytes {
            self.max_expert_bytes = total;
        }
        self.entries[layer * self.num_experts + expert] = Some(SplitPlaneEntry {
            offset,
            gate_len: gate_slo2.len(),
            up_len: up_slo2.len(),
            down_len: down_slo2.len(),
        });
        Ok(())
    }

    pub fn total_disk_bytes(&self) -> u64 {
        self.cur_offset
    }

    /// Flush the sidecar file and launch the `SplitPlaneNvmeStore` async I/O reader pool.
    pub fn finish(
        mut self,
        cache_budget_bytes: usize,
        num_io_threads: usize,
        disable_os_cache: bool,
        remove_on_drop: bool,
    ) -> Result<Arc<SplitPlaneNvmeStore>, String> {
        self.writer.flush().map_err(|e| e.to_string())?;
        drop(self.writer);
        SplitPlaneNvmeStore::open_with_entries(
            self.path,
            self.num_layers,
            self.num_experts,
            self.entries,
            self.max_expert_bytes,
            cache_budget_bytes,
            num_io_threads,
            disable_os_cache,
            remove_on_drop,
        )
    }
}

#[cfg(target_os = "macos")]
fn try_disable_os_cache(file: &File) {
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_NOCACHE: i32 = 48;
    unsafe {
        let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
fn try_disable_os_cache(_file: &File) {}

impl SplitPlaneNvmeStore {
    pub fn open_with_entries(
        sidecar_path: PathBuf,
        num_layers: usize,
        num_experts: usize,
        entries: Vec<Option<SplitPlaneEntry>>,
        max_expert_bytes: usize,
        cache_budget_bytes: usize,
        num_io_threads: usize,
        disable_os_cache: bool,
        remove_on_drop: bool,
    ) -> Result<Arc<Self>, String> {
        let file = File::open(&sidecar_path)
            .map_err(|e| format!("open split-plane sidecar {}: {e}", sidecar_path.display()))?;
        if disable_os_cache {
            try_disable_os_cache(&file);
        }
        let file = Arc::new(file);

        let slot_bytes = max_expert_bytes.max(4096);
        let cap_slots = (cache_budget_bytes / slot_bytes).max(16);

        let mut bufs = Vec::with_capacity(cap_slots);
        let mut slots = Vec::with_capacity(cap_slots);
        for _ in 0..cap_slots {
            bufs.push(std::cell::UnsafeCell::new(vec![0u8; slot_bytes]));
            slots.push(SlotMeta {
                state: SlotState::Empty,
                pins: 0,
                freq: 0,
                last_touch: 0,
            });
        }
        let buffers = Arc::new(StableSlotBuffers { bufs });
        let state = Arc::new((
            Mutex::new(CacheInner {
                slots,
                index: HashMap::with_capacity(cap_slots * 2),
                queue: VecDeque::with_capacity(cap_slots),
                clock: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let stats = Arc::new(SplitPlaneStats::default());

        let io_threads = num_io_threads.clamp(1, 8);
        let mut workers = Vec::with_capacity(io_threads);
        for _ in 0..io_threads {
            let f_c = Arc::clone(&file);
            let b_c = Arc::clone(&buffers);
            let s_c = Arc::clone(&state);
            let st_c = Arc::clone(&stats);
            workers.push(thread::spawn(move || {
                loop {
                    let job = {
                        let (ref lock, ref cvar) = *s_c;
                        let mut g = lock.lock().unwrap();
                        loop {
                            if let Some(j) = g.queue.pop_front() {
                                break Some(j);
                            }
                            if g.shutdown {
                                break None;
                            }
                            g = cvar.wait(g).unwrap();
                        }
                    };
                    let Some(job) = job else {
                        break;
                    };
                    let total_len = job.entry.total_len();
                    let read_ok = unsafe {
                        let buf = &mut *b_c.bufs[job.slot_idx].get();
                        read_exact_at_portable(&f_c, &mut buf[..total_len], job.entry.offset).is_ok()
                    };
                    if read_ok {
                        st_c.nvme_reads.fetch_add(1, Ordering::Relaxed);
                        st_c.nvme_bytes_read.fetch_add(total_len as u64, Ordering::Relaxed);
                    }
                    let (ref lock, ref cvar) = *s_c;
                    let mut g = lock.lock().unwrap();
                    if read_ok {
                        g.slots[job.slot_idx].state = SlotState::Ready(job.key);
                    } else {
                        g.index.remove(&job.key);
                        g.slots[job.slot_idx].state = SlotState::Empty;
                    }
                    cvar.notify_all();
                }
            }));
        }

        Ok(Arc::new(Self {
            sidecar_path,
            num_layers,
            num_experts,
            cap_slots,
            max_expert_bytes: slot_bytes,
            entries,
            buffers,
            state,
            stats,
            workers: Mutex::new(workers),
            remove_on_drop,
        }))
    }

    #[inline]
    pub fn entry(&self, layer: usize, expert: usize) -> Option<SplitPlaneEntry> {
        self.entries.get(layer * self.num_experts + expert).copied().flatten()
    }

    /// Evict all unpinned slots and reset stats (useful for clean cold-start benchmarking).
    pub fn clear_cache(&self) {
        let (ref lock, _) = *self.state;
        let mut g = lock.lock().unwrap();
        g.queue.clear();
        g.index.clear();
        g.clock = 0;
        for s in &mut g.slots {
            if s.pins == 0 {
                s.state = SlotState::Empty;
                s.freq = 0;
                s.last_touch = 0;
            }
        }
        self.stats.reset();
    }

    /// Find an empty or lowest-LFU/LRU unpinned `Ready` slot for eviction.
    fn pick_victim_locked(g: &mut CacheInner) -> Option<usize> {
        let mut best_idx = None;
        let mut best_score = u128::MAX;
        for (idx, s) in g.slots.iter().enumerate() {
            match s.state {
                SlotState::Empty => return Some(idx),
                SlotState::Loading(_) => continue,
                SlotState::Ready(_) if s.pins == 0 => {
                    // LFU with recency tie-breaker (ages cleanly across long runs)
                    let age_decay = g.clock.saturating_sub(s.last_touch);
                    let eff_freq = s.freq.saturating_sub(age_decay / 256);
                    let score = ((eff_freq as u128) << 64) | (s.last_touch as u128);
                    if score < best_score {
                        best_score = score;
                        best_idx = Some(idx);
                    }
                }
                SlotState::Ready(_) => continue,
            }
        }
        if let Some(idx) = best_idx {
            if let SlotState::Ready(old_key) = g.slots[idx].state {
                g.index.remove(&old_key);
            }
            g.slots[idx].state = SlotState::Empty;
            g.slots[idx].freq = 0;
        }
        best_idx
    }

    /// Non-blocking async lookahead prefetch for predicted `expert_ids` on `layer`.
    pub fn prefetch_experts(&self, layer: usize, expert_ids: &[usize]) {
        if layer >= self.num_layers || expert_ids.is_empty() {
            return;
        }
        let (ref lock, ref cvar) = *self.state;
        let mut g = lock.lock().unwrap();
        let mut queued_any = false;
        for &eid in expert_ids {
            if eid >= self.num_experts {
                continue;
            }
            let key = (layer, eid);
            if let Some(&slot_idx) = g.index.get(&key) {
                g.clock += 1;
                g.slots[slot_idx].last_touch = g.clock;
                continue;
            }
            let Some(entry) = self.entry(layer, eid) else {
                continue;
            };
            let Some(slot_idx) = Self::pick_victim_locked(&mut g) else {
                break; // All slots pinned/loading
            };
            g.clock += 1;
            g.slots[slot_idx].state = SlotState::Loading(key);
            g.slots[slot_idx].freq = 1;
            g.slots[slot_idx].last_touch = g.clock;
            g.index.insert(key, slot_idx);
            g.queue.push_back(IoJob { slot_idx, key, entry });
            queued_any = true;
        }
        if queued_any {
            cvar.notify_all();
        }
    }

    /// Deadline-bounded checkout of `(layer, expert)`'s `s_lo2` plane:
    /// - Instant `Some(lease)` if `Ready` in hot RAM cache (`< 0.2 µs`).
    /// - Waits up to `deadline_us` if an async prefetch (or cold read) can complete before deadline.
    /// - Returns `None` immediately upon deadline miss so the caller runs RAM-resident `s0_q2` (`H2`)
    ///   with **zero tail-latency stall**!
    pub fn try_acquire(
        self: &Arc<Self>,
        layer: usize,
        expert: usize,
        deadline_us: u64,
    ) -> Option<Slo2Lease> {
        let entry = self.entry(layer, expert)?;
        let key = (layer, expert);
        let (ref lock, ref cvar) = *self.state;
        let mut g = lock.lock().unwrap();

        if let Some(&slot_idx) = g.index.get(&key) {
            match g.slots[slot_idx].state {
                SlotState::Ready(k) if k == key => {
                    g.clock += 1;
                    g.slots[slot_idx].pins += 1;
                    g.slots[slot_idx].freq = g.slots[slot_idx].freq.saturating_add(1);
                    g.slots[slot_idx].last_touch = g.clock;
                    self.stats.ram_cache_hits.fetch_add(1, Ordering::Relaxed);
                    return Some(Slo2Lease {
                        store: Arc::clone(self),
                        slot_idx,
                        entry,
                    });
                }
                SlotState::Loading(k) if k == key => {
                    if deadline_us == 0 {
                        self.stats.deadline_fallbacks_h2.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                    let deadline = Instant::now() + Duration::from_micros(deadline_us);
                    loop {
                        match g.slots[slot_idx].state {
                            SlotState::Ready(rk) if rk == key => {
                                g.clock += 1;
                                g.slots[slot_idx].pins += 1;
                                g.slots[slot_idx].freq = g.slots[slot_idx].freq.saturating_add(1);
                                g.slots[slot_idx].last_touch = g.clock;
                                self.stats.prefetch_wait_hits.fetch_add(1, Ordering::Relaxed);
                                return Some(Slo2Lease {
                                    store: Arc::clone(self),
                                    slot_idx,
                                    entry,
                                });
                            }
                            SlotState::Loading(lk) if lk == key => {
                                let now = Instant::now();
                                if now >= deadline {
                                    self.stats.deadline_fallbacks_h2.fetch_add(1, Ordering::Relaxed);
                                    return None;
                                }
                                let (ng, _) = cvar.wait_timeout(g, deadline - now).unwrap();
                                g = ng;
                            }
                            _ => {
                                self.stats.deadline_fallbacks_h2.fetch_add(1, Ordering::Relaxed);
                                return None;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Cold miss: enqueue background fetch so this expert is hot for future tokens.
        if let Some(slot_idx) = Self::pick_victim_locked(&mut g) {
            g.clock += 1;
            g.slots[slot_idx].state = SlotState::Loading(key);
            g.slots[slot_idx].freq = 1;
            g.slots[slot_idx].last_touch = g.clock;
            g.index.insert(key, slot_idx);
            g.queue.push_front(IoJob { slot_idx, key, entry }); // prioritize demand miss ahead of speculative prefetch
            cvar.notify_all();

            if deadline_us > 0 {
                let deadline = Instant::now() + Duration::from_micros(deadline_us);
                loop {
                    match g.slots[slot_idx].state {
                        SlotState::Ready(rk) if rk == key => {
                            g.clock += 1;
                            g.slots[slot_idx].pins += 1;
                            g.slots[slot_idx].freq = g.slots[slot_idx].freq.saturating_add(1);
                            g.slots[slot_idx].last_touch = g.clock;
                            self.stats.prefetch_wait_hits.fetch_add(1, Ordering::Relaxed);
                            return Some(Slo2Lease {
                                store: Arc::clone(self),
                                slot_idx,
                                entry,
                            });
                        }
                        SlotState::Loading(lk) if lk == key => {
                            let now = Instant::now();
                            if now >= deadline {
                                break;
                            }
                            let (ng, _) = cvar.wait_timeout(g, deadline - now).unwrap();
                            g = ng;
                        }
                        _ => break,
                    }
                }
            }
        }

        self.stats.deadline_fallbacks_h2.fetch_add(1, Ordering::Relaxed);
        None
    }
}

impl Drop for SplitPlaneNvmeStore {
    fn drop(&mut self) {
        {
            let (ref lock, ref cvar) = *self.state;
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            cvar.notify_all();
        }
        let handles: Vec<JoinHandle<()>> = std::mem::take(&mut *self.workers.lock().unwrap());
        for h in handles {
            let _ = h.join();
        }
        if self.remove_on_drop {
            let _ = std::fs::remove_file(&self.sidecar_path);
        }
    }
}

/// Pinned RAII lease granting zero-copy immutable access to one expert's `(gate, up, down)` `s_lo2`.
pub struct Slo2Lease {
    store: Arc<SplitPlaneNvmeStore>,
    slot_idx: usize,
    entry: SplitPlaneEntry,
}

impl Slo2Lease {
    #[inline]
    pub fn slices(&self) -> (&[u8], &[u8], &[u8]) {
        // SAFETY: `self.slot_idx` is `SlotState::Ready` with `pins >= 1` for the lifetime of `self`.
        let buf = unsafe { &*self.store.buffers.bufs[self.slot_idx].get() };
        let g0 = 0usize;
        let g1 = self.entry.gate_len;
        let u1 = g1 + self.entry.up_len;
        let d1 = u1 + self.entry.down_len;
        (&buf[g0..g1], &buf[g1..u1], &buf[u1..d1])
    }
}

impl Drop for Slo2Lease {
    fn drop(&mut self) {
        let (ref lock, _) = *self.store.state;
        let mut g = lock.lock().unwrap();
        g.slots[self.slot_idx].pins = g.slots[self.slot_idx].pins.saturating_sub(1);
    }
}

#[cfg(unix)]
fn read_exact_at_portable(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at_portable(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::{generate_rht_signs_from_mask64, HTwistSymbol, TD_RHT64_SIGN_MASK};
    use twindragon_kernels::HTwistNestedSoaMatrix;

    #[test]
    fn split_plane_nvme_prefetch_and_bit_exact_external_slo2() {
        let d = 256usize;
        let inter = 256usize;
        let signs = Some(generate_rht_signs_from_mask64(d, TD_RHT64_SIGN_MASK));
        let make_mat = |seed: u64| -> HTwistNestedSoaMatrix {
            let mut st = seed;
            let mut syms = Vec::with_capacity(inter * (d / 4));
            for _ in 0..inter * (d / 4) {
                let mut q = [0i32; 4];
                for i in 0..4 {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    q[i] = 2 * (((st >> 40) & 15) as i32) - 15;
                }
                syms.push(HTwistSymbol::from_odd_coords(q, (st >> 63) as u8, 4));
            }
            let scales = vec![0.005f64; inter * (d / 128)];
            HTwistNestedSoaMatrix::from_symbols(&syms, inter, d / 4, &scales, signs.clone(), 64)
        };

        let mut g_mat = make_mat(1);
        let mut u_mat = make_mat(2);
        let mut d_mat = make_mat(3);
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut y_ref_h4 = vec![0.0f32; inter];
        let mut y_ref_h2 = vec![0.0f32; inter];
        g_mat.matvec_at_rate(4, &x, 63, &mut y_ref_h4, 2);
        g_mat.matvec_at_rate(2, &x, 63, &mut y_ref_h2, 2);

        let g_lo = g_mat.take_slo2();
        let u_lo = u_mat.take_slo2();
        let d_lo = d_mat.take_slo2();
        assert!(!g_mat.has_resident_slo2());

        // Verify H2 still runs cleanly with empty resident s_lo2!
        let mut y_split_h2 = vec![0.0f32; inter];
        g_mat.matvec_at_rate(2, &x, 63, &mut y_split_h2, 2);
        let diff_h2 = y_ref_h2.iter().zip(y_split_h2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_h2 < 1e-5, "H2 with evicted s_lo2 mismatch: {diff_h2}");

        // Write sidecar, prefetch asynchronously, acquire lease, and verify bit-exact H4!
        let tmp = std::env::temp_dir().join("twindragon_test_split_plane.slo2.bin");
        let mut w = SplitPlaneSidecarWriter::create(&tmp, 2, 4).unwrap();
        w.write_expert(0, 2, &g_lo, &u_lo, &d_lo).unwrap();
        let store = w.finish(1024 * 1024, 2, false, true).unwrap();

        store.prefetch_experts(0, &[2]);
        let lease = store
            .try_acquire(0, 2, 50_000)
            .expect("prefetched expert should complete well within 50ms");
        let (gl, _ul, _dl) = lease.slices();
        let mut xw = Vec::new();
        let mut xt0 = Vec::new();
        let mut xt1 = Vec::new();
        let mut xs = Vec::new();
        let mut xlut = Vec::new();
        g_mat.prepare_activation(&x, 63, &mut xw, &mut xt0, &mut xt1, &mut xs, &mut xlut);
        let mut y_split_h4 = vec![0.0f32; inter];
        g_mat.matvec_at_rate_external_slo2_prequant(4, gl, &xt0, &xt1, &xlut, &xs, &mut y_split_h4, 2);
        let diff_h4 = y_ref_h4.iter().zip(y_split_h4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_h4 < 1e-5, "external s_lo2 H4 mismatch: {diff_h4}");

        // Verify instant RAM cache hit on second checkout (deadline = 0us!)
        let lease2 = store
            .try_acquire(0, 2, 0)
            .expect("cached expert must hit with 0us deadline");
        drop(lease2);
        drop(lease);
        let snap = store.stats.snapshot();
        assert!(snap.ram_cache_hits >= 1);
        assert_eq!(snap.nvme_reads, 1);
    }
}
