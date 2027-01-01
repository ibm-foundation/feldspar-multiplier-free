// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Stateless GPU/CPU Prefill Appliance + Striped TCP `I8` KV Handoff + N-Node TCP Pipeline Ring.
//!
//! Zero external Cargo dependencies: built purely on `std::net::{TcpListener, TcpStream}` and
//! `std::thread`, designed for the 35/1 rack architecture:
//!   - **Stateless Prefill Appliance (`prefill-serve`)**: Runs GPU (CUDA/Metal) or CPU prefill and
//!     streams compact per-head symmetric `I8` KV slices over `K` parallel striped TCP flows
//!     (defeating cloud VPC single-flow caps) with live `queue_ms` feedback and automatic
//!     `STATUS_BUSY` shedding so CPU nodes fall back seamlessly to local CPU prefill.
//!   - **CPU Offload Client (`PrefillClient`)**: Queue-aware adaptive threshold + timeout/error
//!     automatic fallback to local CPU prefill (zero dropped sessions on GPU reboot/overload).
//!   - **N-Node TCP Pipeline Ring (`ring-worker`, `ring-bench`)**: Each node owns `[l0..l1)` layers
//!     and its local `KvCache` slice, streaming `f16`/`f32` residual vectors (`8-16 KiB` at `b=1`)
//!     around a persistent `TCP_NODELAY` ring with zero KV-cache network transfers.

use crate::engine::{
    dequantize_i8_kv_to_f16, quantize_f16_kv_to_i8, DecodeScratch, KvCache, KvPrecision,
    ModelConfig, RuntimeModel,
};
use crate::GpuRuntime;
use std::collections::HashMap;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use twindragon_kernels::q4k_baseline::{f16_to_f32, f32_to_f16};

const MAGIC_PREFILL_REQ: &[u8; 4] = b"TDPF";
const MAGIC_STRIPE_DATA: &[u8; 4] = b"TDSD";
const MAGIC_PREFILL_RSP: &[u8; 4] = b"TDPR";
const MAGIC_RING_FRAME: &[u8; 4] = b"TDRG";
const MAGIC_RING_CTRL: &[u8; 4] = b"TDRC";

const CTRL_CMD_PROBE: u32 = 1;
const CTRL_CMD_ASSIGN: u32 = 2;
const CTRL_CMD_PING: u32 = 3;

pub const STATUS_OK: u32 = 0;
pub const STATUS_ERR: u32 = 1;
pub const STATUS_BUSY: u32 = 2;

pub const FLAG_RETURN_LOGITS: u32 = 1 << 0;
pub const FLAG_HAS_PREFIX_KV: u32 = 1 << 1;

pub const RING_FLAG_RESET_KV: u32 = 1 << 0;
pub const RING_FLAG_EXACT_F32: u32 = 1 << 1;

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

// =============================================================================
// Low-level binary wire helpers (zero-copy byte reinterpretation on LE hosts)
// =============================================================================

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_u64<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn write_f32<W: Write>(w: &mut W, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn write_i8_slice<W: Write>(w: &mut W, s: &[i8]) -> io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len()) };
    w.write_all(bytes)
}

fn read_i8_slice<R: Read>(r: &mut R, s: &mut [i8]) -> io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len()) };
    r.read_exact(bytes)
}

fn write_f32_slice<W: Write>(w: &mut W, s: &[f32]) -> io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in s {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

fn read_f32_slice<R: Read>(r: &mut R, s: &mut [f32]) -> io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) };
        r.read_exact(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for v in s.iter_mut() {
            *v = read_f32(r)?;
        }
        Ok(())
    }
}

fn write_u16_slice<W: Write>(w: &mut W, s: &[u16]) -> io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) };
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in s {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

fn read_u16_slice<R: Read>(r: &mut R, s: &mut [u16]) -> io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 2) };
        r.read_exact(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for v in s.iter_mut() {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            *v = u16::from_le_bytes(b);
        }
        Ok(())
    }
}

fn write_u32_slice<W: Write>(w: &mut W, s: &[u32]) -> io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in s {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

fn read_u32_slice<R: Read>(r: &mut R, s: &mut [u32]) -> io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, s.len() * 4) };
        r.read_exact(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for v in s.iter_mut() {
            *v = read_u32(r)?;
        }
        Ok(())
    }
}

fn argmax_f32(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

/// Compact `I8` KV payload for one layer over `count` tokens.
pub struct LayerKvI8 {
    pub layer: usize,
    pub k: Vec<i8>,
    pub v: Vec<i8>,
    pub ks: Vec<f32>,
    pub vs: Vec<f32>,
}

impl LayerKvI8 {
    pub fn byte_len(&self) -> usize {
        4 + self.k.len() + self.v.len() + (self.ks.len() + self.vs.len()) * 4
    }

    fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        write_u32(w, self.layer as u32)?;
        write_i8_slice(w, &self.k)?;
        write_i8_slice(w, &self.v)?;
        write_f32_slice(w, &self.ks)?;
        write_f32_slice(w, &self.vs)?;
        Ok(())
    }

    fn read_from<R: Read>(r: &mut R, count: usize, n_kv: usize, hd: usize) -> io::Result<Self> {
        let layer = read_u32(r)? as usize;
        let kv_dim = n_kv * hd;
        let mut k = vec![0i8; count * kv_dim];
        let mut v = vec![0i8; count * kv_dim];
        let mut ks = vec![0.0f32; count * n_kv];
        let mut vs = vec![0.0f32; count * n_kv];
        read_i8_slice(r, &mut k)?;
        read_i8_slice(r, &mut v)?;
        read_f32_slice(r, &mut ks)?;
        read_f32_slice(r, &mut vs)?;
        Ok(Self { layer, k, v, ks, vs })
    }
}

// =============================================================================
// 1. Stateless GPU/CPU Prefill Appliance (`prefill-serve`)
// =============================================================================

pub enum PrefillBackend {
    Cpu {
        model: RuntimeModel,
        kv: KvCache,
        sc: DecodeScratch,
        threads: usize,
    },
    Gpu {
        gpu: GpuRuntime,
        cfg: ModelConfig,
    },
}

impl PrefillBackend {
    pub fn cfg(&self) -> &ModelConfig {
        match self {
            Self::Cpu { model, .. } => &model.cfg,
            Self::Gpu { cfg, .. } => cfg,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Cpu { .. } => "cpu",
            Self::Gpu { gpu, .. } => gpu.backend_name(),
        }
    }

    /// Execute prefill (importing `prefix_kv` first if `start_pos > 0`), returning
    /// `(prefill_ms, final_logits, exported_layers_i8)`.
    pub fn run_prefill(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        layer_start: usize,
        layer_end: usize,
        prefix_kv: Option<&[LayerKvI8]>,
    ) -> Result<(f64, Vec<f32>, Vec<LayerKvI8>), String> {
        let cfg = self.cfg().clone();
        let n_layers = cfg.num_hidden_layers;
        let n_kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let kv_dim = n_kv * hd;
        let count = tokens.len();
        if layer_start >= layer_end || layer_end > n_layers {
            return Err(format!("invalid layer range {layer_start}..{layer_end} (n_layers={n_layers})"));
        }

        match self {
            Self::Cpu { model, kv, sc, threads } => {
                if start_pos == 0 {
                    kv.reset();
                } else if let Some(pkv) = prefix_kv {
                    kv.reset();
                    for chunk in pkv {
                        kv.import_layer_i8(
                            chunk.layer,
                            0,
                            start_pos,
                            &chunk.k,
                            &chunk.v,
                            &chunk.ks,
                            &chunk.vs,
                        );
                    }
                }
                let (_, secs) = model.prefill(tokens, start_pos, kv, sc, *threads);
                let mut out_layers = Vec::with_capacity(layer_end - layer_start);
                for l in layer_start..layer_end {
                    let (k, v, ks, vs) = kv.export_layer_i8(l, start_pos, count);
                    out_layers.push(LayerKvI8 { layer: l, k, v, ks, vs });
                }
                Ok((secs * 1e3, sc.logits.clone(), out_layers))
            }
            Self::Gpu { gpu, .. } => {
                if start_pos > 0 {
                    if let Some(pkv) = prefix_kv {
                        let mut k_f16 = vec![0u16; start_pos * kv_dim];
                        let mut v_f16 = vec![0u16; start_pos * kv_dim];
                        for chunk in pkv {
                            dequantize_i8_kv_to_f16(
                                &chunk.k,
                                &chunk.v,
                                &chunk.ks,
                                &chunk.vs,
                                start_pos,
                                n_kv,
                                hd,
                                &mut k_f16,
                                &mut v_f16,
                            );
                            gpu.import_kv_f16(chunk.layer, 0, start_pos, &k_f16, &v_f16)?;
                        }
                    }
                }
                let mut logits = vec![0.0f32; cfg.vocab_size];
                let (gpu_ms, wall_s) = gpu.prefill(tokens, start_pos, &mut logits);
                let mut k_f16 = vec![0u16; count * kv_dim];
                let mut v_f16 = vec![0u16; count * kv_dim];
                let mut out_layers = Vec::with_capacity(layer_end - layer_start);
                for l in layer_start..layer_end {
                    gpu.export_kv_f16(l, start_pos, count, &mut k_f16, &mut v_f16)?;
                    let mut k_i8 = vec![0i8; count * kv_dim];
                    let mut v_i8 = vec![0i8; count * kv_dim];
                    let mut ks = vec![0.0f32; count * n_kv];
                    let mut vs = vec![0.0f32; count * n_kv];
                    quantize_f16_kv_to_i8(
                        &k_f16,
                        &v_f16,
                        count,
                        n_kv,
                        hd,
                        &mut k_i8,
                        &mut v_i8,
                        &mut ks,
                        &mut vs,
                    );
                    out_layers.push(LayerKvI8 { layer: l, k: k_i8, v: v_i8, ks, vs });
                }
                let ms = if gpu_ms > 0.0 { gpu_ms } else { wall_s * 1e3 };
                Ok((ms, logits, out_layers))
            }
        }
    }
}

pub struct PrefillServerConfig {
    pub bind: String,
    pub max_queue_ms: f64,
    pub initial_tps_est: f64,
}

impl Default for PrefillServerConfig {
    fn default() -> Self {
        Self {
            bind: "0.0.0.0:9000".to_string(),
            max_queue_ms: 8000.0,
            initial_tps_est: 2000.0,
        }
    }
}

struct StripeRendezvous {
    map: Mutex<HashMap<(u64, u32), TcpStream>>,
    cv: Condvar,
}

impl StripeRendezvous {
    fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            cv: Condvar::new(),
        }
    }

    fn deposit(&self, req_id: u64, stripe_idx: u32, stream: TcpStream) {
        let mut g = self.map.lock().unwrap();
        g.insert((req_id, stripe_idx), stream);
        self.cv.notify_all();
    }

    fn take(&self, req_id: u64, stripe_idx: u32, timeout: Duration) -> Option<TcpStream> {
        let mut g = self.map.lock().unwrap();
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(s) = g.remove(&(req_id, stripe_idx)) {
                return Some(s);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (ng, res) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = ng;
            if res.timed_out() {
                return g.remove(&(req_id, stripe_idx));
            }
        }
    }
}

struct PrefillServerState {
    backend: Mutex<PrefillBackend>,
    cfg: ModelConfig,
    max_queue_ms: f64,
    in_flight_tokens: AtomicUsize,
    ewma_tps_bits: AtomicU64,
    requests_served: AtomicU64,
    requests_shed: AtomicU64,
    stripes: StripeRendezvous,
}

impl PrefillServerState {
    fn est_queue_ms(&self) -> f64 {
        let queued = self.in_flight_tokens.load(Ordering::Relaxed) as f64;
        let tps = f64::from_bits(self.ewma_tps_bits.load(Ordering::Relaxed)).max(50.0);
        (queued / tps) * 1000.0
    }

    fn update_tps(&self, measured_tps: f64) {
        if measured_tps.is_finite() && measured_tps > 1.0 {
            let old = f64::from_bits(self.ewma_tps_bits.load(Ordering::Relaxed));
            let next = 0.7 * old + 0.3 * measured_tps;
            self.ewma_tps_bits.store(next.to_bits(), Ordering::Relaxed);
        }
    }
}

/// Bind and run a stateless prefill appliance loop until `stop` becomes true (or forever if `None`).
pub fn serve_prefill_with_listener(
    listener: TcpListener,
    backend: PrefillBackend,
    srv_cfg: PrefillServerConfig,
    stop: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    let model_cfg = backend.cfg().clone();
    let label = backend.label();
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    eprintln!(
        "[prefill-serve] listening on {addr} (backend={label}, layers={}, kv_heads={}, hd={}, max_q={:.0}ms)",
        model_cfg.num_hidden_layers,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
        srv_cfg.max_queue_ms,
    );

    let state = Arc::new(PrefillServerState {
        backend: Mutex::new(backend),
        cfg: model_cfg,
        max_queue_ms: srv_cfg.max_queue_ms,
        in_flight_tokens: AtomicUsize::new(0),
        ewma_tps_bits: AtomicU64::new(srv_cfg.initial_tps_est.to_bits()),
        requests_served: AtomicU64::new(0),
        requests_shed: AtomicU64::new(0),
        stripes: StripeRendezvous::new(),
    });

    if stop.is_some() {
        let _ = listener.set_nonblocking(true);
    }

    loop {
        if let Some(ref flag) = stop {
            if flag.load(Ordering::Relaxed) {
                break;
            }
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    if let Err(e) = handle_prefill_conn(stream, &st) {
                        eprintln!("[prefill-serve] conn error: {e}");
                    }
                });
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => return Err(format!("accept error: {e}")),
        }
    }
    Ok(())
}

pub fn serve_prefill(backend: PrefillBackend, srv_cfg: PrefillServerConfig) -> Result<(), String> {
    let listener = TcpListener::bind(&srv_cfg.bind)
        .map_err(|e| format!("failed to bind {}: {e}", srv_cfg.bind))?;
    serve_prefill_with_listener(listener, backend, srv_cfg, None)
}

fn handle_prefill_conn(mut stream: TcpStream, state: &PrefillServerState) -> io::Result<()> {
    let mut magic = [0u8; 4];
    stream.read_exact(&mut magic)?;

    if &magic == MAGIC_STRIPE_DATA {
        let req_id = read_u64(&mut stream)?;
        let stripe_idx = read_u32(&mut stream)?;
        state.stripes.deposit(req_id, stripe_idx, stream);
        return Ok(());
    }

    if &magic != MAGIC_PREFILL_REQ {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad prefill magic"));
    }

    let req_id = read_u64(&mut stream)?;
    let flags = read_u32(&mut stream)?;
    let start_pos = read_u32(&mut stream)? as usize;
    let new_len = read_u32(&mut stream)? as usize;
    let layer_start = read_u32(&mut stream)? as usize;
    let layer_end_raw = read_u32(&mut stream)? as usize;
    let stripes = (read_u32(&mut stream)? as usize).clamp(1, 16);
    let layer_end = if layer_end_raw == 0 {
        state.cfg.num_hidden_layers
    } else {
        layer_end_raw.min(state.cfg.num_hidden_layers)
    };

    let mut tokens = vec![0u32; new_len];
    read_u32_slice(&mut stream, &mut tokens)?;

    let has_prefix_kv = (flags & FLAG_HAS_PREFIX_KV) != 0 && start_pos > 0;
    let mut prefix_kv = Vec::new();
    if has_prefix_kv {
        let n_prefix_layers = read_u32(&mut stream)? as usize;
        let mut br = BufReader::new(&mut stream);
        prefix_kv.reserve(n_prefix_layers);
        for _ in 0..n_prefix_layers {
            prefix_kv.push(LayerKvI8::read_from(
                &mut br,
                start_pos,
                state.cfg.num_key_value_heads,
                state.cfg.head_dim,
            )?);
        }
    }

    // Queue admission check BEFORE acquiring backend mutex
    let est_q_ms = state.est_queue_ms();
    if est_q_ms > state.max_queue_ms {
        state.requests_shed.fetch_add(1, Ordering::Relaxed);
        let mut bw = BufWriter::new(&mut stream);
        bw.write_all(MAGIC_PREFILL_RSP)?;
        write_u32(&mut bw, STATUS_BUSY)?;
        write_f32(&mut bw, est_q_ms as f32)?;
        write_f32(&mut bw, 0.0)?;
        write_u32(&mut bw, 0)?;
        write_u32(&mut bw, 0)?;
        bw.flush()?;
        return Ok(());
    }

    state.in_flight_tokens.fetch_add(new_len, Ordering::Relaxed);
    let t_enter = Instant::now();
    let res = {
        let mut guard = state.backend.lock().unwrap();
        let queue_actual_ms = t_enter.elapsed().as_secs_f64() * 1e3;
        let r = guard.run_prefill(
            &tokens,
            start_pos,
            layer_start,
            layer_end,
            if has_prefix_kv { Some(&prefix_kv) } else { None },
        );
        (queue_actual_ms, r)
    };
    state.in_flight_tokens.fetch_sub(new_len, Ordering::Relaxed);

    let (queue_ms, run_res) = res;
    let (prefill_ms, logits, out_layers) = match run_res {
        Ok(v) => v,
        Err(msg) => {
            eprintln!("[prefill-serve] run_prefill failed: {msg}");
            let mut bw = BufWriter::new(&mut stream);
            bw.write_all(MAGIC_PREFILL_RSP)?;
            write_u32(&mut bw, STATUS_ERR)?;
            write_f32(&mut bw, queue_ms as f32)?;
            write_f32(&mut bw, 0.0)?;
            write_u32(&mut bw, 0)?;
            write_u32(&mut bw, 0)?;
            bw.flush()?;
            return Ok(());
        }
    };

    if prefill_ms > 0.05 {
        state.update_tps((new_len as f64) / (prefill_ms * 1e-3));
    }
    state.requests_served.fetch_add(1, Ordering::Relaxed);

    let first_argmax = argmax_f32(&logits);
    let return_logits = (flags & FLAG_RETURN_LOGITS) != 0;

    // Partition exported layers across `stripes` streams (stripe 0 goes on control stream)
    let mut stripe_buckets: Vec<Vec<LayerKvI8>> = (0..stripes).map(|_| Vec::new()).collect();
    for (idx, layer_chunk) in out_layers.into_iter().enumerate() {
        stripe_buckets[idx % stripes].push(layer_chunk);
    }

    // Spawn sender threads for helper stripes 1..stripes
    let mut handles = Vec::new();
    for s_idx in (1..stripes).rev() {
        let bucket = stripe_buckets.pop().unwrap();
        if let Some(mut helper) = state.stripes.take(req_id, s_idx as u32, Duration::from_secs(5)) {
            handles.push(std::thread::spawn(move || -> io::Result<()> {
                let mut bw = BufWriter::with_capacity(256 * 1024, &mut helper);
                write_u32(&mut bw, bucket.len() as u32)?;
                for chunk in &bucket {
                    chunk.write_to(&mut bw)?;
                }
                bw.flush()
            }));
        } else {
            // Fallback: put back into stripe 0 if helper never arrived
            stripe_buckets[0].extend(bucket);
        }
    }

    // Send header + optional logits + stripe 0 layers on control stream
    let bucket0 = stripe_buckets.pop().unwrap();
    {
        let mut bw = BufWriter::with_capacity(256 * 1024, &mut stream);
        bw.write_all(MAGIC_PREFILL_RSP)?;
        write_u32(&mut bw, STATUS_OK)?;
        write_f32(&mut bw, queue_ms as f32)?;
        write_f32(&mut bw, prefill_ms as f32)?;
        write_u32(&mut bw, first_argmax)?;
        if return_logits {
            write_u32(&mut bw, logits.len() as u32)?;
            write_f32_slice(&mut bw, &logits)?;
        } else {
            write_u32(&mut bw, 0)?;
        }
        write_u32(&mut bw, bucket0.len() as u32)?;
        for chunk in &bucket0 {
            chunk.write_to(&mut bw)?;
        }
        bw.flush()?;
    }

    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

// =============================================================================
// 2. Adaptive CPU Offload Client (`PrefillClient`) with Automatic Local Fallback
// =============================================================================

#[derive(Clone, Debug)]
pub struct OffloadPolicy {
    pub prefill_addr: Option<String>,
    /// Offload threshold (tokens) when GPU queue < `burst_queue_ms`.
    pub base_threshold: usize,
    /// Elevated threshold (tokens) during burst/herd spikes so small warm turns stay on CPU.
    pub burst_threshold: usize,
    pub burst_queue_ms: f64,
    pub stripes: usize,
    pub connect_timeout: Duration,
    pub io_timeout: Duration,
}

impl Default for OffloadPolicy {
    fn default() -> Self {
        Self {
            prefill_addr: None,
            base_threshold: 2048,
            burst_threshold: 4096,
            burst_queue_ms: 1000.0,
            stripes: 4,
            connect_timeout: Duration::from_millis(500),
            io_timeout: Duration::from_secs(30),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PrefillOutcome {
    pub offloaded: bool,
    pub fallback_to_cpu: bool,
    pub total_ms: f64,
    pub remote_queue_ms: f64,
    pub remote_prefill_ms: f64,
    pub wire_bytes: usize,
    pub first_argmax: u32,
}

pub struct PrefillClient {
    pub policy: OffloadPolicy,
    last_queue_ms_bits: AtomicU64,
    pub offload_count: AtomicU64,
    pub fallback_count: AtomicU64,
}

impl PrefillClient {
    pub fn new(policy: OffloadPolicy) -> Self {
        Self {
            policy,
            last_queue_ms_bits: AtomicU64::new(0.0f64.to_bits()),
            offload_count: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
        }
    }

    pub fn effective_threshold(&self) -> usize {
        let q = f64::from_bits(self.last_queue_ms_bits.load(Ordering::Relaxed));
        if q >= self.policy.burst_queue_ms {
            self.policy.burst_threshold.max(self.policy.base_threshold)
        } else {
            self.policy.base_threshold
        }
    }

    /// Prefill `tokens` at `start_pos` into `kv` (and `sc.logits`), offloading to the remote
    /// stateless prefill appliance if `tokens.len() >= effective_threshold()`, and automatically
    /// falling back to local CPU prefill if the remote node is busy, down, or times out.
    pub fn prefill_or_fallback(
        &self,
        model: &RuntimeModel,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        cpu_threads: usize,
        return_logits: bool,
    ) -> PrefillOutcome {
        let t0 = Instant::now();
        let wants_offload = self.policy.prefill_addr.is_some()
            && tokens.len() >= self.effective_threshold();

        if wants_offload {
            let addr = self.policy.prefill_addr.as_ref().unwrap();
            match self.try_remote_prefill(
                addr,
                &model.cfg,
                tokens,
                start_pos,
                0,
                model.cfg.num_hidden_layers,
                kv,
                if return_logits { Some(&mut sc.logits) } else { None },
            ) {
                Ok(mut out) => {
                    out.total_ms = t0.elapsed().as_secs_f64() * 1e3;
                    self.last_queue_ms_bits
                        .store(out.remote_queue_ms.to_bits(), Ordering::Relaxed);
                    self.offload_count.fetch_add(1, Ordering::Relaxed);
                    return out;
                }
                Err(_e) => {
                    // Graceful degradation: silently fall back to local CPU prefill!
                    self.fallback_count.fetch_add(1, Ordering::Relaxed);
                    let (_, secs) = model.prefill(tokens, start_pos, kv, sc, cpu_threads);
                    return PrefillOutcome {
                        offloaded: false,
                        fallback_to_cpu: true,
                        total_ms: t0.elapsed().as_secs_f64() * 1e3,
                        remote_queue_ms: 0.0,
                        remote_prefill_ms: secs * 1e3,
                        wire_bytes: 0,
                        first_argmax: argmax_f32(&sc.logits),
                    };
                }
            }
        }

        let (_, secs) = model.prefill(tokens, start_pos, kv, sc, cpu_threads);
        PrefillOutcome {
            offloaded: false,
            fallback_to_cpu: false,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
            remote_queue_ms: 0.0,
            remote_prefill_ms: secs * 1e3,
            wire_bytes: 0,
            first_argmax: argmax_f32(&sc.logits),
        }
    }

    pub fn try_remote_prefill(
        &self,
        addr: &str,
        cfg: &ModelConfig,
        tokens: &[u32],
        start_pos: usize,
        layer_start: usize,
        layer_end: usize,
        kv: &mut KvCache,
        out_logits: Option<&mut [f32]>,
    ) -> Result<PrefillOutcome, String> {
        let sock_addr = addr
            .to_socket_addrs()
            .map_err(|e| format!("resolve {addr}: {e}"))?
            .next()
            .ok_or_else(|| format!("no address for {addr}"))?;

        let mut ctrl = TcpStream::connect_timeout(&sock_addr, self.policy.connect_timeout)
            .map_err(|e| format!("connect {addr}: {e}"))?;
        let _ = ctrl.set_nodelay(true);
        let _ = ctrl.set_read_timeout(Some(self.policy.io_timeout));
        let _ = ctrl.set_write_timeout(Some(self.policy.io_timeout));

        let req_id = NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
        let n_layers_req = layer_end - layer_start;
        let stripes = self.policy.stripes.clamp(1, 16).min(n_layers_req.max(1));

        // Open helper stripe sockets before sending control header so server rendezvous hits immediately
        let mut stripe_handles = Vec::new();
        for s_idx in 1..stripes {
            let mut hs = TcpStream::connect_timeout(&sock_addr, self.policy.connect_timeout)
                .map_err(|e| format!("connect stripe {s_idx}: {e}"))?;
            let _ = hs.set_nodelay(true);
            let _ = hs.set_read_timeout(Some(self.policy.io_timeout));
            let _ = hs.set_write_timeout(Some(self.policy.io_timeout));
            hs.write_all(MAGIC_STRIPE_DATA).map_err(|e| e.to_string())?;
            write_u64(&mut hs, req_id).map_err(|e| e.to_string())?;
            write_u32(&mut hs, s_idx as u32).map_err(|e| e.to_string())?;
            hs.flush().map_err(|e| e.to_string())?;

            let count = tokens.len();
            let n_kv = cfg.num_key_value_heads;
            let hd = cfg.head_dim;
            stripe_handles.push(std::thread::spawn(move || -> io::Result<Vec<LayerKvI8>> {
                let mut br = BufReader::with_capacity(256 * 1024, &mut hs);
                let n_chunks = read_u32(&mut br)? as usize;
                let mut out = Vec::with_capacity(n_chunks);
                for _ in 0..n_chunks {
                    out.push(LayerKvI8::read_from(&mut br, count, n_kv, hd)?);
                }
                Ok(out)
            }));
        }

        let mut flags = 0u32;
        if out_logits.is_some() {
            flags |= FLAG_RETURN_LOGITS;
        }
        if start_pos > 0 {
            flags |= FLAG_HAS_PREFIX_KV;
        }

        let mut wire_bytes = 0usize;
        {
            let mut bw = BufWriter::with_capacity(256 * 1024, &mut ctrl);
            bw.write_all(MAGIC_PREFILL_REQ).map_err(|e| e.to_string())?;
            write_u64(&mut bw, req_id).map_err(|e| e.to_string())?;
            write_u32(&mut bw, flags).map_err(|e| e.to_string())?;
            write_u32(&mut bw, start_pos as u32).map_err(|e| e.to_string())?;
            write_u32(&mut bw, tokens.len() as u32).map_err(|e| e.to_string())?;
            write_u32(&mut bw, layer_start as u32).map_err(|e| e.to_string())?;
            write_u32(&mut bw, layer_end as u32).map_err(|e| e.to_string())?;
            write_u32(&mut bw, stripes as u32).map_err(|e| e.to_string())?;
            write_u32_slice(&mut bw, tokens).map_err(|e| e.to_string())?;
            wire_bytes += 36 + tokens.len() * 4;

            if start_pos > 0 {
                let n_all = cfg.num_hidden_layers;
                write_u32(&mut bw, n_all as u32).map_err(|e| e.to_string())?;
                for l in 0..n_all {
                    let (k, v, ks, vs) = kv.export_layer_i8(l, 0, start_pos);
                    let chunk = LayerKvI8 { layer: l, k, v, ks, vs };
                    wire_bytes += chunk.byte_len();
                    chunk.write_to(&mut bw).map_err(|e| e.to_string())?;
                }
            }
            bw.flush().map_err(|e| e.to_string())?;
        }

        let mut br = BufReader::with_capacity(256 * 1024, &mut ctrl);
        let mut rsp_magic = [0u8; 4];
        br.read_exact(&mut rsp_magic).map_err(|e| e.to_string())?;
        if &rsp_magic != MAGIC_PREFILL_RSP {
            return Err("bad prefill response magic".to_string());
        }
        let status = read_u32(&mut br).map_err(|e| e.to_string())?;
        let queue_ms = read_f32(&mut br).map_err(|e| e.to_string())? as f64;
        let prefill_ms = read_f32(&mut br).map_err(|e| e.to_string())? as f64;
        let first_argmax = read_u32(&mut br).map_err(|e| e.to_string())?;
        let logits_len = read_u32(&mut br).map_err(|e| e.to_string())? as usize;

        if status != STATUS_OK {
            self.last_queue_ms_bits.store(queue_ms.to_bits(), Ordering::Relaxed);
            return Err(format!("prefill server status={status} (queue_ms={queue_ms:.1})"));
        }

        if logits_len > 0 {
            if let Some(dst) = out_logits {
                if dst.len() == logits_len {
                    read_f32_slice(&mut br, dst).map_err(|e| e.to_string())?;
                } else {
                    let mut tmp = vec![0.0f32; logits_len];
                    read_f32_slice(&mut br, &mut tmp).map_err(|e| e.to_string())?;
                    let n = dst.len().min(logits_len);
                    dst[..n].copy_from_slice(&tmp[..n]);
                }
            } else {
                let mut discard = vec![0.0f32; logits_len];
                read_f32_slice(&mut br, &mut discard).map_err(|e| e.to_string())?;
            }
            wire_bytes += logits_len * 4;
        }

        let n_chunks0 = read_u32(&mut br).map_err(|e| e.to_string())? as usize;
        let mut all_chunks = Vec::with_capacity(n_layers_req);
        for _ in 0..n_chunks0 {
            let c = LayerKvI8::read_from(
                &mut br,
                tokens.len(),
                cfg.num_key_value_heads,
                cfg.head_dim,
            )
            .map_err(|e| e.to_string())?;
            wire_bytes += c.byte_len();
            all_chunks.push(c);
        }
        drop(br);

        for h in stripe_handles {
            let chunks = h
                .join()
                .map_err(|_| "stripe thread panicked".to_string())?
                .map_err(|e| format!("stripe read error: {e}"))?;
            for c in chunks {
                wire_bytes += c.byte_len();
                all_chunks.push(c);
            }
        }

        for c in &all_chunks {
            kv.import_layer_i8(c.layer, start_pos, tokens.len(), &c.k, &c.v, &c.ks, &c.vs);
        }

        Ok(PrefillOutcome {
            offloaded: true,
            fallback_to_cpu: false,
            total_ms: 0.0,
            remote_queue_ms: queue_ms,
            remote_prefill_ms: prefill_ms,
            wire_bytes,
            first_argmax,
        })
    }
}

// =============================================================================
// 3. N-Node TCP Pipeline Ring (`ring-worker` + `ring-bench`)
// =============================================================================

fn write_ring_frame<W: Write>(
    w: &mut W,
    seq_id: u32,
    pos: u32,
    count: u32,
    flags: u32,
    hidden: &[f32],
    f16_buf: &mut Vec<u16>,
) -> io::Result<()> {
    w.write_all(MAGIC_RING_FRAME)?;
    write_u32(w, seq_id)?;
    write_u32(w, pos)?;
    write_u32(w, count)?;
    write_u32(w, flags)?;
    if (flags & RING_FLAG_EXACT_F32) != 0 {
        write_f32_slice(w, hidden)?;
    } else {
        f16_buf.clear();
        f16_buf.extend(hidden.iter().map(|&x| f32_to_f16(x)));
        write_u16_slice(w, f16_buf)?;
    }
    w.flush()
}

fn read_ring_frame<R: Read>(
    r: &mut R,
    d: usize,
    hidden_out: &mut Vec<f32>,
    f16_buf: &mut Vec<u16>,
) -> io::Result<(u32, u32, u32, u32)> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC_RING_FRAME {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad ring frame magic"));
    }
    let seq_id = read_u32(r)?;
    let pos = read_u32(r)?;
    let count = read_u32(r)?;
    let flags = read_u32(r)?;
    let n_elem = (count as usize) * d;
    hidden_out.resize(n_elem, 0.0);
    if (flags & RING_FLAG_EXACT_F32) != 0 {
        read_f32_slice(r, hidden_out)?;
    } else {
        f16_buf.resize(n_elem, 0);
        read_u16_slice(r, f16_buf)?;
        for i in 0..n_elem {
            hidden_out[i] = f16_to_f32(f16_buf[i]);
        }
    }
    Ok((seq_id, pos, count, flags))
}

/// Run a non-zero pipeline ring stage (`rank > 0`) listening on `bind_addr`, executing
/// layers `layer_start..layer_end` on its own per-`seq_id` local `KvCache`, and forwarding
/// the residual vector over a persistent `TCP_NODELAY` connection to `next_addr`.
pub fn run_ring_worker(
    model: &RuntimeModel,
    bind_addr: &str,
    next_addr: &str,
    layer_start: usize,
    layer_end: usize,
    max_seq: usize,
    kv_prec: KvPrecision,
    threads: usize,
    stop: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("ring-worker bind {bind_addr}: {e}"))?;
    let actual_addr = listener.local_addr().map_err(|e| e.to_string())?;
    eprintln!(
        "[ring-worker] listening on {actual_addr} -> next={next_addr} (layers {layer_start}..{layer_end}, d={}, threads={threads})",
        model.cfg.hidden_size
    );

    if stop.is_some() {
        let _ = listener.set_nonblocking(true);
    }

    let d = model.cfg.hidden_size;
    let mut kvs: HashMap<u32, KvCache> = HashMap::new();
    let mut sc = DecodeScratch::new(&model.cfg, max_seq);
    let mut hidden_buf = Vec::with_capacity(d);
    let mut f16_buf = Vec::with_capacity(d);

    loop {
        if let Some(ref fl) = stop {
            if fl.load(Ordering::Relaxed) {
                break;
            }
        }
        let mut inc = match listener.accept() {
            Ok((s, _)) => {
                let _ = s.set_nonblocking(false);
                let _ = s.set_nodelay(true);
                s
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            Err(e) => return Err(format!("ring accept error: {e}")),
        };

        // Connect lazily to next hop (retry briefly for simultaneous ring startup)
        let mut out_stream = None;
        for _ in 0..50 {
            if let Ok(s) = TcpStream::connect(next_addr) {
                let _ = s.set_nodelay(true);
                out_stream = Some(s);
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let mut out = out_stream
            .ok_or_else(|| format!("ring-worker could not connect to next hop {next_addr}"))?;

        let mut br = BufReader::new(&mut inc);
        let mut bw = BufWriter::new(&mut out);

        loop {
            let (seq_id, pos, count, flags) = match read_ring_frame(&mut br, d, &mut hidden_buf, &mut f16_buf) {
                Ok(v) => v,
                Err(ref e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("ring read error: {e}")),
            };
            let kv = kvs
                .entry(seq_id)
                .or_insert_with(|| KvCache::new(&model.cfg, max_seq, kv_prec));
            if (flags & RING_FLAG_RESET_KV) != 0 {
                kv.reset();
            }
            for c in 0..(count as usize) {
                let off = c * d;
                sc.h.copy_from_slice(&hidden_buf[off..off + d]);
                model.step_layer_range(layer_start, layer_end, pos as usize + c, kv, &mut sc, threads);
                hidden_buf[off..off + d].copy_from_slice(&sc.h);
            }
            write_ring_frame(&mut bw, seq_id, pos, count, flags, &hidden_buf, &mut f16_buf)
                .map_err(|e| format!("ring write error: {e}"))?;
        }
    }
    Ok(())
}

/// Rank-0 pipeline ring driver: owns layers `0..layer_end`, embedding, and `lm_head`.
/// Supports both `b = 1` single-stream latency measurement and `M`-stream pipelined concurrency
/// (where `M >= N` eliminates the pipeline bubble across the N-node ring!).
pub struct RingBenchReport {
    pub steps: usize,
    pub streams: usize,
    pub generated_tokens: Vec<Vec<u32>>,
    pub agg_tok_s: f64,
    pub per_stream_tok_s: f64,
    pub mean_step_ms: f64,
    pub wire_bytes_per_hop: usize,
}

pub fn run_ring_driver(
    model: &RuntimeModel,
    return_bind_addr: &str,
    next_addr: &str,
    layer_end: usize,
    prompt: &[u32],
    gen_steps: usize,
    num_streams: usize,
    max_seq: usize,
    kv_prec: KvPrecision,
    threads: usize,
    exact_f32: bool,
) -> Result<RingBenchReport, String> {
    let return_listener = TcpListener::bind(return_bind_addr)
        .map_err(|e| format!("ring driver bind {return_bind_addr}: {e}"))?;

    // Connect forward to Rank 1
    let mut fwd_stream = None;
    for _ in 0..50 {
        if let Ok(s) = TcpStream::connect(next_addr) {
            let _ = s.set_nodelay(true);
            fwd_stream = Some(s);
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut fwd = fwd_stream.ok_or_else(|| format!("ring driver failed to connect to {next_addr}"))?;
    let mut bw = BufWriter::new(&mut fwd);

    let d = model.cfg.hidden_size;
    let flags_base = if exact_f32 { RING_FLAG_EXACT_F32 } else { 0 };
    let wire_bytes_per_hop = 20 + d * if exact_f32 { 4 } else { 2 };

    let mut kvs: Vec<KvCache> = (0..num_streams)
        .map(|_| KvCache::new(&model.cfg, max_seq, kv_prec))
        .collect();
    let mut sc = DecodeScratch::new(&model.cfg, max_seq);
    let mut f16_send = Vec::with_capacity(d);
    let mut hidden_recv = Vec::with_capacity(d);
    let mut f16_recv = Vec::with_capacity(d);

    // Wait for Rank N-1 to connect back on first frame!
    // Send the very first token of stream 0 so Rank 1..N-1 establish their forward links back to us.
    let mut ret_reader: Option<BufReader<TcpStream>> = None;

    // 1. Prompt prefill across the ring (sequential per prompt token, pipelined across streams!)
    let mut cur_tokens = vec![0u32; num_streams];
    for (p_idx, &tok) in prompt.iter().enumerate() {
        for s in 0..num_streams {
            let fl = flags_base | if p_idx == 0 { RING_FLAG_RESET_KV } else { 0 };
            model.embed_token_into(tok, &mut sc.h);
            model.step_layer_range(0, layer_end, p_idx, &mut kvs[s], &mut sc, threads);
            write_ring_frame(&mut bw, s as u32, p_idx as u32, 1, fl, &sc.h, &mut f16_send)
                .map_err(|e| e.to_string())?;
        }
        if ret_reader.is_none() {
            let (rs, _) = return_listener.accept().map_err(|e| e.to_string())?;
            let _ = rs.set_nodelay(true);
            ret_reader = Some(BufReader::new(rs));
        }
        let br = ret_reader.as_mut().unwrap();
        let is_last_prompt = p_idx + 1 == prompt.len();
        for _ in 0..num_streams {
            let (sid, _pos, _cnt, _fl) =
                read_ring_frame(br, d, &mut hidden_recv, &mut f16_recv).map_err(|e| e.to_string())?;
            if is_last_prompt {
                sc.h.copy_from_slice(&hidden_recv[..d]);
                model.finalize_hidden(&mut sc, true, threads);
                cur_tokens[sid as usize] = argmax_f32(&sc.logits);
            }
        }
    }

    // 2. Timed autoregressive decode with `num_streams` pipelined in flight around the ring!
    let mut generated: Vec<Vec<u32>> = (0..num_streams).map(|s| vec![cur_tokens[s]]).collect();
    let br = ret_reader.as_mut().unwrap();
    let t0 = Instant::now();
    for step in 0..gen_steps {
        let pos = prompt.len() + step;
        // Inject all `num_streams` tokens back-to-back into Stage 0 -> Stage 1 -> ... -> Stage N-1
        // so all N stages compute simultaneously (zero bubble when num_streams >= N!).
        for s in 0..num_streams {
            model.embed_token_into(cur_tokens[s], &mut sc.h);
            model.step_layer_range(0, layer_end, pos, &mut kvs[s], &mut sc, threads);
            write_ring_frame(&mut bw, s as u32, pos as u32, 1, flags_base, &sc.h, &mut f16_send)
                .map_err(|e| e.to_string())?;
        }
        for _ in 0..num_streams {
            let (sid, _pos, _cnt, _fl) =
                read_ring_frame(br, d, &mut hidden_recv, &mut f16_recv).map_err(|e| e.to_string())?;
            sc.h.copy_from_slice(&hidden_recv[..d]);
            model.finalize_hidden(&mut sc, true, threads);
            let next_tok = argmax_f32(&sc.logits);
            cur_tokens[sid as usize] = next_tok;
            if step + 1 < gen_steps {
                generated[sid as usize].push(next_tok);
            }
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let total_toks = (gen_steps * num_streams) as f64;

    Ok(RingBenchReport {
        steps: gen_steps,
        streams: num_streams,
        generated_tokens: generated,
        agg_tok_s: total_toks / elapsed_s,
        per_stream_tok_s: (gen_steps as f64) / elapsed_s,
        mean_step_ms: (elapsed_s / gen_steps.max(1) as f64) * 1e3,
        wire_bytes_per_hop,
    })
}

// =============================================================================
// 3B. Self-Organizing Heterogeneous Ring Engine (`ring-node` + `auto-ring`)
// =============================================================================

/// Hardware capabilities measured live from any arbitrary heterogeneous node.
#[derive(Clone, Debug)]
pub struct NodeProbe {
    pub addr: String,
    /// Measured sustained single-stream layer throughput (layers / sec on this node).
    pub layers_per_sec: f64,
    /// Available RAM budget for model layers + KV cache (MiB).
    pub avail_ram_mb: u64,
    /// Active compute threads / backend label (e.g. "x86_64-avx512", "arm64-neon").
    pub threads: usize,
    pub backend: String,
    /// Measured TCP RTT from coordinator (ms).
    pub rtt_ms: f64,
}

#[derive(Clone, Debug)]
pub struct StageAssignment {
    pub addr: String,
    pub layer_start: usize,
    pub layer_end: usize,
    pub next_addr: String,
    pub layers_per_sec: f64,
    pub est_stage_ms: f64,
    pub avail_ram_mb: u64,
    pub backend: String,
}

#[derive(Clone, Debug)]
pub struct RingPlan {
    pub total_layers: usize,
    pub stages: Vec<StageAssignment>,
    /// Bottleneck stage time (ms) of the optimal bandwidth-proportional split.
    pub bottleneck_ms: f64,
    /// Bottleneck stage time (ms) of a naive uniform `L/N` split across the same nodes.
    pub naive_uniform_bottleneck_ms: f64,
    /// Exact throughput speedup over naive uniform splitting (`naive / optimal`).
    pub speedup_vs_uniform: f64,
}

/// Detect available system RAM in MiB (Linux `/proc/meminfo`, macOS `sysctl`, fallback 16 GiB).
pub fn detect_avail_ram_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        return kb / 1024;
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = std::str::from_utf8(&out.stdout) {
                if let Ok(bytes) = s.trim().parse::<u64>() {
                    // Reserve ~25% for OS/sandbox headroom
                    return (bytes * 3 / 4) / (1024 * 1024);
                }
            }
        }
    }
    16384
}

/// Provably optimal discrete min-max layer partition across arbitrary heterogeneous nodes.
///
/// Minimizes bottleneck stage time `max_i (L_i / speed_i)` subject to `sum(L_i) == total_layers`
/// and `L_i * layer_ram_mb <= avail_ram_mb[i]`. Nodes that receive `0` layers (e.g. dead or
/// insufficient RAM) are automatically excluded from the active ring.
pub fn plan_hetero_ring(
    total_layers: usize,
    layer_ram_mb: f64,
    nodes: &[NodeProbe],
    driver_return_addr: &str,
) -> Result<RingPlan, String> {
    if total_layers == 0 {
        return Err("total_layers must be > 0".to_string());
    }
    if nodes.is_empty() {
        return Err("no reachable nodes to form a ring".to_string());
    }

    // Order nodes by RTT to keep rack-local / low-latency peers adjacent in the ring
    let mut ordered: Vec<NodeProbe> = nodes.to_vec();
    ordered.sort_by(|a, b| a.rtt_ms.total_cmp(&b.rtt_ms));

    let n = ordered.len();
    let max_layers: Vec<usize> = ordered
        .iter()
        .map(|nd| {
            if layer_ram_mb <= 0.0 {
                total_layers
            } else {
                ((nd.avail_ram_mb as f64) / layer_ram_mb).floor() as usize
            }
        })
        .collect();

    let total_cap: usize = max_layers.iter().sum();
    if total_cap < total_layers {
        return Err(format!(
            "insufficient aggregate cluster RAM: can hold {total_cap} layers, need {total_layers} ({layer_ram_mb:.1} MiB/layer)"
        ));
    }

    // Greedy discrete water-filling: provably globally optimal for min_max (L_i / speed_i)!
    let mut counts = vec![0usize; n];
    for _ in 0..total_layers {
        let mut best_idx = None;
        let mut best_time = f64::INFINITY;
        for i in 0..n {
            if counts[i] >= max_layers[i] {
                continue;
            }
            let spd = ordered[i].layers_per_sec.max(1e-6);
            let candidate_ms = ((counts[i] + 1) as f64 / spd) * 1e3;
            if candidate_ms < best_time {
                best_time = candidate_ms;
                best_idx = Some(i);
            }
        }
        let idx = best_idx.ok_or("failed to assign layer within RAM constraints")?;
        counts[idx] += 1;
    }

    // Compare against naive uniform split across active nodes
    let active_indices: Vec<usize> = (0..n).filter(|&i| counts[i] > 0).collect();
    let k_active = active_indices.len();
    let base_u = total_layers / k_active;
    let rem_u = total_layers % k_active;
    let mut naive_bottleneck = 0.0f64;
    for (pos, &i) in active_indices.iter().enumerate() {
        let ul = base_u + if pos < rem_u { 1 } else { 0 };
        let ms = (ul as f64 / ordered[i].layers_per_sec.max(1e-6)) * 1e3;
        if ms > naive_bottleneck {
            naive_bottleneck = ms;
        }
    }

    // Build contiguous stage assignments wired in a closed ring returning to `driver_return_addr`
    let mut stages = Vec::with_capacity(k_active);
    let mut cur_layer = 0usize;
    let mut opt_bottleneck = 0.0f64;
    for (pos, &i) in active_indices.iter().enumerate() {
        let cnt = counts[i];
        let l_start = cur_layer;
        let l_end = cur_layer + cnt;
        cur_layer = l_end;
        let next_addr = if pos + 1 < k_active {
            ordered[active_indices[pos + 1]].addr.clone()
        } else {
            driver_return_addr.to_string()
        };
        let stage_ms = (cnt as f64 / ordered[i].layers_per_sec.max(1e-6)) * 1e3;
        if stage_ms > opt_bottleneck {
            opt_bottleneck = stage_ms;
        }
        stages.push(StageAssignment {
            addr: ordered[i].addr.clone(),
            layer_start: l_start,
            layer_end: l_end,
            next_addr,
            layers_per_sec: ordered[i].layers_per_sec,
            est_stage_ms: stage_ms,
            avail_ram_mb: ordered[i].avail_ram_mb,
            backend: ordered[i].backend.clone(),
        });
    }

    Ok(RingPlan {
        total_layers,
        stages,
        bottleneck_ms: opt_bottleneck,
        naive_uniform_bottleneck_ms: naive_bottleneck,
        speedup_vs_uniform: naive_bottleneck / opt_bottleneck.max(1e-9),
    })
}

/// Measure real sustained layers/sec on this node by timing `step_layer_range` on layer 0.
pub fn benchmark_node_layers_per_sec(
    model: &RuntimeModel,
    threads: usize,
    probe_iters: usize,
) -> f64 {
    let probe_seq = 32usize.min(model.max_seq).max(4);
    let mut kv = KvCache::new(&model.cfg, probe_seq, KvPrecision::I8);
    let mut sc = DecodeScratch::new(&model.cfg, probe_seq);
    model.embed_token_into(1, &mut sc.h);
    // Warmup 2 calls
    for w in 0..2 {
        model.step_layer_range(0, 1, w, &mut kv, &mut sc, threads);
    }
    let iters = probe_iters.max(4);
    let n_l = model.cfg.num_hidden_layers.min(4);
    let t0 = Instant::now();
    for it in 0..iters {
        let pos = 2 + (it % (probe_seq - 2));
        model.step_layer_range(0, n_l, pos, &mut kv, &mut sc, threads);
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    ((iters * n_l) as f64) / elapsed_s
}

#[derive(Clone)]
pub enum NodeModelSource {
    /// Lazily load ONLY the coordinator-assigned layer slice `[layer_start..layer_end)` from disk
    /// (`.gguf` O(1) seek or `.fspr` streaming drop) — probes Layer 0 only on startup!
    Checkpoint(std::path::PathBuf),
    /// In-memory source (synthetic/unit tests); slices `layer_start..layer_end` on assignment.
    InMemory(Arc<RuntimeModel>),
}

impl NodeModelSource {
    fn load_slice(&self, max_seq: usize, layer_start: usize, layer_end: usize) -> Result<RuntimeModel, String> {
        match self {
            Self::Checkpoint(p) => {
                let (mut m, _, _) = RuntimeModel::load_checkpoint_layer_slice(p, max_seq, layer_start, layer_end)?;
                m.set_act_qmax(127);
                Ok(m)
            }
            Self::InMemory(m) => {
                let mut s = m.slice_layers(layer_start, layer_end)?;
                s.set_act_qmax(127);
                Ok(s)
            }
        }
    }
}

enum LoadedSliceEngine {
    Cpu {
        model: RuntimeModel,
        kvs: HashMap<u32, KvCache>,
        sc: DecodeScratch,
        kv_prec: KvPrecision,
        threads: usize,
        max_seq: usize,
    },
    Gpu {
        gpu: GpuRuntime,
        d: usize,
        max_seq: usize,
        slot_map: HashMap<u32, usize>,
        next_slot: usize,
    },
}

impl LoadedSliceEngine {
    fn build(
        source: &NodeModelSource,
        layer_start: usize,
        layer_end: usize,
        max_seq: usize,
        kv_prec: KvPrecision,
        threads: usize,
        use_gpu: bool,
    ) -> Result<Self, String> {
        let model = source.load_slice(max_seq, layer_start, layer_end)?;
        if use_gpu {
            let d = model.cfg.hidden_size;
            let gpu = GpuRuntime::from_model_owned(model)?;
            gpu.set_act_qmax(127.0);
            gpu.set_kv_mode(crate::metal_rt::MetalKvMode::F16);
            Ok(Self::Gpu {
                gpu,
                d,
                max_seq,
                slot_map: HashMap::new(),
                next_slot: 0,
            })
        } else {
            let sc = DecodeScratch::new(&model.cfg, max_seq);
            Ok(Self::Cpu {
                model,
                kvs: HashMap::new(),
                sc,
                kv_prec,
                threads,
                max_seq,
            })
        }
    }

    fn hidden_size(&self) -> usize {
        match self {
            Self::Cpu { model, .. } => model.cfg.hidden_size,
            Self::Gpu { d, .. } => *d,
        }
    }

    fn step(&mut self, seq_id: u32, pos: usize, reset_kv: bool, hidden: &mut [f32]) {
        match self {
            Self::Cpu { model, kvs, sc, kv_prec, threads, max_seq } => {
                let kv = kvs
                    .entry(seq_id)
                    .or_insert_with(|| KvCache::new(&model.cfg, *max_seq, *kv_prec));
                if reset_kv {
                    kv.reset();
                }
                let n_layers = model.cfg.num_hidden_layers;
                sc.h.copy_from_slice(hidden);
                model.step_layer_range(0, n_layers, pos, kv, sc, *threads);
                hidden.copy_from_slice(&sc.h);
            }
            Self::Gpu { gpu, max_seq, slot_map, next_slot, .. } => {
                let slot = *slot_map.entry(seq_id).or_insert_with(|| {
                    let s = *next_slot;
                    *next_slot += 1;
                    s
                });
                let kv_offset = slot * (*max_seq);
                gpu.step_hidden(pos, kv_offset, hidden);
            }
        }
    }
}

/// Measure real sustained layers/sec on this node (CPU or GPU) by loading ONLY Layer 0
/// (`0..1`), timing 6 forward passes, and dropping Layer 0 immediately afterward!
pub fn probe_source_layers_per_sec(
    source: &NodeModelSource,
    threads: usize,
    use_gpu: bool,
) -> Result<(f64, String), String> {
    let probe_seq = 32usize;
    let mut eng = LoadedSliceEngine::build(source, 0, 1, probe_seq, KvPrecision::I8, threads, use_gpu)?;
    let d = eng.hidden_size();
    let mut hidden = vec![0.05f32; d];
    for w in 0..2 {
        eng.step(0, w, w == 0, &mut hidden);
    }
    let iters = 6usize;
    let t0 = Instant::now();
    for it in 0..iters {
        eng.step(0, 2 + it, false, &mut hidden);
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let lps = (iters as f64) / elapsed_s;
    let backend = match &eng {
        LoadedSliceEngine::Cpu { .. } => format!("{}-{}t", twindragon_kernels::active_simd_backend(), threads),
        LoadedSliceEngine::Gpu { gpu, .. } => format!("{}-gpu", gpu.backend_name()),
    };
    Ok((lps, backend))
}

struct NodeAssignmentState {
    layer_start: usize,
    layer_end: usize,
    next_addr: String,
    engine: Option<Arc<Mutex<LoadedSliceEngine>>>,
}

/// Self-probing, lazy-loading, CPU-or-GPU heterogeneous ring daemon (`twindragon-runtime ring-node`).
///
/// Startup only loads **Layer 0** (~1/L of the model) to measure real speed, then drops it.
/// On `CMD_ASSIGN(layer_start..layer_end)`, lazily streams **only** `[layer_start..layer_end)`
/// into CPU RAM or GPU VRAM (Metal/CUDA), enabling skinny laptops and stray GPUs to join giant rings!
pub fn run_hetero_ring_node(
    source: NodeModelSource,
    bind_addr: &str,
    max_seq: usize,
    kv_prec: KvPrecision,
    threads: usize,
    use_gpu: bool,
    ram_cap_mb_override: Option<u64>,
    speed_override_lps: Option<f64>,
    stop: Option<Arc<AtomicBool>>,
) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("ring-node bind {bind_addr}: {e}"))?;
    let actual_addr = listener.local_addr().map_err(|e| e.to_string())?;
    let (probed_lps, backend_name) = if let Some(ov) = speed_override_lps {
        let bn = if use_gpu {
            if cfg!(target_os = "macos") {
                "metal-gpu".to_string()
            } else {
                "cuda-gpu".to_string()
            }
        } else {
            format!("{}-{}t", twindragon_kernels::active_simd_backend(), threads)
        };
        (ov, bn)
    } else {
        probe_source_layers_per_sec(&source, threads, use_gpu)?
    };
    let avail_ram_mb = ram_cap_mb_override.unwrap_or_else(detect_avail_ram_mb);
    eprintln!(
        "[ring-node] listening on {actual_addr} | backend={backend_name} | speed={probed_lps:.1} layers/s | ram={avail_ram_mb} MiB (lazy-slice={})",
        matches!(source, NodeModelSource::Checkpoint(_))
    );

    if stop.is_some() {
        let _ = listener.set_nonblocking(true);
    }

    let assign_state = Arc::new(Mutex::new(NodeAssignmentState {
        layer_start: 0,
        layer_end: 0,
        next_addr: String::new(),
        engine: None,
    }));

    loop {
        if let Some(ref fl) = stop {
            if fl.load(Ordering::Relaxed) {
                break;
            }
        }
        let mut stream = match listener.accept() {
            Ok((s, _)) => {
                let _ = s.set_nonblocking(false);
                let _ = s.set_nodelay(true);
                s
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            Err(e) => return Err(format!("ring-node accept error: {e}")),
        };

        let mut magic = [0u8; 4];
        if stream.read_exact(&mut magic).is_err() {
            continue;
        }

        if &magic == MAGIC_RING_CTRL {
            let cmd = match read_u32(&mut stream) {
                Ok(c) => c,
                Err(_) => continue,
            };
            match cmd {
                CTRL_CMD_PING => {
                    let _ = write_u32(&mut stream, STATUS_OK);
                    let _ = stream.flush();
                }
                CTRL_CMD_PROBE => {
                    let b_bytes = backend_name.as_bytes();
                    let _ = write_u32(&mut stream, STATUS_OK);
                    let _ = write_u64(&mut stream, probed_lps.to_bits());
                    let _ = write_u64(&mut stream, avail_ram_mb);
                    let _ = write_u32(&mut stream, threads as u32);
                    let _ = write_u32(&mut stream, b_bytes.len() as u32);
                    let _ = stream.write_all(b_bytes);
                    let _ = stream.flush();
                }
                CTRL_CMD_ASSIGN => {
                    let l_start = read_u32(&mut stream).unwrap_or(0) as usize;
                    let l_end = read_u32(&mut stream).unwrap_or(0) as usize;
                    let addr_len = read_u32(&mut stream).unwrap_or(0) as usize;
                    let mut abuf = vec![0u8; addr_len.min(512)];
                    if stream.read_exact(&mut abuf).is_ok() {
                        if let Ok(next_s) = String::from_utf8(abuf) {
                            let need_reload = {
                                let g = assign_state.lock().unwrap();
                                g.engine.is_none() || g.layer_start != l_start || g.layer_end != l_end
                            };
                            let status = if need_reload {
                                // Drop previous slice first so peak RAM stays <= 1 slice!
                                {
                                    let mut g = assign_state.lock().unwrap();
                                    g.engine = None;
                                }
                                let t_ld = Instant::now();
                                match LoadedSliceEngine::build(
                                    &source, l_start, l_end, max_seq, kv_prec, threads, use_gpu,
                                ) {
                                    Ok(eng) => {
                                        eprintln!(
                                            "[ring-node {actual_addr}] lazily loaded layers {l_start}..{l_end} ({backend_name}) in {:.2}s",
                                            t_ld.elapsed().as_secs_f64()
                                        );
                                        let mut g = assign_state.lock().unwrap();
                                        g.layer_start = l_start;
                                        g.layer_end = l_end;
                                        g.next_addr = next_s;
                                        g.engine = Some(Arc::new(Mutex::new(eng)));
                                        STATUS_OK
                                    }
                                    Err(e) => {
                                        eprintln!("[ring-node {actual_addr}] lazy slice load failed: {e}");
                                        STATUS_ERR
                                    }
                                }
                            } else {
                                let mut g = assign_state.lock().unwrap();
                                g.next_addr = next_s;
                                STATUS_OK
                            };
                            let _ = write_u32(&mut stream, status);
                            let _ = stream.flush();
                        }
                    }
                }
                _ => {
                    let _ = write_u32(&mut stream, STATUS_ERR);
                    let _ = stream.flush();
                }
            }
        } else if &magic == MAGIC_RING_FRAME {
            let (next_addr, eng_opt) = {
                let g = assign_state.lock().unwrap();
                (g.next_addr.clone(), g.engine.clone())
            };
            let Some(eng_arc) = eng_opt else {
                eprintln!("[ring-node {actual_addr}] received data frame before CMD_ASSIGN");
                continue;
            };
            std::thread::spawn(move || {
                let d = eng_arc.lock().unwrap().hidden_size();
                let mut hidden_buf = Vec::with_capacity(d);
                let mut f16_buf = Vec::with_capacity(d);

                let mut out_opt = None;
                for _ in 0..40 {
                    if let Ok(s) = TcpStream::connect(&next_addr) {
                        let _ = s.set_nodelay(true);
                        out_opt = Some(s);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                let mut out = match out_opt {
                    Some(s) => s,
                    None => {
                        eprintln!("[ring-node] failed to connect to next hop {next_addr}");
                        return;
                    }
                };
                let mut br = BufReader::new(&mut stream);
                let mut bw = BufWriter::new(&mut out);

                let mut first = true;
                loop {
                    let (seq_id, pos, count, flags) = if first {
                        first = false;
                        let Ok(seq_id) = read_u32(&mut br) else { break };
                        let Ok(pos) = read_u32(&mut br) else { break };
                        let Ok(count) = read_u32(&mut br) else { break };
                        let Ok(flags) = read_u32(&mut br) else { break };
                        let n_elem = (count as usize) * d;
                        hidden_buf.resize(n_elem, 0.0);
                        let rd_ok = if (flags & RING_FLAG_EXACT_F32) != 0 {
                            read_f32_slice(&mut br, &mut hidden_buf).is_ok()
                        } else {
                            f16_buf.resize(n_elem, 0);
                            if read_u16_slice(&mut br, &mut f16_buf).is_ok() {
                                for i in 0..n_elem {
                                    hidden_buf[i] = f16_to_f32(f16_buf[i]);
                                }
                                true
                            } else {
                                false
                            }
                        };
                        if !rd_ok {
                            break;
                        }
                        (seq_id, pos, count, flags)
                    } else {
                        match read_ring_frame(&mut br, d, &mut hidden_buf, &mut f16_buf) {
                            Ok(v) => v,
                            Err(_) => break,
                        }
                    };

                    {
                        let mut eng = eng_arc.lock().unwrap();
                        let reset_kv = (flags & RING_FLAG_RESET_KV) != 0;
                        for c in 0..(count as usize) {
                            let off = c * d;
                            eng.step(seq_id, pos as usize + c, reset_kv && c == 0, &mut hidden_buf[off..off + d]);
                        }
                    }
                    if write_ring_frame(&mut bw, seq_id, pos, count, flags, &hidden_buf, &mut f16_buf).is_err() {
                        break;
                    }
                }
            });
        }
    }
    Ok(())
}

/// Probe a candidate `ring-node` over TCP (`CTRL_CMD_PROBE`), returning `None` if unreachable.
pub fn probe_ring_node(addr: &str, timeout: Duration) -> Option<NodeProbe> {
    let sock = addr.to_socket_addrs().ok()?.next()?;
    let t0 = Instant::now();
    let mut s = TcpStream::connect_timeout(&sock, timeout).ok()?;
    let _ = s.set_nodelay(true);
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));
    s.write_all(MAGIC_RING_CTRL).ok()?;
    write_u32(&mut s, CTRL_CMD_PROBE).ok()?;
    s.flush().ok()?;
    let st = read_u32(&mut s).ok()?;
    if st != STATUS_OK {
        return None;
    }
    let lps = f64::from_bits(read_u64(&mut s).ok()?);
    let avail_ram_mb = read_u64(&mut s).ok()?;
    let threads = read_u32(&mut s).ok()? as usize;
    let blen = read_u32(&mut s).ok()? as usize;
    let mut bbuf = vec![0u8; blen.min(128)];
    s.read_exact(&mut bbuf).ok()?;
    let rtt_ms = t0.elapsed().as_secs_f64() * 1e3;
    let backend = String::from_utf8(bbuf).unwrap_or_else(|_| "unknown".to_string());
    Some(NodeProbe {
        addr: addr.to_string(),
        layers_per_sec: lps,
        avail_ram_mb,
        threads,
        backend,
        rtt_ms,
    })
}

/// Push a dynamic layer-slice + next-hop assignment to a `ring-node` (`CTRL_CMD_ASSIGN`).
pub fn assign_ring_node(stage: &StageAssignment, timeout: Duration) -> Result<(), String> {
    let sock = stage
        .addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}: {e}", stage.addr))?
        .next()
        .ok_or_else(|| format!("no addr for {}", stage.addr))?;
    let mut s = TcpStream::connect_timeout(&sock, timeout)
        .map_err(|e| format!("connect {}: {e}", stage.addr))?;
    let _ = s.set_nodelay(true);
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));
    s.write_all(MAGIC_RING_CTRL).map_err(|e| e.to_string())?;
    write_u32(&mut s, CTRL_CMD_ASSIGN).map_err(|e| e.to_string())?;
    write_u32(&mut s, stage.layer_start as u32).map_err(|e| e.to_string())?;
    write_u32(&mut s, stage.layer_end as u32).map_err(|e| e.to_string())?;
    let nb = stage.next_addr.as_bytes();
    write_u32(&mut s, nb.len() as u32).map_err(|e| e.to_string())?;
    s.write_all(nb).map_err(|e| e.to_string())?;
    s.flush().map_err(|e| e.to_string())?;
    let st = read_u32(&mut s).map_err(|e| e.to_string())?;
    if st != STATUS_OK {
        return Err(format!("assign rejected by {} (status={st})", stage.addr));
    }
    Ok(())
}

/// Discover arbitrary reachable `ring-node` peers in parallel, compute the provably optimal
/// bandwidth-proportional layer plan, assign every node dynamically, and execute a multi-stream
/// pipelined decode run (with coordinator handling only `embed_token` + `finalize_hidden`!).
pub fn run_auto_ring(
    model: &RuntimeModel,
    candidate_addrs: &[String],
    return_bind_addr: &str,
    prompt: &[u32],
    gen_steps: usize,
    num_streams: usize,
    max_seq: usize,
    threads: usize,
    exact_f32: bool,
) -> Result<(RingPlan, RingBenchReport), String> {
    let probe_timeout = Duration::from_secs(3);
    // 1. Probe all candidate nodes in parallel (automatically drops unreachable/dead nodes!)
    let mut handles = Vec::new();
    for addr in candidate_addrs {
        let a = addr.clone();
        handles.push(std::thread::spawn(move || probe_ring_node(&a, probe_timeout)));
    }
    let mut alive = Vec::new();
    for h in handles {
        if let Ok(Some(p)) = h.join() {
            alive.push(p);
        }
    }
    if alive.is_empty() {
        return Err("auto-ring: zero candidate ring-nodes responded to PROBE".to_string());
    }

    // Bind return listener first so ephemeral `:0` resolves to an actual port!
    let return_listener = TcpListener::bind(return_bind_addr)
        .map_err(|e| format!("auto-ring bind {return_bind_addr}: {e}"))?;
    let actual_return_addr = return_listener.local_addr().map_err(|e| e.to_string())?.to_string();

    let layer_ram_mb = (model.body_bytes() as f64)
        / (model.cfg.num_hidden_layers.max(1) as f64)
        / (1024.0 * 1024.0);
    let plan = plan_hetero_ring(
        model.cfg.num_hidden_layers,
        layer_ram_mb,
        &alive,
        &actual_return_addr,
    )?;

    // 2. Push dynamic layer assignments to all active ring nodes (in parallel so lazy loads overlap!)
    let assign_timeout = Duration::from_secs(120);
    let mut assign_handles = Vec::new();
    for st in &plan.stages {
        let st_c = st.clone();
        assign_handles.push(std::thread::spawn(move || assign_ring_node(&st_c, assign_timeout)));
    }
    for h in assign_handles {
        h.join().map_err(|_| "assign thread panicked".to_string())??;
    }

    // 3. Connect to Stage 0 and drive prompt + pipelined multi-stream decode!
    let first_addr = &plan.stages[0].addr;
    let mut fwd = TcpStream::connect(first_addr)
        .map_err(|e| format!("auto-ring connect stage 0 ({first_addr}): {e}"))?;
    let _ = fwd.set_nodelay(true);
    let mut bw = BufWriter::new(&mut fwd);

    let d = model.cfg.hidden_size;
    let flags_base = if exact_f32 { RING_FLAG_EXACT_F32 } else { 0 };
    let wire_bytes_per_hop = 20 + d * if exact_f32 { 4 } else { 2 };

    let mut sc = DecodeScratch::new(&model.cfg, max_seq);
    let mut f16_send = Vec::with_capacity(d);
    let mut hidden_recv = Vec::with_capacity(d);
    let mut f16_recv = Vec::with_capacity(d);
    let mut ret_reader: Option<BufReader<TcpStream>> = None;

    let mut cur_tokens = vec![0u32; num_streams];
    for (p_idx, &tok) in prompt.iter().enumerate() {
        for s in 0..num_streams {
            let fl = flags_base | if p_idx == 0 { RING_FLAG_RESET_KV } else { 0 };
            model.embed_token_into(tok, &mut sc.h);
            write_ring_frame(&mut bw, s as u32, p_idx as u32, 1, fl, &sc.h, &mut f16_send)
                .map_err(|e| e.to_string())?;
        }
        if ret_reader.is_none() {
            let (rs, _) = return_listener.accept().map_err(|e| e.to_string())?;
            let _ = rs.set_nodelay(true);
            ret_reader = Some(BufReader::new(rs));
        }
        let br = ret_reader.as_mut().unwrap();
        let is_last = p_idx + 1 == prompt.len();
        for _ in 0..num_streams {
            let (sid, _pos, _cnt, _fl) =
                read_ring_frame(br, d, &mut hidden_recv, &mut f16_recv).map_err(|e| e.to_string())?;
            if is_last {
                sc.h.copy_from_slice(&hidden_recv[..d]);
                model.finalize_hidden(&mut sc, true, threads);
                cur_tokens[sid as usize] = argmax_f32(&sc.logits);
            }
        }
    }

    let mut generated: Vec<Vec<u32>> = (0..num_streams).map(|s| vec![cur_tokens[s]]).collect();
    let br = ret_reader.as_mut().unwrap();
    let t0 = Instant::now();
    for step in 0..gen_steps {
        let pos = prompt.len() + step;
        for s in 0..num_streams {
            model.embed_token_into(cur_tokens[s], &mut sc.h);
            write_ring_frame(&mut bw, s as u32, pos as u32, 1, flags_base, &sc.h, &mut f16_send)
                .map_err(|e| e.to_string())?;
        }
        for _ in 0..num_streams {
            let (sid, _pos, _cnt, _fl) =
                read_ring_frame(br, d, &mut hidden_recv, &mut f16_recv).map_err(|e| e.to_string())?;
            sc.h.copy_from_slice(&hidden_recv[..d]);
            model.finalize_hidden(&mut sc, true, threads);
            let next_tok = argmax_f32(&sc.logits);
            cur_tokens[sid as usize] = next_tok;
            if step + 1 < gen_steps {
                generated[sid as usize].push(next_tok);
            }
        }
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let total_toks = (gen_steps * num_streams) as f64;

    Ok((
        plan,
        RingBenchReport {
            steps: gen_steps,
            streams: num_streams,
            generated_tokens: generated,
            agg_tok_s: total_toks / elapsed_s,
            per_stream_tok_s: (gen_steps as f64) / elapsed_s,
            mean_step_ms: (elapsed_s / gen_steps.max(1) as f64) * 1e3,
            wire_bytes_per_hop,
        },
    ))
}

// =============================================================================
// 4. Built-in Unit & Localhost Integration Tests (Zero Cloud Spend!)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{QuantProfile, RopeScaling};

    fn tiny_cfg(n_layers: usize) -> ModelConfig {
        ModelConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: n_layers,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            vocab_size: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        }
    }

    #[test]
    fn test_striped_prefill_offload_and_delta_bit_exact_parity() {
        let cfg = tiny_cfg(8);
        let max_seq = 64;
        let model_srv = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::H4DotA7, 0xCAFE_1234);
        let model_cli = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::H4DotA7, 0xCAFE_1234);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);

        let backend = PrefillBackend::Cpu {
            kv: KvCache::new(&cfg, max_seq, KvPrecision::I8),
            sc: DecodeScratch::new(&cfg, max_seq),
            model: model_srv,
            threads: 2,
        };
        let srv_handle = std::thread::spawn(move || {
            serve_prefill_with_listener(
                listener,
                backend,
                PrefillServerConfig::default(),
                Some(stop_srv),
            )
            .unwrap();
        });

        // Reference: local CPU cold prefill + 4 decode tokens + delta prefill + 4 decode tokens
        let prompt1: Vec<u32> = (10..26).collect();
        let delta2: Vec<u32> = (30..38).collect();

        let mut kv_ref = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_ref = DecodeScratch::new(&cfg, max_seq);
        let (mut pos_ref, _) = model_cli.prefill(&prompt1, 0, &mut kv_ref, &mut sc_ref, 2);
        let mut toks_ref = vec![argmax_f32(&sc_ref.logits)];
        for _ in 0..4 {
            let t = *toks_ref.last().unwrap();
            model_cli.step_token(t, pos_ref, &mut kv_ref, &mut sc_ref, true, 2);
            toks_ref.push(argmax_f32(&sc_ref.logits));
            pos_ref += 1;
        }
        // Delta prefill on reference
        let (mut pos_ref2, _) = model_cli.prefill(&delta2, pos_ref, &mut kv_ref, &mut sc_ref, 2);
        toks_ref.push(argmax_f32(&sc_ref.logits));
        for _ in 0..4 {
            let t = *toks_ref.last().unwrap();
            model_cli.step_token(t, pos_ref2, &mut kv_ref, &mut sc_ref, true, 2);
            toks_ref.push(argmax_f32(&sc_ref.logits));
            pos_ref2 += 1;
        }

        // Offloaded client with 4 parallel TCP stripes!
        let client = PrefillClient::new(OffloadPolicy {
            prefill_addr: Some(addr.clone()),
            base_threshold: 4,
            burst_threshold: 4,
            stripes: 4,
            ..Default::default()
        });
        let mut kv_off = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_off = DecodeScratch::new(&cfg, max_seq);

        let out1 = client.prefill_or_fallback(&model_cli, &prompt1, 0, &mut kv_off, &mut sc_off, 2, true);
        assert!(out1.offloaded && !out1.fallback_to_cpu);
        assert!(out1.wire_bytes > 0);
        let mut toks_off = vec![argmax_f32(&sc_off.logits)];
        let mut pos_off = prompt1.len();
        for _ in 0..4 {
            let t = *toks_off.last().unwrap();
            model_cli.step_token(t, pos_off, &mut kv_off, &mut sc_off, true, 2);
            toks_off.push(argmax_f32(&sc_off.logits));
            pos_off += 1;
        }

        // Offloaded delta prefill (uploads prefix KV -> remote prefills delta -> downloads delta KV!)
        let out2 = client.prefill_or_fallback(&model_cli, &delta2, pos_off, &mut kv_off, &mut sc_off, 2, true);
        assert!(out2.offloaded && !out2.fallback_to_cpu);
        toks_off.push(argmax_f32(&sc_off.logits));
        let mut pos_off2 = pos_off + delta2.len();
        for _ in 0..4 {
            let t = *toks_off.last().unwrap();
            model_cli.step_token(t, pos_off2, &mut kv_off, &mut sc_off, true, 2);
            toks_off.push(argmax_f32(&sc_off.logits));
            pos_off2 += 1;
        }

        assert_eq!(toks_ref, toks_off, "striped remote prefill + local CPU decode must match bit-for-bit!");

        // Now kill the prefill server and prove automatic graceful fallback to local CPU!
        stop.store(true, Ordering::Relaxed);
        srv_handle.join().unwrap();

        let mut kv_fb = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_fb = DecodeScratch::new(&cfg, max_seq);
        let out_fb = client.prefill_or_fallback(&model_cli, &prompt1, 0, &mut kv_fb, &mut sc_fb, 2, true);
        assert!(!out_fb.offloaded && out_fb.fallback_to_cpu);
        assert_eq!(out_fb.first_argmax, toks_ref[0], "CPU fallback must produce exact same token!");
    }

    #[test]
    fn test_4_node_tcp_pipeline_ring_exact_parity() {
        let cfg = tiny_cfg(8);
        let max_seq = 64;
        let prompt: Vec<u32> = vec![5, 11, 17, 23, 29, 31];
        let gen_steps = 6;

        // Reference single-node decode
        let model_ref = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::H4DotA7, 0xBEEF_5678);
        let mut kv_ref = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_ref = DecodeScratch::new(&cfg, max_seq);
        for (i, &tok) in prompt.iter().enumerate() {
            model_ref.step_token(tok, i, &mut kv_ref, &mut sc_ref, i + 1 == prompt.len(), 2);
        }
        let mut ref_gen = vec![argmax_f32(&sc_ref.logits)];
        for step in 0..(gen_steps - 1) {
            let t = *ref_gen.last().unwrap();
            model_ref.step_token(t, prompt.len() + step, &mut kv_ref, &mut sc_ref, true, 2);
            ref_gen.push(argmax_f32(&sc_ref.logits));
        }

        // Grab 4 ephemeral localhost ports
        let p0 = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let p1 = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let p2 = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let p3 = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let addrs = [p0.to_string(), p1.to_string(), p2.to_string(), p3.to_string()];

        let stop = Arc::new(AtomicBool::new(false));
        let mut worker_handles = Vec::new();
        for rank in 1..4 {
            let m = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::H4DotA7, 0xBEEF_5678);
            let bind = addrs[rank].clone();
            let next = addrs[(rank + 1) % 4].clone();
            let st = Arc::clone(&stop);
            worker_handles.push(std::thread::spawn(move || {
                run_ring_worker(&m, &bind, &next, rank * 2, (rank + 1) * 2, max_seq, KvPrecision::I8, 1, Some(st))
                    .unwrap();
            }));
        }
        std::thread::sleep(Duration::from_millis(80));

        // Run Rank 0 with 4 pipelined streams simultaneously around the 4-node ring (exact f32 residual)!
        let rep = run_ring_driver(
            &model_ref,
            &addrs[0],
            &addrs[1],
            2,
            &prompt,
            gen_steps,
            4,
            max_seq,
            KvPrecision::I8,
            1,
            true,
        )
        .unwrap();

        stop.store(true, Ordering::Relaxed);
        for h in worker_handles {
            h.join().unwrap();
        }

        assert_eq!(rep.generated_tokens.len(), 4);
        for (s, seq) in rep.generated_tokens.iter().enumerate() {
            assert_eq!(seq, &ref_gen, "4-node pipeline ring stream {s} must match single-node bit-for-bit!");
        }
    }

    #[cfg(any(target_os = "macos", twindragon_cuda))]
    #[test]
    fn test_gpu_prefill_to_cpu_decode_striped_kv_parity() {
        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let max_seq = 64;
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::Bf16, 0x7777_1234);
        let mut model_cpu = bf16.quantize_from_bf16(QuantProfile::MoeH4, 2);
        model_cpu.set_act_qmax(127);

        let gpu = GpuRuntime::from_model(&model_cpu).expect("GPU runtime init");
        gpu.set_act_qmax(127.0);
        gpu.set_kv_mode(crate::metal_rt::MetalKvMode::F16);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);

        let backend = PrefillBackend::Gpu { gpu, cfg: cfg.clone() };
        let srv_handle = std::thread::spawn(move || {
            serve_prefill_with_listener(
                listener,
                backend,
                PrefillServerConfig::default(),
                Some(stop_srv),
            )
            .unwrap();
        });

        let prompt: Vec<u32> = vec![3, 17, 42, 7, 91, 12, 64, 5, 28, 103, 19, 55];
        let delta: Vec<u32> = vec![8, 22, 44, 66];

        // CPU reference
        let mut kv_ref = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_ref = DecodeScratch::new(&cfg, max_seq);
        let (mut pos_ref, _) = model_cpu.prefill(&prompt, 0, &mut kv_ref, &mut sc_ref, 2);
        let logits_ref_cold = sc_ref.logits.clone();
        let mut toks_ref = vec![argmax_f32(&sc_ref.logits)];
        for _ in 0..4 {
            let t = *toks_ref.last().unwrap();
            model_cpu.step_token(t, pos_ref, &mut kv_ref, &mut sc_ref, true, 2);
            toks_ref.push(argmax_f32(&sc_ref.logits));
            pos_ref += 1;
        }
        let logits_ref_dec = sc_ref.logits.clone();
        // Delta on CPU ref
        let (pos_ref2, _) = model_cpu.prefill(&delta, pos_ref, &mut kv_ref, &mut sc_ref, 2);
        let _ = pos_ref2;
        let logits_ref_delta = sc_ref.logits.clone();

        // GPU prefill -> 4-stripe TCP i8 KV -> CPU decode!
        let client = PrefillClient::new(OffloadPolicy {
            prefill_addr: Some(addr),
            base_threshold: 1,
            burst_threshold: 1,
            stripes: 4,
            ..Default::default()
        });
        let mut kv_off = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_off = DecodeScratch::new(&cfg, max_seq);
        let out1 = client.prefill_or_fallback(&model_cpu, &prompt, 0, &mut kv_off, &mut sc_off, 2, true);
        assert!(out1.offloaded && !out1.fallback_to_cpu);
        let logits_off_cold = sc_off.logits.clone();

        let mut toks_off = vec![argmax_f32(&sc_off.logits)];
        let mut pos_off = prompt.len();
        for _ in 0..4 {
            let t = *toks_off.last().unwrap();
            model_cpu.step_token(t, pos_off, &mut kv_off, &mut sc_off, true, 2);
            toks_off.push(argmax_f32(&sc_off.logits));
            pos_off += 1;
        }
        let logits_off_dec = sc_off.logits.clone();

        // Delta prefill (CPU prefix KV uplink -> GPU delta prefill -> GPU delta KV downlink)
        let out2 = client.prefill_or_fallback(&model_cpu, &delta, pos_off, &mut kv_off, &mut sc_off, 2, true);
        assert!(out2.offloaded && !out2.fallback_to_cpu);
        let logits_off_delta = sc_off.logits.clone();

        stop.store(true, Ordering::Relaxed);
        srv_handle.join().unwrap();

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };

        let c_cold = cosine(&logits_ref_cold, &logits_off_cold);
        let c_dec = cosine(&logits_ref_dec, &logits_off_dec);
        let c_delta = cosine(&logits_ref_delta, &logits_off_delta);
        eprintln!(
            "[GPU->TCP i8 KV->CPU parity] cos_cold={c_cold:.6} cos_after_4dec={c_dec:.6} cos_after_delta={c_delta:.6} | toks_ref={toks_ref:?} toks_off={toks_off:?}"
        );
        assert!(c_cold > 0.998, "cold prefill cosine too low: {c_cold}");
        assert!(c_dec > 0.998, "post-handoff CPU decode cosine too low: {c_dec}");
        assert!(c_delta > 0.998, "delta prefill cosine too low: {c_delta}");
        assert_eq!(toks_ref, toks_off, "GPU prefill -> TCP i8 KV -> CPU decode tokens diverged!");
    }

    #[test]
    fn test_plan_hetero_ring_optimality_and_ram_cap() {
        // 48 layers across 4 wildly heterogeneous nodes: 480, 240, 160, 80 layers/s (6x ratio!)
        let nodes = vec![
            NodeProbe { addr: "n0:9200".into(), layers_per_sec: 480.0, avail_ram_mb: 300_000, threads: 48, backend: "turin".into(), rtt_ms: 0.1 },
            NodeProbe { addr: "n1:9200".into(), layers_per_sec: 240.0, avail_ram_mb: 128_000, threads: 24, backend: "milan".into(), rtt_ms: 0.2 },
            NodeProbe { addr: "n2:9200".into(), layers_per_sec: 160.0, avail_ram_mb: 64_000, threads: 16, backend: "xeon".into(), rtt_ms: 0.3 },
            NodeProbe { addr: "n3:9200".into(), layers_per_sec: 80.0, avail_ram_mb: 32_000, threads: 8, backend: "old-ddr4".into(), rtt_ms: 0.4 },
        ];
        let plan = plan_hetero_ring(48, 300.0, &nodes, "driver:9100").unwrap();
        let counts: Vec<usize> = plan.stages.iter().map(|s| s.layer_end - s.layer_start).collect();
        assert_eq!(counts, vec![24, 12, 8, 4], "expected exact bandwidth-proportional split!");
        assert!((plan.speedup_vs_uniform - 3.0).abs() < 1e-6, "expected 3.0x speedup vs uniform!");

        // Now cap n0's RAM so it can hold at most 10 layers -> water-filling spills cleanly!
        let mut nodes_capped = nodes.clone();
        nodes_capped[0].avail_ram_mb = 3_000; // max 10 layers at 300 MiB/layer
        let plan2 = plan_hetero_ring(48, 300.0, &nodes_capped, "driver:9100").unwrap();
        assert_eq!(plan2.stages[0].layer_end - plan2.stages[0].layer_start, 10);
        assert_eq!(plan2.stages.last().unwrap().layer_end, 48);
    }

    #[test]
    fn test_heterogeneous_auto_ring_probe_assign_and_failover() {
        let cfg = tiny_cfg(16);
        let max_seq = 64;
        let prompt: Vec<u32> = vec![4, 9, 15, 22, 31, 40];
        let gen_steps = 5;

        let mut model_ref_mut = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::H4DotA8, 0xFACE_9999);
        model_ref_mut.set_act_qmax(127);
        let model_ref = Arc::new(model_ref_mut);
        let mut kv_ref = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_ref = DecodeScratch::new(&cfg, max_seq);
        for (i, &tok) in prompt.iter().enumerate() {
            model_ref.step_token(tok, i, &mut kv_ref, &mut sc_ref, i + 1 == prompt.len(), 2);
        }
        let mut ref_gen = vec![argmax_f32(&sc_ref.logits)];
        for step in 0..(gen_steps - 1) {
            let t = *ref_gen.last().unwrap();
            model_ref.step_token(t, prompt.len() + step, &mut kv_ref, &mut sc_ref, true, 2);
            ref_gen.push(argmax_f32(&sc_ref.logits));
        }

        // Launch 4 heterogeneous self-probing ring-nodes with 8x speed ratio [800, 400, 200, 100]
        let speeds = [800.0, 400.0, 200.0, 100.0];
        let mut addrs = Vec::new();
        let mut stops = Vec::new();
        let mut handles = Vec::new();
        for &spd in &speeds {
            let tmp = TcpListener::bind("127.0.0.1:0").unwrap();
            let a = tmp.local_addr().unwrap().to_string();
            drop(tmp);
            let st = Arc::new(AtomicBool::new(false));
            let st_c = Arc::clone(&st);
            let m_c = Arc::clone(&model_ref);
            let a_c = a.clone();
            handles.push(std::thread::spawn(move || {
                run_hetero_ring_node(
                    NodeModelSource::InMemory(m_c),
                    &a_c,
                    max_seq,
                    KvPrecision::I8,
                    1,
                    false,
                    Some(16384),
                    Some(spd),
                    Some(st_c),
                )
                .unwrap();
            }));
            addrs.push(a);
            stops.push(st);
        }
        std::thread::sleep(Duration::from_millis(80));

        // 1. Auto-discover, plan unequal split, assign, run 4 pipelined streams, verify bit-exact!
        let (plan, rep) = run_auto_ring(
            &model_ref,
            &addrs,
            "127.0.0.1:0",
            &prompt,
            gen_steps,
            4,
            max_seq,
            1,
            true,
        )
        .unwrap();
        let counts: Vec<usize> = plan.stages.iter().map(|s| s.layer_end - s.layer_start).collect();
        eprintln!(
            "[auto-ring 4-node] split={counts:?} bottleneck={:.2}ms vs uniform={:.2}ms ({:.2}x faster!)",
            plan.bottleneck_ms, plan.naive_uniform_bottleneck_ms, plan.speedup_vs_uniform
        );
        assert_eq!(counts.iter().sum::<usize>(), 16);
        assert!(plan.speedup_vs_uniform > 2.0, "expected >2x bottleneck speedup over uniform");
        for seq in &rep.generated_tokens {
            assert_eq!(seq, &ref_gen, "heterogeneous auto-ring must match single-node bit-for-bit!");
        }

        // 2. Kill the slowest node (node 3), re-run auto-ring over the same candidate list -> auto-heals to 3 nodes!
        stops[3].store(true, Ordering::Relaxed);
        handles.pop().unwrap().join().unwrap();

        let (plan3, rep3) = run_auto_ring(
            &model_ref,
            &addrs,
            "127.0.0.1:0",
            &prompt,
            gen_steps,
            3,
            max_seq,
            1,
            true,
        )
        .unwrap();
        let counts3: Vec<usize> = plan3.stages.iter().map(|s| s.layer_end - s.layer_start).collect();
        eprintln!("[auto-ring 3-node healed] split={counts3:?} stages={}", plan3.stages.len());
        assert_eq!(plan3.stages.len(), 3, "dead node must be dropped automatically");
        assert_eq!(counts3.iter().sum::<usize>(), 16);
        for seq in &rep3.generated_tokens {
            assert_eq!(seq, &ref_gen, "healed 3-node ring must still match single-node bit-for-bit!");
        }

        for st in stops {
            st.store(true, Ordering::Relaxed);
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_lazy_gguf_layer_slice_loading_exact() {
        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 8,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        };
        let max_seq = 32;
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::Bf16, 0x3333_7777);
        let mut full = bf16.quantize_from_bf16(QuantProfile::H4DotA8, 2);
        full.set_act_qmax(127);

        let path = std::env::temp_dir().join("twindragon_test_lazy_slice.gguf");
        crate::gguf::save_gguf(&full, &path, None, None).expect("save_gguf");

        let (mut full_reloaded, _, _) = crate::gguf::load_checkpoint(&path, max_seq).expect("full gguf reload");
        full_reloaded.set_act_qmax(127);
        let (mut slice, total_l, avg_mb) =
            RuntimeModel::load_checkpoint_layer_slice(&path, max_seq, 2, 5).expect("lazy slice load");
        let _ = std::fs::remove_file(&path);
        slice.set_act_qmax(127);

        assert_eq!(total_l, 8);
        assert_eq!(slice.cfg.num_hidden_layers, 3);
        assert_eq!(slice.cfg.vocab_size, 64, "worker slice should shrink vocab to tiny dummy");
        assert!(avg_mb > 0.0);

        // Verify executing layers 2..5 on the lazily loaded 3-layer slice matches full GGUF bit-for-bit!
        let mut kv_full = KvCache::new(&full_reloaded.cfg, max_seq, KvPrecision::I8);
        let mut sc_full = DecodeScratch::new(&full_reloaded.cfg, max_seq);
        let mut kv_sl = KvCache::new(&slice.cfg, max_seq, KvPrecision::I8);
        let mut sc_sl = DecodeScratch::new(&slice.cfg, max_seq);

        full_reloaded.embed_token_into(19, &mut sc_full.h);
        sc_sl.h.copy_from_slice(&sc_full.h);
        full_reloaded.step_layer_range(2, 5, 0, &mut kv_full, &mut sc_full, 2);
        slice.step_layer_range(0, 3, 0, &mut kv_sl, &mut sc_sl, 2);
        assert_eq!(sc_full.h, sc_sl.h, "lazily loaded GGUF layer slice must match full GGUF bit-for-bit!");
    }

    #[cfg(any(target_os = "macos", twindragon_cuda))]
    #[test]
    fn test_mixed_gpu_and_cpu_heterogeneous_auto_ring() {
        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 8,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 8,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let max_seq = 64;
        let prompt: Vec<u32> = vec![3, 17, 42, 7, 91, 12];
        let gen_steps = 4;

        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::Bf16, 0x8888_4321);
        let mut model_cpu = bf16.quantize_from_bf16(QuantProfile::MoeH4, 2);
        model_cpu.set_act_qmax(127);
        let model_arc = Arc::new(model_cpu);

        // Single-node CPU reference
        let mut kv_ref = KvCache::new(&cfg, max_seq, KvPrecision::I8);
        let mut sc_ref = DecodeScratch::new(&cfg, max_seq);
        for (i, &tok) in prompt.iter().enumerate() {
            model_arc.step_token(tok, i, &mut kv_ref, &mut sc_ref, i + 1 == prompt.len(), 2);
        }
        let mut ref_gen = vec![argmax_f32(&sc_ref.logits)];
        for step in 0..(gen_steps - 1) {
            let t = *ref_gen.last().unwrap();
            model_arc.step_token(t, prompt.len() + step, &mut kv_ref, &mut sc_ref, true, 2);
            ref_gen.push(argmax_f32(&sc_ref.logits));
        }

        // Launch a MIXED-SILICON 3-node heterogeneous ring:
        //   node 0: CPU (1T)
        //   node 1: LIVE GPU (Apple Metal on macOS / NVIDIA CUDA on Linux!) — only uploads its assigned layers!
        //   node 2: CPU (2T)
        // Also explicitly verify live GPU self-probe first!
        let (gpu_lps, gpu_bn) =
            probe_source_layers_per_sec(&NodeModelSource::InMemory(Arc::clone(&model_arc)), 2, true)
                .expect("live GPU layer-0 self-probe");
        assert!(gpu_lps > 0.0 && gpu_bn.ends_with("-gpu"), "bad GPU probe: {gpu_lps} {gpu_bn}");

        // Use explicit realistic speed weights so tiny d=256 (L1-resident on CPU) exercises BOTH GPU & CPU stages!
        let specs: &[(bool, usize, f64)] = &[(false, 1, 500.0), (true, 2, 2000.0), (false, 2, 1000.0)];
        let mut addrs = Vec::new();
        let mut stops = Vec::new();
        let mut handles = Vec::new();
        for &(is_gpu, thr, spd) in specs {
            let tmp = TcpListener::bind("127.0.0.1:0").unwrap();
            let a = tmp.local_addr().unwrap().to_string();
            drop(tmp);
            let st = Arc::new(AtomicBool::new(false));
            let st_c = Arc::clone(&st);
            let m_c = Arc::clone(&model_arc);
            let a_c = a.clone();
            handles.push(std::thread::spawn(move || {
                run_hetero_ring_node(
                    NodeModelSource::InMemory(m_c),
                    &a_c,
                    max_seq,
                    KvPrecision::I8,
                    thr,
                    is_gpu,
                    Some(16384),
                    Some(spd),
                    Some(st_c),
                )
                .unwrap();
            }));
            addrs.push(a);
            stops.push(st);
        }
        // Wait cleanly until all 3 nodes answer PROBE
        for a in &addrs {
            for _ in 0..100 {
                if probe_ring_node(a, Duration::from_millis(200)).is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }

        let (plan, rep) = run_auto_ring(
            &model_arc,
            &addrs,
            "127.0.0.1:0",
            &prompt,
            gen_steps,
            2, // 2 concurrent streams pipelining through CPU -> GPU -> CPU!
            max_seq,
            2,
            true,
        )
        .unwrap();

        for (idx, st) in plan.stages.iter().enumerate() {
            eprintln!(
                "[mixed GPU+CPU ring] stage {idx}: {} | {} | layers {}..{} ({}L) | {:.1} L/s",
                st.addr,
                st.backend,
                st.layer_start,
                st.layer_end,
                st.layer_end - st.layer_start,
                st.layers_per_sec,
            );
        }
        assert!(
            plan.stages.iter().any(|s| s.backend.ends_with("-gpu")),
            "GPU node must actively participate in the heterogeneous ring!"
        );
        assert!(
            plan.stages.iter().any(|s| !s.backend.ends_with("-gpu")),
            "CPU node must actively participate alongside the GPU!"
        );
        for (s, seq) in rep.generated_tokens.iter().enumerate() {
            assert_eq!(seq, &ref_gen, "mixed GPU+CPU ring stream {s} tokens must match reference!");
        }

        for st in stops {
            st.store(true, Ordering::Relaxed);
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
