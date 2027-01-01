// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Higher-dimensional `beta`-adic Hurwitz trellis codes (WS-3 Part A).
//!
//! Combines exact doubled-Hurwitz integer 4-vectors (`2H = (2Z)^4 U (2Z+1)^4`, `|w_m| <= 60`),
//! left multiplication by the exact Hurwitz quaternion unit group
//! `Q_8 = {+1, +i, +j, +k, -1, -i, -j, -k}` (3 symmetry bits, zero multiplications), and a
//! branchless finite-memory shift-register FSM (`S in {8, 16, 32}` states) partitioned into
//! **4 independent 16-chunk sub-trellises per 64-chunk (256-weight) super-block**.
//!
//! ## Exact Base Rates & Packed Payload Sizes (per 64-chunk = 256-weight super-block)
//! - `1.50 bpw` (`6 bits / 4D chunk`): `4 lanes x 12 B = 48 B` (`0` state-overhead bits, open trellis from `s = 0`)
//! - `2.00 bpw` (`8 bits / 4D chunk`): `4 lanes x 16 B = 64 B` (`1 byte / 4D chunk`)
//! - `2.50 bpw` (`10 bits / 4D chunk`): `4 lanes x 20 B = 80 B`
//!
//! ## Branchless Decode & SIMD Parallelism
//! Each 4D chunk stores an `R`-bit code (`R in {6, 8, 10}`):
//! - `q8     = code & 7`           (3 bits: Hurwitz `Q_8` unit)
//! - `t_code = code >> 3`          (`rt_bits = R - 3` trellis bits)
//! - `branch = t_code & ((1 << b_in) - 1)`
//! - `proto  = PROTOS[(state << rt_bits) | t_code]` (`[i8; 4]`, `|p_m| <= 60`, `p in 2H`)
//! - `w      = q8_mul_i8(q8, proto)` (`[i8; 4]`, `|w_m| <= 60`, `w in 2H`)
//! - `next_state = ((state << b_in) | branch) & (S - 1)`
//!
//! Because `b_in = min(log2(S), rt_bits)`, at `2.00` and `2.50` bpw (all `S in {8, 16, 32}`) and
//! `1.50` bpw (`S = 8`), `next_state == branch` (depth-1 finite memory: `state[t] = branch[t-1]`,
//! `state[0] = 0`). At `1.50` bpw (`S = 16, 32`), `b_in = 3` gives depth-2 finite memory. Thus
//! **every chunk inside a 16-chunk sub-trellis can also be decoded in parallel in O(1) depth**
//! with zero serial recurrence on AVX-512, NEON, or CUDA, while keeping LUT footprints between
//! `256 B` and `16 KiB`!

use crate::trellis_tables::{
    PROTO_BPW150_S16, PROTO_BPW150_S16_UNIT_SCALE, PROTO_BPW150_S32, PROTO_BPW150_S32_UNIT_SCALE,
    PROTO_BPW150_S8, PROTO_BPW150_S8_UNIT_SCALE, PROTO_BPW200_S16, PROTO_BPW200_S16_UNIT_SCALE,
    PROTO_BPW200_S32, PROTO_BPW200_S32_UNIT_SCALE, PROTO_BPW200_S8, PROTO_BPW200_S8_UNIT_SCALE,
    PROTO_BPW250_S16, PROTO_BPW250_S16_UNIT_SCALE, PROTO_BPW250_S32, PROTO_BPW250_S32_UNIT_SCALE,
    PROTO_BPW250_S8, PROTO_BPW250_S8_UNIT_SCALE,
};

/// Maximum absolute integer weight coordinate across all trellis codebooks (`|w_m| <= 60`).
pub const TRELLIS_MAX_ABS_W: i8 = 60;

/// Number of parallel sub-trellis lanes per 64-chunk (256-weight) super-block.
pub const TRELLIS_LANES: usize = 4;

/// Number of 4D chunks per sub-trellis lane (`4 * 16 = 64` chunks = `256` weights).
pub const TRELLIS_SUB_CHUNKS: usize = 16;

/// Total 4D chunks per super-block.
pub const TRELLIS_SUPERBLOCK_CHUNKS: usize = TRELLIS_LANES * TRELLIS_SUB_CHUNKS;

/// Total weights per super-block.
pub const TRELLIS_SUPERBLOCK_WEIGHTS: usize = TRELLIS_SUPERBLOCK_CHUNKS * 4;

/// Maximum packed payload size in bytes (`2.50 bpw` = `80` bytes per 64-chunk super-block).
pub const TRELLIS_MAX_PAYLOAD_BYTES: usize = 80;

/// Sentinel `k_bits` tags for serialized model / kernel dispatch.
pub const K_BITS_TRELLIS_150: u8 = 150;
pub const K_BITS_TRELLIS_200: u8 = 200;
pub const K_BITS_TRELLIS_250: u8 = 250;

/// Target base rate of a `BetaTrellisConfig`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BetaTrellisRate {
    /// `1.50` base bpw (`6` bits / 4D chunk, `48 B` per 256-weight super-block).
    Bpw150,
    /// `2.00` base bpw (`8` bits / 4D chunk, `64 B` per 256-weight super-block).
    Bpw200,
    /// `2.50` base bpw (`10` bits / 4D chunk, `80 B` per 256-weight super-block).
    Bpw250,
}

impl BetaTrellisRate {
    /// All supported base rates in ascending order.
    pub const ALL: [Self; 3] = [Self::Bpw150, Self::Bpw200, Self::Bpw250];

    /// Bits stored per 4D weight chunk (`6`, `8`, or `10`).
    #[inline]
    pub const fn bits_per_chunk(self) -> u8 {
        match self {
            Self::Bpw150 => 6,
            Self::Bpw200 => 8,
            Self::Bpw250 => 10,
        }
    }

    /// Exact base bits per weight (`1.50`, `2.00`, or `2.50`).
    #[inline]
    pub const fn base_bpw(self) -> f64 {
        match self {
            Self::Bpw150 => 1.50,
            Self::Bpw200 => 2.00,
            Self::Bpw250 => 2.50,
        }
    }

    /// Exact packed payload byte count for one 16-chunk sub-trellis lane (`12`, `16`, or `20`).
    #[inline]
    pub const fn lane_bytes(self) -> usize {
        match self {
            Self::Bpw150 => 12,
            Self::Bpw200 => 16,
            Self::Bpw250 => 20,
        }
    }

    /// Exact packed payload byte count for one 64-chunk (256-weight) super-block (`48`, `64`, or `80`).
    #[inline]
    pub const fn superblock_payload_bytes(self) -> usize {
        self.lane_bytes() * TRELLIS_LANES
    }

    /// Number of trellis bits per chunk after factoring out the 3-bit Hurwitz `Q_8` unit (`3`, `5`, or `7`).
    #[inline]
    pub const fn trellis_bits(self) -> u8 {
        self.bits_per_chunk() - 3
    }

    /// Canonical sentinel `k_bits` tag.
    #[inline]
    pub const fn k_bits_tag(self) -> u8 {
        match self {
            Self::Bpw150 => K_BITS_TRELLIS_150,
            Self::Bpw200 => K_BITS_TRELLIS_200,
            Self::Bpw250 => K_BITS_TRELLIS_250,
        }
    }

    /// Human-readable short name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bpw150 => "1.50bpw",
            Self::Bpw200 => "2.00bpw",
            Self::Bpw250 => "2.50bpw",
        }
    }
}

/// Configuration for a `beta`-adic Hurwitz trellis code (`S in {8, 16, 32}`, `rate in {1.50, 2.00, 2.50}`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BetaTrellisConfig {
    pub rate: BetaTrellisRate,
    /// Number of FSM states (`8`, `16`, or `32`).
    pub num_states: usize,
}

impl BetaTrellisConfig {
    /// All 9 supported `(rate, num_states)` configurations.
    pub const ALL: [Self; 9] = [
        Self { rate: BetaTrellisRate::Bpw150, num_states: 8 },
        Self { rate: BetaTrellisRate::Bpw150, num_states: 16 },
        Self { rate: BetaTrellisRate::Bpw150, num_states: 32 },
        Self { rate: BetaTrellisRate::Bpw200, num_states: 8 },
        Self { rate: BetaTrellisRate::Bpw200, num_states: 16 },
        Self { rate: BetaTrellisRate::Bpw200, num_states: 32 },
        Self { rate: BetaTrellisRate::Bpw250, num_states: 8 },
        Self { rate: BetaTrellisRate::Bpw250, num_states: 16 },
        Self { rate: BetaTrellisRate::Bpw250, num_states: 32 },
    ];

    /// Construct a validated `BetaTrellisConfig` (`num_states` must be `8`, `16`, or `32`).
    pub const fn new(rate: BetaTrellisRate, num_states: usize) -> Option<Self> {
        match num_states {
            8 | 16 | 32 => Some(Self { rate, num_states }),
            _ => None,
        }
    }

    /// Number of state bits `log2(S) in {3, 4, 5}`.
    #[inline]
    pub const fn state_bits(self) -> u8 {
        match self.num_states {
            8 => 3,
            16 => 4,
            32 => 5,
            _ => 0,
        }
    }

    /// Number of branch bits shifted into the FSM state per 4D chunk: `min(log2(S), rt_bits)`.
    #[inline]
    pub const fn branch_bits(self) -> u8 {
        let sb = self.state_bits();
        let rb = self.rate.trellis_bits();
        if sb < rb { sb } else { rb }
    }

    /// Number of outgoing branches per state (`2^branch_bits`).
    #[inline]
    pub const fn num_branches(self) -> usize {
        1usize << (self.branch_bits() as usize)
    }

    /// Number of `Q_8`-prototype coset entries per `(state, branch)` edge (`2^(rt_bits - branch_bits)`).
    #[inline]
    pub const fn coset_size(self) -> usize {
        1usize << ((self.rate.trellis_bits() - self.branch_bits()) as usize)
    }

    /// Total number of `Q_8` prototypes in the flat LUT (`S * 2^rt_bits`).
    #[inline]
    pub const fn num_prototypes(self) -> usize {
        self.num_states << (self.rate.trellis_bits() as usize)
    }

    /// Prototype LUT footprint in bytes (`4 * num_prototypes`).
    #[inline]
    pub const fn lut_bytes(self) -> usize {
        self.num_prototypes() * 4
    }

    /// Exact packed payload size in bytes for one 64-chunk (256-weight) super-block (`48`, `64`, or `80`).
    #[inline]
    pub const fn superblock_payload_bytes(self) -> usize {
        self.rate.superblock_payload_bytes()
    }

    /// Branchless FSM state transition: `next_s = ((state << branch_bits) | branch) & (S - 1)`.
    #[inline]
    pub const fn next_state(self, state: usize, branch: usize) -> usize {
        ((state << (self.branch_bits() as usize)) | branch) & (self.num_states - 1)
    }

    /// Whether `next_state` depends only on the immediately preceding chunk (`branch_bits == state_bits`).
    #[inline]
    pub const fn is_depth1(self) -> bool {
        self.branch_bits() == self.state_bits()
    }
}

/// Exact left multiplication of a 4D integer quaternion `p = [a, b, c, d]` by a Hurwitz unit
/// `u in Q_8 = {+1, +i, +j, +k, -1, -i, -j, -k}` (`u in 0..8`).
///
/// Pure coordinate permutation and sign flip (zero multiplications). Preserves both the doubled
/// Hurwitz lattice `2H` and the bound `|w_m| <= 60`.
#[inline]
pub const fn q8_mul_i8(u: u8, p: [i8; 4]) -> [i8; 4] {
    let [a, b, c, d] = p;
    let v = match u & 3 {
        0 => [a, b, c, d],
        1 => [-b, a, -d, c],
        2 => [-c, d, a, -b],
        _ => [-d, -c, b, a],
    };
    if (u & 4) != 0 {
        [-v[0], -v[1], -v[2], -v[3]]
    } else {
        v
    }
}

/// Exact left multiplication by `u in Q_8` on `f32` 4-vectors.
#[inline]
pub fn q8_mul_f32(u: u8, p: [f32; 4]) -> [f32; 4] {
    let [a, b, c, d] = p;
    let v = match u & 3 {
        0 => [a, b, c, d],
        1 => [-b, a, -d, c],
        2 => [-c, d, a, -b],
        _ => [-d, -c, b, a],
    };
    if (u & 4) != 0 {
        [-v[0], -v[1], -v[2], -v[3]]
    } else {
        v
    }
}

/// Inverse left multiplication `u^-1 * x` for `u in Q_8` on `f32` 4-vectors.
#[inline]
pub fn q8_inv_mul_f32(u: u8, x: [f32; 4]) -> [f32; 4] {
    let inv = if (u & 3) == 0 { u } else { u ^ 4 };
    q8_mul_f32(inv, x)
}

/// Returns `true` iff `w` lies in the doubled Hurwitz integer ring `2H = (2Z)^4 U (2Z+1)^4`.
#[inline]
pub const fn is_hurwitz_2h(w: [i8; 4]) -> bool {
    let p0 = w[0] & 1;
    (w[1] & 1) == p0 && (w[2] & 1) == p0 && (w[3] & 1) == p0
}

/// Packed 64-chunk (256-weight) trellis super-block consisting of 4 independent 16-chunk
/// sub-trellis lanes (all starting from state `0`, zero state-bit overhead).
///
/// Only the first `config.superblock_payload_bytes()` (`48`, `64`, or `80`) bytes of `payload`
/// are active; trailing bytes are always zero-padded.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrellisSuperBlock64 {
    pub config: BetaTrellisConfig,
    /// Per-superblock floating-point dequantization scale applied strictly outside integer GEMV.
    pub scale: f32,
    /// Lane-contiguous packed bitstream (`4 x 12 B = 48 B`, `4 x 16 B = 64 B`, or `4 x 20 B = 80 B`).
    pub payload: [u8; TRELLIS_MAX_PAYLOAD_BYTES],
}

impl TrellisSuperBlock64 {
    /// Active payload byte slice of exact length `48`, `64`, or `80`.
    #[inline]
    pub fn payload_bytes(&self) -> &[u8] {
        &self.payload[..self.config.superblock_payload_bytes()]
    }

    /// Mutable active payload byte slice of exact length `48`, `64`, or `80`.
    #[inline]
    pub fn payload_bytes_mut(&mut self) -> &mut [u8] {
        let len = self.config.superblock_payload_bytes();
        &mut self.payload[..len]
    }

    /// Active payload byte slice for sub-trellis lane `lane in 0..4` (`12`, `16`, or `20` bytes).
    #[inline]
    pub fn lane_bytes(&self, lane: usize) -> &[u8] {
        let lb = self.config.rate.lane_bytes();
        &self.payload[lane * lb..(lane + 1) * lb]
    }
}

/// Pack 16 chunk codes (`6`, `8`, or `10` bits each) into `12`, `16`, or `20` bytes.
#[inline]
pub fn pack_subtrellis_16(rate: BetaTrellisRate, codes: &[u16; 16], out: &mut [u8]) {
    debug_assert!(out.len() >= rate.lane_bytes());
    match rate {
        BetaTrellisRate::Bpw150 => {
            // 4 x 6 bits = 24 bits = 3 bytes (repeated 4 times -> 12 bytes)
            for g in 0..4 {
                let c0 = (codes[4 * g] & 0x3F) as u32;
                let c1 = (codes[4 * g + 1] & 0x3F) as u32;
                let c2 = (codes[4 * g + 2] & 0x3F) as u32;
                let c3 = (codes[4 * g + 3] & 0x3F) as u32;
                let word = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
                out[3 * g] = (word & 0xFF) as u8;
                out[3 * g + 1] = ((word >> 8) & 0xFF) as u8;
                out[3 * g + 2] = ((word >> 16) & 0xFF) as u8;
            }
        }
        BetaTrellisRate::Bpw200 => {
            // 1 exact byte per chunk -> 16 bytes
            for t in 0..16 {
                out[t] = (codes[t] & 0xFF) as u8;
            }
        }
        BetaTrellisRate::Bpw250 => {
            // 4 x 10 bits = 40 bits = 5 bytes (repeated 4 times -> 20 bytes)
            for g in 0..4 {
                let c0 = (codes[4 * g] & 0x3FF) as u64;
                let c1 = (codes[4 * g + 1] & 0x3FF) as u64;
                let c2 = (codes[4 * g + 2] & 0x3FF) as u64;
                let c3 = (codes[4 * g + 3] & 0x3FF) as u64;
                let word = c0 | (c1 << 10) | (c2 << 20) | (c3 << 30);
                out[5 * g] = (word & 0xFF) as u8;
                out[5 * g + 1] = ((word >> 8) & 0xFF) as u8;
                out[5 * g + 2] = ((word >> 16) & 0xFF) as u8;
                out[5 * g + 3] = ((word >> 24) & 0xFF) as u8;
                out[5 * g + 4] = ((word >> 32) & 0xFF) as u8;
            }
        }
    }
}

/// Unpack `12`, `16`, or `20` lane bytes into 16 chunk codes (`6`, `8`, or `10` bits each).
#[inline]
pub fn unpack_subtrellis_16(rate: BetaTrellisRate, bytes: &[u8]) -> [u16; 16] {
    debug_assert!(bytes.len() >= rate.lane_bytes());
    let mut codes = [0u16; 16];
    match rate {
        BetaTrellisRate::Bpw150 => {
            for g in 0..4 {
                let word = (bytes[3 * g] as u32)
                    | ((bytes[3 * g + 1] as u32) << 8)
                    | ((bytes[3 * g + 2] as u32) << 16);
                codes[4 * g] = (word & 0x3F) as u16;
                codes[4 * g + 1] = ((word >> 6) & 0x3F) as u16;
                codes[4 * g + 2] = ((word >> 12) & 0x3F) as u16;
                codes[4 * g + 3] = ((word >> 18) & 0x3F) as u16;
            }
        }
        BetaTrellisRate::Bpw200 => {
            for t in 0..16 {
                codes[t] = bytes[t] as u16;
            }
        }
        BetaTrellisRate::Bpw250 => {
            for g in 0..4 {
                let word = (bytes[5 * g] as u64)
                    | ((bytes[5 * g + 1] as u64) << 8)
                    | ((bytes[5 * g + 2] as u64) << 16)
                    | ((bytes[5 * g + 3] as u64) << 24)
                    | ((bytes[5 * g + 4] as u64) << 32);
                codes[4 * g] = (word & 0x3FF) as u16;
                codes[4 * g + 1] = ((word >> 10) & 0x3FF) as u16;
                codes[4 * g + 2] = ((word >> 20) & 0x3FF) as u16;
                codes[4 * g + 3] = ((word >> 30) & 0x3FF) as u16;
            }
        }
    }
    codes
}

/// Complete `beta`-adic Hurwitz trellis codebook (static `2H` `int8x4` prototypes + precomputed
/// float norms for fast exact Viterbi search).
#[derive(Clone, Debug)]
pub struct BetaTrellisCodebook {
    config: BetaTrellisConfig,
    protos: &'static [[i8; 4]],
    protos_f32: Vec<[f32; 4]>,
    norms2_f32: Vec<f32>,
    unit_scale: f32,
}

impl BetaTrellisCodebook {
    /// Load the pre-optimized exact-`2H` (`|w_m| <= 60`) Hurwitz trellis codebook for `config`.
    pub fn new(config: BetaTrellisConfig) -> Self {
        let (protos, unit_scale): (&'static [[i8; 4]], f32) = match (config.rate, config.num_states)
        {
            (BetaTrellisRate::Bpw150, 8) => (&PROTO_BPW150_S8, PROTO_BPW150_S8_UNIT_SCALE),
            (BetaTrellisRate::Bpw150, 16) => (&PROTO_BPW150_S16, PROTO_BPW150_S16_UNIT_SCALE),
            (BetaTrellisRate::Bpw150, 32) => (&PROTO_BPW150_S32, PROTO_BPW150_S32_UNIT_SCALE),
            (BetaTrellisRate::Bpw200, 8) => (&PROTO_BPW200_S8, PROTO_BPW200_S8_UNIT_SCALE),
            (BetaTrellisRate::Bpw200, 16) => (&PROTO_BPW200_S16, PROTO_BPW200_S16_UNIT_SCALE),
            (BetaTrellisRate::Bpw200, 32) => (&PROTO_BPW200_S32, PROTO_BPW200_S32_UNIT_SCALE),
            (BetaTrellisRate::Bpw250, 8) => (&PROTO_BPW250_S8, PROTO_BPW250_S8_UNIT_SCALE),
            (BetaTrellisRate::Bpw250, 16) => (&PROTO_BPW250_S16, PROTO_BPW250_S16_UNIT_SCALE),
            (BetaTrellisRate::Bpw250, 32) => (&PROTO_BPW250_S32, PROTO_BPW250_S32_UNIT_SCALE),
            _ => panic!("unsupported BetaTrellisConfig: {config:?}"),
        };
        debug_assert_eq!(protos.len(), config.num_prototypes());
        let protos_f32: Vec<[f32; 4]> = protos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32])
            .collect();
        let norms2_f32: Vec<f32> = protos_f32
            .iter()
            .map(|p| p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3])
            .collect();
        Self {
            config,
            protos,
            protos_f32,
            norms2_f32,
            unit_scale,
        }
    }

    /// Return the configuration of this codebook.
    #[inline]
    pub const fn config(&self) -> BetaTrellisConfig {
        self.config
    }

    /// Static slice of exact doubled-Hurwitz `2H` prototypes (`|p_m| <= 60`) indexed by
    /// `(state << rt_bits) | t_code`. Ready for SIMD / CUDA SMEM tables.
    #[inline]
    pub const fn protos(&self) -> &'static [[i8; 4]] {
        self.protos
    }

    /// Calibrated optimal scale for unit-variance isotropic Gaussian weights `N(0, 1)`.
    #[inline]
    pub const fn default_unit_scale(&self) -> f32 {
        self.unit_scale
    }

    /// Branchless single-chunk decode step: returns `(decoded_i8x4, next_state)`.
    #[inline]
    pub fn step_decode(&self, state: usize, code: u16) -> ([i8; 4], usize) {
        let rt_bits = self.config.rate.trellis_bits() as usize;
        let br_mask = self.config.num_branches() - 1;
        let q8 = (code & 7) as u8;
        let t_code = (code >> 3) as usize;
        let proto = self.protos[(state << rt_bits) | t_code];
        let w = q8_mul_i8(q8, proto);
        let next_s = self.config.next_state(state, t_code & br_mask);
        (w, next_s)
    }

    /// Decode one 16-chunk sub-trellis from its unpacked `16` codes (open trellis from `state = 0`).
    #[inline]
    pub fn decode_subtrellis_codes(&self, codes: &[u16; 16]) -> [[i8; 4]; 16] {
        let mut out = [[0i8; 4]; 16];
        let mut s = 0usize;
        for t in 0..16 {
            let (w, ns) = self.step_decode(s, codes[t]);
            out[t] = w;
            s = ns;
        }
        out
    }

    /// Decode one 16-chunk sub-trellis directly from its packed lane bytes (`12`, `16`, or `20` B).
    #[inline]
    pub fn decode_subtrellis_16(&self, lane_bytes: &[u8]) -> [[i8; 4]; 16] {
        let codes = unpack_subtrellis_16(self.config.rate, lane_bytes);
        self.decode_subtrellis_codes(&codes)
    }

    /// Decode a full 64-chunk (256-weight) super-block from raw packed payload bytes (`48`/`64`/`80` B).
    pub fn decode_superblock_64_payload(&self, payload: &[u8]) -> [[i8; 4]; 64] {
        debug_assert!(payload.len() >= self.config.superblock_payload_bytes());
        let lb = self.config.rate.lane_bytes();
        let mut out = [[0i8; 4]; 64];
        for lane in 0..TRELLIS_LANES {
            let sub = self.decode_subtrellis_16(&payload[lane * lb..(lane + 1) * lb]);
            out[lane * 16..(lane + 1) * 16].copy_from_slice(&sub);
        }
        out
    }

    /// Decode a full [`TrellisSuperBlock64`] into `64` exact `int8x4` Hurwitz weight chunks (`|w_m| <= 60`).
    #[inline]
    pub fn decode_superblock_64(&self, sb: &TrellisSuperBlock64) -> [[i8; 4]; 64] {
        debug_assert_eq!(sb.config, self.config);
        self.decode_superblock_64_payload(sb.payload_bytes())
    }

    /// Exact zero-float `int64` dot product of a super-block against 256 `i32` activations.
    pub fn dot_superblock_64_i64(&self, sb: &TrellisSuperBlock64, x: &[i32; 256]) -> i64 {
        debug_assert_eq!(sb.config, self.config);
        let ws = self.decode_superblock_64(sb);
        let mut acc = 0i64;
        for c in 0..64 {
            let w = ws[c];
            let base = c * 4;
            acc += (w[0] as i64) * (x[base] as i64)
                + (w[1] as i64) * (x[base + 1] as i64)
                + (w[2] as i64) * (x[base + 2] as i64)
                + (w[3] as i64) * (x[base + 3] as i64);
        }
        acc
    }

    /// Exact zero-float `int64` dot product of a super-block against 256 `i8` activations.
    pub fn dot_superblock_64_i8_i64(&self, sb: &TrellisSuperBlock64, x: &[i8; 256]) -> i64 {
        debug_assert_eq!(sb.config, self.config);
        let ws = self.decode_superblock_64(sb);
        let mut acc = 0i64;
        for c in 0..64 {
            let w = ws[c];
            let base = c * 4;
            acc += (w[0] as i64) * (x[base] as i64)
                + (w[1] as i64) * (x[base + 1] as i64)
                + (w[2] as i64) * (x[base + 2] as i64)
                + (w[3] as i64) * (x[base + 3] as i64);
        }
        acc
    }

    /// Exact Viterbi encoder for one 16-chunk sub-trellis starting at `state = 0` (open trellis),
    /// with per-chunk non-negative MSE weights `chunk_weights` (e.g. Hessian diagonal for LDLQ).
    ///
    /// Returns `(chunk_codes, decoded_i8_chunks, weighted_sq_error)`.
    pub fn encode_subtrellis_viterbi_weighted(
        &self,
        xs: &[[f32; 4]; 16],
        chunk_weights: &[f32; 16],
        scale: f32,
    ) -> ([u16; 16], [[i8; 4]; 16], f64) {
        let s_n = self.config.num_states;
        let b_in = self.config.branch_bits() as usize;
        let b_n = self.config.num_branches();
        let rt_bits = self.config.rate.trellis_bits() as usize;
        let cs = self.config.coset_size();
        let mask = s_n - 1;
        let sc2 = scale * scale;
        let two_sc = 2.0 * scale;

        let mut dp = [f64::INFINITY; 32];
        let mut next_dp = [f64::INFINITY; 32];
        dp[0] = 0.0;

        let mut back_ps = [0u8; 16 * 32];
        let mut back_code = [0u16; 16 * 32];
        let mut back_pidx = [0u16; 16 * 32];

        // Max edges = 32 * 32 = 1024
        let mut best_d = [0.0f64; 1024];
        let mut best_code = [0u16; 1024];
        let mut best_pidx = [0u16; 1024];

        for t in 0..16 {
            let x = xs[t];
            let wt = chunk_weights[t] as f64;
            let x2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
            // Precompute the 4 positive Q8 inverse-rotations of x: {1, -i, -j, -k} * x
            let xq0 = x;
            let xq1 = [x[1], -x[0], x[3], -x[2]];
            let xq2 = [x[2], -x[3], -x[0], x[1]];
            let xq3 = [x[3], x[2], -x[1], -x[0]];

            for s in 0..s_n {
                if !dp[s].is_finite() {
                    continue;
                }
                let s_base = s << rt_bits;
                let e_base = s << b_in;
                for br in 0..b_n {
                    let e = e_base | br;
                    let mut bd = f32::MAX;
                    let mut best_tcode = 0usize;
                    let mut best_u = 0u8;
                    let mut bp = 0u16;

                    for idx in 0..cs {
                        let t_code = (idx << b_in) | br;
                        let pidx = s_base | t_code;
                        let c = self.protos_f32[pidx];
                        let d0 = xq0[0] * c[0] + xq0[1] * c[1] + xq0[2] * c[2] + xq0[3] * c[3];
                        let d1 = xq1[0] * c[0] + xq1[1] * c[1] + xq1[2] * c[2] + xq1[3] * c[3];
                        let d2 = xq2[0] * c[0] + xq2[1] * c[1] + xq2[2] * c[2] + xq2[3] * c[3];
                        let d3 = xq3[0] * c[0] + xq3[1] * c[1] + xq3[2] * c[2] + xq3[3] * c[3];

                        let a0 = d0.abs();
                        let a1 = d1.abs();
                        let a2 = d2.abs();
                        let a3 = d3.abs();

                        let (ad01, u01) = if a0 >= a1 {
                            (a0, if d0 >= 0.0 { 0u8 } else { 4u8 })
                        } else {
                            (a1, if d1 >= 0.0 { 1u8 } else { 5u8 })
                        };
                        let (ad23, u23) = if a2 >= a3 {
                            (a2, if d2 >= 0.0 { 2u8 } else { 6u8 })
                        } else {
                            (a3, if d3 >= 0.0 { 3u8 } else { 7u8 })
                        };
                        let (best_ad, best_ul) = if ad01 >= ad23 { (ad01, u01) } else { (ad23, u23) };

                        let dist = sc2 * self.norms2_f32[pidx] - two_sc * best_ad;
                        if dist < bd {
                            bd = dist;
                            best_tcode = t_code;
                            best_u = best_ul;
                            bp = pidx as u16;
                        }
                    }

                    best_d[e] = wt * ((x2 + bd).max(0.0) as f64);
                    best_code[e] = ((best_tcode as u16) << 3) | (best_u as u16);
                    best_pidx[e] = bp;
                }
            }

            for s in 0..s_n {
                next_dp[s] = f64::INFINITY;
            }
            for s in 0..s_n {
                let cur = dp[s];
                if !cur.is_finite() {
                    continue;
                }
                let e_base = s << b_in;
                let sh = (s << b_in) & mask;
                for br in 0..b_n {
                    let ns = (sh | br) & mask;
                    let e = e_base | br;
                    let cand = cur + best_d[e];
                    if cand < next_dp[ns] {
                        next_dp[ns] = cand;
                        back_ps[t * 32 + ns] = s as u8;
                        back_code[t * 32 + ns] = best_code[e];
                        back_pidx[t * 32 + ns] = best_pidx[e];
                    }
                }
            }
            dp = next_dp;
        }

        let mut best_s = 0usize;
        let mut best_err = f64::INFINITY;
        for s in 0..s_n {
            if dp[s] < best_err {
                best_err = dp[s];
                best_s = s;
            }
        }

        let mut codes = [0u16; 16];
        let mut decoded = [[0i8; 4]; 16];
        let mut s = best_s;
        for t in (0..16).rev() {
            let ps = back_ps[t * 32 + s] as usize;
            let code = back_code[t * 32 + s];
            let pidx = back_pidx[t * 32 + s] as usize;
            codes[t] = code;
            decoded[t] = q8_mul_i8((code & 7) as u8, self.protos[pidx]);
            s = ps;
        }
        (codes, decoded, best_err)
    }

    /// Exact Viterbi encoder for one 16-chunk sub-trellis starting at `state = 0` (open trellis).
    ///
    /// Returns `(chunk_codes, decoded_i8_chunks, total_sq_error)`.
    #[inline]
    pub fn encode_subtrellis_viterbi(
        &self,
        xs: &[[f32; 4]; 16],
        scale: f32,
    ) -> ([u16; 16], [[i8; 4]; 16], f64) {
        self.encode_subtrellis_viterbi_weighted(xs, &[1.0f32; 16], scale)
    }

    /// Encode a 64-chunk (256-weight) super-block across 4 independent 16-chunk sub-trellises
    /// using a fixed caller-supplied `scale`.
    ///
    /// Returns `(packed_superblock, exact_mse_sum)`.
    pub fn encode_superblock_64_with_scale(
        &self,
        xs: &[[f32; 4]; 64],
        scale: f32,
    ) -> (TrellisSuperBlock64, f64) {
        let lb = self.config.rate.lane_bytes();
        let mut payload = [0u8; TRELLIS_MAX_PAYLOAD_BYTES];
        let mut total_err = 0.0f64;

        for lane in 0..TRELLIS_LANES {
            let sub_in: &[[f32; 4]; 16] = xs[lane * 16..(lane + 1) * 16]
                .try_into()
                .expect("16 chunks per lane");
            let (codes, decoded, _) = self.encode_subtrellis_viterbi(sub_in, scale);
            pack_subtrellis_16(
                self.config.rate,
                &codes,
                &mut payload[lane * lb..(lane + 1) * lb],
            );
            for t in 0..16 {
                let x = sub_in[t];
                let w = decoded[t];
                for m in 0..4 {
                    let diff = (x[m] as f64) - (scale as f64) * (w[m] as f64);
                    total_err += diff * diff;
                }
            }
        }

        (
            TrellisSuperBlock64 {
                config: self.config,
                scale,
                payload,
            },
            total_err,
        )
    }

    /// Encode a 64-chunk (256-weight) super-block with optimal per-superblock scale search
    /// (RMS initialization + coordinate-descent scale refinement across all 4 parallel sub-trellises).
    ///
    /// Returns `(packed_superblock, exact_mse_sum)`.
    pub fn encode_superblock_64(&self, xs: &[[f32; 4]; 64]) -> (TrellisSuperBlock64, f64) {
        let mut sig = 0.0f64;
        for c in 0..64 {
            let x = xs[c];
            sig += (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) as f64;
        }
        if sig <= 1e-30 {
            return (
                TrellisSuperBlock64 {
                    config: self.config,
                    scale: 0.0,
                    payload: [0u8; TRELLIS_MAX_PAYLOAD_BYTES],
                },
                0.0,
            );
        }

        let rms = (sig / (TRELLIS_SUPERBLOCK_WEIGHTS as f64)).sqrt() as f32;
        let s_init = rms * self.unit_scale;

        let mut best_sb = TrellisSuperBlock64 {
            config: self.config,
            scale: s_init,
            payload: [0u8; TRELLIS_MAX_PAYLOAD_BYTES],
        };
        let mut best_err = f64::INFINITY;
        let lb = self.config.rate.lane_bytes();

        // 2-stage coordinate descent from RMS-calibrated scale (plus a slight radial probe)
        let mut cur_s = s_init;
        for iter in 0..2 {
            let mut payload = [0u8; TRELLIS_MAX_PAYLOAD_BYTES];
            let mut num = 0.0f64;
            let mut den = 0.0f64;

            for lane in 0..TRELLIS_LANES {
                let sub_in: &[[f32; 4]; 16] = xs[lane * 16..(lane + 1) * 16]
                    .try_into()
                    .expect("16 chunks per lane");
                let (codes, decoded, _) = self.encode_subtrellis_viterbi(sub_in, cur_s);
                pack_subtrellis_16(
                    self.config.rate,
                    &codes,
                    &mut payload[lane * lb..(lane + 1) * lb],
                );
                for t in 0..16 {
                    let x = sub_in[t];
                    let w = decoded[t];
                    let wf = [w[0] as f64, w[1] as f64, w[2] as f64, w[3] as f64];
                    num += (x[0] as f64) * wf[0]
                        + (x[1] as f64) * wf[1]
                        + (x[2] as f64) * wf[2]
                        + (x[3] as f64) * wf[3];
                    den += wf[0] * wf[0] + wf[1] * wf[1] + wf[2] * wf[2] + wf[3] * wf[3];
                }
            }

            if den > 0.0 {
                let opt_s = (num / den) as f32;
                let exact_err = (sig - (num * num) / den).max(0.0);
                if exact_err < best_err {
                    best_err = exact_err;
                    best_sb = TrellisSuperBlock64 {
                        config: self.config,
                        scale: opt_s,
                        payload,
                    };
                }
                if iter == 0 && (opt_s - cur_s).abs() <= 1e-4 * cur_s.abs() {
                    break;
                }
                cur_s = opt_s;
            } else {
                break;
            }
        }

        (best_sb, best_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isoclinic::{qmul_i64, E_BASIS};

    struct TestRng(u64);
    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
        }
        fn next_gauss2(&mut self) -> (f64, f64) {
            let u1 = self.next_f64().max(1e-15);
            let u2 = self.next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            (r * th.cos(), r * th.sin())
        }
        fn gen_superblock(&mut self) -> [[f32; 4]; 64] {
            let mut out = [[0.0f32; 4]; 64];
            for c in 0..64 {
                let (a, b) = self.next_gauss2();
                let (e, f) = self.next_gauss2();
                out[c] = [a as f32, b as f32, e as f32, f as f32];
            }
            out
        }
    }

    #[test]
    fn verify_q8_mul_matches_isoclinic_quaternion_algebra() {
        let samples = [[12i8, -34, 56, -60], [1, -3, 5, -7], [0, 60, -60, 2]];
        for p in samples {
            let p64 = [p[0] as i64, p[1] as i64, p[2] as i64, p[3] as i64];
            for u in 0..8u8 {
                let got = q8_mul_i8(u, p);
                let mut exp = qmul_i64(E_BASIS[(u & 3) as usize], p64);
                if (u & 4) != 0 {
                    exp = [-exp[0], -exp[1], -exp[2], -exp[3]];
                }
                assert_eq!(
                    [got[0] as i64, got[1] as i64, got[2] as i64, got[3] as i64],
                    exp,
                    "q8_mul_i8 mismatch for u={u}, p={p:?}"
                );
                let pf = [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32];
                let fwd = q8_mul_f32(u, pf);
                let back = q8_inv_mul_f32(u, fwd);
                assert_eq!(back, pf, "q8_inv_mul_f32 roundtrip failed for u={u}");
            }
        }
    }

    #[test]
    fn verify_all_codebooks_bound_60_and_hurwitz_2h() {
        for cfg in BetaTrellisConfig::ALL {
            let cb = BetaTrellisCodebook::new(cfg);
            assert_eq!(cb.protos().len(), cfg.num_prototypes());
            for &p in cb.protos() {
                assert!(is_hurwitz_2h(p), "prototype {p:?} not in 2H for {cfg:?}");
                for u in 0..8u8 {
                    let w = q8_mul_i8(u, p);
                    assert!(is_hurwitz_2h(w), "decoded {w:?} not in 2H for {cfg:?}");
                    for &coord in &w {
                        assert!(
                            coord.abs() <= TRELLIS_MAX_ABS_W,
                            "decoded coord {coord} exceeded 60 for {cfg:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn verify_bit_exact_pack_unpack_decode_and_i64_dot_all_configs() {
        let mut rng = TestRng::new(0x5EED_1234_ABCD_EF01);
        let xs = rng.gen_superblock();
        let mut act_i32 = [0i32; 256];
        let mut act_i8 = [0i8; 256];
        for i in 0..256 {
            let v = ((rng.next_u64() % 255) as i32) - 127;
            act_i32[i] = v * 17;
            act_i8[i] = v as i8;
        }

        for cfg in BetaTrellisConfig::ALL {
            let cb = BetaTrellisCodebook::new(cfg);
            let exp_bytes = match cfg.rate {
                BetaTrellisRate::Bpw150 => 48,
                BetaTrellisRate::Bpw200 => 64,
                BetaTrellisRate::Bpw250 => 80,
            };
            assert_eq!(cfg.superblock_payload_bytes(), exp_bytes);

            // 1. Direct encode -> pack -> unpack -> decode bit-exact roundtrip
            let (sb, mse_blk) = cb.encode_superblock_64(&xs);
            assert_eq!(sb.payload_bytes().len(), exp_bytes);
            assert!(mse_blk.is_finite() && mse_blk >= 0.0);

            let decoded = cb.decode_superblock_64(&sb);
            let decoded_raw = cb.decode_superblock_64_payload(sb.payload_bytes());
            assert_eq!(decoded, decoded_raw);

            // Verify every lane roundtrips through pack_subtrellis_16 / unpack_subtrellis_16
            for lane in 0..TRELLIS_LANES {
                let codes = unpack_subtrellis_16(cfg.rate, sb.lane_bytes(lane));
                let mut repacked = [0u8; 20];
                pack_subtrellis_16(cfg.rate, &codes, &mut repacked[..cfg.rate.lane_bytes()]);
                assert_eq!(&repacked[..cfg.rate.lane_bytes()], sb.lane_bytes(lane));
                let lane_dec = cb.decode_subtrellis_codes(&codes);
                assert_eq!(&lane_dec[..], &decoded[lane * 16..(lane + 1) * 16]);
            }

            // Verify every decoded coord <= 60 and exact MSE parity
            let mut ref_mse = 0.0f64;
            let mut ref_dot_i32 = 0i64;
            let mut ref_dot_i8 = 0i64;
            for c in 0..64 {
                let w = decoded[c];
                for m in 0..4 {
                    assert!(w[m].abs() <= TRELLIS_MAX_ABS_W);
                    let diff = (xs[c][m] as f64) - (sb.scale as f64) * (w[m] as f64);
                    ref_mse += diff * diff;
                    ref_dot_i32 += (w[m] as i64) * (act_i32[c * 4 + m] as i64);
                    ref_dot_i8 += (w[m] as i64) * (act_i8[c * 4 + m] as i64);
                }
            }
            assert!(
                (ref_mse - mse_blk).abs() < 1e-4,
                "MSE mismatch for {cfg:?}: ref={ref_mse} vs got={mse_blk}"
            );
            assert_eq!(cb.dot_superblock_64_i64(&sb, &act_i32), ref_dot_i32);
            assert_eq!(cb.dot_superblock_64_i8_i64(&sb, &act_i8), ref_dot_i8);
        }
    }

    #[test]
    fn verify_gaussian_sqnr_beats_td600_and_e8p_at_2bpw() {
        // Independent held-out seed (different from table training seeds)
        let mut rng = TestRng::new(0x0F1E_2D3C_4B5A_6978);
        let n_blks = 64usize; // 4,096 4D chunks = 16,384 weights (fast unit test!)
        let blocks: Vec<[[f32; 4]; 64]> = (0..n_blks).map(|_| rng.gen_superblock()).collect();
        let total_sig: f64 = blocks
            .iter()
            .flat_map(|b| b.iter())
            .map(|x| (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) as f64)
            .sum();

        for (s_n, min_db) in [(8usize, 10.75f64), (16, 10.85), (32, 10.90)] {
            let cfg = BetaTrellisConfig::new(BetaTrellisRate::Bpw200, s_n).unwrap();
            let cb = BetaTrellisCodebook::new(cfg);
            let mut total_err = 0.0f64;
            for blk in &blocks {
                let (_, err) = cb.encode_superblock_64(blk);
                total_err += err;
            }
            let sqnr = 10.0 * (total_sig / total_err).log10();
            assert!(
                sqnr >= min_db,
                "2.00 bpw S={s_n} SQNR {sqnr:.3} dB below target {min_db:.2} dB (Td-600=10.03, E8P=10.50)"
            );
        }
    }
}
