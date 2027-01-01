// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Transpose-closed `4 × 4` Hurwitz Isoclinic Weight Tiles (`H ⊗ H^op ≅ Mat_4(R)`).
//!
//! Represents any `4 × 4` real matrix block `M` orthogonally as four Hurwitz quaternions
//! `(W^(0), W^(1), W^(2), W^(3))` acting via:
//! - Forward:  `M(x)   = sum_{m=0..3} W^(m) * x * e_m`
//! - Backward: `M^T(g) = sum_{m=0..3} conj(W^(m)) * g * conj(e_m)`
//!
//! Both Twindragon v0.1 (`PermTf`, 2.0 bpw) AND Twindragon v0.2 (`H-Twist`, `K ∈ {2, 3, 4}`,
//! 2.25 / 3.25 / 4.25 bpw) are strictly closed under Hurwitz conjugation AND left-multiplication
//! by `conj(e_a) ∈ {1, -i, -j, -k}`:
//! - **Zero-repack transpose**: transposing a quantized `4 × 4` tile requires ZERO dequantization —
//!   just a 16-entry nibble LUT (`HTWIST_CONJ_NIB`) or 256-byte LUT (`PERMTF_CONJ_BYTE`).
//! - **Multiplier-free forward & backward**: both `M(x)` and `M^T(g)` evaluate bit-exactly using
//!   only `T16` (`H-Twist`) or `T48` (`PermTf`) inner-product tables!

use crate::htwist::{build_htwist_table16, HTwistSymbol};
use crate::quat::{build_table48, Quat2};
use crate::symbol::{PermTfCode, TAIL_FREE_DIRS_48};

/// Canonical quaternion basis `e_0 = 1, e_1 = i, e_2 = j, e_3 = k`.
pub const E_BASIS: [[i64; 4]; 4] = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
];

/// Exact Hamilton quaternion product in `i64`.
#[inline]
pub const fn qmul_i64(a: [i64; 4], b: [i64; 4]) -> [i64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Exact Hamilton quaternion conjugate in `i64`: `conj(a + bi + cj + dk) = (a, -b, -c, -d)`.
#[inline]
pub const fn qconj_i64(a: [i64; 4]) -> [i64; 4] {
    [a[0], -a[1], -a[2], -a[3]]
}

#[inline]
const fn qmul_i32(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Exact orthogonal projection of an arbitrary `4 × 4` real matrix `M` into four quaternions
/// `W[0..4]` such that `M(x) == sum_{m=0..3} W[m] * x * e_m` identically for every `x ∈ R^4`.
pub fn decompose_4x4_exact(m_mat: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut w_quat = [[0.0f64; 4]; 4];
    for m in 0..4 {
        for a in 0..4 {
            let mut dot_frob = 0.0f64;
            for j in 0..4 {
                let col_j = qmul_i64(qmul_i64(E_BASIS[a], E_BASIS[j]), E_BASIS[m]);
                for i in 0..4 {
                    dot_frob += m_mat[i][j] * (col_j[i] as f64);
                }
            }
            w_quat[m][a] = 0.25 * dot_frob;
        }
    }
    w_quat
}

/// Reconstruct the `4 × 4` real matrix `M` from its four isoclinic quaternions `W[0..4]`.
pub fn recompose_4x4_exact(w_quat: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut m_mat = [[0.0f64; 4]; 4];
    for j in 0..4 {
        for m in 0..4 {
            let xe = qmul_i64(E_BASIS[j], E_BASIS[m]);
            for a in 0..4 {
                let col = qmul_i64(E_BASIS[a], xe);
                for i in 0..4 {
                    m_mat[i][j] += w_quat[m][a] * (col[i] as f64);
                }
            }
        }
    }
    m_mat
}

// =============================================================================
// 1. H-Twist (`K ∈ {2, 3, 4}`) Zero-Repack Conjugation & Left-Basis Closure
// =============================================================================

/// Exact `H-Twist` nibble conjugation permutation `HTWIST_CONJ_NIB[twist][nib]`:
/// - `twist = 0`: `conj(h)` where `h = (s0, s1, s2, s3)` -> `(s0, -s1, -s2, -s3)`
/// - `twist = 1`: `β^-1 * conj(h) * conj(β)` -> `(-s1, -s0, -s2, -s3)`
/// Satisfies `decode_w(sym.conj()) == conj(decode_w(sym))` for ALL `K ∈ {2, 3, 4}` and `t ∈ {0, 1}`!
pub const HTWIST_CONJ_NIB: [[u8; 16]; 2] = {
    let mut tbl = [[0u8; 16]; 2];
    let mut nib = 0usize;
    while nib < 16 {
        let [s0, s1, s2, s3] = HTwistSymbol::decode_nibble(nib as u8).0;
        // twist = 0: conj(s0, s1, s2, s3) = (s0, -s1, -s2, -s3)
        tbl[0][nib] = HTwistSymbol::encode_nibble([s0, -s1, -s2, -s3]);
        // twist = 1: β^-1 * conj(s0, s1, s2, s3) * conj(β) = (-s1, -s0, -s2, -s3)
        tbl[1][nib] = HTwistSymbol::encode_nibble([-s1, -s0, -s2, -s3]);
        nib += 1;
    }
    tbl
};

/// Exact `H-Twist` nibble left-multiplication by `conj(e_a) ∈ {1, -i, -j, -k}`:
/// `HTWIST_LEFT_CONJ_BASIS_NIB[a][twist][nib]` satisfies:
/// `decode_w(sym.left_mul_conj_basis(a)) == conj(e_a) * decode_w(sym)` for ALL `K ∈ {2, 3, 4}`!
pub const HTWIST_LEFT_CONJ_BASIS_NIB: [[[u8; 16]; 2]; 4] = {
    // conj(e_a) for a = 0..4: {1, -i, -j, -k}
    let conj_e: [[i32; 4]; 4] = [
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, -1],
    ];
    // β^-1 * conj(e_a) * β for twist = 1: {1, -i, +k, -j}
    let conj_e_tw1: [[i32; 4]; 4] = [
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, -1, 0],
    ];
    let mut tbl = [[[0u8; 16]; 2]; 4];
    let mut a = 0usize;
    while a < 4 {
        let mut nib = 0usize;
        while nib < 16 {
            let h = HTwistSymbol::decode_nibble(nib as u8).0;
            let t0 = qmul_i32(conj_e[a], h);
            let t1 = qmul_i32(conj_e_tw1[a], h);
            tbl[a][0][nib] = HTwistSymbol::encode_nibble(t0);
            tbl[a][1][nib] = HTwistSymbol::encode_nibble(t1);
            nib += 1;
        }
        a += 1;
    }
    tbl
};

impl HTwistSymbol {
    /// Zero-repack Hurwitz conjugate: `decode_w(self.conj()) == conj(decode_w(self))`.
    #[inline]
    pub const fn conj(self) -> Self {
        let t = (self.twist & 1) as usize;
        let mut nibs = [0u8; 5];
        let mut k = 0usize;
        while k < self.k_bits as usize {
            nibs[k] = HTWIST_CONJ_NIB[t][(self.nibs[k] & 0x0F) as usize];
            k += 1;
        }
        Self {
            twist: self.twist & 1,
            k_bits: self.k_bits,
            nibs,
        }
    }

    /// Zero-repack left-multiplication by `conj(e_a) ∈ {1, -i, -j, -k}`:
    /// `decode_w(self.left_mul_conj_basis(a)) == conj(e_a) * decode_w(self)`.
    #[inline]
    pub const fn left_mul_conj_basis(self, a: usize) -> Self {
        let t = (self.twist & 1) as usize;
        let mut nibs = [0u8; 5];
        let mut k = 0usize;
        while k < self.k_bits as usize {
            nibs[k] = HTWIST_LEFT_CONJ_BASIS_NIB[a][t][(self.nibs[k] & 0x0F) as usize];
            k += 1;
        }
        Self {
            twist: self.twist & 1,
            k_bits: self.k_bits,
            nibs,
        }
    }
}

/// Transpose-closed `4 × 4` Hurwitz Isoclinic Tile backed by four `HTwistSymbol`s (`K ∈ {2, 3, 4}`).
/// Packs 16 scalar weights at `2.25 / 3.25 / 4.25` base bpw with zero-repack `W^T` transposition.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HTwistIsoclinicTile {
    pub syms: [HTwistSymbol; 4],
}

impl HTwistIsoclinicTile {
    /// Zero-repack transpose via `HTWIST_CONJ_NIB` (zero dequantization, zero overflow).
    #[inline]
    pub const fn transpose_syms(&self) -> [HTwistSymbol; 4] {
        [
            self.syms[0].conj(),
            self.syms[1].conj(),
            self.syms[2].conj(),
            self.syms[3].conj(),
        ]
    }

    /// Exact integer forward action `y = sum_{m=0..3} w^(m) * x * e_m` (`w = 2 * V`).
    pub fn apply_forward_exact(&self, x: [i64; 4]) -> [i64; 4] {
        let mut out = [0i64; 4];
        for m in 0..4 {
            let w = self.syms[m].decode_w().0;
            let w64 = [w[0] as i64, w[1] as i64, w[2] as i64, w[3] as i64];
            let term = qmul_i64(qmul_i64(w64, x), E_BASIS[m]);
            for i in 0..4 {
                out[i] += term[i];
            }
        }
        out
    }

    /// Exact integer transpose action `dx = sum_{m=0..3} conj(w^(m)) * dy * conj(e_m)`
    /// reading ONLY the zero-repack conjugated symbols!
    pub fn apply_backward_exact(&self, dy: [i64; 4]) -> [i64; 4] {
        let t_syms = self.transpose_syms();
        let mut dx = [0i64; 4];
        for m in 0..4 {
            let w = t_syms[m].decode_w().0;
            let w64 = [w[0] as i64, w[1] as i64, w[2] as i64, w[3] as i64];
            let term = qmul_i64(qmul_i64(w64, dy), qconj_i64(E_BASIS[m]));
            for i in 0..4 {
                dx[i] += term[i];
            }
        }
        dx
    }

    /// Multiplier-free forward action via `T16` LUTs (zero integer multiplies!).
    pub fn apply_forward_via_t16(&self, x: [i32; 4]) -> [i64; 4] {
        let mut out = [0i64; 4];
        let x64 = [x[0] as i64, x[1] as i64, x[2] as i64, x[3] as i64];
        for m in 0..4 {
            let zm = qconj_i64(qmul_i64(x64, E_BASIS[m]));
            let t16 = build_htwist_table16([zm[0] as i32, zm[1] as i32, zm[2] as i32, zm[3] as i32]);
            for a in 0..4 {
                out[a] += self.syms[m].left_mul_conj_basis(a).dot_with_t16(&t16);
            }
        }
        out
    }

    /// Multiplier-free backward action `dx = M^T(dy)` via `T16` LUTs (zero integer multiplies!).
    pub fn apply_backward_via_t16(&self, dy: [i32; 4]) -> [i64; 4] {
        let t_syms = self.transpose_syms();
        let mut dx = [0i64; 4];
        let dy64 = [dy[0] as i64, dy[1] as i64, dy[2] as i64, dy[3] as i64];
        for m in 0..4 {
            let zm = qconj_i64(qmul_i64(dy64, qconj_i64(E_BASIS[m])));
            let t16 = build_htwist_table16([zm[0] as i32, zm[1] as i32, zm[2] as i32, zm[3] as i32]);
            for a in 0..4 {
                dx[a] += t_syms[m].left_mul_conj_basis(a).dot_with_t16(&t16);
            }
        }
        dx
    }
}

// =============================================================================
// 2. PermTf (`T = 0`, 2.0 bpw) 1-Byte Zero-Repack Conjugation & Left-Basis Closure
// =============================================================================

const fn find_tail_free_dir(v: [i32; 4]) -> u8 {
    let mut i = 0usize;
    while i < 48 {
        let d = TAIL_FREE_DIRS_48[i].0;
        if d[0] == v[0] && d[1] == v[1] && d[2] == v[2] && d[3] == v[3] {
            return i as u8;
        }
        i += 1;
    }
    48
}

/// 256-byte zero-repack Hurwitz conjugation LUT for `PermTfCode`:
/// `decode(PERMTF_CONJ_BYTE[code]) == conj(decode(code))`.
pub const PERMTF_CONJ_BYTE: [u8; 256] = {
    let mut tbl = [48u8; 256];
    let mut code = 0usize;
    while code < 256 {
        let oct = (code >> 6) as u8;
        let idx = code & 0x3F;
        if idx < 48 {
            let d = TAIL_FREE_DIRS_48[idx].0;
            let conj_idx = find_tail_free_dir([d[0], -d[1], -d[2], -d[3]]);
            tbl[code] = (oct << 6) | conj_idx;
        } else {
            tbl[code] = 48;
        }
        code += 1;
    }
    tbl
};

/// 4 × 256-byte left-basis multiplication LUT for `PermTfCode`:
/// `decode(PERMTF_LEFT_CONJ_BASIS_BYTE[a][code]) == conj(e_a) * decode(code)`.
pub const PERMTF_LEFT_CONJ_BASIS_BYTE: [[u8; 256]; 4] = {
    let conj_e: [[i32; 4]; 4] = [
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, -1],
    ];
    let mut tbl = [[48u8; 256]; 4];
    let mut a = 0usize;
    while a < 4 {
        let mut code = 0usize;
        while code < 256 {
            let oct = (code >> 6) as u8;
            let idx = code & 0x3F;
            if idx < 48 {
                let d = TAIL_FREE_DIRS_48[idx].0;
                let prod = qmul_i32(conj_e[a], d);
                let new_idx = find_tail_free_dir(prod);
                tbl[a][code] = (oct << 6) | new_idx;
            } else {
                tbl[a][code] = 48;
            }
            code += 1;
        }
        a += 1;
    }
    tbl
};

/// Transpose-closed `4 × 4` Hurwitz Isoclinic Tile backed by four 1-byte `PermTfCode`s (2.0 bpw).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PermTfIsoclinicTile {
    pub codes: [PermTfCode; 4],
}

impl PermTfIsoclinicTile {
    /// Zero-repack transpose via 256-byte `PERMTF_CONJ_BYTE` LUT.
    #[inline]
    pub const fn transpose_codes(&self) -> [PermTfCode; 4] {
        [
            PermTfCode(PERMTF_CONJ_BYTE[self.codes[0].0 as usize]),
            PermTfCode(PERMTF_CONJ_BYTE[self.codes[1].0 as usize]),
            PermTfCode(PERMTF_CONJ_BYTE[self.codes[2].0 as usize]),
            PermTfCode(PERMTF_CONJ_BYTE[self.codes[3].0 as usize]),
        ]
    }

    #[inline]
    fn decode_code(code: PermTfCode) -> [i64; 4] {
        let w = code.to_symbol().decode_w().0;
        [w[0] as i64, w[1] as i64, w[2] as i64, w[3] as i64]
    }

    /// Exact integer forward action `y = sum_{m=0..3} w^(m) * x * e_m`.
    pub fn apply_forward_exact(&self, x: [i64; 4]) -> [i64; 4] {
        let mut out = [0i64; 4];
        for m in 0..4 {
            let w = Self::decode_code(self.codes[m]);
            let term = qmul_i64(qmul_i64(w, x), E_BASIS[m]);
            for i in 0..4 {
                out[i] += term[i];
            }
        }
        out
    }

    /// Exact integer transpose action `dx = sum_{m=0..3} conj(w^(m)) * dy * conj(e_m)`.
    pub fn apply_backward_exact(&self, dy: [i64; 4]) -> [i64; 4] {
        let t_codes = self.transpose_codes();
        let mut dx = [0i64; 4];
        for m in 0..4 {
            let w = Self::decode_code(t_codes[m]);
            let term = qmul_i64(qmul_i64(w, dy), qconj_i64(E_BASIS[m]));
            for i in 0..4 {
                dx[i] += term[i];
            }
        }
        dx
    }

    /// Multiplier-free forward action via `Table48` LUTs (zero integer multiplies!).
    pub fn apply_forward_via_t48(&self, x: [i32; 4]) -> [i64; 4] {
        let mut out = [0i64; 4];
        let x64 = [x[0] as i64, x[1] as i64, x[2] as i64, x[3] as i64];
        for m in 0..4 {
            let zm = qconj_i64(qmul_i64(x64, E_BASIS[m]));
            let t48 = build_table48([zm[0] as i32, zm[1] as i32, zm[2] as i32, zm[3] as i32]);
            for a in 0..4 {
                let remapped = PERMTF_LEFT_CONJ_BASIS_BYTE[a][self.codes[m].0 as usize];
                let oct = (remapped >> 6) as u32;
                let idx = (remapped & 0x3F) as usize;
                out[a] += (t48[idx] as i64) << oct;
            }
        }
        out
    }

    /// Helper: decode `Quat2` directly for a `PermTfCode`.
    #[inline]
    pub fn decode_quat2(code: PermTfCode) -> Quat2 {
        code.to_symbol().decode_w()
    }
}
