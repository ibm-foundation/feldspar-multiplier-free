// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Block-4 LDL^T factorization for exact Hessian-aware 4D vector quantization (Block-4 LDLQ / GPTQ).

/// Block-4 `L * D * L^T` factorization of a `K x K` SPD Hessian (`K = 4 * C`).
///
/// - `d_blocks[c]` is a `4x4` SPD matrix `D_c`.
/// - `l_lower` stores the strictly lower blocks `L_{j, c}` (`j > c`), each `4x4`,
///   accessible via `l_block(j, c)`.
///
/// Because `H = L D L^T`, for any row error `e = w - w_hat`:
/// `e^T H e = sum_{c=0}^{C-1} (e_c + sum_{j > c} L_{j,c}^T e_j)^T D_c (e_c + sum_{j > c} L_{j,c}^T e_j)`.
pub struct Block4Ldl {
    pub chunks: usize,
    pub d_blocks: Vec<[[f64; 4]; 4]>,
    /// Row-major storage of `L` blocks `L[j * chunks + c]` for `j > c`.
    l_blocks: Vec<[[f64; 4]; 4]>,
}

impl Block4Ldl {
    /// Compute the Block-4 `L D L^T` factorization of `H` (row-major `K x K`, `K = 4 * chunks`).
    /// Adds relative diagonal damping `damp * mean(diag(H))` for numerical stability.
    pub fn factorize(h: &[f64], k: usize, damp_ratio: f64) -> Self {
        assert_eq!(k % 4, 0, "K must be divisible by 4");
        assert_eq!(h.len(), k * k);
        let chunks = k / 4;

        let mean_diag: f64 = (0..k).map(|i| h[i * k + i]).sum::<f64>() / (k as f64);
        let damp = (damp_ratio * mean_diag.abs()).max(1e-8);

        // Working copy of lower-triangular 4x4 blocks A[j, c] for j >= c.
        let mut a_blocks = vec![[[0.0f64; 4]; 4]; chunks * chunks];
        for j in 0..chunks {
            for c in 0..=j {
                let mut blk = [[0.0f64; 4]; 4];
                for r in 0..4 {
                    for col in 0..4 {
                        let mut val = h[(4 * j + r) * k + (4 * c + col)];
                        if j == c && r == col {
                            val += damp;
                        }
                        blk[r][col] = val;
                    }
                }
                a_blocks[j * chunks + c] = blk;
            }
        }

        let mut d_blocks = vec![[[0.0f64; 4]; 4]; chunks];
        let mut l_blocks = vec![[[0.0f64; 4]; 4]; chunks * chunks];

        // Right-looking block-4 LDL^T:
        // For c = 0..chunks:
        //   D_c = A[c, c] (symmetrized)
        //   For j = c+1..chunks:
        //     L[j, c] = A[j, c] * D_c^{-1}
        //   For j = c+1..chunks, i = c+1..=j:
        //     A[j, i] -= L[j, c] * A[i, c]^T   (since L[j,c]*D_c*L[i,c]^T = L[j,c]*A[i,c]^T!)
        for c in 0..chunks {
            let mut dc = a_blocks[c * chunks + c];
            // Symmetrize D_c and ensure positive definiteness
            for r in 0..4 {
                for col in (r + 1)..4 {
                    let avg = 0.5 * (dc[r][col] + dc[col][r]);
                    dc[r][col] = avg;
                    dc[col][r] = avg;
                }
            }
            let dc_inv = invert_spd_4x4(&dc, damp * 1e-3);
            d_blocks[c] = dc;

            for j in (c + 1)..chunks {
                let ajc = a_blocks[j * chunks + c];
                l_blocks[j * chunks + c] = matmul_4x4(&ajc, &dc_inv);
            }

            // Schur complement update
            for j in (c + 1)..chunks {
                let ljc = l_blocks[j * chunks + c];
                for i in (c + 1)..=j {
                    let aic = a_blocks[i * chunks + c];
                    let upd = matmul_4x4_nt(&ljc, &aic);
                    let target = &mut a_blocks[j * chunks + i];
                    for r in 0..4 {
                        for col in 0..4 {
                            target[r][col] -= upd[r][col];
                        }
                    }
                }
            }
        }

        Self {
            chunks,
            d_blocks,
            l_blocks,
        }
    }

    /// Multi-threaded Block-4 `L D L^T` factorization across `num_threads` CPU cores.
    pub fn factorize_par(h: &[f64], k: usize, damp_ratio: f64, num_threads: usize) -> Self {
        let threads = num_threads.max(1);
        if threads == 1 || k <= 512 {
            return Self::factorize(h, k, damp_ratio);
        }
        assert_eq!(k % 4, 0, "K must be divisible by 4");
        assert_eq!(h.len(), k * k);
        let chunks = k / 4;

        let mean_diag: f64 = (0..k).map(|i| h[i * k + i]).sum::<f64>() / (k as f64);
        let damp = (damp_ratio * mean_diag.abs()).max(1e-8);

        let mut a_blocks = vec![[[0.0f64; 4]; 4]; chunks * chunks];
        for j in 0..chunks {
            for c in 0..=j {
                let mut blk = [[0.0f64; 4]; 4];
                for r in 0..4 {
                    for col in 0..4 {
                        let mut val = h[(4 * j + r) * k + (4 * c + col)];
                        if j == c && r == col {
                            val += damp;
                        }
                        blk[r][col] = val;
                    }
                }
                a_blocks[j * chunks + c] = blk;
            }
        }

        let mut d_blocks = vec![[[0.0f64; 4]; 4]; chunks];
        let mut l_blocks = vec![[[0.0f64; 4]; 4]; chunks * chunks];
        // Scratch column caches for fast Schur complement access
        let mut l_col = vec![[[0.0f64; 4]; 4]; chunks];
        let mut a_col = vec![[[0.0f64; 4]; 4]; chunks];

        for c in 0..chunks {
            let mut dc = a_blocks[c * chunks + c];
            for r in 0..4 {
                for col in (r + 1)..4 {
                    let avg = 0.5 * (dc[r][col] + dc[col][r]);
                    dc[r][col] = avg;
                    dc[col][r] = avg;
                }
            }
            let dc_inv = invert_spd_4x4(&dc, damp * 1e-3);
            d_blocks[c] = dc;

            for j in (c + 1)..chunks {
                let ajc = a_blocks[j * chunks + c];
                let ljc = matmul_4x4(&ajc, &dc_inv);
                l_blocks[j * chunks + c] = ljc;
                l_col[j] = ljc;
                a_col[j] = ajc;
            }

            let rem_rows = chunks - (c + 1);
            if rem_rows == 0 {
                continue;
            }
            if rem_rows < 32 {
                for j in (c + 1)..chunks {
                    let ljc = l_col[j];
                    let row_base = j * chunks;
                    for i in (c + 1)..=j {
                        let upd = matmul_4x4_nt(&ljc, &a_col[i]);
                        let target = &mut a_blocks[row_base + i];
                        for r in 0..4 {
                            for col in 0..4 {
                                target[r][col] -= upd[r][col];
                            }
                        }
                    }
                }
            } else {
                let tail_slice = &mut a_blocks[(c + 1) * chunks..];
                let rows_per_t = (rem_rows + threads - 1) / threads;
                let l_ref = &l_col;
                let a_ref = &a_col;
                std::thread::scope(|s| {
                    let mut rest = tail_slice;
                    for t in 0..threads {
                        let local_j0 = t * rows_per_t;
                        if local_j0 >= rem_rows {
                            break;
                        }
                        let local_j1 = (local_j0 + rows_per_t).min(rem_rows);
                        let (chunk_slice, next_rest) =
                            rest.split_at_mut((local_j1 - local_j0) * chunks);
                        rest = next_rest;
                        s.spawn(move || {
                            for local_j in 0..(local_j1 - local_j0) {
                                let j = c + 1 + local_j0 + local_j;
                                let ljc = l_ref[j];
                                let row_off = local_j * chunks;
                                for i in (c + 1)..=j {
                                    let upd = matmul_4x4_nt(&ljc, &a_ref[i]);
                                    let target = &mut chunk_slice[row_off + i];
                                    for r in 0..4 {
                                        for col in 0..4 {
                                            target[r][col] -= upd[r][col];
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            }
        }

        Self {
            chunks,
            d_blocks,
            l_blocks,
        }
    }

    #[inline]
    pub fn l_block(&self, j: usize, c: usize) -> &[[f64; 4]; 4] {
        debug_assert!(j > c);
        &self.l_blocks[j * self.chunks + c]
    }
}

/// Transform a `K x K` Hessian under right-side orthonormal RHT: `H' = Q * H * Q^T`.
pub fn transform_hessian_rht(h: &[f64], k: usize, signs: &[i8], block_size: usize) -> Vec<f64> {
    use twindragon_core::apply_rht_forward_f64;
    assert_eq!(h.len(), k * k);
    // Step 1: apply Q to every row of H -> T = H * Q^T (Wait: apply_rht_forward computes Q * v).
    // Since Q is symmetric in blocks up to signs: (Q H Q^T)_{ij} = apply Q to cols, then apply Q to rows!
    let mut tmp = h.to_vec();
    // Apply Q to each row vector (computes H * Q^T)
    for r in 0..k {
        apply_rht_forward_f64(&mut tmp[r * k..(r + 1) * k], signs, block_size);
    }
    // Transpose -> apply Q to each row -> transpose back (computes Q * (H * Q^T))
    let mut t = vec![0.0f64; k * k];
    for r in 0..k {
        for c in 0..k {
            t[c * k + r] = tmp[r * k + c];
        }
    }
    for r in 0..k {
        apply_rht_forward_f64(&mut t[r * k..(r + 1) * k], signs, block_size);
    }
    let mut out = vec![0.0f64; k * k];
    for r in 0..k {
        for c in 0..k {
            out[c * k + r] = t[r * k + c];
        }
    }
    out
}

#[inline]
fn matmul_4x4(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut c = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i][k];
            for j in 0..4 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

/// Computes `A * B^T` for 4x4 matrices.
#[inline]
fn matmul_4x4_nt(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut c = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = a[i][0] * b[j][0]
                + a[i][1] * b[j][1]
                + a[i][2] * b[j][2]
                + a[i][3] * b[j][3];
        }
    }
    c
}

/// Invert a 4x4 SPD matrix via Cholesky `L L^T`.
fn invert_spd_4x4(a: &[[f64; 4]; 4], floor_eps: f64) -> [[f64; 4]; 4] {
    let mut l = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][i] = sum.max(floor_eps.max(1e-12)).sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    // Invert lower triangular L -> Linv
    let mut linv = [[0.0f64; 4]; 4];
    for i in 0..4 {
        linv[i][i] = 1.0 / l[i][i];
        for j in (i + 1)..4 {
            let mut sum = 0.0;
            for k in i..j {
                sum -= l[j][k] * linv[k][i];
            }
            linv[j][i] = sum / l[j][j];
        }
    }
    // A^{-1} = Linv^T * Linv
    let mut inv = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut sum = 0.0;
            for k in i.max(j)..4 {
                sum += linv[k][i] * linv[k][j];
            }
            inv[i][j] = sum;
        }
    }
    inv
}
