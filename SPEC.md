# Twindragon Specification (v1.0)

**Status:** Normative for `Twindragon H-Twist` (`Td-h1`–`Td-h5`, `K ∈ {1..5}`), `Twindragon-24` (`Td-24`), `Twindragon-600` (`Td-600`), and `.tdgn` binary checkpoints (with backward-compatible `.fspr` v1–v4 legacy reader support).
**License:** Apache-2.0.

---

## 1. Overview: The Twindragon 4D Quaternion Format Family

**Twindragon** is a unified family of four-dimensional (4D) quaternion weight formats, exact integer linear-algebra contracts, and native binary checkpoints (`.tdgn`) designed for low-bit neural network inference, training, and select-add near-memory hardware.

Every format in the Twindragon family partitions each weight matrix row $W \in \mathbb{R}^{R \times D}$ ($D = 4C$) into $C$ four-dimensional chunks $w_c \in \mathbb{R}^4$ identified with real quaternions $\mathbb{H} = \lbrace a + bi + cj + dk\rbrace$ under the Euclidean inner product $\langle u, x \rangle = \sum_{m=0}^3 u_m x_m$, and shares:

1. **Bit-exact integer contract:** Every quantized chunk decodes to an exact signed 8-bit integer 4-vector $w_c \in [-62, +62]^4 \subset \texttt{int8}$, guaranteeing bit-identical `int64` inner products across scalar, SIMD, GPU, and FPGA/ASIC backends.
2. **Multiplier-free incoherence:** Block-64 Randomized Walsh–Hadamard Transform (RHT-64) using deterministic SplitMix64 signs and exact $1/\sqrt{64} = 2^{-3}$ bit-shifts.
3. **Zero-repack conjugation and $Q_8$ closure:** Every codebook is strictly preserved under quaternion conjugation ($w \mapsto \bar{w}$) and left/right multiplication by $Q_8 = \lbrace \pm 1, \pm i, \pm j, \pm k\rbrace$, enabling zero-repack $4 \times 4$ isoclinic transpose (`W^T`) for backward passes.

The family matches each bit-rate regime to the optimal 4D algebraic object in $SU(2) \cong S^3$ and the Hurwitz lattice $D_4^*$:

| Long Name (Short Profile) | Status | Base bpw | 4D Algebraic Object | Gaussian SQNR | Primary Hardware Path |
|---|---|---:|---|---:|---|
| **Twindragon-24** (`Td-24`, 5b/6b) | **Normative** | `1.25 / 1.50` | 24-cell ($2T$) + $\beta$-dual ($2O$) + inner shell | `5.89 / 7.16 dB` | Pure select-add $T_{24}$ (0 extra adds) + MAC |
| **Twindragon-600** (`Td-600`, 8b) | **Normative** | `2.00` | 2-shell 600-cell ($2I$), Fibonacci `(8,5,3,0)` | `10.01 dB` | 1 B/4w $\to$ 1 KB `int8x4` LUT $\to$ MAC / INT8 TC |
| **Twindragon-H-Twist** (`Td-h1`–`Td-h5`) | **Normative** | `1.25–5.25` | Hurwitz lattice $D_4^*$, radix $\beta = -(1+i)$ | `5.57–21.67+ dB` | Pure select-add $T_{16}$ + MAC / INT8 TC |

---

## 2. Twindragon H-Twist Positional Numeral System (Normative)

### 2.1 Hurwitz Ring & Prime Radix $\beta = -(1+i)$

Let $\mathcal{H} = \mathbb{Z}^4 \cup (\mathbb{Z} + \tfrac{1}{2})^4$ denote the ring of Hurwitz quaternion integers (the scaled $D_4^*$ lattice), and let:
- $Q_8 = \lbrace \pm 1, \pm i, \pm j, \pm k\rbrace$ be the 8 axis units.
- $\mathcal{U}_{\text{half}} = \lbrace (\pm 1, \pm 1, \pm 1, \pm 1)\rbrace \subset \mathbb{Z}^4$ be the 16 doubled half-integer units.
- $\beta = -(1 + i) \in \mathcal{H}$ be the prime Hurwitz radix, with norm $|\beta|^2 = \beta\bar{\beta} = 2$, conjugate $\bar{\beta} = -1 + i$, inverse $\beta^{-1} = \tfrac{1}{2}\bar{\beta}$, and $\beta^2 = 2i$.

Left multiplication by $\beta$ and $\bar{\beta}$ on $(a, b, c, d) \in \mathbb{R}^4$ acts as a $\sqrt{2}$-scaled $45^\circ$ rotation in the $(a, b)$ and $(c, d)$ planes:

```math
\beta(a, b, c, d) = (-a + b,\; -a - b,\; -c + d,\; -c - d)
```
```math
\bar{\beta}(a, b, c, d) = (-(a + b),\; a - b,\; -(c + d),\; c - d)
```

requiring 4 additions/subtractions and 0 multiplications, and satisfying the exact adjoint identity:

```math
\langle \beta u, x \rangle = \langle u, \bar{\beta} x \rangle \qquad \forall\, u, x \in \mathbb{R}^4.
```

### 2.2 Symbol Definition & Zero-Collision Bijection

For digit order $K \in \lbrace 1, 2, 3, 4, 5\rbrace$, an **H-Twist symbol** consists of:
- A 1-bit twist flag $t \in \lbrace 0, 1\rbrace$, and
- $K$ four-bit nibbles $h_0, \dots, h_{K-1} \in \mathcal{U}_{\text{half}}$.

Its exact decoded signed integer 4-vector (representing $w = 2V$ for $V \in \mathcal{H}$) is:

```math
w(t, h_0, \dots, h_{K-1}) = \beta^t \sum_{k=0}^{K-1} 2^k h_k \in \mathbb{Z}^4.
```

For every $K \ge 1$, $(t, h_0, \dots, h_{K-1}) \mapsto w$ is a **zero-collision bijection** onto $2^{4K+1}$ distinct vectors in $\mathbb{Z}^4$ partitioned into two disjoint $D_4^*$ coset grids:
- **$t = 0$ (odd coset):** $q = \sum_{k=0}^{K-1} 2^k h_k$ bijects onto $Q_K = \lbrace -(2^K-1), \dots, +(2^K-1)\rbrace _{\text{odd}}^4 \subset (2\mathbb{Z}+1)^4$.
- **$t = 1$ (twisted even coset):** $w = \beta q$ bijects onto $\beta Q_K \subset (2\mathbb{Z})^4$ (an index-4, $45^\circ$-rotated, $\sqrt{2}$-expanded sublattice of $(2\mathbb{Z})^4$).

### 2.3 Canonical Nibble & Unsigned Coordinate Bijection

The 16 elements of $\mathcal{U}_{\text{half}}$ split into 8 positive representatives `HALF_UNITS_8[0..7]` and their negations:

| `mag` (`nib & 7`) | Vector `(v0, v1, v2, v3)` | `β * HALF_UNITS_8[mag]` |
|---:|---|---|
| `0` | `(+1, +1, +1, +1)` | `( 0, -2,  0, -2)` |
| `1` | `(+1, +1, +1, -1)` | `( 0, -2, -2,  0)` |
| `2` | `(+1, +1, -1, +1)` | `( 0, -2, +2,  0)` |
| `3` | `(+1, +1, -1, -1)` | `( 0, -2,  0, +2)` |
| `4` | `(+1, -1, +1, +1)` | `(-2,  0,  0, -2)` |
| `5` | `(+1, -1, +1, -1)` | `(-2,  0, -2,  0)` |
| `6` | `(+1, -1, -1, +1)` | `(-2,  0, +2,  0)` |
| `7` | `(+1, -1, -1, -1)` | `(-2,  0,  0, +2)` |

For a 4-bit nibble `nib ∈ 0..15`:
- `sign = (nib >> 3) & 1` (`0 → +1`, `1 → -1`),
- `mag = nib & 7` (`0..7`),
- `decode_nibble(nib) = (-1)^sign * HALF_UNITS_8[mag]`.

Equivalently, each odd coordinate $q_m \in [-(2^K-1), +(2^K-1)]$ bijects onto an unsigned $K$-bit integer $u_m \in \lbrace 0, \dots, 2^K - 1\rbrace$ via:

```math
u_m = \frac{q_m + (2^K - 1)}{2}, \qquad q_m = 2 u_m - (2^K - 1), \qquad h_{k,m} = 2\bigl((u_m \gg k) \mathbin{\&} 1\bigr) - 1.
```

This equivalence guarantees that the **nibble-plane representation** (`HTwistBlockedMatrix`) and the **unsigned-coordinate representation** (`HTwistDotMatrix`) encode the exact same mathematical set of codewords.

### 2.4 Twindragon H-Twist Rate Classes

| Long Name | Short Name | $K$ | Bits / 4w | Base bpw | G128 bpw (FP16) | Unique 4D | Max $|w_m|$ | `HTwistDot` stride (256w) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Twindragon-H-Twist-1` | `Td-h1` | 1 | 5 | `1.250` | `1.375` | 32 | 2 | `40 B` (`32 qs + 8 tw`) |
| `Twindragon-H-Twist-2` | `Td-h2` | 2 | 9 | `2.250` | `2.375` | 512 | 6 | `72 B` (`64 qs + 8 tw`) |
| `Twindragon-H-Twist-3` | `Td-h3` | 3 | 13 | `3.250` | `3.375` | 8,192 | 14 | `104 B` (`96 qs + 8 tw`) |
| `Twindragon-H-Twist-4` | `Td-h4` | 4 | 17 | `4.250` | `4.375` | 131,072 | 30 | `136 B` (`128 qs + 8 tw`) |
| `Twindragon-H-Twist-5` | `Td-h5` | 5 | 21 | `5.250` | `5.375` | 2,097,152 | 62 | `168 B` (`160 qs + 8 tw`) |

All classes $K \in \lbrace 1..5\rbrace$ satisfy $w_m \in [-62, +62] \subset \texttt{int8}$.

### 2.5 Exact $O(1)$ Euclidean Encoder

Given a scaled target $v \in \mathbb{R}^4$ and $M = 2^K - 1$:
1. Define $\mathrm{SnapOdd}_M(z)_m = \mathrm{clip}\bigl(2\lfloor z_m / 2 \rfloor + 1,\ -M,\ +M\bigr)$.
2. Compute $q_0 = \mathrm{SnapOdd}_M(v)$ and $d_0^2 = \Vert v - q_0\Vert _2^2$.
3. Compute $q_1 = \mathrm{SnapOdd}_M(\tfrac{1}{2}\bar{\beta}v)$, $w_1 = \beta q_1$, and $d_1^2 = \Vert v - w_1\Vert _2^2$.
4. Emit $(t=0, q_0)$ if $d_0^2 \le d_1^2$, else $(t=1, q_1)$.

---

## 3. Exact Integer Inner-Product Contract & $T_{16}$ Table (Normative)

### 3.1 Bit-Exact Matrix-Vector Contract

For coded matrix rows $r \in [0, R)$, 4-weight chunks $c \in [0, C)$, and quantized integer activation chunks $x_c \in [-B, B]^4$:

```math
\mathrm{acc}_r = \sum_{c=0}^{C-1} \langle w_{rc}, x_c \rangle \in \texttt{int64}.
```

**Conformance rule:** Every conformant backend (scalar reference, $T_{16}$ select-add AVX2/AVX-512/NEON/FPGA, and `HTwistDot` NEON `sdot` / AVX2 `vpmaddubsw` / CUDA `__dp4a` / CUDA INT8 Tensor Core `m16n8k32` / Metal `short4`) **MUST** produce the bit-identical `int64` integer sum over every group before floating-point scale flush.

### 3.2 Single 16-Entry Select-Add Table $T_{16}$

For integer activation chunk $x = (a, b, c, d) \in \mathbb{Z}^4$, define intermediates:
`ab_p = a + b`, `ab_m = a - b`, `cd_p = c + d`, `cd_m = c - d`.

Then $T_{16}[0..15]$ is constructed in **16 additions/subtractions, 8 left-shifts by 1, and 0 multiplications**:

| Index | Formula | Value |
|---:|---|---|
| `T16[0..3]` | `t = 0` | `ab_p + cd_p`, `ab_p + cd_m`, `ab_p - cd_m`, `ab_p - cd_p` |
| `T16[4..7]` | `t = 0` | `ab_m + cd_p`, `ab_m + cd_m`, `ab_m - cd_m`, `ab_m - cd_p` |
| `T16[8..11]` | `t = 1` | `-((b+d)<<1)`, `-((b+c)<<1)`, `(c-b)<<1`, `(d-b)<<1` |
| `T16[12..15]` | `t = 1` | `-((a+d)<<1)`, `-((a+c)<<1)`, `(c-a)<<1`, `(d-a)<<1` |

**Exact evaluation:**
```math
\langle w(t, \mathrm{nib}_0, \dots, \mathrm{nib}_{K-1}), x \rangle = \sum_{k=0}^{K-1} (-1)^{\mathrm{sign}(\mathrm{nib}_k)} \, T_{16}[8t + \mathrm{mag}(\mathrm{nib}_k)] \ll k.
```

**Tight intermediate bound & overflow-free narrow batching:**
```math
|T_{16}[i]| \le 4 \max(|a|, |b|, |c|, |d|) \qquad \forall\, i \in \{0..15\}.
```

- **A6 (`|x| ≤ 31`):** $|T_{16}[i]| \le 124 \lt  127$ fits in signed `int8`; up to 16 chunks accumulate in `int16` for all $K \le 4$.
- **A7 (`|x| ≤ 63`):** $|\bar{\beta}x| \le 126 \lt  127$ fits directly in signed `int8` for `x`-side twisted `sdot`/`__dp4a` kernels (the default runtime activation contract `qmax = 63`).
- **A8 (`|x| ≤ 127`):** $|T_{16}[i]| \le 508 \le 512$ fits in signed `int16` (11-bit signed in RTL/FPGA); $B_K \in \lbrace 16, 8, 4\rbrace$ chunks ($K \in \lbrace 2,3,4\rbrace$) accumulate in `int16` before widening to `int32`/`int64`.

### 3.3 Group Scaling

Each row is divided into groups of `group_chunks` chunks (default `32` chunks = `128` weights, or `8` chunks = `32` weights).
- **GroupFloat (default serving):** Each group stores one IEEE-754 binary16 (`f16`) weight scale $s_{r,g}$. Group flush computes `y_r += (acc_{r,g} as f32) * s_{r,g} * x_scale_g`.
- **GroupPowerOfTwo (multiplier-free PTQ/NMP):** Each group stores a signed integer exponent $e_{r,g}$, replacing the float flush with a bit-shift.

---

## 4. Zero-Repack Conjugation & $Q_8$-Action Closure (Normative)

Because $\tfrac{1}{2}\mathcal{U}_{\text{half}}$ is the union of the two non-identity cosets of $Q_8 \trianglelefteq 2T$ and $\beta$ normalizes $Q_8$ ($\beta^{-1} Q_8 \beta = Q_8$), every H-Twist codebook ($K \in \lbrace 1..5\rbrace$) is strictly closed under:

1. **Quaternion conjugation** $w \mapsto \bar{w}$, applied independently to every nibble plane via a 16-entry LUT `HTWIST_CONJ_NIB[t][nib]`:
   - `t = 0`: `(s0, s1, s2, s3) → (s0, -s1, -s2, -s3)`
   - `t = 1`: `β⁻¹ · conj(h) · conj(β) ⇒ (s0, s1, s2, s3) → (-s1, -s0, -s2, -s3)`
2. **Left multiplication by $\bar{e}_a \in \lbrace 1, -i, -j, -k\rbrace$**, via `HTWIST_LEFT_CONJ_BASIS_NIB[a][t][nib]`:
   - `t = 0`: left-multiply nibble by `{1, -i, -j, -k}`
   - `t = 1`: left-multiply nibble by $\beta^{-1}\bar{e}_a\beta \in \lbrace 1, -i, +k, -j\rbrace$.

Representing a $4 \times 4$ weight block orthogonally via $\mathbb{H} \otimes \mathbb{H}^{\text{op}} \cong \mathrm{Mat}_4(\mathbb{R})$ as four H-Twist symbols $(W^{(0)}, W^{(1)}, W^{(2)}, W^{(3)})$:
- **Forward:** $M(x) = \sum_{m=0}^3 W^{(m)} x e_m$
- **Backward:** $M^T(g) = \sum_{m=0}^3 \overline{W^{(m)}} g \bar{e}_m$

allows exact backward propagation directly from the packed quantized symbols via `HTWIST_CONJ_NIB` with zero dequantization or repacking.

---

## 5. Bit-Exact Binary Weight Layouts (Normative)

### 5.1 `HTwistDotMatrix` (Contiguous 256-Weight Super-Blocks)

Used by `TAG_HTWIST_DOT = 2` (default fast CPU/CUDA/Metal runtime kernels).
- Each row is padded to `num_blocks = ceil(chunks / 64)` contiguous super-blocks of `64` chunks (`256` weights).
- Super-block byte layout: `[qs: 32*K bytes | twist_u64: 8 bytes little-endian]`, total `block_stride = 32*K + 8` bytes.
- Bit `c ∈ 0..63` of `twist_u64` is the twist flag $t \in \lbrace 0,1\rbrace$ of chunk `c` (`weights [4c .. 4c+3]`).
- Let `u[0..255]` be the unsigned $K$-bit coordinates (`u_m = (q_m + 2^K - 1) >> 1`). The `qs` bytes are packed as:
  - **`K = 1` (`32 B qs`, `stride = 40 B`):** Two 16-byte high-bit blocks `h ∈ {0,1}` (128 weights each). Byte `h*16 + i` (`i ∈ 0..15`) packs bit `p ∈ 0..7` from `u[h*128 + p*16 + i] & 1`.
  - **`K = 2` (`64 B qs`, `stride = 72 B`):** Four 16-byte groups `g ∈ 0..3` (64 weights each). Byte `g*16 + i` packs 2-bit lanes `[u[base+i] | (u[base+16+i]<<2) | (u[base+32+i]<<4) | (u[base+48+i]<<6)]` where `base = g*64`.
  - **`K = 3` (`96 B qs`, `stride = 104 B`):** First `64 B` = low 2 bits packed identically to `K = 2`; trailing `32 B` = bit 2 (`(u >> 2) & 1`) packed identically to `K = 1`.
  - **`K = 4` (`128 B qs`, `stride = 136 B`):** Eight 16-byte groups `g ∈ 0..7` (32 weights each). Byte `g*16 + i` packs `(u[g*32 + i] & 0x0F) | ((u[g*32 + 16 + i] & 0x0F) << 4)`.
  - **`K = 5` (`160 B qs`, `stride = 168 B`):** First `128 B` = low 4 bits packed identically to `K = 4`; trailing `32 B` = bit 4 (`(u >> 4) & 1`) packed identically to `K = 1`.

### 5.2 `HTwistBlockedMatrix` (32-Row Zero-Multiply Shuffle Blocks)

Used by `TAG_HTWIST_0MUL = 1` (strictly multiplier-free `T16` SIMD/GPU/FPGA kernels, `K ∈ {2, 3, 4}`).
- Rows are padded to `padded_rows = ceil(rows / 32) * 32` (`num_blocks = padded_rows / 32`).
- `twists`: `[num_blocks][chunks]` array of `u32` (little-endian), where bit `lane ∈ 0..31` is the twist bit of row `b*32 + lane`.
- `nibs`: contiguous 32-byte lanes across the 32 rows per block:
  - **`K = 2`:** `[num_blocks][chunks][32]`, byte = `(nib0 & 0x0F) | ((nib1 & 0x0F) << 4)`.
  - **`K = 3`:** `[num_blocks][ceil(chunks/2) * 3][32]`; per chunk pair `(2m, 2m+1)`: plane 0 = `n01(2m)`, plane 1 = `n01(2m+1)`, plane 2 = `(nib2(2m) & 0x0F) | ((nib2(2m+1) & 0x0F) << 4)`.
  - **`K = 4`:** `[num_blocks][chunks * 2][32]`; per chunk `c`: plane `2c` = `n01(c)`, plane `2c+1` = `n23(c)`.

---

## 6. Deterministic Incoherence Transform: RHT-64 (Normative)

Online activation transform $x' = Q x$ applies an orthonormal block-64 Randomized Walsh–Hadamard Transform ($B = 64$, with $1/\sqrt{64} = 1/8 = 2^{-3}$):
1. Multiply elementwise by sign vector $s \in \lbrace -1, +1\rbrace ^D$ stored in `rht_signs` (or generated deterministically by SplitMix64).
2. Apply an unnormalized 64-point Walsh–Hadamard butterfly independently to each 64-element block (`6` butterfly stages, additions/subtractions only).
3. Multiply by `1/8` (`>> 3` in fixed-point).

**Canonical SplitMix64 sign generator (`generate_rht_signs(len, seed)`):**
```text
state = seed (u64)
for idx in 0..len:
    state = (state + 0x9E3779B97F4A7C15) mod 2^64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) mod 2^64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) mod 2^64
    z = z ^ (z >> 31)
    s[idx] = +1 if (z & 1) == 0 else -1
```

---

## 7. Native `.tdgn` Binary Checkpoint Format (Normative)

All multi-byte integers and IEEE-754 floats are **little-endian**. Slices are length-prefixed by a `u64` element count; optional fields are prefixed by a `u8` presence flag (`0 = None`, `1 = Some`).

### 7.1 Magic & Versioning

The canonical Twindragon container extension is **`.tdgn`** (`TDGN0001` magic). Conformant readers **MUST** also accept legacy `.fspr` (`FSPR0001`–`FSPR0004`) pre-rename checkpoints seamlessly.

| Magic (8 bytes) | Format Version | Scales | RoPE Scaling | Notes |
|---|---:|---|---|---|
| `TDGN0001` | 4 (`.tdgn`) | `f16` | Tagged (`0/1/2`) | Canonical Twindragon container (H-Twist + `Td-24` + `Td-600`, Q/K/V biases) |
| `FSPR0004` | 4 (legacy `.fspr`) | `f16` | Tagged (`0/1/2`) | Wire-identical legacy alias for `TDGN0001` |
| `FSPR0003` | 3 (legacy `.fspr`) | `f16` | Tagged (`0/1/2`) | Legacy streaming checkpoints (no optional Q/K/V biases) |
| `FSPR0002` | 2 (legacy `.fspr`) | `f16` | None | Legacy FP16 group scales |
| `FSPR0001` | 1 (legacy `.fspr`) | `f32` | None | Legacy dense/MoE |

### 7.2 File Layout

1. **Header (`ModelConfig`):**
   - `magic: [u8; 8]`
   - `hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, vocab_size: u32 × 7`
   - `rms_norm_eps: f32`, `rope_theta: f64`, `tie_word_embeddings: u8`
   - `num_experts, num_experts_per_tok, moe_intermediate_size: u32 × 3`, `norm_topk_prob: u8`
   - `rope_scaling` (v3+): `tag: u8` (`0 = None`; `1 = Linear { factor: f64 }`; `2 = Llama3 { factor, low_freq, high_freq: f64×3, orig_max_pos: u32 }`)
2. **Global weights:**
   - `embed_bf16: Option<Vec<u16>>` (`u8` tag + `u64` len + `u16` BF16 elements)
   - `lm_head: LinearWeight`
   - `final_norm: Vec<f32>`
3. **Layers (`0 .. num_hidden_layers`):**
   - `input_norm, post_attn_norm: Vec<f32>`
   - `q_norm, k_norm: Option<Vec<f32>>`
   - `q_proj, k_proj, v_proj, o_proj: LinearWeight`
   - `q_bias, k_bias, v_bias: Option<Vec<f32>>` (v4+)
   - `mlp_tag: u8`:
     - `0` (`Dense`): `gate_proj, up_proj, down_proj: LinearWeight`
     - `1` (`MoE`): `num_experts: u32`, `top_k: u32`, `norm_topk_prob: u8`, `router_gate: Vec<f32>`, `experts[0..num_experts]` (each `gate_proj, up_proj, down_proj`), `shared_expert: Option<ExpertMlp>`, `shared_expert_gate: Option<Vec<f32>>`

### 7.3 `LinearWeight` Tag Registry

| Tag | Variant | Payload |
|---:|---|---|
| `0` | `Bf16` | `rows: u32`, `cols: u32`, `data: Vec<u16>` |
| `1` | `HTwist0Mul` | `qmax: i32`, `rows, padded_rows, chunks: u32×3`, `k_bits: u8`, `group_chunks, num_groups: u32×2`, `packed_bytes: u64`, `rht_block_size: u32`, `nibs: Vec<u8>`, `twists: Vec<u32>`, `group_scales: Vec<f16>`, `rht_signs: Option<Vec<i8>>` |
| `2` | `HTwistDot` | `qmax: i32`, `rows, chunks, num_blocks: u32×3`, `k_bits: u8` (`1..5` H-Twist; sentinel `24` = `Td-24`, `60` = `Td-600`), `qs_bytes_per_block, block_stride, group_chunks, num_groups: u32×4`, `packed_bytes: u64`, `rht_block_size: u32`, `data: Vec<u8>`, `group_scales: Vec<f16>`, `rht_signs: Option<Vec<i8>>` |
| `3` | *Reserved* | Standalone `Twindragon24` (`Td-24`, Section 8.1) |
| `4` | *Reserved* | Standalone `Twindragon600` (`Td-600`, Section 8.2) |

### 7.4 Standard MoE Runtime Profiles

| Short Profile | Long Name | Attention `(QKV, O)` | Expert `(Gate/Up, Down)` | Group Size | Typical Body bpw (235B) |
|---|---|---|---|---:|---:|
| `Td-h4` | `Twindragon-H-Twist-4` | `(H5, H5)` | `(H4, H4)` | `128` | `~4.42` |
| `Td-h34` | `Twindragon-H-Twist-3.4` | `(H5, H5)` | `(H3, H4)` | `128` | `~3.76` |
| `Td-h3` | `Twindragon-H-Twist-3` | `(H5, H5)` | `(H3, H3)` | `128` | `~3.44` |
| `Td-h23` | `Twindragon-H-Twist-2.3` | `(H5, H5)` | `(H2, H3)` | `128` | `~2.79` |
| `Td-h2` | `Twindragon-H-Twist-2` | `(H5, H5)` | `(H2, H2)` | `128` | `~2.47` |
| `Td-600` | `Twindragon-600` | `(H5, H5)` | `(600-cell, 600-cell)` | `128` | `~2.22` |
| `Td-24` | `Twindragon-24` | `(H5, H5)` | `(24-cell, 24-cell)` | `128` | `~1.74` |
| `Td-h1` | `Twindragon-H-Twist-1` | `(H5, H5)` | `(H1, H1)` | `128` | `~1.50` |

---

## 8. Regular 4-Polytope Extensions (Sub-2-Bit & 1-Byte 2-Bit)

### 8.1 `Twindragon-24` (`Td-24`, `1.25 / 1.50 bpw`, Pure Select-Add $T_{24}$)

For single-lookup sub-2-bit quantization, widening $T_{16}$ to $T_{24}$ adds the 4 sign-folded $Q_8$ axis entries (`2a, 2b, 2c, 2d`) and 4 sign-folded $\beta Q_8$ entries (`-2(a+b), 2(a-b), -2(c+d), 2(c-d)`). Because all 4 twisted entries are already produced in Stage 1 of `build_htwist_table16`, **`T24` requires 0 additional adders** and fits in one 32-deep FPGA `RAM32X1D`:

- **`Td-24` 5-bit (`1.25 bpw`, 5 bits / 4w, 32 pts, `5.89 dB`):** $\mathcal{U}_{24} \cup \tfrac{1}{2}Q_8 \subset [-2, +2]^4$ (`24` outer 24-cell points at $r=2$ + `8` inner axis points $(\pm 1,0,0,0)$ at $r=1$).
- **`Td-24` 6-bit flagship (`1.50 bpw`, 6 bits / 4w = `3 B / 16w`, 64 pts, `7.16 dB`):** Three consecutive $\sqrt{2}$ half-octave integer shells in $[-2, +2]^4$:
  - `idx 0..11` (+ sign): $\mathcal{U}_{24}$ ($24$ pts, $r = 2$) via `T24[0..11]`
  - `idx 12..23` (+ sign): $\beta\mathcal{U}_{24}$ ($24$ pts, $r = 2\sqrt{2}$) via `T24[12..23]`
  - `idx 24..31` (+ sign): $\tfrac{1}{2}\beta\mathcal{U}_{\text{half}}$ ($16$ pts, $r = \sqrt{2}$, entries in $\lbrace 0, \pm 1\rbrace$) via `T24[12..19] >> 1` (exact integer division since every entry of `βU_half` is even).

Both formats have `0%` collisions, exact `int8` decoding in `[-2, +2]^4`, and strict closure under conjugation and $Q_8$ action.

### 8.2 `Twindragon-600` (`Td-600`, `2.00 bpw`, 1 Byte / 4 Weights, 1 KB `int8x4` LUT)

At exact `2.00 bpw` (256 points per 4 weights), `Td-600` replaces fixed-direction radial padding with the 120-vertex **600-cell** (binary icosahedral group $2I$) using the integer Fibonacci approximation $\varphi \approx 8/5$:

- **Base 120-vertex shell $S_{120} \subset \mathbb{Z}^4$:**
  - `24` scaled 24-cell vertices: permutations of $(\pm 10, 0, 0, 0)$ (`8`) and $(\pm 5, \pm 5, \pm 5, \pm 5)$ (`16`), norm $= 10.00$.
  - `96` Fibonacci golden vertices: all 12 even permutations ($A_4$) of $(\pm 8, \pm 5, \pm 3, 0)$ with all 8 sign flips, norm $= \sqrt{98} \approx 9.90$.
- **256-entry 1-byte codebook (`10.01 dB`, beating the 256-point $D_4^*$ ball at `9.85 dB`):**
  - `0..15`: inner $(\pm 5, \pm 5, \pm 5, \pm 5)$ tesseract shell (norm $= 10$)
  - `16..135`: $2 \cdot S_{120}$ middle 600-cell shell (norm $\approx 20$)
  - `136..255`: $3 \cdot S_{120}$ outer 600-cell shell (norm $\approx 30$, all entries in `[-30, +30]^4 \subset \texttt{int8}`, exact integer `1:2:3` ratio)
- **Hardware execution:** 1 byte per 4 weights indexes a constant **1,024-byte `int8x4[256]` LUT** directly feeding `__dp4a`, `sdot`, or INT8 Tensor Cores.
- **Exact algebraic closure:** Because all $Q_8$ coordinate permutations `(01)(23)`, `(02)(13)`, `(03)(12)` belong to the Klein four-group $V_4 \subset A_4$ (even permutations), even the integer Fibonacci `(8, 5, 3, 0)` codebook is **strictly closed** under both quaternion conjugation and left/right $Q_8$ action.

---

### 8.3 `D-Twist` and `E-Twist` (`Td-d0`, `Td-e1` to `Td-e4`)

A codeword is zero, or $2^o(\beta^{t+T}u + \sum_{k\lt T}\beta^{t+k}d_k)$ with $u \in \mathcal{U}_{24}$ and two-bit digits $d_k \in \mathcal{D}_4$. The head $(o, t)$ MUST be one of $(0,0), (0,1), (1,0), (1,1), (2,0)$, which gives 120 nonzero heads and packs with zero into 7 bits. In E-Twist, chunks $2m$ and $2m+1$ share the finest digit $d_0$. D-Twist shares no digit.

| Profile | Tail digits $T$ | Shared digit | Base bpw | With `G128` scales | Max $\lvert w \rvert$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Td-d0` | 0 | no | 1.75 | 1.88 | 8 |
| `Td-e1` | 1 | yes | 2.00 | 2.12 | 16 |
| `Td-e2` | 2 | yes | 2.50 | 2.62 | 28 |
| `Td-e3` | 3 | yes | 3.00 | 3.12 | 36 |
| `Td-e4` | 4 | yes | 3.50 | 3.62 | 60 |

The wide profiles, `Td-e1w` to `Td-e4w` and `Td-d0w` to `Td-d4w`, allow all four octaves (192 heads) and cost 0.25 bpw more. Earlier names are accepted as input: see the [data guide](docs/DATA_GUIDE.md#4-profile-names-in-recorded-results).

---

## 9. Conformance & Reference Implementation

The reference implementation lives in the Apache-2.0 Rust workspace (internal crate directories retain their original `twindragon-*` package identifiers for ABI/import compatibility):
- `crates/twindragon-core`: Canonical `HTwistSymbol`, `build_htwist_table16`, `matvec_htwist_ref`, `HTWIST_CONJ_NIB`, `HTWIST_LEFT_CONJ_BASIS_NIB`, `generate_rht_signs`, and legacy v0.1 `PermTf`/`LutSm` Ladder Level Factoring.
- `crates/twindragon-kernels`: Bit-exact `HTwistBlockedMatrix` (`T16`) and `HTwistDotMatrix` (NEON `sdot`, AVX2, AVX-512, `Td-24`, `Td-600`) verified against `matvec_htwist_ref` with 0-ULP `int64` tolerance.
- `cuda/twindragon_cuda_rt.cu` & `metal/twindragon_runtime.metal`: Bit-exact GPU decode (`__dp4a`, `short4`) and prefill (`m16n8k32` INT8 Tensor Cores, `simdgroup_matrix`) across `Td-24`, `Td-600`, and `Td-h1`–`Td-h5`.
- `crates/twindragon-runtime/src/format.rs` & `python/export_tdgn.py`: Native `.tdgn` / legacy `.fspr` v1–v4 serializer/deserializer.
