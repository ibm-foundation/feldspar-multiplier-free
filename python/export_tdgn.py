# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Native Twindragon `.fspr` v3 (`FSPR0003`) Binary Checkpoint Exporter (Python / NumPy).

Packs `HTwistQuantResult` (`K ∈ {2, 3, 4, 5}`, `G128` or `G32`, optional RHT-64 signs)
into the exact `TAG_HTWIST_DOT` 256-weight super-block layout consumed by
`crates/twindragon-runtime/src/format.rs` (CPU AMX/NEON/AVX2 & Apple Silicon Metal GPU).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import BinaryIO, Optional

import numpy as np

TDGN_MAGIC_V3 = b"TDGN0003"
TDGN_MAGIC_V4 = b"TDGN0004"
FSPR_MAGIC_V3 = b"FSPR0003"
FSPR_MAGIC_V4 = b"FSPR0004"
TAG_MLP_DENSE = 0
TAG_MLP_MOE = 1
TAG_BF16 = 0
TAG_HTWIST_DOT = 2

DOT_BLOCK_CHUNKS = 64
DOT_BLOCK_WEIGHTS = 256


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert FP32 array to round-to-nearest-even BF16 stored as uint16."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even matching Rust/IEEE BF16
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def pack_htwist_dot_np(
    q_odd: np.ndarray,
    twists: np.ndarray,
    k_bits: int,
) -> tuple[bytes, int, int, int]:
    """
    Vectorized NumPy replica of `HTwistDotMatrix::from_symbols` (`crates/twindragon-kernels/src/htwist_dot.rs`).

    Args:
      q_odd:  int32 array `[rows, chunks, 4]` with odd values in `[-(2^K-1), +(2^K-1)]`
      twists: uint8 array `[rows, chunks]` with values in `{0, 1}`
      k_bits: int in `{2, 3, 4, 5}`

    Returns:
      `(data_bytes, num_blocks, qs_bytes_per_block, block_stride)`
    """
    assert k_bits in (1, 2, 3, 4, 5), f"unsupported k_bits={k_bits}"
    rows, chunks, four = q_odd.shape
    assert four == 4 and twists.shape == (rows, chunks)

    num_blocks = (chunks + DOT_BLOCK_CHUNKS - 1) // DOT_BLOCK_CHUNKS
    padded_chunks = num_blocks * DOT_BLOCK_CHUNKS
    qs_bytes_per_block = k_bits * 32
    block_stride = qs_bytes_per_block + 8

    max_odd = (1 << k_bits) - 1
    u = ((q_odd.astype(np.int32) + max_odd) >> 1).astype(np.uint8)  # [rows, chunks, 4]
    tw = (twists.astype(np.uint8) & 1)

    if padded_chunks > chunks:
        pad_c = padded_chunks - chunks
        u = np.concatenate([u, np.zeros((rows, pad_c, 4), dtype=np.uint8)], axis=1)
        tw = np.concatenate([tw, np.zeros((rows, pad_c), dtype=np.uint8)], axis=1)

    # Reshape into [rows, num_blocks, 256] weights and [rows, num_blocks, 64] twists
    u_blk = u.reshape(rows, num_blocks, DOT_BLOCK_WEIGHTS)
    tw_blk = tw.reshape(rows, num_blocks, DOT_BLOCK_CHUNKS)

    out = np.zeros((rows, num_blocks, block_stride), dtype=np.uint8)

    if k_bits == 1:
        # 2 halves of 128 weights -> 16 bytes each (1 bit across 8 planes)
        uh = u_blk.reshape(rows, num_blocks, 2, 8, 16) & 1
        hi = np.zeros((rows, num_blocks, 2, 16), dtype=np.uint8)
        for p in range(8):
            hi |= uh[:, :, :, p, :] << p
        out[:, :, 0:32] = hi.reshape(rows, num_blocks, 32)
    elif k_bits in (2, 3):
        # 4 groups of 64 weights -> 16 bytes each (2-bit lanes)
        u4 = u_blk.reshape(rows, num_blocks, 4, 4, 16)  # [R, B, g=4, lane=4, i=16]
        low = (
            (u4[:, :, :, 0, :] & 3)
            | ((u4[:, :, :, 1, :] & 3) << 2)
            | ((u4[:, :, :, 2, :] & 3) << 4)
            | ((u4[:, :, :, 3, :] & 3) << 6)
        )
        out[:, :, 0:64] = low.reshape(rows, num_blocks, 64)
        if k_bits == 3:
            # 2 halves of 128 weights -> 16 bytes each (bit 2 across 8 planes)
            uh = ((u_blk.reshape(rows, num_blocks, 2, 8, 16) >> 2) & 1)
            hi = np.zeros((rows, num_blocks, 2, 16), dtype=np.uint8)
            for p in range(8):
                hi |= uh[:, :, :, p, :] << p
            out[:, :, 64:96] = hi.reshape(rows, num_blocks, 32)
    else:
        # K = 4 or 5: 8 groups of 32 weights -> 16 bytes each (4-bit nibbles)
        u2 = u_blk.reshape(rows, num_blocks, 8, 2, 16)
        low = (u2[:, :, :, 0, :] & 0x0F) | ((u2[:, :, :, 1, :] & 0x0F) << 4)
        out[:, :, 0:128] = low.reshape(rows, num_blocks, 128)
        if k_bits == 5:
            # 2 halves of 128 weights -> 16 bytes each (bit 4 across 8 planes)
            uh = ((u_blk.reshape(rows, num_blocks, 2, 8, 16) >> 4) & 1)
            hi = np.zeros((rows, num_blocks, 2, 16), dtype=np.uint8)
            for p in range(8):
                hi |= uh[:, :, :, p, :] << p
            out[:, :, 128:160] = hi.reshape(rows, num_blocks, 32)

    # Pack 64 twist bits into 8 little-endian bytes (bit c = chunk c)
    tw_bytes = np.packbits(tw_blk, axis=-1, bitorder="little")  # [R, B, 8]
    out[:, :, qs_bytes_per_block:block_stride] = tw_bytes

    return out.tobytes(), num_blocks, qs_bytes_per_block, block_stride


def _write_f32_slice(f: BinaryIO, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
    f.write(struct.pack("<Q", a.size))
    f.write(a.tobytes())


def _write_u16_slice(f: BinaryIO, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<u2").reshape(-1)
    f.write(struct.pack("<Q", a.size))
    f.write(a.tobytes())


def write_fspr_htwist_dot_linear(
    f: BinaryIO,
    q_odd: Optional[np.ndarray] = None,
    twists: Optional[np.ndarray] = None,
    group_scales: Optional[np.ndarray] = None,
    k_bits: int = 4,
    group_size: int = 128,
    rht_signs: Optional[np.ndarray] = None,
    rht_block_size: int = 64,
    qmax: int = 63,
    indices: Optional[np.ndarray] = None,
) -> int:
    """Write one `TAG_HTWIST_DOT` linear matrix (H-Twist `K∈{1..5}` or Polytope `K∈{24,60}`) to `.fspr` v3 stream."""
    assert group_scales is not None
    if k_bits in (24, 60):
        from twindragon_polytope import pack_polytope_dot_np
        assert indices is not None
        rows, chunks = indices.shape
        group_chunks = group_size // 4
        num_groups = chunks // group_chunks
        assert group_scales.shape == (rows, num_groups), (
            f"scale shape {group_scales.shape} != ({rows}, {num_groups})"
        )
        data_arr, num_blocks, qs_bytes, block_stride = pack_polytope_dot_np(indices, k_bits)
        data_bytes = data_arr.tobytes()
    else:
        assert q_odd is not None and twists is not None
        rows, chunks, _ = q_odd.shape
        group_chunks = group_size // 4
        num_groups = chunks // group_chunks
        assert group_scales.shape == (rows, num_groups), (
            f"scale shape {group_scales.shape} != ({rows}, {num_groups})"
        )
        data_bytes, num_blocks, qs_bytes, block_stride = pack_htwist_dot_np(q_odd, twists, k_bits)
    scales_f16 = np.ascontiguousarray(group_scales, dtype="<f2").reshape(-1)
    packed_bytes = len(data_bytes) + scales_f16.size * 2

    f.write(struct.pack(
        "<BiIIIBIIIIQIQ",
        TAG_HTWIST_DOT,
        int(qmax),
        int(rows),
        int(chunks),
        int(num_blocks),
        int(k_bits),
        int(qs_bytes),
        int(block_stride),
        int(group_chunks),
        int(num_groups),
        int(packed_bytes),
        int(rht_block_size if rht_signs is not None else 0),
        len(data_bytes),
    ))
    f.write(data_bytes)
    f.write(struct.pack("<Q", scales_f16.size))
    f.write(scales_f16.tobytes())

    if rht_signs is None:
        f.write(struct.pack("<B", 0))
    else:
        s8 = np.ascontiguousarray(rht_signs, dtype=np.int8).reshape(-1)
        f.write(struct.pack("<BQ", 1, s8.size))
        f.write(s8.tobytes())
    return packed_bytes


class FsprV3StreamingWriter:
    """Streaming `.fspr` v3 (`FSPR0003`) writer — writes header + 1 layer at a time."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "wb")

    def write_header(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        vocab_size: int,
        rms_norm_eps: float,
        rope_theta: float,
        tie_word_embeddings: bool,
        num_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        norm_topk_prob: bool,
        embed_bf16_u16: Optional[np.ndarray],
        lm_head_q: dict,
        final_norm_f32: np.ndarray,
    ) -> None:
        f = self._f
        f.write(TDGN_MAGIC_V3)
        f.write(struct.pack(
            "<IIIIIIIfdBIIIB",
            int(hidden_size),
            int(intermediate_size),
            int(num_hidden_layers),
            int(num_attention_heads),
            int(num_key_value_heads),
            int(head_dim),
            int(vocab_size),
            float(rms_norm_eps),
            float(rope_theta),
            1 if tie_word_embeddings else 0,
            int(num_experts),
            int(num_experts_per_tok),
            int(moe_intermediate_size),
            1 if norm_topk_prob else 0,
        ))
        if embed_bf16_u16 is None:
            f.write(struct.pack("<B", 0))
        else:
            f.write(struct.pack("<B", 1))
            _write_u16_slice(f, embed_bf16_u16)

        write_fspr_htwist_dot_linear(f, **lm_head_q)
        _write_f32_slice(f, final_norm_f32)

    def write_moe_layer(
        self,
        *,
        input_norm: np.ndarray,
        post_attn_norm: np.ndarray,
        q_norm: Optional[np.ndarray],
        k_norm: Optional[np.ndarray],
        q_proj: dict,
        k_proj: dict,
        v_proj: dict,
        o_proj: dict,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        router_gate_f32: np.ndarray,
        experts: list[tuple[dict, dict, dict]],
        shared_expert: Optional[tuple[dict, dict, dict]] = None,
        shared_expert_gate: Optional[np.ndarray] = None,
    ) -> None:
        f = self._f
        _write_f32_slice(f, input_norm)
        _write_f32_slice(f, post_attn_norm)
        for opt_n in (q_norm, k_norm):
            if opt_n is None:
                f.write(struct.pack("<B", 0))
            else:
                f.write(struct.pack("<B", 1))
                _write_f32_slice(f, opt_n)

        write_fspr_htwist_dot_linear(f, **q_proj)
        write_fspr_htwist_dot_linear(f, **k_proj)
        write_fspr_htwist_dot_linear(f, **v_proj)
        write_fspr_htwist_dot_linear(f, **o_proj)

        f.write(struct.pack("<BIIB", TAG_MLP_MOE, int(num_experts), int(top_k), 1 if norm_topk_prob else 0))
        _write_f32_slice(f, router_gate_f32)
        for g_q, u_q, d_q in experts:
            write_fspr_htwist_dot_linear(f, **g_q)
            write_fspr_htwist_dot_linear(f, **u_q)
            write_fspr_htwist_dot_linear(f, **d_q)

        if shared_expert is None:
            f.write(struct.pack("<B", 0))
        else:
            f.write(struct.pack("<B", 1))
            for qd in shared_expert:
                write_fspr_htwist_dot_linear(f, **qd)

        if shared_expert_gate is None:
            f.write(struct.pack("<B", 0))
        else:
            f.write(struct.pack("<B", 1))
            _write_f32_slice(f, shared_expert_gate)

    def close(self) -> None:
        self._f.flush()
        self._f.close()


class FsprV4StreamingWriter:
    """Streaming `.fspr` v4 (`FSPR0004`) writer supporting Llama-3 RoPE scaling & Dense/MoE layers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "wb")

    def write_header(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        vocab_size: int,
        rms_norm_eps: float,
        rope_theta: float,
        tie_word_embeddings: bool,
        num_experts: int = 0,
        num_experts_per_tok: int = 0,
        moe_intermediate_size: int = 0,
        norm_topk_prob: bool = False,
        rope_scaling: Optional[dict] = None,
        embed_bf16_u16: Optional[np.ndarray],
        lm_head_q: dict,
        final_norm_f32: np.ndarray,
    ) -> None:
        f = self._f
        f.write(TDGN_MAGIC_V4)
        f.write(struct.pack(
            "<IIIIIIIfdBIIIB",
            int(hidden_size),
            int(intermediate_size),
            int(num_hidden_layers),
            int(num_attention_heads),
            int(num_key_value_heads),
            int(head_dim),
            int(vocab_size),
            float(rms_norm_eps),
            float(rope_theta),
            1 if tie_word_embeddings else 0,
            int(num_experts),
            int(num_experts_per_tok),
            int(moe_intermediate_size or intermediate_size),
            1 if norm_topk_prob else 0,
        ))
        # v4 rope_scaling tag
        if not rope_scaling:
            f.write(struct.pack("<B", 0))
        else:
            rtype = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").lower()
            if rtype == "llama3":
                f.write(struct.pack(
                    "<BdddI",
                    2,
                    float(rope_scaling["factor"]),
                    float(rope_scaling["low_freq_factor"]),
                    float(rope_scaling["high_freq_factor"]),
                    int(rope_scaling["original_max_position_embeddings"]),
                ))
            elif rtype == "linear":
                f.write(struct.pack("<Bd", 1, float(rope_scaling["factor"])))
            else:
                f.write(struct.pack("<B", 0))

        if embed_bf16_u16 is None:
            f.write(struct.pack("<B", 0))
        else:
            f.write(struct.pack("<B", 1))
            _write_u16_slice(f, embed_bf16_u16)

        write_fspr_htwist_dot_linear(f, **lm_head_q)
        _write_f32_slice(f, final_norm_f32)

    def write_dense_layer(
        self,
        *,
        input_norm: np.ndarray,
        post_attn_norm: np.ndarray,
        q_norm: Optional[np.ndarray],
        k_norm: Optional[np.ndarray],
        q_proj: dict,
        k_proj: dict,
        v_proj: dict,
        o_proj: dict,
        gate_proj: dict,
        up_proj: dict,
        down_proj: dict,
        q_bias: Optional[np.ndarray] = None,
        k_bias: Optional[np.ndarray] = None,
        v_bias: Optional[np.ndarray] = None,
    ) -> None:
        f = self._f
        _write_f32_slice(f, input_norm)
        _write_f32_slice(f, post_attn_norm)
        for opt_n in (q_norm, k_norm):
            if opt_n is None:
                f.write(struct.pack("<B", 0))
            else:
                f.write(struct.pack("<B", 1))
                _write_f32_slice(f, opt_n)

        write_fspr_htwist_dot_linear(f, **q_proj)
        write_fspr_htwist_dot_linear(f, **k_proj)
        write_fspr_htwist_dot_linear(f, **v_proj)
        write_fspr_htwist_dot_linear(f, **o_proj)

        for opt_b in (q_bias, k_bias, v_bias):
            if opt_b is None:
                f.write(struct.pack("<B", 0))
            else:
                f.write(struct.pack("<B", 1))
                _write_f32_slice(f, opt_b)

        f.write(struct.pack("<B", TAG_MLP_DENSE))
        write_fspr_htwist_dot_linear(f, **gate_proj)
        write_fspr_htwist_dot_linear(f, **up_proj)
        write_fspr_htwist_dot_linear(f, **down_proj)

    def close(self) -> None:
        self._f.flush()
        self._f.close()


# -----------------------------------------------------------------------------
# Bit-Exact `.fspr` v3 Unpacker & Fast GPU HF Model Loader (Zero Re-Quantization!)
# -----------------------------------------------------------------------------


def unpack_htwist_dot_np(
    data_bytes: bytes,
    rows: int,
    chunks: int,
    num_blocks: int,
    k_bits: int,
    qs_bytes_per_block: int,
    block_stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact inverse of `pack_htwist_dot_np`.
    Returns `(q_odd [rows, chunks, 4] int32, twists [rows, chunks] uint8)`.
    """
    assert k_bits in (1, 2, 3, 4, 5), f"unsupported k_bits={k_bits}"
    raw = np.frombuffer(data_bytes, dtype=np.uint8).reshape(rows, num_blocks, block_stride)

    if k_bits == 1:
        hi = raw[:, :, 0:32].reshape(rows, num_blocks, 2, 16)
        uh = np.empty((rows, num_blocks, 2, 8, 16), dtype=np.uint8)
        for p in range(8):
            uh[:, :, :, p, :] = (hi >> p) & 1
        u_blk = uh.reshape(rows, num_blocks, DOT_BLOCK_WEIGHTS)
    elif k_bits in (2, 3):
        low = raw[:, :, 0:64].reshape(rows, num_blocks, 4, 16)
        u4 = np.empty((rows, num_blocks, 4, 4, 16), dtype=np.uint8)
        u4[:, :, :, 0, :] = low & 3
        u4[:, :, :, 1, :] = (low >> 2) & 3
        u4[:, :, :, 2, :] = (low >> 4) & 3
        u4[:, :, :, 3, :] = (low >> 6) & 3
        u_blk = u4.reshape(rows, num_blocks, DOT_BLOCK_WEIGHTS)
        if k_bits == 3:
            hi = raw[:, :, 64:96].reshape(rows, num_blocks, 2, 16)
            uh = np.empty((rows, num_blocks, 2, 8, 16), dtype=np.uint8)
            for p in range(8):
                uh[:, :, :, p, :] = (hi >> p) & 1
            u_blk = u_blk | (uh.reshape(rows, num_blocks, DOT_BLOCK_WEIGHTS) << 2)
    else:
        low = raw[:, :, 0:128].reshape(rows, num_blocks, 8, 16)
        u2 = np.empty((rows, num_blocks, 8, 2, 16), dtype=np.uint8)
        u2[:, :, :, 0, :] = low & 0x0F
        u2[:, :, :, 1, :] = (low >> 4) & 0x0F
        u_blk = u2.reshape(rows, num_blocks, DOT_BLOCK_WEIGHTS)
        if k_bits == 5:
            hi = raw[:, :, 128:160].reshape(rows, num_blocks, 2, 16)
            uh = np.empty((rows, num_blocks, 2, 8, 16), dtype=np.uint8)
            for p in range(8):
                uh[:, :, :, p, :] = (hi >> p) & 1
            u_blk = u_blk | (uh.reshape(rows, num_blocks, DOT_BLOCK_WEIGHTS) << 4)

    tw_bytes = raw[:, :, qs_bytes_per_block:block_stride]
    tw_blk = np.unpackbits(tw_bytes, axis=-1, bitorder="little")  # [R, B, 64]
    twists = np.ascontiguousarray(tw_blk.reshape(rows, num_blocks * DOT_BLOCK_CHUNKS)[:, :chunks])

    max_odd = (1 << k_bits) - 1
    u = u_blk.reshape(rows, num_blocks * DOT_BLOCK_CHUNKS, 4)[:, :chunks, :]
    q_odd = ((u.astype(np.int32) << 1) - max_odd)
    return q_odd, twists


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Expected {n} bytes from .fspr v3 stream, got {len(buf)}")
    return buf


def _read_f32_slice(f: BinaryIO) -> np.ndarray:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return np.frombuffer(_read_exact(f, n * 4), dtype="<f4").copy()


def _read_u16_slice(f: BinaryIO) -> np.ndarray:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return np.frombuffer(_read_exact(f, n * 2), dtype="<u2").copy()


def read_fspr_htwist_dot_linear(f: BinaryIO) -> dict:
    """Read one `TAG_HTWIST_DOT` linear matrix from `.fspr` v3 stream."""
    hdr_fmt = "<BiIIIBIIIIQIQ"
    hdr = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
    (
        tag,
        qmax,
        rows,
        chunks,
        num_blocks,
        k_bits,
        qs_bytes,
        block_stride,
        group_chunks,
        num_groups,
        packed_bytes,
        rht_block_size,
        data_len,
    ) = hdr
    assert tag == TAG_HTWIST_DOT, f"expected TAG_HTWIST_DOT ({TAG_HTWIST_DOT}), got {tag}"
    data_bytes = _read_exact(f, data_len)
    (sc_len,) = struct.unpack("<Q", _read_exact(f, 8))
    scales_f16 = np.frombuffer(_read_exact(f, sc_len * 2), dtype="<f2").reshape(rows, num_groups).copy()
    (has_rht,) = struct.unpack("<B", _read_exact(f, 1))
    rht_signs = None
    if has_rht:
        (s_len,) = struct.unpack("<Q", _read_exact(f, 8))
        rht_signs = np.frombuffer(_read_exact(f, s_len), dtype=np.int8).copy()

    if k_bits in (24, 60):
        return {
            "rows": rows,
            "cols": chunks * 4,
            "chunks": chunks,
            "k_bits": k_bits,
            "group_chunks": group_chunks,
            "group_size": group_chunks * 4,
            "num_groups": num_groups,
            "packed_bytes": packed_bytes,
            "rht_block_size": rht_block_size,
            "rht_signs": rht_signs,
            "data_bytes": data_bytes,
            "q_odd": None,
            "twists": None,
            "group_scales": scales_f16.astype(np.float32),
            "qmax": qmax,
        }

    q_odd, twists = unpack_htwist_dot_np(
        data_bytes, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride
    )
    return {
        "rows": rows,
        "cols": chunks * 4,
        "chunks": chunks,
        "k_bits": k_bits,
        "group_chunks": group_chunks,
        "group_size": group_chunks * 4,
        "num_groups": num_groups,
        "packed_bytes": packed_bytes,
        "rht_block_size": rht_block_size,
        "rht_signs": rht_signs,
        "q_odd": q_odd,
        "twists": twists,
        "group_scales": scales_f16.astype(np.float32),
        "qmax": qmax,
    }


def dequant_fspr_linear_torch(
    entry: dict,
    device: "torch.device",
    out_dtype: "torch.dtype",
    h_mat_cache: dict,
) -> "torch.Tensor":
    """Dequantize one unpacked `TAG_HTWIST_DOT` dict directly on GPU to `[rows, cols]`."""
    import torch
    from twindragon_htwist import _mul_beta_torch, apply_rht_inverse_torch, hadamard_matrix_np

    rows = entry["rows"]
    cols = entry["cols"]
    group_chunks = entry["group_chunks"]

    sc_t = torch.from_numpy(entry["group_scales"]).to(device=device, dtype=torch.float32)  # [R, G]
    if entry["k_bits"] in (24, 60):
        from twindragon_polytope import unpack_polytope_dot_torch
        packed_t = torch.frombuffer(bytearray(entry["data_bytes"]), dtype=torch.uint8).to(device)
        w_int = unpack_polytope_dot_torch(packed_t, rows, entry["chunks"], entry["k_bits"], dtype=torch.float32)
        w_rot = w_int * sc_t.repeat_interleave(entry["group_size"], dim=1)
    else:
        q_t = torch.from_numpy(entry["q_odd"]).to(device=device, dtype=torch.float32)  # [R, C, 4]
        tw_t = torch.from_numpy(entry["twists"]).to(device=device)  # [R, C]
        wq = torch.where(tw_t.unsqueeze(-1) == 1, _mul_beta_torch(q_t), q_t)
        sc_c = sc_t.repeat_interleave(group_chunks, dim=1)  # [R, C]
        w_rot = (wq * sc_c.unsqueeze(-1)).reshape(rows, cols)

    rht_bs = int(entry["rht_block_size"])
    if entry["rht_signs"] is not None and rht_bs > 0:
        if rht_bs not in h_mat_cache:
            h_mat_cache[rht_bs] = torch.from_numpy(hadamard_matrix_np(rht_bs)).to(
                device=device, dtype=torch.float32
            )
        signs_t = torch.from_numpy(entry["rht_signs"]).to(device=device, dtype=torch.float32)
        w_deq = apply_rht_inverse_torch(w_rot, signs_t, rht_bs, h_mat_cache[rht_bs])
    else:
        w_deq = w_rot
    return w_deq.to(out_dtype)


def load_fspr_v3_into_hf_model(
    fspr_path: str | Path,
    model: "torch.nn.Module",
    device: "torch.device",
) -> dict:
    """
    Stream a native `.fspr` v3 (`FSPR0003`) MoE checkpoint into an in-memory HuggingFace
    model (dequantizing each linear layer on GPU in ~20s for a 30B MoE — zero re-quantization!).
    Returns metadata dict (`body_bpw`, `file_size_mb`, `num_layers`, `num_experts`).
    """
    import torch

    h_mat_cache: dict = {}
    body_bits = 0.0
    body_weights = 0

    def _acct(e: dict) -> None:
        nonlocal body_bits, body_weights
        nw = e["rows"] * e["cols"]
        body_weights += nw
        body_bits += nw * (e["k_bits"] + 0.25 + 16.0 / e["group_size"])

    with open(fspr_path, "rb") as f:
        magic = _read_exact(f, 8)
        if magic not in (TDGN_MAGIC_V3, TDGN_MAGIC_V4, FSPR_MAGIC_V3, FSPR_MAGIC_V4):
            raise ValueError(f"Unsupported .tdgn/.fspr magic {magic!r}")
        hdr_fmt = "<IIIIIIIfdBIIIB"
        (
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            tie_emb,
            num_experts,
            top_k,
            moe_inter,
            norm_topk,
        ) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))

        (has_emb,) = struct.unpack("<B", _read_exact(f, 1))
        if has_emb:
            _ = _read_u16_slice(f)  # Keep exact HF BF16 embeddings already loaded

        # Load quantized lm_head
        lm_head_e = read_fspr_htwist_dot_linear(f)
        lm_w = dequant_fspr_linear_torch(lm_head_e, device, model.lm_head.weight.dtype, h_mat_cache)
        model.lm_head.weight.data.copy_(lm_w.cpu())
        del lm_w

        _ = _read_f32_slice(f)  # final_norm (exact match to HF)

        layers = model.model.layers
        assert len(layers) == num_layers, f"layer count mismatch {len(layers)} != {num_layers}"

        for l in range(num_layers):
            layer = layers[l]
            _ = _read_f32_slice(f)  # input_norm
            _ = _read_f32_slice(f)  # post_attn_norm
            for _ in range(2):
                (has_n,) = struct.unpack("<B", _read_exact(f, 1))
                if has_n:
                    _ = _read_f32_slice(f)

            for proj in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
            ):
                e = read_fspr_htwist_dot_linear(f)
                _acct(e)
                w = dequant_fspr_linear_torch(e, device, proj.weight.dtype, h_mat_cache)
                proj.weight.data.copy_(w.cpu())
                del w

            (mlp_tag, n_exp_l, _tk, _ntk) = struct.unpack("<BIIB", _read_exact(f, 10))
            assert mlp_tag == TAG_MLP_MOE and n_exp_l == num_experts
            _ = _read_f32_slice(f)  # router_gate_f32 (exact match to HF)

            exps_mod = layer.mlp.experts
            fused = hasattr(exps_mod, "gate_up_proj") and hasattr(exps_mod, "down_proj")
            for e_idx in range(num_experts):
                eg = read_fspr_htwist_dot_linear(f)
                eu = read_fspr_htwist_dot_linear(f)
                ed = read_fspr_htwist_dot_linear(f)
                _acct(eg); _acct(eu); _acct(ed)

                if fused:
                    dt = exps_mod.gate_up_proj.dtype
                    wg = dequant_fspr_linear_torch(eg, device, dt, h_mat_cache)
                    wu = dequant_fspr_linear_torch(eu, device, dt, h_mat_cache)
                    wd = dequant_fspr_linear_torch(ed, device, exps_mod.down_proj.dtype, h_mat_cache)
                    ri = wg.shape[0]
                    exps_mod.gate_up_proj.data[e_idx, :ri].copy_(wg.cpu())
                    exps_mod.gate_up_proj.data[e_idx, ri:].copy_(wu.cpu())
                    exps_mod.down_proj.data[e_idx].copy_(wd.cpu())
                    del wg, wu, wd
                else:
                    exp = exps_mod[e_idx]
                    for proj, entry in ((exp.gate_proj, eg), (exp.up_proj, eu), (exp.down_proj, ed)):
                        w = dequant_fspr_linear_torch(entry, device, proj.weight.dtype, h_mat_cache)
                        proj.weight.data.copy_(w.cpu())
                        del w

            (has_shared,) = struct.unpack("<B", _read_exact(f, 1))
            if has_shared:
                for _ in range(3):
                    _ = read_fspr_htwist_dot_linear(f)
            (has_sgate,) = struct.unpack("<B", _read_exact(f, 1))
            if has_sgate:
                _ = _read_f32_slice(f)

    return {
        "fspr_path": str(fspr_path),
        "file_size_mb": round(Path(fspr_path).stat().st_size / (1024 * 1024), 1),
        "body_bpw": round(body_bits / max(body_weights, 1), 2),
        "num_layers": num_layers,
        "num_experts": num_experts,
    }


def verify_pack_unpack_roundtrip() -> None:
    """Bit-exact self-test for `pack_htwist_dot_np` <-> `unpack_htwist_dot_np` across K=2,3,4,5."""
    rng = np.random.default_rng(20261223)
    for k_bits in (1, 2, 3, 4, 5):
        max_odd = (1 << k_bits) - 1
        levels = 1 << k_bits
        for rows, chunks in ((16, 64), (33, 192), (64, 512)):
            u = rng.integers(0, levels, size=(rows, chunks, 4), dtype=np.int32)
            q_odd = 2 * u - max_odd
            twists = rng.integers(0, 2, size=(rows, chunks), dtype=np.uint8)
            data_bytes, nb, qs_b, stride = pack_htwist_dot_np(q_odd, twists, k_bits)
            q_rec, tw_rec = unpack_htwist_dot_np(data_bytes, rows, chunks, nb, k_bits, qs_b, stride)
            assert np.array_equal(q_odd, q_rec), f"q_odd roundtrip mismatch K={k_bits}"
            assert np.array_equal(twists, tw_rec), f"twists roundtrip mismatch K={k_bits}"

