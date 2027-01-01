"""Ternary tensor-class profile — reference implementation.

Design note (the spec of THIS piece of software):
docs/feldspar-ternary-profile-design-v0_1.md. Proposal of record:
"Feldspar Ternary Profile, design proposal v0.1" (2026-08-19, David),
implemented against codec spec v4.4.

WHAT A WEIGHT IS.  A depth-d signed-digit string over base 2 with a
per-row power-of-two scale:

    w = 2^e * sum_{k=1..d} t_k 2^(1-k),   t_k in {-1, 0, +1}.

Plane 1 is the sign/base plane (pitch 2^e), plane k >= 2 a half-pitch
refinement plane. Depth d = 1 is plain ternary; d = 2 appends one
refinement plane. The digit alphabet is exactly the CSD trit alphabet the
spec already pins for the exact gate (v4.4 sec 14): a depth-d weight is a
d-trit CSD scalar and nothing more.

CANONICAL FORM.  Serialized strings are in non-adjacent form (NAF): no
two adjacent planes both nonzero. NAF is the unique canonical
representative of a value at a given depth; at d = 1 the condition is
vacuous. Engine-internal state MAY carry redundant signed digits (the
sigma-delta accumulator wants that); canonicalization happens at
serialization (`to_naf`), and a string whose value does not fit the depth
in NAF is REFUSED there rather than rounded (proposal risk 3: the carry is
LSB-first and bounded — the round-trip identity gate G-T1 checks it).
CONSEQUENCE, stated once so no reader is surprised: at d = 2 the NAF value
set is {0, +-1/2, +-1} — five values, not nine; strings (1,1) = 3/2 and
(1,-1) = 1/2 = (0,1) are excluded. Payload stays 1.6 bits/weight/plane
because planes are stored, not values (see rate figures below).

CHUNKS.  The rest of fspec3 (encoders, RD allocator, QAT/drift, stream
row bookkeeping, container manifest, the C GEMV layer) is organized per
CHUNK of four weights. The ternary profile keeps that unit: a ternary
chunk symbol is four depth-d NAF trit strings (`TritChunk`), and the
per-chunk codebook is the 4-fold product of the per-weight value set
(3^4 = 81 codewords at d = 1, 5^4 = 625 at d = 2). Every chunk-generic
consumer (exact argmin projector, GPTQ column feedback, per-row rate-class
allocation, drift moves, class census) therefore reaches the ternary
classes with no structural change — that is the proposal's "existing
seam" claim, made true here by construction. There is no octave field:
o == 0 always; there is no ZERO symbol distinct from the all-zero chunk;
support menus (spec sec 7) do not apply and the menu byte is 0.

RATE CLASSES.  `T1` (d = 1) and `T2` (d = 2) are appended to the rate
class table with serialization ids 10 and 11 (v4.1 precedent: ids are
appended, existing streams' class bytes never change). Per-row depth is
the per-row rate class byte the stream already carries (R4), so the
existing per-row rate-distortion allocator is the rate-matching mechanism
(proposal sec 2.2). A stream is ONE family: mixing Hurwitz and ternary
classes across rows of one stream is invalid.

STREAM BODY (plane-major, spec-of-this-software; header shared with every
.fs3 stream — see stream.py):
    row headers: for each row r: i8 e[r], u8 class[r] (T1 or T2)
    plane 1:     for each row r in row order: 4*n_chunks trits packed 5
                 per byte, the row's run padded to a byte boundary
    plane 2:     the same, for the rows whose class is T2 only, in row order
Trit packing: five trits t_0..t_4 (weight order) in one byte as
    byte = sum_i (t_i + 1) 3^i,  0 <= byte <= 242   (3^5 = 243 <= 256)
bytes 243..255 are invalid; a decoded string that is not NAF is invalid.
Per-row byte padding costs at most 4 trits per row per plane (0.4% at
row width 2048) and buys row addressability inside a plane, which the
threaded row-split GEMV contract needs; rate accounting is bytes on disk,
so it is measured, not hidden.

TRUNCATION LADDER.  Planes are append-only: `value_f(drop=m)` evaluates
the string with its m finest planes dropped — the same prefix semantics
as tail-digit truncation of Hurwitz codewords (encode.py, spec sec 6):
never a re-encode.

INTEGER DATAPATH CONVENTION.  Like `fcs_chunk_dot2`, the C side
accumulates the DOUBLED product so d = 2 stays integer:
    acc2[r] = sum_c x_c * (2 t_1 + t_2)      (t_2 = 0 on depth-1 rows)
and the caller applies (>> 1, << e_r) — so `rscale = ldexp(0.5, e)` in
the LM loaders is unchanged. Depth is capped at 2 in the C datapath
(FS3_TRIT_MAX_DEPTH); this module is written for general d.

RATE FIGURES (per weight): payload 1.6 d bits serialized (five trits per
byte), log2 |NAF value set at depth d| enumerative (1.585 at d = 1, 2.322
at d = 2); plus the two header bytes per row (0.004 bpw at width 2048).
The lossless layer (zero-run coding over trit planes) is admitted post hoc
by the spec's role split and is NOT part of this module.
"""
import math
from dataclasses import dataclass
from itertools import product

import numpy as np

# ------------------------------------------------------------------ digits

TRITS = (-1, 0, 1)
TRITS_PER_BYTE = 5
_POW3 = tuple(3 ** i for i in range(TRITS_PER_BYTE))
MAX_TRIT_BYTE = 3 ** TRITS_PER_BYTE - 1        # 242


def value_of(trits, drop=0):
    """Float value of an MSB-first depth-d trit string with its `drop`
    finest planes removed: sum_{k=1..d-drop} t_k 2^(1-k). Dyadic, exact."""
    d = len(trits)
    return math.fsum(t * (2.0 ** (1 - k))
                     for k, t in enumerate(trits[:max(0, d - drop)], start=1))


def value2_of(trits):
    """The doubled value 2*value as an int (the C accumulator convention);
    exact only for depth <= 2, which is what the C datapath pins."""
    assert len(trits) <= 2, "doubled convention is integer only for d <= 2"
    t1 = trits[0] if len(trits) >= 1 else 0
    t2 = trits[1] if len(trits) >= 2 else 0
    return 2 * t1 + t2


def is_naf(trits):
    """No two adjacent planes both nonzero."""
    return all(not (a and b) for a, b in zip(trits, trits[1:]))


def to_naf(trits):
    """Canonicalize a (possibly redundant) depth-d signed-digit string to
    the NAF string of the SAME depth and value; raise ValueError if the
    value is not representable at that depth (the bounded LSB-first carry
    of proposal risk 3 has run off the top). Depth-1 strings are their
    own canonical form."""
    d = len(trits)
    n = 0                                     # value in units of 2^(1-d)
    for t in trits:
        n = 2 * n + t
    out = []                                  # LSB first
    m = n
    while m != 0:
        if m & 1:
            z = 2 - (m & 3)                   # +1 or -1
            m -= z
        else:
            z = 0
        out.append(z)
        m >>= 1
    if len(out) > d:
        raise ValueError(f"value {n}/2^{d-1} needs {len(out)} NAF planes, "
                         f"depth is {d}: not representable")
    out += [0] * (d - len(out))
    naf = tuple(reversed(out))
    assert is_naf(naf)
    return naf


def naf_strings(depth):
    """All NAF trit strings of a depth, MSB-first, sorted by value."""
    out = [s for s in product(TRITS, repeat=depth) if is_naf(s)]
    out.sort(key=value_of)
    return out


def naf_value_count(depth):
    return len(naf_strings(depth))            # 3, 5, 11, 21, ...


# ------------------------------------------------------------------ chunk

@dataclass(frozen=True)
class TritChunk:
    """Four depth-d NAF trit strings — the ternary per-chunk symbol.

    Duck-compatible with `Codeword` where generic consumers look: `t`
    (twist) is 0, `tail` is () — so the centroid correction and glue
    bookkeeping treat it as untwisted and tail-less — and `value_f(drop)`
    is its own plane ladder. It is never `ZERO`: an all-zero chunk is a
    TritChunk of zeros, and there is no octave field (o == 0)."""
    trits: tuple                 # 4 tuples, each depth-d, MSB-first
    t = 0
    tail = ()

    def __post_init__(self):
        assert len(self.trits) == 4
        d = len(self.trits[0])
        for s in self.trits:
            assert len(s) == d and all(x in TRITS for x in s), s
            assert is_naf(s), f"not NAF: {s}"

    @property
    def depth(self):
        return len(self.trits[0])

    def value_f(self, drop=0):
        return tuple(value_of(s, drop) for s in self.trits)

    def value2(self):
        """Doubled integer 4-vector (C convention, depth <= 2)."""
        return tuple(value2_of(s) for s in self.trits)


def enumerate_ternary_codebook(depth):
    """(vals (m^4, 4) float64, syms [(0, TritChunk)]) — the 4-fold product
    of the depth-d NAF value set; same shape contract as
    encode.enumerate_codebook so every chunk-generic consumer works."""
    strs = naf_strings(depth)
    syms = [(0, TritChunk(tuple(c))) for c in product(strs, repeat=4)]
    vals = np.array([s.value_f() for _, s in syms], dtype=np.float64)
    return vals, syms


# ------------------------------------------------------------------ packing

def pack_trits(trits):
    """Sequence of trits -> bytes, five per byte, low-order first."""
    trits = list(trits)
    pad = (-len(trits)) % TRITS_PER_BYTE
    trits += [0] * pad
    out = bytearray()
    for i in range(0, len(trits), TRITS_PER_BYTE):
        b = 0
        for j in range(TRITS_PER_BYTE):
            t = trits[i + j]
            assert t in TRITS
            b += (t + 1) * _POW3[j]
        out.append(b)
    return bytes(out)


def unpack_trits(data, n):
    """First n trits of packed bytes; rejects bytes >= 243."""
    out = []
    need = (n + TRITS_PER_BYTE - 1) // TRITS_PER_BYTE
    assert len(data) >= need, "short trit run"
    for i in range(need):
        b = data[i]
        if b > MAX_TRIT_BYTE:
            raise ValueError(f"invalid trit byte {b} (> {MAX_TRIT_BYTE})")
        for _ in range(TRITS_PER_BYTE):
            out.append(b % 3 - 1)
            b //= 3
    return out[:n]


def packed_row_bytes(n_weights):
    return (n_weights + TRITS_PER_BYTE - 1) // TRITS_PER_BYTE


# ------------------------------------------------------------------ rate

def payload_bits_per_weight(depth):
    """Serialized: 8/5 bits per trit per plane (five trits per byte)."""
    return 8.0 / TRITS_PER_BYTE * depth


def enumerative_bits_per_weight(depth):
    """log2 of the NAF value set size at that depth."""
    return math.log2(naf_value_count(depth))


def effective_bpw(depth, n_cols, n_rows=1):
    """Bytes-on-disk figure for a uniform-depth tensor body: per-row
    padded planes plus the two row-header bytes; excludes the stream
    header (constant per tensor). This is the proposal's rate-accounting
    rule (payload + scales + depth-class side information)."""
    body = n_rows * (2 + depth * packed_row_bytes(n_cols))
    return 8.0 * body / (n_rows * n_cols)


# ------------------------------------------------------------------ body

def plane_bytes(rows, depth_by_row, plane):
    """Packed bytes of one plane (1-based) over the rows whose depth >= plane,
    in row order, each row padded to a byte."""
    out = bytearray()
    for row, d in zip(rows, depth_by_row):
        if d < plane:
            continue
        trits = [s[plane - 1] for (_, ch) in row.syms for s in ch.trits]
        out += pack_trits(trits)
    return bytes(out)


def rows_from_planes(data, pos, n_rows, n_chunks, depth_by_row):
    """Inverse of plane_bytes over the whole body: returns
    (list of per-row list-of-TritChunk, new pos)."""
    n_w = 4 * n_chunks
    rb = packed_row_bytes(n_w)
    dmax = max(depth_by_row) if depth_by_row else 0
    per_row = [[[0] * d for _ in range(n_w)] for d in depth_by_row]
    for plane in range(1, dmax + 1):
        for r, d in enumerate(depth_by_row):
            if d < plane:
                continue
            trits = unpack_trits(data[pos:pos + rb], n_w)
            pos += rb
            for i, t in enumerate(trits):
                per_row[r][i][plane - 1] = t
    out = []
    for r, d in enumerate(depth_by_row):
        strs = [tuple(s) for s in per_row[r]]
        for s in strs:
            if not is_naf(s):
                raise ValueError(f"row {r}: non-NAF trit string {s} in stream")
        chunks = [(0, TritChunk(tuple(strs[4 * c:4 * c + 4])))
                  for c in range(n_chunks)]
        out.append(chunks)
    return out, pos
