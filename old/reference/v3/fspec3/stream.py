"""Serialized .fs3 stream, field-aligned reference layout.

Spec §9 requires symbol boundaries preserved (zero flag, twist bit, unit
index, tail digits, glue digits) so the entropy layer can model each axis;
this layout keeps every symbol a distinct bit field. It is therefore
slightly wider than the §6 enumerative fixed-width figures (e.g. C0 spends
9 bits/chunk against ceil(log2 193) = 8); the entropy layer is out of
scope here, and the §6 figures are asserted separately in the tests.

Header: magic "FS3\\0", u8 major, u8 minor, u8 rate-class id, u8 menu id,
then the MANDATORY attention-treatment record (u8 qk, u8 av, u8 kv,
u8 mf_covers_attn, u8 note_len, note bytes; conformance.py, registry
item X1 — a stream without a declaration cannot be serialized, so it
cannot exist), then u32 n_rows, u32 chunks_per_row. Per row (byte-aligned): i8 e, then chunk
records LSB-first. Non-glue chunk: zero(1) [o(2) t(0|1) u(5) d_k(2)*T].
Glue pair: zero_a(1) zero_b(1); both nonzero: glue(2) then each chunk
o,t,u,d_1..; one nonzero: that chunk in full including d_0.

Ternary tensor-class profile (class ids 10 = T1, 11 = T2; ternary.py):
SAME header (u32 chunks_per_row keeps its meaning — a chunk is four
weights), then a PLANE-MAJOR body: row-header block (per row: i8 e, u8
class id), then plane 1 for all rows, then plane 2 for the T2 rows, each
row's trit run packed five per byte and padded to a byte. Menu byte is 0.
A stream is one family: ternary and Hurwitz classes never share a stream.
"""
import struct

from .codeword import Codeword, ZERO
from .conformance import AttnTreatment, attn_from_codes
from .rateclass import CLASSES, CLASS_IDS
from .encode import RowEncoding

MAGIC = b"FS3\x00"


class _BitWriter:
    def __init__(self):
        self.buf = bytearray()
        self._acc = 0
        self._n = 0

    def put(self, v, bits):
        assert 0 <= v < (1 << bits)
        self._acc |= v << self._n
        self._n += bits
        while self._n >= 8:
            self.buf.append(self._acc & 0xFF)
            self._acc >>= 8
            self._n -= 8

    def align(self):
        if self._n:
            self.buf.append(self._acc & 0xFF)
            self._acc = 0
            self._n = 0


class _BitReader:
    def __init__(self, data, pos=0):
        self.data = data
        self.pos = pos
        self._acc = 0
        self._n = 0

    def get(self, bits):
        while self._n < bits:
            self._acc |= self.data[self.pos] << self._n
            self.pos += 1
            self._n += 8
        v = self._acc & ((1 << bits) - 1)
        self._acc >>= bits
        self._n -= bits
        return v

    def align(self):
        self._acc = 0
        self._n = 0


PACKED = True   # write minor 2; set False only to regenerate legacy fixtures


def _put_chunk(w, rc, o, cw, with_d0):
    """Legacy (minor 0/1) chunk body: o, t, u, tail."""
    w.put(o, 2)
    if rc.twist_free:
        w.put(cw.t, 1)
    else:
        assert cw.t == 0
    w.put(cw.u, 5)
    for k, code in enumerate(cw.tail):
        if k == 0 and not with_d0:
            continue
        w.put(code, 2)


def _put_chunk_packed(w, rc, o, cw, with_d0):
    """Minor 2 chunk: 5-bit (ZERO|unit+1) FIRST; if live: o, t, tail."""
    if cw is ZERO:
        w.put(0, 5)
        return
    w.put(cw.u + 1, 5)
    w.put(o, 2)
    if rc.twist_free:
        w.put(cw.t, 1)
    else:
        assert cw.t == 0
    for k, code in enumerate(cw.tail):
        if k == 0 and not with_d0:
            continue
        w.put(code, 2)


def _get_chunk(r, rc, d0):
    o = r.get(2)
    t = r.get(1) if rc.twist_free else 0
    u = r.get(5)
    tail = []
    for k in range(rc.T):
        if k == 0 and d0 is not None:
            tail.append(d0)
        else:
            tail.append(r.get(2))
    return o, Codeword(t, u, tuple(tail))


def _get_chunk_packed_body(r, rc, u, d0):
    """Minor 2: after the 5-bit field has been read as u (1..24)."""
    o = r.get(2)
    t = r.get(1) if rc.twist_free else 0
    tail = []
    for k in range(rc.T):
        if k == 0 and d0 is not None:
            tail.append(d0)
        else:
            tail.append(r.get(2))
    return o, Codeword(t, u - 1, tuple(tail))


def write_fs3(rows, rc_name, *, attn, menu_id=0):
    """attn is REQUIRED and has no default: pass an AttnTreatment (use
    conformance.ATTN_NONE for artifacts with no attention tensors).

    Rows whose .rc differs from rc_name trigger the minor-1 layout with
    a per-row class byte (R4; spec §5 carries the class per row)."""
    if not isinstance(attn, AttnTreatment):
        raise TypeError("attn must be an AttnTreatment; a .fs3 stream "
                        "cannot exist without an attention declaration")
    mixed = any(r.rc is not None and r.rc != rc_name for r in rows)
    # minor 2 (2026-08-15, audit item 23): PACKED chunk layout — one 5-bit
    # field encodes ZERO (0) or unit+1 (1..24) instead of a 1-bit zero flag
    # plus a 5-bit unit: -1 bit per chunk = -0.25 bpw at every class.
    # Minor 2 always carries the per-row class byte (R4). Readers accept
    # minors 0/1/2 so every existing container keeps serving.
    minor = 2 if PACKED else (1 if mixed else 0)
    n_rows = len(rows)
    n_chunks = len(rows[0].syms) if rows else 0
    note = attn.note.encode()
    assert len(note) < 256
    out = bytearray(MAGIC)
    out += struct.pack("<BBBB", 3, minor, CLASS_IDS[rc_name], menu_id)
    out += struct.pack("<BBBBB", *attn.codes(), len(note)) + note
    out += struct.pack("<II", n_rows, n_chunks)
    if CLASSES[rc_name].ternary:
        return bytes(out) + _ternary_body(rows, rc_name, n_chunks, minor)
    for row in rows:
        assert not CLASSES[row.rc or rc_name].ternary, \
            "a ternary row in a Hurwitz-class stream: one family per stream"
        assert len(row.syms) == n_chunks
        out += struct.pack("<b", row.e)
        row_rc_name = row.rc or rc_name
        rc = CLASSES[row_rc_name]
        if minor >= 1:
            out += struct.pack("<B", CLASS_IDS[row_rc_name])
        w = _BitWriter()
        if PACKED:
            if not rc.glue:
                for o, cw in row.syms:
                    _put_chunk_packed(w, rc, o, cw, with_d0=True)
            else:
                for m in range(0, n_chunks, 2):
                    (oa, ca), (ob, cb) = row.syms[m], row.syms[m + 1]
                    # both 5-bit fields first, then the shared digit if both live
                    w.put(0 if ca is ZERO else ca.u + 1, 5)
                    w.put(0 if cb is ZERO else cb.u + 1, 5)
                    if ca is not ZERO and cb is not ZERO:
                        assert ca.tail[0] == cb.tail[0], "E8 congruence violated"
                        w.put(ca.tail[0], 2)
                        for o_, c_ in ((oa, ca), (ob, cb)):
                            w.put(o_, 2)
                            if rc.twist_free: w.put(c_.t, 1)
                            for k, code in enumerate(c_.tail):
                                if k == 0: continue
                                w.put(code, 2)
                    else:
                        for o_, c_ in ((oa, ca), (ob, cb)):
                            if c_ is ZERO: continue
                            w.put(o_, 2)
                            if rc.twist_free: w.put(c_.t, 1)
                            for code in c_.tail: w.put(code, 2)
        elif not rc.glue:
            for o, cw in row.syms:
                if cw is ZERO:
                    w.put(1, 1)
                else:
                    w.put(0, 1)
                    _put_chunk(w, rc, o, cw, with_d0=True)
        else:
            for m in range(0, n_chunks, 2):
                (oa, ca), (ob, cb) = row.syms[m], row.syms[m + 1]
                w.put(1 if ca is ZERO else 0, 1)
                w.put(1 if cb is ZERO else 0, 1)
                if ca is not ZERO and cb is not ZERO:
                    assert ca.tail[0] == cb.tail[0], "E8 congruence violated"
                    w.put(ca.tail[0], 2)
                    _put_chunk(w, rc, oa, ca, with_d0=False)
                    _put_chunk(w, rc, ob, cb, with_d0=False)
                elif ca is not ZERO:
                    _put_chunk(w, rc, oa, ca, with_d0=True)
                elif cb is not ZERO:
                    _put_chunk(w, rc, ob, cb, with_d0=True)
        w.align()
        out += w.buf
    return bytes(out)


def _ternary_body(rows, rc_name, n_chunks, minor):
    """Plane-major body (ternary.py docstring, 'STREAM BODY')."""
    from .ternary import TritChunk, plane_bytes
    assert minor >= 1, "ternary streams carry the per-row class byte"
    out = bytearray()
    depths = []
    for row in rows:
        assert len(row.syms) == n_chunks
        rc = CLASSES[row.rc or rc_name]
        assert rc.ternary, "a Hurwitz row in a ternary stream: one family"
        for o, ch in row.syms:
            assert o == 0 and isinstance(ch, TritChunk) and ch.depth == rc.depth
        out += struct.pack("<bB", row.e, CLASS_IDS[rc.name])
        depths.append(rc.depth)
    for plane in range(1, max(depths, default=0) + 1):
        out += plane_bytes(rows, depths, plane)
    return bytes(out)


def _read_ternary_body(data, pos, n_rows, n_chunks, rc_name):
    from .ternary import rows_from_planes
    es, names, depths = [], [], []
    for _ in range(n_rows):
        e, rcid = struct.unpack_from("<bB", data, pos)
        pos += 2
        rc = CLASSES[list(CLASSES)[rcid]]
        assert rc.ternary, "Hurwitz class byte inside a ternary stream"
        es.append(e); names.append(rc.name); depths.append(rc.depth)
    chunks, pos = rows_from_planes(data, pos, n_rows, n_chunks, depths)
    return [RowEncoding(e=e, syms=c, rc=n if n != rc_name else None)
            for e, c, n in zip(es, chunks, names)]


def read_fs3(data):
    assert data[:4] == MAGIC, "not an FS3 stream"
    major, minor, cid, menu_id = struct.unpack_from("<BBBB", data, 4)
    assert major == 3, f"codec major {major} not readable by fspec3"
    assert minor <= 2, f"stream minor {minor} not readable (this reader: 0,1,2)"
    qk, av, kv, mf, note_len = struct.unpack_from("<BBBBB", data, 8)
    note = data[13:13 + note_len].decode()
    attn = attn_from_codes(qk, av, kv, mf, note)   # re-validates claims
    pos = 13 + note_len
    n_rows, n_chunks = struct.unpack_from("<II", data, pos)
    pos += struct.calcsize("<II")
    rc_name = list(CLASSES)[cid]
    if CLASSES[rc_name].ternary:
        assert minor >= 1 and menu_id == 0
        rows = _read_ternary_body(data, pos, n_rows, n_chunks, rc_name)
        return rows, rc_name, menu_id, attn
    rows = []
    for _ in range(n_rows):
        (e,) = struct.unpack_from("<b", data, pos)
        pos += 1
        if minor >= 1:
            (rcid,) = struct.unpack_from("<B", data, pos)
            pos += 1
            row_rc_name = list(CLASSES)[rcid]
        else:
            row_rc_name = rc_name
        rc = CLASSES[row_rc_name]
        assert not rc.ternary, "ternary class byte inside a Hurwitz stream"
        r = _BitReader(data, pos)
        syms = []
        if minor >= 2:
            # packed layout (minor 2): 5-bit (ZERO|unit+1) leads each chunk
            if not rc.glue:
                for _ in range(n_chunks):
                    u = r.get(5)
                    if u == 0:
                        syms.append((0, ZERO))
                    else:
                        syms.append(_get_chunk_packed_body(r, rc, u, d0=None))
            else:
                for _ in range(0, n_chunks, 2):
                    ua, ub = r.get(5), r.get(5)
                    if ua and ub:
                        g = r.get(2)
                        syms.append(_get_chunk_packed_body(r, rc, ua, d0=g))
                        syms.append(_get_chunk_packed_body(r, rc, ub, d0=g))
                    elif ua:
                        syms.append(_get_chunk_packed_body(r, rc, ua, d0=None))
                        syms.append((0, ZERO))
                    elif ub:
                        syms.append((0, ZERO))
                        syms.append(_get_chunk_packed_body(r, rc, ub, d0=None))
                    else:
                        syms += [(0, ZERO), (0, ZERO)]
        elif not rc.glue:
            for _ in range(n_chunks):
                if r.get(1):
                    syms.append((0, ZERO))
                else:
                    syms.append(_get_chunk(r, rc, d0=None))
        else:
            for _ in range(0, n_chunks, 2):
                za, zb = r.get(1), r.get(1)
                if not za and not zb:
                    g = r.get(2)
                    syms.append(_get_chunk(r, rc, d0=g))
                    syms.append(_get_chunk(r, rc, d0=g))
                elif not za:
                    syms.append(_get_chunk(r, rc, d0=None))
                    syms.append((0, ZERO))
                elif not zb:
                    syms.append((0, ZERO))
                    syms.append(_get_chunk(r, rc, d0=None))
                else:
                    syms += [(0, ZERO), (0, ZERO)]
        pos = r.pos
        rows.append(RowEncoding(
            e=e, syms=syms,
            rc=row_rc_name if row_rc_name != rc_name else None))
    return rows, rc_name, menu_id, attn
