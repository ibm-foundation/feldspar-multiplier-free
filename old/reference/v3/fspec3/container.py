"""`fsc` multi-tensor container — container format 2 (2026-08-17).

The container is an ENCODER-SIDE / packaging convention (spec §12: not a
codec-major event). The coded streams inside keep the `.fs3` extension and
the `FS3\\0` magic — changing those would be a read-incompatible codec
change; the container name carries no spec major ("fsc" = feldspar codec
container; the codec spec carries the version). Its layout is written here and in
spec/registry.md ("Container format"); this module is the source of
record for the bytes.

Layout: a directory with
  manifest.tsv          — header, provenance hash, attention declaration,
                          index (TSV so the C loader stays trivial)
  streams/<name>.fs3    — one .fs3 stream per CODED tensor (each stream
                          also carries the X1 attention record itself)
  dyad/<name>.dyad      — one exact DYADIC tensor: N little-endian int32
                          mantissas followed by N int8 exponents, row-major;
                          element i = m[i] * 2^e[i]. Canonical: m odd, or
                          (m, e) = (0, 0). An f32 IS a dyadic, so every
                          norm gain / sink / router weight / bias that a
                          model carries as f32 is stored LOSSLESSLY here,
                          and reading it back into f32 is exact (proved by
                          f32_to_dyad's round-trip assert). NOT a model
                          change; the fp core reads the same numbers.
  i32/<name>.i32        — one little-endian int32 array (bookkeeping such
                          as column permutations — never a model number)
  provenance.tsv        — producer / repo commit / spec pin / model /
                          fixture / effective knobs / run identity /
                          parent (see fspec3.provenance). Non-normative
                          for decoding; a container without it reads as
                          UNATTRIBUTED and every producer MUST write it.

manifest.tsv lines (tab-separated):
  fsc   2
  prov  <sha256 of provenance.tsv>              (audit item 33, 2026-08-17)
  attn  <qk> <av> <kv> <mf> <note>
  coded <name> <relfile> <rows> <cols> <class> <menu>
  dyad  <name> <relfile> <dim0> <dim1>          (dim1==0 -> 1-D)
  i32   <name> <relfile> <dim0> <dim1>          (dim1==0 -> 1-D)

Readers see ONLY these kinds: coded, dyad, i32, attn, prov. There is NO
floating-point kind in format 2 — every number in the artifact is a
codeword or an exact dyadic (David, 2026-08-17: no fp in artifacts).
Embedding tables (embed_tokens, lm_head, wte, wpe) are ordinary CODED
tensors; a lookup is a row decode.

Legacy: format 1 (`fs3c 1`, header line "fs3c\\t1", 2026-08-09..08-17)
carried `fp32 <name> <relfile> <dim0> <dim1>` sidecars under fp/<name>.f32
and stored permutations as f32. Format-1 containers are READ-ONLY here:
read_container accepts them (reported as legacy via Container.legacy) so
committed artifacts still load; write_container never emits format 1 and
tools/ptq/verify_container.py REFUSES fp32 lines in a format-2 container.

The attention declaration is mandatory here exactly as in write_fs3 — a
container cannot exist without one.
"""
import os
import re

import numpy as np

from .conformance import AttnTreatment, ATTN_PATHS, attn_from_codes
from .stream import write_fs3, read_fs3

CONTAINER_TAG = "fsc"
CONTAINER_VERSION = 2
LEGACY_TAG = "fs3c"          # format 1, read-only
LEGACY_VERSION = 1
KINDS = ("coded", "dyad", "i32", "attn", "prov")
# spec v4.10 s7 declared field variants: containers carrying them write
# header version 3; version-2 readers refuse the header outright, and a
# variant kind inside a version-2 manifest is refused by the kinds gate
# (never a silent incumbent-subset decode).
VARIANT_VERSION = 3
VARIANT_KINDS = KINDS + ("magtree", "angular")
LEGACY_KINDS = KINDS + ("fp32",)


def _safe(name):
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


# ------------------------------------------------------------ dyadics
class Dyad(tuple):
    """(mantissa int32 array, exponent int8 array), same shape; value m*2^e."""
    __slots__ = ()

    def __new__(cls, m, e):
        m = np.ascontiguousarray(m, dtype=np.int32)
        e = np.ascontiguousarray(e, dtype=np.int8)
        assert m.shape == e.shape, "dyad mantissa/exponent shapes differ"
        return super().__new__(cls, (m, e))

    @property
    def m(self):
        return self[0]

    @property
    def e(self):
        return self[1]

    @property
    def shape(self):
        return self[0].shape


def f32_to_dyad(arr):
    """The exact dyadic each float32 already is: canonical (odd m, e) or
    (0, 0). LOSSLESS — asserted by round trip. Rejects non-finite input.

    An f32 NORMAL has a 24-bit significand and, as an integer times a
    power of two, exponent range [-126-23, 104]; every normal f32 (and
    zero) fits int32 mantissa / int8 exponent exactly. f32 DENORMALS
    (|x| < 2^-126, exponent down to -149) do NOT fit an int8 exponent and
    are REFUSED here (ValueError) rather than flushed — refusing is
    lossless, flushing is a snap. No produced model tensor has carried one
    so far; if one ever does, the (int32, int8) design needs revisiting
    (int16 exponent), not a silent zero."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("f32_to_dyad: non-finite value has no dyadic")
    tiny = (a != 0) & (np.abs(a) < np.float32(2.0 ** -126))
    if np.any(tiny):
        raise ValueError(f"f32_to_dyad: {int(tiny.sum())} denormal f32 value(s) "
                         "(|x| < 2^-126) do not fit an int8 exponent; refusing "
                         "rather than flushing (that would be a snap)")
    bits = a.view(np.uint32)
    sign = (bits >> 31).astype(np.int64)
    expo = ((bits >> 23) & 0xFF).astype(np.int64)
    frac = (bits & 0x7FFFFF).astype(np.int64)
    normal = expo != 0
    m = np.where(normal, frac | (1 << 23), frac)             # integer significand
    e = np.where(normal, expo - 127 - 23, 1 - 127 - 23)      # denormal: 2^-149
    zero = m == 0
    # canonicalize: strip trailing zero bits so m is odd (or 0)
    m_work = m.copy()
    e_work = e.copy()
    live = ~zero
    while True:
        tz = live & (m_work % 2 == 0)
        if not np.any(tz):
            break
        m_work = np.where(tz, m_work >> 1, m_work)
        e_work = np.where(tz, e_work + 1, e_work)
    m_work = np.where(zero, 0, np.where(sign == 1, -m_work, m_work))
    e_work = np.where(zero, 0, e_work)
    assert e_work.min() >= -128 and e_work.max() <= 127
    assert np.abs(m_work).max(initial=0) < (1 << 31)
    d = Dyad(m_work.astype(np.int32), e_work.astype(np.int8))
    back = dyad_to_f32(d)
    assert np.array_equal(back.view(np.uint32), a.view(np.uint32)) or \
        np.array_equal(back, a), "f32_to_dyad round trip failed"
    return d


def dyad_to_f32(d):
    """m * 2^e as float32. EXACT whenever the value is f32-representable
    (every dyad written from an f32 is); a dyad with |m| >= 2^24 rounds
    (round-to-nearest-even) — flagged by dyad_is_f32_exact."""
    m, e = d
    v = np.ldexp(m.astype(np.float64), e.astype(np.int64))
    return v.astype(np.float32)


def dyad_is_f32_exact(d):
    m, e = d
    back = dyad_to_f32(d)
    return bool(np.array_equal(np.ldexp(back.astype(np.float64), 0),
                               np.ldexp(m.astype(np.float64), e.astype(np.int64))))


def dyad_to_exact(d):
    """Python ints: list of (m, e) — for exact (big-int) consumers.
    Flattened row-major; caller reshapes by the manifest dims."""
    m, e = d
    return [(int(a), int(b)) for a, b in zip(m.reshape(-1), e.reshape(-1))]


def _write_dyad(path, d):
    m, e = d
    with open(path, "wb") as f:
        f.write(m.astype("<i4").tobytes(order="C"))
        f.write(e.astype("i1").tobytes(order="C"))


def _read_dyad(path, n):
    with open(path, "rb") as f:
        raw = f.read()
    assert len(raw) == 5 * n, f"dyad file {path}: {len(raw)} bytes, want {5*n}"
    m = np.frombuffer(raw, dtype="<i4", count=n)
    e = np.frombuffer(raw, dtype="i1", count=n, offset=4 * n)
    return Dyad(m.astype(np.int32), e.astype(np.int8))


# --------------------------------------------------------------- writer
def _classify(name, val):
    """Kind of a side tensor from what the producer handed us.
    Dyad -> 'dyad'; integer arrays -> 'i32'; float arrays -> converted
    EXACTLY to dyad (no f32 is written; the conversion asserts round-trip).
    A '*.perm' given as floats is refused: permutations are integers."""
    if isinstance(val, Dyad):
        return "dyad", val
    arr = np.asarray(val)
    if arr.dtype.kind in "iu":
        assert arr.min(initial=0) >= -(1 << 31) and arr.max(initial=0) < (1 << 31)
        return "i32", np.ascontiguousarray(arr, dtype=np.int32)
    if arr.dtype.kind == "f":
        if name.endswith(".perm"):
            raise TypeError(f"{name}: permutations are integers, pass an int "
                            "array (format 2 stores no fp32)")
        return "dyad", f32_to_dyad(arr.astype(np.float32))
    raise TypeError(f"{name}: unsupported side-tensor dtype {arr.dtype}")


def write_container(path, coded, side=None, *, attn, provenance=None,
                    fp=None, magtree=None, angular=None):
    """coded: {name: (rows, rc_name, menu_id)};
    side: {name: ndarray | Dyad} — integer arrays become kind `i32`,
      Dyads (or float arrays, converted exactly) become kind `dyad`;
      no float is ever written. `fp=` is the format-1 name of this
      argument, accepted so old call sites still work — the values are
      still written as dyad/i32, never fp32.
    provenance: dict from fspec3.provenance.collect (REQUIRED for every
    producer; None is tolerated only for tests/goldens and marks the
    container UNATTRIBUTED)."""
    if not isinstance(attn, AttnTreatment):
        raise TypeError("attn must be an AttnTreatment")
    magtree = magtree or {}
    angular = angular or {}
    out_version = VARIANT_VERSION if (magtree or angular) else CONTAINER_VERSION
    if side is None:
        side = fp or {}
    elif fp:
        raise TypeError("pass side= or fp=, not both")
    os.makedirs(os.path.join(path, "streams"), exist_ok=True)
    lines = [f"{CONTAINER_TAG}\t{out_version}"]
    if provenance is not None:
        from . import provenance as _prov
        provenance = dict(provenance)
        provenance.setdefault("container_format",
                              f"{CONTAINER_TAG} {CONTAINER_VERSION}")
        provenance.setdefault("container_kinds", "coded dyad i32 (no fp32)")
        lines.append(f"prov\t{_prov.write(path, provenance)}")
    qk, av, kv, mf = attn.codes()
    lines.append(f"attn\t{qk}\t{av}\t{kv}\t{mf}\t{attn.note}")
    for name, entry in coded.items():
        rel = f"streams/{_safe(name)}.fs3"
        if len(entry) == 6 and entry[0] == "blob":
            # pre-encoded by write_fs3 elsewhere (a rank-parallel serializer,
            # 2026-09-15): the stream bytes are the SAME bytes this loop would
            # produce; only the manifest line is written here.
            _, blob, rc_name, menu_id, nrows, cols = entry
        else:
            rows, rc_name, menu_id = entry
            blob = write_fs3(rows, rc_name, attn=attn, menu_id=menu_id)
            nrows, cols = len(rows), 4 * len(rows[0].syms)
        with open(os.path.join(path, rel), "wb") as f:
            f.write(blob)
        lines.append(f"coded\t{name}\t{rel}\t{nrows}\t{cols}\t"
                     f"{rc_name}\t{menu_id}")
    if magtree or angular:
        os.makedirs(os.path.join(path, "variant"), exist_ok=True)
    for name, levels in magtree.items():
        from .stream import _BitWriter
        from .magtree import _mant_exp, MANTISSAS
        w = _BitWriter()
        w.put(len(levels), 8)
        nrows0 = levels[0][0].shape[0]
        for idx, P in levels:
            k = P.shape[1]
            nb = max(1, int(np.ceil(np.log2(max(len(P), 2)))))
            w.put(k, 4); w.put(len(P), 16); w.put(int(idx.size), 32); w.put(nb, 8)
            for pat in P:
                for x in pat:
                    o, ex = _mant_exp(float(x))
                    assert o is not None, "non-tiny-float node pattern"
                    w.put(MANTISSAS.index(o), 2)
                    w.put(ex + 2, 3)
            for v in np.asarray(idx).ravel():
                w.put(int(v), nb)
        w.align()
        rel = f"variant/{_safe(name)}.magtree"
        with open(os.path.join(path, rel), "wb") as fh:
            fh.write(bytes(w.buf))
        lines.append(f"magtree\t{name}\t{rel}\t{len(levels)}\t{nrows0}")
    for name, (iarr, jarr) in angular.items():
        from .stream import _BitWriter
        from .angular import ANGLES_DEG
        w = _BitWriter()
        w.put(len(iarr), 32)
        for iv, jv in zip(np.asarray(iarr).ravel(), np.asarray(jarr).ravel()):
            w.put(int(iv), 7); w.put(int(jv), 6)
        w.align()
        rel = f"variant/{_safe(name)}.angular"
        with open(os.path.join(path, rel), "wb") as fh:
            fh.write(bytes(w.buf))
        lines.append(f"angular\t{name}\t{rel}\t{len(iarr)}\t"
                     f"{ANGLES_DEG[0]}\t{ANGLES_DEG[1]}")
    for name, val in side.items():
        kind, arr = _classify(name, val)
        shape = arr.shape
        assert len(shape) in (1, 2), f"{name}: side tensors are 1-D or 2-D"
        d0 = shape[0]
        d1 = shape[1] if len(shape) == 2 else 0
        os.makedirs(os.path.join(path, kind), exist_ok=True)
        rel = f"{kind}/{_safe(name)}.{kind}"
        if kind == "dyad":
            _write_dyad(os.path.join(path, rel), arr)
        else:
            arr.astype("<i4").tofile(os.path.join(path, rel))
        lines.append(f"{kind}\t{name}\t{rel}\t{d0}\t{d1}")
    with open(os.path.join(path, "manifest.tsv"), "w") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------- reader
class Container:
    """Everything in a container, by kind.
      tag, version   header ('fsc', 2) or legacy ('fs3c', 1)
      legacy         True for a format-1 container (read-only support)
      coded          {name: (rows, rc_name, menu_id)}
      dyad           {name: Dyad}    (shaped by the manifest dims)
      i32            {name: int32 ndarray}
      fp32           {name: float32 ndarray}   LEGACY ONLY (format 1)
      attn           AttnTreatment
      kinds          the manifest kinds seen, in order (census)
    side()           {name: ndarray}: dyad -> float32 (exact when the value
                     is f32-representable), i32 -> int32, legacy fp32 as is
    """

    def __init__(self):
        self.tag = self.version = None
        self.magtree = {}
        self.angular = {}
        self.legacy = False
        self.coded, self.dyad, self.i32, self.fp32 = {}, {}, {}, {}
        self.attn = None
        self.kinds = []

    def side(self):
        out = {}
        for k, v in self.dyad.items():
            out[k] = dyad_to_f32(v)
        for k, v in self.i32.items():
            out[k] = v
        for k, v in self.fp32.items():
            out[k] = v
        return out

    def census(self):
        from collections import Counter
        return dict(Counter(self.kinds))


def read_header(path):
    """(tag, version, legacy) of a container without reading tensors."""
    with open(os.path.join(path, "manifest.tsv")) as f:
        first = f.readline().rstrip("\n").split("\t")
    tag = first[0]
    ver = int(first[1]) if len(first) > 1 and first[1].strip() else 0
    if tag == CONTAINER_TAG and ver in (CONTAINER_VERSION, VARIANT_VERSION):
        return tag, ver, False
    if tag == LEGACY_TAG and ver == LEGACY_VERSION:
        return tag, ver, True
    raise ValueError(f"not an {CONTAINER_TAG} {CONTAINER_VERSION} container "
                     f"(header {first!r}; legacy {LEGACY_TAG} {LEGACY_VERSION} "
                     f"is the only other accepted header)")


def _read_magtree_line(c, path, parts):
    """Parse one manifest `magtree` line into c.magtree[name] — shared by
    the full reader and read_side (variant side-info is small; the cheap
    reader must see it or scorers silently decode directions without
    magnitudes — caught by the round-trip smoke, 2026-09-06)."""
    from .stream import _BitReader
    from .magtree import MANTISSAS
    name, rel, nlev, nrows = parts[1], parts[2], int(parts[3]), int(parts[4])
    with open(os.path.join(path, rel), "rb") as fh:
        br = _BitReader(fh.read())
    L = br.get(8)
    assert L == nlev
    levels = []
    for _ in range(L):
        k = br.get(4); npat = br.get(16); nidx = br.get(32); nb = br.get(8)
        P = np.empty((npat, k))
        for pi in range(npat):
            for ci in range(k):
                o = MANTISSAS[br.get(2)]
                ex = br.get(3) - 2
                P[pi, ci] = o * 2.0 ** ex
        idx = np.array([br.get(nb) for _ in range(nidx)],
                       dtype=np.int64).reshape(nrows, -1)
        levels.append((idx, P))
    c.magtree[name] = levels


def read_container_ex(path, *, allow_legacy=True):
    """Full read. Legacy (format 1, fp32 sidecars) is accepted read-only
    when allow_legacy, and reported through Container.legacy."""
    c = Container()
    c.tag, c.version, c.legacy = read_header(path)
    if c.legacy and not allow_legacy:
        raise ValueError(f"legacy {LEGACY_TAG} {LEGACY_VERSION} container "
                         f"refused (read-only support is off)")
    with open(os.path.join(path, "manifest.tsv")) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split("\t")
        kind = parts[0]
        allowed = LEGACY_KINDS if c.legacy else (
            VARIANT_KINDS if c.version >= VARIANT_VERSION else KINDS)
        if kind not in allowed:
            raise ValueError(f"manifest kind {kind!r} not allowed in a "
                             f"{c.tag} {c.version} container (allowed: "
                             f"{' '.join(allowed)})")
        c.kinds.append(kind)
        if kind == "attn":
            c.attn = attn_from_codes(int(parts[1]), int(parts[2]),
                                     int(parts[3]), int(parts[4]),
                                     parts[5] if len(parts) > 5 else "")
        elif kind == "coded":
            name, rel, r, cc, rc_name, menu = parts[1:7]
            with open(os.path.join(path, rel), "rb") as sf:
                rows, rc2, menu2, sattn = read_fs3(sf.read())
            assert rc2 == rc_name and menu2 == int(menu)
            assert len(rows) == int(r) and 4 * len(rows[0].syms) == int(cc)
            c.coded[name] = (rows, rc_name, int(menu))
        elif kind == "magtree":
            _read_magtree_line(c, path, parts)
        elif kind == "angular":
            from .stream import _BitReader
            name, rel, n = parts[1], parts[2], int(parts[3])
            angles = (float(parts[4]), float(parts[5]))
            with open(os.path.join(path, rel), "rb") as fh:
                br = _BitReader(fh.read())
            m = br.get(32)
            assert m == n
            iarr = np.empty(n, dtype=np.int64)
            jarr = np.empty(n, dtype=np.int64)
            for t in range(n):
                iarr[t] = br.get(7); jarr[t] = br.get(6)
            c.angular[name] = (iarr, jarr, angles)
        elif kind in ("dyad", "i32", "fp32"):
            name, rel, d0, d1 = parts[1], parts[2], int(parts[3]), int(parts[4])
            n = d0 * (d1 if d1 else 1)
            shape = (d0, d1) if d1 else (d0,)
            full = os.path.join(path, rel)
            if kind == "dyad":
                d = _read_dyad(full, n)
                c.dyad[name] = Dyad(d.m.reshape(shape), d.e.reshape(shape))
            elif kind == "i32":
                arr = np.fromfile(full, dtype="<i4").astype(np.int32)
                assert arr.size == n
                c.i32[name] = arr.reshape(shape)
            else:
                arr = np.fromfile(full, dtype=np.float32)
                assert arr.size == n
                c.fp32[name] = arr.reshape(shape)
        elif kind == "prov":
            pass                        # provenance.tsv; read via read_provenance()
    assert c.attn is not None, "container missing attention declaration"
    return c


def iter_coded(path, *, allow_legacy=True):
    """STREAMING read of the coded tensors: yields (name, rows, rc_name,
    menu_id) one tensor at a time, so a 3B-parameter container never has all
    its rows materialized as Python objects at once (read_container_ex holds
    everything: ~150 GB at 3.66 B params, measured 2026-08-19). Side tensors
    and attn come from read_side()."""
    tag, ver, legacy = read_header(path)
    if legacy and not allow_legacy:
        raise ValueError("legacy container refused")
    with open(os.path.join(path, "manifest.tsv")) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split("\t")
        if parts[0] != "coded":
            continue
        name, rel, r, cc, rc_name, menu = parts[1:7]
        with open(os.path.join(path, rel), "rb") as sf:
            rows, rc2, menu2, _ = read_fs3(sf.read())
        assert rc2 == rc_name and menu2 == int(menu)
        yield name, rows, rc_name, int(menu)


def read_side(path, *, allow_legacy=True):
    """Everything EXCEPT the coded streams (dyad, i32, legacy fp32, attn,
    header): a Container with .coded empty. Cheap; pairs with iter_coded."""
    c = Container()
    c.tag, c.version, c.legacy = read_header(path)
    with open(os.path.join(path, "manifest.tsv")) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split("\t")
        kind = parts[0]
        c.kinds.append(kind)
        if kind == "attn":
            c.attn = attn_from_codes(int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]),
                                     parts[5] if len(parts) > 5 else "")
        elif kind == "magtree":
            _read_magtree_line(c, path, parts)
        elif kind in ("dyad", "i32", "fp32"):
            name, rel, d0, d1 = parts[1], parts[2], int(parts[3]), int(parts[4])
            n = d0 * (d1 if d1 else 1)
            shape = (d0, d1) if d1 else (d0,)
            full = os.path.join(path, rel)
            if kind == "dyad":
                d = _read_dyad(full, n)
                c.dyad[name] = Dyad(d.m.reshape(shape), d.e.reshape(shape))
            elif kind == "i32":
                arr = np.fromfile(full, dtype="<i4").astype(np.int32)
                c.i32[name] = arr.reshape(shape)
            else:
                c.fp32[name] = np.fromfile(full, dtype=np.float32).reshape(shape)
    return c


def read_container(path, *, allow_legacy=True):
    """Compatibility view: (coded {name: (rows, rc_name, menu_id)},
    side {name: ndarray}, attn). side holds dyads as float32 (exact for
    every dyad a producer wrote from an f32), i32 arrays as int32, and —
    for a LEGACY format-1 container only — fp32 arrays as float32.
    Consumers that need the dyads EXACTLY use read_container_ex(...).dyad."""
    c = read_container_ex(path, allow_legacy=allow_legacy)
    return c.coded, c.side(), c.attn


def read_provenance(path):
    """Provenance dict of a container, or None if UNATTRIBUTED (pre-2026-08-17
    containers, or a producer that failed to write it)."""
    from . import provenance as _prov
    return _prov.read(path)
