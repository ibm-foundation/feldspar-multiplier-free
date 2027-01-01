"""fspec3 — reference implementation of the Feldspar codec spec v3.x.

Version-locked: this package implements feldspar-codec-spec v3.1 (2026-08-09;
same formats and section numbering as v3.0, plus the served-distortion
accounting and optional centroid term) and nothing else. The v2.x reference lives in reference/v2/ and is pinned to
docs/feldspar-codec-spec-v2.md. Do not share mutable state between the two.

Pinned normative documents (sha256, in docs/). The spec SOURCE OF RECORD
is the in-repo tex (custody transferred to this line 2026-08-09); the PDF
is derived from it via docs/build_spec_v3_pdf.sh (tectonic). v3.2 adds
attention-operand rules (§8.1–8.4) and the DRAFT-NORMATIVE integer
inference profile (§12–15, claimable only after Appendix C + G10) — no
format change; codec major stays 3. v3.3 disposes the Gosper-arithmetic
design note: transient-only fractional positions (§4), coded-product
closure + conjugated-form QK score (§8.2), exact CSD gate class and
LFT-piece nonlinearity mode with left-piece knot ownership (§13),
streamed-LFT Z reciprocal, open items G13–G16 — no format change;
generating implementation reference/gosper/feldspar_ops_suite.py (20/20).
v3.3.1 is an editorial errata revision of v3.3 (cross-reference
corrections only; no normative meaning, format, or rate change).
v3.4 disposes the Gosper note revision v0.4: two-sided transient
strings (S4), residue-decode extraction + adjacency stencil (S11),
G17 view gate, E8-emission shelf; suite 22/22; no format change.
v3.5: streaming layer implemented (gosper_engine.py, suite 27/27); G13
CLOSED NEGATIVE (per-digit MSD emission unsound: unbounded carries);
normative streaming constraint (emit at collapse; value certificate +
S6 truncated emission before); G17 measured FAIL, shelved; no format change.
v4.11.2 (2026-09-13): non-normative — G6 caveat upgraded to the ERROR-PATH LAW
(truncation beats propagated re-encode for the 3/4 linear-error roles; re-encode
wins only for gate; rate-match caveat CLOSED via 0.8751 per-role byte offsets;
second-model magnitude confirm owed). No normative change.
v4.11.1 (2026-09-06): non-normative — G6's first real-model data
point cited at the served-distortion table (truncation penalty is
role-dependent and can invert; centroid ~27% recovery confirmed)
plus the encoder-freedom advisory (ladder-aware digit choice
permitted under §10). No normative change.
v4.11 (2026-09-05): reduce_order gains align_once (align at
val_width+24 below leading magnitude, exact int accumulate, one
renorm; 2^12-term span pinned, refuse beyond). Measured: width-15
align-once matches the width-62 sequential referee; certified
cross-language on 135 goldens.
v4.10 (2026-09-05): declared per-tensor field variants,
DRAFT-NORMATIVE: mag_field tree (tiny-float magnitude tree) and
dir_field angular-first (600-cell product code, additive property
forfeited+declared, provisional angles); absent = incumbent fields;
variant containers need understanding readers; adoption gates in-text.
v4.9 (2026-08-25): serve-time weight residency mandatory in the
conformance record (in-register-decode / ladder / materialized-decoded
+ width / materialized-partial + split; absent = UNDECLARED-RESIDENCY,
uncitable by footprint/speed claims). Defect: an undeclared
materialized-decoded serving path.
v4.8 (2026-08-23): declared reduction order (reduce_order in the
profile record: absent = sequential; tree = pinned pow2-aligned binary
tree, value-identical to the zero-padded complete tree). Defect
recorded: order became model-defining at v4.6 (finite val_width) but
was unpinned; both implementations chose sequential.
v4.7 (2026-08-23): ternary tensor-class profile normative (§6.1: T1/T2
ids 10/11, NAF pinned, plane-major 5-trits/byte, one family per stream,
plane-drop = prefix truncation; §1 scalar-grid exception for
tensor-class profiles). Additive; pre-v4.7 readers reject ids >= 10.
v4.6 (2026-08-23): the never-shortened sentence RETIRED (defect: both
implementations renormalize every value to 62 significant bits — spec
text was false of the code since written); activations carry a DECLARED
significance; the per-checkpoint width vector (val_width, acc_width,
seed_width, exp2_width, exp2_k) is normative, absent val_width = 62,
no spec bounds (engine ranges live in conformance declarations), wider
width blessed as referee. No stored-format change.
v4.5 (2026-08-18): the EXACT inference profile — truncation only by
declared operation, exact base-2 exponential (shift × pinned constants),
exact x·σ(x) nonlinearity, coded embedding/unembedding in scope, softmax
exclusion removed; codebook rotors intended for position (definition
pending); no format change.
This package implements the weight codec; it contains no attention
path (declared).
  feldspar-codec-spec-v4.5.tex  (source of record)
    391551fd2d8dfa5a5eb4bac009fa6442489228eb5fc39c1002e13f9c0f36d93d
  feldspar-codec-spec-v4.5.pdf  (built from the tex; SOURCE_DATE_EPOCH pinned, reproducible)
    965be2c45c2a91a78b63e2ab19b241b7f2ff7341de4eb6b923e92526cb370b42
  feldspar-codec-spec-v4.4.tex / .pdf  (superseded, kept for record)
    f3d807a783ec020ae605166b698b86cd753349eff1d4d6ba35022bb7311f9ccf
    6d28ff95f83b0438b7da5623f856f9c0598fc4417cca1f71ec8e7da7b40623b5
    (spec/build.sh pins SOURCE_DATE_EPOCH from v4.4 on, so these hashes
     are reproducible by rebuilding; pins through v4.3 certify only the
     committed file, tectonic having stamped each build with the clock)
  feldspar-codec-spec-v4.3.tex / .pdf  (superseded, kept for record)
    b56cbd579945c722907a01861c32b5526d62f70b0d4785caeb621daa27f03eca
    fb15e9b879c6fafd0cf9c20b28eaf34f2a83c5b1f74a921c2cc0d15ee18735ec
  feldspar-codec-spec-v4.2.tex / .pdf  (superseded, kept for record)
    4f28ea5e10811d3034fa09c3e8b4b23e41a03672f07585a02b4dbbf2de002ae0
    f3e969576960660628ce372e3828d689aa7dc392beeb71c2fc33524b99960ff3
  feldspar-codec-spec-v4.1.tex / .pdf  (superseded, kept for record)
    a9e420d6da32396a007fcbfb23e6e5601e6800c1a3c72026a658727c42db84f8
    7700db0eca7b62f10486333bf56a08efb5a528a7dc1fe9d4b21060c1346944d0
  feldspar-codec-spec-v4.0.tex / .pdf  (superseded, kept for record)
    582527aa926a743e107cea6c5e8432d5fd2524a54bf81198a7d08b6f528c409f
    b0d1bdaef0252e8c6e42213e5ce661f92dd3af4930e4347cc6bafdcdf1a1dc9b
  feldspar-codec-spec-v3.5.tex / .pdf  (superseded, kept for record)
    b5cb70515635fdc8a4fef4037b25e84a7304951ae429f83b9cc7f328966ddef5
    562b059dfc9b3c17de4f76895c81f48e41f1a14391c5490e9d4053c26f1e5f91
  feldspar-codec-spec-v3.4.tex / .pdf  (superseded, kept for record)
    e29fda31680251a63c76c24872feb62d4e894e2a7785f7ab214b11ccde850246
    008026bad8a618f12134f1d7bf437cd2c9fb65dc078d8b3d85ec5c8e1da16890
  feldspar-codec-spec-v3.3.1.tex / .pdf  (superseded, kept for record)
    144739a11013046424bb5329bef7f7c93b8d7a16b4052afb95eb086eca9f4cfc
    65b2e47bf5d325e15c447e462310c09bc418e6d163a91d9942d2be3c3ce2ab93
  feldspar-codec-spec-v3.3.tex / .pdf  (superseded, kept for record)
    922b61cb147d4f0896f8da12d21e9805467cd5fe081b4ac10bea7330cf167f3f
    838cff6c5a7524af9904e85c724de0c2335289c4d60e4238f1e8864b749332a7
  feldspar-codec-spec-v3.2.tex / .pdf  (superseded, kept for record)
    661fb31714ddf62c55e7e72db312d188fb3b6f08b39c01c3483bfed66b4d0186
    f1352eef65bb365cc426339398146561daa573a566c8b7801f81e4486e4e04e1
  feldspar-codec-spec-v3.1.tex / .pdf  (superseded, kept for record)
    fe56ec1dfc35f79cefd4f8028c154c3ef8e86239646539128b73dcccb5e618f3
    bacb63a9b07c53d50f01b816e3f1b41632ee697e8a23047c1f9abbbcc7da504c
  feldspar-codec-spec-v3.0.tex / .pdf  (superseded, kept for record)
    0ec07213e963177a7fc186259c433ede1308b6a54d7609fbba226c2db0195476
    9e16d0ea329b59c4fef2c5036837c589173587ed66426d92271b8e4ef7ba5960
    (originally delivered paper-repo PDF: 4370962c..., verified
     content-identical to the v3.0 tex build)
  feldspar-framing-v0.1-6.pdf
    c4d71e552f9472193cdae29b7781579c7880882dbc9baec6b8f38735ed821829
  feldspar-g1-gate-note-2026-08-09.md
    ddf6bc77cec219c759f8dd1015b6db3c9875bc99ef1b4061a0e2532a5a0c6319
"""

SPEC_VERSION = "4.11.2"
SPEC_DATE = "2026-09-05"
# sha256 of the source-of-record tex (same value as the docstring pin above;
# machine-readable so containers can cite it — provenance, audit item 33).
# KEEPER RULE: update with every spec bump, same commit.
SPEC_SHA_TEX = "481bdafb34035252c65456030ff77b74fc60d78a7c4a5254b088f068aaf26d2c"

from .hurwitz import (qmul, hmul, hconj, nrd, is_hurwitz, hadd, hsub, hneg,
                      BETA_D, BBAR_D, ONE_D, ZERO_D)
from .units import UNITS_D, unit_index
from .numeral import (DIGITS_D, extract_digit, address, value_from_address,
                      bbar_butterfly, ladder)
from .codeword import Codeword, ZERO, value_d, value_f, codeword_address
from .rateclass import RateClass, CLASSES, MENUS, N_OCTAVES, code_count, \
    bits_per_weight, fixed_bits_per_weight, HURWITZ_CLASSES, TERNARY_CLASSES
from .ternary import TritChunk, to_naf, is_naf, naf_strings, pack_trits, \
    unpack_trits, enumerate_ternary_codebook
from .encode import (enumerate_codebook, encode_rows, decode_rows,
                     canonicalize_row, RowEncoding)
from .conformance import AttnTreatment, ATTN_NONE, ATTN_PATHS
from .stream import write_fs3, read_fs3
from .container import write_container, read_container, read_provenance   # noqa: E402
from . import provenance                                                 # noqa: E402
