# G1 Gate Note: Digit Completeness of the Radix-β Numeral System

**2026-08-09 — companion to Program Framing v0.1 §8 and Codec Spec v3.0 §2**

## What was gated

The positional framing claims every Hurwitz quaternion has a unique finite digit-string expansion over a 4-element digit set in a norm-2 base. This gates the entire "one numeral system" unification (spec v3, tail classes, address map, carry-form accumulation); the pre-registered fail behavior was reversion to the factored head with explicit residual staging. The check was pre-registered in the framing memo with the warning that the Gaussian precedent (base −1+i complete with digits {0,1}; base 1+i incomplete) meant the base sign and digit set would matter. Both warnings landed exactly.

## Method — why the script is a proof, not a sample

Uniqueness is automatic: the digit set is one representative per residue class of H/βH, so the digit at each position is forced. The only question is existence, i.e. termination of greedy extraction x → β⁻¹(x−d(x)) for every x ∈ H. Termination reduces to a **finite** cycle search by the contraction bound: with unit digits, |h| ≤ (|x|+1)/√2, which contracts strictly while |x| > 1+√2, so every trajectory enters and never leaves the ball N(x) ≤ (1+√2)² < 5.83. Exhaustive cycle-freeness over the invariant ball (checked with margin at N ≤ 8: 625 elements, memoized DFS) therefore proves termination for **all** of H, not a sampled subset. Random large-element round-trips (3000/3000 exact, Fraction arithmetic, coordinate magnitude ≤ 500, max string length 27 ≈ log_√2 norm + O(1)) are confirmation, not the proof.

## Census

Search space: all digit sets {0, u₁, u₂, u₃} with uᵢ a unit representative of each nonzero residue class (8 choices per class → 512 sets) × base ∈ {+(1+i), −(1+i)} × side convention ∈ {left: x = d + βh, right: x = d + hβ}. 2048 configurations, each decided exhaustively.

| | +(1+i) | −(1+i) |
|---|---|---|
| left | 0 / 512 | 480 / 512 |
| right | 0 / 512 | 480 / 512 |

Three structural facts, each exact over the full space:

**Base sign is decisive and universal.** The positive base admits no complete unit digit set at all. The Gaussian precedent transfers without modification, now in a non-commutative maximal order.

**Completeness is side-independent.** A digit set passes on the left iff it passes on the right — all 480 winners pass both, all 32 failures fail both. The left/right choice is therefore free for completeness and was fixed by the datapath instead (below).

**Failure characterization (theorem, by exhaustion over the space):** *a unit digit set is complete for base −(1+i) iff its three nonzero digits do not sum to zero.* There are exactly 32 sum-zero triples and they are exactly the 32 failures. The canonical cube-root set {1, ω, ω²} is the archetype (1+ω+ω²=0), which is why the algebraically prettiest choice is precisely the one that fails — worth remembering as a general caution about letting elegance pick constants. The obstruction is a 3-cycle through the three nonzero residue classes; e.g. for the canonical set: (3,−1,1,−1) → (−1,3,1,1) → (−2,−2,−2,0) → repeat.

## Normative pick and rationale

Spec v3.0 §2 fixes: **base β = −(1+i), left convention, digits {0, 1, (1+i+j+k)/2, (1+i+j−k)/2}**, bit codes 00/01/10/11. Selection logic: among the 480 winners, take head digit 1, then lexicographically first — which happens to put all nonzero digits in the positive-real half-space. The left convention (base powers left of digits) was chosen because its adjoint is the activation-side ladder: ⟨β^k d, x⟩ = ⟨d, β̄^k x⟩, matching the butterfly datapath; completeness played no role in the side choice.

Downstream consequence discovered during verification: unit expansions in the raw numeral system run 1–7 digits (multiset over the 24 units: 3×1, 6×2, 7×3, 1×4, 4×5, 2×6, 1×7), so heads are not size-uniform as digit strings. This forced the spec's storage/address split (§3): symbolic 5-bit unit head in the stream, greedy expansion as the on-demand canonical address for sort/trie/bound purposes.

## Regime annotations

- **+(1+i): shelved, regime = unit digit sets, norm-2 base.** Dead within that regime by exhaustion; not pronounced dead for non-unit digits or other bases.
- **Non-unit digit representatives (norm 3, 5, …): unexplored.** Not needed — 480 unit sets pass — but the contraction bound weakens with digit norm (invariant ball grows as ((1+max|d|)/(√2−1))²), so any future exploration must re-derive the ball radius before trusting an exhaustive check.
- **Redundant/signed digit systems: not needed**, since a canonical unique system exists; shelved without a run.
- The sum-zero theorem is proved for this base and unit digits only; whether it generalizes (e.g. to other norm-2 bases in other orders) is open and unpursued.

## Artifacts and reproduction

`g1_digit_completeness.py` — canonical-set check, all four configs, exact Fraction arithmetic, round-trip harness, unit-expansion lengths. `g1_search.py` — full 2048-config census, doubled-integer arithmetic, memoized termination. The census, side-independence, sum-zero iff, and exhibited cycle reproduce from these two files with no arguments; total runtime minutes on one core. Ball size 625 at N ≤ 8 is printed by both as a sanity anchor.

## Standing

G1 **closed — pass**, 2026-08-09. Spec v3.0 written against the pick above. Remaining open items unchanged: G2 (tile boundary), G3(i–v) (measurements), G4 (overflow-proof re-parameterization), G5 (carry-form accumulation, engine layer).
