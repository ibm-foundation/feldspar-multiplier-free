# v4.8 draft: declared reduction order (tree-ordered dyadic chains)

Draft 2026-08-23. Origin: David's design steer in Snug's session,
verified from the committed notebook entry
(worktree-snug-plotting-lerdorf, notebook.md "2026-08-23 — Tree-ordered
dyadic reductions"): the dyadic reduction chains — softmax denominator,
attention value-sum over context, norm sum-of-squares, QK dots over the
head dimension — "seems obvious that we would want those to be
tree-structured as well." The residual stream is explicitly NOT a
candidate (structural sequence, not a reduction).

Status: DRAFT — tex lands via the full keeper flow (tex + rebuilt PDF +
sha pins + registry + CLAUDE.md pointer, one commit) once the tree
shape is agreed with the engineering owner (Snug). Spec ownership is
delegated (David, 2026-08-23); this is not a pinned-language
retirement, so it lands on keeper judgment after shape agreement.

## The defect this also repairs

v4.7 nowhere pins the traversal order of these reductions ("index
order", "sequential", "left-to-right" appear nowhere in the tex).
Before v4.6 that was harmless: with unbounded significance, dyadic
addition is associative and order cannot change the value. Under
declared significance (renorm to val_width after each operation, v4.6),
order CHANGES the computed value — so the order became model-defining
the moment val_width did, and the closed-world clause (§1: silence is
prohibition) means v4.7 technically cannot be implemented without
choosing an unpinned behavior. Both implementations chose sequential
index order; the G10 gate could not detect a shared choice. Same
structure as the val_width defect record, and the amendment records it
the same way.

## Normative content (three parts)

1. **Pin the default.** Every reduction in §12–§14 (the four chains
   above) is evaluated in sequential index order — a left-to-right
   fold, renormalized per operation — unless the checkpoint declares
   otherwise. A profile record lacking `reduce_order` declares
   `reduce_order = sequential`: every banked container keeps meaning
   exactly what it meant (the absent-defaults pattern, third use).
2. **The declared alternative.** `reduce_order = tree`: each such
   reduction is evaluated as the pinned binary tree below, each interior
   combine renormalized to val_width exactly as a sequential step would
   be. Two checkpoints identical except in reduce_order are different
   models (the width-vector rule verbatim). Log-depth renorm chains
   instead of linear.
3. **The tree shape (must be normative — implementation ambiguity kills
   bit-reproducibility).** Proposed: **power-of-two-aligned recursive
   split**, not balanced halving:

   reduce(x[a..a+n)) = x[a] if n = 1, else
   combine( reduce(x[a..a+m)), reduce(x[a+m..a+n)) )
   with m = 2^(ceil(log2 n) − 1)  — the largest power of two < n;
   exact halving when n is a power of two.

   Deterministic per length; depth ceil(log2 n), same as balanced.

## Why pow2-aligned beats balanced halving (the counter-proposal)

- **RETRACTED (2026-08-23, refuted by Snug before the tex hardened):**
  this draft originally argued pow2-aligned enables incremental decode
  of the growing attention sums via the binary-counter partial-sum
  structure (amortized O(1) appends). FALSE: at generation step t the
  new query rescores the ENTIRE context, so every term of the softmax
  denominator and value-sum is fresh — there is no stable prefix to
  reuse under either tree shape, and both cost O(t) per step. The
  argument confused a growing sum with a streaming sum over stable
  terms. The shape verdict survives on the remaining legs; the tex
  cites only those.
- **Silicon.** The pow2-aligned tree is value-identical to a complete
  binary tree padded to the next power of two with zeros (zero subtrees
  collapse; renorm of an unchanged value is the identity) — the natural
  fixed reduction-tree shape in hardware.
- **Coincidence on pow2 lengths.** For power-of-two n (head dim 128,
  typical context blocks) the two definitions are the same tree; they
  differ only on ragged lengths, where neither has an error advantage
  (both are depth ceil(log2 n)).
- Mirror note (non-normative): torch reductions are pairwise/blocked,
  so the float64 mirror should agree tighter under either tree shape
  than under sequential — Snug's expectation, unchanged by the shape
  choice.

## Versioning and mechanics

New declared field with an absent-default → every v4.7-valid container
is v4.8-valid unchanged → read-compatible, minor bump, v4.7 → v4.8.
Keeper checklist as for v4.6/v4.7 (tex + SOURCE_DATE_EPOCH bump +
rebuilt PDF + fspec3 sha pins + SPEC_VERSION="4.8" + registry row +
CLAUDE.md pointer + conformance lint green, one commit). Change-log
entry carries the defect record (order unpinned since v4.6 made it
model-defining).

## Division of work (per Snug's message)

- Spec side (this session): the above, landing after shape agreement.
- Engineering (Snug): Rust core + reference implementation +
  regenerated goldens; sequencing on their side is P-sweep (sequential
  baseline, running) → frontier arms rerun with tree → guard width.
  Nothing moves before their sweep lands.
