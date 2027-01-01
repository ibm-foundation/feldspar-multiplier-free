import sys, itertools
sys.path.insert(0,'/path/to/feldspar/reference/v3')
from fspec3 import codeword as cw
from fspec3.codeword import UNITS_D, DIGITS_D, BETA_D, ZERO_D
from fspec3.hurwitz import hmul, hadd

def betamul(v): return hmul(BETA_D, v)
def add(a,b): return hadd(a,b)

# Reference decode (value_d) reconstructed inline, no octave (octave is a
# separate 2^o shift, confirmed absent from value_d).
def ref_value(u, tail, t):
    acc = UNITS_D[u]
    for k in range(len(tail)-1,-1,-1):
        acc = betamul(acc); acc = add(acc, DIGITS_D[tail[k]])
    for _ in range(t): acc = betamul(acc)
    return acc

# FACTORED decode: precompute register-sized permute tables, reconstruct
# with beta-linear combines only. Claim: the tail (the 4^T blow-up)
# factors into TWO 16-entry tables (halves of a <=4-deep tail), the head
# unit is a 24-entry table, twist/depth are fixed beta-power maps.
def Mpow(v,n):
    for _ in range(n): v = betamul(v)
    return v

# tail as sum_{k=0}^{T-1} M^k D[d_k]; pad tail to length 4 with a
# "no-digit" that contributes 0 (we handle by exact T).
def factored_value(u, tail, t):
    T = len(tail)
    # head: M^(T+t) * U   (24-entry permute over u, then fixed beta-powers)
    head = Mpow(UNITS_D[u], T + t)
    # tail split into low half (positions 0,1) and high half (2,3)
    lo = ZERO_D
    if T >= 1: lo = add(lo, DIGITS_D[tail[0]])
    if T >= 2: lo = add(lo, Mpow(DIGITS_D[tail[1]],1))
    hi = ZERO_D
    if T >= 3: hi = add(hi, DIGITS_D[tail[2]])
    if T >= 4: hi = add(hi, Mpow(DIGITS_D[tail[3]],1))
    # tail = lo + M^2 * hi ; then whole tail gets M^t (twist) applied
    tail_val = add(lo, Mpow(hi,2))
    tail_val = Mpow(tail_val, t)
    return add(head, tail_val)

# exhaustive check over all (u, twist t, tail length T, tail digits)
bad = 0; total = 0
for u in range(len(UNITS_D)):
    for t in range(3):            # twist count; check 0..2
        for T in range(5):        # tail length 0..4
            for tail in itertools.product(range(len(DIGITS_D)), repeat=T):
                r = ref_value(u, list(tail), t)
                f = factored_value(u, list(tail), t)
                total += 1
                if r != f: bad += 1
print(f"checked {total} codewords; mismatches: {bad}")
print("tail halves: lo=(d0,d1) 16 combos, hi=(d2,d3) 16 combos -> 2 vpermw of 16")
print("head units: 24 -> 1 vpermw of 24; octave: free shift")
