"""Generate exact step traces for the design-note examples."""
from fractions import Fraction as F
import math, sys
sys.path.insert(0, '/path/to/home')
from feldspar_ops_suite import (qmul, qadd, qsub, qconj, BETA, BINV, DIGITS,
                                bpow, encode, decode, units24, is_hurwitz,
                                SW_COEF, SW_KNOTS, qnorm2)

def show(q):
    def s(x):
        return str(x) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    return "(" + ",".join(s(c) for c in q) + ")"

print("=" * 70)
print("E1: two-input cube, binary x binary -> binary   x=0.101, y=0.11")
print("=" * 70)
xb = [1, 0, 1]; yb = [1, 1]
x = F(5, 8); y = F(3, 4); z = x * y
print(f"x=5/8, y=3/4, z=xy={z} = {z.numerator}/{z.denominator}; binary 0.011110")
N = [1, 0, 0, 0]; D = [0, 0, 0, 1]
xi = yi = 0; out = []
step = 0
def corners(N, D, xdone, ydone):
    xs = [F(0)] if xdone else [F(0), F(1)]
    ys = [F(0)] if ydone else [F(0), F(1)]
    vals = []
    for xv in xs:
        for yv in ys:
            num = N[0]*xv*yv + N[1]*xv + N[2]*yv + N[3]
            den = D[0]*xv*yv + D[1]*xv + D[2]*yv + D[3]
            vals.append(F(num)/F(den))
    return min(vals), max(vals)
turn = 0
while len(out) < 8:
    xdone, ydone = xi >= len(xb), yi >= len(yb)
    lo, hi = corners(N, D, xdone, ydone)
    step += 1
    act = ""
    if hi < F(1,2):
        out.append(0); act = "EMIT 0"; N = [2*v for v in N]
    elif lo >= F(1,2):
        out.append(1); act = "EMIT 1"; N = [2*N[k]-D[k] for k in range(4)]
    elif xdone and ydone:
        zv = lo; d = 0 if zv < F(1,2) else 1
        out.append(d); act = f"EMIT {d} (point)"
        N = [2*v for v in N] if d == 0 else [2*N[k]-D[k] for k in range(4)]
    else:
        use_x = (not xdone) and (ydone or turn % 2 == 0); turn += 1
        if use_x:
            b = xb[xi]; xi += 1; act = f"INGEST x-digit {b}"
            N = [N[0], N[1], b*N[0]+2*N[2], b*N[1]+2*N[3]]
            D = [D[0], D[1], b*D[0]+2*D[2], b*D[1]+2*D[3]]
        else:
            g = yb[yi]; yi += 1; act = f"INGEST y-digit {g}"
            N = [N[0], g*N[0]+2*N[1], N[2], g*N[2]+2*N[3]]
            D = [D[0], g*D[0]+2*D[1], D[2], g*D[2]+2*D[3]]
    print(f"step {step:2d}  [{float(lo):.4f},{float(hi):.4f}]  {act:20s} N={N} D={D}")
print(f"emitted: 0.{''.join(map(str,out))}  value {sum(F(b,2**(i+1)) for i,b in enumerate(out))}  exact z={z}")

print()
print("=" * 70)
print("E2: heterogeneous ports, binary x trit -> binary; z=(xy+1)/2")
print("=" * 70)
xb = [1, 1]; yd = [1, -1]        # x=3/4, y = (1 + (-1+0)/2)/2 = (1-1/2)/2 = 1/4
x = F(3,4)
yv = F(0)
for g in reversed(yd): yv = (F(g)+yv)/2
z = (x*yv+1)/2
print(f"x=3/4 (bits 1,1), y={yv} (trits 1,-1), z=(xy+1)/2 = {z}")
N=[1,0,0,1]; D=[0,0,0,2]; xi=yi=0; out=[]; turn=0; step=0
def corners2(N,D,xdone,ydone):
    xs=[F(0)] if xdone else [F(0),F(1)]
    ys=[F(0)] if ydone else [F(-1),F(1)]
    vals=[]
    for xv in xs:
        for yv2 in ys:
            vals.append(F(N[0]*xv*yv2+N[1]*xv+N[2]*yv2+N[3])/F(D[0]*xv*yv2+D[1]*xv+D[2]*yv2+D[3]))
    return min(vals),max(vals)
while len(out)<8:
    xdone,ydone=xi>=len(xb),yi>=len(yd)
    lo,hi=corners2(N,D,xdone,ydone); step+=1; act=""
    if hi<F(1,2): out.append(0);act="EMIT 0";N=[2*v for v in N]
    elif lo>=F(1,2): out.append(1);act="EMIT 1";N=[2*N[k]-D[k] for k in range(4)]
    elif xdone and ydone:
        d=0 if lo<F(1,2) else 1; out.append(d); act=f"EMIT {d} (point)"
        N=[2*v for v in N] if d==0 else [2*N[k]-D[k] for k in range(4)]
    else:
        use_x=(not xdone) and (ydone or turn%2==0); turn+=1
        if use_x:
            b=xb[xi];xi+=1;act=f"INGEST x {b} (radix2)"
            N=[N[0],N[1],b*N[0]+2*N[2],b*N[1]+2*N[3]];D=[D[0],D[1],b*D[0]+2*D[2],b*D[1]+2*D[3]]
        else:
            g=yd[yi];yi+=1;act=f"INGEST y {g:+d} (trit)"
            N=[N[0],g*N[0]+2*N[1],N[2],g*N[2]+2*N[3]];D=[D[0],g*D[0]+2*D[1],D[2],g*D[2]+2*D[3]]
    print(f"step {step:2d}  [{float(lo):.4f},{float(hi):.4f}]  {act:22s} N={N} D={D}")
print(f"emitted 0.{''.join(map(str,out))} = {sum(F(b,2**(i+1)) for i,b in enumerate(out))}; exact z={z}")

print()
print("=" * 70)
print("E3: accumulate coded terms -> emit codebook string (mixed output)")
print("=" * 70)
U = units24()
# three terms: beta^1 * 1,  beta^0 * omega  (omega=(1+i+j+k)/2),  beta^-1 * i
omega = (F(1,2),F(1,2),F(1,2),F(1,2))
iu = (F(0),F(1),F(0),F(0))
one = (F(1),F(0),F(0),F(0))
terms = [(1, one), (0, omega), (-1, iu)]
s = (F(0),)*4
for k,u in terms:
    t = qmul(bpow(k), u)
    s = qadd(s, t)
    print(f"  term beta^{k:+d} * {show(u)} = {show(t)}   running sum {show(s)}")
w = qmul(bpow(1), s)
print(f"clear denominators (F=1): w = beta * s = {show(w)}   in order: {is_hurwitz(w)}")
digs = encode(w)
codes = {tuple(d): c for d, c in zip(DIGITS, ["00","01","10","11"])}
print(f"digit string of w (position 0 first): {[codes[tuple(d)] for d in digs]}")
print(f"as digits of s: positions k-1, k=0..{len(digs)-1}  (one fractional position)")
v = qmul(bpow(-1), decode(digs))
print(f"decode check: {show(v)} == s: {v == s}")
# truncation: drop position -1 (the fractional digit)
kept = (F(0),)*4
for idx in range(len(digs)-1, -1, -1):
    kept = qmul(BETA, kept)
    if idx - 1 >= 0: kept = qadd(kept, digs[idx])
kept = qmul(bpow(-1), kept)
err = math.sqrt(float(qnorm2(qsub(s, kept))))
bound = (math.sqrt(2)**0)/(math.sqrt(2)-1)
print(f"truncate fractional digit: err {err:.4f} <= ball bound {bound:.4f}")

print()
print("=" * 70)
print("E4: swish piece stream (piece 2), g = -0.36")
print("=" * 70)
k=2; a,b,c,d = SW_COEF[k]; lo,hi = SW_KNOTS[k],SW_KNOTS[k+1]
t = F(1,4)  # bits 0,1
x = lo + (hi-lo)*t
y = (a*x+b)/(c*x+d)
sig = 1/(1+math.exp(-float(x)))
print(f"g = {float(x):.4f} (t=1/4, bits 0,1), piece 2 on [{float(lo)},{float(hi)}]")
print(f"piece LFT value = {float(y):.6f}; true sigmoid = {sig:.6f}; approx err {abs(float(y)-sig):.2e}")
print(f"engine emits digits of (y+2)/4 = {float((y+2)/4):.6f}; swish(g) ~ g*value = {float(x*y):.6f}")
