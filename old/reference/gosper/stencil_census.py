#!/usr/bin/env python3
"""B6: exact adjacency-stencil census for the base-beta tilings.
Contact set N = {n in lattice, n != 0 : tile(0) meets tile(n)} computed by the
standard greatest-fixed-point iteration on feasible difference-tails:
  n survives iff exists delta in D-D with beta*n - delta in S ∪ {0}.
Exact (no sampling); survivors = offsets with an infinite digit continuation,
i.e. a genuine intersection point by compactness.
Tail bound: |n| <= max|delta| * sum |beta|^-k = 1/(sqrt2 - 1) => Nrd(n) <= 5.
"""
from fractions import Fraction as F
from itertools import product

def qmul(a,b):
    a0,a1,a2,a3=a; b0,b1,b2,b3=b
    return (a0*b0-a1*b1-a2*b2-a3*b3, a0*b1+a1*b0+a2*b3-a3*b2,
            a0*b2-a1*b3+a2*b0+a3*b1, a0*b3+a1*b2-a2*b1+a3*b0)
def nrd(q): return sum(x*x for x in q)

# ---------- planar (Gaussian, digits {0,1}) ----------
BETA2=(F(-1),F(-1))
def cmul(a,b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
DELTA2=[(F(0),F(0)),(F(1),F(0)),(F(-1),F(0))]
cand=[]
for a,b in product(range(-2,3),range(-2,3)):
    if (a,b)!=(0,0) and a*a+b*b<=5: cand.append((F(a),F(b)))
S=set(cand)
while True:
    S2=set()
    for n in S:
        bn=cmul(BETA2,n)
        for d in DELTA2:
            m=(bn[0]-d[0],bn[1]-d[1])
            if m==(F(0),F(0)) or m in S: S2.add(n); break
    if S2==S: break
    S=S2
plan=sorted(S,key=lambda n:(nrd(n),n))
print(f"PLANAR stencil: {len(plan)} neighbors (candidates: {len(cand)})")
for n in plan: print("  ", tuple(int(x) for x in n), " |n|^2 =", int(nrd(n)))

# ---------- 4D (Hurwitz, digits {0,1,w1,w2}) ----------
BETA=(F(-1),F(-1),F(0),F(0))
D=[(F(0),)*4,(F(1),F(0),F(0),F(0)),
   (F(1,2),F(1,2),F(1,2),F(1,2)),(F(1,2),F(1,2),F(1,2),F(-1,2))]
DELTA=set()
for a in D:
    for b in D:
        DELTA.add(tuple(x-y for x,y in zip(a,b)))
print(f"\n4D digit-difference set: {len(DELTA)} elements")

def hurwitz_ball(nmax):
    pts=[]
    R=range(-3,4)
    for v in product(R,R,R,R):
        q=tuple(F(x) for x in v)
        if q!=(F(0),)*4 and nrd(q)<=nmax: pts.append(q)
    Rh=[F(k,2) for k in range(-5,6,2)]
    for v in product(Rh,Rh,Rh,Rh):
        if nrd(v)<=nmax: pts.append(v)
    return pts
cand4=hurwitz_ball(5)
S=set(cand4)
it=0
while True:
    it+=1
    S2=set()
    for n in S:
        bn=qmul(BETA,n)
        for d in DELTA:
            m=tuple(x-y for x,y in zip(bn,d))
            if all(x==0 for x in m) or m in S: S2.add(n); break
    if S2==S: break
    S=S2
st=sorted(S,key=lambda n:(nrd(n),n))
print(f"4D stencil: {len(st)} neighbors (candidates: {len(cand4)}, iterations: {it})")
from collections import Counter
cn=Counter(int(nrd(n)) for n in st)
print("  by norm:", dict(sorted(cn.items())))
def fmt(q):
    if all(x.denominator==1 for x in q): return "("+",".join(f"{int(x):+d}" for x in q)+")"
    return "("+",".join(f"{2*int(x*2)//2 and ''}{x.numerator:+d}/2" for x in q)+")"
print("  offsets:")
for n in st: print("   ", tuple(str(x) for x in n), " Nrd =", int(nrd(n)))
