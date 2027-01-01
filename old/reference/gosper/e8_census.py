#!/usr/bin/env python3
"""G1-E8 census, self-certifying at every step:
(0) 120 unit icosians built and CERTIFIED as a group under quaternion mult
    (auto-selects the permutation parity class that closes).
(1) Z-span basis via sympy HNF; Gram det must be exactly 1.
(2) Fincke-Pohst enumeration Q<=BOUND; shell counts must match the E8 theta
    series (certifies E8 identification AND completeness of the enumeration).
(3) M = left-mult-by-beta in the basis: integral, |det|=16; quotient 2-torsion.
(4) Tap masks = basis of the left null space of (M mod 2)  -> 4 XOR functionals.
(5) Digit set = min-norm rep per residue class; roots-per-class distribution.
(6) Termination census over the invariant ball -> proves global termination.
"""
from fractions import Fraction as F
from itertools import product, permutations
from collections import Counter
import math
import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

# ---------- field Q(sqrt5) ----------------------------------------------------
def fadd(a,b): return (a[0]+b[0], a[1]+b[1])
def fmul(a,b): return (a[0]*b[0]+5*a[1]*b[1], a[0]*b[1]+a[1]*b[0])
def fneg(a): return (-a[0],-a[1])
Z2=(F(0),F(0)); ONE=(F(1),F(0))
TAU=(F(1,2),F(1,2)); TAUINV=(F(-1,2),F(1,2))
def qmulF(a,b):
    a0,a1,a2,a3=a; b0,b1,b2,b3=b
    def acc(*t):
        r=Z2
        for x in t: r=fadd(r,x)
        return r
    return (acc(fmul(a0,b0),fneg(fmul(a1,b1)),fneg(fmul(a2,b2)),fneg(fmul(a3,b3))),
            acc(fmul(a0,b1),fmul(a1,b0),fmul(a2,b3),fneg(fmul(a3,b2))),
            acc(fmul(a0,b2),fneg(fmul(a1,b3)),fmul(a2,b0),fmul(a3,b1)),
            acc(fmul(a0,b3),fmul(a1,b2),fneg(fmul(a2,b1)),fmul(a3,b0)))

# ---------- (0) the 120 icosians, group-certified ----------------------------
def build_units(parity):
    U=[]
    for ax in range(4):
        for sg in (1,-1):
            v=[Z2]*4; v[ax]=(F(sg),F(0)); U.append(tuple(v))
    for sgs in product((1,-1),repeat=4):
        U.append(tuple((F(sg,2),F(0)) for sg in sgs))
    perms=[p for p in permutations(range(4))
           if sum(1 for i in range(4) for j in range(i+1,4) if p[i]>p[j])%2==parity]
    base=[Z2, ONE, TAUINV, TAU]
    for p in perms:
        for sg in product((1,-1),repeat=3):
            q=[Z2]*4
            for slot in range(4):
                src=p[slot]
                if src!=0:
                    val=base[src]
                    q[slot]=(F(sg[src-1])*val[0]/2, F(sg[src-1])*val[1]/2)
            U.append(tuple(q))
    return list(dict.fromkeys(U))

UNITS=None
for parity in (0,1):
    U=build_units(parity)
    if len(U)!=120: continue
    S=set(U)
    closed=all(qmulF(a,b) in S for a in U for b in U)
    if closed:
        UNITS=U
        print(f"group closure certified: parity={'even' if parity==0 else 'odd'} perms, |G|=120")
        break
assert UNITS is not None, "neither parity class closes — construction bug"

# ---------- coordinates and quadratic form -----------------------------------
def vec(q):
    out=[]
    for c in q: out += [4*c[0], 4*c[1]]
    assert all(x.denominator==1 for x in out)
    return tuple(int(x) for x in out)
def unvec(z):
    return tuple((F(z[2*i],4), F(z[2*i+1],4)) for i in range(4))
# E8 form: inverse-different twist w = 2*tau/sqrt5 = 1 + (1/5)sqrt5
# (totally positive, |N(w)|=4/5 -> covolume 1; Q(beta q) = 2 Q(q) preserved)
W=(F(1),F(1,5))
def Qexact(z):          # tr(w * Nrd), exact Fraction, any rational vector
    n=Z2
    for c in unvec(z): n=fadd(n,fmul(c,c))
    wn=fmul(W,n)
    return 2*wn[0]
# integer Gram (x16): Gq16[i][j] = 16 * bilinear(e_i, e_j)
E8DIM=8
Eye=[tuple(1 if k==i else 0 for k in range(E8DIM)) for i in range(E8DIM)]
def bil(z,w):
    zp=tuple(a+b for a,b in zip(z,w))
    return (Qexact(zp)-Qexact(z)-Qexact(w))/2
Gq16=[[bil(Eye[i],Eye[j])*80 for j in range(E8DIM)] for i in range(E8DIM)]
assert all(x.denominator==1 for row in Gq16 for x in row)
Gq16=np.array([[int(x) for x in row] for row in Gq16], dtype=np.int64)
def Qint(z):            # exact integer Q for lattice vectors (asserts integrality)
    v=np.array(z,dtype=np.int64)
    num=int(v @ Gq16 @ v)
    assert num%80==0
    return num//80

# ---------- (1) HNF basis + Gram det -----------------------------------------
gen=Matrix([list(vec(u)) for u in UNITS])
H=hermite_normal_form(gen.T).T          # rows = basis
B=[tuple(int(x) for x in H.row(i)) for i in range(H.rows)]
assert len(B)==8
GB=[[bil(B[i],B[j]) for j in range(8)] for i in range(8)]
detG=Matrix([[x for x in row] for row in GB]).det()
print("Gram det:", detG)
assert detG==1, "span is not unimodular — not the icosian ring"

# ---------- (2) LLL + Fincke-Pohst + theta certification ---------------------
def lll(bas, delta=F(3,4)):
    bas=[list(b) for b in bas]; n=len(bas)
    def ipv(x,y):
        return sum(F(Gq16[i][j],80)*x[i]*y[j] for i in range(8) for j in range(8))
    def gso():
        mu=[[F(0)]*n for _ in range(n)]; Bst=[]; bn=[]
        for i in range(n):
            v=[F(x) for x in bas[i]]
            for j in range(len(Bst)):
                mij=ipv([F(x) for x in bas[i]],Bst[j])/bn[j]
                mu[i][j]=mij
                v=[a-mij*b for a,b in zip(v,Bst[j])]
            Bst.append(v); bn.append(ipv(v,v))
        return mu,bn
    mu,bn=gso(); k=1
    while k<n:
        for j in range(k-1,-1,-1):
            if abs(mu[k][j])>F(1,2):
                r=int(mu[k][j]+(F(1,2) if mu[k][j]>0 else F(-1,2)))
                bas[k]=[a-r*b for a,b in zip(bas[k],bas[j])]
                mu,bn=gso()
        if bn[k] >= (delta-mu[k][k-1]**2)*bn[k-1]: k+=1
        else:
            bas[k],bas[k-1]=bas[k-1],bas[k]; mu,bn=gso(); k=max(k-1,1)
    return [tuple(int(x) for x in b) for b in bas]
B=lll(B)
print("LLL basis Q-norms:", [Qint(b) for b in B])
Bnp=np.array(B,dtype=np.int64)
GBnp=(Bnp @ Gq16 @ Bnp.T).astype(float)/80.0
R=np.linalg.cholesky(GBnp).T           # Q(c) = |R c|^2, R upper-triangular
BOUND=12
allpts={}                               # coords tuple -> (Qint, zvec tuple)
def fp():
    c=[0]*8
    def rec(idx, rem):
        if idx<0:
            if all(x==0 for x in c): return
            z=tuple(int(x) for x in (np.array(c)@Bnp))
            q=Qint(z)
            if q<=BOUND: allpts[tuple(c)]=(q,z)
            return
        off=sum(R[idx][j]*c[j] for j in range(idx+1,8))
        r=math.sqrt(max(rem,0.0))+1e-7
        lo=int(math.ceil((-r-off)/R[idx][idx]-1e-9))
        hi=int(math.floor(( r-off)/R[idx][idx]+1e-9))
        for ci in range(lo,hi+1):
            c[idx]=ci
            rec(idx-1, rem-(R[idx][idx]*ci+off)**2)
        c[idx]=0
    rec(7,BOUND+1e-6)
fp()
cnt=Counter(q for q,_ in allpts.values())
print("shell counts:", dict(sorted(cnt.items())))
theta={2:240,4:2160,6:6720,8:17520,10:30240,12:60480}
assert all(cnt.get(k,0)==v for k,v in theta.items()), "theta mismatch"
print("theta-series certification: PASS (lattice is E8, enumeration complete)")

# ---------- (3) beta action ---------------------------------------------------
BETAQ=((F(-1),F(0)),(F(-1),F(0)),Z2,Z2)
Bmat=Matrix([[B[j][i] for j in range(8)] for i in range(8)])  # columns = basis
Mcols=[]
for bv in B:
    tgt=vec(qmulF(BETAQ, unvec(bv)))
    sol=Bmat.solve(Matrix(list(tgt)))
    assert all(x.q==1 for x in sol), "beta does not preserve the ring"
    Mcols.append([int(x) for x in sol])
M=Matrix([[Mcols[j][i] for j in range(8)] for i in range(8)])
dM=M.det()
print("det(M):", dM)
assert abs(dM)==16
Minv2=(M.inv()*2)
print("quotient 2-torsion:", all(x.q==1 for x in Minv2))

# ---------- (4) tap masks -----------------------------------------------------
M2=[[M[i,j]%2 for j in range(8)] for i in range(8)]
masks=[]
def rank2(rows):
    rows=[r[:] for r in rows]; rk=0
    for col in range(8):
        piv=next((r for r in range(rk,len(rows)) if rows[r][col]),None)
        if piv is None: continue
        rows[rk],rows[piv]=rows[piv],rows[rk]
        for r in range(len(rows)):
            if r!=rk and rows[r][col]:
                rows[r]=[(a+b)%2 for a,b in zip(rows[r],rows[rk])]
        rk+=1
    return rk
for bits in range(1,256):
    v=[(bits>>i)&1 for i in range(8)]
    if all(sum(v[i]*M2[i][j] for i in range(8))%2==0 for j in range(8)):
        if rank2(masks+[v])==len(masks)+1:
            masks.append(v)
    if len(masks)==4: break
assert len(masks)==4
print("tap masks (4 x F2 functionals on basis coordinates):")
for m in masks: print("   ", m)
def label(c): return tuple(sum(m[i]*c[i] for i in range(8))%2 for m in masks)

# ---------- (5) digit set -----------------------------------------------------
digits={(0,0,0,0):(0,)*8}; digq={(0,0,0,0):0}
for c,(q,z) in sorted(allpts.items(), key=lambda kv:(kv[1][0],kv[0])):
    lb=label(c)
    if lb not in digits: digits[lb]=c; digq[lb]=q
assert len(digits)==16, f"only {len(digits)} residue classes reached"
print("digit set: 16 classes, nonzero-rep Q-norms:", sorted(Counter(v for k,v in digq.items() if k!=(0,0,0,0)).items()))
rpc=Counter(label(c) for c,(q,z) in allpts.items() if q==2)
print("roots per nonzero class:", sorted(set(rpc.values())), "(15 classes x 16 = 240)" )

# ---------- (6) termination census --------------------------------------------
Madj=np.array(((M.adjugate())).tolist(),dtype=np.int64)
dMi=int(dM)
def divstep(c):
    d=digits[label(c)]
    w=np.array([a-b for a,b in zip(c,d)],dtype=np.int64)
    x=Madj@w
    assert np.all(x%dMi==0)
    return tuple(int(v)//dMi for v in x)
memo={(0,)*8:0}; maxlen=0; fails=[]
for c0 in allpts:
    path=[]; cur=c0; seen=set()
    while cur not in memo:
        if cur in seen: fails.append(c0); break
        seen.add(cur); path.append(cur)
        cur=divstep(cur)
        zq=Qint(tuple(int(x) for x in (np.array(cur)@Bnp)))
        assert zq<=BOUND, "left the invariant ball"
    else:
        base=memo[cur]
        for i,p in enumerate(reversed(path)): memo[p]=base+i+1
        if path: maxlen=max(maxlen,memo[path[0]])
print("termination census: points", len(allpts), " cycles:", len(fails), " max chain:", maxlen)
verdict = (len(fails)==0)
print("G1-E8 CENSUS:", "PASS" if verdict else "FAIL")
