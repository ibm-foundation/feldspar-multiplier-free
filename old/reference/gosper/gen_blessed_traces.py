"""Blessed-format example traces: coded WxA, CSD x codebook, QK block score."""
from fractions import Fraction as F
import sys, math
sys.path.insert(0,'/path/to/home')
from feldspar_ops_suite import (qmul,qadd,qconj,BETA,BINV,DIGITS,bpow,encode,decode,
                                units24,is_hurwitz,qnorm2)
def show(q):
    def s(x): return str(x) if x.denominator==1 else f"{x.numerator}/{x.denominator}"
    return "("+",".join(s(c) for c in q)+")"
codes={tuple(d):c for d,c in zip(DIGITS,["00","01","10","11"])}
names={tuple(DIGITS[0]):"0",tuple(DIGITS[1]):"1",tuple(DIGITS[2]):"w1",tuple(DIGITS[3]):"w2"}

print("="*72)
print("BE1: coded weight x coded activation, digit-serial via twist table")
print("="*72)
j=(F(0),F(0),F(1),F(0)); k=1
w=qmul(bpow(k),j)
print(f"w = beta^{k} * j = {show(w)}")
xd={0:DIGITS[1],1:DIGITS[2],2:DIGITS[0],3:DIGITS[1]}   # 1, w1, 0, 1
x=(F(0),)*4
for m,d in xd.items(): x=qadd(x,qmul(bpow(m),d))
print(f"x digits (pos 0..3): {[names[tuple(xd[m])] for m in range(4)]}  value {show(x)}")
print("twist table c^m(j), c(u)=beta^-1 u beta:")
cm=j
tab=[]
for m in range(4):
    tab.append(cm); print(f"  m={m}: c^{m}(j) = {show(cm)}")
    cm=qmul(qmul(BINV,cm),BETA)
prod=(F(0),)*4
print("per-digit terms  beta^(k+m) * c^m(j) * d_m :")
for m in range(4):
    t=qmul(bpow(k+m),qmul(tab[m],xd[m]))
    prod=qadd(prod,t)
    print(f"  m={m}: unit-mul {show(qmul(tab[m],xd[m]))} shift {k+m:+d}  term {show(t)}  running {show(prod)}")
print(f"exact w*x = {show(qmul(w,x))}   digit-serial == exact: {prod==qmul(w,x)}")
digs=encode(prod) if is_hurwitz(prod) else None
print(f"emit: product is in the order: {is_hurwitz(prod)}; string {[codes[tuple(d)] for d in digs]}")
print(f"decode check: {decode(digs)==prod}")

print()
print("="*72)
print("BE2: CSD scalar (scalar lane) x codebook string")
print("="*72)
iu=(F(0),F(1),F(0),F(0))
trits=[1,0,-1]                      # s = 1 - 1/4 = 3/4
s=sum(F(c,2**i) for i,c in enumerate(trits))
xd={-1:DIGITS[3],0:DIGITS[1],1:DIGITS[2]}   # w2 at frac position, 1, w1
x=(F(0),)*4
for m,d in xd.items(): x=qadd(x,qmul(bpow(m),d))
print(f"s = {s} (CSD trits {trits});  x digits (pos -1..1): "
      f"{[names[tuple(xd[m])] for m in (-1,0,1)]}  value {show(x)}")
print("identity: 2^-1 = i * beta^-2  ->  CSD digit c_i = sign x twist i^i x shift -2i")
prod=(F(0),)*4
for i,c in enumerate(trits):
    if c==0:
        print(f"  trit i={i}: 0 (skip)"); continue
    tw=(F(1),F(0),F(0),F(0))
    for _ in range(i%4): tw=qmul(tw,iu)
    contrib=(F(0),)*4
    for m,d in xd.items():
        contrib=qadd(contrib,tuple(F(c)*z for z in qmul(bpow(m-2*i),qmul(tw,d))))
    prod=qadd(prod,contrib)
    print(f"  trit i={i}: sign {c:+d}, twist i^{i}={show(tw)}, shift {-2*i}  "
          f"contrib {show(contrib)}  running {show(prod)}")
exact=tuple(s*z for z in x)
print(f"exact s*x = {show(exact)}   digit-serial == exact: {prod==exact}")
Fd=5
ww=qmul(bpow(Fd),prod)
print(f"clear denominators (F={Fd}): in order: {is_hurwitz(ww)}")
digs=encode(ww)
print(f"emitted string (positions -{Fd}..): {[codes[tuple(d)] for d in digs]}  "
      f"({len(digs)} digits); decode check {qmul(bpow(-Fd),decode(digs))==prod}")

print()
print("="*72)
print("BE3: QK block score, coded x coded")
print("="*72)
w1=DIGITS[2]
p=qmul(bpow(2),w1); q=qmul(bpow(1),iu)
pq=qmul(p,qconj(q))
core=qmul(bpow(-3),pq)
print(f"p = beta^2*w1 = {show(p)};  q = beta^1*i = {show(q)}")
print(f"p*conj(q) = {show(pq)};  beta^-(2+1)*(p conj q) = {show(core)}  unit: {core in [tuple(u) for u in units24()]}")
print(f"score Re(p conj q) = {pq[0]};  <p,q> = {sum(p[i]*q[i] for i in range(4))}  equal: {pq[0]==sum(p[i]*q[i] for i in range(4))}")
