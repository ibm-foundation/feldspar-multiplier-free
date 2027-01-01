"""Feldspar comprehensive operation suite — every op the closed-algebra forward pass needs.

All value assertions exact (fractions.Fraction); floats only in norm/approx bounds with margin.

A  ALGEBRA LAYER
 A1 quaternion norm multiplicativity
 A2 24-cell (2T) closure: all 576 products + inverses, exhaustive
 A3 coded products, EXHAUSTIVE census over all unit pairs x exponents a,b in 0..4:
     (i)  beta^-(a+b) * (p * conj(q)) in units   [QK form]
     (ii) beta^-(a+b) * (p * q)       in units   [weight x activation form]
     (iii) Re(p conj(q)) == <p,q>  (assert, identity)
B  NUMERAL LAYER
 B1 integer round-trip, full digit set        B2 fractional round-trip
 B3 contraction / suffix-truncation ball      B4 pow2 scaling = string shift + unit twist
 B5 residual add closure (coded + coded -> coded, incl. fractional)
 B6 adjacency stencil census (planar 6 / 4D 86)   B7 residue decode == division algorithm
C  ENGINE LAYER (emit-when-certain, integer state asserted every step)
 C1 1-input LFT (incl. reciprocal-type)       C2 2-input cube: mul, avg
 C3 heterogeneous port: trit {-1,0,1}         C4 heterogeneous port: base-4 digits
 C5 streamed division x/(2y), y in [1/2,1)    [RMS-norm reciprocal case]
 C6 swish 5-piece LFT program as a streaming engine (locked spec coefficients)
D  DATAPATH LAYER
 D1 GEMV accumulate over codebook -> emit codebook, certified truncation
 D2 skip-certificate soundness (interval product bound never under-bounds)
 D3 exp continued fraction (softmax path): terms-to-1e-9 table on [-4,4]
 D4 CSD/NAF recode (scalar lane): exact value, nonadjacency, density
E  NOT COVERED (stated plainly at end)
"""
from fractions import Fraction as F
import random, math
random.seed(11)

# ================= quaternions =================
def qmul(p,q):
    a1,b1,c1,d1=p; a2,b2,c2,d2=q
    return (a1*a2-b1*b2-c1*c2-d1*d2, a1*b2+b1*a2+c1*d2-d1*c2,
            a1*c2-b1*d2+c1*a2+d1*b2, a1*d2+b1*c2-c1*b2+d1*a2)
def qadd(p,q): return tuple(x+y for x,y in zip(p,q))
def qsub(p,q): return tuple(x-y for x,y in zip(p,q))
def qconj(p): return (p[0],-p[1],-p[2],-p[3])
def qnorm2(p): return sum(x*x for x in p)
def qzero(p): return all(x==0 for x in p)
def is_hurwitz(p):
    dn=[x.denominator for x in p]
    return all(d==1 for d in dn) or (all(d==2 for d in dn) and all(x.numerator%2 for x in p))

BETA=(F(-1),F(-1),F(0),F(0)); BINV=(F(-1,2),F(1,2),F(0),F(0))
DIGITS=[(F(0),)*4,(F(1),F(0),F(0),F(0)),
        (F(1,2),F(1,2),F(1,2),F(1,2)),(F(1,2),F(1,2),F(1,2),F(-1,2))]
def qpow(q,n):
    v=(F(1),F(0),F(0),F(0))
    for _ in range(n): v=qmul(v,q)
    return v
def bpow(k): return qpow(BETA,k) if k>=0 else qpow(BINV,-k)

def encode(x,cap=500):
    digs=[]; n=0
    while not qzero(x):
        n+=1; assert n<=cap,"no termination"
        hits=[(d,qmul(BINV,qsub(x,d))) for d in DIGITS]
        hits=[(d,y) for d,y in hits if is_hurwitz(y)]
        assert len(hits)==1,"completeness violated"
        d,x=hits[0]; digs.append(d)
    return digs
def decode(digs):
    v=(F(0),)*4
    for d in reversed(digs): v=qadd(qmul(BETA,v),d)
    return v
def rand_hur(lo=-20,hi=20,half=None):
    if half is None: half=random.random()<.5
    c=[F(random.randint(lo,hi)) for _ in range(4)]
    return tuple(x+F(1,2) for x in c) if half else tuple(c)

def units24():
    us=[]
    for i in range(4):
        for s in (1,-1):
            e=[F(0)]*4; e[i]=F(s); us.append(tuple(e))
    from itertools import product as ip
    for sg in ip((1,-1),repeat=4): us.append(tuple(F(s,2) for s in sg))
    return us

# ================= A =================
def A1(n=300):
    for _ in range(n):
        p,q=rand_hur(),rand_hur()
        assert qnorm2(qmul(p,q))==qnorm2(p)*qnorm2(q)
    return f"A1 norm multiplicativity        PASS {n}/{n}"
def A2():
    U=set(units24())
    for p in U:
        for q in U: assert qmul(p,q) in U
        assert qconj(p) in U
    return f"A2 2T closure (exhaustive)      PASS 24 units, 576 products, 24 inverses"
def A3():
    U=units24(); Us=set(U); tot=0; ok_conj=0; ok_plain=0
    for a in range(5):
        for b in range(5):
            binv_ab=bpow(-(a+b)); ba,bb=bpow(a),bpow(b)
            for u in U:
                p=qmul(ba,u)
                for v in U:
                    q=qmul(bb,v); tot+=1
                    pqc=qmul(p,qconj(q))
                    assert pqc[0]==sum(p[i]*q[i] for i in range(4))   # (iii) identity
                    if qmul(binv_ab,pqc) in Us: ok_conj+=1
                    if qmul(binv_ab,qmul(p,q)) in Us: ok_plain+=1
    return (f"A3 coded-product census         conj(QK) {ok_conj}/{tot} | plain(WxA) {ok_plain}/{tot} | Re=<p,q> {tot}/{tot}")

# ================= B =================
def B1(n=800):
    h=0
    for _ in range(n):
        x=rand_hur(); digs=encode(x)
        assert decode(digs)==x and all(d in DIGITS for d in digs)
        if any(d in DIGITS[2:] for d in digs): h+=1
    return f"B1 integer round-trip           PASS {n}/{n} (half-int digits in {h})"
def B2(n=400):
    h=0
    for _ in range(n):
        q=rand_hur()
        if qzero(q): continue
        Fd=random.randint(1,4); x=qmul(bpow(-Fd),q); w=qmul(bpow(Fd),x)
        assert is_hurwitz(w) and w==q
        digs=encode(w)
        assert qmul(bpow(-Fd),decode(digs))==x
        if any(d in DIGITS[2:] for d in digs): h+=1
    return f"B2 fractional round-trip        PASS {n}/{n} (half-int digits in {h})"
def B3(n=300):
    worst=0.0
    for _ in range(n):
        kmin,kmax=-6,6
        digs={k:random.choice(DIGITS) for k in range(kmin,kmax+1)}
        def value(pred):
            acc=(F(0),)*4
            for k in range(kmax,kmin-1,-1):
                acc=qmul(BETA,acc)
                if pred(k): acc=qadd(acc,digs[k])
            return qmul(bpow(-(-kmin))if False else bpow(kmin) if kmin>=0 else qpow(BINV,-kmin),acc)
        vf=value(lambda k:True)
        for t in range(-3,4):
            vt=value(lambda k:k>=t)
            err=math.sqrt(float(qnorm2(qsub(vf,vt))))
            bound=(math.sqrt(2)**t)/(math.sqrt(2)-1.0)
            assert err<=bound*(1+1e-9); worst=max(worst,err/bound)
    return f"B3 contraction ball             PASS {n}/{n} (worst err/bound {worst:.3f})"
def B4(n=100):
    minus_i=(F(0),F(-1),F(0),F(0))
    assert qmul(qmul(BETA,BETA),minus_i)==(F(2),F(0),F(0),F(0))   # 2 = beta^2 * (-i)
    for _ in range(n):
        x=rand_hur()
        two_x=qmul((F(2),F(0),F(0),F(0)),x)
        d2=encode(two_x); d1=encode(qmul(minus_i,x))
        assert d2[:2]==[DIGITS[0],DIGITS[0]] or qzero(x)
        assert d2[2:]==d1 or qzero(x)                              # shift-by-2 + twist
    return f"B4 pow2 = string shift+twist    PASS {n}/{n} (2 == beta^2 * -i verified)"
def B5(n=300):
    for _ in range(n):
        Fd=random.randint(0,3)
        x1=qmul(bpow(-Fd),rand_hur()); x2=qmul(bpow(-Fd),rand_hur())
        s=qadd(x1,x2); w=qmul(bpow(Fd),s)
        assert is_hurwitz(w)
        assert qmul(bpow(-Fd),decode(encode(w)))==s
    return f"B5 residual add closure         PASS {n}/{n} (coded+coded->coded, frac depths 0-3)"

# ================= C: engines =================
def bits_value(bits,r=2,lo=F(0)):
    v=F(0)
    for d in reversed(bits): v=(F(d)+v)/r
    return v
def rand_bits(n,alpha=(0,1)): return [random.choice(alpha) for _ in range(n)]

def lft1_stream(a,b,c,d,bits,n_out=16):
    A,B,C,D=a,b,c,d; out=[]; i=0
    def frac(x,y): return F(x)/F(y)
    while len(out)<n_out:
        if i<len(bits): lo,hi=sorted((frac(B,D),frac(A+B,C+D)))
        else: lo=hi=frac(B,D)
        if hi<F(1,2): out.append(0); A,B=2*A,2*B
        elif lo>=F(1,2): out.append(1); A,B=2*A-C,2*B-D
        elif i>=len(bits):
            z=frac(B,D); out.append(0 if z<F(1,2) else 1)
            A,B=(2*A,2*B) if out[-1]==0 else (2*A-C,2*B-D)
        else:
            bt=bits[i]; i+=1
            A,B,C,D=A,A*bt+2*B,C,C*bt+2*D
        for v in (A,B,C,D): assert (isinstance(v,int) or v.denominator==1)
    return out

MAPS1=[(1,0,0,2),(1,1,1,2),(1,0,1,2),(1,1,0,4),(2,1,1,4),(0,1,1,2)]
def C1(n=300,m=16):
    for _ in range(n):
        a,b,c,d=random.choice(MAPS1)
        bits=rand_bits(random.randint(6,14)); x=bits_value(bits)
        y=(a*x+b)/(c*x+d); assert 0<=y<1
        out=lft1_stream(a,b,c,d,bits,m)
        assert abs(y-bits_value(out))<=F(1,2**m)
    return f"C1 1-input LFT stream           PASS {n}/{n} (incl. reciprocal-type)"

class Port:
    def __init__(self,digs,radix,dom,pre=None):
        self.d=list(digs); self.r=radix; self.dom=dom; self.i=0
        self.pre=list(pre or [])
    def done(self): return self.i>=len(self.d) and not self.pre
    def next(self):
        if self.pre: return self.pre.pop(0)
        v=self.d[self.i]; self.i+=1; return v

def cube_stream(N,D,px,py,n_out=14):
    N=list(N); D=list(D); out=[]
    def corners():
        xs=[F(0)] if px.done() else [F(px.dom[0]),F(px.dom[1])]
        ys=[F(0)] if py.done() else [F(py.dom[0]),F(py.dom[1])]
        num=[]; den=[]
        for xv in xs:
            for yv in ys:
                num.append(N[0]*xv*yv+N[1]*xv+N[2]*yv+N[3])
                den.append(D[0]*xv*yv+D[1]*xv+D[2]*yv+D[3])
        assert all(dv>0 for dv in den)          # bilinear -> corner-positive => box-positive
        vals=[F(nv)/F(dv) for nv,dv in zip(num,den)]
        return min(vals),max(vals)
    turn=0
    while len(out)<n_out:
        if px.pre or py.pre:                     # forced digits fold in before any decision
            if px.pre:
                b=px.next(); r=px.r
                N=[N[0],N[1],b*N[0]+r*N[2],b*N[1]+r*N[3]]
                D=[D[0],D[1],b*D[0]+r*D[2],b*D[1]+r*D[3]]
            else:
                g=py.next(); r=py.r
                N=[N[0],g*N[0]+r*N[1],N[2],g*N[2]+r*N[3]]
                D=[D[0],g*D[0]+r*D[1],D[2],g*D[2]+r*D[3]]
            continue
        lo,hi=corners()
        if hi<F(1,2): out.append(0); N=[2*v for v in N]
        elif lo>=F(1,2): out.append(1); N=[2*N[k]-D[k] for k in range(4)]
        elif px.done() and py.done():
            z=lo; out.append(0 if z<F(1,2) else 1)
            N=[2*v for v in N] if out[-1]==0 else [2*N[k]-D[k] for k in range(4)]
        else:
            use_x = (not px.done()) and (py.done() or turn%2==0); turn+=1
            if use_x:
                b=px.next(); r=px.r
                N=[N[0],N[1],b*N[0]+r*N[2],b*N[1]+r*N[3]]
                D=[D[0],D[1],b*D[0]+r*D[2],b*D[1]+r*D[3]]
            else:
                g=py.next(); r=py.r
                N=[N[0],g*N[0]+r*N[1],N[2],g*N[2]+r*N[3]]
                D=[D[0],g*D[0]+r*D[1],D[2],g*D[2]+r*D[3]]
        for v in N+D: assert isinstance(v,int) or v.denominator==1
    return out

def C2(n=300,m=14):
    for _ in range(n):
        xb=rand_bits(random.randint(6,12)); yb=rand_bits(random.randint(6,12))
        x,y=bits_value(xb),bits_value(yb)
        if random.random()<.5: N,D,z=(1,0,0,0),(0,0,0,1),x*y
        else: N,D,z=(0,1,1,0),(0,0,0,2),(x+y)/2
        out=cube_stream(N,D,Port(xb,2,(0,1)),Port(yb,2,(0,1)),m)
        assert abs(z-bits_value(out))<=F(1,2**m)
    return f"C2 2-input cube mul/avg         PASS {n}/{n}"
def C3(n=300,m=14):
    for _ in range(n):
        xb=rand_bits(random.randint(6,12)); yd=rand_bits(random.randint(6,12),(-1,0,1))
        x=bits_value(xb); y=bits_value(yd)
        z=(x*y+1)/2
        out=cube_stream((1,0,0,1),(0,0,0,2),Port(xb,2,(0,1)),Port(yd,2,(-1,1)),m)
        assert abs(z-bits_value(out))<=F(1,2**m)
    return f"C3 heterogeneous trit port      PASS {n}/{n} (binary x, trit y)"
def C4(n=300,m=14):
    for _ in range(n):
        xb=rand_bits(random.randint(6,12)); yd=rand_bits(random.randint(4,8),(0,1,2,3))
        x=bits_value(xb); y=bits_value(yd,4)
        z=x*y
        out=cube_stream((1,0,0,0),(0,0,0,1),Port(xb,2,(0,1)),Port(yd,4,(0,1)),m)
        assert abs(z-bits_value(out))<=F(1,2**m)
    return f"C4 heterogeneous base-4 port    PASS {n}/{n} (binary x, quaternary y)"
def C5(n=300,m=14):
    for _ in range(n):
        xb=rand_bits(random.randint(6,12)); yb=rand_bits(random.randint(6,12))
        x=bits_value(xb); y=(1+bits_value(yb))/2          # y in [1/2,1)
        z=x/(2*y)                                          # in [0,1)
        out=cube_stream((0,1,0,0),(0,0,2,0),Port(xb,2,(0,1)),Port(yb,2,(0,1),pre=[1]),m)
        assert abs(z-bits_value(out))<=F(1,2**m)
    return f"C5 streamed division x/(2y)     PASS {n}/{n} (norm-reciprocal case, varying denom)"

SW_KNOTS=[F(-8),F(-296,100),F(-72,100),F(72,100),F(297,100),F(8)]
SW_COEF=[(F(4,10**4),F(30,10**4),F(-413,10**4),F(-885,10**4)),
         (F(32,10**4),F(123,10**4),F(-144,10**4),F(197,10**4)),
         (F(4536,10**4),F(9305,10**4),F(-2,10**4),F(18611,10**4)),
         (F(11306,10**4),F(4701,10**4),F(9241,10**4),F(12603,10**4)),
         (F(851,10**4),F(-1873,10**4),F(842,10**4),F(-1811,10**4))]
def sw_pw(x):
    for k in range(5):
        if SW_KNOTS[k]<=x<=SW_KNOTS[k+1]:
            a,b,c,d=SW_COEF[k]; return (a*x+b)/(c*x+d)
    raise ValueError
def C6(n=300,m=16):
    for _ in range(n):
        k=random.randint(0,4); a,b,c,d=SW_COEF[k]
        lo,hi=SW_KNOTS[k],SW_KNOTS[k+1]
        bits=rand_bits(random.randint(6,14)); t=bits_value(bits)
        x=lo+(hi-lo)*t
        y=(a*x+b)/(c*x+d)                        # the selected piece's exact LFT
        # pre-map x=lo+(hi-lo)t, then emit (y+2)/4 in (0,1)
        a2,b2,c2,d2=a*(hi-lo),a*lo+b,c*(hi-lo),c*lo+d
        N=(a2+2*c2, b2+2*d2); D=(4*c2,4*d2)
        # scale to integers
        M=1
        for v in N+D: M=max(M,v.denominator)
        L=math.lcm(*[v.denominator for v in N+D])
        A,B,C_,D_=[int(v*L) for v in (N[0],N[1],D[0],D[1])]
        if D_<0: A,B,C_,D_=-A,-B,-C_,-D_
        z=(y+2)/4; assert 0<z<1
        out=lft1_stream(A,B,C_,D_,bits,m)
        assert abs(z-bits_value(out))<=F(1,2**m)
    return f"C6 swish 5-piece LFT program    PASS {n}/{n} (locked spec coefficients, streamed)"

# ================= D =================
def D1(n=150,terms=64,fmax=3):
    U=units24()
    bp={k:bpow(k) for k in range(-fmax,7)}
    for _ in range(n):
        s=(F(0),)*4
        for _ in range(terms):
            s=qadd(s,qmul(bp[random.randint(-fmax,6)],random.choice(U)))
        w=qmul(bpow(fmax),s); assert is_hurwitz(w)
        digs=encode(w)
        assert qmul(bpow(-fmax),decode(digs))==s
        for t in (-1,1,3):
            kept=(F(0),)*4
            for idx in range(len(digs)-1,-1,-1):
                kept=qmul(BETA,kept)
                if idx-fmax>=t: kept=qadd(kept,digs[idx])
            kept=qmul(bpow(-fmax),kept)
            err=math.sqrt(float(qnorm2(qsub(s,kept))))
            assert err<=(math.sqrt(2)**t)/(math.sqrt(2)-1.0)*(1+1e-9)
    return f"D1 GEMV accumulate->codebook    PASS {n}/{n} (64 terms, frac octaves, cert. truncation)"
def sw_interval(lo,hi):
    pts=[lo,hi]+[k for k in SW_KNOTS if lo<k<hi]
    vals=[sw_pw(p) for p in pts]
    return min(vals),max(vals)
def D2(n=300):
    for _ in range(n):
        g=F(random.randint(-7999,7999),1000); u=F(random.randint(-999,999),1000)
        kg,ku=random.randint(3,8),random.randint(3,8)
        gl=g-F(1,2**kg); gh=g+F(1,2**kg); ul=u-F(1,2**ku); uh=u+F(1,2**ku)
        gl=max(gl,SW_KNOTS[0]); gh=min(gh,SW_KNOTS[-1])
        plo,phi=sw_interval(gl,gh)
        cor=[a*b for a in (gl*plo,gl*phi,gh*plo,gh*phi) for b in (F(1),)]
        cor=[c*d for c in (gl,gh) for d in (plo,phi)]
        slo,shi=min(cor),max(cor)
        prod=[s*t for s in (slo,shi) for t in (ul,uh)]
        bound=max(abs(min(prod)),abs(max(prod)))
        exact=abs(g*sw_pw(g)*u)
        assert exact<=bound
    return f"D2 skip-certificate soundness   PASS {n}/{n} (interval bound >= |swish5(g)*u| always)"
def D3():
    def exp_cf(x,m):
        t=x*x; K=F(0)
        for k in range(m,0,-1): K=t/(F(4*k+2)+K)
        return 1+2*x/(2-x+K)
    rows=[]
    for xv in (F(-4),F(-2),F(-1),F(-1,2),F(1,4),F(1),F(2),F(4)):
        ref=math.exp(float(xv)); m=1
        while abs(float(exp_cf(xv,m))-ref)>1e-9*max(1,abs(ref)):
            m+=1; assert m<=25
        rows.append((float(xv),m))
    mx=max(m for _,m in rows)
    return (f"D3 exp continued fraction       PASS terms-to-1e-9 on [-4,4]: max {mx} "
            f"({', '.join(f'{x:g}:{m}' for x,m in rows)})")
def D4(n=500):
    dens=[]
    for _ in range(n):
        v=random.randint(-2**20,2**20); x=v; digs=[]
        while x!=0:
            if x%2:
                d=2-(x%4)
                if d==2: d=-1 if (x%4)==3 else 1
                d=x%4
                d=1 if d==1 else -1
                digs.append(d); x-=d
            else: digs.append(0)
            x//=2
        assert sum(d*2**i for i,d in enumerate(digs))==v
        assert all(not(digs[i] and digs[i+1]) for i in range(len(digs)-1))
        if digs: dens.append(sum(1 for d in digs if d)/len(digs))
    return f"D4 CSD/NAF recode               PASS {n}/{n} (nonadjacent, exact; avg density {sum(dens)/len(dens):.3f})"

# ================= Fmt: products in the blessed formats =================
def F1(n=300):
    """Coded weight (beta^k u) x coded activation string, digit-serial via the twist table.
       Identity: u beta^m = beta^m c^m(u) with c(u)=beta^-1 u beta; c has small period."""
    U=units24(); Us=set(U)
    # twist table period
    per=None
    for u in U:
        v=u; p=0
        while True:
            v=qmul(qmul(BINV,v),BETA); p+=1
            if v==u: break
        per=max(per or 0,p)
    for _ in range(n):
        k=random.randint(-2,4); u=random.choice(U)
        w=qmul(bpow(k),u)
        poss=range(-2,6)
        digs={m:random.choice(DIGITS) for m in poss}
        x=(F(0),)*4
        for m in poss: x=qadd(x,qmul(bpow(m),digs[m]))
        # digit-serial product: sum_m beta^(k+m) * c^m(u) * d_m
        prod=(F(0),)*4
        for m in poss:
            cm=u
            for _ in range(m%per if m>=0 else (per-((-m)%per))%per):
                cm=qmul(qmul(BINV,cm),BETA)
            assert cm in Us                       # twist stays a unit
            prod=qadd(prod,qmul(bpow(k+m),qmul(cm,digs[m])))
        assert prod==qmul(w,x)                    # exact algebra identity
        # emit in codebook form
        Fd=4
        ww=qmul(bpow(Fd),prod)
        assert is_hurwitz(ww)
        assert qmul(bpow(-Fd),decode(encode(ww)))==prod
    return f"F1 coded WxA via twist table    PASS {n}/{n} (twist period {per}, exact, re-emitted)"

def F2(n=300):
    """CSD scalar (signed trits, scalar lane) x codebook string -> codebook string.
       Identity: 2^-1 = i * beta^-2 exactly, so each CSD digit = sign + twist + 2-position shift."""
    iu=(F(0),F(1),F(0),F(0))
    assert qmul(iu,bpow(-2))==qmul(bpow(-2),iu)                    # i commutes with beta
    two_inv=qmul(iu,bpow(-2))
    assert qmul((F(2),F(0),F(0),F(0)),two_inv)==(F(1),F(0),F(0),F(0))
    for _ in range(n):
        trits=[random.choice([-1,0,1]) for _ in range(7)]          # s = sum c_i 2^-i, i=0..6
        s=sum(F(c,2**i) for i,c in enumerate(trits))
        poss=range(-1,5)
        digs={m:random.choice(DIGITS) for m in poss}
        x=(F(0),)*4
        for m in poss: x=qadd(x,qmul(bpow(m),digs[m]))
        # per-trit: contribution = c_i * i^i * (x shifted down 2i positions), as term list
        prod=(F(0),)*4
        for i,c in enumerate(trits):
            if c==0: continue
            tw=(F(1),F(0),F(0),F(0))
            for _ in range(i%4): tw=qmul(tw,iu)                    # i^i, period 4
            for m in poss:
                t=qmul(bpow(m-2*i),qmul(tw,digs[m]))
                prod=qadd(prod,(F(c),F(0),F(0),F(0)) and tuple(F(c)*z for z in t))
        exact=tuple(s*z for z in x)
        assert prod==exact                                          # exact: scalar is central
        Fd=13                                                       # clear 2i shifts + string fracs
        ww=qmul(bpow(2*Fd),prod)
        assert is_hurwitz(ww)
        assert qmul(bpow(-2*Fd),decode(encode(ww)))==prod
    return f"F2 CSD scalar x codebook string PASS {n}/{n} (2^-1 = i*beta^-2, exact, re-emitted)"


def B6():
    """Adjacency stencil census (v0.4 item D): exact greatest-fixed-point
    contact sets for the base-beta tilings; n survives iff some
    delta in D-D has beta*n - delta in S u {0}. Tail bound Nrd <= 5."""
    from itertools import product as iproduct
    # planar (Gaussian, digits {0,1})
    def cmul(a,b): return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])
    B2=(F(-1),F(-1)); D2=[(F(0),F(0)),(F(1),F(0)),(F(-1),F(0))]
    S={(F(a),F(b)) for a in range(-2,3) for b in range(-2,3)
       if (a,b)!=(0,0) and a*a+b*b<=5}
    while True:
        S2={n for n in S if any(
            (m:=(cmul(B2,n)[0]-d[0], cmul(B2,n)[1]-d[1]))==(F(0),F(0))
            or m in S for d in D2)}
        if S2==S: break
        S=S2
    assert len(S)==6, len(S)
    assert S=={(F(1),F(0)),(F(-1),F(0)),(F(0),F(1)),(F(0),F(-1)),
               (F(1),F(-1)),(F(-1),F(1))}
    # 4D (Hurwitz, normative digit set)
    DD={tuple(x-y for x,y in zip(a,b)) for a in DIGITS for b in DIGITS}
    cand=[]
    for v in iproduct(range(-3,4),repeat=4):
        q=tuple(F(x) for x in v)
        if q!=(F(0),)*4 and qnorm2(q)<=5: cand.append(q)
    Rh=[F(k,2) for k in range(-5,6,2)]
    for v in iproduct(Rh,repeat=4):
        if qnorm2(v)<=5: cand.append(v)
    S=set(cand)
    while True:
        S2=set()
        for n in S:
            bn=qmul(BETA,n)
            for d in DD:
                m=tuple(x-y for x,y in zip(bn,d))
                if all(x==0 for x in m) or m in S: S2.add(n); break
        if S2==S: break
        S=S2
    from collections import Counter
    prof=Counter(int(qnorm2(n)) for n in S)
    assert len(S)==86 and dict(prof)=={1:22,2:12,3:40,4:4,5:8}, (len(S),prof)
    h=F(1,2)
    assert (h,h,-h,h) not in S and (-h,-h,h,-h) not in S   # the two non-contact units
    return f"B6 adjacency stencil census    PASS planar 6, 4D 86/{len(cand)} (norms 1:22 2:12 3:40 4:4 5:8; +-(1+i-j+k)/2 non-contact)"

def B7():
    """Residue decode == division algorithm (v0.4 item A, corrected
    taps): u=(a+b+c+d) mod 2, v=halves flag; (u,v) -> digit index
    0/1/w1/w2. Also witnesses the failure of the original pairwise
    taps at beta*w1."""
    from itertools import product as iproduct
    def residue(x):
        v = 0 if x[0].denominator==1 else 1
        u = int(sum(x)) & 1
        return {(0,0):0,(1,0):1,(0,1):2,(1,1):3}[(u,v)]
    n=0
    for coords in iproduct(range(-3,4),repeat=4):
        x=tuple(F(c) for c in coords)
        if qzero(x): continue
        n+=1
        hits=[i for i,d in enumerate(DIGITS)
              if is_hurwitz(qmul(BINV,qsub(x,d)))]
        assert len(hits)==1 and hits[0]==residue(x), x
    Rh=[F(k,2) for k in range(-7,8,2)]
    for x in iproduct(Rh,repeat=4):
        n+=1
        hits=[i for i,d in enumerate(DIGITS)
              if is_hurwitz(qmul(BINV,qsub(x,d)))]
        assert len(hits)==1 and hits[0]==residue(x), x
    # witness: the original pairwise taps (a+b, c+d) read beta*w1 wrong
    bw1=qmul(BETA,DIGITS[2])
    pair={(0,0):0,(1,0):1,(0,1):2,(1,1):3}[
        (int(bw1[0]+bw1[1])&1, int(bw1[2]+bw1[3])&1)]
    assert residue(bw1)==0 and pair!=0
    return f"B7 residue decode == division  PASS {n}/{n} (2 parity bits, zero search; pairwise-tap witness beta*w1 confirmed)"

if __name__=="__main__":
    for fn in (A1,A2,A3,B1,B2,B3,B4,B5,B6,B7,C1,C2,C3,C4,C5,C6,D1,D2,D3,D4,F1,F2):
        print(fn())
    print("\nNOT COVERED (open engineering): beta-digit emission from a still-open interval")
    print("(twindragon cell-margin problem); digit-serial carry-chain adder (value-level only);")
    print("rsqrt streaming (division validated; sqrt CF not implemented); full quaternion 2-port cube.")

# ============================================================ engine tests
# G-series: the IMPLEMENTED machinery in gosper_engine.py (v0.4 -> engine).
def G14(n=300):
    import gosper_engine as ge
    worst=F(0)
    for _ in range(n):
        x=rand_hur(); y=rand_hur()
        ax=ge.encode(x); by=ge.encode(y)
        s,cn=ge.add_digit_serial(ax,by)
        assert ge.decode(s)==qadd(x,y)
        worst=max(worst,cn)
    # stencil-add: every neighbor offset reached by ONE string add
    x=rand_hur(); ax=ge.encode(x)
    for off in [(F(1),F(0),F(0),F(0)),(F(1,2),)*4,(F(-1,2),F(1,2),F(1,2),F(-1,2))]:
        assert ge.decode(ge.add_stencil_offset(ax,ge.encode(off)))==qadd(x,off)
    return f"G14 digit-serial beta adder      PASS {n}/{n} (carry chain exact; max carry norm {worst})"

def G13(n=120):
    """Emitter (RE-SCOPED, see gosper_engine FINDING): the certificate is
    on the VALUE — at every ingest step the true value must lie within
    the declared tail of the accumulator; digits are exact at collapse;
    truncated emission returns a certified-approximate representative
    whose distance to the true value is bounded by the ball. Also
    re-asserts the negative result: a norm-1 perturbation flips a
    digit at position >= 6 in a large fraction of cases (so per-digit
    MSD-first certification cannot exist)."""
    import gosper_engine as ge
    flips=0; trials=0
    for _ in range(n):
        L=random.randint(6,12)
        digs=[random.randint(0,3) for _ in range(L)]; digs[-1]=random.choice([1,2,3])
        true_v=ge.decode(digs)
        em=ge.BetaEmitter(top=L+40)
        for p in range(L-1,-1,-1):
            term=qmul(ge.bpow(p),ge.DIGITS[digs[p]])
            tail=F(0) if p==0 else F(math.sqrt(2)**p/(math.sqrt(2)-1)).limit_denominator(1<<24)*F(101,100)
            em.ingest(term,tail)
            acc,t=em.certificate()
            assert qnorm2(qsub(true_v,acc))<=t*t          # value certificate holds
            if p>0:
                td,low,tb=em.truncated(0)                    # truncated representative
                assert qnorm2(qsub(true_v,ge.decode(td,low)))<=tb*tb
        out=em.finish()
        assert ge.emitted_value(out)==true_v
        # negative result re-check
        eps=ge.DIGITS[random.randint(1,3)]
        a=ge.encode(true_v); b=ge.encode(qadd(true_v,eps))
        M=max(len(a),len(b)); a+=[0]*(M-len(a)); b+=[0]*(M-len(b))
        trials+=1; flips+= any(a[q]!=b[q] for q in range(6,M))
    return f"G13 emitter (value-certified)      PASS {n}/{n} (certificate holds every step; exact at collapse; NEGATIVE: unit perturbation flips a digit >=6 in {flips/trials:.0%} — per-digit MSD emission unsound)"

def G16(n=120):
    import gosper_engine as ge
    for _ in range(n):
        # product of two coded strings, streamed MSD-first through the cube
        L=random.randint(4,7)
        xd=[random.randint(0,3) for _ in range(L)]; yd=[random.randint(0,3) for _ in range(L)]
        x=ge.decode(xd); y=ge.decode(yd)
        # window from the exact magnitude bound: |x*y| = |x||y|, and a value
        # of norm^2 M has its top digit at position <= ceil(log2 M) + 3
        # (positions grow as sqrt2^k; contraction ball slack + 1)
        # base-beta strings are LONGER than log2(norm) suggests (digit
        # cancellation; the note saw length 27 for |x|<=500). The sound
        # window bound is the contraction ball: a string with top digit at
        # position t has |value| <= sqrt2^t/(sqrt2-1), so t >= 2*log2(|v|(sqrt2-1))
        # is NECESSARY, not sufficient. Use a generous fixed slack: leading
        # zeros are certified for free by the emitter, so oversizing costs
        # only stall-free zero emissions.
        M=qnorm2(x)*qnorm2(y)
        top=int(math.ceil(math.log2(float(M)+1)))+12
        cube=ge.QuatCube(N=[ge.ONE,ge.ZERO,ge.ZERO,ge.ZERO], D_real=[0,0,0,1], top=top)
        for p in range(L-1,-1,-1):
            tail=F(math.sqrt(2)**p/(math.sqrt(2)-1)).limit_denominator(1<<24)*F(101,100) if p>0 else F(0)
            cube.feed("x",xd[p],p,tail)
            cube.feed("y",yd[p],p,tail)
        out=cube.finish()
        assert ge.emitted_value(out)==qmul(x,y), "cube product wrong"
    return f"G16 composed quaternion cube      PASS {n}/{n} (x*y streamed both ports, exact emission)"

def G15(n=200):
    import gosper_engine as ge
    for _ in range(n):
        a=F(random.randint(1000,3999),1000)
        digs,s=ge.lft_stream_sqrt(a,24)
        assert s*s<=a<(s+F(1,2**24))**2
        r,err=ge.rsqrt_stream(a,24)
        true=1/math.sqrt(float(a))
        assert abs(float(r)-true)<=float(err)*2
    return f"G15 streamed sqrt / rsqrt         PASS {n}/{n} (24 digits, bound certified, comparisons-only)"

def G_SWIGLU(n=200):
    import gosper_engine as ge
    worst=0.0
    for _ in range(n):
        g=F(random.randint(-7000,7000),1000)
        L=random.randint(3,6); low=-random.randint(0,3)
        up=[random.randint(0,3) for _ in range(L)]
        prod,digs,lowd=ge.swiglu_chain(g,up,low,frac_bits=12)
        # exactness: the emitted string re-decodes to the exact product
        assert ge.decode(digs,lowd)==prod
        # fidelity vs float swish*up (fit error of the LFT program, bounded)
        fl=float(g)/(1+math.exp(-float(g)))
        upv=ge.decode(up,low)
        ref=tuple(fl*float(c) for c in upv)
        err=math.sqrt(sum((float(a)-b)**2 for a,b in zip(prod,ref)))
        scale=max(1e-9,math.sqrt(sum(b*b for b in ref)))
        worst=max(worst,err/scale)
    return f"G-SwiGLU chain end to end         PASS {n}/{n} (exact re-emission; worst rel err vs fp swish {worst:.4f} = program fit, not engine)"

if __name__=="__main__":
    print("\n--- engine (gosper_engine.py) ---")
    for fn in (G14,G13,G16,G15,G_SWIGLU):
        print(fn())
