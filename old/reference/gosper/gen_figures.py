"""Figures for the Gosper/Hurwitz design note v0.3."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from fractions import Fraction as F

plt.rcParams.update({"font.size": 9, "font.family": "serif"})

# ---------------- Figure 1: the Gosper cube ----------------
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.set_aspect("equal"); ax.axis("off")
# axonometric projection of unit cube
def P(x, y, z): return (x + 0.45*y, z + 0.28*y)
V = {}
for x in (0,1):
    for y in (0,1):
        for z in (0,1):
            V[(x,y,z)] = P(x,y,z)
edges = [((0,0,0),(1,0,0)),((0,1,0),(1,1,0)),((0,0,1),(1,0,1)),((0,1,1),(1,1,1)),
         ((0,0,0),(0,1,0)),((1,0,0),(1,1,0)),((0,0,1),(0,1,1)),((1,0,1),(1,1,1)),
         ((0,0,0),(0,0,1)),((1,0,0),(1,0,1)),((0,1,0),(0,1,1)),((1,1,0),(1,1,1))]
for a,b in edges:
    hidden = (a[1]==1 and b[1]==1) or (a==(0,1,0) or b==(0,1,0))
    ax.plot(*zip(V[a],V[b]), color="0.55" if not hidden else "0.8",
            lw=1.4 if not hidden else 1.0, ls="-" if not hidden else "--", zorder=1)
# vertex labels: z=1 top = numerator layer, z=0 bottom = denominator layer
# x-axis: coefficient contains x; y-axis: contains y
lab = {(1,1,1):r"$N_0\,(xy)$", (1,0,1):r"$N_1\,(x)$", (0,1,1):r"$N_2\,(y)$", (0,0,1):r"$N_3\,(1)$",
       (1,1,0):r"$D_0\,(xy)$", (1,0,0):r"$D_1\,(x)$", (0,1,0):r"$D_2\,(y)$", (0,0,0):r"$D_3\,(1)$"}
off = {(1,1,1):(6,5),(1,0,1):(6,-11),(0,1,1):(-4,7),(0,0,1):(-8,-12),
       (1,1,0):(7,3),(1,0,0):(6,-11),(0,1,0):(-6,6),(0,0,0):(-8,-12)}
for v,(px,py) in V.items():
    ax.plot(px,py,"o",ms=5,color="#1f4e9c",zorder=3)
    ax.annotate(lab[v], (px,py), textcoords="offset points", xytext=off[v], fontsize=8.5)
# three face-operation arrows
ax.add_patch(FancyArrowPatch(P(-0.16,0.5,0.5),P(1.14,0.5,0.5),arrowstyle="-|>",mutation_scale=14,color="#c23b22",lw=1.6,zorder=4))
ax.text(*np.add(P(0.5,0.5,0.5),(0.28,-0.30)),"ingest $x$ digit\n(mix along the $x$ axis)",color="#c23b22",ha="center",fontsize=8.5)
ax.add_patch(FancyArrowPatch(P(0.5,-0.22,0.55),P(0.5,1.22,0.55),arrowstyle="-|>",mutation_scale=14,color="#1d7a46",lw=1.6,zorder=4))
ax.text(*np.add(P(0.5,1.1,0.55),(0.52,0.06)),"ingest $y$ digit\n(mix along the $y$ axis)",color="#1d7a46",ha="center",fontsize=8.5)
ax.add_patch(FancyArrowPatch(P(-0.12,0.18,-0.16),P(-0.12,0.18,1.14),arrowstyle="-|>",mutation_scale=14,color="#6a3d9a",lw=1.6,zorder=4))
ax.text(*np.add(P(-0.12,0.1,0.5),(-0.13,0)),"emit $z$ digit\n(mix $N$ against $D$)",color="#6a3d9a",ha="right",fontsize=8.5)
ax.set_xlim(-1.15,1.85); ax.set_ylim(-0.5,1.75)
ax.set_title(r"The two-input engine: $z=\frac{N_0xy+N_1x+N_2y+N_3}{D_0xy+D_1x+D_2y+D_3}$ as Gosper's cube",fontsize=9.5)
fig.tight_layout(); fig.savefig("/path/to/home/fig_cube.pdf"); plt.close(fig)

# ---------------- Figure 2: certificate intuition ----------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.4, 3.5))
# left: emit-when-certain staircase from the validated binary-multiply trace
ivals = [(0,1,"ingest $x$:1"),(0,1,"ingest $y$:1"),(0.25,1,"ingest $x$:0"),
         (0.25,0.75,"ingest $y$:1"),(0.375,0.5625,"ingest $x$:1"),
         (0.46875,0.46875,"emit 0"),(0.9375,0.9375,"emit 1"),(0.875,0.875,"emit 1"),
         (0.75,0.75,"emit 1"),(0.5,0.5,"emit 1"),(0,0,"emit 0")]
for i,(lo,hi,act) in enumerate(ivals):
    em = act.startswith("emit")
    c = "#6a3d9a" if em else "#1f4e9c"
    if hi-lo>0:
        axL.plot([i+1,i+1],[lo,hi],color=c,lw=5,solid_capstyle="butt")
    else:
        axL.plot(i+1,lo,"o",ms=6,color=c)
    axL.annotate(act,(i+1,-0.06),rotation=60,ha="right",va="top",fontsize=7.5)
axL.axhline(0.5,color="#c23b22",ls="--",lw=1)
axL.text(11.4,0.515,"emission\nthreshold $\\frac{1}{2}$",color="#c23b22",fontsize=8,va="bottom",ha="right")
axL.annotate("interval straddles $\\frac{1}{2}$:\nno digit is certain yet",(3,0.88),fontsize=8,ha="center")
axL.annotate("inputs exhausted:\ninterval is a point,\ndigits stream out",(8.6,0.15),fontsize=8,ha="center")
axL.set_xlim(0.3,11.7); axL.set_ylim(-0.42,1.05)
axL.set_ylabel("output interval $[\\ell,h]$"); axL.set_xticks([]); axL.spines[["top","right","bottom"]].set_visible(False)
axL.set_title("Emit-when-certain: the interval is the certificate",fontsize=9.5)
# right: certified truncation balls in the plane
axR.set_aspect("equal")
center = (0.35, 0.15)
for t,cq in zip([2,1,0,-1,-2],["#d9e4f5","#b7cdEC".lower(),"#8fb1e0","#5f8fd0","#2f6ac0"]):
    r = (np.sqrt(2)**t)/(np.sqrt(2)-1)
    axR.add_patch(Circle(center,r,fill=(t==2),facecolor="#eef3fb",edgecolor=cq,lw=1.6))
    ang = {2:105, 1:100, 0:95, -1:85, -2:60}[t]
    axR.annotate(f"$t={t}$",(center[0]+r*np.cos(np.radians(ang)),center[1]+r*np.sin(np.radians(ang))),
                 fontsize=8, ha="center", va="bottom")
axR.plot(*center,"o",ms=5,color="#c23b22",zorder=5)
axR.annotate("true value",center,textcoords="offset points",xytext=(8,-12),fontsize=8,color="#c23b22")
axR.set_xlim(-6.5,7.5); axR.set_ylim(-6.2,6.8); axR.axis("off")
axR.set_title("Certified truncation: dropping digits below position $t$\nleaves the value inside a ball of radius $(\\sqrt{2})^t/(\\sqrt{2}-1)$",fontsize=9.5)
fig.tight_layout(); fig.savefig("/path/to/home/fig_certificate.pdf"); plt.close(fig)

# ---------------- Figure 3: the twindragon issue ----------------
beta = -(1+1j)
K = 17
# tails sum_{k=1..K} d_k beta^-k over d in {0,1}: build iteratively
pts = np.array([0j])
for k in range(1, K+1):
    step = beta**(-k)
    pts = np.concatenate([pts, pts+step])
first = np.zeros(len(pts), dtype=int)
first[len(pts)//2:] = 0  # rebuild first-digit flag properly:
# order of construction: last doubling corresponds to k=K; rebuild flags by re-deriving digit 1
# simpler: recompute with explicit digit-1 tracking
pts0 = np.array([0j]); 
for k in range(2, K+1):
    pts0 = np.concatenate([pts0, pts0 + beta**(-k)])
pA = pts0                      # d1 = 0 cell
pB = pts0 + beta**(-1.0)       # d1 = 1 cell
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.scatter(pA.real, pA.imag, s=0.05, c="#1f4e9c", lw=0, rasterized=True, label="first digit $d_{-1}=0$")
ax.scatter(pB.real, pB.imag, s=0.05, c="#e0902a", lw=0, rasterized=True, label="first digit $d_{-1}=1$")
# approximate largest ball inside cell A clear of cell B (sampled)
from scipy.spatial import cKDTree
treeB = cKDTree(np.c_[pB.real, pB.imag])
sub = pA[np.random.default_rng(0).choice(len(pA), 20000, replace=False)]
d,_ = treeB.query(np.c_[sub.real, sub.imag])
i = int(np.argmax(d)); cx, cy, r_in = sub[i].real, sub[i].imag, d[i]
ax.add_patch(Circle((cx,cy), r_in, fill=False, ec="#1d7a46", lw=1.6, ls="--"))
ax.annotate("uncertainty ball inside one cell:\nleading digit certified, emit",
            (cx,cy-r_in), textcoords="offset points", xytext=(0,-24), ha="center", fontsize=8, color="#1d7a46")
# a ball straddling the fractal boundary
subB = pB[np.random.default_rng(1).choice(len(pB), 20000, replace=False)]
treeA = cKDTree(np.c_[pA.real, pA.imag])
dB,_ = treeA.query(np.c_[subB.real, subB.imag])
jx = int(np.argmin(dB)); bx, by = subB[jx].real, subB[jx].imag
r_bad = 0.55*r_in
ax.add_patch(Circle((bx,by), r_bad, fill=False, ec="#c23b22", lw=1.6))
ax.annotate("ball straddles the fractal boundary:\nno digit is certain, stall",
            (bx,by+r_bad), textcoords="offset points", xytext=(6,10), ha="left", fontsize=8, color="#c23b22")
ax.set_aspect("equal"); ax.axis("off")
ax.legend(loc="upper left", fontsize=8, markerscale=40, frameon=False)
ax.set_title("The twindragon issue: digit cells of base $\\beta=-(1{+}i)$ tile the plane\nwith fractal boundaries (dim $\\approx 1.52$); emission is ball-in-cell containment",fontsize=9.5)
fig.tight_layout(); fig.savefig("/path/to/home/fig_twindragon.pdf", dpi=300); plt.close(fig)
print("figures written; sampled inscribed-ball radius ~", round(float(r_in),4))
