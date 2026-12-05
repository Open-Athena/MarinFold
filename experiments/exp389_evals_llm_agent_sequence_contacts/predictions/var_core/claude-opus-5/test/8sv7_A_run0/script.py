#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_000550 (276 aa), sequence only.

Pipeline
  1. hand/propensity secondary-structure assignment
  2. per-residue burial from face periodicity (strand 180 deg, helix 100 deg)
  3. beta-ladder "threading": for every pair of strands try all antiparallel and
     parallel registers, score each face with a contact-energy-like function,
     keep the best; greedily build a sheet with each strand pairing <=2 others.
     Hairpins closed by a short loop are forced with the register the loop length
     dictates.
  4. antiparallel helix-hairpin packing (alpha5/alpha6)
  5. generic burial x burial x pair-propensity model to fill the tail
Scores written out are heuristic ranks, not probabilities.
"""
import math, os

SEQ = ('MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKLAALTNYLQ'
       'PQLDWQARGRGELVTHFLTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTPGTYGLS'
       'NALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNEEAQLPDPAIEDQGGEYVQPMLSKYAAVCVRCPGY'
       'GTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS')
L = len(SEQ)
NPRED = 524
OUT = 'protein_000550'

def aa(i):            # 1-based
    return SEQ[i-1]

# ---------------------------------------------------------------- 1. topology
# (type, start, end)  1-based inclusive
ELEM = [
    ('E','E1',   1,   8),   # MCIIFFKF      very hydrophobic, central strand
    ('E','E2',  17,  24),   # AYRLILAA
    ('E','E3',  36,  40),   # LADFW
    ('E','E4',  45,  48),   # EILS
    ('H','H1',  49,  57),   # GLDMEEGKE   short/irregular
    ('E','E5',  60,  66),   # TWLGIST
    ('H','H2',  69,  78),   # KLAALTNYL
    ('E','E6',  91,  98),   # LVTHFLTT
    ('H','H3', 104, 112),   # SYLKKVSME
    ('E','E7', 113, 117),   # GHLYN
    ('E','E8', 120, 127),   # NLIAADLS
    ('E','E9', 132, 138),   # DVICYYG
    ('E','E10',145, 149),   # PIVLT
    ('E','E11',153, 155),   # YGL
    ('H','H4', 156, 163),   # SNALLETP
    ('H','H5', 164, 184),   # WRKLCFGKQLFLEAVERSQAL
    ('H','H6', 186, 204),   # KDVLIASLLDVLNNEEAQL
    ('E','E12',216, 219),   # YVQP
    ('E','E13',222, 231),   # SKYAAVCVRC
    ('E','E14',236, 245),   # TRTNTIILVD
    ('E','E15',250, 253),   # VTFT
    ('H','H7', 254, 265),   # ERSMMDKDLSHW
    ('E','E16',269, 276),   # TYEFTLQS
]
elem_of = {}
for k,(t,n,s,e) in enumerate(ELEM):
    for i in range(s,e+1):
        elem_of[i] = k

KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,
      'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,
      'Y':-1.3,'V':4.2}
# "buriability" - how often the residue is found in the core (own scale)
BUR = {'C':0.90,'I':0.95,'V':0.92,'L':0.93,'F':0.93,'M':0.85,'W':0.82,'A':0.68,'Y':0.70,
       'G':0.45,'T':0.50,'S':0.42,'H':0.45,'P':0.33,'N':0.30,'Q':0.30,'E':0.22,'D':0.22,
       'K':0.22,'R':0.28}
CHG = {'K':1.0,'R':1.0,'H':0.4,'D':-1.0,'E':-1.0}
# side-chain size / contact capacity
SZ  = {'G':0.05,'A':0.35,'S':0.40,'T':0.55,'C':0.65,'P':0.45,'V':0.75,'N':0.65,'D':0.65,
       'I':0.90,'L':0.90,'M':0.95,'E':0.80,'Q':0.80,'K':0.90,'R':1.00,'H':0.85,'F':1.00,
       'Y':1.00,'W':1.05}
AROM = set('FWYH')

def hnorm(c):   # 0..1
    return (KD[c]+4.5)/9.0

# ---------------------------------------------------------------- 2. burial
burial = {}
for k,(t,n,s,e) in enumerate(ELEM):
    period = 180.0 if t=='E' else 100.0
    vx=vy=0.0
    for i in range(s,e+1):
        ang = math.radians(period*(i-s))
        w = KD[aa(i)]
        vx += w*math.cos(ang); vy += w*math.sin(ang)
    mu = math.atan2(vy,vx)
    amp = math.hypot(vx,vy)/max(1,(e-s+1))
    amp = min(1.0, amp/2.5)
    for i in range(s,e+1):
        ang = math.radians(period*(i-s))
        face = 0.5*(1+math.cos(ang-mu))
        b = (1-amp)*0.5 + amp*face
        burial[i] = max(0.03, min(1.0, 0.45*b + 0.55*BUR[aa(i)]*(0.45+0.75*b)))
for i in range(1,L+1):                      # loops: weakly buried
    if i not in burial:
        burial[i] = 0.25*BUR[aa(i)]

# ---------------------------------------------------------------- pair energy
def pair_e(a,b):
    """heuristic favourability of a side-chain contact between residue types"""
    ha,hb = hnorm(a),hnorm(b)
    s = 2.2*(ha-0.45)*(hb-0.45)                 # hydrophobic complementarity
    ca,cb = CHG.get(a,0.0),CHG.get(b,0.0)
    s += -0.55*ca*cb                            # salt bridge / like-charge penalty
    if a in AROM and b in AROM: s += 0.30
    if a in 'ST' and b in 'ST': s += 0.05
    if (a in 'NQSTYHW' and b in 'DE') or (b in 'NQSTYHW' and a in 'DE'): s += 0.12
    if (a in 'KR' and b in AROM) or (b in 'KR' and a in AROM): s += 0.12  # cation-pi
    if a=='C' and b=='C': s += 0.9              # possible disulfide / metal site
    s *= (0.35+0.65*SZ[a])*(0.35+0.65*SZ[b])    # glycine etc. make few contacts
    return s

# ---------------------------------------------------------------- 3. ladders
strands = [k for k,(t,n,s,e) in enumerate(ELEM) if t=='E']

def ladder_pairs(k1,k2,reg,anti):
    """aligned residue pairs of strand k1 with strand k2 for a register"""
    _,_,s1,e1 = ELEM[k1]; _,_,s2,e2 = ELEM[k2]
    out=[]
    for i in range(s1,e1+1):
        j = reg-i if anti else i+reg
        if s2 <= j <= e2:
            out.append((i,j))
    return out

def score_ladder(prs):
    """returns (best_face_pairs, other_face_pairs, score)"""
    f0=[p for p in prs if p[0]%2==0]; f1=[p for p in prs if p[0]%2==1]
    def fs(f):
        return sum(pair_e(aa(i),aa(j))*(0.4+burial[i])*(0.4+burial[j]) for i,j in f)
    s0,s1_=fs(f0),fs(f1)
    if s0>=s1_: return f0,f1,s0,s1_
    return f1,f0,s1_,s0

cand=[]
for a_ in range(len(strands)):
    for b_ in range(a_+1,len(strands)):
        k1,k2 = strands[a_],strands[b_]
        _,n1,s1,e1 = ELEM[k1]; _,n2,s2,e2 = ELEM[k2]
        best=None
        for anti in (True,False):
            lo = (s1+s2) if anti else (s2-e1)
            hi = (e1+e2) if anti else (e2-s1)
            for reg in range(lo,hi+1):
                prs = ladder_pairs(k1,k2,reg,anti)
                prs = [p for p in prs if abs(p[0]-p[1])>=4]
                if len(prs)<3: continue
                bf,of,sb,so = score_ladder(prs)
                sc = (sb + 0.35*so)/ (len(prs)**0.5)
                if best is None or sc>best[0]:
                    best=(sc,reg,anti,bf,of,prs)
        if best:
            sc,reg,anti,bf,of,prs = best
            # hairpin bonus: consecutive strands joined by a short loop
            gap = s2-e1-1
            bonus = 0.0
            if k2==k1+1 or all(ELEM[q][0]!='E' for q in range(k1+1,k2)):
                if gap<=6 and anti: bonus += 1.6 - 0.12*gap
            if abs(((s1+e1)/2)-((s2+e2)/2))>140: sc*=0.85
            cand.append((sc+bonus,k1,k2,reg,anti,bf,of))
cand.sort(reverse=True)

# forced hairpins (loop length fixes the register exactly)
FORCE = {}   # (k1,k2) -> (reg, anti)
name2k = {n:k for k,(t,n,s,e) in enumerate(ELEM)}
for n1,n2 in [('E7','E8'),('E13','E14'),('E14','E15'),('E9','E10'),('E1','E2'),('E12','E13')]:
    k1,k2 = name2k[n1],name2k[n2]
    e1 = ELEM[k1][3]; s2 = ELEM[k2][2]
    FORCE[(k1,k2)] = (e1+s2, True)

deg = {k:0 for k in strands}
chosen=[]
def add_ladder(k1,k2,reg,anti,prio):
    prs=[p for p in ladder_pairs(k1,k2,reg,anti) if abs(p[0]-p[1])>=4]
    if len(prs)<2: return
    bf,of,sb,so = score_ladder(prs)
    chosen.append((prio,k1,k2,bf,of))
    deg[k1]+=1; deg[k2]+=1

for (k1,k2),(reg,anti) in FORCE.items():
    add_ladder(k1,k2,reg,anti,100.0)
for sc,k1,k2,reg,anti,bf,of in cand:
    if (k1,k2) in FORCE: continue
    if deg[k1]>=2 or deg[k2]>=2: continue
    add_ladder(k1,k2,reg,anti,sc)
chosen.sort(key=lambda x:-x[0])

# ---------------------------------------------------------------- scoring pool
S = {}
def gpen(i,j):
    """Gly has no side chain, Ala/Ser/Thr/Pro make few -> demote such pairs"""
    f=1.0
    for r in (aa(i),aa(j)):
        if r=='G': f*=0.18
        elif r=='P': f*=0.45
        elif r in 'AS': f*=0.62
        elif r=='T': f*=0.78
    return f

def put(i,j,v,tag=''):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    v = v*gpen(i,j) + 0.001*(j-i)**0.5
    if S.get((i,j),(-9,''))[0] < v: S[(i,j)]=(v,tag)

def q_of(i,j,w=1.0):
    return pair_e(aa(i),aa(j))*(0.4+burial[i])*(0.4+burial[j])*w

# --- tier 1/2 : beta ladders --------------------------------------------------
forced = [c for c in chosen if c[0]>=100]
extra  = [c for c in chosen if c[0]<100]
for prio,k1,k2,bf,of in forced:
    for i,j in bf:  put(i,j, 10.0 + 1.1*q_of(i,j), 'hairpin-core')
    for i,j in of:  put(i,j,  8.2 + 1.0*q_of(i,j), 'hairpin-face2')
for r,(prio,k1,k2,bf,of) in enumerate(extra):
    base = 8.7 - 0.22*r
    for i,j in bf:  put(i,j, base + 1.1*q_of(i,j), 'ladder-core')
    for i,j in of:  put(i,j, base - 2.6 + 1.0*q_of(i,j), 'ladder-face2')
# register +-1 alternatives for every ladder, well below
for prio,k1,k2,bf,of in chosen:
    for i,j in bf:
        for d in (-1,1):
            jj=min(L,max(1,j+d))
            put(i,jj, 4.0 + 0.5*q_of(i,jj), 'ladder-alt')

# --- tier 1b : antiparallel helix hairpin H5/H6 (one-residue turn at P185) ----
core_hp = [(181,190),(178,193),(174,197),(171,200),(167,204),(182,189),(178,194),(175,196)]
for i,j in core_hp:
    put(i,j, 9.3 + 1.0*q_of(i,j), 'helix-hairpin')
f5 = [164,167,168,171,174,175,178,181,182]
f6 = [189,190,193,194,196,197,200]
hp2=[]
for i in f5:
    for j in f6:
        if 365 <= i+j <= 376 and j-i>=6 and (i,j) not in core_hp:
            hp2.append((q_of(i,j),i,j))
hp2.sort(reverse=True)
for n,(q,i,j) in enumerate(hp2[:8]):
    put(i,j, 5.9 - 0.05*n + 0.8*q, 'helix-hairpin2')

# --- tier 3 : speculative Cys cluster (C135/C168/C228/C231) -------------------
for i,j in [(168,231),(168,228),(135,231),(135,168),(135,228)]:
    put(i,j, 5.3, 'cys')

# --- tier 4 : generic burial x burial x pair-propensity -----------------------
gen=[]
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if elem_of.get(i) is not None and elem_of.get(i)==elem_of.get(j): continue
        d = j-i
        if d<=11: rp = 0.40
        elif d<24: rp = 0.65
        elif d<=90: rp = 1.0
        elif d<=170: rp = 0.92
        else: rp = 0.75
        ti = ELEM[elem_of[i]][0] if i in elem_of else 'C'
        tj = ELEM[elem_of[j]][0] if j in elem_of else 'C'
        if ti=='E' and tj=='E': ep=1.00
        elif 'C' in (ti,tj): ep=0.50
        elif ti!=tj: ep=0.88
        else: ep=0.80
        v = (0.5+2.6*pair_e(aa(i),aa(j))) * burial[i]*burial[j] * rp * ep
        gen.append((v,i,j))
gen.sort(reverse=True)
mx = gen[0][0]
for v,i,j in gen:
    put(i,j, 5.6*v/mx, 'generic')

# ---------------------------------------------------------------- de-crowding
items = sorted(S.items(), key=lambda kv:-kv[1][0])
used = {}
final=[]
for (i,j),(v,tag) in items:
    cap_i = 3.0+5.5*SZ[aa(i)]; cap_j = 3.0+5.5*SZ[aa(j)]
    pen = 1.0
    if used.get(i,0) > cap_i: pen *= 0.55
    if used.get(j,0) > cap_j: pen *= 0.55
    final.append(((i,j), v*pen, tag))
    used[i]=used.get(i,0)+1; used[j]=used.get(j,0)+1
final.sort(key=lambda x:-x[1])
final = final[:NPRED]

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT,'protein_000550_contacts.txt'),'w') as fh:
    for r,((i,j),v,tag) in enumerate(final):
        sc = max(0.001, v/ (final[0][1]))
        fh.write(f"{i} {j} {sc:.4f}\n")

# small report
print("n pairs:", len(final))
import collections
c = collections.Counter(t for _,_,t in final)
print(c)
print("sep>=24 fraction overall %.2f  top55 %.2f" % (
    sum(1 for (i,j),_,_ in final if j-i>=24)/len(final),
    sum(1 for (i,j),_,_ in final[:55] if j-i>=24)/55))
print("\nselected ladders:")
for prio,k1,k2,bf,of in chosen:
    print(f"  {ELEM[k1][1]:>4}-{ELEM[k2][1]:<4} prio {prio:6.2f} core {bf}")
print("\ntop 60:")
for (i,j),v,tag in final[:60]:
    print(f"  {i:3d} {aa(i)} {j:3d} {aa(j)}  {v:6.2f}  {tag}")
