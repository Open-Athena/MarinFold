"""Contact prediction for protein_fccd57 (TlpA/ResA-like thioredoxin fold, CPSC motif).
Hand-built fold model from sequence pattern + memory of the thioredoxin / Prx-like fold.
Scores are heuristic ranks, not probabilities.

SS model (1-based):
  bN1 18-22, bN2 28-33 (N-terminal hairpin, Prx/TlpA-like)
  bA 40-45 (Trx beta1, precedes C49PSC52)
  a1 50-65 (CxxC helix)
  bB 69-76 (Trx beta2, parallel to bA)
  a2 80-92
  b5 96-100 (insertion strand, next to bB)
  103-113 loop/short helix
  cis-P116; bC 117-122 (antiparallel to bA)
  bD 125-131 (hairpin with bC)
  a3 135-147 (C-terminal helix)
Sheet order: bN1-bN2-b5-bB-bA-bC-bD.
Face X (V41,V43,F45,I70,V72,A74,T117,I119,I121,I126,D128,I130) -> a1 + a3
Face Y (K40,L42,F44,S71,Y73,I75,T118,I120,K122) -> a2 + 103-113 region
"""
import os

seq = ("GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKISVYAINS"
       "IDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL")
L = len(seq)
N = 279
sc = {}


def add(i, j, s):
    i, j = min(i, j), max(i, j)
    if j - i < 6:
        return
    if seq[i - 1] == 'G' or seq[j - 1] == 'G':
        s *= 0.3
    sc[(i, j)] = max(sc.get((i, j), 0), s)


# --- sheet pairings ---
for i in range(40, 46):          # bA-bB parallel, register i <-> i+31
    add(i, i + 31, 0.85 if i in (41, 42, 43, 44, 45) else 0.6)
for i in range(40, 46):          # bA-bC antiparallel, i+j=162
    add(i, 162 - i, 0.85 if 41 <= i <= 45 else 0.65)
for i in range(116, 122):        # bC-bD hairpin, i+j=247
    add(i, 247 - i, 0.8 if i in (117, 118, 119, 120) else 0.55)
# diagonal / alternative-register neighbours (same face)
for i in range(40, 46):
    add(i, i + 29, 0.3)
    add(i, i + 33, 0.2)
    add(i, 160 - i, 0.25)
    add(i, 164 - i, 0.25)
for i in range(116, 122):
    add(i, 245 - i, 0.22)
    add(i, 249 - i, 0.22)
# b5 next to bB (antiparallel guess, i+j=170) and parallel alt (offset 27)
for j in range(96, 101):
    add(170 - j, j, 0.35)
    add(j - 27, j, 0.18)
# N-terminal hairpin and bN2-b5
for i in range(18, 24):
    add(i, 51 - i, 0.3)
for i in range(28, 34):
    add(i, 129 - i, 0.2)

# --- active site (Trx analogy: D26-C35 ~ V43-C52, cis-Pro near CxxC) ---
for p, s in [((49, 116), 0.6), ((52, 43), 0.6), ((49, 115), 0.4), ((52, 116), 0.35),
             ((49, 117), 0.35), ((45, 116), 0.35), ((52, 45), 0.45), ((49, 136), 0.2)]:
    add(*p, s)

# --- helix a1 on face X over bA/bB ---
for p, s in [((53, 45), 0.6), ((53, 74), 0.5), ((53, 76), 0.35), ((56, 43), 0.65),
             ((56, 72), 0.6), ((56, 74), 0.45), ((59, 41), 0.55), ((59, 70), 0.55),
             ((59, 72), 0.45), ((62, 70), 0.45), ((63, 41), 0.45), ((63, 70), 0.5),
             ((62, 41), 0.35), ((63, 39), 0.3), ((60, 69), 0.25), ((53, 43), 0.4)]:
    add(*p, s)
# --- helix a3 on face X over bC/bD and bA ---
for p, s in [((136, 130), 0.45), ((136, 117), 0.4), ((136, 45), 0.35), ((139, 119), 0.55),
             ((139, 130), 0.45), ((139, 128), 0.3), ((143, 119), 0.5), ((143, 126), 0.45),
             ((143, 121), 0.45), ((146, 121), 0.45), ((147, 41), 0.35), ((140, 43), 0.3),
             ((144, 43), 0.4), ((147, 121), 0.35), ((143, 43), 0.4), ((146, 126), 0.3),
             ((140, 128), 0.3), ((147, 39), 0.25), ((144, 41), 0.35), ((136, 128), 0.2)]:
    add(*p, s)
# --- a1 / a3 helix-helix ---
for p, s in [((56, 143), 0.4), ((59, 143), 0.35), ((59, 146), 0.35), ((62, 146), 0.35),
             ((63, 147), 0.35), ((53, 139), 0.3), ((56, 139), 0.35), ((52, 136), 0.25),
             ((60, 147), 0.2), ((63, 144), 0.3), ((53, 136), 0.3)]:
    add(*p, s)
# --- helix a2 on face Y over bB/bA ---
for p, s in [((83, 75), 0.45), ((84, 75), 0.5), ((84, 44), 0.45), ((87, 73), 0.55),
             ((87, 44), 0.5), ((87, 42), 0.4), ((91, 42), 0.45), ((91, 73), 0.45),
             ((88, 42), 0.3), ((91, 71), 0.25), ((91, 40), 0.3), ((84, 73), 0.35),
             ((83, 98), 0.3), ((87, 98), 0.3), ((91, 96), 0.3), ((93, 73), 0.25),
             ((80, 76), 0.15), ((86, 99), 0.3), ((93, 42), 0.25)]:
    add(*p, s)
# --- 101-113 region / face Y over bC ---
for p, s in [((113, 120), 0.4), ((112, 120), 0.35), ((110, 44), 0.35), ((112, 42), 0.35),
             ((113, 44), 0.35), ((105, 120), 0.3), ((103, 118), 0.25), ((110, 87), 0.35),
             ((110, 91), 0.3), ((105, 91), 0.3), ((103, 91), 0.25), ((112, 87), 0.3),
             ((113, 75), 0.3), ((110, 75), 0.3), ((105, 122), 0.25), ((99, 110), 0.25),
             ((113, 84), 0.3), ((131, 103), 0.2), ((120, 131), 0.25)]:
    add(*p, s)
# --- N-terminal segment packing (low) ---
for p, s in [((30, 98), 0.25), ((32, 96), 0.25), ((32, 72), 0.2), ((39, 70), 0.3),
             ((30, 100), 0.2), ((26, 91), 0.2), ((32, 87), 0.2), ((20, 30), 0.2),
             ((39, 63), 0.25), ((30, 70), 0.2)]:
    add(*p, s)
# --- surface polar / salt bridges ---
for p, s in [((122, 127), 0.15), ((118, 129), 0.0), ((128, 134), 0.2), ((61, 134), 0.2),
             ((55, 142), 0.2), ((140, 129), 0.25), ((137, 129), 0.25), ((89, 100), 0.2),
             ((85, 102), 0.15), ((92, 97), 0.15), ((101, 109), 0.2), ((60, 69), 0.25),
             ((79, 69), 0.15), ((40, 123), 0.3), ((54, 133), 0.15), ((122, 108), 0.2)]:
    add(*p, s)

# --- fill: generic buried-pair statistic ---
hyd = {'I': 1.0, 'L': 1.0, 'V': 0.9, 'F': 1.0, 'M': 0.8, 'W': 0.9, 'Y': 0.7, 'C': 0.6,
       'A': 0.3, 'T': 0.2, 'K': 0.2, 'R': 0.2, 'E': 0.15, 'Q': 0.15, 'D': 0.1, 'N': 0.1,
       'S': 0.1, 'H': 0.3, 'P': 0.2, 'G': 0.0}
core = set(range(39, 46)) | set(range(49, 64)) | set(range(69, 77)) | set(range(80, 93)) | \
    set(range(96, 100)) | set(range(103, 114)) | set(range(115, 132)) | set(range(135, 148))
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) in sc or i not in core or j not in core:
            continue
        s = 0.12 * hyd[seq[i - 1]] * hyd[seq[j - 1]]
        if j - i < 12:
            s *= 0.5
        if s > 0.02:
            sc[(i, j)] = s

ranked = sorted(sc.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_fccd57_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print("wrote", len(ranked))
