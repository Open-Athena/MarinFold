# Heuristic contact prediction for protein_fccd57 (TlpA/ResA-like thioredoxin fold, CPSC motif).
# Pairs are hand-placed from an assumed topology; scores are heuristic ranks, not probabilities.
seq = "GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKISVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL"
L = len(seq); N = 279
pairs = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6: return
    if (i, j) not in pairs or pairs[(i, j)] < s: pairs[(i, j)] = s

# Tier 1: beta-sheet core. Order b3(96-100)-b2(69-76)-b1(40-46)-b4(117-122)-b5(125-131)
for i, j in [(120,127),(119,128),(118,129),(117,130),(116,131)]: add(i, j, 0.95)          # b4-b5 hairpin
for i, j in [(43,121),(45,119),(44,120),(42,122),(46,118),(41,123)]: add(i, j, 0.9)      # b1/b4 antiparallel
for i, j in [(41,70),(43,72),(45,74),(42,71),(44,73),(40,69),(46,75)]: add(i, j, 0.85)   # b1/b2 parallel
for i, j in [(23,30),(22,31),(21,32),(20,33),(20,32),(22,30),(19,34),(24,29)]: add(i, j, 0.8)  # N-term hairpin
# active site: CPSC with cis-Pro loop
for i, j in [(49,116),(49,115),(52,116),(45,116),(52,119),(46,116)]: add(i, j, 0.75)
for i, j in [(70,96),(72,98),(71,97),(73,99),(74,100),(69,95)]: add(i, j, 0.6)          # b2/b3 parallel
# Tier 2: helix-sheet packing. Face A (V41 V43 F45 I70 V72 A74 I119 I121 I126 I130) covered by a1 and a4
a1 = [53,56,57,60,63,64]; a4 = [136,139,140,143,144,147]
for i, j in [(45,53),(45,56),(43,56),(74,56),(72,60),(43,60),(41,63),(70,63),(72,63),(70,64),(96,63),(98,60),(119,53)]: add(i, j, 0.7)
for i, j in [(130,136),(119,136),(45,136),(126,143),(121,140),(121,143),(43,140),(126,147),(41,144),(43,144),(119,139),(128,140),(130,139),(41,147)]: add(i, j, 0.65)
for i, j in [(56,140),(53,136),(60,143),(57,139),(63,147),(64,144),(60,144),(56,143)]: add(i, j, 0.55)   # a1-a4
# Face B (L42 F44 Y73 L99 I120 K122) covered by a2 (82-92) and insert helix (102-110)
for i, j in [(42,84),(44,87),(73,87),(73,83),(71,84),(42,87),(44,91),(99,83),(97,86),(99,86),(73,91),(120,103),(44,110),(122,105),(120,110),(42,91),(120,91),(44,103)]: add(i, j, 0.55)
for i, j in [(87,103),(91,103),(84,106),(91,110),(88,107),(87,110)]: add(i, j, 0.45)  # a2-insert helix
for i, j in [(62,73),(59,71),(62,75),(66,71)]: add(i, j, 0.4)
# polar/salt bridges guesses
for i, j in [(55,128),(127,138),(129,137),(122,101),(54,61),(85,92),(89,94),(100,108),(31,40),(40,123)]: add(i, j, 0.4)
# N-terminal hairpin packing (location uncertain): against a4 / face A edge or b5
for i, j in [(20,147),(32,143),(30,144),(26,39),(30,39),(32,39),(20,131),(32,126),(30,128),(39,42),(32,42),(20,44),(30,62),(32,63)]: add(i, j, 0.35)

# filler: buried hydrophobic pairs between different SSEs
ss = {}
for a, b, n in [(19,24,'bA'),(28,33,'bB'),(40,46,'b1'),(52,66,'a1'),(69,76,'b2'),(82,92,'a2'),(96,100,'b3'),(102,110,'h'),(116,122,'b4'),(125,131,'b5'),(136,147,'a4')]:
    for k in range(a, b+1): ss[k] = n
hyd = set('VILFMWYC')
bur = [k for k in range(1, L+1) if seq[k-1] in hyd and k in ss]
cand = []
for x in bur:
    for y in bur:
        if y - x >= 6 and ss[x] != ss[y]:
            s = 0.3 - 0.001 * abs((y - x) - 40) / 4
            if seq[x-1] == 'C' or seq[y-1] == 'C': s -= 0.05
            cand.append((s, x, y))
for s, x, y in sorted(cand, reverse=True):
    if (x, y) not in pairs: pairs[(x, y)] = round(s, 3)
ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
with open('protein_fccd57/protein_fccd57_contacts.txt', 'w') as f:
    for (i, j), s in ranked: f.write(f"{i} {j} {s}\n")
