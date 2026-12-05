Files (538 lines, format checked):
- `protein_a1a09b/protein_a1a09b_contacts.txt`
- `protein_a1a09b/protein_a1a09b_script.py`

**Summary**

- **Recognition:** I read this as a class III periplasmic-binding-protein fold, a siderophore-binding lipoprotein like FhuD/BtuF/FeuA. I'm fairly confident of the family, not of a specific protein. Topology comes from memory of that fold; registers and helix facing come from sequence patterns. Scores are heuristic ranks, not probabilities.
- **Secondary structure:**
  - N-terminal hairpin 14–26.
  - N-domain: β1 29–33, α1 36–45, β2 47–53, helix 58–67, βx 69–73, α2 75–83, β3 86–90, α3 93–103, β4 104–109, α4 112–126.
  - Backbone helix 128–153.
  - C-domain: βA 158–164, hairpin strand 170–173, α6 181–188, βB 189–192, α7 205–213, βC 220–225, α8 232–243, βD 250–254, α9 264–280.
- **Topology:** two Rossmann-like α/β/α domains, all strands parallel. N-domain strand order is x-2-1-3-4, with α1/α4 on one face and α2/α3 on the other. C-domain order is B-A-C-D, with α6/α9 opposite α7/α8. The backbone helix joins the domains.
- **Most confident:** in-register ladder pairs β1–β3, β3–β4, β1–β2, βA–βC and βC–βD (e.g. 87–106, 31–87, 162–223, 221–252).
- **Least confident:** backbone-helix contacts, the N-terminal hairpin, βB, βx, salt-bridge guesses and the filler pairs.
- **Main alternative:** a strand register shifted by one, or helices on the opposite sheet faces. Either would swap which strand residues contact which helices and shift the ladder pairs.
