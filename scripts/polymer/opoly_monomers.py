"""Monomer (repeat-unit) detection for OPoly26 polymer clusters, from the geometry alone (no labels are stored).

Per structure (bonds always from the given geometry, so reactive/AFIR structures get the units of the reacted structure):
  1. bond graph from covalent radii (1.2 x sum, no skin), split into connected pieces (chains, solvent, ions)
  2. backbone = longest heavy-atom path of a piece (double BFS). Consecutive backbone atoms in the same ring system are
     merged into one backbone position, so a ring is never cut and the reading direction does not matter
  3. every other atom joins the backbone position it hangs off (multi-source BFS); a position's letter is the
     Weisfeiler-Lehman hash of its atoms (elements; atoms bonded to the neighbouring positions marked '*')
  4. the chain (sequence of letters) is segmented into words = repeat units:
       segment_k: dictionary of at most k words (k = number of monomer IDs in the source name), chosen greedily by
                  minimum description length (cost per unit, per uncovered position, per dictionary letter); words are
                  compared in both reading directions; uncovered stretches (chain ends, H caps, cuts) become 'partial'
  5. pieces with no repeat unit (solvent, ions, water, small molecules) are one grain each
  rules: peptoids cut at backbone amides (one residue per grain); lipids: head grain + (CH2)4 tail grains
  6. repeat-unit grains with < min_grain (8) atoms are merged with bonded neighbours of the SAME monomer type only
"""
import collections
import numpy as np
import networkx as nx
from ase.data import covalent_radii


def bond_graph(Z, pos, mult=1.2):
    Z = np.asarray(Z); pos = np.asarray(pos, float); n = len(Z)
    r = covalent_radii[Z] * mult
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    i, j = np.where(np.triu(d < (r[:, None] + r[None]), 1))
    G = nx.Graph(); G.add_nodes_from(range(n))
    nx.set_node_attributes(G, {a: int(Z[a]) for a in range(n)}, "el")
    G.add_edges_from(zip(i.tolist(), j.tolist()))
    return G


def _farthest(H, s):
    dist = nx.single_source_shortest_path_length(H, s)
    m = max(dist.values()); return min(k for k, v in dist.items() if v == m)


def chain_positions(G, comp):
    """backbone positions of one connected piece: list of atom lists (ring systems on the path merged)"""
    heavy = [a for a in comp if G.nodes[a]["el"] > 1]
    if len(heavy) < 2:
        return [heavy] if heavy else []
    H = G.subgraph(heavy)
    a = _farthest(H, heavy[0]); b = _farthest(H, a)
    path = nx.shortest_path(H, a, b)
    ring_id = {}
    for k, bc in enumerate(nx.biconnected_components(H)):
        if len(bc) > 2:
            for x in bc: ring_id.setdefault(x, k)
    pos = []
    for x in path:
        if pos and x in ring_id and ring_id.get(pos[-1][-1]) == ring_id[x]: pos[-1].append(x)
        else: pos.append([x])
    # whole ring systems belong to their position; a path that leaves a ring system and re-enters it would give two
    # positions with the same ring atoms -> merge everything from the first such position onwards into one
    out = []
    for p in pos:
        q = set(p)
        if p[0] in ring_id:
            rid = ring_id[p[0]]; q |= {y for y in heavy if ring_id.get(y) == rid}
        t = next((k for k, o in enumerate(out) if o & q), None)
        if t is not None:
            q |= set().union(*out[t:]); out = out[:t]
        out.append(q)
    return [sorted(o) for o in out]


def assign(G, comp, pos):
    owner = {a: k for k, p in enumerate(pos) for a in p}
    frontier = [a for p in pos for a in p]
    while frontier:
        nxt = []
        for a in frontier:
            for b in G.neighbors(a):
                if b not in owner: owner[b] = owner[a]; nxt.append(b)
        frontier = nxt
    groups = collections.defaultdict(list)
    for a, k in owner.items(): groups[k].append(a)
    return groups


def letters(G, groups, npos):
    sig = []
    for k in range(npos):
        S = G.subgraph(groups[k]).copy(); mine = set(groups[k])
        for a in S.nodes:
            ext = any(b not in mine for b in G.neighbors(a))
            S.nodes[a]["lab"] = f"{S.nodes[a]['el']}{'*' if ext else ''}"
        sig.append(nx.weisfeiler_lehman_graph_hash(S, node_attr="lab", iterations=4, digest_size=6))
    return sig


def canon(w):
    w = tuple(w); r = w[::-1]
    return min(w, r)


TOKEN, UNCOVERED, DICT = 1.0, 3.0, 2.0     # MDL costs: per unit, per uncovered backbone position, per letter of a word


def periodic(w):
    """w is a shorter word repeated (u^m, m >= 2), in either reading direction of u"""
    L = len(w)
    return any(L % p == 0 and w == w[:p] * (L // p) for p in range(1, L // 2 + 1))


def cover(seqs, D, lmax):
    """DP per sequence minimising TOKEN * units + UNCOVERED * uncovered positions (words of D, both directions);
    returns total cost and segmentations [(i, j, is_word)] with consecutive uncovered positions glued together"""
    tot, segs = 0.0, []
    for s in seqs:
        L = len(s); best = [0.0] + [1e18] * L; prev = [None] * (L + 1)
        for j in range(1, L + 1):
            best[j] = best[j - 1] + UNCOVERED; prev[j] = (j - 1, False)
            for l in range(1, min(lmax, j) + 1):
                if canon(s[j - l:j]) in D and best[j - l] + TOKEN < best[j]:
                    best[j] = best[j - l] + TOKEN; prev[j] = (j - l, True)
        out, j = [], L
        while j > 0:
            i, hit = prev[j]; out.append((i, j, hit)); j = i
        merged = []
        for i, j, hit in out[::-1]:
            if not hit and merged and not merged[-1][2]: merged[-1] = (merged[-1][0], j, False)
            else: merged.append((i, j, hit))
        tot += best[L]; segs.append(merged)
    return tot, segs


def segment_k(seqs, k, lmin=1, lmax=40, ncand=400):
    """dictionary of <= k words, added greedily while the description length
    sum_chains cover-cost + DICT * sum_words len(word) decreases"""
    cnt, within = collections.Counter(), collections.Counter()
    for s in seqs:
        loc = collections.Counter()
        for l in range(lmin, min(lmax, len(s) // 2) + 1):
            for i in range(len(s) - l + 1): loc[canon(s[i:i + l])] += 1
        cnt.update(loc)
        for w, c in loc.items(): within[w] = max(within[w], c)
    # a repeat unit recurs inside one chain (identical solvent molecules must not look like repeats); u+u+u is not one
    cand = [w for w, c in cnt.items() if within[w] >= 2 and not periodic(w)]   # u+u+u is never a repeat unit, u is
    cand.sort(key=lambda w: -(len(w) * UNCOVERED - TOKEN) * cnt[w]); cand = cand[:ncand]
    D = set(); cost = cover(seqs, D, lmax)[0]
    for _ in range(k):
        bw, bc = None, cost
        for w in cand:
            if w in D: continue
            c = cover(seqs, D | {w}, lmax)[0] + DICT * (sum(map(len, D)) + len(w))
            if c < bc - 1e-9: bw, bc = w, c
        if bw is None: break
        D.add(bw); cost = bc
    return D, cover(seqs, D, lmax)[1]


def pieces(Z, pos, min_backbone=4):
    """bond graph + per piece (atoms, backbone positions, groups, letters); short pieces have letters None"""
    G = bond_graph(Z, pos); out = []
    for comp in sorted(nx.connected_components(G), key=min):
        comp = sorted(comp); P = chain_positions(G, comp)
        if len(P) < min_backbone:
            out.append(dict(atoms=comp, sig=None)); continue
        groups = assign(G, comp, P)
        out.append(dict(atoms=comp, sig=letters(G, groups, len(P)), groups=groups, positions=P))
    return G, out


def _carbonyl(G, c):
    return G.nodes[c]["el"] == 6 and any(G.nodes[o]["el"] == 8 and G.degree(o) == 1 for o in G.neighbors(c))


def amide_units(G, comp):
    """peptoid/peptide rule on the bond graph: a backbone N is an N bonded to CH2 (or CH) that is bonded to a carbonyl C
    (glycine pattern N-C-C(=O)); cutting every bond from such an N to a *different* carbonyl C (the previous residue)
    leaves one unit per residue -N(R)-CH2-C(=O)-. Returns lists of atoms."""
    cuts = []
    for n in comp:
        if G.nodes[n]["el"] != 7: continue
        own = {c2 for ca in G.neighbors(n) if G.nodes[ca]["el"] == 6 for c2 in G.neighbors(ca) if c2 != n and _carbonyl(G, c2)}
        if not own: continue
        for c in G.neighbors(n):
            if _carbonyl(G, c) and c not in own: cuts.append((n, c))
    H = G.subgraph(comp).copy(); H.remove_edges_from(cuts)
    return [sorted(u) for u in sorted(nx.connected_components(H), key=min)], len(cuts)


def lipid_units(G, comp, block=4):
    """lipid rule: tail carbons = acyclic C bonded only to C/H; every connected tail of >= block carbons is cut into
    blocks of `block` carbons counted from the head end (the leftover at the tail end is one more grain); H atoms go
    with their carbon; the rest of the molecule (head group: glycerol, ester, phosphate, choline, ...) is one grain
    per connected part. Returns (list of atom lists, list of kinds)."""
    H = G.subgraph(comp)
    ring = {a for cyc in nx.cycle_basis(H) for a in cyc}
    alk = {a for a in comp if G.nodes[a]["el"] == 6 and a not in ring and all(G.nodes[b]["el"] in (1, 6) for b in G.neighbors(a))}
    units, kinds, tail_atoms = [], [], set()
    for tc in nx.connected_components(G.subgraph(alk)):
        if len(tc) < block: continue
        T = G.subgraph(tc)
        ends = [a for a in tc if T.degree(a) <= 1] or [min(tc)]
        head_side = [a for a in ends if any(b in comp and G.nodes[b]["el"] > 1 and b not in alk for b in G.neighbors(a))]
        start = head_side[0] if head_side else ends[0]
        far = _farthest(T, start); path = nx.shortest_path(T, start, far)
        blk = {a: k // block for k, a in enumerate(path)}
        frontier = list(path)                                   # side carbons of a branched tail: nearest path carbon
        while frontier:
            nxt = []
            for a in frontier:
                for b in T.neighbors(a):
                    if b not in blk: blk[b] = blk[a]; nxt.append(b)
            frontier = nxt
        groups = collections.defaultdict(list)
        for a, k in blk.items():
            groups[k].append(a); groups[k] += [h for h in G.neighbors(a) if G.nodes[h]["el"] == 1]
        nfull = len(path) // block
        for k in sorted(groups):
            units.append(sorted(groups[k])); kinds.append("CH2x4" if k < nfull else "tail_end")
            tail_atoms.update(groups[k])
    rest = [a for a in comp if a not in tail_atoms]
    for hc in sorted(nx.connected_components(G.subgraph(rest)), key=min):
        units.append(sorted(hc)); kinds.append("head" if tail_atoms else "molecule")
    return units, kinds


def merge_small(G, units, min_size=8):
    """merge repeat-unit grains with < min_size atoms into a bonded neighbouring grain of the SAME monomer type (same
    word), the smallest such neighbour first, until >= min_size atoms or no same-type neighbour is left. Different
    monomers are never put into one grain; partial pieces (unknown type), molecules and lipid grains are left alone,
    so a grain may stay smaller than min_size."""
    owner = {a: u for u, U in enumerate(units) for a in U["atoms"]}
    atoms = {u: set(U["atoms"]) for u, U in enumerate(units)}
    word = {u: U["word"] if U["kind"] == "repeat" else None for u, U in enumerate(units)}
    kind = {u: U["kind"] for u, U in enumerate(units)}
    nmerged = {u: 1 for u in atoms}
    alive = set(atoms)
    changed = True
    while changed:
        changed = False
        for u in sorted(alive, key=lambda x: (len(atoms[x]), x)):
            if u not in alive or word[u] is None or len(atoms[u]) >= min_size: continue
            nb = {owner[b] for a in atoms[u] for b in G.neighbors(a) if owner[b] != u and word[owner[b]] == word[u]}
            if not nb: continue
            v = min(nb, key=lambda x: (len(atoms[x]), x))
            atoms[v] |= atoms[u]; nmerged[v] += nmerged[u]; kind[v] = "merged"
            for a in atoms[u]: owner[a] = v
            alive.discard(u); changed = True
    return [dict(atoms=sorted(atoms[u]), kind=kind[u], word=word[u] if kind[u] in ("repeat", "merged") else units[u]["word"],
                 n_monomers=nmerged[u]) for u in sorted(alive, key=lambda x: min(atoms[x]))]


def detect_monomers(Z, pos, k=1, rule=None, dictionary=None, min_backbone=4, lmax=40, max_molecule_heavy=15,
                    min_grain=8):
    """labels (n,), units: dicts(atoms, kind, word), dictionary used.
    rule='amide' (peptoids): cut at backbone C(=O)-N bonds; rule='lipid': head grain + (CH2)4 tail grains;
    otherwise repeat units: segment against `dictionary` (set of canonical words, e.g. the learned catalogue) if given,
    else learn <= k words from this structure (segment_k).
    Pieces with no repeat unit at all (solvent, ions, water, small molecules) are one grain each ('molecule')."""
    G, P = pieces(Z, pos, min_backbone)
    units = []
    if rule == "lipid":
        for p in P:
            us, ks = lipid_units(G, p["atoms"])
            units += [dict(atoms=u, kind=kd, word=None) for u, kd in zip(us, ks)]
        D = None
    else:
        small = lambda p: p["sig"] is None or sum(G.nodes[a]["el"] > 1 for a in p["atoms"]) <= max_molecule_heavy
        units += [dict(atoms=p["atoms"], kind="molecule", word=None) for p in P if small(p)]
        chains = [p for p in P if not small(p)]
        if rule == "amide":
            D = None
            for p in chains:
                us, nc = amide_units(G, p["atoms"])
                units += [dict(atoms=u, kind="repeat" if nc else "molecule", word=None) for u in us]
        else:
            if dictionary is not None:
                D = dictionary; segs = cover([p["sig"] for p in chains], D, lmax)[1]
            else:
                D, segs = segment_k([p["sig"] for p in chains], k, lmax=lmax) if chains else (set(), [])
            for p, sg in zip(chains, segs):
                if not any(hit for *_, hit in sg):           # no repeat unit in this piece: one molecule grain
                    units.append(dict(atoms=p["atoms"], kind="molecule", word=None)); continue
                for i, j, hit in sg:
                    units.append(dict(atoms=sorted(a for q in range(i, j) for a in p["groups"][q]),
                                      kind="repeat" if hit else "partial", word=canon(p["sig"][i:j]) if hit else None))
    if min_grain:
        units = merge_small(G, units, min_grain)
    labels = -np.ones(len(Z), int)
    for u, U in enumerate(units): labels[U["atoms"]] = u
    return labels, units, D
