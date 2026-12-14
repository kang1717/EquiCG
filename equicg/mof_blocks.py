"""Metal-oxo decomposition of a MOF into rigid building blocks (metal clusters + organic linkers), MOFid-style.

Rule (MOFid "MetalOxo", as used by MOFDiff/MOFFlow):
  * bonds: covalent radii (ASE natural_cutoffs) x `mult`, periodic
  * cluster (node) atoms: metals, plus O/F/Cl/Br/I/S whose non-H neighbours are all metals (oxo, hydroxo, aqua,
    halide/sulfide bridges), plus the H atoms bonded to those
  * linker atoms: everything else; bonds between cluster and linker atoms are cut (carboxylate O stays with the linker)
  * blocks = connected components of each part, unwrapped across the periodic boundaries; an organic ligand bound to
    only one cluster (terminal/capping ligand, coordinated solvent) is merged into that cluster (MOFid convention)
Flags: a component that is connected to its own periodic image is infinite (rod/layer SBU, interpenetrating net
through one block, polymer chain) and cannot be a rigid block; a component with no cut bond is free (guest/solvent/ion).
split_rods=True: an infinite CLUSTER is cut into its per-cell repeat unit (e.g. V2O2), made compact (rod=True);
infinite linkers stay infinite. (MOFFlow's data splits rods into single atoms instead.)
max_len=L: a cluster or linker longer than L A (largest atom-atom distance) is cut at a bond that is not in a ring
(each side >= 2 heavy atoms), choosing the cut that makes the longer piece shortest, recursively until every piece is
<= L; a block that cannot be cut that way is flagged too_long. Both are off by default (evaluation uses the plain rule).
"""
from __future__ import annotations
import collections
import numpy as np
from ase import Atoms
from ase.neighborlist import natural_cutoffs, neighbor_list

NONMETALS = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86}
BRIDGE = {8, 9, 16, 17, 35, 53}      # O, F, S, Cl, Br, I bound only to metals (and H) belong to the cluster


def is_metal(z: int) -> bool:
    return int(z) not in NONMETALS


def decompose(at: Atoms, mult: float = 1.15, split_rods: bool = False, max_len: float | None = None) -> dict:
    Z = at.numbers
    n = len(at)
    i, j, S = neighbor_list("ijS", at, natural_cutoffs(at, mult=mult))
    nbr = [[] for _ in range(n)]
    for a, b, s in zip(i, j, S):
        nbr[a].append((b, s))
    metal = np.array([is_metal(z) for z in Z])
    node = metal.copy()
    for a in range(n):
        if not metal[a] and Z[a] in BRIDGE:
            heavy = [b for b, _ in nbr[a] if Z[b] != 1]
            if heavy and all(metal[b] for b in heavy):
                node[a] = True
    for a in range(n):                     # H on cluster O/F/... (hydroxo, aqua)
        if Z[a] == 1 and nbr[a] and all(node[b] for b, _ in nbr[a]) and any(Z[b] in BRIDGE for b, _ in nbr[a]):
            node[a] = True
    # components with periodic offsets; edges only within the same part (cluster-cluster or linker-linker)
    comp = -np.ones(n, int); off = np.zeros((n, 3), int); infinite = set(); ncomp = 0
    for s0 in range(n):
        if comp[s0] >= 0:
            continue
        comp[s0] = ncomp; stack = [s0]
        while stack:
            a = stack.pop()
            for b, s in nbr[a]:
                if node[a] != node[b]:
                    continue
                o = off[a] + s
                if comp[b] < 0:
                    comp[b] = ncomp; off[b] = o; stack.append(b)
                elif np.any(off[b] != o):
                    infinite.add(ncomp)
        ncomp += 1
    # infinite CLUSTER (rod / layer SBU): cut into its repeat unit = one periodic image of each of its atoms in the
    # cell (e.g. V2O2 for a V-O rod with 2 V per cell), unwrapped as a connected tree; the most compact unwrapping
    # (smallest radius of gyration over BFS start atoms) is kept so that symmetry copies get the same shape.
    # The bonds between neighbouring repeat units are cut (cluster-cluster), as the cluster-linker bonds are.
    rods = set()
    if split_rods:
        for c in sorted(infinite):
            idx = np.nonzero(comp == c)[0]
            if not node[idx[0]]:
                continue                   # infinite linker / polymer chain: stays infinite (dropped)
            members = set(idx.tolist()); best = None
            for s0 in idx[:64]:
                o = {int(s0): np.zeros(3, int)}; q = collections.deque([int(s0)])
                while q:
                    a = q.popleft()
                    for b, s in nbr[a]:
                        if b in members and b not in o:
                            o[b] = o[a] + s; q.append(b)
                X = np.array([at.positions[a] + o[a] @ at.cell.array for a in idx])
                rg = float(((X - X.mean(0)) ** 2).sum(1).mean())
                if best is None or rg < best[0] - 1e-6:
                    best = (rg, o)
            for a in idx:
                off[a] = best[1][int(a)]
            rods.add(c)
        infinite -= rods
    cut = np.zeros(ncomp, int)             # number of cut (cluster-linker) bonds per component
    touch = [set() for _ in range(ncomp)]  # linker component -> {(cluster component, periodic image of that cluster)}
    for a, b, s in zip(i, j, S):
        if node[a] != node[b]:
            cut[comp[a]] += 1
            if not node[a]:
                touch[comp[a]].add((comp[b], tuple(off[a] + s - off[b])))
    L = at.cell.array
    cart = at.positions + off @ L          # unwrapped positions
    # MOFid convention: an organic ligand bound to a single cluster (terminal / capping ligand, coordinated solvent)
    # belongs to that cluster; it is moved into the cluster's frame
    owner = {}
    for c in range(ncomp):
        if not node[np.nonzero(comp == c)[0][0]] and len(touch[c]) == 1:
            (nc, img), = touch[c]
            owner[c] = (nc, np.array(img))
    blocks = []
    for c in range(ncomp):
        if c in owner:
            continue
        idx = np.nonzero(comp == c)[0]; xyz = cart[idx]
        kind = "node" if node[idx[0]] else "linker"
        inf = c in infinite
        if kind == "node":
            for lc, (nc, img) in owner.items():
                if nc == c:
                    li = np.nonzero(comp == lc)[0]
                    idx = np.concatenate([idx, li]); xyz = np.concatenate([xyz, cart[li] - img @ L]); inf |= lc in infinite
        blocks.append(dict(kind=kind, idx=idx, z=Z[idx], xyz=xyz, infinite=inf, n_cut=int(cut[c]), rod=c in rods,
                           n_nodes=len(touch[c]) if kind == "linker" else None))
    if max_len:
        blocks = [p for b in blocks for p in split_long(b, max_len)]
    return dict(blocks=blocks, n_infinite=len(infinite), n_rod=len(rods), n_too_long=sum(b.get("too_long", False) for b in blocks), n_free=int(sum(b["n_cut"] == 0 for b in blocks)),
                n_node=sum(b["kind"] == "node" for b in blocks), n_linker=sum(b["kind"] == "linker" for b in blocks))


def _length(X):
    return float(np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1).max())) if len(X) > 1 else 0.0


def split_long(b: dict, max_len: float, mult: float = 1.15) -> list:
    """cut a block longer than max_len at non-ring bonds (see decompose) -> list of pieces (same kind, n_cut += 1 per cut)"""
    if b["infinite"] or b["n_cut"] == 0 or _length(b["xyz"]) <= max_len:
        return [b]
    import networkx as nx
    from ase.data import covalent_radii
    X, Z = b["xyz"], b["z"]; r = covalent_radii[Z]
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    G = nx.Graph(); G.add_nodes_from(range(len(Z)))
    G.add_edges_from(zip(*np.nonzero(np.triu(D < (r[:, None] + r[None]) * mult, 1))))
    best = None
    for u, v in nx.bridges(G):
        H = G.copy(); H.remove_edge(u, v)
        A = np.array(sorted(nx.node_connected_component(H, u))); Bm = np.setdiff1d(np.arange(len(Z)), A)
        if min((Z[A] != 1).sum(), (Z[Bm] != 1).sum()) < 2:
            continue
        key = (max(_length(X[A]), _length(X[Bm])), abs(len(A) - len(Bm)))
        if best is None or key < best[0]:
            best = (key, A, Bm)
    if best is None:
        return [dict(b, too_long=True)]
    out = []
    for part in best[1:]:
        p = dict(b, idx=b["idx"][part], z=Z[part], xyz=X[part], n_cut=b["n_cut"] + 1, split=True)
        out += split_long(p, max_len, mult)
    return out


def formula(z) -> str:
    from collections import Counter
    from ase.data import chemical_symbols
    c = Counter(chemical_symbols[int(x)] for x in z)
    keys = (["C", "H"] if "C" in c else []) + sorted(k for k in c if k not in ("C", "H") or "C" not in c)
    return "".join(f"{k}{c[k] if c[k] > 1 else ''}" for k in keys if k in c)
