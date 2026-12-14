"""Torsion angles of the building blocks as generated variables (2026-11-28), following MOFFlow-2 (Kim et al.,
arXiv 2505.17914) inside the block ("grain") model: a block keeps its centroid, rotation and handedness, bond lengths
and bond angles stay those of its library template, and every rotatable bond carries one dihedral angle.

Rotatable bond (MOFFlow-2 / Torsional Diffusion rule, on the template's bond graph): cutting the bond splits the
block into two parts with at least 2 atoms each (so ring bonds and X-H bonds never rotate; C-CH3 and C-COO do).
Dihedral (i, j, k, l): j-k is the bond, i / l the reference neighbours of j / k (heaviest element, then lowest index).
Shape of a block with torsions tau:  X(tau) = the template with every dihedral set to tau (absolute value), where a
change of a dihedral rotates the SMALLER side of its bond (side of k) about the bond axis and the rest stays; then
the centroid is moved to the origin. Smaller sides are nested, so the result does not depend on the order of the bonds.
        atoms = centroid + hand * X(tau) @ R^T
Symmetry: if the rotating side maps onto itself by a turn of 2 pi / n about the bond (phenyl / carboxylate n = 2,
methyl n = 3, ...) the angle is only defined modulo 2 pi / n; all angle differences are wrapped to that period.

Process (t = 0 data, t = 1 noise; as MOFFlow-2 with time reversed): tau_1 uniform over the period,
        tau_t = tau_0 + t * wrap(tau_1 - tau_0)                       (shortest path on the circle)
the network predicts the direction to the clean angle, (cos, sin) of n * wrap(tau_0 - tau_t), and a sampler step from
t to s < t is   tau_s = tau_t + (t - s) / t * wrap(tau_0_hat - tau_t).
"""
from __future__ import annotations
import numpy as np

_CACHE = {}
PRIO = np.ones(120); PRIO[1] = 0.0     # reference neighbours: any heavy atom before hydrogen


def wrap(x, period=2 * np.pi):
    return (x + period / 2) % period - period / 2


def dihedral(P, i, j, k, l):
    """signed dihedral angles (rad) of positions P (n,3) for index arrays i, j, k, l"""
    b0 = P[i] - P[j]; b1 = P[k] - P[j]; b2 = P[l] - P[k]
    b1 = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-12)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1; w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1))


def _rot(axis, ang):
    a = axis / (np.linalg.norm(axis) + 1e-12); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def torsions_of(z, X, mult=1.15, sym_tol=0.15):
    """rotatable bonds of a template: dict(i, j, k, l (nb,), side (nb, n) bool = atoms that move, nfold (nb,)); cached"""
    key = (len(z), np.asarray(X, np.float32).tobytes())
    if key in _CACHE:
        return _CACHE[key]
    import networkx as nx
    from scipy.optimize import linear_sum_assignment
    from ase.data import covalent_radii
    z = np.asarray(z).astype(int); X = np.asarray(X, float); n = len(z)
    out = dict(i=np.zeros(0, np.int64), j=np.zeros(0, np.int64), k=np.zeros(0, np.int64), l=np.zeros(0, np.int64),
               side=np.zeros((0, n), bool), nfold=np.zeros(0, np.int64), leaves=[])
    if n >= 3:   # groups of terminal atoms of one element on the same parent (H2 of CH2 / NH2, H3 of CH3, O3 of SO3, ...)
        from ase.data import covalent_radii as _cr
        D_ = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); A_ = (D_ < (_cr[z][:, None] + _cr[z][None]) * mult) & ~np.eye(n, dtype=bool)
        deg = A_.sum(1); grp = {}
        for a_ in np.nonzero(deg == 1)[0]:
            grp.setdefault((int(np.nonzero(A_[a_])[0][0]), int(z[a_])), []).append(int(a_))
        out["leaves"] = [np.array(v) for v in grp.values() if len(v) > 1]
    if n >= 4:
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); r = covalent_radii[z]
        A = (D < (r[:, None] + r[None]) * mult) & ~np.eye(n, dtype=bool)
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(zip(*np.nonzero(np.triu(A, 1))))
        I, J, K, L, S, NF = [], [], [], [], [], []
        for a, b in sorted(nx.bridges(G)):
            G.remove_edge(a, b); comp_a = set(nx.node_connected_component(G, a)); comp_b = set(nx.node_connected_component(G, b)); G.add_edge(a, b)
            if len(comp_a) < 2 or len(comp_b) < 2:
                continue
            # k = bond atom on the smaller (moving) side; ties: the side without atom 0
            if (len(comp_b), 0 in comp_b) < (len(comp_a), 0 in comp_a):
                j, k, mov = a, b, comp_b
            else:
                j, k, mov = b, a, comp_a
            ax = X[k] - X[j]; ax = ax / np.linalg.norm(ax)

            def ref(c, comp):
                """reference atom on the side `comp` of bond atom c: the nearest atom (in bonds) that is off the bond
                axis -- along a linear rod (C-C#C-C, ...) the search walks on to the first atom off the rod"""
                dist = nx.single_source_shortest_path_length(G.subgraph(comp), c)
                cand = [x for x in comp if x != c and np.linalg.norm(np.cross(X[x] - X[c], ax)) > 0.3]
                return min(cand, key=lambda x: (dist[x], -PRIO[z[x]], -z[x], x)) if cand else None
            i, l = ref(j, comp_a if j == a else comp_b), ref(k, comp_b if k == b else comp_a)
            if i is None or l is None:
                continue                       # one side lies on the bond axis: no torsion
            side = np.zeros(n, bool); side[list(mov)] = True
            nf = 1                              # largest n with the moving side invariant under a turn of 2 pi / n
            Ps = X[side] - X[k]; zs = z[side]
            for q in (6, 4, 3, 2):
                Q = Ps @ _rot(ax, 2 * np.pi / q).T; ok = True
                for e in np.unique(zs):
                    m = zs == e; C = np.sqrt(((Q[m][:, None] - Ps[m][None]) ** 2).sum(-1)); rr, cc = linear_sum_assignment(C)
                    if C[rr, cc].max() > sym_tol:
                        ok = False; break
                if ok:
                    nf = q; break
            if any(i == i2 and l == l2 for i2, l2 in zip(I, L)) or any(i == l2 and l == i2 for i2, l2 in zip(I, L)):
                continue                       # another bond of the same linear rod: the same degree of freedom
            I.append(i); J.append(j); K.append(k); L.append(l); S.append(side); NF.append(nf)
        if I:
            out.update(i=np.array(I), j=np.array(J), k=np.array(K), l=np.array(L), side=np.stack(S), nfold=np.array(NF))
    if len(_CACHE) < 400000:
        _CACHE[key] = out
    return out


def measure(P, T):
    """dihedral of every rotatable bond of positions P (template atom order)"""
    return dihedral(np.asarray(P, float), T["i"], T["j"], T["k"], T["l"]) if len(T["i"]) else np.zeros(0)


def set_torsions(X, T, tau, centre=True):
    """template X (n,3) with the dihedrals set to tau (nb,): the moving side of each bond is turned about the bond"""
    P = np.asarray(X, float).copy()
    for b in range(len(T["i"])):
        j, k = T["j"][b], T["k"][b]
        d = float(tau[b]) - float(dihedral(P, T["i"][b], j, k, T["l"][b]))
        m = T["side"][b]
        P[m] = (P[m] - P[k]) @ _rot(P[k] - P[j], d).T + P[k]
    return P - P.mean(0) if centre else P


def _kab(A, B):
    """proper rotation R minimising |A R^T - B| (both centred) -> rmsd, R"""
    U, _, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return float(np.sqrt((((A @ R.T) - B) ** 2).sum(1).mean())), R


def set_deltas(X, T, delta, centre=True):
    """template X with every rotatable bond turned by delta (nb,) (moving side about the bond, bonds in order)"""
    P = np.asarray(X, float).copy()
    for b in range(len(T["i"])):
        if delta[b] != 0.0:
            j, k = T["j"][b], T["k"][b]; m = T["side"][b]
            P[m] = (P[m] - P[k]) @ _rot(P[k] - P[j], float(delta[b])).T + P[k]
    return P - P.mean(0) if centre else P


def fit_block(X, T, Y, refine=8, scan_above=0.25, nscan=12):
    """torsion changes delta (relative to the template) that bring the template closest to the true block Y (template
    atom order, handedness of the template): start from the measured dihedral differences and from 0, damped
    Gauss-Newton steps on the rmsd (torsions + rigid rotation); if the rmsd stays above scan_above, a coordinate scan
    (every bond over nscan angles, two sweeps) followed by another refinement.
    -> delta (nb,), rmsd of the rigid template, rmsd with the torsions, R (set_deltas(X, T, delta) @ R^T ~ Y - mean)"""
    Y = np.asarray(Y, float); Yc = Y - Y.mean(0); X = np.asarray(X, float); Xc = X - X.mean(0)
    r0, R0 = _kab(Xc, Yc); nb = len(T["i"])
    if nb == 0:
        return np.zeros(0), r0, r0, R0

    def gn(dl):
        P = set_deltas(X, T, dl); r, R = _kab(P, Yc)
        for _ in range(refine):
            Q = P @ R.T; res = (Yc - Q).reshape(-1); Jc = []
            for b in range(nb):
                k, j = T["k"][b], T["j"][b]; axb = Q[k] - Q[j]; axb = axb / (np.linalg.norm(axb) + 1e-12)
                g = np.zeros_like(Q); m = T["side"][b]; g[m] = np.cross(axb, Q[m] - Q[k]); Jc.append((g - g.mean(0)).reshape(-1))
            for e in np.eye(3):
                Jc.append(np.cross(e, Q).reshape(-1))
            dx = np.linalg.lstsq(np.stack(Jc, 1), res, rcond=1e-6)[0][:nb]; step = 1.0; ok = False
            for _ in range(5):
                d2 = dl + step * dx; P2 = set_deltas(X, T, d2); r2, R2 = _kab(P2, Yc)
                if r2 < r - 1e-6:
                    dl, P, r, R, ok = d2, P2, r2, R2, True; break
                step *= 0.5
            if not ok:
                break
        return dl, r, R
    best = min((gn(wrap(measure(Y, T) - measure(X, T))), gn(np.zeros(nb))), key=lambda x: x[1])
    if best[1] > scan_above:
        dl = best[0].copy(); r = best[1]; grid = np.arange(1, nscan) * 2 * np.pi / nscan
        for _ in range(2):
            for b in np.argsort(-T["side"].sum(1)):          # large moving sides first
                for a in grid:
                    d2 = dl.copy(); d2[b] += a; r2 = _kab(set_deltas(X, T, d2), Yc)[0]
                    if r2 < r - 1e-4:
                        dl, r = d2, r2
        cand = gn(dl)
        if cand[1] < best[1]:
            best = cand
    dl, r1, R = best
    if r1 > r0:
        dl, r1, R = np.zeros(nb), r0, R0
    return wrap(dl), r0, r1, R


def fit_block_perm(X, T, Y, rounds=3):
    """fit_block, alternating with a re-assignment of equivalent terminal atoms of the true block (two H of a CH2, the
    O of an SO3, ...: the atom matching may have exchanged them, which no rotation about a bond can undo).
    -> delta, rmsd rigid, rmsd torsion, R, perm (Y[perm] is the true block in the final atom matching)"""
    from scipy.optimize import linear_sum_assignment
    Y = np.asarray(Y, float); perm = np.arange(len(Y)); best = None
    for _ in range(rounds):
        dl, r0, r1, R = fit_block(X, T, Y[perm])
        if best is None or r1 < best[2] - 1e-6:
            best = (dl, r0 if best is None else best[1], r1, R, perm.copy())
        elif best is not None:
            break
        if not T["leaves"]:
            break
        Yc = Y[perm] - Y.mean(0); P = set_deltas(X, T, dl) @ R.T; new = perm.copy(); changed = False
        for g in T["leaves"]:
            C = ((P[g][:, None] - Yc[g][None]) ** 2).sum(-1); rr, cc = linear_sum_assignment(C)
            if (cc != np.arange(len(g))).any():
                new[g] = perm[g][cc]; changed = True
        if not changed:
            break
        perm = new
    return best


# ---------------- per-atom rigid transforms of the torsion moves (used by the diffusion model, equicg/tordiff.py)
def frag_transforms(X, T, delta):
    """per-atom affine maps of the torsion moves computed on the template X: position after the moves of a point p that
    belongs to atom a = Q[a] @ p + c[a]. Bonds are applied in order; each turns its moving side about the bond axis
    (axis and pivot from the already moved template). -> Q (n,3,3), c (n,3)"""
    X = np.asarray(X, float); n = len(X); Q = np.repeat(np.eye(3)[None], n, 0); c = np.zeros((n, 3)); P = X.copy()
    for b in range(len(T["i"])):
        d = float(delta[b])
        if d == 0.0:
            continue
        j, k = T["j"][b], T["k"][b]; m = T["side"][b]; Rb = _rot(P[k] - P[j], d); pk = P[k].copy()
        P[m] = (P[m] - pk) @ Rb.T + pk
        Q[m] = np.einsum("ij,ajk->aik", Rb, Q[m]); c[m] = (c[m] - pk) @ Rb.T + pk
    return Q, c


def apply_frag(Q, c, P):
    return np.einsum("aij,aj->ai", Q, P) + c
