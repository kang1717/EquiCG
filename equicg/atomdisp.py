"""Internal (atomic displacement) diffusion on top of the rigid-block diffusion (2026-11-27).

A block copy k with template X (n,3; library geometry, block frame) carries per-atom displacements u (n,3) in the
block frame:   atoms = centroid + hand * (X + u) @ R^T.
Forward process (every noise level t, together with the rigid-body noise):
    u_t = bound( u_0 + sigma_u(t) * eps ),   sigma_u(t) = SU_MIN (SU_MAX / SU_MIN)^t      (A)
  * eps is Gaussian with the block's rigid translation and rotation removed (those are the rigid-body variables)
  * bound(): bond lengths and 1-3 distances (the two ends of a bond angle), both taken from the TEMPLATE, may change by
    at most BOND_FRAC (20 %) -- pairs outside [1 - f, 1 + f] d0 are pulled back to the limit (iterative position
    correction), so the chemistry of the block survives the highest noise level; pairs inside the range are untouched.
u_0 = deviation of the true block from its template (data: c["disp"], scripts/library_trainset.py).
The network predicts, per atom, the lab-frame vector  hand * ((u_t - u_0) / sigma_u) @ R_t^T  (the effective noise,
unit scale); the sampler uses u_0_hat = u_t - sigma_u * prediction and moves to the next noise level every step:
    u_s = bound( u_0_hat + (sigma_s / sigma_t) (u_t - u_0_hat) ).
"""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
from e3nn import o3
from e3nn.nn import FullyConnectedNet
from .nn import bessel_basis, poly_cutoff
from .model import sh_of

ON = False          # set by train_diff.py --atom_disp / the checkpoint args (before the loader workers fork)
SU_MIN, SU_MAX = 0.01, 1.0
BOND_FRAC = 0.2
R_INTRA = 5.0
N_ITER = 30      # iterations of the bound correction
SOR = 1.9        # over-relaxation of the averaged (Jacobi) correction
_CACHE = {}


def sigma_u(t):
    return SU_MIN * (SU_MAX / SU_MIN) ** t


def pairs_of(z, X, mult=1.15):
    """bonds (covalent radii x mult) and 1-3 pairs of a template: (i, j, d0) arrays; cached per template"""
    key = (len(z), np.asarray(X, np.float32).tobytes())
    if key in _CACHE:
        return _CACHE[key]
    from ase.data import covalent_radii
    z = np.asarray(z).astype(int); X = np.asarray(X, float); n = len(z)
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    r = covalent_radii[z]; A = (D < (r[:, None] + r[None]) * mult) & ~np.eye(n, dtype=bool)
    A13 = ((A.astype(np.int32) @ A.astype(np.int32)) > 0) & ~A & ~np.eye(n, dtype=bool)
    i, j = np.nonzero(np.triu(A | A13, 1))
    out = (i.astype(np.int64), j.astype(np.int64), D[i, j])
    if len(_CACHE) < 400000:
        _CACHE[key] = out
    return out


def _adj(z, X, mult):
    from ase.data import covalent_radii
    z = np.asarray(z).astype(int); X = np.asarray(X, float)
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); r = covalent_radii[z]
    return (D < (r[:, None] + r[None]) * mult) & ~np.eye(len(z), dtype=bool)


class _Timeout(Exception):
    pass


def graph_perm(zt, Xt, zk, Xk, P=None, cap=200, tmax=5):
    """atom order of the true block (zk, Xk; centred) matching the template (zt, Xt) such that every template bond is a
    bond of the true block: perm[i] = atom of the true block for template atom i, and ok.
    First the geometric assignment (to the placed template P if given, else free registration); if that breaks bonds,
    the graph isomorphisms of the two bond graphs (up to `cap`) are tried and the best-fitting one is kept."""
    import signal
    from scipy.optimize import linear_sum_assignment
    zt = np.asarray(zt).astype(int); zk = np.asarray(zk).astype(int); n = len(zt)

    def hung(A, B):
        perm = np.empty(n, int)
        for e in np.unique(zt):
            ir = np.nonzero(zt == e)[0]; ix = np.nonzero(zk == e)[0]
            r, c = linear_sum_assignment(((A[ir, None, :] - B[None, ix, :]) ** 2).sum(-1)); perm[ir[r]] = ix[c]
        return perm

    def kabsch(A, B):   # R (any) minimising |A R^T - B|
        U, _, Vt = np.linalg.svd(A.T @ B); return Vt.T @ U.T

    if P is not None:
        perm0 = hung(P, Xk)
    else:
        from .registration import register
        perm0, _ = register(Xt, zt, Xk, zk)
    if n < 3:
        return perm0, True
    At = _adj(zt, Xt, 1.15); ti, tj = np.nonzero(np.triu(At, 1)); Al = _adj(zk, Xk, 1.35)
    if Al[perm0[ti], perm0[tj]].all():
        return perm0, True
    Ak = _adj(zk, Xk, 1.15)
    if sorted(zip(zt.tolist(), At.sum(1).tolist())) != sorted(zip(zk.tolist(), Ak.sum(1).tolist())):
        return perm0, False
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher
    Gt, Gk = nx.Graph(), nx.Graph()
    for G_, z_, A_ in ((Gt, zt, At), (Gk, zk, Ak)):
        G_.add_nodes_from((a, dict(z=int(z_[a]))) for a in range(n)); G_.add_edges_from(zip(*np.nonzero(np.triu(A_, 1))))
    best = (None, np.inf)

    def _raise(*_):
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, _raise); signal.alarm(tmax)
    try:
        for q, m in enumerate(GraphMatcher(Gt, Gk, node_match=lambda a, b: a["z"] == b["z"]).isomorphisms_iter()):
            perm = np.array([m[a] for a in range(n)])
            Y = Xk[perm]; ref = P if P is not None else Xt @ kabsch(Xt, Y).T
            sc = ((Y - ref) ** 2).sum()
            if sc < best[1]:
                best = (perm, sc)
            if q + 1 >= cap:
                break
    except _Timeout:
        pass
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old)
    return (best[0], True) if best[0] is not None else (perm0, False)


def project_rigid(v, X):
    """remove the rigid translation and (linearised) rotation of block X from the atomic vectors v (numpy, (n,3))"""
    n = len(X)
    if n < 2:
        return np.zeros_like(v)
    v = v - v.mean(0); Xc = X - X.mean(0)
    I = (Xc ** 2).sum() * np.eye(3) - Xc.T @ Xc
    w = np.linalg.pinv(I, rcond=1e-6) @ np.cross(Xc, v).sum(0)
    return v - np.cross(w, Xc)


def bound_np(P, i, j, d0, frac=None, iters=None, P_true=None):
    """pull the pairs (i, j) of positions P back into [1 - frac, 1 + frac] d0 (damped Jacobi position correction).
    P_true: the clean shape of this copy; its own distances are always allowed (the range is widened to contain them),
    so the clean shape is a fixed point even where it differs from the template by more than frac."""
    frac = BOND_FRAC if frac is None else frac; iters = N_ITER if iters is None else iters
    if len(i) == 0:
        return P
    P = P.copy(); lo, hi = d0 * (1 - frac), d0 * (1 + frac); n = len(P)
    if P_true is not None:
        dt = np.sqrt(((P_true[i] - P_true[j]) ** 2).sum(1)); lo = np.minimum(lo, dt); hi = np.maximum(hi, dt)
    for _ in range(iters):
        r = P[i] - P[j]; d = np.sqrt((r ** 2).sum(1)) + 1e-9
        tgt = np.clip(d, lo, hi); act = np.abs(d - tgt) > 1e-6
        if not act.any():
            break
        c = (0.5 * (d - tgt) / d)[:, None] * r
        cnt = np.bincount(i, act, n) + np.bincount(j, act, n)
        dP = np.stack([np.bincount(j, c[:, k], n) - np.bincount(i, c[:, k], n) for k in range(3)], 1)
        P += SOR * dP / np.maximum(cnt, 1.0)[:, None]
    return P


def bound_t(P, i, j, d0, frac=None, iters=None):
    """torch version of bound_np for all atoms of a batch at once (i, j: global atom indices)"""
    frac = BOND_FRAC if frac is None else frac; iters = N_ITER if iters is None else iters
    if len(i) == 0:
        return P
    lo, hi = d0 * (1 - frac), d0 * (1 + frac)
    for _ in range(iters):
        r = P[i] - P[j]; d = r.norm(dim=1) + 1e-9
        tgt = torch.minimum(torch.maximum(d, lo), hi); act = ((d - tgt).abs() > 1e-6).to(P.dtype)
        c = (0.5 * (d - tgt) / d)[:, None] * r
        dP = torch.zeros_like(P).index_add_(0, i, -c).index_add_(0, j, c)
        cnt = torch.zeros(len(P), device=P.device, dtype=P.dtype).index_add_(0, i, act).index_add_(0, j, act)
        P = P + SOR * dP / cnt.clamp(min=1.0)[:, None]
    return P


def project_rigid_t(v, X, amol, M, return_w=False):
    """torch, batched over molecules: remove per-molecule translation and linearised rotation (about X) from v.
    v, X (Na,3) in the same frame; amol (Na,) molecule of each atom; single atoms get zero.
    return_w: also the removed angular velocity w (M,3) (least squares: v ~ w x X) and the rms radius rho (M,) of X."""
    dt = v.dtype
    one = torch.ones(len(v), device=v.device, dtype=dt)
    n = torch.zeros(M, device=v.device, dtype=dt).index_add_(0, amol, one)
    mean = lambda a: torch.zeros(M, 3, device=v.device, dtype=dt).index_add_(0, amol, a) / n[:, None]
    v = v - mean(v)[amol]; Xc = X - mean(X)[amol]
    x2 = (Xc ** 2).sum(1)
    I = torch.zeros(M, 3, 3, device=v.device, dtype=dt).index_add_(0, amol, x2[:, None, None] * torch.eye(3, device=v.device, dtype=dt) - Xc[:, :, None] * Xc[:, None, :])
    Lm = torch.zeros(M, 3, device=v.device, dtype=dt).index_add_(0, amol, torch.linalg.cross(Xc, v))
    w = torch.einsum("mij,mj->mi", torch.linalg.pinv(I.double(), rtol=1e-6).to(dt), Lm)
    v = v - torch.linalg.cross(w[amol], Xc)
    v = v * (n[amol] > 1).to(dt)[:, None]
    if return_w:
        rho = torch.sqrt(torch.zeros(M, device=v.device, dtype=dt).index_add_(0, amol, x2) / n)
        return v, w, rho
    return v


def intra_edges_np(rel, amol_sizes, r=None):
    """edges between atoms of the SAME block within r: src, dst (indices into the concatenated atoms), vec = pos[dst] - pos[src]"""
    r = R_INTRA if r is None else r
    S, Dd, V = [], [], []; off = 0
    for n in amol_sizes:
        P = rel[off:off + n]
        if n > 1:
            d = P[None, :, :] - P[:, None, :]                       # d[a, b] = P[b] - P[a]
            dist = np.sqrt((d ** 2).sum(-1)); np.fill_diagonal(dist, np.inf)
            a, b = np.nonzero(dist < r)
            S.append(a + off); Dd.append(b + off); V.append(d[a, b])
        off += n
    if not S:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3), np.float32)
    return np.concatenate(S), np.concatenate(Dd), np.concatenate(V).astype(np.float32)


class AtomMsg(nn.Module):
    """A_a = sum_b (W_l(|r_ab|) * s_b) Y_l(r_ab) over the given atom edges -> (Na, C x (0e+1o+2e)), mul-major per l"""

    def __init__(self, C, lmax=2, n_radial=12, r=5.0, avg_nbr=16.0, eps=0.1):
        super().__init__()
        self.C, self.lmax, self.n_radial, self.r, self.eps = C, lmax, n_radial, r, eps
        self.norm = 1.0 / math.sqrt(avg_nbr)
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        self.radial = FullyConnectedNet([n_radial, 64, 64, C * (lmax + 1)], torch.nn.functional.silu)

    def forward(self, s, src, dst, vec):
        Na = s.shape[0]; r = vec.norm(dim=-1)
        Y = sh_of(self.irreps_sh, vec, self.eps)
        w = self.radial(bessel_basis(r, self.r, self.n_radial) * poly_cutoff(r, self.r)[:, None])
        w = w.view(-1, self.lmax + 1, self.C) * s.index_select(0, src)[:, None, :]
        parts = []
        for l in range(self.lmax + 1):
            m = w[:, l, :, None] * Y[:, None, l * l:(l + 1) * (l + 1)]          # (E, C, 2l+1)
            parts.append(torch.zeros(Na, self.C, 2 * l + 1, device=s.device, dtype=m.dtype).index_add_(0, dst, m) * self.norm)
        return parts                                                             # [ (Na,C,1), (Na,C,3), (Na,C,5) ]


class AtomDispHead(nn.Module):
    """Per-atom lab-frame vector (1o) from: the atom's scalars, two rounds of messages between atoms of the same block
    (current, noisy geometry), one round from atoms of neighbouring blocks (the contact edges) and the block's final
    equivariant features. Vector channels are mixed with gates computed from the atom's own invariants."""

    def __init__(self, C, irreps_mol, lmax=2, r_intra=5.0, r_atom=5.0, rot=False):
        super().__init__()
        self.C = C; self.rot = bool(rot); ng = 4 if rot else 3
        if self.rot:   # atom_rot: the block's axial vectors (1e) act on the atoms as  Omega x (position in the block)
            self.mol_w = o3.Linear(irreps_mol, o3.Irreps(f"{C}x1e"))
        self.mol_s = o3.Linear(irreps_mol, o3.Irreps(f"{C}x0e"))
        self.mol_v = o3.Linear(irreps_mol, o3.Irreps(f"{C}x1o"))
        self.t_in = nn.Linear(C, C)
        self.m1 = AtomMsg(C, lmax, r=r_intra); self.mc = AtomMsg(C, lmax, r=r_atom, avg_nbr=28.0); self.m2 = AtomMsg(C, lmax, r=r_intra)
        self.upd = nn.Sequential(nn.Linear(C * (lmax + 1), C), nn.SiLU(), nn.Linear(C, C))
        self.gate = nn.Sequential(nn.Linear(C * (lmax + 1) + C, C), nn.SiLU(), nn.Linear(C, ng * C))
        with torch.no_grad():
            self.gate[-1].weight.mul_(0.1)

    @staticmethod
    def _inv(parts):   # invariants: scalars and channel-wise norms of the l > 0 parts
        return torch.cat([parts[0][:, :, 0]] + [torch.sqrt((p ** 2).sum(-1) + 1e-8) for p in parts[1:]], dim=1)

    def forward(self, s_atom, x_mol, te, b):
        amol = b["amol"]; C = self.C
        s1 = s_atom + self.mol_s(x_mol).index_select(0, amol) + self.t_in(te).index_select(0, amol)
        A1 = self.m1(s1, b["isrc"], b["idst"], b["ivec"])
        Ac = self.mc(s1, b["asrc"], b["adst"], b["avec"])
        A1 = [p + q for p, q in zip(A1, Ac)]
        s2 = s1 + self.upd(self._inv(A1))
        A2 = self.m2(s2, b["isrc"], b["idst"], b["ivec"])
        vm = self.mol_v(x_mol).view(-1, C, 3).index_select(0, amol)              # (Na, C, 3) mul-major 1o
        g = self.gate(torch.cat([self._inv(A2), s2], dim=1)).view(-1, 4 if self.rot else 3, C)
        # e3nn's 1o components are (x, y, z) (D(R) = R), as for the translation head
        out = g[:, 0, :, None] * A1[1] + g[:, 1, :, None] * A2[1] + g[:, 2, :, None] * vm
        if self.rot:
            om = self.mol_w(x_mol).view(-1, C, 3).index_select(0, amol)          # (Na, C, 3) axial
            out = out + g[:, 3, :, None] * torch.linalg.cross(om, (b["arel0"].to(om.dtype) / 3.0)[:, None, :].expand_as(om), dim=-1)
        return out.sum(1) / math.sqrt(C)
