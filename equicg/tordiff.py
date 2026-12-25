"""Torsion + small-residual diffusion inside the blocks (2026-11-29), on top of the rigid-block diffusion.

A block copy k (template X, rotatable bonds T = equicg.torsion.torsions_of) has
    torsion changes delta (nb,)  relative to the template (rad; bond b only defined modulo 2 pi / nfold_b)
    residual r (n,3)             template frame, carried by each atom's rigid fragment
    shape = centre( Q_a(delta) (X_a + r_a) + c_a(delta) )      (Q, c: equicg.torsion.frag_transforms on X)
    atoms = centroid + hand * shape @ R^T
Data (scripts/torsion_trainset.py): clean delta_0 = c["tors"][k], clean residual c["res"][k] (frame of the clean shape,
mapped here to the template frame: r_0 = Q(delta_0)^T res).
Forward process at noise level t (all copies, together with the rigid-body noise):
  torsions: theta = nfold * delta on the circle; theta_t = wrap(theta_0 + s_tau(t) eps), s_tau = S_TAU_MIN (pi / S_TAU_MIN)^t
            (wrapped normal, near uniform at t = 1); target = s_tau * score / N(s_tau) (unit scale)
  residual: linkers only, r_t = r_0 + s_r(t) Q_t^T eps (eps in the frame of the CURRENT shape, block translation and
            linearised rotation removed), s_r = S_R_MIN (S_R_MAX / S_R_MIN)^t; target = eps (lab frame: hand eps R_t^T)
The network gives per bond a pseudoscalar from the torque of per-atom vectors about the bond (equivariant, the sign flips
with the mirror image; x hand for the block frame), and per atom a vector for the residual."""
from __future__ import annotations
import math
import numpy as np
import torch
from .torsion import torsions_of, frag_transforms, apply_frag, wrap

ON = False
RES = True        # False (--no_res): no residual at all -- clean shapes are the torsion-fitted templates, no residual noise
NODES = False     # True (--nodes): metal clusters (kind 'node') also get torsion and residual noise
RES_SMALL = False  # True (--res_small): linkers with 2-3 atoms also get residual noise in training
BIND = None        # {template id: per-atom connection-point frequency} (scripts/binding_sites.py); appended to the atom features


def feat_of(ty):
    """atom features of a block type (+ the connection-point column when BIND is set)"""
    f = np.asarray(ty["feat"], np.float32)
    if BIND is None:
        return f
    bnd = BIND.get(ty.get("template", ""))
    if bnd is None or len(bnd) != len(f):
        bnd = np.zeros(len(f), np.float32)
    return np.concatenate([f, np.asarray(bnd, np.float32)[:, None]], 1)
S_TAU_MIN, S_TAU_MAX = 0.03, math.pi
S_R_MIN, S_R_MAX = 0.005, 0.15
TWO_PI = 2 * math.pi


def s_tau(t):
    return S_TAU_MIN * (S_TAU_MAX / S_TAU_MIN) ** t


def s_r(t):
    return S_R_MIN * (S_R_MAX / S_R_MIN) ** t


def wn_score(d, s, K=4):
    """d log p / d theta of the wrapped normal (period 2 pi, centred at 0) at displacement d"""
    d = np.asarray(d, float); s = np.broadcast_to(np.asarray(s, float), d.shape)
    k = np.arange(-K, K + 1) * TWO_PI; x = d[..., None] + k
    lw = -(x ** 2) / (2 * s[..., None] ** 2); lw = lw - lw.max(-1, keepdims=True); w = np.exp(lw)
    return (-(x / s[..., None] ** 2) * w).sum(-1) / w.sum(-1)


_NT = None


def norm_tau(s):
    """N(s) = sqrt(E[(s * score)^2]) under the wrapped normal of width s (table, interpolated in log s)"""
    global _NT
    if _NT is None:
        ls = np.linspace(np.log(S_TAU_MIN) - 0.1, np.log(S_TAU_MAX) + 0.1, 200); vals = []
        d = np.linspace(-math.pi, math.pi, 4001)
        for l in ls:
            sg = math.exp(l); kk = np.arange(-6, 7) * TWO_PI
            p = np.exp(-((d[:, None] + kk) ** 2) / (2 * sg * sg)).sum(1); p /= np.trapezoid(p, d)
            vals.append(math.sqrt(np.trapezoid(p * (sg * wn_score(d, sg, 6)) ** 2, d)))
        _NT = (ls, np.array(vals))
    return np.interp(np.log(np.asarray(s, float)), *_NT)


def rigid_proj(v, P):
    """remove the translation and linearised rotation of the point set P from vectors v (numpy, (n,3))"""
    n = len(P)
    if n < 2:
        return np.zeros_like(v)
    v = v - v.mean(0); Pc = P - P.mean(0)
    I = (Pc ** 2).sum() * np.eye(3) - Pc.T @ Pc
    w = np.linalg.pinv(I, rcond=1e-6) @ np.cross(Pc, v).sum(0)
    return v - np.cross(w, Pc)


def tors_noise(c, t, rng):
    """noisy shapes of every copy at level t. -> (crystal view with one type per copy, extras dict of numpy arrays)"""
    st, sr = s_tau(t), s_r(t); nt = float(norm_tau(st))
    types, ex = [], dict(tb_j=[], tb_k=[], tb_n=[], tb_mol=[], tm_bond=[], tm_atom=[], tgt_T=[], tgt_Uloc=[], umask=[])
    aoff = 0; boff = 0
    for k, mt in enumerate(c["mtype"]):
        ty = c["types"][mt]; X = np.asarray(ty["xyz"], float); n = len(X); z = np.asarray(ty["z"])
        isn = c["kinds"][k] == "node"
        lk = (c["kinds"][k] == "linker" or (NODES and isn)) and n >= 4
        T = torsions_of(z, X) if lk else None; nb = len(T["i"]) if T is not None else 0
        d0 = np.asarray(c["tors"][k], float) if "tors" in c and nb else np.zeros(nb)
        assert len(d0) == nb, "torsion data without the cluster torsions: rebuild with scripts/torsion_trainset.py --nodes"
        res0 = np.asarray(c["res"][k], float) if ("res" in c and RES) else np.zeros((n, 3))
        if nb:
            nf = T["nfold"].astype(float)
            th0 = nf * d0; eps = rng.normal(size=nb); tht = wrap(th0 + st * eps)
            dt = tht / nf
            tgt = st * wn_score(wrap(tht - th0), st) / nt
            Q0, _ = frag_transforms(X, T, d0); r0 = np.einsum("aji,aj->ai", Q0, res0)        # template frame
            Qt, ct = frag_transforms(X, T, dt)
        else:
            dt = np.zeros(0); tgt = np.zeros(0); r0 = res0; Qt = np.repeat(np.eye(3)[None], n, 0); ct = np.zeros((n, 3))
        P0 = apply_frag(Qt, ct, X + r0)                                                       # current torsions, clean residual
        # residual noise: linkers with n >= 4 atoms (n > 1 with RES_SMALL), and clusters with n > 1 (NODES)
        if (lk or (RES_SMALL and c["kinds"][k] == "linker") or (NODES and isn)) and n > 1 and RES:
            e = rigid_proj(rng.normal(size=(n, 3)), P0)                                         # current-shape frame
            rt = r0 + sr * np.einsum("aji,aj->ai", Qt, e); um = 1.0
        else:
            e = np.zeros((n, 3)); rt = r0; um = 0.0
        P = apply_frag(Qt, ct, X + rt); P = P - P.mean(0)
        types.append(dict(ty, xyz=P.astype(np.float32), feat=feat_of(ty)))
        ex["tgt_Uloc"].append(e); ex["umask"].append(np.full(n, um, np.float32)); ex.setdefault("mnode", []).append(float(isn))
        if nb:
            ex["tb_j"].append(T["j"] + aoff); ex["tb_k"].append(T["k"] + aoff); ex["tb_n"].append(T["nfold"]); ex["tb_mol"].append(np.full(nb, k))
            bb, aa = np.nonzero(T["side"]); ex["tm_bond"].append(bb + boff); ex["tm_atom"].append(aa + aoff)
            ex["tgt_T"].append(tgt)
        aoff += n; boff += nb
    cat = lambda v, dt_: np.concatenate(v).astype(dt_) if v else np.zeros(0, dt_)
    out = dict(tb_j=cat(ex["tb_j"], np.int64), tb_k=cat(ex["tb_k"], np.int64), tb_n=cat(ex["tb_n"], np.int64), tb_mol=cat(ex["tb_mol"], np.int64),
               tm_bond=cat(ex["tm_bond"], np.int64), tm_atom=cat(ex["tm_atom"], np.int64), tgt_T=cat(ex["tgt_T"], np.float32),
               umask=cat(ex["umask"], np.float32), mnode=np.asarray(ex["mnode"], np.float32))
    return dict(c, types=types, mtype=np.arange(len(types))), ex["tgt_Uloc"], out


# ---------------- network side
def torque(v, arel, b):
    """per-bond pseudoscalar from per-atom vectors v (Na,3): sum over the moving side of ((x_a - x_k) x v_a) . e_jk,
    divided by sqrt(sum |(x_a - x_k)_perp|^2) (x = current lab positions relative to the block centre, e = bond axis)"""
    j, k = b["tb_j"], b["tb_k"]; mb, ma = b["tm_bond"], b["tm_atom"]
    e = arel[k] - arel[j]; e = e / e.norm(dim=1, keepdim=True).clamp(min=1e-6)
    r = arel[ma] - arel[k][mb]; eb = e[mb]
    rp = r - (r * eb).sum(1, keepdim=True) * eb
    tq = (torch.linalg.cross(r, v[ma], dim=-1) * eb).sum(1)
    nb = len(j)
    num = torch.zeros(nb, device=v.device, dtype=v.dtype).index_add_(0, mb, tq)
    den = torch.zeros(nb, device=v.device, dtype=v.dtype).index_add_(0, mb, (rp ** 2).sum(1))
    return num / den.clamp(min=1e-4).sqrt()


def prefill(crystals, workers=8):
    """compute the rotatable bonds of every distinct template once (fills equicg.torsion's cache before loader workers fork)"""
    import multiprocessing as mp
    from . import torsion as _T
    seen = {}
    for c in crystals:
        for k, mt in enumerate(c["mtype"]):
            ty = c["types"][mt]
            if (c["kinds"][k] == "linker" or (NODES and c["kinds"][k] == "node")) and len(ty["z"]) >= 4:
                key = (len(ty["z"]), np.asarray(ty["xyz"], np.float32).tobytes())
                if key not in _T._CACHE and key not in seen:
                    seen[key] = (np.asarray(ty["z"]), np.asarray(ty["xyz"], np.float32))
    items = list(seen.items())
    if not items:
        return 0
    with mp.get_context("fork").Pool(workers) as p:
        res = p.map(_tors_job, [v for _, v in items], chunksize=64)
    for (key, _), r in zip(items, res):
        _T._CACHE[key] = r
    return len(items)


def _tors_job(v):
    return torsions_of(v[0], v[1])


# ---------------- batched torch version of the torsion moves (sampler)
class TorsBatch:
    """all rotatable bonds of a batch of block copies (global atom indices), grouped by their order inside the block"""

    def __init__(self, types, amol_off, dev):
        J, K, N, MOL, rank, mb, ma = [], [], [], [], [], [], []; nb = 0
        for m, (ty, off) in enumerate(zip(types, amol_off)):
            X = np.asarray(ty["xyz"], float); z = np.asarray(ty["z"])
            if not ty.get("_linker") or len(z) < 4:
                continue
            T = torsions_of(z, X)
            for b in range(len(T["i"])):
                J.append(T["j"][b] + off); K.append(T["k"][b] + off); N.append(T["nfold"][b]); MOL.append(m); rank.append(b)
                aa = np.nonzero(T["side"][b])[0]; mb.append(np.full(len(aa), nb)); ma.append(aa + off); nb += 1
        L = lambda v: torch.tensor(np.asarray(v, np.int64), device=dev)
        self.nb = nb
        self.j, self.k, self.n, self.mol, self.rank = L(J), L(K), L(N), L(MOL), L(rank)
        self.mb = L(np.concatenate(mb)) if mb else L([]); self.ma = L(np.concatenate(ma)) if ma else L([])
        self.ranks = []
        for r in range(int(self.rank.max()) + 1 if nb else 0):
            sel = torch.nonzero(self.rank == r).squeeze(1); pm = torch.isin(self.mb, sel)
            self.ranks.append((sel, self.mb[pm], self.ma[pm]))

    def transforms(self, X, delta):
        """per-atom maps of the torsion moves on template positions X (Na,3) f64: -> Q (Na,3,3), c (Na,3)"""
        Na = X.shape[0]; P = X.clone(); Q = torch.eye(3, dtype=X.dtype, device=X.device).repeat(Na, 1, 1); c = torch.zeros_like(X)
        for sel, mb, ma in self.ranks:
            e = P[self.k[sel]] - P[self.j[sel]]; e = e / e.norm(dim=1, keepdim=True).clamp(min=1e-9)
            d = delta[sel]; Kx = torch.zeros(len(sel), 3, 3, dtype=X.dtype, device=X.device)
            Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -e[:, 2], e[:, 1], -e[:, 0]; Kx = Kx - Kx.transpose(1, 2)
            Rb = torch.eye(3, dtype=X.dtype, device=X.device) + torch.sin(d)[:, None, None] * Kx + (1 - torch.cos(d))[:, None, None] * Kx @ Kx
            loc = torch.empty(self.nb, dtype=torch.long, device=X.device); loc[sel] = torch.arange(len(sel), device=X.device)
            Ra = Rb[loc[mb]]; pk = P[self.k[sel]][loc[mb]]
            P[ma] = torch.einsum("aij,aj->ai", Ra, P[ma] - pk) + pk
            Q[ma] = Ra @ Q[ma]; c[ma] = torch.einsum("aij,aj->ai", Ra, c[ma] - pk) + pk
        return Q, c
