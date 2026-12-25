"""Fully batched GPU sampler for RigidDiffusionNet (no-mirror models).

Same algorithms as scripts/sample_diff.py (sample = Cartesian VE centroids + DDPM lattice,
sample_mg = MatterGen predictor-corrector), but every step stays on the GPU:
  * the molecule graph (periodic centroid pairs < r_inter, <= nmax_cap images per axis, k_max nearest
    per receiving molecule) and the atom contact graph (atoms of different molecules / images < r_atom,
    k_max nearest per atom) are built with dense batched distance tensors (chunked), with the same
    selection rules as equicg.diffdata.periodic_edges / equicg.data.periodic_edges_kd;
  * all state updates (lattice posterior with clipped x0, centroids, rotations) are batched tensors;
  * the per-crystal score normalisation sx_e2 (periodic Gaussian, Monte-Carlo when sigma is comparable
    to the cell) is computed batched in torch.
Handedness is fixed conditioning (models trained with --no_mirror)."""
from __future__ import annotations
import math
import numpy as np
import torch
from .diffusion import so3_exp
from . import diffdata as _dd   # _dd.V_ATOM is read at run time (set per dataset/checkpoint)

f64 = torch.float64


def _heights(L):
    """plane spacings (B,3) of cells L (B,3,3) rows = lattice vectors"""
    V = torch.linalg.det(L).abs()
    a, b, c = L[:, 0], L[:, 1], L[:, 2]
    return torch.stack([V / torch.linalg.cross(b, c).norm(dim=-1), V / torch.linalg.cross(c, a).norm(dim=-1),
                        V / torch.linalg.cross(a, b).norm(dim=-1)], -1)


def _shift_grid(nmax, dev):
    r = torch.arange(-nmax, nmax + 1, device=dev)
    return torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)  # (S,3) int


def _topk_rows(d, k):
    """d (..., N) distances with inf for invalid; returns mask of the k nearest finite entries per row"""
    N = d.shape[-1]
    if N <= k:
        return torch.isfinite(d)
    v, idx = torch.topk(d, k, dim=-1, largest=False)
    m = torch.zeros_like(d, dtype=torch.bool)
    m.scatter_(-1, idx, torch.isfinite(v))
    return m


class Batch:
    """Static (state-independent) part of a sampling batch."""

    def __init__(self, crystals, dev):
        self.dev = dev
        self.B = len(crystals)
        feat, xyz, a2t, mtype, m2c, chiral, hand = [], [], [], [], [], [], []
        zz = []; nhs = []
        arel0, atidx, amol, a2c = [], [], [], []
        nT = nM = nTA = 0
        self.M = []; self.mol_off = []; self.atom_off = []; self.Na = []
        for bi, c in enumerate(crystals):
            M = len(c["frac"])
            toff = np.cumsum([0] + [len(ty["z"]) for ty in c["types"]])
            for k, ty in enumerate(c["types"]):
                feat.append(torch.from_numpy(ty["feat"].astype(np.float32))); zz.append(torch.from_numpy(np.asarray(ty["z"]).astype(np.int64)))
                nhs.append(torch.from_numpy(np.asarray(ty.get("nh", np.zeros(len(ty["z"])))).astype(np.int64)))
                xyz.append(torch.from_numpy(ty["xyz"]))
                a2t.append(torch.full((len(ty["xyz"]),), nT + k, dtype=torch.long))
            mtype.append(torch.from_numpy(c["mtype"].astype(np.int64) + nT))
            m2c.append(torch.full((M,), bi, dtype=torch.long))
            chiral.append(torch.tensor([float(c["types"][k]["chiral"]) for k in c["mtype"]]))
            hand.append(torch.from_numpy(c["hand"].astype(np.float64)))
            na = 0
            self.atom_off.append(sum(self.Na))
            for k in range(M):
                ty = c["types"][c["mtype"][k]]
                arel0.append(torch.from_numpy(ty["xyz"].astype(np.float64)))
                atidx.append(torch.from_numpy(toff[c["mtype"][k]] + np.arange(len(ty["z"])) + nTA))
                amol.append(torch.full((len(ty["z"]),), nM + k, dtype=torch.long))
                na += len(ty["z"])
            a2c.append(torch.full((na,), bi, dtype=torch.long))
            self.Na.append(na); self.M.append(M); self.mol_off.append(nM)
            nTA += int(toff[-1]); nT += len(c["types"]); nM += M
        to = lambda x: x.to(dev)
        self.z = torch.cat(zz).to(dev); self.nh = torch.cat(nhs).to(dev)
        self.feat = to(torch.cat(feat)); self.xyz = to(torch.cat(xyz)); self.atom2type = to(torch.cat(a2t))
        self.mol_type = to(torch.cat(mtype)); self.mol2crys = to(torch.cat(m2c))
        self.chiral = to(torch.cat(chiral)).float(); self.hand = to(torch.cat(hand))
        self.arel0 = to(torch.cat(arel0)); self.atidx = to(torch.cat(atidx)).long(); self.amol = to(torch.cat(amol))
        self.atom2crys = to(torch.cat(a2c))
        mna, mR = [], []
        for c in crystals:
            for k in range(len(c["frac"])):
                x = c["types"][c["mtype"][k]]["xyz"]
                mna.append(len(x)); mR.append(float(np.linalg.norm(x, axis=1).max()))
        self.mol_na = torch.tensor(mna, device=dev); self.mol_R = torch.tensor(mR, device=dev, dtype=f64)
        self.mol_aoff = torch.cumsum(self.mol_na, 0) - self.mol_na
        self.n_types = nT; self.nM = nM
        self.Mt = torch.tensor(self.M, device=dev, dtype=f64)
        self.natoms = torch.tensor([c["natoms"] for c in crystals], device=dev, dtype=f64)
        self.mu = (torch.tensor([_dd.n_vol(c) for c in crystals], device=dev, dtype=f64) * _dd.V_ATOM) ** (1 / 3)
        # padded index maps for the dense molecule / atom distance tensors
        self.Mmax = max(self.M)
        self.mol_pad = torch.full((self.B, self.Mmax), -1, dtype=torch.long)
        for bi in range(self.B):
            self.mol_pad[bi, :self.M[bi]] = torch.arange(self.M[bi]) + self.mol_off[bi]
        self.mol_pad = self.mol_pad.to(dev)
        # atom chunks: crystals sorted by atom count, chunk budget on Na^2 * shifts
        self.order = np.argsort(self.Na)

    def scatter_mean(self, x, idx, n):
        s = torch.zeros((n,) + x.shape[1:], device=x.device, dtype=x.dtype).index_add_(0, idx, x)
        cnt = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, idx, torch.ones_like(x[:, 0]))
        return s / cnt.clamp(min=1)[:, None]


def mol_edges(bt: Batch, cart, Lt, r, nmax_cap=4, k_max=64):
    """cart (nM,3) centroids (inside the cell), Lt (B,3,3). Same rules as diffdata.periodic_edges."""
    dev = cart.device
    h = _heights(Lt)
    n = torch.clamp(torch.floor(r / h.clamp(min=1e-3)).long() + 1, max=nmax_cap)       # (B,3)
    nm = int(n.max())
    S = _shift_grid(nm, dev)                                                           # (S,3)
    okS = (S.abs()[None] <= n[:, None, :]).all(-1)                                     # (B,S)
    shifts = torch.einsum("sk,bkj->bsj", S.to(f64), Lt)                                # (B,S,3)
    P = bt.mol_pad.clamp(min=0)
    valid = bt.mol_pad >= 0
    X = cart[P]                                                                        # (B,Mm,3)
    D = X[:, None, :, None, :] + shifts[:, None, None] - X[:, :, None, None, :]        # (B,i,j,S,3) = c_j + s - c_i
    d = D.norm(dim=-1)
    zero = (S == 0).all(-1)
    eye = torch.eye(bt.Mmax, dtype=torch.bool, device=dev)
    bad = (~valid[:, :, None, None]) | (~valid[:, None, :, None]) | (~okS[:, None, None, :]) \
        | (eye[None, :, :, None] & zero[None, None, None, :])
    d = d.masked_fill(bad | (d >= r), float("inf"))
    Bn, Mm = bt.B, bt.Mmax
    keep = _topk_rows(d.reshape(Bn, Mm, -1), k_max).reshape(d.shape)
    b_, i_, j_, s_ = torch.nonzero(keep, as_tuple=True)
    vec = -D[b_, i_, j_, s_]                                                           # c_i - (c_j + s)
    return P[b_, j_], P[b_, i_], vec                                                   # src=j, dst=i


def atom_edges(bt: Batch, pos, cart, Lt, r, k_max=32, chunk=4e7):
    """Atom contacts between different molecules / periodic images within r (same selection as
    data.periodic_edges_kd: intramolecular pairs at zero image shift excluded, k_max nearest per receiving
    atom). Two stages: molecule-image pairs with |c_j + sL - c_i| < r + R_i + R_j (R = molecule radius),
    then all atom pairs of those molecule pairs. pos (nA,3) unwrapped atoms, cart (nM,3) centroids."""
    dev = pos.device
    h = _heights(Lt)
    Rm = bt.mol_R                                                                      # (nM,)
    rc_max = r + 2 * float(Rm.max())
    n = torch.clamp(torch.floor(rc_max / h.clamp(min=1e-3)).long() + 1, max=6)        # (B,3)
    S = _shift_grid(int(n.max()), dev)
    okS = (S.abs()[None] <= n[:, None, :]).all(-1)
    shifts = torch.einsum("sk,bkj->bsj", S.to(f64), Lt)                                # (B,S,3)
    P = bt.mol_pad.clamp(min=0); valid = bt.mol_pad >= 0
    X = cart[P]
    D = X[:, None, :, None, :] + shifts[:, None, None] - X[:, :, None, None, :]        # c_j + s - c_i
    d = D.norm(dim=-1)
    cut = r + Rm[P][:, :, None, None] + Rm[P][:, None, :, None]
    zero = (S == 0).all(-1)
    eye = torch.eye(bt.Mmax, dtype=torch.bool, device=dev)
    ok = valid[:, :, None, None] & valid[:, None, :, None] & okS[:, None, None, :] \
        & ~(eye[None, :, :, None] & zero[None, None, None, :]) & (d < cut)
    b_, i_, j_, s_ = torch.nonzero(ok, as_tuple=True)
    mi, mj, sh = P[b_, i_], P[b_, j_], shifts[b_, s_]                                  # receiving i, sending j
    na_i, na_j = bt.mol_na[mi], bt.mol_na[mj]
    cnt = na_i * na_j
    out_s, out_d, out_v, out_r = [], [], [], []
    csum = torch.cumsum(cnt, 0)
    p0 = 0
    while p0 < len(cnt):
        base = int(csum[p0 - 1]) if p0 else 0
        p1 = int(torch.searchsorted(csum, torch.tensor(base + chunk, device=dev, dtype=csum.dtype)))
        p1 = max(p1, p0 + 1); p1 = min(p1, len(cnt))
        c = cnt[p0:p1]
        pid = torch.repeat_interleave(torch.arange(p0, p1, device=dev), c)
        q = torch.arange(int(c.sum()), device=dev) - (torch.cumsum(c, 0) - c).repeat_interleave(c)
        ai = bt.mol_aoff[mi[pid]] + torch.div(q, na_j[pid], rounding_mode="floor")
        aj = bt.mol_aoff[mj[pid]] + q % na_j[pid]
        v = pos[ai] - pos[aj] - sh[pid]                                               # pos_i - (pos_j + sL)
        dd = v.norm(dim=-1)
        m = dd < r
        out_s.append(aj[m]); out_d.append(ai[m]); out_v.append(v[m]); out_r.append(dd[m])
        p0 = p1
    src, dst, vec, dist = torch.cat(out_s), torch.cat(out_d), torch.cat(out_v), torch.cat(out_r)
    if k_max and len(dst):
        o = torch.argsort(dist); o = o[torch.argsort(dst[o], stable=True)]           # by dst, then distance
        src, dst, vec = src[o], dst[o], vec[o]
        first = torch.searchsorted(dst, dst, right=False)
        rank = torch.arange(len(dst), device=dev) - first
        m = rank < k_max
        src, dst, vec = src[m], dst[m], vec[m]
    return src, dst, vec


def wrapped_cart_score(dx, L, sigma, nmax_cap=6):
    """batched torch version of Schedules.wrapped_cart_score: dx (B,N,3), L (B,3,3), sigma (B,)"""
    h = _heights(L)
    f = torch.einsum("bnk,bkj->bnj", dx, torch.linalg.inv(L))
    dx = dx - torch.einsum("bnk,bkj->bnj", torch.round(f), L)
    n = torch.clamp(torch.ceil(4 * sigma[:, None] / h.clamp(min=1e-3)).long() + 1, max=nmax_cap)
    nm = n.max(0).values.cpu().numpy()
    S = torch.stack(torch.meshgrid(*[torch.arange(-k, k + 1, device=dx.device) for k in nm], indexing="ij"), -1).reshape(-1, 3)
    okS = (S.abs()[None] <= n[:, None, :]).all(-1)                                     # (B,S)
    x = dx[:, :, None, :] + torch.einsum("sk,bkj->bsj", S.to(f64), L)[:, None]           # (B,N,S,3)
    lw = -(x ** 2).sum(-1) / (2 * sigma[:, None, None] ** 2)
    lw = lw.masked_fill(~okS[:, None, :], -1e300)
    lw = lw - lw.max(-1, keepdim=True).values
    wgt = torch.exp(lw); wgt = wgt / wgt.sum(-1, keepdim=True)
    return -(wgt[..., None] * x).sum(2) / sigma[:, None, None] ** 2


def sx_e2(sigma_x, L, n_mc=128, chunk=8):
    """batched Schedules.sx_e2 (same fixed MC sample, rng seed 0)"""
    B = len(sigma_x)
    hmin = _heights(L).min(-1).values
    out = 1.0 / sigma_x ** 2
    need = torch.nonzero(sigma_x >= 0.15 * hmin).flatten()
    if len(need):
        z = torch.from_numpy(np.random.default_rng(0).normal(size=(n_mc, 3))).to(L.device)
        for i in range(0, len(need), chunk):
            q = need[i:i + chunk]
            dx = z[None] * sigma_x[q][:, None, None]
            sc = wrapped_cart_score(dx, L[q], sigma_x[q])
            out[q] = (sc ** 2).mean((1, 2)).clamp(min=1e-12)
    return out


def _sym(B, gen, dev, mg):
    G = torch.randn(B, 3, 3, generator=gen, device=dev, dtype=f64)
    if mg:
        E = (G + G.transpose(1, 2)) / math.sqrt(2)
        E = E - torch.diag_embed(torch.diagonal(E, dim1=1, dim2=2)) + torch.diag_embed(torch.diagonal(G, dim1=1, dim2=2))
        return E
    return (G + G.transpose(1, 2)) / 2


X0_LO = torch.full((3, 3), -2.0, dtype=f64); X0_LO.fill_diagonal_(-4.0)
X0_HI = torch.full((3, 3), 2.0, dtype=f64); X0_HI.fill_diagonal_(12.0)


def lat_posterior(x, eps, ab_t, ab_s, noise):
    """batched sample_diff.lat_posterior (clipped x0 prediction)"""
    x0 = (x - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t)
    x0 = torch.maximum(torch.minimum(x0, X0_HI.to(x.device)), X0_LO.to(x.device))
    alpha = ab_t / ab_s; beta = 1 - alpha
    m = math.sqrt(ab_s) * beta / (1 - ab_t) * x0 + math.sqrt(alpha) * (1 - ab_s) / (1 - ab_t) * x
    if ab_s < 1:
        m = m + math.sqrt(beta * (1 - ab_s) / (1 - ab_t)) * noise()
    return m


def polar(l):
    U, S, _ = torch.linalg.svd(l)
    return (U * S[:, None, :]) @ U.transpose(1, 2)


class GPUSampler:
    def __init__(self, net, crystals, sched, r_inter=15.0, r_atom=0.0, dev="cuda", seed=0):
        assert not sched.mirror, "GPU sampler: no-mirror models only (fixed handedness)"
        self.net, self.sched, self.r, self.ra, self.dev = net, sched, r_inter, r_atom, dev
        self.disp = bool(getattr(net, "atom_disp", False)); self.tors = bool(getattr(net, "tors", False))
        if self.disp:   # atomic displacement diffusion: every block copy is its own type (its shape changes)
            crystals = [dict(c, types=[c["types"][mt] for mt in c["mtype"]], mtype=np.arange(len(c["mtype"]))) for c in crystals]
        if self.tors:   # torsion diffusion (equicg/tordiff.py): every copy its own type; linker flag and connection-point features
            from . import tordiff as TD
            self.nodes = bool(getattr(net, "node_heads", False))     # metal clusters also have torsions and residuals
            crystals = [dict(c, types=[dict(c["types"][mt], _linker=c["kinds"][k] == "linker" or (self.nodes and c["kinds"][k] == "node"),
                                            _node=c["kinds"][k] == "node", feat=TD.feat_of(c["types"][mt]))
                                       for k, mt in enumerate(c["mtype"])], mtype=np.arange(len(c["mtype"]))) for c in crystals]
        self.bt = Batch(crystals, dev)
        self.gen = torch.Generator(device=dev); self.gen.manual_seed(seed)
        bt = self.bt
        self.l = torch.eye(3, dtype=f64, device=dev).repeat(bt.B, 1, 1) + sched.sigma_L * _sym(bt.B, self.gen, dev, sched.mattergen)
        if _dd.SHAPE is not None:   # flow matching with the shape prior: predicted stretches on uniformly random axes
            assert sched.flow, 'the shape prior is a flow-matching prior'
            sp = torch.tensor(np.array([_dd.SHAPE.predict(c) for c in crystals]), dtype=f64, device=dev)
            sp = sp + torch.tensor(_dd.SHAPE.res, dtype=f64, device=dev) * torch.randn(bt.B, 3, generator=self.gen, device=dev, dtype=f64)
            Q = torch.linalg.qr(torch.randn(bt.B, 3, 3, generator=self.gen, device=dev, dtype=f64))[0]
            self.l = torch.einsum('bij,bj,bkj->bik', Q, torch.exp(sp), Q)
        self.F = torch.rand(bt.nM, 3, generator=self.gen, device=dev, dtype=f64)
        q = torch.randn(bt.nM, 4, generator=self.gen, device=dev, dtype=f64); q = q / q.norm(dim=1, keepdim=True)
        w_, x_, y_, z_ = q.unbind(1)
        self.R = torch.stack([torch.stack([1-2*(y_*y_+z_*z_), 2*(x_*y_-z_*w_), 2*(x_*z_+y_*w_)], -1),
                              torch.stack([2*(x_*y_+z_*w_), 1-2*(x_*x_+z_*z_), 2*(y_*z_-x_*w_)], -1),
                              torch.stack([2*(x_*z_-y_*w_), 2*(y_*z_+x_*w_), 1-2*(x_*x_+y_*y_)], -1)], 1)
        self.multi = (bt.Mt > 1)
        # molecule-type features (SevenNet scalars -> GeoPool in the molecule's own frame) do not depend on
        # the state: compute once; every step only rotates them to the copies (Wigner D, parity for mirrors)
        if self.disp:
            from . import atomdisp as AD
            self.AD = AD
            ci, cj, cd, off = [], [], [], 0
            for c in crystals:
                for ty in c["types"]:
                    i, j, d0 = AD.pairs_of(ty["z"], ty["xyz"]); ci.append(i + off); cj.append(j + off); cd.append(d0); off += len(ty["z"])
            self.ci = torch.from_numpy(np.concatenate(ci)).to(dev); self.cj = torch.from_numpy(np.concatenate(cj)).to(dev)
            self.cd = torch.from_numpy(np.concatenate(cd)).to(dev)
            # candidate intra-block atom pairs (all ordered pairs of one block), filtered by distance every step
            ia, ib = [], []
            for n, o in zip(bt.mol_na.tolist(), bt.mol_aoff.tolist()):
                if n > 1:
                    a_, b_ = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij"); m_ = a_ != b_
                    ia.append(a_[m_] + o); ib.append(b_[m_] + o)
            self.ia = torch.cat(ia).to(dev) if ia else torch.zeros(0, dtype=torch.long, device=dev)
            self.ib = torch.cat(ib).to(dev) if ib else torch.zeros(0, dtype=torch.long, device=dev)
            self.X0 = bt.arel0                                     # templates, block frame (Na,3) f64
            e = AD.project_rigid_t(torch.randn(self.X0.shape, generator=self.gen, device=dev, dtype=f64), self.X0, bt.amol, bt.nM)
            P = AD.bound_t(self.X0 + AD.SU_MAX * e, self.ci, self.cj, self.cd)
            self.U = AD.project_rigid_t(P - self.X0, self.X0, bt.amol, bt.nM)
        if self.tors:
            self.TD = TD; types = [ty for c in crystals for ty in c["types"]]
            self.tb = TorsBatch_(types, bt.mol_aoff.tolist(), dev)
            self.X0 = bt.arel0
            ia, ib = [], []
            for n, o in zip(bt.mol_na.tolist(), bt.mol_aoff.tolist()):
                if n > 1:
                    a_, b_ = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij"); m_ = a_ != b_
                    ia.append(a_[m_] + o); ib.append(b_[m_] + o)
            self.ia = torch.cat(ia).to(dev) if ia else torch.zeros(0, dtype=torch.long, device=dev)
            self.ib = torch.cat(ib).to(dev) if ib else torch.zeros(0, dtype=torch.long, device=dev)
            lk = torch.tensor([float(ty["_linker"] and len(ty["z"]) > 1) for ty in types], device=dev, dtype=f64)
            if self.nodes:   # the training rule of the checkpoint (tordiff.tors_noise): clusters n > 1, linkers n >= 4 (n > 1 with --res_small)
                nmin = 2 if getattr(net, "res_small", False) else 4
                lk = torch.tensor([float(len(ty["z"]) >= (2 if ty["_node"] else nmin) and ty["_linker"]) for ty in types], device=dev, dtype=f64)
                self.mnode = torch.tensor([float(ty["_node"]) for ty in types], device=dev, dtype=torch.float32)
            self.umask = lk[bt.amol] * float(TD.RES)
            nf = self.tb.n.to(f64)
            self.theta = (torch.rand(self.tb.nb, generator=self.gen, device=dev, dtype=f64) * 2 - 1) * math.pi   # uniform
            self.delta = self.theta / nf if self.tb.nb else torch.zeros(0, device=dev, dtype=f64)
            self.Rt = TD.S_R_MAX * torch.randn(self.X0.shape, generator=self.gen, device=dev, dtype=f64) * self.umask[:, None]
            self.make_shape()
        with torch.no_grad():
            self.arch1b = hasattr(net, "type_atoms")     # equicg/diffusion1b.py: atom features are computed inside the network
            if getattr(net, "atom_net", None) is not None and not self.arch1b:   # fine-tuned atom features: computed once, replace the stored ones
                ex = getattr(net, 'feat_extra', 0); old_feat = bt.feat
                bt.feat = (net.atom_net(bt.z, bt.xyz, bt.atom2type, nh=bt.nh) if getattr(net.atom_net, "n_h", 0) else net.atom_net(bt.z, bt.xyz, bt.atom2type)).to(bt.feat.dtype)
                if ex:
                    bt.feat = torch.cat([bt.feat, old_feat[:, -ex:].to(bt.feat.dtype)], 1)
            self.type_feats = None if self.arch1b else net.type_features(dict(feat=bt.feat, n_types=bt.n_types, atom2type=bt.atom2type, xyz=bt.xyz))
            self.type_atoms = None

    def make_shape(self):
        """current block shapes (Na,3, block frame, centred) from the torsions and the residuals"""
        bt = self.bt
        self.Q, c = self.tb.transforms(self.X0, self.delta)
        P = torch.einsum("aij,aj->ai", self.Q, self.X0 + self.Rt) + c
        self.shape = P - bt.scatter_mean(P, bt.amol, bt.nM)[bt.amol]

    def tors_step(self, t, s):
        """torsions (reverse SDE of the wrapped normal on theta = nfold delta) and residuals (deterministic) from t to s"""
        TD, bt = self.TD, self.bt
        if self.tb.nb:
            st = TD.s_tau(t); ss = TD.s_tau(s) if s > 0 else 0.0
            score = self.sT * float(TD.norm_tau(st)) / st
            dv = st ** 2 - ss ** 2; th = self.theta + dv * score
            if s > 0:
                th = th + math.sqrt(dv) * torch.randn(th.shape, generator=self.gen, device=self.dev, dtype=f64)
            self.theta = torch.remainder(th + math.pi, 2 * math.pi) - math.pi; self.delta = self.theta / self.tb.n.to(f64)
        rt = TD.s_r(t); rs = TD.s_r(s) if s > 0 else 0.0
        e = bt.hand[bt.amol][:, None] * torch.einsum("aj,ajk->ak", self.eU, self.R_eval[bt.amol])        # lab -> block frame
        e = e * (4.0 / e.norm(dim=1, keepdim=True).clamp(min=4.0))
        e = torch.einsum("aji,aj->ai", self.Q, e)                                                     # -> template frame
        self.Rt = self.Rt - (rt - rs) * e * self.umask[:, None]
        self.make_shape()

    def zm(self):
        """zero-mean (per crystal) Gaussian (nM,3)"""
        z = torch.randn(self.bt.nM, 3, generator=self.gen, device=self.dev, dtype=f64)
        return z - self.bt.scatter_mean(z, self.bt.mol2crys, self.bt.B)[self.bt.mol2crys]

    def per_crys_norm(self, x):
        return torch.zeros(self.bt.B, device=x.device, dtype=x.dtype).index_add_(0, self.bt.mol2crys, (x ** 2).sum(1)).sqrt()

    def batch(self, t):
        bt = self.bt
        Lt = self.l * bt.mu[:, None, None]
        cart = torch.einsum("mk,mkj->mj", self.F, Lt[bt.mol2crys])
        src, dst, vec = mol_edges(bt, cart, Lt, self.r)
        b = dict(feat=bt.feat, xyz=(self.X0 + self.U).float() if self.disp else (self.shape.float() if self.tors else bt.xyz), atom2type=bt.atom2type, mol_type=bt.mol_type, mol2crys=bt.mol2crys,
                 rot=self.R.float(), hand=bt.hand.float(), chiral=bt.chiral,
                 edge_src=src, edge_dst=dst, edge_vec=vec.float(),
                 t=torch.full((bt.B,), float(t), device=self.dev), lat_t=self.l.float(),
                 logvol=torch.log(torch.linalg.det(self.l).abs().clamp(min=1e-6)).float(),
                 mu=bt.mu.float(), natoms=bt.natoms.float(), n_types=bt.n_types, n_crystals=bt.B, z=bt.z)
        if self.ra > 0:
            shape = self.X0 + self.U if self.disp else (self.shape if self.tors else bt.arel0)
            rel = bt.hand[bt.amol][:, None] * torch.einsum("ak,ajk->aj", shape, self.R[bt.amol])  # h R Xbar
            pos = cart[bt.amol] + rel
            asrc, adst, avec = atom_edges(bt, pos, cart, Lt, self.ra)
            b.update(arel=rel.float(), atidx=bt.atidx, amol=bt.amol, asrc=asrc, adst=adst, avec=avec.float())
            if self.disp:
                iv = rel[self.ib] - rel[self.ia]; keep = iv.norm(dim=1) < self.AD.R_INTRA   # vec = pos[dst] - pos[src]
                rel0 = bt.hand[bt.amol][:, None] * torch.einsum("ak,ajk->aj", self.X0, self.R[bt.amol])
                b.update(isrc=self.ia[keep], idst=self.ib[keep], ivec=iv[keep].float(), arel0=rel0.float())
            if self.tors:
                iv = rel[self.ib] - rel[self.ia]; keep = iv.norm(dim=1) < 5.0
                tb = self.tb
                b.update(isrc=self.ia[keep], idst=self.ib[keep], ivec=iv[keep].float(), tb_j=tb.j, tb_k=tb.k, tb_n=tb.n, tb_mol=tb.mol,
                         tm_bond=tb.mb, tm_atom=tb.ma)
                if self.nodes: b["mnode"] = self.mnode
        return b

    @torch.no_grad()
    def evaluate(self, t):
        if self.tors:
            o = self.net(self.batch(t))
            self.eU = o["eps_U"].double(); self.sT = o["score_T"].double()
            return o["score_F"].double(), o["score_R"].double(), o["eps_L"].double()
        if self.disp:   # shapes change every step: type (= copy) features are recomputed inside the network
            o = self.net(self.batch(t))
            self.eU = o["eps_U"].double()
            return o["score_F"].double(), o["score_R"].double(), o["eps_L"].double()
        if self.arch1b:   # rigid blocks: the atom features of the block types do not change, computed once
            b = self.batch(t)
            if self.type_atoms is None: self.type_atoms = self.net.type_atoms(b)
            ta = self.type_atoms; self.net.type_atoms = lambda b_: ta
            try:
                o = self.net(b)
            finally:
                del self.net.type_atoms
            return o["score_F"].double(), o["score_R"].double(), o["eps_L"].double()
        tf = self.type_feats
        self.net.type_features = lambda b: tf          # instance override: cached type features
        try:
            o = self.net(self.batch(t))
        finally:
            del self.net.type_features
        return o["score_F"].double(), o["score_R"].double(), o["eps_L"].double()

    def disp_step(self, t, s):
        """atomic displacements from noise level t to s (equicg/atomdisp.py): u_s = bound(u0_hat + (sig_s / sig_t)(u_t - u0_hat))"""
        AD, bt = self.AD, self.bt
        st = AD.sigma_u(t); ss = AD.sigma_u(s) if s > 0 else 0.0
        eps = bt.hand[bt.amol][:, None] * torch.einsum("aj,ajk->ak", self.eU, self.R_eval[bt.amol])   # lab -> block frame
        eps = eps * (4.0 / eps.norm(dim=1, keepdim=True).clamp(min=4.0))        # outlier guard: |prediction| <= 4 (unit-scale target)
        U = self.U - (st - ss) * eps
        if s > 0:
            P = AD.bound_t(self.X0 + U, self.ci, self.cj, self.cd)
            U = AD.project_rigid_t(P - self.X0, self.X0, bt.amol, bt.nM)
        self.U = U

    def rot_step(self, sR, sr_t, sr_s):
        sched = self.sched
        nR = math.sqrt(float(sched.sr_e2(np.array([sr_t]))[0]) / 3)
        dr = sr_t ** 2 - sr_s ** 2
        w = dr * sR * nR
        if sr_s > 0:
            w = w + math.sqrt(dr) * torch.randn(w.shape, generator=self.gen, device=self.dev, dtype=f64)
        self.R = so3_exp(w) @ self.R

    @torch.no_grad()
    def run(self, steps=1000, snr_pos=0.4, snr_cell=0.2, corrector=True, eps_t=1e-3, log_every=0):
        if getattr(self.sched, "flow", False):
            self._run_fm(steps, t0=1.0)
        elif self.sched.mattergen:
            self._run_mg(steps, snr_pos, snr_cell, corrector, eps_t, log_every)
        else:
            self._run_ct(steps, log_every)
        return self.result()

    def _run_ct(self, steps, log_every):
        sched, bt = self.sched, self.bt
        ts = np.linspace(1.0, 0.0, steps + 1)
        sym = lambda: _sym(bt.B, self.gen, self.dev, False)
        fs = torch.where(self.multi, torch.sqrt(bt.Mt / (bt.Mt - 1).clamp(min=1)), torch.full_like(bt.Mt, float("inf")))
        for k in range(steps):
            t, s = ts[k], ts[k + 1]
            sF, sR, eL = self.evaluate(t)
            if self.disp or self.tors:
                self.R_eval = self.R.clone()
            abL_t = float(sched.alpha_bar_L(t)); abL_s = float(sched.alpha_bar_L(s)) if s > 0 else 1.0
            sf_t = sched.sigma_F(t); sf_s = sched.sigma_F(s) if s > 0 else 0.0
            sr_t = sched.sigma_R(t); sr_s = sched.sigma_R(s) if s > 0 else 0.0
            Lt_cur = self.l * bt.mu[:, None, None]
            # lattice
            x = (self.l - torch.eye(3, dtype=f64, device=self.dev)) / sched.sigma_L
            self.l = torch.eye(3, dtype=f64, device=self.dev) + sched.sigma_L * lat_posterior(x, eL, abL_t, abL_s, sym)
            # centroids (Cartesian VE, zero-mean)
            sx = sf_t * bt.mu
            dv = ((sf_t * bt.mu) ** 2 - (sf_s * bt.mu) ** 2)[bt.mol2crys][:, None]
            nrm = (torch.sqrt(sx_e2(sx, Lt_cur)) / fs)[bt.mol2crys][:, None]
            dx = dv * sF * nrm
            if s > 0:
                dx = dx + dv.sqrt() * self.zm()
            self.F = (self.F + torch.einsum("mk,mkj->mj", dx, torch.linalg.inv(Lt_cur)[bt.mol2crys])) % 1.0
            self.rot_step(sR, sr_t, sr_s)
            if self.disp:
                self.disp_step(t, s)
            if self.tors:
                self.tors_step(t, s)
            if log_every and k % log_every == 0:
                print(f"  step {k}/{steps}", flush=True)

    def _run_fm(self, steps, t0=1.0):
        """rigid-body flow matching: Euler steps of the predicted velocities (pointing to the data) from t0 to 0
        (cg/diffdata.make_noisy_fm targets: lattice in sigma_L units, centroids Cartesian/mu / FM_CF, rotations / FM_CR)"""
        from .diffdata import FM_CF, FM_CR
        sched, bt = self.sched, self.bt
        ts = np.linspace(t0, 0.0, steps + 1)
        mcol = self.multi[bt.mol2crys][:, None]
        for k in range(steps):
            t, dt = float(ts[k]), float(ts[k] - ts[k + 1])
            vF, vR, vL = self.evaluate(t)
            Lt = self.l * bt.mu[:, None, None]
            dx = dt * FM_CF * vF * bt.mu[bt.mol2crys][:, None]                       # Cartesian (A)
            self.F = torch.where(mcol, (self.F + torch.einsum("mk,mkj->mj", dx, torch.linalg.inv(Lt)[bt.mol2crys])) % 1.0, self.F)
            self.R = so3_exp(dt * FM_CR * vR) @ self.R
            self.l = self.l + dt * sched.sigma_L * vL
        self.l = polar(self.l)

    def _run_mg(self, steps, snr_pos, snr_cell, corrector, eps_t, log_every):
        sched, bt = self.sched, self.bt
        I3 = torch.eye(3, dtype=f64, device=self.dev)
        sym = lambda: _sym(bt.B, self.gen, self.dev, True)
        ts = np.linspace(1.0, eps_t, steps)
        mcol = self.multi[bt.mol2crys][:, None]
        for k in range(steps):
            t = ts[k]; s = ts[k + 1] if k + 1 < steps else 0.0
            ab_t = float(sched.alpha_bar_L(t)); ab_s = float(sched.alpha_bar_L(s)) if s > 0 else 1.0
            alpha = ab_t / ab_s
            sr_t = sched.sigma_R(t); sr_s = sched.sigma_R(s) if s > 0 else 0.0
            sig_t = torch.as_tensor(sched.sigma_frac(t, bt.natoms.cpu().numpy()), device=self.dev, dtype=f64)
            if corrector:
                sF, sR, eL = self.evaluate(t)
                sc = sF / sig_t[bt.mol2crys][:, None]; z = self.zm()
                e = 2 * (snr_pos * self.per_crys_norm(z) / self.per_crys_norm(sc).clamp(min=1e-12)) ** 2
                e = e[bt.mol2crys][:, None]
                self.F = torch.where(mcol, (self.F + e * sc + torch.sqrt(2 * e) * z) % 1.0, self.F)
                x = (self.l - I3) / sched.sigma_L
                scl = -eL / math.sqrt(1 - ab_t); zl = sym()
                el = 2 * alpha * (snr_cell * zl.flatten(1).norm(dim=1) / scl.flatten(1).norm(dim=1).clamp(min=1e-12)) ** 2
                el = el[:, None, None]
                self.l = polar(I3 + sched.sigma_L * (x + el * scl + torch.sqrt(2 * el) * zl))
            sF, sR, eL = self.evaluate(t)
            x = (self.l - I3) / sched.sigma_L
            self.l = I3 + sched.sigma_L * lat_posterior(x, eL, ab_t, ab_s, sym)
            sg_s = (torch.as_tensor(sched.sigma_frac(s, bt.natoms.cpu().numpy()), device=self.dev, dtype=f64)
                    if s > 0 else torch.zeros_like(sig_t))
            dv = (sig_t ** 2 - sg_s ** 2)[bt.mol2crys][:, None]
            dF = dv * sF / sig_t[bt.mol2crys][:, None]
            if s > 0:
                dF = dF + torch.sqrt(dv * (sg_s ** 2 / sig_t ** 2)[bt.mol2crys][:, None]) * self.zm()
            self.F = torch.where(mcol, (self.F + dF) % 1.0, self.F)
            self.rot_step(sR, sr_t, sr_s)
            if log_every and k % log_every == 0:
                print(f"  step {k}/{steps}", flush=True)
        self.l = polar(self.l)

    def result(self):
        bt = self.bt
        l = self.l.cpu().numpy(); F = self.F.cpu().numpy(); R = self.R.cpu().numpy(); h = bt.hand.cpu().numpy()
        mu = bt.mu.cpu().numpy()
        out = []
        for bi in range(bt.B):
            a, m = bt.mol_off[bi], bt.M[bi]
            out.append(dict(l=l[bi], mu=float(mu[bi]), F=F[a:a + m], R=R[a:a + m], h=h[a:a + m]))
        if self.disp or self.tors:   # explicit atoms: centroid + h (shape) R^T, in the order of the blocks
            Lt = self.l * bt.mu[:, None, None]
            cart = torch.einsum("mk,mkj->mj", self.F, Lt[bt.mol2crys])
            shp = self.X0 + self.U if self.disp else self.shape
            rel = bt.hand[bt.amol][:, None] * torch.einsum("ak,ajk->aj", shp, self.R[bt.amol])
            pos = (cart[bt.amol] + rel).cpu().numpy(); Z = bt.z.cpu().numpy(); am = bt.amol.cpu().numpy()
            U = (shp - self.X0).cpu().numpy()
            for bi in range(bt.B):
                o, n = bt.atom_off[bi], bt.Na[bi]
                out[bi].update(pos=pos[o:o + n], Z=Z[o:o + n], blk=am[o:o + n] - bt.mol_off[bi], U=U[o:o + n])
        return out


from .tordiff import TorsBatch as TorsBatch_
