"""Rigid-molecule crystal diffusion (DiffCSP / MatterGen style) on top of the CG MLIP architecture.

State of a crystal with M rigid molecules (types and handedness fixed = the conditioning, as the
composition in DiffCSP's CSP task):
  lattice  : symmetric 3x3 matrix L (rows = lattice vectors; polar gauge, see build_rigid.py),
             handled in units of mu = (natoms * v_atom)^(1/3):  l = L / mu
  centroid : fractional coordinates F (M,3) on the 3-torus
  rotation : R_i in SO(3) (M,3,3); atoms of molecule i = c_i + h_i * Xbar_type @ R_i^T

Forward (noising) processes, t in [0,1]:
  lattice  : DDPM (DiffCSP, cosine schedule) with MatterGen's mean-reverting prior (a cube of the
             expected volume) so noisy cells stay physical for a cutoff graph:
               l_t = sqrt(ab) l_0 + (1 - sqrt(ab)) I + sqrt(1 - ab) sigma_L E,  E symmetric Gaussian
  centroids: CARTESIAN periodic (wrapped) Gaussian VE in the current cell (MatterGen-style Cartesian
             score): x_t = x_0 + sigma_x eps, sigma_x(t) = mu * s_min (s_max/s_min)^t, wrapped by the cell
  rotation : IGSO(3) VE (DiffDock), R_t = exp(omega) R_0 (lab-frame left multiplication),
             sigma_R(t) = r_min (r_max/r_min)^t

Network outputs per molecule (equivariant, all from irreps of the inter network):
  1x1o  translation score vector v_i (Cartesian, compared directly with the Cartesian target)
  1x1e  rotation score (axial vector, even parity) in the lab-frame tangent space of R_i
  1x0e+1x2e  lattice tensor contribution T_i (symmetric 3x3, in A); the crystal's lattice noise
             prediction is the SUM over molecules, compared with the absolute lattice noise
             sigma_L * mu * E (mu = (N v_atom)^(1/3), i.e. proportional to N^(1/3), N = atoms in the cell)
All three targets are normalised to unit variance per component.
"""
from __future__ import annotations
import math
import os
import numpy as np
import torch
import torch.nn as nn
from e3nn import o3
from e3nn.nn import FullyConnectedNet
from .nn import FlashConv, bessel_basis, poly_cutoff
from .model import GeoPool, sh_of


# ----------------------------------------------------------------------------------------------
# schedules / score tables
# ----------------------------------------------------------------------------------------------
class Schedules:
    def __init__(self, sigma_L=0.2, sf_min=0.005, sf_max=0.5, sr_min=0.01, sr_max=1.65,
                 n_grid=400, igso_L=2000, mattergen=False, lat_sched="cosine", lat_s0=0.035, lat_rate=100.0,
                 mirror=True, flow=False):
        # flow=True: rigid-body flow matching (equicg/diffdata.make_noisy_fm, GPUSampler._run_fm) instead of diffusion
        self.flow = flow
        # mattergen=True (MatterGen, Zeni et al. 2025, as in microsoft/mattergen):
        #   lattice  VP SDE with linear beta 0.1 -> 20, limit = cube of volume N v_atom, limit std
        #            per entry = MatterGen's relative value 0.193 of the cube side
        #   centroids FRACTIONAL wrapped VE, sigma = 0.01 (5/0.01)^t N^(-1/3) (N = atoms)
        self.mattergen = mattergen
        # lat_sched "loglin": lattice noise std sqrt(1 - ab_L) = min(1, s0 * rate^t), the same log-linear growth
        # as the centroid (100^t) noise, so all three noises distort the inter-molecular contacts by similar
        # amounts at every t (with the cosine schedule the lattice dominated them 4-8x from t ~ 0.1 on and is
        # fully noised by t ~ 0.4, hiding the orientation/position signal). Handedness keeps alpha_bar.
        self.lat_sched, self.lat_s0, self.lat_rate = lat_sched, lat_s0, lat_rate
        # mirror=False: no handedness noise; each copy's handedness is fixed conditioning (like the types)
        self.mirror = mirror
        if mattergen:
            # MatterGen limit std 0.5 N^(1/3) A on a cube of side (N/rho)^(1/3), rho = 0.0577 /A^3 (inorganic):
            # RELATIVE std 0.5 * 0.0577^(1/3) = 0.193 of the cube side, kept here (our cells are denser;
            # the absolute 0.5 N^(1/3) would be 0.231 relative and collapse 1.5% of prior cells)
            sigma_L = 0.5 * 0.05771451654022283 ** (1 / 3)
            self.beta0, self.beta1 = 0.1, 20.0
            self.mg_smin, self.mg_smax = 0.01, 5.0
        self.sigma_L = sigma_L
        self.sf_min, self.sf_max, self.sr_min, self.sr_max = sf_min, sf_max, sr_min, sr_max
        # wrapped-normal (1D) expected squared score per sigma, on a log grid
        self.sf_grid = np.exp(np.linspace(np.log(sf_min), np.log(sf_max), n_grid))
        d = np.linspace(-0.5, 0.5, 4001)
        self.sf_norm = np.array([self._wn_e2(d, s) for s in self.sf_grid])
        # wider grid (sigma / period up to 1.5) for the Cartesian-score normalisation in thin cells
        self.sn_grid = np.exp(np.linspace(np.log(1e-3), np.log(1.5), 300))
        self.sn_norm = np.array([self._wn_e2(d, s) if s < 0.004 else self._wn_e2(np.linspace(-0.5, 0.5, 2001), s)
                                 for s in self.sn_grid])
        # IGSO(3) tables: angle CDF (for sampling), d log f / d omega, expected |score|^2
        self.sr_grid = np.exp(np.linspace(np.log(sr_min), np.log(sr_max), n_grid))
        self.om = np.linspace(1e-4, math.pi, 2000)
        key = f"{sr_min}_{sr_max}_{n_grid}_{igso_L}"
        cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), f".igso3_{key}.npz")
        try:
            z = np.load(cache)
            self.r_cdf, self.r_dlog, self.r_e2 = z["cdf"], z["dlog"], z["e2"]
        except Exception:
            self._igso3_tables(igso_L)
            try:
                np.savez(cache + ".tmp.npz", cdf=self.r_cdf, dlog=self.r_dlog, e2=self.r_e2)
                os.replace(cache + ".tmp.npz", cache)
            except OSError:
                pass

    # ---------------- time -> sigma
    def sigma_frac(self, t, natoms):
        """MatterGen fractional-coordinate noise (NumAtomsVarianceAdjustedWrappedVESDE)."""
        return self.mg_smin * (self.mg_smax / self.mg_smin) ** t * natoms ** (-1 / 3)

    def alpha_bar_L(self, t):
        """Signal fraction of the lattice process: loglin (matched), MatterGen VP-linear, or cosine."""
        if self.lat_sched == "loglin":
            s = np.minimum(1.0, self.lat_s0 * self.lat_rate ** np.asarray(t, dtype=float))
            return np.clip(1 - s * s, 1e-5, 1.0)
        if self.mattergen:  # VP, linear beta: sqrt(ab) = exp(-t^2 (b1-b0)/4 - t b0/2)
            t = np.asarray(t, dtype=float)
            return np.clip(np.exp(-0.5 * t * t * (self.beta1 - self.beta0) - t * self.beta0), 1e-5, 1.0)
        return self.alpha_bar(t)

    def alpha_bar(self, t):
        """Cosine schedule; used for the handedness flips in every mode (and the lattice when lat_sched=cosine)."""
        s = 0.008
        f = lambda x: np.cos((x + s) / (1 + s) * math.pi / 2) ** 2
        return np.clip(f(t) / f(0.0), 1e-5, 1.0)

    def sigma_F(self, t):
        return self.sf_min * (self.sf_max / self.sf_min) ** t

    def sigma_R(self, t):
        return self.sr_min * (self.sr_max / self.sr_min) ** t

    # ---------------- wrapped normal
    @staticmethod
    def wn_score(d, sigma, K=4):
        """d log p / d x for the wrapped normal centred at 0, evaluated at displacement d (any shape)."""
        k = np.arange(-K, K + 1)
        x = d[..., None] + k
        w = np.exp(-(x ** 2) / (2 * sigma[..., None] ** 2) + 0.0)
        return (-(x / sigma[..., None] ** 2) * w).sum(-1) / np.maximum(w.sum(-1), 1e-300)

    def _wn_e2(self, d, s):
        k = np.arange(-4, 5)
        x = d[:, None] + k
        p = np.exp(-(x ** 2) / (2 * s * s)).sum(1)
        p /= np.trapezoid(p, d)
        sc = self.wn_score(d, np.full_like(d, s))
        return float(np.trapezoid(p * sc * sc, d))

    @staticmethod
    def wrapped_cart_score(dx, L, sigma, nmax_cap=6):
        """Score d log p / dx of the periodic Gaussian sum_k N(dx + k L; 0, sigma^2 I) (Cartesian, A^-1).
        dx (M,3) Cartesian displacement (any image), L (3,3) rows = lattice vectors. Images per axis are
        chosen from the plane spacings so that thin cells at large sigma are still summed correctly."""
        V = abs(np.linalg.det(L)); a, b, c = L
        h = np.array([V / np.linalg.norm(np.cross(b, c)), V / np.linalg.norm(np.cross(c, a)),
                      V / np.linalg.norm(np.cross(a, b))])
        f = np.linalg.solve(L.T, dx.T).T
        dx = dx - np.round(f) @ L                                   # nearest image first
        n = np.minimum(np.ceil(4 * sigma / np.maximum(h, 1e-3)).astype(int) + 1, nmax_cap)
        k = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
        x = dx[:, None, :] + (k @ L)[None]                       # (M, K, 3)
        lw = -(x ** 2).sum(-1) / (2 * sigma ** 2)
        lw -= lw.max(1, keepdims=True)
        w = np.exp(lw); w /= w.sum(1, keepdims=True)
        return -(w[..., None] * x).sum(1) / sigma ** 2

    def sx_e2(self, sigma_x, L, n_mc=128):
        """Per-component E[score^2] of the Cartesian periodic Gaussian (sigma_x in A) in cell L, used to
        normalise the targets. Small sigma vs the cell: exactly 1/sigma^2. Otherwise a Monte-Carlo estimate
        with the exact periodic score (noisy cells are often very oblique / unreduced, where per-axis
        approximations fail by orders of magnitude). Deterministic (fixed seed)."""
        V = abs(np.linalg.det(L)); a, b, c = L
        hmin = min(V / np.linalg.norm(np.cross(b, c)), V / np.linalg.norm(np.cross(c, a)),
                   V / np.linalg.norm(np.cross(a, b)))
        if sigma_x < 0.15 * hmin:
            return 1.0 / sigma_x ** 2
        dx = np.random.default_rng(0).normal(size=(n_mc, 3)) * sigma_x
        sc = self.wrapped_cart_score(dx, L, sigma_x)
        return float(max(np.mean(sc ** 2), 1e-12))

    def sf_e2(self, sigma):
        return np.interp(np.log(sigma), np.log(self.sf_grid), self.sf_norm)

    # ---------------- IGSO(3)
    def _igso3_tables(self, Lmax):
        om = self.om
        cdf, dlog, e2 = [], [], []
        for s in self.sr_grid:
            l = np.arange(min(Lmax, int(10.0 / s) + 20))[:, None]  # exp(-l(l+1)s^2/2) < e^-50 beyond
            c = (2 * l + 1) * np.exp(-l * (l + 1) * s * s / 2)
            f = (c * np.sin((l + 0.5) * om)).sum(0) / np.sin(om / 2)
            df = (c * ((l + 0.5) * np.cos((l + 0.5) * om) * np.sin(om / 2)
                       - 0.5 * np.sin((l + 0.5) * om) * np.cos(om / 2))).sum(0) / np.sin(om / 2) ** 2
            f = np.maximum(f, 1e-300)
            p = (1 - np.cos(om)) / math.pi * f
            P = np.cumsum(p); P /= P[-1]
            g = df / f
            cdf.append(P); dlog.append(g)
            m = p > 1e-10 * p.max()
            e2.append(float((p[m] * g[m] ** 2).sum() / p[m].sum()))
        self.r_cdf, self.r_dlog, self.r_e2 = np.array(cdf), np.array(dlog), np.array(e2)

    def _ridx(self, sigma):
        x = (np.log(sigma) - np.log(self.sr_min)) / (np.log(self.sr_max) - np.log(self.sr_min))
        return np.clip(np.rint(x * (len(self.sr_grid) - 1)).astype(int), 0, len(self.sr_grid) - 1)

    SMALL = 0.1  # below this IGSO(3) == isotropic Gaussian rotation vector (std sigma per axis)

    def sample_igso3(self, sigma, rng):
        """sigma: (M,) (one value per call is assumed) -> rotation vectors (M,3)."""
        if sigma[0] < self.SMALL:
            return rng.normal(size=(len(sigma), 3)) * sigma[:, None]
        idx = self._ridx(sigma)
        u = rng.random(len(sigma))
        ang = np.array([np.interp(ui, self.r_cdf[i], self.om) for ui, i in zip(u, idx)])
        ax = rng.normal(size=(len(sigma), 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        return ax * ang[:, None]

    def igso3_score(self, rotvec, sigma):
        """Score (lab-frame tangent, axial vector) of IGSO(3)(sigma) at exp(rotvec)."""
        if sigma[0] < self.SMALL:
            return -rotvec / sigma[:, None] ** 2
        idx = self._ridx(sigma)
        ang = np.linalg.norm(rotvec, axis=-1)
        g = np.array([np.interp(a, self.om, self.r_dlog[i]) for a, i in zip(ang, idx)])
        return rotvec / np.maximum(ang, 1e-8)[:, None] * g[:, None]

    def sr_e2(self, sigma):
        sigma = np.asarray(sigma, dtype=float)
        return np.where(sigma < self.SMALL, 3.0 / sigma ** 2, self.r_e2[self._ridx(sigma)])


def so3_exp(v):
    """Rotation vectors (...,3) -> rotation matrices (Rodrigues). numpy or torch."""
    if isinstance(v, np.ndarray):
        th = np.linalg.norm(v, axis=-1, keepdims=True)[..., None]
        K = np.zeros(v.shape[:-1] + (3, 3))
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
        K = K - np.swapaxes(K, -1, -2)
        thc = np.maximum(th, 1e-8)
        return np.eye(3) + np.sin(th) / thc * K + (1 - np.cos(th)) / thc ** 2 * (K @ K)
    th = v.norm(dim=-1, keepdim=True)[..., None]
    K = torch.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype, device=v.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    K = K - K.transpose(-1, -2)
    thc = th.clamp(min=1e-8)
    return torch.eye(3, dtype=v.dtype, device=v.device) + torch.sin(th) / thc * K + (1 - torch.cos(th)) / thc ** 2 * (K @ K)


# ----------------------------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------------------------
class Wigner(nn.Module):
    """O(3) representation matrices for l <= 2 built on any device from rotation matrices:
    l=1 is R itself (e3nn's l=1 basis is xyz); l=2 from the symmetric-traceless change of basis
    of ReducedTensorProducts('ij=ji'), which is by construction e3nn's 2e basis."""

    def __init__(self):
        super().__init__()
        Q = o3.ReducedTensorProducts("ij=ji", i="1o").change_of_basis[1:]  # (5,3,3): the 2e part
        Q = Q / Q.flatten(1).norm(dim=1)[:, None, None]
        self.register_buffer("Q2", Q.clone())

    def D(self, l, R):
        if l == 0:
            return torch.ones(R.shape[0], 1, 1, device=R.device, dtype=R.dtype)
        if l == 1:
            return R
        if l == 2:
            Q = self.Q2.to(R.dtype)
            return torch.einsum("aij,mik,bkl,mjl->mab", Q, R, Q, R)
        raise NotImplementedError(l)

    def rotate(self, x, irreps, R, hand):
        """x (M, dim) irreps features; R (M,3,3) proper; hand (M,) +-1 (applies parity p^(h<0))."""
        out, i = [], 0
        for mul, ir in irreps:
            d = ir.dim
            blk = x[:, i:i + mul * d].reshape(-1, mul, d)
            y = torch.einsum("mij,muj->mui", self.D(ir.l, R), blk)
            if ir.p == -1:
                y = y * hand[:, None, None]
            out.append(y.reshape(-1, mul * d))
            i += mul * d
        return torch.cat(out, dim=1)


class SinEmb(nn.Module):
    def __init__(self, n=32, C=64):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(1000.0), n // 2)))
        self.mlp = FullyConnectedNet([n + 2, C, C], torch.nn.functional.silu)

    def forward(self, t, extra):
        """extra: (B, 2) invariant crystal scalars (log det l_t, log N_atoms)."""
        a = t[:, None] * self.freq[None] * math.pi
        return self.mlp(torch.cat([torch.sin(a), torch.cos(a), extra], dim=-1))


class ContactBlock(nn.Module):
    """Atom-level inter-molecular contacts. Every atom a (of molecule i) receives messages from atoms b
    of OTHER molecules (or periodic images) within r_atom:  m_ab = (W_l(|r_ab|) * s_b) Y_l(r_ab),
    s_b = scalar state of atom b, l <= lmax. The atom results A_a (0e+1o+2e) are pooled to molecule i
    together with their tensor product with Y(rel_a) (rel_a = atom - centroid), which yields torque-like
    axial vectors (1o x 1o -> 1e) etc.; a linear layer maps the pool onto the molecule irreps."""

    def __init__(self, C, irreps_out, lmax=2, n_radial=12, r_atom=5.0, avg_nbr=28.0, eps=0.1):
        super().__init__()
        self.C, self.lmax, self.n_radial, self.r, self.eps = C, lmax, n_radial, r_atom, eps
        self.norm = 1.0 / math.sqrt(avg_nbr)
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        self.radial = FullyConnectedNet([n_radial, 64, 64, C * (lmax + 1)], torch.nn.functional.silu)
        self.irreps_atom = o3.Irreps([(C, (l, (-1) ** l)) for l in range(lmax + 1)])
        from .nn import build_uvu
        tp_out, instr = build_uvu(self.irreps_atom, self.irreps_sh, lmax)
        self.pool_tp = o3.TensorProduct(self.irreps_atom, self.irreps_sh, tp_out, instr,
                                        shared_weights=True, internal_weights=True)
        self.out = o3.Linear(self.irreps_atom + tp_out, irreps_out)

    def forward(self, s_atom, b, M):
        src, dst, vec = b["asrc"], b["adst"], b["avec"]
        r = vec.norm(dim=-1)
        Y = sh_of(self.irreps_sh, vec, self.eps)                       # (E, (lmax+1)^2)
        w = self.radial(bessel_basis(r, self.r, self.n_radial) * poly_cutoff(r, self.r)[:, None])
        w = w.view(-1, self.lmax + 1, self.C) * s_atom.index_select(0, src)[:, None, :]
        Na = s_atom.shape[0]
        parts = []
        for l in range(self.lmax + 1):
            Yl = Y[:, l * l:(l + 1) * (l + 1)]
            m = (w[:, l, :, None] * Yl[:, None, :]).reshape(len(src), self.C * (2 * l + 1))  # mul-major
            parts.append(torch.zeros(Na, m.shape[1], device=m.device, dtype=m.dtype).index_add_(0, dst, m))
        A = torch.cat(parts, dim=1) * self.norm                        # (Na, irreps_atom)
        ya = sh_of(self.irreps_sh, b["arel"], self.eps)
        feats = torch.cat([A, self.pool_tp(A, ya)], dim=1)
        pooled = torch.zeros(M, feats.shape[1], device=A.device, dtype=A.dtype).index_add_(0, b["amol"], feats)
        nat = torch.zeros(M, device=A.device, dtype=A.dtype).index_add_(0, b["amol"], torch.ones_like(A[:, 0]))
        return self.out(pooled / nat.sqrt()[:, None])


class RigidDiffusionNet(nn.Module):
    """Molecule encoder (frozen SevenNet-Nano per-atom scalars -> geometric pool in the molecule
    frame, once per type) -> Wigner rotation to every copy -> equivariant inter-molecular network
    (as the MLIP's InterNet, lmax 2) -> translation (1o), rotation (1e), lattice (0e+2e) heads."""

    def __init__(self, feat_dim=32, C=64, lmax=2, n_inter=4, n_radial=8, r_inter=15.0,
                 geo_eps=0.1, use_flash=True, r_atom=0.0, contact_layers=(0, 2), n_radial_atom=12,
                 sigma_L=0.2, mattergen=False, train_atom_feat=False, atom_scratch=0, contact_t=False, lat_in=False, atom_disp=False, atom_rot=False, tors=False, implicit_h=False, atom_rcut=5.0):
        super().__init__()
        # train_atom_feat: the SevenNet-Nano feature layers run inside the network on every block type and are trained
        # with it (equicg/atomfeat.py; equals the stored frozen features at initialisation). Batches then need "z".
        self.atom_net = None
        if train_atom_feat:
            from equicg.atomfeat import AtomFeat
            self.atom_net = AtomFeat()
            self.feat_extra = max(0, int(feat_dim) - 32)   # e.g. the connection-point column (--bind), appended to the live features
        # atom_scratch = n > 0: atom features from an n-layer SevenNet-style network trained from scratch (C channels,
        # lmax, 5 A; equicg/atomfeat.AtomNetScratch) instead of anything from SevenNet-Nano. Batches need "z".
        self.atom_scratch = int(atom_scratch)
        if self.atom_scratch > 0:
            from equicg.atomfeat import AtomNetScratch
            self.atom_net = AtomNetScratch(C=C, lmax=lmax, n_layers=self.atom_scratch, r_cut=float(atom_rcut), use_flash=use_flash, n_h=5 if implicit_h else 0)
            # stored columns beyond the 32 SevenNet ones (e.g. the connection-point feature, --bind) are kept and appended
            # to the learned atom features (2026-11-30)
            self.feat_extra = max(0, int(feat_dim) - 32); feat_dim = C + self.feat_extra
        self.sigma_L = sigma_L  # must equal Schedules.sigma_L (lattice noise in units of mu)
        # mattergen: same network; only the centroid output (Cartesian 1o) is mapped to the fractional
        # (sigma * score) target with L_t^-1, as MatterGen's denoiser does (no extra parameters)
        self.mattergen = mattergen
        self.r_inter, self.n_radial = r_inter, n_radial
        self.r_atom = r_atom
        self.contact_layers = tuple(contact_layers) if r_atom > 0 else ()
        self.atom_in = nn.Linear(feat_dim, C)
        ir_atom = o3.Irreps(f"{C}x0e")
        self.geo = GeoPool(ir_atom, lmax, lmax, n_radial, C=C, eps=geo_eps, attn=True, iters=1,
                           scaled=True)
        grain = o3.Irreps([(C, (l, (-1) ** l)) for l in range(lmax + 1)])  # 0e+1o+2e
        self.grain_irreps = grain
        self.combine = o3.Linear(ir_atom + self.geo.irreps_out, grain)
        # chirality pseudoscalars (0o) of each copy: hand * chiral * (learned type scalars); they flip
        # sign under inversion, so the net can sense (relative) handedness
        self.chir_lin = nn.Linear(C, C)
        net_in = o3.Irreps(f"{C}x0e+{C}x0o") + grain[1:]
        if r_atom > 0:  # contacts add axial vectors (1e): give the input a 1e slot
            net_in = o3.Irreps(f"{C}x0e+{C}x0o+{C}x1o+{C}x1e") + grain[2:]
        self.temb = SinEmb(32, C)
        self.wigner = Wigner()
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        self.convs = nn.ModuleList()
        irreps = net_in
        self.net_in = net_in
        self.contacts = nn.ModuleDict()
        # contact_t (2026-11-25): the contact blocks know the noise level. The time embedding is added to the atom scalars
        # they work from, and their output is scaled by a learned function of it, 2 sigmoid(w.te + b) (= 1 at
        # initialisation), so contacts can fade out while the structure is still random.
        self.contact_t = bool(contact_t)
        self.ct_in, self.ct_gate = nn.ModuleDict(), nn.ModuleDict()
        self.mol2atom = nn.ModuleDict()
        for k in range(n_inter):
            if k in self.contact_layers:
                self.contacts[str(k)] = ContactBlock(C, irreps, lmax, n_radial_atom, r_atom)
                if self.contact_t:
                    self.ct_in[str(k)] = nn.Linear(C, C); self.ct_gate[str(k)] = nn.Linear(C, 1)
                    with torch.no_grad():
                        self.ct_gate[str(k)].weight.zero_(); self.ct_gate[str(k)].bias.zero_()
                if k > 0:  # atoms also see their molecule's current scalars
                    self.mol2atom[str(k)] = nn.Linear(C, C)
            conv = FlashConv(irreps, self.irreps_sh, C, lmax, n_radial, use_flash=use_flash)
            self.convs.append(conv)
            irreps = conv.irreps_out
        self.irreps_out = irreps
        self.head_tr = o3.Linear(irreps, o3.Irreps("1x1o"))
        # atom_disp (2026-11-27): atomic displacement diffusion inside the blocks (equicg/atomdisp.py): one vector per atom
        self.atom_disp = bool(atom_disp)
        if self.atom_disp:
            assert r_atom > 0
            from .atomdisp import AtomDispHead, R_INTRA
            self.head_u = AtomDispHead(C, irreps, lmax, R_INTRA, r_atom, rot=atom_rot)
        # atom_rot (2026-11-27): no rotation head -- the rotation score is the rigid-rotation part of the per-atom vectors
        # (least-squares angular velocity about the template, x rms radius), the rest is the displacement prediction
        self.atom_rot = bool(atom_rot)
        assert not (self.atom_rot and not self.atom_disp)
        # tors (2026-11-29): torsion + small-residual diffusion inside the blocks (equicg/tordiff.py). head_u gives the residual
        # vector per atom; head_t a second per-atom vector whose torque about each rotatable bond is the torsion score
        # (pseudoscalar; x hand -> block frame), scaled per symmetry order of the bond.
        self.tors = bool(tors)
        if self.tors:
            assert r_atom > 0 and not self.atom_disp
            from .atomdisp import AtomDispHead, R_INTRA
            self.head_u = AtomDispHead(C, irreps, lmax, R_INTRA, r_atom)
            self.head_t = AtomDispHead(C, irreps, lmax, R_INTRA, r_atom)
            self.tors_scale = nn.Parameter(torch.ones(7))
        self.head_rot = o3.Linear(irreps, o3.Irreps("1x1e"))
        self.head_lat = o3.Linear(irreps, o3.Irreps("1x0e+1x2e"))
        self.head_flip = o3.Linear(irreps, o3.Irreps("1x0e"))  # logit P(current handedness is wrong)
        with torch.no_grad():  # start at p = 0.5 (BCE log 2) instead of random large logits
            self.head_flip.weight.zero_()
            self.head_lat.weight.zero_()  # summed over up to 16 molecules: start from a zero lattice prediction
        rtp = o3.ReducedTensorProducts("ij=ji", i="1o")
        self.register_buffer("sym_basis", rtp.change_of_basis.clone())  # (6,3,3), xyz basis
        # lat_in (2026-11-25): the current cell is an explicit, equivariant input. The normalised symmetric cell matrix
        # l_t - I (cell / mu) is split into its 0e (trace) and 2e (traceless) parts and mapped onto the scalar and 2e
        # channels of every molecule's input features.
        self.lat_in = bool(lat_in)
        if self.lat_in:
            self.lat_lin = o3.Linear(o3.Irreps("1x0e+1x2e"), o3.Irreps(f"{C}x0e+{C}x2e"))

    def atom_feat(self, b):
        if self.atom_net is None or "z" not in b:   # sampler: features computed once and passed as "feat"
            return b["feat"]
        if "_feat_live" not in b:      # once per forward pass (used by the type pool and the contact blocks)
            b["_feat_live"] = (self.atom_net(b["z"], b["xyz"], b["atom2type"], nh=b.get("nh")) if getattr(self.atom_net, "n_h", 0) else self.atom_net(b["z"], b["xyz"], b["atom2type"])).to(b["xyz"].dtype if b["xyz"].dtype != torch.float64 else torch.float32)
            if getattr(self, "feat_extra", 0):
                b["_feat_live"] = torch.cat([b["_feat_live"], b["feat"][:, -self.feat_extra:].to(b["_feat_live"].dtype)], 1)
        return b["_feat_live"]

    def type_features(self, b):
        """Grain irreps of every molecule type in its own (canonical) frame."""
        x = self.atom_in(self.atom_feat(b))
        T = int(b["n_types"])
        sp = torch.zeros(T, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, b["atom2type"], x)
        n = torch.zeros(T, device=x.device, dtype=x.dtype).index_add_(0, b["atom2type"], torch.ones_like(x[:, 0]))
        sp = sp / n.sqrt()[:, None]
        gp = self.geo(x, b["atom2type"], b["xyz"], T)
        return self.combine(torch.cat([sp, gp], dim=-1)), self.chir_lin(sp)

    def forward(self, b):
        g_type, chi_type = self.type_features(b)               # (T, dim) canonical frame
        g = g_type.index_select(0, b["mol_type"])              # (M, dim)
        g = self.wigner.rotate(g, self.grain_irreps, b["rot"], b["hand"])  # mirror copies: parity
        glob = torch.stack([b["logvol"], torch.log(b["natoms"])], dim=1)
        te = self.temb(b["t"], glob).index_select(0, b["mol2crys"])  # (M, C) invariant
        C = te.shape[1]
        chi = chi_type.index_select(0, b["mol_type"]) * (b["hand"] * b["chiral"])[:, None]  # 0o
        if self.r_atom > 0:
            M = g.shape[0]
            g = torch.cat([g[:, :C] + te, chi, g[:, C:4 * C], torch.zeros(M, 3 * C, device=g.device, dtype=g.dtype),
                           g[:, 4 * C:]], dim=1)
            s_atom0 = self.atom_in(self.atom_feat(b)).index_select(0, b["atidx"])  # (Na, C) per copy atom
        else:
            g = torch.cat([g[:, :C] + te, chi, g[:, C:]], dim=1)
        if self.lat_in:
            I3 = torch.eye(3, device=g.device, dtype=b["lat_t"].dtype)
            lf = self.lat_lin(torch.einsum("kij,bij->bk", self.sym_basis.to(g.dtype), (b["lat_t"] - I3).to(g.dtype))).index_select(0, b["mol2crys"])
            g = torch.cat([g[:, :C] + lf[:, :C], g[:, C:-5 * C], g[:, -5 * C:] + lf[:, C:]], dim=1)
        ev = b["edge_vec"]
        r = ev.norm(dim=-1)
        sh = sh_of(self.irreps_sh, ev)
        radial = bessel_basis(r, self.r_inter, self.n_radial) * poly_cutoff(r, self.r_inter)[:, None]
        x = g
        for k, conv in enumerate(self.convs):
            if str(k) in self.contacts:
                s_atom = s_atom0
                if str(k) in self.mol2atom:
                    s_atom = s_atom + self.mol2atom[str(k)](x[:, :C]).index_select(0, b["amol"])
                if self.contact_t:
                    s_atom = s_atom + self.ct_in[str(k)](te).index_select(0, b["amol"])
                    x = x + self.contacts[str(k)](s_atom, b, x.shape[0]) * (2.0 * torch.sigmoid(self.ct_gate[str(k)](te)))
                else:
                    x = x + self.contacts[str(k)](s_atom, b, x.shape[0])
            x = conv(x, b["edge_src"], b["edge_dst"], sh, radial)
        v = self.head_tr(x)                                    # (M,3) Cartesian
        # zero-mean per crystal (the common shift is a symmetry); x sqrt(M/(M-1)) like the targets
        Bc = int(b["n_crystals"])
        nmol = torch.zeros(Bc, device=x.device, dtype=x.dtype).index_add_(0, b["mol2crys"], torch.ones_like(v[:, 0]))
        vmean = torch.zeros(Bc, 3, device=x.device, dtype=x.dtype).index_add_(0, b["mol2crys"], v) / nmol[:, None]
        v = v - vmean.index_select(0, b["mol2crys"])
        w = self.head_rot(x)                                   # (M,3) axial
        lat6 = self.head_lat(x)                                # (M,6) = 0e + 2e
        B = int(b["n_crystals"])
        lat6 = torch.zeros(B, 6, device=x.device, dtype=x.dtype).index_add_(0, b["mol2crys"], lat6)  # SUM (A)
        dL = torch.einsum("bk,kij->bij", lat6, self.sym_basis.to(x.dtype))   # predicted lattice noise (A)
        epsL = dL / (self.sigma_L * b["mu"])[:, None, None]                 # in units of sigma_L mu (target E)
        if self.mattergen:
            # fractional (sigma * score) prediction: pos_pred = L^-T F (MatterGen denoiser.py), rows: v L^-1;
            # soft bound (targets |sigma*score| < ~4): near-singular noisy cells make L^-1 huge; re-centred
            Lt = b["lat_t"] * b["mu"][:, None, None]
            # x mu (fixed preconditioning): keeps the raw network output O(1) as in the Cartesian mode
            vf = torch.einsum("mk,mkj->mj", v, torch.linalg.inv(Lt).index_select(0, b["mol2crys"])) * b["mu"].index_select(0, b["mol2crys"])[:, None]
            vf = 8.0 * torch.tanh(vf / 8.0)
            v = vf - (torch.zeros(Bc, 3, device=x.device, dtype=x.dtype).index_add_(0, b["mol2crys"], vf)
                      / nmol[:, None]).index_select(0, b["mol2crys"])
        # score_F: Cartesian centroid score (normalised), compared directly with the Cartesian target
        # (mattergen: fractional sigma * score)
        out = dict(score_F=v, score_R=w, eps_L=epsL, flip_logit=self.head_flip(x).squeeze(-1))
        if self.tors:
            from .atomdisp import project_rigid_t
            from .tordiff import torque
            arel = b["arel"].to(x.dtype)
            out["eps_U"] = project_rigid_t(self.head_u(s_atom0, x, te, b), arel, b["amol"], x.shape[0])
            if len(b["tb_j"]):
                tq = torque(self.head_t(s_atom0, x, te, b), arel, b)
                out["score_T"] = tq * b["hand"].index_select(0, b["tb_mol"]).to(x.dtype) * self.tors_scale[b["tb_n"].clamp(max=6)]
            else:
                out["score_T"] = torch.zeros(0, device=x.device, dtype=x.dtype)
        if self.atom_disp:
            from .atomdisp import project_rigid_t
            u = self.head_u(s_atom0, x, te, b)
            if self.atom_rot:
                out["eps_U"], wu, rho = project_rigid_t(u, b["arel0"].to(u.dtype), b["amol"], x.shape[0], return_w=True)
                out["score_R"] = wu * rho[:, None]
            else:
                out["eps_U"] = project_rigid_t(u, b["arel0"].to(u.dtype), b["amol"], x.shape[0])
        return out
