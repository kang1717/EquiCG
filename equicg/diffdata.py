"""Dataset for the rigid-molecule crystal diffusion: samples t and the noisy state on the fly
(in dataloader workers) and builds the periodic molecule graph of the NOISY crystal."""
from __future__ import annotations
import numpy as np
import torch
from .diffusion import Schedules, so3_exp
from .data import periodic_edges_kd

V_HEAVY = False  # True: the lattice-prior scale counts non-hydrogen atoms only, mu = (n_heavy * V_ATOM)^(1/3), V_ATOM = mean volume per heavy atom


FIX_LAT = False  # flow matching with the lattice GIVEN: the cell stays at the true one for all t (no lattice path, target 0)
SHAPE = None    # equicg.cellshape.ShapePrior: flow-matching lattice prior = predicted sorted stretches along the principal axes (needs V_ELEM)
V_ELEM = None   # {Z: volume (A^3), 0: any other element}: per-element volumes; then mu = (sum of the atoms' volumes)^(1/3) and V_ATOM = 1


def n_vol(c):
    """number of atoms that sets the lattice-prior volume of crystal c (all atoms, or heavy atoms if V_HEAVY)"""
    if V_ELEM is not None:
        return max(1.0, float(sum(V_ELEM.get(int(z), V_ELEM[0]) for k in c["mtype"] for z in np.asarray(c["types"][k]["z"]))))
    if not V_HEAVY:
        return c["natoms"]
    return max(1, int(sum(int((np.asarray(c["types"][k]["z"]) > 1).sum()) for k in c["mtype"])))


V_ATOM = 10.2  # mean volume per atom (A^3) of OMC25 relaxed crystals; sets the lattice prior scale
               # (overridden per dataset: train_diff.py --v_atom / checkpoint args['v_atom'], e.g. MOFs)


def periodic_edges(cart, L, r, nmax_cap=4, k_max=64, group=None):
    """All (i, j, image) with |c_j + n L - c_i| < r (excluding self at n=0), at most nmax_cap images
    per axis (noisy cells can be very flat) and the k_max nearest per receiving molecule.
    cart (M,3), L (3,3) rows = lattice vectors. Returns src=j, dst=i, vec = c_i - (c_j + shift)
    (= pos[dst] - pos[src], the intra-net convention).
    group (M,) optional: also exclude pairs of the same group at zero shift (atoms of one molecule)."""
    M = cart.shape[0]
    V = abs(np.linalg.det(L))
    a, b, c = L
    h = np.array([V / np.linalg.norm(np.cross(b, c)), V / np.linalg.norm(np.cross(c, a)),
                  V / np.linalg.norm(np.cross(a, b))])
    n = np.minimum(np.floor(r / np.maximum(h, 1e-3)).astype(int) + 1, nmax_cap)
    rng = [np.arange(-k, k + 1) for k in n]
    S = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
    shifts = S @ L                                                       # (S,3)
    D = cart[None, :, None, :] + shifts[None, None] - cart[:, None, None, :]  # (i, j, s, 3)
    d = np.linalg.norm(D, axis=-1)
    zero = np.all(S == 0, axis=1)
    if group is None:
        for i in range(M):
            d[i, i, zero] = np.inf
    else:
        same = group[:, None] == group[None, :]
        d[:, :, zero] = np.where(same[:, :, None], np.inf, d[:, :, zero])
    I, J, K = np.nonzero(d < r)
    if k_max and len(I):
        keep = []
        dd = d[I, J, K]
        for i in range(M):
            sel = np.nonzero(I == i)[0]
            if len(sel) > k_max:
                sel = sel[np.argsort(dd[sel])[:k_max]]
            keep.append(sel)
        keep = np.concatenate(keep)
        I, J, K = I[keep], J[keep], K[keep]
    # message from j (src) to i (dst)
    return J, I, -D[I, J, K]


def contact_graph(c, cart, Rt, hand_t, Lt, r_atom, k_max=32):
    """Atoms of every copy (rel = h R Xbar, offset from its centroid) and the periodic contact edges
    between atoms of DIFFERENT molecules (or periodic images) within r_atom."""
    rel, tidx, amol = [], [], []
    toff = np.cumsum([0] + [len(ty["z"]) for ty in c["types"]])
    for k in range(len(cart)):
        ty = c["types"][c["mtype"][k]]
        rel.append(hand_t[k] * ty["xyz"].astype(np.float64) @ Rt[k].T)
        tidx.append(toff[c["mtype"][k]] + np.arange(len(ty["z"])))
        amol.append(np.full(len(ty["z"]), k))
    rel = np.concatenate(rel); tidx = np.concatenate(tidx); amol = np.concatenate(amol)
    pos = cart[amol] + rel
    asrc, adst, avec = periodic_edges_kd(pos, Lt, r_atom, amol, nmax_cap=3, k_max=k_max)
    return dict(arel=rel.astype(np.float32), atidx=tidx, amol=amol, asrc=asrc, adst=adst, avec=avec.astype(np.float32))


class RigidDiffusionDataset(torch.utils.data.Dataset):
    def __init__(self, path, sched: Schedules, r_inter=15.0, t_min=1e-3, seed=0, fixed_t=None, r_atom=0.0, t_focus=None):
        """path: a *_rigid_h.pt file (scripts/add_chirality.py)."""
        d = torch.load(path, weights_only=False)
        self.cr = d["crystals"]
        self.sched, self.r, self.t_min = sched, r_inter, t_min
        self.seed, self.fixed_t = seed, fixed_t
        self.r_atom = r_atom
        self.t_focus = t_focus   # (lo, hi, frac): with prob. frac draw t uniformly in [lo, hi]
        self.epoch = 0

    def __len__(self):
        return len(self.cr)

    def set_epoch(self, e):
        self.epoch = e

    def __getitem__(self, idx):
        if self.fixed_t is not None:  # deterministic validation noise
            rng = np.random.default_rng(1000003 * idx + self.seed)
            t = float(self.fixed_t[idx % len(self.fixed_t)])
        else:
            rng = np.random.default_rng()
            if self.t_focus is not None and rng.random() < self.t_focus[2]:
                t = float(rng.uniform(self.t_focus[0], self.t_focus[1]))
            else:
                t = float(rng.uniform(self.t_min, 1.0))
        fn = make_noisy_fm if getattr(self.sched, "flow", False) else make_noisy
        return fn(self.cr[idx], t, self.sched, rng, self.r, r_atom=self.r_atom)


def invert_crystal(frac, rot, hand, types, mtype):
    """Global inversion x -> -x (an exact symmetry: same energy). Chiral molecules change handedness;
    achiral ones stay hand=+1 with their mirror-equivalent proper rotation."""
    frac = (-frac) % 1.0
    rot = rot.copy(); hand = hand.copy()
    for k in range(len(hand)):
        ty = types[mtype[k]]
        if ty["chiral"]:
            hand[k] = -hand[k]
        else:
            rot[k] = rot[k] @ ty["mirror_rot"]
    return frac, rot, hand


def disp_noise(c, t, rng):
    """atomic displacement diffusion (equicg/atomdisp.py): every block copy becomes its own type with the noisy shape
    X + u_t. Returns (crystal view with per-copy types, per-copy lists: block-frame target (u_t - u_0)/sigma, template X)"""
    from . import atomdisp as AD
    su = AD.sigma_u(t); types, tgt, X0 = [], [], []
    for k, mt in enumerate(c["mtype"]):
        ty = c["types"][mt]; X = ty["xyz"].astype(np.float64); n = len(X)
        u0 = np.asarray(c["disp"][k], np.float64) if "disp" in c else np.zeros((n, 3))
        if n > 1:
            eps = AD.project_rigid(rng.normal(size=(n, 3)), X)
            i, j, d0 = AD.pairs_of(ty["z"], ty["xyz"])
            P = AD.bound_np(X + u0 + su * eps, i, j, d0, P_true=X + u0)
            ut = AD.project_rigid(P - X, X)
        else:
            ut = np.zeros((n, 3))
        types.append(dict(ty, xyz=(X + ut).astype(np.float32)))
        tgt.append((ut - u0) / su if n > 1 else np.zeros((n, 3))); X0.append(X)
    return dict(c, types=types, mtype=np.arange(len(types))), tgt, X0


def make_noisy(c, t, sched, rng, r_inter, augment_inversion=True, r_atom=0.0):
    from . import atomdisp as _AD
    from . import tordiff as _TD
    disp = _AD.ON; tors = _TD.ON
    if tors:   # torsion + residual diffusion (equicg/tordiff.py): per-copy shapes, parity-equivariant net (no inversion augmentation)
        assert r_atom > 0 and not disp
        augment_inversion = False
        c, tgtU_loc, tex = _TD.tors_noise(c, t, rng)
    if disp:   # per-copy shapes: no inversion re-labelling (the network is parity-equivariant, the augmentation is redundant)
        assert r_atom > 0, "atomic displacement diffusion needs the atom contact graph (r_atom > 0)"
        augment_inversion = False; chiral0 = np.array([c["types"][k]["chiral"] for k in c["mtype"]], dtype=bool)
        c, tgtU_loc, X0 = disp_noise(c, t, rng)
    M = len(c["frac"])
    frac0, rot0, hand0 = c["frac"], c["rot"], c["hand"].astype(np.float64)
    if augment_inversion and rng.random() < 0.5:
        # the equivariant net cannot tell a crystal from its inverse; make the data symmetric too
        frac0, rot0, hand0 = invert_crystal(frac0, rot0, hand0, c["types"], c["mtype"])
    chiral = np.array([c["types"][k]["chiral"] for k in c["mtype"]], dtype=bool)
    # handedness: discrete symmetric flip channel on chiral molecules, P(flip) = (1 - alpha_bar(t)) / 2
    flip = chiral & (rng.random(M) < (1 - float(sched.alpha_bar(t))) / 2) if sched.mirror else np.zeros(M, bool)
    hand_t = np.where(flip, -hand0, hand0)
    mu = (n_vol(c) * V_ATOM) ** (1 / 3)
    l0 = c["cell"].astype(np.float64) / mu
    ab = float(sched.alpha_bar_L(t))
    G = rng.normal(size=(3, 3))
    if sched.mattergen:  # make_noise_symmetric_preserve_variance: unit variance on every entry
        E = (G + G.T) / np.sqrt(2); np.fill_diagonal(E, np.diag(G))
    else:
        E = (G + G.T) / 2
    lt = np.sqrt(ab) * l0 + (1 - np.sqrt(ab)) * np.eye(3) + np.sqrt(1 - ab) * sched.sigma_L * E
    sr = sched.sigma_R(t)
    rv = sched.sample_igso3(np.full(M, sr), rng)
    Rt = so3_exp(rv) @ rot0.astype(np.float64)
    sR = sched.igso3_score(rv, np.full(M, sr))
    Lt = lt * mu
    # centroids: Cartesian Gaussian noise in the noisy cell, wrapped; target = Cartesian periodic score
    # The common shift of all centroids is a symmetry (invisible to the translation-invariant net), so
    # the noise and the score live in the zero-mean subspace (EDM-style); Z = 1 has no translation DOF.
    if sched.mattergen:
        # MatterGen: FRACTIONAL wrapped VE, sigma = 0.01 (500)^t N_atoms^(-1/3); target = sigma * score
        # (score_times_std, i.e. lambda(t) = sigma^2), still zero-mean (common shift = symmetry)
        sf = float(sched.sigma_frac(t, c["natoms"]))
        dF = rng.normal(size=(M, 3)) * sf
        dF -= dF.mean(0, keepdims=True)
        Ft = (frac0 + dF) % 1.0
        dw = dF - np.round(dF)
        sc = sched.wn_score(dw, np.full_like(dw, sf), K=5)
        sc -= sc.mean(0, keepdims=True)
        tgt_F = sf * sc
        tgt_R = sR / np.sqrt(sched.sr_e2(sr) / 3)       # rotations exactly as before
    else:
        Ft, tgt_F, tgt_R = _cart_noise(frac0, Lt, M, t, mu, sched, rng, sR, sr)
    cart = Ft @ Lt
    src, dst, vec = periodic_edges(cart, Lt, r_inter)
    types = c["types"]
    extra = contact_graph(c, cart, Rt, hand_t, Lt, r_atom) if r_atom > 0 else {}
    if tors:
        sizes = [len(ty["z"]) for ty in c["types"]]
        isrc, idst, ivec = _AD.intra_edges_np(extra["arel"].astype(np.float64), sizes)
        extra.update(isrc=isrc, idst=idst, ivec=ivec, umask=tex.pop("umask"),
                     tgt_U=np.concatenate([hand_t[k] * tgtU_loc[k] @ Rt[k].T for k in range(M)]).astype(np.float32), **tex)
    if disp:
        sizes = [len(x) for x in X0]
        isrc, idst, ivec = _AD.intra_edges_np(extra["arel"].astype(np.float64), sizes)
        extra.update(isrc=isrc, idst=idst, ivec=ivec,
                     tgt_U=np.concatenate([hand_t[k] * tgtU_loc[k] @ Rt[k].T for k in range(M)]).astype(np.float32),
                     arel0=np.concatenate([hand_t[k] * X0[k] @ Rt[k].T for k in range(M)]).astype(np.float32),
                     umask=np.concatenate([np.full(n, float(n > 1), np.float32) for n in sizes]))
    return dict(**extra,
        t=t, mu=mu, natoms=c["natoms"], lat_t=lt.astype(np.float32), logvol=float(np.log(max(abs(np.linalg.det(lt)), 1e-6))),
        rot=Rt.astype(np.float32), hand=hand_t.astype(np.float32), mtype=c["mtype"],
        chiral=chiral.astype(np.float32), tgt_H=flip.astype(np.float32),
        feat=[ty["feat"] for ty in types], xyz=[ty["xyz"] for ty in types], z=[np.asarray(ty["z"]).astype(np.int64) for ty in types], nh=[np.asarray(ty.get("nh", np.zeros(len(ty["z"])))).astype(np.int64) for ty in types],
        src=src, dst=dst, vec=vec.astype(np.float32),
        tgt_F=tgt_F.astype(np.float32), tgt_R=tgt_R.astype(np.float32), tgt_L=E.astype(np.float32),
    )


# ---------------- flow matching (rigid-body, MOFFlow-style straight paths; t = 0 data, t = 1 noise)
FM_CF = 0.29   # std of a Cartesian/mu component of a uniform torus displacement (cube cell): targets ~ unit variance
FM_CR = 1.33   # std of a component of log(R) for uniform random R in SO(3)


def make_noisy_fm(c, t, sched, rng, r_inter, augment_inversion=True, r_atom=0.0):
    """Linear interpolation between the crystal (t=0) and a prior sample (t=1):
    lattice l_t = (1-t) l0 + t l1, l1 = I + sigma_L E (same prior as the diffusion); fractional centroids along the
    shortest torus path f_t = f0 + t d, d = wrap(f1 - f0) (zero-mean: common shift = symmetry), f1 uniform;
    rotations along the geodesic R_t = exp(t phi) R0, phi = log(R1 R0^T), R1 uniform.
    Targets = velocities pointing to the data: tgt_L = (l0 - l1)/sigma_L, tgt_F = -(d L_t)/mu / FM_CF (Cartesian),
    tgt_R = -phi / FM_CR (lab-frame axial)."""
    from scipy.spatial.transform import Rotation
    M = len(c["frac"])
    frac0, rot0, hand0 = c["frac"], c["rot"], c["hand"].astype(np.float64)
    if augment_inversion and rng.random() < 0.5:
        frac0, rot0, hand0 = invert_crystal(frac0, rot0, hand0, c["types"], c["mtype"])
    chiral = np.array([c["types"][k]["chiral"] for k in c["mtype"]], dtype=bool)
    mu = (n_vol(c) * V_ATOM) ** (1 / 3)
    l0 = c["cell"].astype(np.float64) / mu
    G = rng.normal(size=(3, 3)); E = (G + G.T) / 2
    l1 = np.eye(3) + sched.sigma_L * E
    if SHAPE is not None:   # molecule-conditioned shape prior: predicted log-stretches (+ residual spread) on the data's own
        from .cellshape import log_stretch   # principal axes (a whole-crystal rotation is a symmetry; the sampler draws the axes uniformly)
        _, Q0 = log_stretch(c, SHAPE.ve)
        l1 = (Q0 * np.exp(SHAPE.predict(c) + SHAPE.res * rng.normal(size=3))) @ Q0.T
    if FIX_LAT:
        l1 = l0
    lt = (1 - t) * l0 + t * l1
    Lt = lt * mu
    f1 = rng.random((M, 3))
    d = f1 - frac0.astype(np.float64); d -= np.round(d)
    if M > 1:
        d -= d.mean(0, keepdims=True)
    Ft = (frac0 + t * d) % 1.0
    R1 = Rotation.random(M, random_state=rng).as_matrix()
    phi = Rotation.from_matrix(R1 @ np.transpose(rot0.astype(np.float64), (0, 2, 1))).as_rotvec()
    Rt = so3_exp(t * phi) @ rot0.astype(np.float64)
    tgt_F = -(d @ Lt) / mu / FM_CF
    if M == 1:
        tgt_F[:] = 0.0
    tgt_R = -phi / FM_CR
    tgt_L = (l0 - l1) / sched.sigma_L
    cart = Ft @ Lt
    src, dst, vec = periodic_edges(cart, Lt, r_inter)
    types = c["types"]
    extra = contact_graph(c, cart, Rt, hand0, Lt, r_atom) if r_atom > 0 else {}
    return dict(**extra,
        t=t, mu=mu, natoms=c["natoms"], lat_t=lt.astype(np.float32), logvol=float(np.log(max(abs(np.linalg.det(lt)), 1e-6))),
        rot=Rt.astype(np.float32), hand=hand0.astype(np.float32), mtype=c["mtype"],
        chiral=chiral.astype(np.float32), tgt_H=np.zeros(M, np.float32),
        feat=[ty["feat"] for ty in types], xyz=[ty["xyz"] for ty in types], z=[np.asarray(ty["z"]).astype(np.int64) for ty in types], nh=[np.asarray(ty.get("nh", np.zeros(len(ty["z"])))).astype(np.int64) for ty in types],
        src=src, dst=dst, vec=vec.astype(np.float32),
        tgt_F=tgt_F.astype(np.float32), tgt_R=tgt_R.astype(np.float32), tgt_L=tgt_L.astype(np.float32),
    )


def _cart_noise(frac0, Lt, M, t, mu, sched, rng, sR, sr):
    sf = sched.sigma_F(t); sx = sf * mu
    dx = rng.normal(size=(M, 3)) * sx
    dx -= dx.mean(0, keepdims=True)
    Ft = (frac0 + dx @ np.linalg.inv(Lt)) % 1.0
    sX = sched.wrapped_cart_score(dx, Lt, sx)
    sX -= sX.mean(0, keepdims=True)
    # unit variance per component on the (M-1)*3 non-trivial dimensions
    fscale = np.sqrt(M / (M - 1)) if M > 1 else 0.0
    # targets, normalised to unit variance per component
    return (Ft, sX * fscale / np.sqrt(sched.sx_e2(sx, Lt)),          # Cartesian, zero-mean
            sR / np.sqrt(sched.sr_e2(sr) / 3))


def collate_diff(items):
    out = {k: [] for k in ("feat", "xyz", "z", "nh", "atom2type", "mol_type", "rot", "hand", "mol2crys",
                           "edge_src", "edge_dst", "edge_vec", "tgt_F", "tgt_R", "chiral", "tgt_H")}
    t, lat, lv, tL, mus, nat = [], [], [], [], [], []
    nT = nM = nTA = nCA = 0
    contact = "asrc" in items[0]
    if contact:
        for k in ("arel", "atidx", "amol", "asrc", "adst", "avec"):
            out[k] = []
    disp = "tgt_U" in items[0]; tors = "tgt_T" in items[0]
    if disp:
        for k in ("tgt_U", "umask", "isrc", "idst", "ivec") + (() if tors else ("arel0",)):
            out[k] = []
    if tors:
        for k in ("tb_j", "tb_k", "tb_n", "tb_mol", "tm_bond", "tm_atom", "tgt_T", "mnode"):
            out[k] = []
    nB = 0
    for bi, it in enumerate(items):
        for k, (f, x) in enumerate(zip(it["feat"], it["xyz"])):
            out["feat"].append(torch.from_numpy(f.astype(np.float32)))
            out["xyz"].append(torch.from_numpy(x)); out["z"].append(torch.from_numpy(it["z"][k]))
            out["nh"].append(torch.from_numpy(it["nh"][k]))
            out["atom2type"].append(torch.full((len(x),), nT + k, dtype=torch.long))
        M = len(it["rot"])
        out["mol_type"].append(torch.from_numpy(it["mtype"] + nT))
        out["rot"].append(torch.from_numpy(it["rot"])); out["hand"].append(torch.from_numpy(it["hand"]))
        out["mol2crys"].append(torch.full((M,), bi, dtype=torch.long))
        out["edge_src"].append(torch.from_numpy(it["src"] + nM)); out["edge_dst"].append(torch.from_numpy(it["dst"] + nM))
        out["edge_vec"].append(torch.from_numpy(it["vec"]))
        out["tgt_F"].append(torch.from_numpy(it["tgt_F"])); out["tgt_R"].append(torch.from_numpy(it["tgt_R"]))
        out["chiral"].append(torch.from_numpy(it["chiral"])); out["tgt_H"].append(torch.from_numpy(it["tgt_H"]))
        mus.append(it["mu"]); nat.append(it["natoms"])
        t.append(it["t"]); lat.append(torch.from_numpy(it["lat_t"])); lv.append(it["logvol"])
        tL.append(torch.from_numpy(it["tgt_L"]))
        if contact:
            out["arel"].append(torch.from_numpy(it["arel"])); out["avec"].append(torch.from_numpy(it["avec"]))
            out["atidx"].append(torch.from_numpy(it["atidx"] + nTA)); out["amol"].append(torch.from_numpy(it["amol"] + nM))
            out["asrc"].append(torch.from_numpy(it["asrc"] + nCA)); out["adst"].append(torch.from_numpy(it["adst"] + nCA))
            if disp:
                out["isrc"].append(torch.from_numpy(it["isrc"] + nCA)); out["idst"].append(torch.from_numpy(it["idst"] + nCA))
                out["ivec"].append(torch.from_numpy(it["ivec"]))
                for kk in ("tgt_U", "umask") + (() if tors else ("arel0",)):
                    out[kk].append(torch.from_numpy(it[kk]))
            if tors:
                out["tb_j"].append(torch.from_numpy(it["tb_j"] + nCA)); out["tb_k"].append(torch.from_numpy(it["tb_k"] + nCA))
                out["tm_atom"].append(torch.from_numpy(it["tm_atom"] + nCA)); out["tm_bond"].append(torch.from_numpy(it["tm_bond"] + nB))
                out["tb_mol"].append(torch.from_numpy(it["tb_mol"] + nM)); out["tb_n"].append(torch.from_numpy(it["tb_n"]))
                out["tgt_T"].append(torch.from_numpy(it["tgt_T"])); nB += len(it["tb_j"])
                out["mnode"].append(torch.from_numpy(it["mnode"]) if "mnode" in it else torch.zeros(M))
            nCA += len(it["arel"])
        nTA += sum(len(x) for x in it["xyz"])
        nT += len(it["feat"]); nM += M
    b = {k: torch.cat(v) for k, v in out.items()}
    for k in ("edge_src", "edge_dst", "atidx", "amol", "asrc", "adst", "isrc", "idst", "tb_j", "tb_k", "tb_n", "tb_mol", "tm_bond", "tm_atom"):
        if k in b:
            b[k] = b[k].long()
    b.update(t=torch.tensor(t, dtype=torch.float32), lat_t=torch.stack(lat), logvol=torch.tensor(lv, dtype=torch.float32),
             tgt_L=torch.stack(tL), mu=torch.tensor(mus, dtype=torch.float32),
             natoms=torch.tensor(nat, dtype=torch.float32), n_types=nT, n_crystals=len(items))
    return b


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
