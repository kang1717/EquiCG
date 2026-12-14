"""Trainable per-atom features: the SevenNet-Nano 5.5 layers that produce the 32x0e per-atom scalars used as block
features (everything before `reduce_input_to_hidden`, ~103k parameters), run INSIDE the diffusion network on the
isolated block geometry, so they are fine-tuned with it. At initialisation the output equals the stored, frozen
features (scripts/build_7net_features.py), so a model trained with frozen features can be continued unchanged.

forward(z, xyz, atom2type): z (A,) atomic numbers, xyz (A,3) block-frame coordinates, atom2type (A,) index of the
block type of each atom (atoms of one type contiguous or not) -> (A, 32) features. Edges: atom pairs of the same block
type within the SevenNet cutoff (isolated molecule, no periodic images), as in build_7net_features.py."""
from __future__ import annotations
import torch
import torch.nn as nn

CKPT = "ext/ckpt/checkpoint_7net_nano_5.5.pth"
STOP = "reduce_input_to_hidden"


class AtomFeat(nn.Module):
    def __init__(self, ckpt: str = CKPT):
        super().__init__()
        import os
        import sevenn.util as su
        import sevenn._keys as KEY
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model, cfg = su.model_from_checkpoint(ckpt if os.path.isabs(ckpt) else os.path.join(root, ckpt))
        self.cutoff = float(cfg["cutoff"])
        names = []
        for name in model._modules:
            if name == STOP:
                break
            names.append(name)
        self.layers = nn.ModuleList([model._modules[n] for n in names])
        # key strings only (a module object on an nn.Module cannot be deep-copied for the EMA model)
        self.k = dict(x=KEY.NODE_FEATURE, z=KEY.ATOMIC_NUMBERS, pos=KEY.POS, ei=KEY.EDGE_IDX, ev=KEY.EDGE_VEC, batch=KEY.BATCH, na=KEY.NUM_ATOMS)
        self.n_species = None
        # atomic number -> one-hot index (the checkpoint's type map), as model._preprocess does
        tm = cfg.get("_type_map") or cfg.get("type_map")
        zmax = max(int(k) for k in tm)
        lut = torch.full((zmax + 1,), -1, dtype=torch.long)
        for k, v in tm.items():
            lut[int(k)] = int(v)
        self.register_buffer("z2idx", lut)
        self.n_onehot = int(max(tm.values())) + 1
        for p in self.parameters():
            p.requires_grad_(True)

    def edges(self, xyz, a2t):
        """directed pairs (src, dst) of the same block type within the cutoff; blocked over types to bound memory"""
        order = torch.argsort(a2t, stable=True)
        t_sorted = a2t[order]
        uniq, counts = torch.unique_consecutive(t_sorted, return_counts=True)
        nmax = int(counts.max()); T = len(uniq)
        start = torch.cumsum(counts, 0) - counts
        pos_in = torch.arange(len(order), device=xyz.device) - torch.repeat_interleave(start, counts)
        tid = torch.repeat_interleave(torch.arange(T, device=xyz.device), counts)
        src_all, dst_all = [], []
        step = max(1, int(4e7 // (nmax * nmax)))
        x_sorted = xyz[order].float()
        for t0 in range(0, T, step):
            t1 = min(T, t0 + step); m = (tid >= t0) & (tid < t1)
            P = torch.full((t1 - t0, nmax, 3), 1e6, device=xyz.device)
            P[tid[m] - t0, pos_in[m]] = x_sorted[m]
            G = torch.full((t1 - t0, nmax), -1, dtype=torch.long, device=xyz.device)
            G[tid[m] - t0, pos_in[m]] = order[m]
            D = torch.cdist(P, P)
            ok = (D <= self.cutoff) & (G[:, :, None] >= 0) & (G[:, None, :] >= 0)
            ok &= ~torch.eye(nmax, dtype=torch.bool, device=xyz.device)[None]
            b, i, j = torch.nonzero(ok, as_tuple=True)
            src_all.append(G[b, i]); dst_all.append(G[b, j])
        return torch.cat(src_all), torch.cat(dst_all)

    def forward(self, z, xyz, a2t):
        k = self.k
        with torch.no_grad():
            src, dst = self.edges(xyz, a2t)
        pos = xyz.float()
        data = {k["x"]: self.z2idx[z.long()],      # species index; the model's first layers one-hot + embed it
                k["z"]: z.long(), k["pos"]: pos,
                k["ei"]: torch.stack([src, dst]), k["ev"]: pos[dst] - pos[src],
                k["batch"]: a2t.long(), k["na"]: torch.bincount(a2t.long())}
        for layer in self.layers:
            data = layer(data)
        return data[k["x"]]


class AtomNetScratch(nn.Module):
    """Atom-level feature network trained FROM SCRATCH (2026-11-24): no SevenNet-Nano weights or stored features.
    A SevenNet / NequIP-style stack (element embedding -> n_layers equivariant interaction blocks with C channels per
    irrep up to lmax, cutoff r_cut) on the isolated block geometry -> C scalars per atom. Same call as AtomFeat."""

    def __init__(self, C=128, lmax=2, n_layers=5, r_cut=5.0, n_radial=8, n_z=100, use_flash=True, n_h=0):
        super().__init__()
        from e3nn import o3
        from .model import IntraEncoder
        # n_h > 0 (2026-11-29, hydrogen-free sets): a one-hot of each atom's implicit hydrogen count (0 .. n_h-1, ty['nh']) is
        # appended to the element one-hot
        self.cutoff, self.n_z, self.n_h = float(r_cut), n_z, int(n_h)
        self.enc = IntraEncoder(n_z + self.n_h, C=C, lmax=lmax, n_layers=n_layers, n_radial=n_radial, r_cut=r_cut, use_flash=use_flash)
        self.out = o3.Linear(self.enc.irreps_out, o3.Irreps(f"{C}x0e"))

    edges = AtomFeat.edges

    def forward(self, z, xyz, a2t, nh=None):
        with torch.no_grad():
            src, dst = self.edges(xyz, a2t)
        onehot = torch.nn.functional.one_hot(z.long().clamp(max=self.n_z - 1), self.n_z).float()
        if self.n_h:
            h = torch.zeros_like(z) if nh is None else nh
            onehot = torch.cat([onehot, torch.nn.functional.one_hot(h.long().clamp(0, self.n_h - 1), self.n_h).float()], 1)
        x = self.enc(onehot, xyz.float(), src, dst)
        return self.out(x) + 0.0 * x.sum()   # every parameter gets a (zero) gradient: DDP-safe
