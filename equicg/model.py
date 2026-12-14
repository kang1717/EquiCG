"""Two-level equivariant coarse-grained crystal energy model.

Level 1 (IntraEncoder): NequIP-like message passing inside each molecule -> per-atom irreps.
Pooling: sum-pool + geometric-pool (atom features (x) SH(r_atom - centroid)) -> grain descriptor.
Level 2 (InterNet): equivariant message passing over molecules (periodic) -> per-grain scalar.
Energy = scale * sum_grain readout + per-element reference.
Forces = -dE/d(atom positions) by autograd (forward(batch, forces=True)).
"""
from __future__ import annotations
import torch
import torch.nn as nn
from e3nn import o3
from e3nn.nn import FullyConnectedNet
from .nn import FlashConv, bessel_basis, poly_cutoff, build_uvu, reachable_hidden, make_gate


def sh_of(irreps_sh, vec, eps=0.0):
    """Spherical harmonics of the direction of `vec`. With eps>0 the direction is the smooth
    vec/sqrt(|vec|^2+eps^2): identical to the unit vector for |vec| >> eps but vanishing like |vec|/eps
    at the origin, so forces (dE/dpos) stay finite when an atom sits (almost) on its molecule's
    centroid. The plain unit vector has a 1/|vec| derivative there, which blew up predicted forces
    to >1e4 eV/A for atoms within ~1e-4 A of the centroid (observed in force training)."""
    if eps > 0:
        vec = vec / torch.sqrt((vec * vec).sum(-1, keepdim=True) + eps * eps)
        return o3.spherical_harmonics(irreps_sh, vec, normalize=False, normalization="component")
    return o3.spherical_harmonics(irreps_sh, vec, normalize=True, normalization="component")


class GeoPool(nn.Module):
    """Geometric pooling (atoms -> molecule): per-atom message = TP(atom_feat, SH(r_atom - centroid))
    with radial-MLP weights, summed per molecule. Captures the intramolecular spatial layout.
    `eps` (A) smooths the direction at the centroid (see sh_of); 0 = legacy behaviour.
    Options (all off = the original pool):
      lmax_sh : degree of the SH of the atom->centroid direction (lmax_out limits the output irreps);
      attn    : learned per-atom weight sigmoid(MLP(atom scalars, radial)) on each message;
      iters   : rounds of atom<->grain message passing: after a pool, the grain state goes through a
                gate nonlinearity, is broadcast back to its atoms (TP with the atom's SH) and added
                to the atom features, and the atoms are pooled again with fresh weights."""

    def __init__(self, irreps_in, lmax_sh, lmax_out, n_radial, C=64, radial_hidden=64, eps=0.0,
                 attn=False, iters=1, r_cut=5.0, scaled=False, tau=0.2):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.eps, self.attn, self.iters = eps, attn, iters
        self.r_cut, self.n_radial, self.scaled, self.tau = r_cut, n_radial, scaled, tau
        if scaled:
            # envelope s^q with q = 1 + softplus(q_raw) >= 1 (bounded derivative at s=0); starts ~1.05
            self.q_raw = nn.Parameter(torch.tensor(-3.0))
            self.register_buffer("centers", torch.linspace(0.0, 1.0, n_radial))
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax_sh)
        tp_out, instr = build_uvu(self.irreps_in, self.irreps_sh, lmax_out)
        self.irreps_out = tp_out
        def make_tp():
            tp = o3.TensorProduct(self.irreps_in, self.irreps_sh, tp_out, instr,
                                  shared_weights=False, internal_weights=False)
            return tp, FullyConnectedNet([n_radial, radial_hidden, tp.weight_numel], torch.nn.functional.silu)
        # round 0 keeps the original parameter names (tp / radial) so old checkpoints load
        self.tp, self.radial = make_tp()
        extra = [make_tp() for _ in range(iters - 1)]
        self.tps2 = nn.ModuleList([t for t, _ in extra]); self.radials2 = nn.ModuleList([r for _, r in extra])
        if attn:
            self.attn_lin = o3.Linear(self.irreps_in, o3.Irreps(f"{C}x0e"))
            self.attn_mlps = nn.ModuleList([FullyConnectedNet([C + n_radial, radial_hidden, 1],
                                                              torch.nn.functional.silu)
                                            for _ in range(iters)])
        if iters > 1:
            hidden = reachable_hidden(tp_out, C, lmax_out)
            self.g_lin, self.gates = nn.ModuleList(), nn.ModuleList()
            self.back_tps, self.back_radials, self.back_lin = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            for _ in range(iters - 1):
                gate = make_gate(hidden)
                self.g_lin.append(o3.Linear(tp_out, gate.irreps_in)); self.gates.append(gate)
                b_out, b_instr = build_uvu(gate.irreps_out, self.irreps_sh, self.irreps_in.lmax)
                btp = o3.TensorProduct(gate.irreps_out, self.irreps_sh, b_out, b_instr,
                                       shared_weights=False, internal_weights=False)
                self.back_tps.append(btp)
                self.back_radials.append(FullyConnectedNet([n_radial, radial_hidden, btp.weight_numel],
                                                           torch.nn.functional.silu))
                self.back_lin.append(o3.Linear(b_out, self.irreps_in))

    def radial_features(self, rel_vec, atom2mol, M):
        """Returns (radial basis (N,n_radial), per-atom envelope (N,)).
        Legacy: Bessel basis of the absolute distance r with the intra cutoff (atoms beyond r_cut from
        the centroid contribute nothing; outer atoms of big molecules are down-weighted).
        Scaled: s = r / R_mol with R_mol a smooth maximum (softmax-weighted mean, temperature tau) of
        the molecule's atom-centroid distances, so the outermost atoms sit at s ~ 1 whatever the
        molecule size; Gaussian basis of s (no cutoff) and envelope s^q, so for a fixed r an atom
        contributes less the larger the molecule."""
        r = rel_vec.norm(dim=-1)
        if not self.scaled:
            return bessel_basis(r, self.r_cut, self.n_radial) * poly_cutoff(r, self.r_cut)[:, None], None
        rmax = torch.zeros(M, device=r.device, dtype=r.dtype).scatter_reduce(
            0, atom2mol, r.detach(), reduce="amax", include_self=False)
        w = torch.exp((r - rmax.index_select(0, atom2mol)) / self.tau)  # softmax weights (stabilised with the detached max)
        zs = torch.zeros(M, device=r.device, dtype=r.dtype).scatter_add_(0, atom2mol, w)
        R = torch.zeros(M, device=r.device, dtype=r.dtype).scatter_add_(0, atom2mol, w * r) / zs
        s = r / R.clamp(min=0.5).index_select(0, atom2mol)
        width = 1.0 / max(self.n_radial - 1, 1)
        basis = torch.exp(-((s[:, None] - self.centers) / width) ** 2)
        q = 1.0 + torch.nn.functional.softplus(self.q_raw)
        return basis, s.clamp(min=1e-6) ** q

    def forward(self, x, atom2mol, rel_vec, M):
        sh = sh_of(self.irreps_sh, rel_vec, self.eps)
        radial, env = self.radial_features(rel_vec, atom2mol, M)
        out = None
        for k in range(self.iters):
            if k > 0:  # grain -> atoms
                g = self.gates[k - 1](self.g_lin[k - 1](out))
                back = self.back_tps[k - 1](g.index_select(0, atom2mol), sh, self.back_radials[k - 1](radial))
                x = x + self.back_lin[k - 1](back)
            tp, rad = (self.tp, self.radial) if k == 0 else (self.tps2[k - 1], self.radials2[k - 1])
            msg = tp(x, sh, rad(radial))
            if self.attn:
                w = torch.sigmoid(self.attn_mlps[k](torch.cat([self.attn_lin(x), radial], dim=-1)))
                msg = msg * w
            if env is not None:
                msg = msg * env[:, None]
            out = torch.zeros(M, msg.shape[1], device=x.device, dtype=x.dtype)
            out.scatter_add_(0, atom2mol[:, None].expand(-1, msg.shape[1]), msg)
        return out


class IntraEncoder(nn.Module):
    def __init__(self, n_species, C=64, lmax=1, n_layers=3, n_radial=8, r_cut=5.0, use_flash=True):
        super().__init__()
        self.r_cut = r_cut
        self.n_radial = n_radial
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        self.embed = o3.Linear(o3.Irreps(f"{n_species}x0e"), o3.Irreps(f"{C}x0e"))
        self.convs = nn.ModuleList()
        irreps = o3.Irreps(f"{C}x0e")
        for _ in range(n_layers):
            conv = FlashConv(irreps, self.irreps_sh, C, lmax, n_radial, use_flash=use_flash)
            self.convs.append(conv)
            irreps = conv.irreps_out
        self.irreps_out = irreps

    def forward(self, onehot, pos, edge_src, edge_dst, vec_offset=None):
        x = self.embed(onehot)
        vec = pos.index_select(0, edge_dst) - pos.index_select(0, edge_src)  # index_select: cheap backward
        if vec_offset is not None:  # CUDA-graph padding (equicg/fastinfer.py): dummy edges pushed to r_cut
            vec = vec + vec_offset
        r = vec.norm(dim=-1)
        sh = sh_of(self.irreps_sh, vec)
        radial = bessel_basis(r, self.r_cut, self.n_radial) * poly_cutoff(r, self.r_cut)[:, None]
        for conv in self.convs:
            x = conv(x, edge_src, edge_dst, sh, radial)
        return x


class InterNet(nn.Module):
    def __init__(self, irreps_in, C=64, lmax=1, n_layers=3, n_radial=8, r_cut=8.0, use_flash=True):
        super().__init__()
        self.r_cut = r_cut
        self.n_radial = n_radial
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        self.convs = nn.ModuleList()
        irreps = o3.Irreps(irreps_in)
        for _ in range(n_layers):
            conv = FlashConv(irreps, self.irreps_sh, C, lmax, n_radial, use_flash=use_flash)
            self.convs.append(conv)
            irreps = conv.irreps_out
        self.irreps_out = irreps
        # scalar readout from the final scalars
        self.readout = o3.Linear(irreps, o3.Irreps("1x0e"))

    def forward(self, x, edge_src, edge_dst, edge_vec):
        r = edge_vec.norm(dim=-1)
        sh = sh_of(self.irreps_sh, edge_vec)
        radial = bessel_basis(r, self.r_cut, self.n_radial) * poly_cutoff(r, self.r_cut)[:, None]
        for conv in self.convs:
            x = conv(x, edge_src, edge_dst, sh, radial)
        return self.readout(x).squeeze(-1)  # (M,)


class CGModel(nn.Module):
    def __init__(self, elements, ref_energy, energy_scale=1.0,
                 C=64, lmax=1, lmax_intra=None, lmax_inter=None, n_intra=3, n_inter=3, n_radial=8,
                 r_intra=5.0, r_inter=8.0, use_flash=True, legacy_centroid=False, geo_eps=0.1,
                 lmax_geo=None, geo_attn=False, geo_iters=1, atom_energy=False, geo_scaled=False,
                 r_contact=0.0, n_contact=1, contact_energy=False, contact_delta=False, train_ref=False, readout="sum"):
        super().__init__()
        # legacy_centroid=True reproduces checkpoints trained before 2026-11-06, whose geometric pool
        # measured atoms from the stored cell-WRAPPED centroid (wrong by a lattice vector whenever the
        # unwrapped molecule's centre lies outside the cell). Default: centroid = mean atom position.
        self.legacy_centroid = legacy_centroid
        li = lmax_intra if lmax_intra is not None else lmax
        lo = lmax_inter if lmax_inter is not None else lmax
        self.lmax_intra, self.lmax_inter = li, lo
        self.elements = list(elements)
        n_species = len(self.elements)
        zmax = max(self.elements)
        z2idx = torch.full((zmax + 1,), -1, dtype=torch.long)
        for k, z in enumerate(self.elements):
            z2idx[z] = k
        self.register_buffer("z2idx", z2idx)
        ref = torch.zeros(zmax + 1, dtype=torch.float64)
        for z, e in ref_energy.items():
            ref[int(z)] = e
        self.register_buffer("ref_per_z", ref)
        self.energy_scale = float(energy_scale)
        # train_ref (2026-11-22): learnable per-element energy offsets on top of the fixed least-squares references
        # ref_per_z, in energy_scale units, initialised to 0 (a model fine-tuned from an older checkpoint starts identical).
        self.train_ref = train_ref
        if train_ref:
            self.ref_delta = nn.Parameter(torch.zeros(n_species))

        self.intra = IntraEncoder(n_species, C, li, n_intra, n_radial, r_intra, use_flash)
        # r_contact > 0: atom-level inter-molecular contacts. After the intra net, n_contact interaction
        # layers pass messages between atoms of DIFFERENT molecules (or periodic images) closer than
        # r_contact; the contact vectors are recomputed from the atom positions, so forces include them.
        self.r_contact = float(r_contact)
        # contact_delta: each contact layer adds only its message-driven change, x <- x + [gate(lin(msg)+sc(x)) - gate(sc(x))],
        # so atoms without contacts keep their intra features and E_contact is exactly 0 for an isolated molecule.
        # False = original update x <- gate(lin(msg)+sc(x)) + x (checkpoints before 2026-11-16).
        self.contact_delta = contact_delta
        if r_contact > 0:
            self.contact_convs = nn.ModuleList([
                FlashConv(self.intra.irreps_out, self.intra.irreps_sh, C, li, n_radial, use_flash=use_flash)
                for _ in range(n_contact)])
            # project back onto the intra irreps when the contact layer can reach more (l, p) types
            self.contact_proj = nn.ModuleList([
                o3.Linear(cv.irreps_out, self.intra.irreps_out) if cv.irreps_out != self.intra.irreps_out
                else nn.Identity() for cv in self.contact_convs])
        # geo_eps: smoothing length (A) of the atom->centroid direction; 0 = legacy (forces diverge
        # for atoms at the centroid). Checkpoints before 2026-11-07 were trained with 0.
        lg = lmax_geo if lmax_geo is not None else li  # SH degree of the geo-pool (grain gets l<=max(li,lg))
        self.lmax_geo = lg
        self.geo = GeoPool(self.intra.irreps_out, lg, max(li, lg), n_radial, C=C, eps=geo_eps,
                           attn=geo_attn, iters=geo_iters, r_cut=r_intra, scaled=geo_scaled)
        # combine sum-pool (intra.irreps_out) + geo-pool (geo.irreps_out) -> grain hidden (C each)
        combined = (self.intra.irreps_out + self.geo.irreps_out).sort().irreps.simplify()
        have = {(ir.l, ir.p) for _, ir in combined}
        from . import nn as _nn
        grain = o3.Irreps([(C, (l, p)) for l in range(max(li, lg) + 1) for p in (1, -1)
                           if (l, p) in have and _nn._kept(o3.Irrep(l, p))])
        self.combine = o3.Linear(self.intra.irreps_out + self.geo.irreps_out, grain)
        self.inter = InterNet(grain, C, lo, n_inter, n_radial, r_inter, use_flash)
        # atom_energy: the intra network also predicts a per-atom energy (linear readout of the atom
        # scalars); E = scale * (sum of atomic energies + sum of grain energies) + references
        self.atom_energy = atom_energy
        if atom_energy:
            self.atom_readout = o3.Linear(self.intra.irreps_out, o3.Irreps("1x0e"))
        # readout: "sum" = energy (sum of grain energies), "mean" = intensive property (mean over the
        # crystal's grains; property models: no atom energies, no element references)
        assert readout in ("sum", "mean")
        self.readout = readout
        # contact_energy: three separate energy terms (needs atom_energy and r_contact > 0):
        #   E_intra   = per-atom readout of the intra-net features BEFORE the contact layer
        #   E_contact = per-atom readout of the summed contact-layer messages (atoms of other molecules < r_contact)
        #   E_inter   = per-grain readout of the inter net
        self.contact_energy = contact_energy
        self.return_terms, self.last_terms = False, None   # set return_terms=True to keep the 3 terms in last_terms
        if contact_energy:
            assert atom_energy and r_contact > 0, "contact_energy needs atom_energy and r_contact > 0"
            self.contact_readout = o3.Linear(self.intra.irreps_out, o3.Irreps("1x0e"))

    def forward(self, batch, forces=False):
        """Returns energies (B,), or (energies, forces (N,3)) if forces=True."""
        z_idx = self.z2idx[batch["z"]]
        onehot = torch.zeros(z_idx.shape[0], len(self.elements), device=z_idx.device,
                             dtype=torch.get_default_dtype())
        onehot.scatter_(1, z_idx[:, None], 1.0)

        pos = batch["pos"]
        if forces:
            pos = pos.detach().requires_grad_(True)
        atom2mol = batch["atom2mol"]
        M = int(batch["n_mol"])
        # molecule centroids from the (unwrapped) atom positions, so they move with the atoms
        cnt = torch.zeros(M, device=pos.device, dtype=pos.dtype).scatter_add_(
            0, atom2mol, torch.ones_like(pos[:, 0]))
        cen = torch.zeros(M, 3, device=pos.device, dtype=pos.dtype).scatter_add_(
            0, atom2mol[:, None].expand(-1, 3), pos) / cnt[:, None]

        atom_feat = self.intra(onehot, pos, batch["intra_src"], batch["intra_dst"], batch.get("intra_vec_offset"))
        intra_feat, contact_feat = atom_feat, None
        if self.r_contact > 0:
            cs, cd = batch["contact_src"], batch["contact_dst"]
            cvec = pos.index_select(0, cd) - pos.index_select(0, cs) - batch["contact_shift"].to(pos.dtype)
            cr = cvec.norm(dim=-1)
            csh = sh_of(self.intra.irreps_sh, cvec)
            crad = bessel_basis(cr, self.r_contact, self.intra.n_radial) * poly_cutoff(cr, self.r_contact)[:, None]
            for conv, proj in zip(self.contact_convs, self.contact_proj):
                if self.contact_delta:
                    atom_feat = atom_feat + proj(conv.delta(atom_feat, cs, cd, csh, crad))
                else:
                    out = conv(atom_feat, cs, cd, csh, crad)
                    atom_feat = out if isinstance(proj, nn.Identity) else atom_feat + proj(out)
                if self.contact_energy:   # contact part of the features = what the contact layers added
                    contact_feat = atom_feat - intra_feat

        # sum pool
        sum_pool = torch.zeros(M, atom_feat.shape[1], device=pos.device, dtype=atom_feat.dtype)
        sum_pool.scatter_add_(0, atom2mol[:, None].expand(-1, atom_feat.shape[1]), atom_feat)
        # geometric pool
        rel = pos - (batch["centroid"] if self.legacy_centroid else cen).index_select(0, atom2mol)
        geo_pool = self.geo(atom_feat, atom2mol, rel, M)

        grain = self.combine(torch.cat([sum_pool, geo_pool], dim=-1))
        inter_vec = batch["inter_vec"]
        if forces:  # same values; lets the gradient reach the atoms through the centroids
            d = cen - cen.detach()
            inter_vec = inter_vec + d.index_select(0, batch["inter_dst"]) - d.index_select(0, batch["inter_src"])
        e_mol = self.inter(grain, batch["inter_src"], batch["inter_dst"], inter_vec)  # (M,)

        B = int(batch["n_crystals"])
        e_pred = torch.zeros(B, device=pos.device, dtype=e_mol.dtype)
        e_pred.scatter_add_(0, batch["mol2crystal"], e_mol)
        if self.readout == "mean":
            n_mol = torch.zeros(B, device=pos.device, dtype=e_mol.dtype).scatter_add_(
                0, batch["mol2crystal"], torch.ones_like(e_mol))
            return e_pred / n_mol
        a2c = batch["mol2crystal"][atom2mol]
        if self.contact_energy:
            e_intra = self.atom_readout(intra_feat).squeeze(-1)
            e_cont = self.contact_readout(contact_feat).squeeze(-1)
            e_pred.scatter_add_(0, a2c, e_intra + e_cont)
            if self.return_terms:  # (B, 3) energies in eV, without references: intra, contact, inter
                t = torch.zeros(B, 3, device=pos.device, dtype=e_mol.dtype)
                t[:, 0].scatter_add_(0, a2c, e_intra); t[:, 1].scatter_add_(0, a2c, e_cont)
                t[:, 2].scatter_add_(0, batch["mol2crystal"], e_mol)
                self.last_terms = t * self.energy_scale
        elif self.atom_energy:
            e_atom = self.atom_readout(atom_feat).squeeze(-1)
            e_pred.scatter_add_(0, a2c, e_atom)
        if self.train_ref:
            e_pred.scatter_add_(0, a2c, self.ref_delta[z_idx].to(e_pred.dtype))
        e_pred = e_pred * self.energy_scale + batch["e_ref"].to(e_pred.dtype)
        if forces:
            f = -torch.autograd.grad(e_pred.sum(), pos, create_graph=self.training)[0]
            return e_pred, f
        return e_pred

    def reference_energy(self, z):
        """Sum of per-element reference energies for atomic numbers z (LongTensor)."""
        return self.ref_per_z[z].sum()
