"""MOF diffusion network with the layout of Fig. 1b of the paper (2026-12-06), i.e. that of the property models and the
interatomic potentials (equicg/model.py CGModel):

  atoms of a block -> intra-grain interaction blocks (TENSOR atom features, equicg/model.py IntraEncoder)
                   -> contact interaction block on the atoms (FlashConv.delta over the contact edges)
                   -> h_a = h_a^intra + contact update
                   -> equivariant pooling (sum pool + GeoPool of the tensor features) -> grain feature H_G
                   -> inter-grain interaction blocks -> linear heads (translation 1o, rotation 1e, lattice 0e + 2e)

Differences from equicg/diffusion.py RigidDiffusionNet (kept for the older checkpoints): the atom network passes all of its
irreps (not only scalars) to the pooling; the contact messages act on the atoms before the pooling (not inside the
inter-grain network); no hand-made chirality channel (the atom features contain pseudoscalars); the grain feature is
pooled in the lab frame of every block copy (the atom features of a block type are rotated to the copy first).
What a diffusion model needs in addition to Fig. 1b: the noise-level embedding (added to the grain scalars; the contact
block sees it and its update is scaled by a learned function of it, as --contact_t before).

Torsion model (tors=True): two atom-level heads after the inter-grain network, the ones of the older model
(equicg/atomdisp.py AtomDispHead; residual displacement and torsion torque -> one pseudoscalar per rotatable bond), fed with
the scalar part of h_a and the final grain feature. A tensor-input head (head="tensor") was tried first, see __init__."""
from __future__ import annotations
import torch
import torch.nn as nn
from e3nn import o3

from e3nn.nn import FullyConnectedNet
from .nn import FlashConv, bessel_basis, poly_cutoff, build_uvu, make_gate
from .model import GeoPool, sh_of
from .diffusion import Wigner, SinEmb


LAB_TORS = True    # False: torsion-model atom features computed per copy in its block frame, then Wigner-rotated (same result)

class Fig1bDiffusionNet(nn.Module):
    def __init__(self, C=128, lmax=2, n_intra=3, n_inter=5, n_radial=8, r_inter=20.0, r_atom=6.0, atom_rcut=5.5,
                 geo_eps=0.1, use_flash=True, sigma_L=0.2, tors=False, feat_extra=0, head="old", node_heads=False):
        super().__init__()
        from .atomfeat import AtomNetScratch
        assert r_atom > 0
        self.C, self.lmax, self.n_radial = C, lmax, n_radial
        self.r_inter, self.r_atom, self.sigma_L = float(r_inter), float(r_atom), sigma_L
        self.mattergen = False; self.atom_scratch = n_intra; self.atom_disp = False; self.atom_rot = False
        # ---- atomic level: intra-grain interaction blocks, tensor output
        self.atom_net = AtomNetScratch(C=C, lmax=lmax, n_layers=n_intra, r_cut=float(atom_rcut), use_flash=use_flash)
        del self.atom_net.out                      # (the scalar readout of the older model)
        ir_a = self.atom_net.enc.irreps_out
        assert ir_a[0].mul == C and ir_a[0].ir == o3.Irrep("0e")
        self.ir_a = ir_a
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax)
        # extra stored atom scalars (the connection-point column of the torsion data, --bind) -> atom scalars
        self.feat_extra = int(feat_extra)
        if self.feat_extra:
            self.extra_in = nn.Linear(self.feat_extra, C)
        self.wigner = Wigner()
        self.temb = SinEmb(32, C)
        # ---- contact interaction block (atoms of different blocks within r_atom), as CGModel with contact_delta
        self.contact = FlashConv(ir_a, self.irreps_sh, C, lmax, n_radial, use_flash=use_flash)
        self.contact_proj = o3.Linear(self.contact.irreps_out, ir_a) if self.contact.irreps_out != ir_a else nn.Identity()
        self.ct_in = nn.Linear(C, C); self.ct_gate = nn.Linear(C, 1)       # noise level: input and scale 2 sigmoid(.) (= 1 at start)
        with torch.no_grad():
            self.ct_gate.weight.zero_(); self.ct_gate.bias.zero_()
        # ---- equivariant pooling: sum pool + geometric pool -> grain feature
        self.geo = GeoPool(ir_a, lmax, lmax, n_radial, C=C, eps=geo_eps, attn=True, iters=1, scaled=True)
        have = {(ir.l, ir.p) for _, ir in (ir_a + self.geo.irreps_out)}
        grain = o3.Irreps([(C, (l, p)) for l in range(lmax + 1) for p in (1, -1) if (l, p) in have])
        self.grain_irreps = grain
        self.combine = o3.Linear(ir_a + self.geo.irreps_out, grain)
        # ---- inter-grain interaction blocks
        self.convs = nn.ModuleList(); irreps = grain
        for _ in range(n_inter):
            conv = FlashConv(irreps, self.irreps_sh, C, lmax, n_radial, use_flash=use_flash)
            self.convs.append(conv); irreps = conv.irreps_out
        self.irreps_out = irreps
        # ---- grain-level heads
        self.head_tr = o3.Linear(irreps, o3.Irreps("1x1o"))
        self.head_rot = o3.Linear(irreps, o3.Irreps("1x1e"))
        self.head_lat = o3.Linear(irreps, o3.Irreps("1x0e+1x2e"))
        self.head_flip = o3.Linear(irreps, o3.Irreps("1x0e"))              # unused (weight 0 in the loss); kept for the training loop
        with torch.no_grad():
            self.head_flip.weight.zero_(); self.head_lat.weight.zero_()
        rtp = o3.ReducedTensorProducts("ij=ji", i="1o")
        self.register_buffer("sym_basis", rtp.change_of_basis.clone())
        # ---- atom-level head of the torsion model
        self.tors = bool(tors); self.head = head
        if self.tors:
            # head = "old" (default, user 2026-12-06 "both torsion and residual from the old way"): the two atom-level heads of
            # the older model, unchanged (equicg/atomdisp.py AtomDispHead: atom scalars + scalars of the final grain feature -> two
            # rounds of scalar x Y messages in the block, one over the contacts -> gated sum with the grain vectors); the atom
            # scalars are the scalar part of h_a. head = "tensor": the tensor-input head tried first for the torsion score (its
            # residual loss stayed ~0.15-0.2 above the older model's in the first epoch; the torsion loss was level), with the
            # older head for the residual.
            from .atomdisp import AtomDispHead, R_INTRA
            assert head in ("old", "tensor")
            self.head_u = AtomDispHead(C, irreps, lmax, R_INTRA, r_atom)
            if head == "old":
                self.head_t = AtomDispHead(C, irreps, lmax, R_INTRA, r_atom)
            else:
                self.g2a = o3.Linear(irreps, ir_a)                             # final grain feature (all irreps) -> its atoms
                up_out, up_instr = build_uvu(irreps, self.irreps_sh, lmax)       # grain feature x Y(d_a): reverse of the geometric pooling
                self.up_tp = o3.TensorProduct(irreps, self.irreps_sh, up_out, up_instr, shared_weights=False, internal_weights=False)
                self.up_radial = FullyConnectedNet([n_radial, 64, self.up_tp.weight_numel], torch.nn.functional.silu)
                self.up_lin = o3.Linear(up_out, ir_a)
                self.t_in = nn.Linear(C, C)
                from .atomdisp import R_INTRA
                self.r_head = float(R_INTRA)                                   # cutoff of the intra edges of the batches (isrc, idst, ivec)
                self.h_intra = FlashConv(ir_a, self.irreps_sh, C, lmax, n_radial, use_flash=use_flash)
                assert self.h_intra.irreps_out == ir_a
                self.h_contact = FlashConv(ir_a, self.irreps_sh, C, lmax, n_radial, use_flash=use_flash)
                self.h_proj = o3.Linear(self.h_contact.irreps_out, ir_a) if self.h_contact.irreps_out != ir_a else nn.Identity()
                self.h_out = o3.Linear(ir_a, o3.Irreps("1x1o"))                 # torsion torque vectors
                with torch.no_grad():
                    self.h_out.weight.mul_(0.1)                                # small initial atom vectors
            self.tors_scale = nn.Parameter(torch.ones(7))
            # metal clusters (--nodes): their own residual and torsion heads, same architecture, trained from scratch
            self.node_heads = bool(node_heads)
            if self.node_heads:
                assert head == "old"
                self.head_u_n = AtomDispHead(C, irreps, lmax, R_INTRA, r_atom)
                self.head_t_n = AtomDispHead(C, irreps, lmax, R_INTRA, r_atom)
                self.tors_scale_n = nn.Parameter(torch.ones(7))

    # ------------------------------------------------------------------------------------------
    def type_atoms(self, b):
        """tensor features of the atoms of every block type, in the frame of the stored block geometry"""
        an = self.atom_net; z, xyz, a2t = b["z"], b["xyz"], b["atom2type"]
        with torch.no_grad():
            src, dst = an.edges(xyz, a2t)
        onehot = torch.nn.functional.one_hot(z.long().clamp(max=an.n_z - 1), an.n_z).float()
        x = an.enc(onehot, xyz.float(), src, dst)
        if self.feat_extra:
            x = torch.cat([x[:, :self.C] + self.extra_in(b["feat"][:, -self.feat_extra:].to(x.dtype)), x[:, self.C:]], 1)
        return x

    def lab_atoms(self, b):
        """torsion model: every block copy has its own shape (torsions and residuals), so the intra-grain blocks run on the
        atoms of every copy at their current positions in the crystal frame (b["arel"] = h R X, offsets from the copy
        centroid); the tensor features come out in the crystal frame and need no Wigner rotation. Same result as
        type_atoms + Wigner rotation (equivariant network), up to rounding."""
        an = self.atom_net; ai = b["atidx"]; z = b["z"].index_select(0, ai); xyz = b["arel"].float(); a2m = b["amol"]
        with torch.no_grad():
            src, dst = an.edges(xyz, a2m)
        onehot = torch.nn.functional.one_hot(z.long().clamp(max=an.n_z - 1), an.n_z).float()
        x = an.enc(onehot, xyz, src, dst)
        if self.feat_extra:
            fx = b["feat"].index_select(0, ai)[:, -self.feat_extra:]
            x = torch.cat([x[:, :self.C] + self.extra_in(fx.to(x.dtype)), x[:, self.C:]], 1)
        return x

    def _edge(self, vec, r_cut):
        r = vec.norm(dim=-1)
        return sh_of(self.irreps_sh, vec), bessel_basis(r, r_cut, self.n_radial) * poly_cutoff(r, r_cut)[:, None]

    def forward(self, b):
        C = self.C; amol = b["amol"]; M = b["rot"].shape[0]
        # atom features of every block copy in the lab frame
        if self.tors and LAB_TORS:   # torsion model: computed from the current positions in the crystal frame, no rotation
            x = self.lab_atoms(b)
        else:                        # rigid model: once per block type in its stored frame, then Wigner-rotated to every copy
            x = self.type_atoms(b).index_select(0, b["atidx"])
            x = self.wigner.rotate(x, self.ir_a, b["rot"].index_select(0, amol).to(x.dtype), b["hand"].index_select(0, amol).to(x.dtype))
        glob = torch.stack([b["logvol"], torch.log(b["natoms"])], dim=1)
        te = self.temb(b["t"], glob).index_select(0, b["mol2crys"])          # (M, C)
        te_a = te.index_select(0, amol)
        # contact interaction block: h_a = h_a^intra + (message-driven update)
        csh, crad = self._edge(b["avec"].to(x.dtype), self.r_atom)
        xin = torch.cat([x[:, :C] + self.ct_in(te_a), x[:, C:]], 1)
        dx = self.contact_proj(self.contact.delta(xin, b["asrc"], b["adst"], csh, crad))
        x = x + dx * (2.0 * torch.sigmoid(self.ct_gate(te_a)))
        # equivariant pooling
        arel = b["arel"].to(x.dtype)
        nat = torch.zeros(M, device=x.device, dtype=x.dtype).index_add_(0, amol, torch.ones_like(x[:, 0]))
        sp = torch.zeros(M, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, amol, x) / nat.sqrt()[:, None]
        g = self.combine(torch.cat([sp, self.geo(x, amol, arel, M)], dim=-1))
        g = torch.cat([g[:, :C] + te, g[:, C:]], 1)
        # inter-grain interaction blocks
        sh, radial = self._edge(b["edge_vec"], self.r_inter)
        y = g
        for conv in self.convs:
            y = conv(y, b["edge_src"], b["edge_dst"], sh, radial)
        # grain-level heads (as RigidDiffusionNet)
        v = self.head_tr(y)
        Bc = int(b["n_crystals"]); mc = b["mol2crys"]
        nmol = torch.zeros(Bc, device=y.device, dtype=y.dtype).index_add_(0, mc, torch.ones_like(v[:, 0]))
        v = v - (torch.zeros(Bc, 3, device=y.device, dtype=y.dtype).index_add_(0, mc, v) / nmol[:, None]).index_select(0, mc)
        w = self.head_rot(y)
        lat6 = torch.zeros(Bc, 6, device=y.device, dtype=y.dtype).index_add_(0, mc, self.head_lat(y))
        dL = torch.einsum("bk,kij->bij", lat6, self.sym_basis.to(y.dtype))
        epsL = dL / (self.sigma_L * b["mu"])[:, None, None]
        out = dict(score_F=v, score_R=w, eps_L=epsL, flip_logit=self.head_flip(y).squeeze(-1))
        if self.tors:
            from .atomdisp import project_rigid_t
            from .tordiff import torque
            nh = getattr(self, "node_heads", False)
            an = b["mnode"].to(y.dtype).index_select(0, amol)[:, None] if nh else None   # 1 on the atoms of metal clusters
            u = self.head_u(x[:, :C], y, te, b)
            if nh:
                u = u * (1 - an) + self.head_u_n(x[:, :C], y, te, b) * an
            out["eps_U"] = project_rigid_t(u, arel, amol, M)
            if self.head == "old":
                vv = self.head_t(x[:, :C], y, te, b)                          # (Na, 3): torque vector per atom
                if nh:
                    vv = vv * (1 - an) + self.head_t_n(x[:, :C], y, te, b) * an
            else:
                ya = y.index_select(0, amol)
                rb, env = self.geo.radial_features(arel, amol, M)                # scaled radius s_a of the atom in its block, envelope s_a^q
                up = self.up_tp(ya, sh_of(self.irreps_sh, arel, self.geo.eps), self.up_radial(rb)) * env[:, None]
                h = x + self.g2a(ya) + self.up_lin(up)
                h = torch.cat([h[:, :C] + self.t_in(te_a), h[:, C:]], 1)
                ish, irad = self._edge(b["ivec"].to(x.dtype), self.r_head)
                h = self.h_intra(h, b["isrc"], b["idst"], ish, irad)
                h = h + self.h_proj(self.h_contact.delta(h, b["asrc"], b["adst"], csh, crad))
                vv = self.h_out(h)
            if len(b["tb_j"]):
                tq = torque(vv, arel, b)
                sc = self.tors_scale[b["tb_n"].clamp(max=6)]
                if nh:
                    bn = b["mnode"].to(y.dtype).index_select(0, b["tb_mol"])
                    sc = sc * (1 - bn) + self.tors_scale_n[b["tb_n"].clamp(max=6)] * bn
                out["score_T"] = tq * b["hand"].index_select(0, b["tb_mol"]).to(y.dtype) * sc
            else:
                out["score_T"] = torch.zeros(0, device=y.device, dtype=y.dtype)
        return out
