"""ASE calculator for the grain model (equicg.model.CGModel): energy and all-atom forces (-dE/dx, autograd).

The grain assignment is fixed (one grain id per atom, e.g. the extxyz `grain_num` column or the cache's mol_id);
positions may be wrapped. Per call the calculator
  1. unwraps every grain (each atom to the periodic image nearest its grain's first atom; grains must be smaller
     than half the cell),
  2. builds the graph with ASE's primitive_neighbor_list, like SevenNet's calculator does:
       - one atom list at max(r_intra, r_contact): pairs in the same grain with zero shift -> intra edges
         (d < r_intra), every other pair -> contact edges (d < r_contact),
       - one list over the grain centroids at r_inter -> inter edges,
  3. evaluates the model on the GPU.
This gives the same edges as equicg.data.build_graph (training path); see check_against_build_graph().

  from equicg.calculator import CGCalculator
  calc = CGCalculator("checkpoints/mlip/rdx.pt", grain=atoms.arrays["grain_num"])
  atoms.calc = calc; atoms.get_potential_energy(); atoms.get_forces()
"""
import os, sys
import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import primitive_neighbor_list

from .data import load_cache, collate, move_to
from .io import build_mlip


def _contiguous(grain):
    first = {}
    for g in np.asarray(grain).tolist():
        first.setdefault(g, len(first))
    return np.array([first[g] for g in np.asarray(grain).tolist()], dtype=np.int64)


class CGCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, ckpt, grain, train_cache=None, device="cuda", use_flash=True, tp_backend=None, **kw):
        super().__init__(**kw)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if not use_flash:
            ck["args"]["no_flash"] = True
        self.model, a, tc = build_mlip(ck, train_cache, device, tp_backend="e3nn" if not use_flash else tp_backend)
        self.r_intra, self.r_inter, self.r_contact = a["r_intra"], a["r_inter"], a.get("r_contact", 0.0)
        self.ref = np.zeros(max(tc["elements"]) + 1)
        for z, e in tc["ref_energy"].items():
            self.ref[int(z)] = e
        self.mol = _contiguous(grain); self.M = int(self.mol.max()) + 1
        self.root = np.zeros(self.M, dtype=np.int64)
        for i in range(len(self.mol) - 1, -1, -1):
            self.root[self.mol[i]] = i
        self.dev = device

    def graph(self, atoms):
        z = atoms.numbers.astype(np.int64); cell = np.asarray(atoms.cell[:], dtype=np.float64)
        pos = atoms.positions.astype(np.float64); mol = self.mol; M = self.M
        d = pos - pos[self.root[mol]]
        pu = pos - np.round(d @ np.linalg.inv(cell)) @ cell                       # unwrapped grains
        cnt = np.bincount(mol, minlength=M)
        cen = np.zeros((M, 3)); np.add.at(cen, mol, pu); cen /= cnt[:, None]
        pbc = np.array([True, True, True])
        rc = max(self.r_intra, self.r_contact)
        i, j, S, dist = primitive_neighbor_list("ijSd", pbc, cell, pu, rc, self_interaction=False)
        same = (mol[i] == mol[j]) & np.all(S == 0, axis=1)
        ki = same & (dist < self.r_intra)
        kc = ~same & (dist < self.r_contact)
        ci, cj, cD = primitive_neighbor_list("ijD", pbc, cell, cen, self.r_inter, self_interaction=False)
        g = dict(z=torch.as_tensor(z), pos=torch.as_tensor(pu, dtype=torch.float32), atom2mol=torch.as_tensor(mol),
                 centroid=torch.as_tensor(cen, dtype=torch.float32),
                 intra_src=torch.as_tensor(j[ki]), intra_dst=torch.as_tensor(i[ki]),
                 inter_src=torch.as_tensor(ci, dtype=torch.long), inter_dst=torch.as_tensor(cj, dtype=torch.long),
                 inter_vec=torch.as_tensor(cD, dtype=torch.float32),
                 n_mol=M, natoms=len(z), energy=0.0, e_ref=float(self.ref[z].sum()))
        if self.r_contact > 0:
            g["contact_src"] = torch.as_tensor(j[kc]); g["contact_dst"] = torch.as_tensor(i[kc])
            g["contact_shift"] = torch.as_tensor(S[kc] @ cell, dtype=torch.float32)
        return g

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        b = move_to(collate([self.graph(self.atoms)]), self.dev)
        e, f = self.model(b, forces=True)
        self.results = {"energy": float(e.detach()[0]), "forces": f.detach().cpu().numpy().astype(np.float64)}


def check_against_build_graph(calc, crystal, ref_t):
    """Edge sets and energy/forces of the ASE path vs equicg.data.build_graph (training path) for one cache crystal."""
    from ase import Atoms
    from .data import build_graph
    g0 = build_graph(crystal, ref_t, calc.r_intra, calc.r_inter, calc.r_contact)
    at = Atoms(numbers=crystal["z"].numpy(), positions=crystal["pos"].double().numpy(),
               cell=crystal["cell"].double().numpy(), pbc=True)
    at.wrap()
    g1 = calc.graph(at)
    def es(g, s, d, sh=None):
        k = [g[s].tolist(), g[d].tolist()] + ([np.round(g[sh].numpy(), 3).tolist()] if sh else [])
        return set(map(lambda t: (t[0], t[1]) + (tuple(t[2]),) if len(t) == 3 else tuple(t), zip(*k)))
    out = dict(intra=(len(g0["intra_src"]), len(g1["intra_src"]),
                      es(g0, "intra_src", "intra_dst") == es(g1, "intra_src", "intra_dst")),
               contact=(len(g0["contact_src"]), len(g1["contact_src"]),
                        es(g0, "contact_src", "contact_dst", "contact_shift") == es(g1, "contact_src", "contact_dst", "contact_shift")),
               inter=(len(g0["inter_src"]), len(g1["inter_src"])))
    b0 = move_to(collate([g0]), calc.dev); e0, f0 = calc.model(b0, forces=True)
    at.calc = calc; e1 = at.get_potential_energy(); f1 = at.get_forces()
    out["dE_meV"] = 1e3 * abs(float(e0[0]) - e1)
    out["max_dF_meV_A"] = 1e3 * float(np.abs(f0.detach().cpu().numpy() - f1).max())
    return out


class CGFastCalculator(Calculator):
    """Fast ASE calculator: GPU cell lists (equicg.neighbors) + Verlet skin. Same energies/forces as CGCalculator.

    Candidate pairs are built on the GPU with cutoff + skin (atoms: max(r_intra, r_contact) + skin, grain centroids:
    r_inter + skin) and reused until some atom has moved more than skin/2 since the last build (centroids move at
    most as far as their atoms) or the cell changes; every call recomputes all distances and keeps only the pairs
    inside the true cutoffs, so the result is exact. Same-grain pairs without a lattice shift are the intra
    candidates (this is a per-grain search; grains must be smaller than half the cell), all others the contact ones.
    Positions are followed by their minimum-image displacement since the last build, so atoms wrapped back into the
    cell by the MD code do not break the shifts. skin=0 rebuilds on every call.
    """
    implemented_properties = ["energy", "forces"]

    def __init__(self, ckpt, grain, train_cache=None, device="cuda", use_flash=True, skin=0.5, tp_backend=None, **kw):
        super().__init__(**kw)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if not use_flash:
            ck["args"]["no_flash"] = True
        self.model, a, tc = build_mlip(ck, train_cache, device, tp_backend="e3nn" if not use_flash else tp_backend)
        self.r_intra, self.r_inter, self.r_contact = a["r_intra"], a["r_inter"], a.get("r_contact", 0.0)
        ref = torch.zeros(max(tc["elements"]) + 1, dtype=torch.float64)
        for z, e in tc["ref_energy"].items():
            ref[int(z)] = e
        self.ref = ref
        mol = torch.as_tensor(_contiguous(grain), device=device)
        self.mol, self.M, self.dev, self.skin = mol, int(mol.max()) + 1, device, float(skin)
        root = torch.full((self.M,), len(mol), dtype=torch.long, device=device)
        self.root = root.scatter_reduce(0, mol, torch.arange(len(mol), device=device), reduce="amin")
        self.cnt = torch.bincount(mol, minlength=self.M).double()
        self.n_build = 0; self.n_calls = 0; self._cell = None

    def _centroids(self, pu):
        return torch.zeros(self.M, 3, dtype=pu.dtype, device=self.dev).index_add_(0, self.mol, pu) / self.cnt[:, None]

    def _build(self, pos, cell):
        from .neighbors import cell_list_pairs
        inv = torch.linalg.inv(cell)
        d = pos - pos[self.root[self.mol]]
        pu = pos - torch.round(d @ inv) @ cell                         # unwrapped grains
        rc = max(self.r_intra, self.r_contact) + self.skin
        i, j, K = cell_list_pairs(pu, cell, rc)
        same = (self.mol[i] == self.mol[j]) & (K == 0).all(1)
        self.ia, self.ja = i[same], j[same]
        self.ic, self.jc, self.Kc = i[~same], j[~same], K[~same].double() @ cell
        cen = self._centroids(pu)
        self.ig, self.jg, Kg = cell_list_pairs(cen, cell, self.r_inter + self.skin)
        self.Kg = Kg.double() @ cell
        self.pos_ref, self.pu_ref, self._cell = pos.clone(), pu, cell.clone()
        self.n_build += 1
        return pu

    def graph(self, atoms):
        pos = torch.as_tensor(atoms.positions, dtype=torch.float64, device=self.dev)
        cell = torch.as_tensor(np.asarray(atoms.cell[:]), dtype=torch.float64, device=self.dev)
        self.n_calls += 1
        if self._cell is None or self.skin == 0 or not torch.equal(cell, self._cell):
            pu = self._build(pos, cell)
        else:
            dd = pos - self.pos_ref
            dd = dd - torch.round(dd @ torch.linalg.inv(cell)) @ cell  # minimum-image displacement since the build
            if float(dd.norm(dim=1).max()) > 0.5 * self.skin:
                pu = self._build(pos, cell)
            else:
                pu = self.pu_ref + dd
        cen = self._centroids(pu)
        ma = (pu[self.ia] - pu[self.ja]).norm(dim=1) < self.r_intra
        mc = (pu[self.ic] - pu[self.jc] - self.Kc).norm(dim=1) < self.r_contact
        vg = cen[self.jg] + self.Kg - cen[self.ig]
        mg = vg.norm(dim=1) < self.r_inter
        z = torch.as_tensor(atoms.numbers, dtype=torch.long, device=self.dev)
        f32 = torch.float32
        return dict(z=z, pos=pu.to(f32), centroid=cen.to(f32), atom2mol=self.mol,
                    intra_src=self.ja[ma], intra_dst=self.ia[ma],
                    contact_src=self.jc[mc], contact_dst=self.ic[mc], contact_shift=self.Kc[mc].to(f32),
                    inter_src=self.ig[mg], inter_dst=self.jg[mg], inter_vec=vg[mg].to(f32),
                    mol2crystal=torch.zeros(self.M, dtype=torch.long, device=self.dev),
                    e_ref=self.ref[z.cpu()].sum().reshape(1).to(self.dev),
                    energy=torch.zeros(1, dtype=torch.float64, device=self.dev),
                    natoms=torch.tensor([len(z)], device=self.dev), n_mol=self.M, n_crystals=1)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f = self.model(self.graph(self.atoms), forces=True)
        self.results = {"energy": float(e.detach()[0]), "forces": f.detach().cpu().numpy().astype(np.float64)}
