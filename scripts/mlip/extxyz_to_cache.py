"""Convert grain-labelled extended-XYZ files (CGAANet format, figshare 10.6084/m9.figshare.28914470) into the
training cache read by equicg.data.CGDataset.

Input frames must carry, per atom: species, pos, forces, grain_num (grain id); per frame: Lattice, pbc and an energy
(key --energy_key, default "energy" = potential energy; the RDX files also hold tot_energy = potential + kinetic,
which must NOT be used). grain_type / intra_grain_sequence / momenta are ignored.

Per frame the converter
  * maps grain_num to contiguous grain ids 0..M-1 (order of first appearance),
  * unwraps every grain: each atom is moved to the periodic image nearest its grain's first atom (the intra-grain
    graph of the model uses plain distances, no periodic images), and checks that no grain extends beyond half the
    smallest cell height (otherwise this unwrapping would be ambiguous -> error),
  * stores the grain centroids (plain mean of the unwrapped atoms; the model recomputes its own centres).

Element reference energies are fitted by least squares on the TRAINING frames (E ~ sum_z n_z e_z, minimum-norm
solution, so compositions that are linear combinations of each other, e.g. Li + PF6 always together, are fine);
energy_scale = RMS per-atom residual of that fit. The validation cache gets the same references.

  # one file, random split (fraction --val_frac to validation):
  python scripts/extxyz_to_cache.py --train RDX_mol_octa2.extxyz --val_frac 0.1 --out data/rdx
  # separate train / validation files:
  python scripts/extxyz_to_cache.py --train train.extxyz --val valid.extxyz --out data/ec_emc
Writes <out>/train.pt, <out>/val.pt and <out>/info.json.
"""
import argparse, json, os, time
import numpy as np
import torch


def read_frames(path, energy_key, limit=0):
    from ase.io import iread
    out = []
    t0 = time.time()
    for k, a in enumerate(iread(path, index=":", format="extxyz")):
        info = a.info
        if energy_key in info:
            e = float(info[energy_key])
        else:   # ASE >= 3.23 moves energy/forces into a SinglePointCalculator
            e = float(a.calc.results["energy"]) if energy_key == "energy" else None
            if e is None:
                raise KeyError(f"frame {k}: no '{energy_key}' in {path}")
        if "forces" in a.arrays:
            f = np.asarray(a.arrays["forces"], dtype=np.float64)
        else:
            f = np.asarray(a.calc.results["forces"], dtype=np.float64)
        g = np.asarray(a.arrays["grain_num"]).astype(np.int64)
        out.append((a.numbers.astype(np.int64), a.positions.astype(np.float64), np.asarray(a.cell[:], dtype=np.float64),
                    g, e, f))
        if limit and len(out) >= limit:
            break
        if (k + 1) % 5000 == 0:
            print(f"  {path}: {k + 1} frames read ({time.time() - t0:.0f} s)", flush=True)
    return out


def to_crystal(z, pos, cell, grain, energy, forces, tag):
    _, mol = np.unique(grain, return_inverse=True)          # contiguous 0..M-1
    # order grains by first appearance (keeps the file's grain order)
    first = {}
    for i, g in enumerate(mol):
        first.setdefault(g, len(first))
    mol = np.array([first[g] for g in mol], dtype=np.int64)
    M = int(mol.max()) + 1
    Linv = np.linalg.inv(cell)
    root = np.zeros(M, dtype=np.int64)
    for i in range(len(mol) - 1, -1, -1):
        root[mol[i]] = i                                       # first atom of each grain
    d = pos - pos[root[mol]]
    fr = d @ Linv
    pu = pos - np.round(fr) @ cell                             # nearest image of the grain's first atom
    V = abs(np.linalg.det(cell))
    h = np.array([V / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])) for k in range(3)])
    ext = np.linalg.norm(pu - pu[root[mol]], axis=1).max()
    if ext > 0.5 * h.min() - 0.1:
        raise ValueError(f"{tag}: a grain extends {ext:.2f} A from its first atom, > half the smallest cell height "
                         f"{h.min():.2f} A: grain unwrapping is ambiguous")
    cnt = np.bincount(mol, minlength=M)
    cen = np.zeros((M, 3)); np.add.at(cen, mol, pu); cen /= cnt[:, None]
    return dict(z=torch.as_tensor(z), pos=torch.as_tensor(pu, dtype=torch.float32), mol_id=torch.as_tensor(mol),
                cell=torch.as_tensor(cell, dtype=torch.float32), centroid=torch.as_tensor(cen, dtype=torch.float32),
                energy=torch.tensor(energy, dtype=torch.float64), n_mol=M, natoms=len(z),
                forces=torch.as_tensor(forces, dtype=torch.float32), refcode=tag)


def fit_refs(crystals, elements):
    idx = {z: k for k, z in enumerate(elements)}
    A = np.zeros((len(crystals), len(elements))); E = np.zeros(len(crystals)); N = np.zeros(len(crystals))
    for r, c in enumerate(crystals):
        zz, n = np.unique(c["z"].numpy(), return_counts=True)
        for z, k in zip(zz, n): A[r, idx[int(z)]] = k
        E[r] = float(c["energy"]); N[r] = c["natoms"]
    ref, *_ = np.linalg.lstsq(A, E, rcond=None)
    res = (E - A @ ref) / N
    return {int(z): float(ref[idx[z]]) for z in elements}, float(np.sqrt(np.mean(res ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="extxyz with the training frames")
    ap.add_argument("--val", default=None, help="extxyz with the validation frames (else random split of --train)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--energy_key", default="energy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_frames", type=int, default=0, help="debug: only the first N frames of each file")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def load(path):
        fr = read_frames(path, a.energy_key, a.max_frames)
        base = os.path.basename(path)
        return [to_crystal(*f, tag=f"{base}:{k}") for k, f in enumerate(fr)]

    tr = load(a.train)
    if a.val:
        va = load(a.val)
    else:
        rng = np.random.default_rng(a.seed); perm = rng.permutation(len(tr))
        nv = max(1, int(round(a.val_frac * len(tr))))
        vset = set(perm[:nv].tolist())
        va = [c for k, c in enumerate(tr) if k in vset]; tr = [c for k, c in enumerate(tr) if k not in vset]
    elements = sorted({int(z) for c in tr + va for z in c["z"].unique().tolist()})
    ref, scale = fit_refs(tr, elements)
    for name, cs in (("train", tr), ("val", va)):
        torch.save(dict(elements=elements, ref_energy=ref, energy_scale=scale, crystals=cs, split=[name] * len(cs)),
                   os.path.join(a.out, f"{name}.pt"))
    sizes = lambda cs: {int(n): int(k) for n, k in zip(*np.unique([c["natoms"] for c in cs], return_counts=True))}
    grains = lambda cs: {int(n): int(k) for n, k in zip(*np.unique([c["n_mol"] for c in cs], return_counts=True))}
    fmax = max(float(c["forces"].abs().max()) for c in tr)
    info = dict(train_file=a.train, val_file=a.val, val_frac=None if a.val else a.val_frac, seed=a.seed,
                energy_key=a.energy_key, n_train=len(tr), n_val=len(va), elements=elements, ref_energy=ref,
                energy_scale_eV_per_atom=scale, atoms_per_frame_train=sizes(tr), grains_per_frame_train=grains(tr),
                max_abs_force_train=fmax)
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
