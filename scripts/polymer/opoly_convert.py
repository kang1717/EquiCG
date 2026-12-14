"""Convert one OPoly26 shard + its grain labels (opoly_label_shard.py) into the MLIP training format of scripts/train.py:
  OUT_DIR/chunks/<shard>.pt  list of numpy dicts: z, pos, mol_id (grain per atom), cell, centroid (grain mean position),
                             energy (eV), n_mol, natoms, refcode (MD-system name, for held-out splits), sid
  OUT_DIR/forces/<shard>.pt  {"forces": (sum natoms, 3) float32 eV/A}  (force sidecar, same frame order)
  OUT_DIR/stats/<shard>.json per-frame element counts + energy, for the per-element reference fit (opoly_refs.py)
Only neutral singlets (charge 0, spin multiplicity 1). The clusters are not periodic: each gets a cubic box BOX_PAD
(40 A) wider than its extent, so no periodic image comes within r_inter (15 A) or any other cutoff, and the periodic
graph code of equicg/data.py reduces to the plain cluster.
usage: opoly_convert.py SHARD.aselmdb GRAINS.npz OUT_DIR [--limit N]"""
import os, sys, re, json, argparse, collections, numpy as np, torch
from fairchem.core.datasets import AseDBDataset

ap = argparse.ArgumentParser(); ap.add_argument("shard"); ap.add_argument("grains"); ap.add_argument("out")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--box_pad", type=float, default=40.0)
a = ap.parse_args()
name = os.path.basename(a.shard).replace(".aselmdb", "")
for d in ("chunks", "forces", "stats"): os.makedirs(f"{a.out}/{d}", exist_ok=True)
G = np.load(a.grains); lab_all, off, ent = G["labels"], G["offsets"], G["entries"]
pos_of = {int(e): k for k, e in enumerate(ent)}
ds = AseDBDataset({"src": a.shard})
PAT = re.compile(r"_frame.*$")
frames, forces, stats, skipped = [], [], [], collections.Counter()
n_iter = len(ds) if not a.limit else min(a.limit, len(ds))
for i in range(n_iter):
    at = ds.get_atoms(i)
    if at.info.get("charge") != 0 or at.info.get("spin") != 1: skipped["charged/open-shell"] += 1; continue
    k = pos_of.get(i)
    if k is None: skipped["no grain labels"] += 1; continue
    lab = lab_all[off[k]:off[k + 1]].astype(np.int64)
    if len(lab) != len(at) or (lab < 0).any(): skipped["bad labels"] += 1; continue
    _, mol_id = np.unique(lab, return_inverse=True)                # contiguous 0..M-1
    pos = at.positions.astype(np.float32); z = at.numbers.astype(np.int64); M = int(mol_id.max()) + 1
    cen = np.zeros((M, 3)); np.add.at(cen, mol_id, at.positions); cen /= np.bincount(mol_id, minlength=M)[:, None]
    span = at.positions.max(0) - at.positions.min(0)
    cell = np.diag(span + a.box_pad).astype(np.float32)
    f = at.calc.results["forces"].astype(np.float32); e = float(at.calc.results["energy"])
    src = at.info["source"].replace("/orca.tar.zst", "")
    frames.append(dict(z=z, pos=pos, mol_id=mol_id.astype(np.int64), cell=cell, centroid=cen.astype(np.float32),
                       energy=e, n_mol=M, natoms=len(z), refcode=PAT.sub("", src.split("/")[-1]), sid=int(at.info["sid"])))
    forces.append(f)
    stats.append([e, {int(zz): int(c) for zz, c in zip(*np.unique(z, return_counts=True))}])
torch.save(frames, f"{a.out}/chunks/{name}.pt")
torch.save({"forces": np.concatenate(forces) if forces else np.zeros((0, 3), np.float32)}, f"{a.out}/forces/{name}.pt")
json.dump(stats, open(f"{a.out}/stats/{name}.json", "w"))
print(f"{name}: {len(frames)} frames kept of {n_iter}, skipped {dict(skipped)}; "
      f"grains/frame {np.mean([c['n_mol'] for c in frames]):.1f}, atoms/frame {np.mean([c['natoms'] for c in frames]):.1f}", flush=True)
