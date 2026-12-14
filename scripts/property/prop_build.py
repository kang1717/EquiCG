"""Property-prediction cache from an MCRT fine-tuning dataset (CIFs + "id,label" csv + dataset_split.json).

The CIFs carry no molecule (grain) labels, so grains are derived here: covalent bonds where
d < mult * (r_cov,i + r_cov,j) over periodic images, connected components = molecules (equicg.segment).
These are single-component CSP sets, so a segmentation is accepted only if every grain has the same
formula and no grain is bonded to its own periodic image; mult is tried in the order of --mults.
Crystals with no acceptable segmentation are skipped and listed in <out>.skipped.json.

-> <out> = dict(elements, ref_energy={}, energy_scale=1, crystals=[...], split=[...], label_mean, label_std, task)
   crystal dict as equicg.data expects: z, pos (unwrapped), mol_id, cell, centroid, energy (= the label), n_mol, natoms
usage: prop_build.py --data data/raw/mcrt/T2A_dataset --csv T2A_lattice_energy.csv --out runs/prop/LE_T2A/cache.pt
"""
import os, sys, json, argparse, time, collections, multiprocessing as mp
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
import warnings; warnings.filterwarnings("ignore")
from pymatgen.io.cif import CifParser
from pymatgen.io.ase import AseAtomsAdaptor
from equicg.segment import segment_molecules, SegmentationError

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--split", default="dataset_split.json"); ap.add_argument("--task", default="")
ap.add_argument("--mults", default="1.2,1.15,1.25,1.1,1.3")
a = ap.parse_args()
MULTS = [float(x) for x in a.mults.split(",")]


def one(item):
    cid, label = item
    try:
        # pymatgen: these CIFs list symmetry operations without a space-group name (ASE cannot read them)
        st = CifParser(os.path.join(a.data, "cifs", f"{cid}.cif")).parse_structures(primitive=False)[0]
        at = AseAtomsAdaptor.get_atoms(st)
    except Exception as e:
        return cid, None, f"read: {type(e).__name__}"
    why = "no finite segmentation"
    for mult in MULTS:
        try:
            mol_id, pos_u, cen = segment_molecules(at, mult=mult)
        except SegmentationError:
            continue
        z = at.get_atomic_numbers()
        forms = {tuple(sorted(collections.Counter(z[mol_id == m]).items())) for m in range(mol_id.max() + 1)}
        if len(forms) == 1:
            return cid, dict(z=z.astype(np.int64), pos=pos_u.astype(np.float32), mol_id=mol_id.astype(np.int64),
                             cell=np.asarray(at.get_cell()).astype(np.float32), centroid=cen.astype(np.float32),
                             energy=float(label), n_mol=int(mol_id.max() + 1), natoms=len(at), refcode=cid,
                             xtal_id=cid, sid=cid, mult=mult), None
        why = f"grains differ ({len(forms)} formulas)"
    return cid, None, why


labels = {}
for line in open(os.path.join(a.data, a.csv)):
    p = line.strip().split(",")
    if len(p) >= 2:
        try:
            labels[p[0]] = float(p[1])
        except ValueError:   # header line
            pass
spl = json.load(open(os.path.join(a.data, a.split)))
where = {cid: s for s, ids in spl.items() for cid in ids}
items = [(cid, labels[cid]) for cid in where if cid in labels]
print(f"{len(labels)} labels, {len(where)} in split, {len(items)} with both; building on {os.environ.get('NCPUS', 1)} processes", flush=True)
t0 = time.time(); cr, sp, skipped, mults = [], [], {}, collections.Counter()
with mp.get_context("fork").Pool(int(os.environ.get("NCPUS", "1"))) as pool:
    for n, (cid, c, why) in enumerate(pool.imap_unordered(one, items, chunksize=16)):
        if c is None:
            skipped[cid] = why
        else:
            mults[c.pop("mult")] += 1
            cr.append(c); sp.append(where[cid])
        if (n + 1) % 5000 == 0:
            print(f"  {n+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
tr = np.array([c["energy"] for c, s in zip(cr, sp) if s == "train"])
crystals = [dict(z=torch.tensor(c["z"]), pos=torch.tensor(c["pos"]), mol_id=torch.tensor(c["mol_id"]),
                 cell=torch.tensor(c["cell"]), centroid=torch.tensor(c["centroid"]),
                 energy=torch.tensor(c["energy"], dtype=torch.float64), n_mol=c["n_mol"], natoms=c["natoms"],
                 refcode=c["refcode"], xtal_id=c["xtal_id"], sid=c["sid"]) for c in cr]
elements = sorted({int(z) for c in cr for z in np.unique(c["z"])})
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.save(dict(elements=elements, ref_energy={}, energy_scale=1.0, crystals=crystals, split=sp, task=a.task,
                label_mean=float(tr.mean()), label_std=float(tr.std())), a.out)
json.dump(skipped, open(a.out + ".skipped.json", "w"), indent=1)
cnt = collections.Counter(sp); nm = collections.Counter(c["n_mol"] for c in cr)
print(f"done in {time.time()-t0:.0f}s: {len(cr)} crystals {dict(cnt)}, skipped {len(skipped)} "
      f"({dict(collections.Counter(skipped.values()))}); bond multiplier used {dict(mults)}; "
      f"molecules per cell {dict(sorted(nm.items()))}; elements {elements}; "
      f"train label mean {tr.mean():.4f} std {tr.std():.4f}", flush=True)
