"""OPoly26 training metadata for scripts/train.py, from the outputs of opoly_convert.py:
  OUT/ref.pt     {elements, ref_energy {Z: eV}, energy_scale}   (--cache)
                 ref_energy: least-squares fit E ~ sum_Z n_Z e_Z over the train frames (SevenNet-style shift);
                 energy_scale: std of the per-atom residual (E - sum n_Z e_Z) / natoms, as compute_scale.py
  OUT/val.pt     {elements, ref_energy, energy_scale, crystals, split}: a random sample of --n_val validation
                 frames with forces, as torch dicts for CGDataset (--val_cache and --val_force_cache)
usage: opoly_refs.py TRAIN_DIR VAL_DIR OUT [--n_val 4000] [--n_fit 0 (all)]"""
import os, sys, glob, json, argparse, random, numpy as np, torch

ap = argparse.ArgumentParser(); ap.add_argument("train"); ap.add_argument("val"); ap.add_argument("out")
ap.add_argument("--n_val", type=int, default=4000); ap.add_argument("--n_fit", type=int, default=0)
a = ap.parse_args()
rows = []
for f in sorted(glob.glob(f"{a.train}/stats/*.json")): rows += json.load(open(f))
vfiles = sorted(glob.glob(f"{a.val}/chunks/*.pt"))
els = sorted({int(z) for _, c in rows for z in c})
vrows = []
for f in sorted(glob.glob(f"{a.val}/stats/*.json")): vrows += json.load(open(f))
els = sorted(set(els) | {int(z) for _, c in vrows for z in c})
if a.n_fit and len(rows) > a.n_fit: rows = random.Random(0).sample(rows, a.n_fit)
col = {z: k for k, z in enumerate(els)}
A = np.zeros((len(rows), len(els))); E = np.zeros(len(rows)); N = np.zeros(len(rows))
for r, (e, c) in enumerate(rows):
    for z, n in c.items(): A[r, col[int(z)]] = n
    E[r] = e; N[r] = A[r].sum()
coef, *_ = np.linalg.lstsq(A, E, rcond=None)
res = (E - A @ coef) / N
ref = {int(z): float(coef[col[z]]) for z in els}
scale = float(res.std())
print(f"fit on {len(rows)} train frames, {len(els)} elements {els}")
print(f"per-atom residual after reference: mean {res.mean():.4f} std {scale:.4f} eV, p1 {np.percentile(res,1):.3f} p99 {np.percentile(res,99):.3f}")
for z in els: print(f"  Z={z:3d}  e_ref {ref[z]:12.4f} eV   (in {int((A[:, col[z]] > 0).sum())} fit frames)")
os.makedirs(os.path.dirname(os.path.abspath(a.out + "/x")), exist_ok=True)
torch.save(dict(elements=els, ref_energy=ref, energy_scale=scale), f"{a.out}/ref.pt")

# validation cache (torch tensors, forces attached)
pool = []
for f in vfiles:
    ch = torch.load(f, weights_only=False)
    fz = torch.load(f.replace("/chunks/", "/forces/"), weights_only=False)["forces"]
    off = np.concatenate([[0], np.cumsum([c["natoms"] for c in ch])])
    pool += [(c, fz[off[i]:off[i + 1]]) for i, c in enumerate(ch)]
sel = random.Random(1).sample(pool, min(a.n_val, len(pool)))
T = lambda x, dt: torch.as_tensor(np.asarray(x), dtype=dt)
cr = [dict(z=T(c["z"], torch.long), pos=T(c["pos"], torch.float32), mol_id=T(c["mol_id"], torch.long),
           cell=T(c["cell"], torch.float32), centroid=T(c["centroid"], torch.float32), energy=T(c["energy"], torch.float64),
           n_mol=int(c["n_mol"]), natoms=int(c["natoms"]), forces=T(f, torch.float32), refcode=c["refcode"]) for c, f in sel]
torch.save(dict(elements=els, ref_energy=ref, energy_scale=scale, crystals=cr, split=["val"] * len(cr)), f"{a.out}/val.pt")
print(f"val cache: {len(cr)} frames (of {len(pool)} neutral-singlet val frames) -> {a.out}/val.pt")
