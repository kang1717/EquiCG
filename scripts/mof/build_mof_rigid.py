"""Rigid building-block dataset of MOFs (QMOF or BW-DB) for the crystal diffusion model.

Per structure:
  1. metal-oxo decomposition into clusters + linkers (+ free guests) with equicg/mof_blocks.py;
     dropped if a block is infinite (rod/layer SBU), if it has no cluster or no linker, if it has more than
     --max_blocks blocks or a block has more than --max_block_atoms atoms (MOFDiff / MOFFlow limits: 20, 200);
  2. blocks are grouped into types (formula + shape); all copies of a type get the same atom order
     (principal-axes guess + per-element Hungarian assignment + Kabsch, iterated), so the existing
     scripts/build_rigid.py fit (rigid mean geometry, handedness, symmetric lattice gauge) applies unchanged;
     a copy that does not fit the type rigidly (rmsd > --type_tol A) starts a new type.
Filters: QMOF <= --max_atoms atoms (150, as ADiT / Zatom-1). Split: random 80/10/10, seed 0.
--db mofflow: the BW-DB structures of MOFFlow's released train/val/test files (Zenodo 15187230,
  $EQUICG_RAW/mofflow/<split>_processed.pkl.gz), rebuilt from gt_coords / atom_types / cell_1
  (Cartesian, cell rows) and decomposed with OUR blocks; MOFFlow's split is kept (no reshuffle) and each structure is
  named mofflow_<split>_<index in that file>, so results map back to MOFFlow's test entries.
Output: data/mof/<db>_{train,val,test}_rigid.pt (build_rigid.py format; meta has v_atom = mean volume per atom).
usage: build_mof_rigid.py --db qmof|bwdb [--limit N]   (NCPUS processes)"""
from __future__ import annotations
import os, sys, io, json, time, argparse, zipfile, tarfile, collections, random
import multiprocessing as mp
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from equicg.mof_blocks import decompose, formula
from build_rigid import process as rigid_process

A = None


def kabsch_any(P, Q):
    """rotation (proper or improper) R minimising |P R^T - Q|, both centred"""
    U, S, Vt = np.linalg.svd(P.T @ Q)
    return Vt.T @ U.T


def assign(Pr, X, zr, zx):
    """per-element Hungarian: perm[i] = index in X matched to reference atom i"""
    perm = np.empty(len(zr), int); cost = 0.0
    for e in np.unique(zr):
        ir = np.nonzero(zr == e)[0]; ix = np.nonzero(zx == e)[0]
        C = ((Pr[ir, None, :] - X[None, ix, :]) ** 2).sum(-1)
        r, c = linear_sum_assignment(C)
        perm[ir[r]] = ix[c]; cost += C[r, c].sum()
    return perm, np.sqrt(cost / len(zr))


def register(ref, zr, X, zx, iters=4):
    """atom order of copy X matching the reference (both centred); returns perm, rmsd"""
    wr, Vr = np.linalg.eigh(ref.T @ ref); wx, Vx = np.linalg.eigh(X.T @ X)
    best = (None, 1e9)
    for s in [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]:
        R = Vx @ np.diag(s) @ Vr.T               # ref @ R^T lines the principal axes up with X's
        perm, rms = assign(ref @ R.T, X, zr, zx)
        for _ in range(iters):
            R = kabsch_any(ref, X[perm]); perm, rms = assign(ref @ R.T, X, zr, zx)
        if rms < best[1]:
            best = (perm, rms)
    return best


def shape_key(z, X):
    w = np.linalg.eigvalsh(np.cov((X - X.mean(0)).T)) if len(z) > 1 else np.zeros(3)
    return (formula(z), tuple(np.round(np.sqrt(np.maximum(w, 0)), 1)))


def build_one(item):
    """(name, cif text, energy) -> build_rigid input dict, or (name, reason) when dropped"""
    from ase.io import read
    name, cif, energy = item
    if not isinstance(cif, str):          # (numbers, positions, cell) from the MOFFlow files
        from ase import Atoms
        at = Atoms(numbers=cif[0], positions=cif[1], cell=cif[2], pbc=True)
    else:
        try:
            at = read(io.StringIO(cif), format="cif")
        except Exception as e:
            return name, f"read: {type(e).__name__}"
    if A.max_atoms and len(at) > A.max_atoms:
        return name, "too many atoms"
    try:
        d = decompose(at, split_rods=A.split_rods, max_len=A.max_len or None)
    except Exception as e:
        return name, f"decompose: {type(e).__name__}"
    B = d["blocks"]
    if any(b["infinite"] for b in B):
        return name, "infinite block"
    if any(b.get("too_long") for b in B):
        return name, f"block > {A.max_len} A that cannot be cut"
    if not any(b["kind"] == "node" for b in B) or not any(b["kind"] == "linker" and b["n_cut"] > 0 for b in B):
        return name, "no cluster or no linker"
    if len(B) > A.max_blocks or max(len(b["z"]) for b in B) > A.max_block_atoms:
        return name, "too many blocks / block too large"
    types = []   # [(key, ref xyz centred, ref z)]
    z_all, pos_all, mol_all, tid = [], [], [], []
    for m, b in enumerate(B):
        X = b["xyz"] - b["xyz"].mean(0); z = b["z"]; key = shape_key(z, X)
        for ti, (tk, ref, zr) in enumerate(types):
            if tk == key:
                perm, rms = register(ref, zr, X, z)
                if rms <= A.type_tol:
                    z, X, pos = zr, X[perm], b["xyz"][perm]
                    break
        else:
            o = np.lexsort((np.linalg.norm(X, axis=1), z))   # reference order: element, then distance from centre
            types.append((key, X[o], z[o])); z, pos = z[o], b["xyz"][o]; ti = len(types) - 1
        z_all.append(z); pos_all.append(pos); mol_all.append(np.full(len(z), m)); tid.append(ti)
    c = dict(z=np.concatenate(z_all), pos=np.concatenate(pos_all), mol_id=np.concatenate(mol_all),
             cell=np.array(at.cell), energy=energy, natoms=len(at), refcode=name, xtal_id=name, type_of=np.array(tid))
    try:
        r = rigid_process(c)
    except Exception as e:
        return name, f"rigid fit: {type(e).__name__}"
    r["kinds"] = [b["kind"] if b["n_cut"] > 0 else "free" for b in B]
    return r


MOFFLOW = os.path.join(os.environ.get("EQUICG_RAW", "data/raw"), "mofflow")      # MOFFlow split (Zenodo 15187230): <split>_processed.pkl.gz


def items(a, split=None):
    if a.db == "mofflow":
        import gzip, pickle
        D = pickle.load(gzip.open(f"{MOFFLOW}/{split}_processed.pkl.gz"))
        for k, e in enumerate(D[:a.limit] if a.limit else D):
            yield (f"mofflow_{split}_{k}", (np.asarray(e["atom_types"]).astype(int), np.asarray(e["gt_coords"], float),
                                          np.asarray(e["cell_1"], float).reshape(3, 3)), 0.0)
        return
    if a.db == "qmof":
        z = zipfile.ZipFile(os.path.join(os.environ.get("EQUICG_RAW", "data/raw"), "qmof", "qmof_database.zip"))
        Q = json.loads(z.read("qmof_database/qmof.json"))
        rz = zipfile.ZipFile(io.BytesIO(z.read("qmof_database/relaxed_structures.zip")))
        n = 0
        for q in Q:
            if a.max_atoms and q["info"]["natoms"] > a.max_atoms:
                continue
            e = (q.get("outputs", {}).get("pbe", {}) or {}).get("energy_total")
            yield q["qmof_id"], rz.read(f"relaxed_structures/{q['qmof_id']}.cif").decode(), float(e) if e is not None else 0.0
            n += 1
            if a.limit and n >= a.limit:
                return
    else:
        n = 0
        with tarfile.open(os.path.join(os.environ.get("EQUICG_RAW", "data/raw"), "bwdb", "MOF_database.tar.gz"), "r|gz") as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".cif"):
                    yield m.name.split("/")[-1][:-4], tf.extractfile(m).read().decode(), 0.0
                    n += 1
                    if a.limit and n >= a.limit:
                        return


def init(a):
    global A
    A = a


def build_all(a, it, t0):
    good, why = [], collections.Counter()
    with mp.get_context("fork").Pool(int(os.environ.get("NCPUS", "1")), initializer=init, initargs=(a,)) as pool:
        for k, r in enumerate(pool.imap(build_one, it, chunksize=16)):
            if isinstance(r, tuple):
                why[r[1]] += 1
            else:
                good.append(r)
            if (k + 1) % 20000 == 0:
                print(f"  {k+1} read, {len(good)} kept, {time.time()-t0:.0f}s", flush=True)
    return good, why


def main_mofflow(a, t0):
    """MOFFlow's own train/val/test split: each file built separately, no reshuffle"""
    out = {}
    for sp in ["train", "val", "test"]:
        good, why = build_all(a, items(a, sp), t0)
        n_in = len(good) + sum(why.values())
        print(f"mofflow {sp}: {n_in} structures, {len(good)} kept ({100*len(good)/max(n_in,1):.1f}%) {time.time()-t0:.0f}s")
        for k, v in why.most_common():
            print(f"  dropped {v:7d}  {k}")
        out[sp] = good
    tr = out["train"]
    vol = float(np.mean([abs(np.linalg.det(c["cell"])) / c["natoms"] for c in tr]))
    elements = sorted({int(z) for g in out.values() for c in g for t in c["types"] for z in t["z"]})
    for sp, g in out.items():
        f = f"{a.out}/{a.db}_{sp}_rigid.pt"
        torch.save(dict(crystals=g, meta=dict(src="mofflow", elements=elements, v_atom=vol)), f)
        print(f"saved {f}: {len(g)} structures")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", choices=["qmof", "bwdb", "mofflow"], required=True)
    ap.add_argument("--max_atoms", type=int, default=None, help="default 150 for qmof, none for bwdb")
    ap.add_argument("--max_blocks", type=int, default=20); ap.add_argument("--max_block_atoms", type=int, default=200)
    ap.add_argument("--type_tol", type=float, default=0.3); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split_rods", type=int, default=None, help="cut infinite clusters into repeat units (default: on for mofflow)")
    ap.add_argument("--max_len", type=float, default=None, help="cut clusters/linkers longer than this (A) at non-ring bonds (default: 15 for mofflow, off otherwise)")
    ap.add_argument("--out", default="data/mof")
    a = ap.parse_args()
    if a.split_rods is None:
        a.split_rods = int(a.db == "mofflow")
    if a.max_len is None:
        a.max_len = 15.0 if a.db == "mofflow" else 0.0
    if a.max_atoms is None:
        a.max_atoms = 150 if a.db == "qmof" else 0
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    if a.db == "mofflow":
        return main_mofflow(a, t0)
    good, why = build_all(a, items(a), t0)
    n_in = len(good) + sum(why.values())
    print(f"{a.db}: {n_in} structures read, {len(good)} kept ({100*len(good)/max(n_in,1):.1f}%) in {time.time()-t0:.0f}s")
    for k, v in why.most_common():
        print(f"  dropped {v:7d}  {k}")
    vol = np.array([abs(np.linalg.det(c["cell"])) / c["natoms"] for c in good])
    M = np.array([len(c["frac"]) for c in good]); rm = np.concatenate([c["rmsd"] for c in good])
    kinds = collections.Counter(k for c in good for k in c["kinds"])
    print(f"blocks per cell: mean {M.mean():.1f} max {M.max()} | block kinds {dict(kinds)} | volume/atom mean {vol.mean():.2f} "
          f"A^3 | rigid-type rmsd median {np.median(rm):.3f} p99 {np.percentile(rm, 99):.3f} A")
    random.seed(0); idx = list(range(len(good))); random.shuffle(idx)
    n_val = n_test = len(good) // 10
    splits = dict(val=idx[:n_val], test=idx[n_val:n_val + n_test], train=idx[n_val + n_test:])
    elements = sorted({int(z) for c in good for t in c["types"] for z in t["z"]})
    for sp, ii in splits.items():
        f = f"{a.out}/{a.db}_{sp}_rigid.pt"
        torch.save(dict(crystals=[good[i] for i in ii], meta=dict(src=a.db, elements=elements, v_atom=float(vol.mean()))), f)
        print(f"saved {f}: {len(ii)} structures")


if __name__ == "__main__":
    main()
