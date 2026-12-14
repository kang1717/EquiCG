"""Connection points of the library templates (2026-11-29): for every template atom, the fraction of its training-set copies
in which that atom is bonded (covalent radii x 1.25) to an atom of ANOTHER block (periodic images included). A chemical
property of the template (carboxylate O, pyridyl N, the metals of a cluster, ...), estimated from the training set only,
so it can be used for any test MOF built from the same templates.
  python scripts/binding_sites.py --src data/mof_libtraindisp/train_rigid_hd.pt --out data/mof_libtors/binding_sites.pt --workers 16
-> {template id: float32 array (n_atoms,)}"""
import os, sys, argparse, time
import numpy as np, torch
import multiprocessing as mp
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))


def one(c):
    from ase import Atoms
    from ase.neighborlist import neighbor_list, natural_cutoffs
    cell = np.asarray(c["cell"], float); P, Z, B = [], [], []
    for k in range(len(c["mtype"])):
        t = c["types"][c["mtype"][k]]; X = np.asarray(t["xyz"], float)
        u = np.asarray(c["disp"][k], float) if "disp" in c else 0.0
        P.append(np.asarray(c["frac"][k], float) @ cell + float(c["hand"][k]) * (X + u) @ np.asarray(c["rot"][k], float).T)
        Z.append(np.asarray(t["z"])); B.append(np.full(len(X), k))
    at = Atoms(numbers=np.concatenate(Z), positions=np.concatenate(P), cell=cell, pbc=True); blk = np.concatenate(B)
    i, j = neighbor_list("ij", at, natural_cutoffs(at, mult=1.25))
    hit = np.zeros(len(at), bool); hit[i[blk[i] != blk[j]]] = True
    out, off = [], 0
    for k in range(len(c["mtype"])):
        t = c["types"][c["mtype"][k]]; n = len(t["z"]); out.append((t["template"], hit[off:off + n])); off += n
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    C = torch.load(a.src, weights_only=False)["crystals"]; C = C[:a.limit] if a.limit else C
    S, N = defaultdict(lambda: None), defaultdict(int)
    with mp.get_context("fork").Pool(a.workers) as p:
        for n, res in enumerate(p.imap_unordered(one, C, chunksize=32)):
            for tid, h in res:
                S[tid] = h.astype(np.float64) if S[tid] is None else S[tid] + h; N[tid] += 1
            if n % 20000 == 0:
                print(f"  {n}/{len(C)} {time.time()-t0:.0f}s", flush=True)
    out = {k: (v / N[k]).astype(np.float32) for k, v in S.items()}
    allv = np.concatenate(list(out.values()))
    print(f"{len(out)} templates from {len(C)} crystals; atoms with binding frequency > 0.5: {100*np.mean(allv > 0.5):.1f}%, "
          f"between 0.1 and 0.9 (ambiguous): {100*np.mean((allv > 0.1) & (allv < 0.9)):.1f}%  ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(out, a.out)


if __name__ == "__main__":
    main()
