"""Connection-point atom feature keyed by LOCAL CHEMISTRY (2026-11-29), replacing the per-template table of
scripts/binding_sites.py, which is empty for every template not seen in training (with RDKit linkers: 23.5% of the
validation atoms got 0).
For every atom of a training block copy: hit = bonded (covalent radii x 1.25, periodic images) to an atom of ANOTHER block
(the true crystal, template + c["disp"]). Atoms are keyed by their environment in the template's own bond graph
(covalent radii x 1.15): r2 = (element, sorted neighbour elements, sorted neighbour r1 keys), r1 = (element, sorted neighbour
elements), r0 = element. Frequencies are counted on the TRAINING set only; every template of every given file then gets
per atom the r2 frequency when that environment was seen >= --min_n times in training, else r1, else r0.
  python scripts/binding_env.py --train data/mof_lib2/train_rigid_hd.pt --apply data/mof_lib2/train_rigid_hd.pt \
      data/mof_lib2/val_rigid_hd.pt data/mof_lib2/amtest_rigid_h.pt --out data/mof_libtors2/binding_env.pt --workers 6
-> {template id: float32 array (n_atoms,)}   (same format as binding_sites.pt, used through --bind)"""
import os, sys, argparse, time
import numpy as np, torch
import multiprocessing as mp
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, HERE)
from binding_sites import one as hits_of            # per copy: (template id, bool array of inter-block bonds)


def env_keys(z, X, mult=1.15):
    """(r0, r1, r2) keys of every atom of one block from its own bond graph"""
    from ase.data import covalent_radii
    z = np.asarray(z).astype(int); X = np.asarray(X, float); n = len(z)
    r = covalent_radii[z]; D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    A = (D < mult * (r[:, None] + r[None])) & ~np.eye(n, dtype=bool)
    nb = [np.nonzero(A[i])[0] for i in range(n)]
    r1 = [f"{z[i]}:" + ",".join(map(str, sorted(z[nb[i]]))) for i in range(n)]
    r2 = [r1[i] + "|" + ";".join(sorted(r1[j] for j in nb[i])) for i in range(n)]
    return [str(v) for v in z], r1, r2


def train_one(c):
    out = []
    for (tid, h), t in zip(hits_of(c), c["mtype"]):
        ty = c["types"][t]; k0, k1, k2 = env_keys(ty["z"], ty["xyz"]); out.append((k0, k1, k2, h))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--apply", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--min_n", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    C = torch.load(a.train, weights_only=False)["crystals"]; C = C[:a.limit] if a.limit else C
    S = [defaultdict(float) for _ in range(3)]; N = [defaultdict(int) for _ in range(3)]
    with mp.get_context("fork").Pool(a.workers) as p:
        for n, res in enumerate(p.imap_unordered(train_one, C, chunksize=32)):
            for keys in res:
                h = keys[3]
                for lvl in range(3):
                    for k, v in zip(keys[lvl], h):
                        S[lvl][k] += float(v); N[lvl][k] += 1
            if n % 50000 == 0:
                print(f"  {n}/{len(C)} {time.time()-t0:.0f}s", flush=True)
    del C
    F = [{k: S[l][k] / N[l][k] for k in N[l]} for l in range(3)]
    print(f"environments from training: r0 {len(F[0])}, r1 {len(F[1])}, r2 {len(F[2])} ({time.time()-t0:.0f}s)", flush=True)
    out, lv = {}, np.zeros(4)
    for path in a.apply:
        cr = torch.load(path, weights_only=False)["crystals"]; new = 0
        for c in cr:
            for ty in c["types"]:
                tid = ty["template"]
                if tid in out:
                    continue
                k0, k1, k2 = env_keys(ty["z"], ty["xyz"]); v = np.zeros(len(k0), np.float32)
                for i in range(len(k0)):
                    if N[2].get(k2[i], 0) >= a.min_n: v[i] = F[2][k2[i]]; lv[0] += 1
                    elif N[1].get(k1[i], 0) >= a.min_n: v[i] = F[1][k1[i]]; lv[1] += 1
                    elif k0[i] in F[0]: v[i] = F[0][k0[i]]; lv[2] += 1
                    else: lv[3] += 1
                out[tid] = v; new += 1
        print(f"{path}: {len(cr)} MOFs, {new} new templates ({time.time()-t0:.0f}s)", flush=True)
        del cr
    allv = np.concatenate(list(out.values()))
    print(f"{len(out)} templates; atoms by level: 2-bond env {100*lv[0]/lv.sum():.1f}%, 1-bond {100*lv[1]/lv.sum():.1f}%, element {100*lv[2]/lv.sum():.1f}%, "
          f"none {100*lv[3]/lv.sum():.2f}%; atoms with value > 0.5: {100*np.mean(allv > 0.5):.1f}%", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(out, a.out)


if __name__ == "__main__":
    main()
