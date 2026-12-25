"""Training / validation sets of the torsion model (2026-11-29; equicg/torsion.py).

Input: a *_rigid_hd.pt file (scripts/library_trainset.py --add_disp): every block copy k is the library template X of its
type at (frac, rot, hand) plus c["disp"][k], the deviation of the true block from the template (template frame, same atom
order). Per LINKER copy with rotatable bonds the torsion changes delta that bring the template closest to the true block
are fitted (cg/torsion.fit_block_perm); the copy's pose is re-fitted to the torsion-adjusted shape, and what the torsions
leave is stored as the residual (frame of the torsion-adjusted shape):
    true block = centroid' + hand * (X(delta) + res) @ rot'^T
Stored per crystal: c["tors"] = [delta (nb,) per copy], c["res"] = [(n,3) per copy], c["tfit"] = [rmsd per copy] and the
updated "frac" / "rot". Residuals of blocks whose rms residual exceeds --res_cap are set to zero (left unmodelled).
Clusters and blocks without rotatable bonds keep the rigid pose, delta = [] and res = disp (capped the same way).
  python scripts/torsion_trainset.py --src data/mof_libtraindisp/val_rigid_hd.pt --out data/mof_libtors/val_rigid_ht.pt --workers 16"""
import os, sys, argparse, time
import numpy as np, torch
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from equicg.torsion import torsions_of, fit_block_perm, set_deltas

A = None


def one(c):
    cell = np.asarray(c["cell"], float); frac = np.asarray(c["frac"], float).copy(); rot = np.asarray(c["rot"], float).copy()
    tors, res, tfit = [], [], []
    for k in range(len(c["mtype"])):
        t = c["types"][c["mtype"][k]]; X = np.asarray(t["xyz"], float); z = np.asarray(t["z"]); n = len(X)
        u = np.asarray(c["disp"][k], float) if "disp" in c else np.zeros((n, 3))
        h = float(c["hand"][k])
        if (c["kinds"][k] == "linker" or (A.nodes and c["kinds"][k] == "node")) and n >= 4:
            T = torsions_of(z, X)
        else:
            T = None
        if T is not None and len(T["i"]):
            Y = X + u
            dl, r0, r1, R, perm = fit_block_perm(X, T, Y)
            Yp = Y[perm]; m = Yp.mean(0); Xq = set_deltas(X, T, dl)                  # Xq centred, Xq @ R^T ~ Yp - m
            r = (Yp - m) @ R - Xq                                                    # residual, frame of Xq
            frac[k] = frac[k] + (h * m @ rot[k].T) @ np.linalg.inv(cell)             # centroid of the true block
            rot[k] = rot[k] @ R
            tors.append(dl.astype(np.float32)); tfit.append(np.float32(r1))
        else:
            r = u - u.mean(0); tors.append(np.zeros(0, np.float32)); tfit.append(np.float32(np.sqrt((r ** 2).sum(1).mean())) if n > 1 else np.float32(0))
        if n > 1 and np.sqrt((r ** 2).sum(1).mean()) > A.res_cap:
            r = np.zeros_like(r)
        res.append(r.astype(np.float32))
    out = dict(c, frac=(frac % 1.0).astype(c["frac"].dtype), rot=rot.astype(c["rot"].dtype), tors=tors, res=res, tfit=tfit)
    out.pop("disp", None)
    return out


def main():
    global A
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--res_cap", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--nodes", action="store_true", help="also fit the torsions of the metal clusters (kind 'node')")
    A = ap.parse_args(); t0 = time.time()
    d = torch.load(A.src, weights_only=False); C = d["crystals"][:A.limit] if A.limit else d["crystals"]
    print(f"{A.src}: {len(C)} crystals", flush=True)
    with mp.get_context("fork").Pool(A.workers) as p:
        out = []
        for n, x in enumerate(p.imap(one, C, chunksize=16)):
            out.append(x)
            if n % 20000 == 0:
                print(f"  {n}/{len(C)} {time.time()-t0:.0f}s", flush=True)
    lk = [(x["tfit"][k], len(x["tors"][k])) for x in out for k in range(len(x["mtype"])) if x["kinds"][k] == "linker"]
    tf = np.array([a for a, _ in lk]); nb = np.array([b for _, b in lk])
    zero = np.mean([np.abs(x["res"][k]).max() == 0 for x in out for k in range(len(x["mtype"])) if x["kinds"][k] == "linker" and len(x["res"][k]) > 1])
    print(f"linker copies {len(tf)}: rotatable bonds mean {nb.mean():.2f}; rmsd after the torsion fit median {np.median(tf):.3f} A, "
          f"<0.3 A {100*np.mean(tf<0.3):.1f}%, >0.5 A {100*np.mean(tf>0.5):.1f}%; residual zeroed (cap {A.res_cap} A or none) {100*zero:.1f}%", flush=True)
    os.makedirs(os.path.dirname(A.out), exist_ok=True)
    meta = dict(d.get("meta", {})); meta["torsion"] = dict(src=A.src, res_cap=A.res_cap, nodes=A.nodes)
    nd = [len(x["tors"][k]) for x in out for k in range(len(x["mtype"])) if x["kinds"][k] == "node"]
    print(f"node copies {len(nd)}: with rotatable bonds {100*np.mean(np.array(nd)>0):.1f}%, bonds mean {np.mean(nd):.2f}", flush=True)
    torch.save(dict(crystals=out, meta=meta), A.out + ".tmp"); os.replace(A.out + ".tmp", A.out)
    print(f"saved {A.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
