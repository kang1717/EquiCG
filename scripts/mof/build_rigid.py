"""Rigid-molecule dataset for the crystal diffusion model (equicg/diffusion.py).

For every crystal (the lowest-energy frame of its relaxation = data/cache/{train,val}_final.pt):
  1. molecules are grouped into types by their element sequence (same atom order <=> same type);
  2. per type, every copy is aligned (Kabsch, by atom index) to a common reference, allowing a
     mirror image (handedness h=-1: inversion-related copies in centrosymmetric crystals are
     enantiomers that no proper rotation can produce); the aligned copies are averaged and the
     alignment is iterated; the mean geometry is put in its principal-axes frame;
  3. each molecule becomes (centroid, proper rotation R_i, handedness h_i): atoms = c_i + h_i R_i Xbar;
  4. the cell is Minkowski-reduced, made right-handed, and the whole crystal rotated so the lattice
     matrix (rows = lattice vectors) is SYMMETRIC (polar gauge, as MatterGen).

Output (torch.save): dict(crystals=[...], meta) with per crystal
  cell (3,3) symmetric, frac (M,3) in [0,1), rot (M,3,3), hand (M,), mtype (M,) index into
  types=[dict(z (n,), xyz (n,3) mean geometry)], energy, natoms, refcode, xtal_id,
  rmsd (M,) per-molecule deviation of the real molecule from the rigid mean (A).
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
from multiprocessing import Pool


def kabsch(P, Q):
    """Proper rotation R minimising |P R^T - Q| (rows = points, both centred). Returns R, rmsd."""
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    rmsd = np.sqrt(((P @ R.T - Q) ** 2).sum(1).mean())
    return R, rmsd


def fit_type(X, tol=0.02, iters=3):
    """X: (k, n, 3) centred copies of one molecule type. Returns Xbar (n,3), R (k,3,3), h (k,), rmsd (k,)
    with X[i] ~= h_i * Xbar @ R_i^T."""
    ref = X[0].copy()
    for _ in range(iters):
        Rs, hs, rm, aligned = [], [], [], []
        for Xi in X:
            Rp, ep = kabsch(ref, Xi)
            Rm, em = kabsch(-ref, Xi)
            if em < ep - tol:  # mirror image clearly better
                Rs.append(Rm); hs.append(-1.0); rm.append(em); aligned.append(-(Xi @ Rm))
            else:
                Rs.append(Rp); hs.append(1.0); rm.append(ep); aligned.append(Xi @ Rp)
        ref = np.mean(aligned, axis=0)
        ref -= ref.mean(0)
    # principal-axes frame (right-handed) for the mean geometry
    w, V = np.linalg.eigh(ref.T @ ref)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    Xbar = ref @ V  # Xbar = ref V  =>  ref = Xbar V^T
    R = np.stack([Ri @ V for Ri in Rs])  # X_i ~= h ref Ri^T = h Xbar V^T Ri^T = h Xbar (Ri V)^T
    h = np.array(hs)
    rmsd = np.array([np.sqrt(((hh * Xbar @ Ri.T - Xi) ** 2).sum(1).mean()) for hh, Ri, Xi in zip(h, R, X)])
    return Xbar, R, h, rmsd


def process(c):
    from ase.geometry import minkowski_reduce
    z = np.asarray(c["z"]); pos = np.asarray(c["pos"], dtype=np.float64)
    mol = np.asarray(c["mol_id"]); cell = np.asarray(c["cell"], dtype=np.float64)
    M = int(mol.max()) + 1
    idx = [np.where(mol == k)[0] for k in range(M)]
    cen = np.stack([pos[ix].mean(0) for ix in idx])
    seqs = [tuple(z[ix].tolist()) for ix in idx]
    if "type_of" in c:   # caller-defined molecule types (MOF blocks: same formula can be different blocks)
        seqs = [(int(c["type_of"][k]),) + s for k, s in enumerate(seqs)]
    tkeys = sorted(set(seqs), key=seqs.index)
    types, mtype = [], np.zeros(M, dtype=np.int64)
    R = np.zeros((M, 3, 3)); h = np.zeros(M); rmsd = np.zeros(M)
    for t, key in enumerate(tkeys):
        mem = [k for k in range(M) if seqs[k] == key]
        X = np.stack([pos[idx[k]] - cen[k] for k in mem])
        Xbar, Rt, ht, rt = fit_type(X)
        zk = key[1:] if "type_of" in c else key
        types.append(dict(z=np.array(zk, dtype=np.int64), xyz=Xbar.astype(np.float32)))
        for j, k in enumerate(mem):
            mtype[k] = t; R[k] = Rt[j]; h[k] = ht[j]; rmsd[k] = rt[j]
    # lattice: reduce, right-handed, rotate to the symmetric (polar) gauge
    rc, _ = minkowski_reduce(cell)
    rc = np.asarray(rc)
    if np.linalg.det(rc) < 0:
        rc = -rc
    W, S, Vt = np.linalg.svd(rc)            # rc = W S Vt
    Q = Vt.T @ W.T                           # rotation (row convention x' = x Q): rc Q = W S W^T
    if np.linalg.det(Q) < 0:                 # cannot happen for det(rc) > 0, kept as a guard
        raise ValueError("improper polar factor")
    Lsym = rc @ Q
    Lsym = 0.5 * (Lsym + Lsym.T)
    cen_r = cen @ Q
    Rr = np.einsum("ab,mbc->mac", Q.T, R)    # atoms x Q = h Xbar R^T Q = h Xbar (Q^T R)^T
    frac = np.linalg.solve(Lsym.T, cen_r.T).T
    frac = frac - np.floor(frac)
    return dict(cell=Lsym.astype(np.float32), frac=frac.astype(np.float32), rot=Rr.astype(np.float32),
                hand=h.astype(np.int8), mtype=mtype, types=types, energy=float(c["energy"]),
                natoms=int(c["natoms"]), refcode=c["refcode"], xtal_id=c["xtal_id"],
                rmsd=rmsd.astype(np.float32))


def to_np(c):
    return {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in c.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/cache/train_final.pt")
    ap.add_argument("--out", default="data/rigid/train_rigid.pt")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    d = torch.load(a.src, weights_only=False)
    cs = [to_np(c) for c in d["crystals"]]
    if a.limit:
        cs = cs[:a.limit]
    print(f"loaded {len(cs)} crystals from {a.src} in {time.time()-t0:.0f}s", flush=True)
    with Pool(a.workers) as p:
        out = p.map(process, cs, chunksize=64)
    rm = np.concatenate([o["rmsd"] for o in out]); hand = np.concatenate([o["hand"] for o in out])
    ntype = np.array([len(o["types"]) for o in out]); M = np.array([len(o["frac"]) for o in out])
    vol = np.array([abs(np.linalg.det(o["cell"])) for o in out]); na = np.array([o["natoms"] for o in out])
    print(f"{len(out)} crystals, {M.sum()} molecules | Z 1-{M.max()} mean {M.mean():.2f} | types/crystal "
          f"{np.bincount(ntype).tolist()}")
    print(f"rigid-mean RMSD per molecule (A): median {np.median(rm):.4f} p95 {np.percentile(rm,95):.4f} "
          f"p99 {np.percentile(rm,99):.4f} max {rm.max():.3f} | mirror copies {(hand<0).mean()*100:.1f}%")
    print(f"volume/atom: mean {np.mean(vol/na):.2f} A^3 std {np.std(vol/na):.2f}")
    torch.save(dict(crystals=out, meta=dict(src=a.src, elements=d["elements"])), a.out)
    print(f"saved {a.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
