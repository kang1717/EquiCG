"""Mark molecule types as chiral / achiral and remove the redundant handedness of achiral types.

A type is ACHIRAL if its mirror image is a proper rotation of itself up to an element-preserving atom
permutation (checked in the principal-axes frame: the 4 reflections diag(+-1,+-1,+-1) with det -1 as
starting guesses, then Kabsch + Hungarian refinement; RMSD < --tol). For achiral types, every mirror
copy (hand = -1) is rewritten as a proper rotation (hand = +1, rot' = rot (-E) Rk), which is the same
physical molecule (atoms permuted), so handedness only takes part in the diffusion for chiral types.

Adds type["chiral"] (bool), type["mirror_rmsd"], type["mirror_rot"]; writes a NEW file (never overwrites the input)."""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment


def kabsch(P, Q):
    H = P.T @ Q
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def match_perm(A, B, z):
    """Element-preserving permutation pi minimising |A - B[pi]|."""
    pi = np.arange(len(z))
    for e in np.unique(z):
        ix = np.nonzero(z == e)[0]
        if len(ix) > 1:
            C = ((A[ix, None, :] - B[None, ix, :]) ** 2).sum(-1)
            r, c = linear_sum_assignment(C)
            pi[ix[r]] = ix[c]
    return pi


def mirror_match(X, z, iters=4):
    """Returns (rmsd, E, Rk, pi) with X @ E ~= X[pi] @ Rk^T, E a reflection, Rk proper."""
    best = (np.inf, None, None, None)
    for E in (np.diag([-1., 1, 1]), np.diag([1., -1, 1]), np.diag([1., 1, -1]), np.diag([-1., -1, -1])):
        Y = X @ E
        Rk = np.eye(3)
        for _ in range(iters):
            pi = match_perm(Y, X @ Rk.T, z)
            Rk = kabsch(X[pi], Y)                     # X[pi] Rk^T ~= Y
        rm = np.sqrt(((X[pi] @ Rk.T - Y) ** 2).sum(1).mean())
        if rm < best[0]:
            best = (rm, E, Rk, pi)
    return best


def process(args):
    c, tol = args
    for ty in c["types"]:
        X = ty["xyz"].astype(np.float64); z = ty["z"]
        rm, E, Rk, _ = mirror_match(X, z)
        # <= 3 atoms are always superimposable on their mirror image
        ty["chiral"], ty["mirror_rmsd"] = bool(len(z) >= 4 and rm > tol), float(rm)
        ty["_E"], ty["_Rk"] = E, Rk
        # proper rotation M with -Xbar ~= Xbar[pi] M^T (achiral types): mirror copy rot -> rot @ M
        ty["mirror_rot"] = ((-E) @ Rk).astype(np.float32)
    rot = c["rot"].astype(np.float64).copy(); hand = c["hand"].copy()
    for k in range(len(hand)):
        ty = c["types"][c["mtype"][k]]
        if not ty["chiral"] and hand[k] < 0:
            rot[k] = rot[k] @ (-ty["_E"]) @ ty["_Rk"]
            hand[k] = 1
    for ty in c["types"]:
        del ty["_E"], ty["_Rk"]
    c["rot"], c["hand"] = rot.astype(np.float32), hand
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/rigid/val_rigid.pt")
    ap.add_argument("--out", default="data/rigid/val_rigid_h.pt")
    ap.add_argument("--tol", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args()
    assert a.out != a.src
    t0 = time.time()
    d = torch.load(a.src, weights_only=False)
    with Pool(a.workers) as p:
        d["crystals"] = p.map(process, [(c, a.tol) for c in d["crystals"]], chunksize=64)
    ch = np.array([ty["chiral"] for c in d["crystals"] for ty in c["types"]])
    mm = np.array([ty["mirror_rmsd"] for c in d["crystals"] for ty in c["types"]])
    hand = np.concatenate([c["hand"] for c in d["crystals"]])
    chm = np.concatenate([[c["types"][t]["chiral"] for t in c["mtype"]] for c in d["crystals"]])
    print(f"types: {ch.mean()*100:.1f}% chiral (mirror RMSD > {a.tol} A); mirror RMSD quantiles "
          f"5/25/50/75% {np.percentile(mm,[5,25,50,75]).round(3).tolist()}")
    print(f"molecules: {chm.mean()*100:.1f}% of chiral type; mirror copies among chiral {np.mean(hand[chm]<0)*100:.1f}%"
          f" | achiral mirror copies left {np.sum(hand[~chm]<0)}")
    d["meta"]["chirality_tol"] = a.tol
    torch.save(d, a.out)
    print(f"saved {a.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
