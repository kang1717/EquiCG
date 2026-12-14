"""Atom-order registration of two copies of a building block (from scripts/build_mof_rigid.py)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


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
