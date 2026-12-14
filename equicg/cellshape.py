"""Molecule-conditioned cell-shape prior (2026-11-25), numpy only (runs in the data-loader workers and the sampler).
log_stretch(c, ve): sorted (descending) log principal stretches of cell / mu and the principal axes.
features(c, ve): rotation-invariant descriptors of the crystal's molecules. ShapePrior: MLP prediction + residual width."""
from __future__ import annotations
import numpy as np

HB = (7, 8, 9, 16, 17, 35)


def mu_of(c, ve):
    return max(1.0, float(sum(ve.get(int(z), ve[0]) for k in c["mtype"] for z in np.asarray(c["types"][k]["z"])))) ** (1 / 3)


def log_stretch(c, ve):
    l = np.asarray(c["cell"], np.float64) / mu_of(c, ve)
    w, Q = np.linalg.eigh((l + l.T) / 2)          # cells are stored as symmetric matrices
    o = np.argsort(-w)
    return np.log(np.clip(w[o], 1e-3, None)), Q[:, o]


def features(c, ve):
    mu = mu_of(c, ve); M = len(c["mtype"]); cnt = np.bincount(np.asarray(c["mtype"]), minlength=len(c["types"])) / M
    g = np.zeros(3); gh = np.zeros(3); na = nh = 0.0; comp = np.zeros(len(HB) + 2); rmax = 0.0
    for k, ty in enumerate(c["types"]):
        z = np.asarray(ty["z"]); x = np.asarray(ty["xyz"], np.float64); wk = cnt[k]
        def gyr(p):
            if len(p) < 2: return np.zeros(3)
            p = p - p.mean(0); return np.sqrt(np.clip(np.sort(np.linalg.eigvalsh(p.T @ p / len(p)))[::-1], 0, None))
        g += wk * gyr(x); gh += wk * gyr(x[z > 1]); na += wk * len(z); nh += wk * (z > 1).sum()
        rmax += wk * np.linalg.norm(x - x.mean(0), axis=1).max()
        comp += wk * np.array([(z == e).sum() for e in HB] + [(z == 1).sum(), (z == 6).sum()]) / len(z)
    return np.concatenate([g / mu, gh / mu, [rmax / mu, np.log(M), np.log(na), np.log(max(nh, 1.0)), len(c["types"]) / M, np.log(mu)],
                           comp, np.eye(6)[min(M, 6) - 1], [M == 2, M == 4, M == 8]]).astype(np.float32)


class ShapePrior:
    def __init__(self, path):
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.w, self.mx, self.sx, self.my, self.res, self.ve = d["w"], d["mx"], d["sx"], d["my"], np.asarray(d["res"], np.float64), d["v_elem"]

    def predict(self, c):
        """predicted sorted log-stretches (3,) of crystal c"""
        h = (features(c, self.ve) - self.mx) / self.sx
        for i in range(0, len(self.w) - 2, 2):
            h = h @ self.w[i].T + self.w[i + 1]; h = h / (1 + np.exp(-h))     # SiLU
        return (h @ self.w[-2].T + self.w[-1] + self.my).astype(np.float64)
