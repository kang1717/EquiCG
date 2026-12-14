"""Linear-scaling periodic neighbour search (cell list) in torch, runs on the GPU.

cell_list_pairs(pos, cell, rc) returns every pair (i, j, K) with |pos_j + K @ cell - pos_i| < rc, K an integer lattice
shift, except the self pair (i == j, K == 0). Positions may lie anywhere (unwrapped grains): atoms are binned by
their wrapped fractional coordinates and K is expressed for the positions as given. Works for any triclinic cell and
for cutoffs larger than the cell (the stencil then covers several images; every (atom, image) appears once).
"""
import math
import torch


def cell_list_pairs(pos, cell, rc, max_candidates=1 << 24):
    dev = pos.device
    pos = pos.double(); cell = cell.double().to(dev)
    N = pos.shape[0]
    if N == 0:
        e = torch.empty(0, dtype=torch.long, device=dev)
        return e, e, torch.empty(0, 3, dtype=torch.long, device=dev)
    inv = torch.linalg.inv(cell)
    f = pos @ inv
    w = torch.floor(f)
    fw = f - w                                                     # wrapped fractional coords in [0, 1)
    pw = fw @ cell
    vol = torch.linalg.det(cell).abs()
    cross = torch.stack([torch.linalg.cross(cell[1], cell[2]), torch.linalg.cross(cell[2], cell[0]),
                         torch.linalg.cross(cell[0], cell[1])])
    h = (vol / cross.norm(dim=1)).cpu()                            # plane spacings
    nb = torch.clamp(torch.floor(h / rc), min=1).long()            # bins per axis (bin width >= rc when possible)
    k = torch.ceil(rc * nb.double() / h - 1e-12).long()            # stencil half width per axis
    nb_d = nb.to(dev)
    c = torch.minimum((fw * nb_d).floor().long(), nb_d - 1)        # (N,3) bin of every atom
    cid = (c[:, 0] * nb_d[1] + c[:, 1]) * nb_d[2] + c[:, 2]
    order = torch.argsort(cid)
    ncell = int(nb.prod())
    counts = torch.bincount(cid, minlength=ncell)
    starts = torch.cumsum(counts, 0) - counts
    maxc = int(counts.max())
    O = torch.cartesian_prod(*[torch.arange(-int(kk), int(kk) + 1, device=dev) for kk in k]).view(-1, 3)
    S0 = O.shape[0]
    chunk = max(1, max_candidates // (S0 * maxc))
    slots = torch.arange(maxc, device=dev)
    I, J, K = [], [], []
    for a in range(0, N, chunk):
        ii = torch.arange(a, min(N, a + chunk), device=dev)
        nc = c[ii][:, None, :] + O[None]                           # (n,S0,3) neighbour bins, unwrapped
        sh = torch.div(nc, nb_d, rounding_mode="floor")            # image of that bin
        ncw = nc - sh * nb_d
        ncid = (ncw[..., 0] * nb_d[1] + ncw[..., 1]) * nb_d[2] + ncw[..., 2]
        st, cn = starts[ncid], counts[ncid]                        # (n,S0)
        valid = slots[None, None, :] < cn[..., None]               # (n,S0,maxc)
        jj = order[(st[..., None] + slots).clamp(max=N - 1)]
        vec = pw[jj] + (sh.double() @ cell)[:, :, None, :] - pw[ii][:, None, None, :]
        m = valid & ((vec * vec).sum(-1) < rc * rc)
        m &= ~((jj == ii[:, None, None]) & (sh == 0).all(-1)[..., None])
        n_i, s_i, q_i = m.nonzero(as_tuple=True)
        I.append(ii[n_i]); J.append(jj[n_i, s_i, q_i]); K.append(sh[n_i, s_i])
    I, J, K = torch.cat(I), torch.cat(J), torch.cat(K)
    K = K + (w[I] - w[J]).long()                                   # shift for the positions as given
    return I, J, K
