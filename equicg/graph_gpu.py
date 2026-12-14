"""Build training batches' graphs on the GPU (scripts/train.py --gpu_graph).

The DataLoader only gathers raw frames (RawDataset + collate_raw: positions, grain ids, cells, labels); the graph is
then built on the GPU for the whole batch by GPUGraphBuilder and has exactly the edges of equicg.data.build_graph +
collate (the CPU path):
  intra   : same-grain pairs with d < r_intra, one vectorised search for the whole batch (per grain),
  contact : atom pairs in different grains (or periodic images) with d < r_contact,
  inter   : grain-centroid pairs with d < r_inter (cached centroids, as on the CPU path).
Contact and inter pairs of small frames (<= small_n atoms) are found for all small frames of the batch at once by an
all-pairs search over the needed periodic images; larger frames use the GPU cell list (equicg.neighbors), one frame at
a time. Distances are evaluated with the same float64 / float32 arithmetic as the CPU path, so the edge sets match.
"""
import torch

from .data import _intra_edges
from .neighbors import cell_list_pairs


class RawDataset(torch.utils.data.Dataset):
    """Frames without graphs (graph built later on the GPU)."""

    def __init__(self, cache, split=None):
        zmax = max(cache["elements"])
        ref = torch.zeros(zmax + 1, dtype=torch.float64)
        for z, e in cache["ref_energy"].items():
            ref[int(z)] = e
        self.ref = ref
        self.crystals = [c for k, c in enumerate(cache["crystals"]) if split is None or cache["split"][k] == split]

    def __len__(self):
        return len(self.crystals)

    def __getitem__(self, i):
        c = self.crystals[i]
        out = dict(z=c["z"], pos=c["pos"].float(), mol_id=c["mol_id"], cell=c["cell"].float(),
                   centroid=c["centroid"].float(), energy=float(c["energy"]), e_ref=float(self.ref[c["z"]].sum()),
                   n_mol=int(c["n_mol"]), natoms=int(c["natoms"]))
        if "forces" in c:
            out["forces"] = torch.as_tensor(c["forces"], dtype=torch.float32)
        return out


def collate_raw(samples):
    m_off, mol = 0, []
    for s in samples:
        mol.append(s["mol_id"] + m_off); m_off += s["n_mol"]
    out = dict(z=torch.cat([s["z"] for s in samples]), pos=torch.cat([s["pos"] for s in samples]),
               atom2mol=torch.cat(mol), centroid=torch.cat([s["centroid"] for s in samples]),
               cells=torch.stack([s["cell"] for s in samples]),
               natoms=torch.tensor([s["natoms"] for s in samples], dtype=torch.long),
               nmols=torch.tensor([s["n_mol"] for s in samples], dtype=torch.long),
               energy=torch.tensor([s["energy"] for s in samples], dtype=torch.float64),
               e_ref=torch.tensor([s["e_ref"] for s in samples], dtype=torch.float64),
               n_mol=int(m_off), n_crystals=len(samples), raw=True)
    if "forces" in samples[0]:
        out["forces"] = torch.cat([s["forces"] for s in samples])
    return out


def _batched_small_pairs(pos, grp, cells, rc):
    """All pairs (i, j, K) with |pos_j + K cell_g - pos_i| < rc for points in the same group g (frames), every
    needed periodic image, self pair (i == j, K == 0) excluded. Same arithmetic as cell_list_pairs."""
    dev = pos.device
    N = pos.shape[0]
    e = torch.empty(0, dtype=torch.long, device=dev)
    if N == 0:
        return e, e, torch.empty(0, 3, dtype=torch.long, device=dev)
    cells = cells.double()
    inv = torch.linalg.inv(cells)
    f = torch.einsum("ni,nij->nj", pos.double(), inv[grp])
    w = torch.floor(f); fw = f - w
    pw = torch.einsum("ni,nij->nj", fw, cells[grp])
    vol = torch.linalg.det(cells).abs()
    cr = torch.stack([torch.linalg.cross(cells[:, 1], cells[:, 2]), torch.linalg.cross(cells[:, 2], cells[:, 0]),
                      torch.linalg.cross(cells[:, 0], cells[:, 1])], 1)              # (G,3,3)
    h = vol[:, None] / cr.norm(dim=-1)                                               # (G,3) plane spacings
    k = (torch.floor(rc / h) + 1).long().amax(0).cpu()                               # |df + S| < rc/h, df in (-1,1)
    S = torch.cartesian_prod(*[torch.arange(-int(kk), int(kk) + 1, device=dev) for kk in k]).view(-1, 3)
    # all ordered pairs inside each group
    order = torch.argsort(grp, stable=True); gs = grp[order]
    cnt = torch.bincount(gs); start = torch.cumsum(cnt, 0) - cnt
    n_i = cnt[gs]
    a = torch.repeat_interleave(torch.arange(N, device=dev), n_i)
    off = torch.arange(len(a), device=dev) - torch.repeat_interleave(torch.cumsum(n_i, 0) - n_i, n_i)
    I, J = order[a], order[start[gs[a]] + off]
    g = grp[I]
    shift = S.double()[None, :, :] @ cells[g]                                         # (P,S0,3)
    vec = pw[J][:, None, :] + shift - pw[I][:, None, :]
    m = (vec * vec).sum(-1) < rc * rc
    m &= ~((I == J)[:, None] & (S == 0).all(-1)[None, :])
    p, s = m.nonzero(as_tuple=True)
    I, J, K = I[p], J[p], S[s]
    return I, J, K + (w[I] - w[J]).long()


class GPUGraphBuilder:
    def __init__(self, r_intra, r_inter, r_contact, small_n=256):
        self.r_intra, self.r_inter, self.r_contact, self.small_n = r_intra, r_inter, r_contact, small_n

    def _pairs(self, pos, grp, cells, small, rc):
        """pairs for all frames: batched all-pairs for small frames, GPU cell list for each large frame."""
        Is, Js, Ks = [], [], []
        sel = small[grp]
        if sel.any():
            idx = sel.nonzero().flatten()
            g_small = grp[idx]
            uniq, g_loc = torch.unique(g_small, return_inverse=True)
            i, j, K = _batched_small_pairs(pos[idx], g_loc, cells[uniq], rc)
            Is.append(idx[i]); Js.append(idx[j]); Ks.append(K)
        for g in (~small).nonzero().flatten().tolist():
            idx = (grp == g).nonzero().flatten()
            if len(idx) == 0:
                continue
            i, j, K = cell_list_pairs(pos[idx].double(), cells[g].double(), rc)
            Is.append(idx[i]); Js.append(idx[j]); Ks.append(K)
        dev = pos.device
        if not Is:
            e = torch.empty(0, dtype=torch.long, device=dev)
            return e, e, torch.empty(0, 3, dtype=torch.long, device=dev)
        return torch.cat(Is), torch.cat(Js), torch.cat(Ks)

    def __call__(self, raw, dev):
        b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in raw.items()}
        B = b["n_crystals"]
        a2c = torch.repeat_interleave(torch.arange(B, device=dev), b["natoms"])
        m2c = torch.repeat_interleave(torch.arange(B, device=dev), b["nmols"])
        cells = b["cells"]
        small = b["natoms"] <= self.small_n
        pos, mol = b["pos"], b["atom2mol"]
        isrc, idst = _intra_edges(pos, mol, self.r_intra)       # rows = src (as dense/CPU path)
        out = dict(z=b["z"], pos=pos, centroid=b["centroid"], atom2mol=mol, intra_src=isrc, intra_dst=idst,
                   mol2crystal=m2c, e_ref=b["e_ref"], energy=b["energy"], natoms=b["natoms"],
                   n_mol=b["n_mol"], n_crystals=B)
        if "forces" in b:
            out["forces"] = b["forces"]
        # inter: centroid pairs (i -> j), vec = c_j + K cell - c_i (float64, then float32 as on the CPU path)
        cen = b["centroid"].double()
        i, j, K = self._pairs(cen, m2c, cells, small, float(self.r_inter))
        cl = cells.double()[m2c[i]]
        out["inter_src"], out["inter_dst"] = i, j
        out["inter_vec"] = (cen[j] + (K.double()[:, None, :] @ cl)[:, 0] - cen[i]).float()
        if self.r_contact > 0:
            I, J, K = self._pairs(pos.double(), a2c, cells, small, float(self.r_contact))
            keep = ~((mol[I] == mol[J]) & (K == 0).all(1))
            I, J, K = I[keep], J[keep], K[keep]
            out["contact_src"], out["contact_dst"] = J, I
            out["contact_shift"] = (K.double()[:, None, :] @ cells.double()[a2c[I]])[:, 0].float()
        return out
