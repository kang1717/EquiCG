"""Dataset + graph construction + batched collate for the cached OMC25 subset.

Per crystal we build:
  - intra edges: within-molecule atom pairs within r_intra (non-periodic, on unwrapped coords)
  - inter edges: periodic neighbor list among molecule centroids within r_inter (+ pbc vectors)
"""
from __future__ import annotations
import glob
import os
import random as _random
import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list


def load_cache(path):
    return torch.load(path, weights_only=False)


def _intra_edges(pos, mol_id, r_intra):
    """Within-grain edges (same mol_id) with distance < r_intra, (src, dst) in row-major order like the dense
    version. Per-grain search: only the sum_g n_g^2 same-grain pairs are tested (the dense N x N version below
    tested all N^2 pairs, e.g. 1.3e9 for 36k atoms). Distances are computed exactly like
    cdist(compute_mode="donot_use_mm_for_euclid_dist") (difference, then norm), so the edge set is identical."""
    N = pos.shape[0]
    if N == 0:
        e = torch.empty(0, dtype=torch.long, device=pos.device); return e, e
    mol_id = torch.as_tensor(mol_id, device=pos.device); dev = pos.device
    order = torch.argsort(mol_id, stable=True)
    ms = mol_id[order]
    cnt = torch.bincount(ms)
    start = torch.cumsum(cnt, 0) - cnt
    n_i = cnt[ms]                                           # grain size of every (sorted) atom
    a = torch.repeat_interleave(torch.arange(N, device=dev), n_i)       # sorted index of the first atom of each pair
    off = torch.arange(len(a), device=dev) - torch.repeat_interleave(torch.cumsum(n_i, 0) - n_i, n_i)
    b = start[ms[a]] + off                                  # sorted index of the second atom
    src, dst = order[a], order[b]
    keep = src != dst
    src, dst = src[keep], dst[keep]
    d = (pos[src] - pos[dst]).norm(dim=-1)
    keep = d < r_intra
    src, dst = src[keep], dst[keep]
    o = torch.argsort(src * N + dst)
    return src[o], dst[o]


def _intra_edges_dense(pos, mol_id, r_intra):
    """Reference (old) implementation: dense N x N distances. Within-molecule edges (same mol_id), d < r_intra."""
    N = pos.shape[0]
    # exact distances: the default matmul-based cdist has ~1e-3 A round-off in float32, which made
    # self-distances non-zero and so added random self-edges (found 2026-11-07; broke translation
    # and rotation invariance). Self-pairs are excluded explicitly.
    d = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
    mask = (d < r_intra) & (mol_id[:, None] == mol_id[None, :])
    mask.fill_diagonal_(False)
    src, dst = mask.nonzero(as_tuple=True)
    return src, dst


def _inter_edges_ase(centroid, cell, r_inter):
    """Reference implementation (ASE). ~12 ms per crystal: ASE loops over periodic bins in Python,
    and with r_inter=15 A >> cell size there are hundreds of bins. Kept for testing."""
    M = centroid.shape[0]
    at = Atoms(numbers=[1] * M, positions=centroid.numpy(), cell=cell.numpy(), pbc=True)
    i, j, D = neighbor_list("ijD", at, float(r_inter))
    if len(i) == 0:
        return (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long),
                torch.empty(0, 3))
    return (torch.tensor(i, dtype=torch.long), torch.tensor(j, dtype=torch.long),
            torch.tensor(D, dtype=torch.float32))


def _inter_edges(centroid, cell, r_inter):
    """Periodic neighbour list among grain centroids: all (i, j, image) with |c_j + K.cell - c_i| < r_inter, self
    pairs only through non-zero images. Linear-scaling cell list (equicg.neighbors); same pairs as the dense
    reference _inter_edges_dense (checked 2026-12-03), 40-60x faster for ~2000 grains. vec (E,3) i->j, float64
    arithmetic."""
    from .neighbors import cell_list_pairs
    cell = cell.double(); c = centroid.double()
    i, j, K = cell_list_pairs(c, cell, float(r_inter))
    vec = c[j] + K.double() @ cell - c[i]
    return i, j, vec.float()


def _inter_edges_dense(centroid, cell, r_inter):
    """Periodic neighbor list among molecule centroids: all pairs (i, j, image n) with
    |c_j + n.cell - c_i| < r_inter, self-pairs only through non-zero images. Returns src, dst (long)
    and vec (E,3) i->j. Vectorised over all M^2 x images pairs (M is a few to a few tens), which is
    ~50x faster than ASE's neighbor_list for this regime; results are identical (2026-11-08 check)."""
    cell = cell.double()
    frac = torch.linalg.solve(cell.T, centroid.double().T).T  # fractional coordinates (float64)
    frac = frac - frac.floor()  # wrap into the cell; the images below absorb the shift
    # number of images per lattice direction from the plane spacings h_k = V / |a_i x a_j|
    vol = abs(torch.linalg.det(cell))
    cross = torch.stack([torch.cross(cell[1], cell[2], dim=0), torch.cross(cell[2], cell[0], dim=0),
                         torch.cross(cell[0], cell[1], dim=0)])
    h = vol / cross.norm(dim=1)
    nmax = (r_inter / h).floor().long() + 1  # |df + n| < r/h with df in (-1, 1)
    shifts = torch.cartesian_prod(*[torch.arange(-int(n), int(n) + 1, dtype=torch.float64, device=cell.device) for n in nmax])
    if shifts.dim() == 1:  # cartesian_prod squeezes a single dim (never for 3D, kept for safety)
        shifts = shifts[:, None]
    M = centroid.shape[0]
    d_frac = (frac[None, :, :] - frac[:, None, :]).float()  # (M, M, 3): j - i
    # float32 for the big (M, M, S, 3) array (half the memory/time of float64); only pairs within ~1e-5 A of
    # r_inter could change, and their envelope weight is ~0. The kept vectors are recomputed in float64 below.
    D = (d_frac[:, :, None, :] + shifts.float()[None, None, :, :]) @ cell.float()  # (M, M, S, 3) cartesian
    dist = D.norm(dim=-1)
    zero_shift = (shifts == 0).all(dim=1)
    mask = dist < r_inter
    mask &= ~(torch.eye(M, dtype=torch.bool, device=cell.device)[:, :, None] & zero_shift[None, None, :])
    i, j, s = mask.nonzero(as_tuple=True)
    vec = ((frac[j] - frac[i]) + shifts[s]) @ cell
    return i, j, vec.float()


def periodic_edges_kd(pos, L, r, group, nmax_cap=3, k_max=0, return_shift=False):
    """Periodic atom-atom contacts between DIFFERENT groups (molecules) or periodic images, |vec| < r.
    pos (N,3) may lie outside the cell (unwrapped molecules): atoms are wrapped into the cell for the
    KD-tree search over images and the integer offsets are tracked, so no pair needing a large shift
    is missed. Returns src=j, dst=i, vec = pos_i - (pos_j + K L) [, K (E,3) integer shifts]; pairs with
    the same group and K = 0 (intramolecular) are excluded; optionally the k_max nearest per atom."""
    from scipy.spatial import cKDTree
    pos = np.asarray(pos, dtype=np.float64); L = np.asarray(L, dtype=np.float64)
    N = len(pos)
    f = np.linalg.solve(L.T, pos.T).T
    w = np.floor(f)
    pw = pos - w @ L
    V = abs(np.linalg.det(L))
    a, b, c = L
    h = np.array([V / np.linalg.norm(np.cross(b, c)), V / np.linalg.norm(np.cross(c, a)),
                  V / np.linalg.norm(np.cross(a, b))])
    n = np.minimum(np.floor(r / np.maximum(h, 1e-3)).astype(int) + 1, nmax_cap)
    S = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in n], indexing="ij"), -1).reshape(-1, 3)
    img = (pw[None, :, :] + (S @ L)[:, None, :]).reshape(-1, 3)          # index = s*N + j
    sdm = cKDTree(pw).sparse_distance_matrix(cKDTree(img), r, output_type="ndarray")
    I, Jimg, d = sdm["i"], sdm["j"], sdm["v"]
    J = Jimg % N
    K = S[Jimg // N] + w[I] - w[J]                                          # pos_j + K L is the image
    keep = ~((group[I] == group[J]) & np.all(K == 0, axis=1))
    I, J, Jimg, d, K = I[keep], J[keep], Jimg[keep], d[keep], K[keep]
    if k_max and len(I):
        o = np.lexsort((d, I))
        I, J, Jimg, d, K = I[o], J[o], Jimg[o], d[o], K[o]
        first = np.r_[0, np.nonzero(np.diff(I))[0] + 1]
        rank = np.arange(len(I)) - np.repeat(first, np.diff(np.r_[first, len(I)]))
        m = rank < k_max
        I, J, Jimg, K = I[m], J[m], Jimg[m], K[m]
    vec = pw[I] - img[Jimg]
    return (J, I, vec, K) if return_shift else (J, I, vec)


def build_graph(c, ref_per_z, r_intra=5.0, r_inter=8.0, r_contact=0.0):
    pos = c["pos"].float()
    mol_id = c["mol_id"]
    intra_src, intra_dst = _intra_edges(pos, mol_id, r_intra)
    inter_src, inter_dst, inter_vec = _inter_edges(c["centroid"].float(), c["cell"].float(), r_inter)
    e_ref = float(ref_per_z[c["z"]].sum())
    g = dict(
        z=c["z"], pos=pos, atom2mol=mol_id, centroid=c["centroid"].float(),
        intra_src=intra_src, intra_dst=intra_dst,
        inter_src=inter_src, inter_dst=inter_dst, inter_vec=inter_vec,
        n_mol=int(c["n_mol"]), natoms=int(c["natoms"]),
        energy=float(c["energy"]), e_ref=e_ref,
    )
    if "forces" in c:  # (N,3) eV/A labels, only present in force-training data
        g["forces"] = torch.as_tensor(c["forces"], dtype=torch.float32)
    if r_contact > 0:  # atom-atom contacts between molecules; the model recomputes vec from pos (forces)
        # linear-scaling cell list (equicg.neighbors); same pairs and shifts as periodic_edges_kd (checked 2026-12-03)
        from .neighbors import cell_list_pairs
        cell = c["cell"].double()
        I, J, K = cell_list_pairs(pos.double(), cell, float(r_contact))
        keep = ~((mol_id[I] == mol_id[J]) & (K == 0).all(1))     # drop same-grain pairs without a lattice shift
        g["contact_src"] = J[keep]
        g["contact_dst"] = I[keep]
        g["contact_shift"] = (K[keep].double() @ cell).float()
    return g


class CGDataset(torch.utils.data.Dataset):
    """Lazy: graphs are built per-item (in DataLoader workers) so 100k+ crystals don't need a slow
    upfront build and large resident edge tensors. Set `eager=True` to precompute (small sets)."""

    def __init__(self, cache, split=None, r_intra=5.0, r_inter=8.0, eager=False, r_contact=0.0):
        zmax = max(cache["elements"])
        ref = torch.zeros(zmax + 1, dtype=torch.float64)
        for z, e in cache["ref_energy"].items():
            ref[int(z)] = e
        self.ref, self.r_intra, self.r_inter, self.r_contact = ref, r_intra, r_inter, r_contact
        self.crystals = [c for k, c in enumerate(cache["crystals"])
                         if split is None or cache["split"][k] == split]
        self._graphs = ([build_graph(c, ref, r_intra, r_inter, r_contact) for c in self.crystals]
                        if eager else None)

    def __len__(self):
        return len(self.crystals)

    def __getitem__(self, i):
        if self._graphs is not None:
            return self._graphs[i]
        return build_graph(self.crystals[i], self.ref, self.r_intra, self.r_inter, self.r_contact)


def _to_torch_crystal(c):
    """Convert a numpy crystal dict (from preconvert_all) to torch tensors for build_graph."""
    extra = dict(forces=c["forces"]) if "forces" in c else {}
    return dict(
        **extra,
        z=torch.as_tensor(c["z"], dtype=torch.long),
        pos=torch.as_tensor(c["pos"], dtype=torch.float32),
        mol_id=torch.as_tensor(c["mol_id"], dtype=torch.long),
        cell=torch.as_tensor(c["cell"], dtype=torch.float32),
        centroid=torch.as_tensor(c["centroid"], dtype=torch.float32),
        energy=torch.as_tensor(c["energy"], dtype=torch.float64),
        n_mol=int(c["n_mol"]), natoms=int(c["natoms"]),
    )


class ChunkStreamDataset(torch.utils.data.IterableDataset):
    """Stream training graphs from many preconverted chunk .pt files (each a list of numpy crystal
    dicts). Chunk-level shuffling, sharded across DDP ranks x DataLoader workers (no overlap). Re-call
    __iter__ each epoch (set_epoch) reshuffles file + within-chunk order. Graphs built lazily.

    chunks_per_epoch=0 (sampling mode): every epoch reshuffles ALL files and the caller stops after a
    fixed number of steps, so a run only ever sees a random sample of the frames.
    chunks_per_epoch=G (full-pass mode): a pass shuffles all files once, cuts them into groups of G and
    cuts every chunk into `slices` disjoint slices. Each epoch consumes ONE slice of ONE group
    COMPLETELY (iterate the loader to exhaustion), rotating through the groups before moving to the
    next slice, so consecutive epochs draw from different parts of the dataset. After
    epochs_per_pass() epochs every frame has been seen exactly once; the next pass reshuffles."""

    def __init__(self, chunk_dir, ref_per_z, r_intra=5.0, r_inter=15.0, seed=0, chunks_per_epoch=0,
                 slices=1, forces_dir=None, exclude_refcodes=None, r_contact=0.0):
        super().__init__()
        self.r_contact = r_contact
        # molecules (CSD refcodes) held out as a TEST set: their frames are never yielded
        self.exclude = frozenset(exclude_refcodes or ())
        self.files = sorted(glob.glob(os.path.join(chunk_dir, "*.pt")))
        self.ref, self.r_intra, self.r_inter, self.seed, self.epoch = ref_per_z, r_intra, r_inter, seed, 0
        self.chunks_per_epoch, self.slices = chunks_per_epoch, slices
        self.forces_dir = forces_dir  # full-pass mode: attach force labels from extract_forces.py sidecars

    def set_epoch(self, e):
        self.epoch = e

    def _n_groups(self):
        return -(-len(self.files) // self.chunks_per_epoch)

    def epochs_per_pass(self):
        return self._n_groups() * self.slices

    def epoch_plan(self, epoch):
        """Full-pass mode: (pass_no, slice_no, chunk files) consumed in `epoch`. Deterministic in
        (seed, epoch) only, so a resumed job continues the same pass."""
        p, k = divmod(epoch, self.epochs_per_pass())
        j, g = divmod(k, self._n_groups())
        files = list(self.files)
        _random.Random(self.seed * 100003 + p).shuffle(files)
        return p, j, files[g * self.chunks_per_epoch:(g + 1) * self.chunks_per_epoch]

    def full_pass_frames(self, wid, nw, rank, world):
        """Full-pass mode: the crystal dicts one worker of one rank yields this epoch. The worker pools
        this epoch's slice of each of its chunks and mixes frames across them. Slicing and shuffling
        are the same on every rank (seeds have no rank term) and ranks take disjoint strides, padded
        with a few repeats so every rank gets the same count (DDP needs equal batches per rank)."""
        p, j, files = self.epoch_plan(self.epoch)
        frames = []
        for f in files[wid::nw]:
            chunk = torch.load(f, weights_only=False)
            perm = list(range(len(chunk)))
            _random.Random(f"{self.seed}|{p}|{os.path.basename(f)}").shuffle(perm)
            sel = [i for i in perm[j::self.slices] if chunk[i].get("refcode") not in self.exclude]
            if self.forces_dir is None:
                frames += [chunk[i] for i in sel]
            else:
                fz = torch.load(os.path.join(self.forces_dir, os.path.basename(f)), weights_only=False)["forces"]
                off = np.concatenate([[0], np.cumsum([c["natoms"] for c in chunk])])
                assert off[-1] == len(fz), f"force sidecar does not match {f}"
                frames += [dict(chunk[i], forces=fz[off[i]:off[i + 1]].copy()) for i in sel]
            del chunk
        _random.Random((self.seed * 100003 + self.epoch) * 1009 + wid).shuffle(frames)
        n = len(frames)
        frames += [frames[i % n] for i in range((-n) % world)]
        return frames[rank::world]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
        else:
            rank, world = 0, 1
        if self.chunks_per_epoch > 0:
            for c in self.full_pass_frames(wid, nw, rank, world):
                yield build_graph(_to_torch_crystal(c), self.ref, self.r_intra, self.r_inter, self.r_contact)
            return
        rng = _random.Random(self.seed * 100003 + self.epoch)
        files = list(self.files)
        rng.shuffle(files)
        gid, ngroups = rank * nw + wid, world * nw
        for f in files[gid::ngroups]:
            crystals = torch.load(f, weights_only=False)
            order = list(range(len(crystals)))
            rng.shuffle(order)
            for idx in order:
                yield build_graph(_to_torch_crystal(crystals[idx]), self.ref, self.r_intra, self.r_inter, self.r_contact)


def collate(samples):
    """Batch crystals: concatenate atoms and molecules with running offsets."""
    z, pos, atom2mol, centroid = [], [], [], []
    intra_src, intra_dst = [], []
    inter_src, inter_dst, inter_vec = [], [], []
    mol2crystal, e_ref, energy, natoms = [], [], [], []
    csrc, cdst, cshift = [], [], []
    a_off = m_off = 0
    for ci, s in enumerate(samples):
        n, m = s["natoms"], s["n_mol"]
        z.append(s["z"]); pos.append(s["pos"]); centroid.append(s["centroid"])
        atom2mol.append(s["atom2mol"] + m_off)
        intra_src.append(s["intra_src"] + a_off); intra_dst.append(s["intra_dst"] + a_off)
        inter_src.append(s["inter_src"] + m_off); inter_dst.append(s["inter_dst"] + m_off)
        inter_vec.append(s["inter_vec"])
        if "contact_src" in s:
            csrc.append(s["contact_src"] + a_off); cdst.append(s["contact_dst"] + a_off); cshift.append(s["contact_shift"])
        mol2crystal.append(torch.full((m,), ci, dtype=torch.long))
        e_ref.append(s["e_ref"]); energy.append(s["energy"]); natoms.append(n)
        a_off += n; m_off += m
    return dict(
        z=torch.cat(z), pos=torch.cat(pos), centroid=torch.cat(centroid),
        atom2mol=torch.cat(atom2mol),
        intra_src=torch.cat(intra_src), intra_dst=torch.cat(intra_dst),
        inter_src=torch.cat(inter_src), inter_dst=torch.cat(inter_dst),
        inter_vec=torch.cat(inter_vec) if inter_vec else torch.empty(0, 3),
        mol2crystal=torch.cat(mol2crystal),
        e_ref=torch.tensor(e_ref, dtype=torch.float64),
        energy=torch.tensor(energy, dtype=torch.float64),
        natoms=torch.tensor(natoms, dtype=torch.long),
        n_mol=int(m_off), n_crystals=len(samples),
        **({"forces": torch.cat([s["forces"] for s in samples])} if "forces" in samples[0] else {}),
        **({"contact_src": torch.cat(csrc), "contact_dst": torch.cat(cdst), "contact_shift": torch.cat(cshift)}
           if csrc else {}),
    )


def move_to(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out
