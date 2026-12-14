"""Segment a periodic crystal into molecules (grains).

A molecular crystal is a set of finite, covalently-bonded molecules packed periodically.
We detect bonds with covalent-radius cutoffs (PBC-aware), find connected components in the
periodic bond graph, and unwrap each component into a contiguous fragment by accumulating the
integer cell-offset along the spanning tree. Returns per-atom molecule ids, unwrapped positions,
and per-molecule centroids (wrapped into the cell for the inter-molecular periodic graph).
"""
from __future__ import annotations
import numpy as np
from ase.neighborlist import neighbor_list, natural_cutoffs


class SegmentationError(Exception):
    pass


def segment_molecules(atoms, mult: float = 1.2):
    """Return (mol_id, pos_unwrapped, centroids_wrapped).

    mol_id          : (N,) int    molecule index per atom
    pos_unwrapped   : (N,3) float positions with each molecule made contiguous (no PBC wrap)
    centroids_wrapped: (M,3) float molecule centroids wrapped back into the cell
    Raises SegmentationError if a component is bonded to its own periodic image
    (i.e. not a finite molecule), which should not happen for OMC25 molecular crystals.
    """
    N = len(atoms)
    cut = natural_cutoffs(atoms, mult=mult)
    # bond if d_ij < cut_i + cut_j ; S = integer cell shift so neighbor pos = pos[j] + S @ cell
    i, j, S = neighbor_list("ijS", atoms, cut)
    cell = np.asarray(atoms.get_cell())
    pos = atoms.get_positions()

    # adjacency with shifts
    nbr = [[] for _ in range(N)]
    for a, b, s in zip(i, j, S):
        nbr[a].append((b, s))

    mol_id = np.full(N, -1, dtype=np.int64)
    offset = np.zeros((N, 3), dtype=np.int64)  # integer cell offsets for unwrapping
    comp = 0
    for start in range(N):
        if mol_id[start] != -1:
            continue
        # BFS
        mol_id[start] = comp
        offset[start] = 0
        stack = [start]
        while stack:
            a = stack.pop()
            for b, s in nbr[a]:
                cand = offset[a] + s
                if mol_id[b] == -1:
                    mol_id[b] = comp
                    offset[b] = cand
                    stack.append(b)
                elif mol_id[b] == comp and not np.array_equal(offset[b], cand):
                    # same atom reachable with two different images -> infinite/periodic network
                    raise SegmentationError(
                        f"component {comp} is bonded to its periodic image (not a finite molecule)"
                    )
        comp += 1

    pos_unwrapped = pos + offset @ cell

    M = comp
    centroids = np.zeros((M, 3))
    for m in range(M):
        centroids[m] = pos_unwrapped[mol_id == m].mean(axis=0)
    # wrap centroids into the cell (fractional in [0,1)) for the periodic inter-molecular graph
    if np.abs(cell).sum() > 0:
        frac = centroids @ np.linalg.inv(cell)
        frac -= np.floor(frac)
        centroids_wrapped = frac @ cell
    else:
        centroids_wrapped = centroids

    return mol_id, pos_unwrapped, centroids_wrapped


def segment_checked(atoms, z_value=None, mults=(1.2, 1.15, 1.25, 1.1, 1.3)):
    """Segment, trying several covalent-cutoff multipliers until the molecule count matches
    `z_value` (if given). Returns (mol_id, pos_unwrapped, centroids, n_mol, matched, mult_used).
    `matched` is True when n_mol == z_value (or z_value is None). Falls back to the first
    successful (finite-molecule) segmentation if none matches."""
    fallback = None
    for mult in mults:
        try:
            mol_id, pos_u, cen = segment_molecules(atoms, mult=mult)
        except SegmentationError:
            continue
        n_mol = int(mol_id.max() + 1)
        if z_value is None or n_mol == int(z_value):
            return mol_id, pos_u, cen, n_mol, True, mult
        if fallback is None:
            fallback = (mol_id, pos_u, cen, n_mol, False, mult)
    if fallback is not None:
        return fallback
    raise SegmentationError("no finite-molecule segmentation found at any cutoff multiplier")
