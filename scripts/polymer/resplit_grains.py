"""Split over-large / elongated grains of the OPoly26 data so that every grain that touches another grain (some atom pair
of the two closer than R_TOUCH = 5 A = r_contact, minimum image) has its nearest other-grain CENTROID closer than
R_NN = 14.5 A (< r_inter = 15 A, so it always gets an inter edge). 2026-11-16.

Truly isolated grains (no other-grain atom within 5 A) are left as they are (splitting cannot bring them closer).
Repeated until the condition holds: take the worst offending grain, among it and the grains it touches pick the one with
the largest extent (max atom-centroid distance), and cut it in two along its covalent bond graph: the heavy-atom bridge
(non-ring bond) that best balances the two halves (atom counts incl. H). H atoms stay with their bonded heavy atom.
A grain whose heavy atoms are not one bonded piece is first split into its bonded pieces; a grain with no bridge
(fused rings only) is cut at the median of its principal axis (counted as 'axis_cuts').
Atom order, positions and forces are unchanged (force sidecars stay valid); mol_id, centroid (geometric mean, as the
original data) and n_mol are rewritten.

  python scripts/resplit_grains.py val  SRC_val.pt DST_val.pt
  python scripts/resplit_grains.py train SRC_chunk_dir DST_chunk_dir NPROC
"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import networkx as nx
from ase.data import covalent_radii

R_NN, R_TOUCH, MULT, MAX_SPLITS = 14.5, 5.0, 1.25, 400


def _mic(dfrac):
    return dfrac - np.round(dfrac)


def _centroids(pos, m, G):
    cnt = np.bincount(m, minlength=G)[:, None]
    s = np.zeros((G, 3)); np.add.at(s, m, pos)
    return s / cnt


def _split_two(pos, z):
    """labels (0/1/...) for the atoms of one grain, or None if it cannot be split (< 2 heavy atoms)."""
    heavy = np.where(z > 1)[0]
    if len(heavy) < 2:
        return None, None
    ph = pos[heavy]; rc = covalent_radii[z[heavy]]
    D = np.linalg.norm(ph[:, None] - ph[None], axis=-1)
    i, j = np.where(np.triu(D < MULT * (rc[:, None] + rc[None]), 1))
    g = nx.Graph(); g.add_nodes_from(range(len(heavy))); g.add_edges_from(zip(i.tolist(), j.tolist()))
    # H -> nearest heavy atom of the grain
    hyd = np.where(z == 1)[0]
    host = np.argmin(np.linalg.norm(pos[hyd][:, None] - ph[None], axis=-1), axis=1) if len(hyd) else np.zeros(0, int)
    w = np.ones(len(heavy)); np.add.at(w, host, 1)
    comps = list(nx.connected_components(g))
    lab_h = np.zeros(len(heavy), int); kind = "bridge"
    if len(comps) > 1:
        for k, cmp in enumerate(comps): lab_h[list(cmp)] = k
        kind = "pieces"
    else:
        tot = w.sum(); best = None
        for u, v in nx.bridges(g):
            g.remove_edge(u, v); side = nx.node_connected_component(g, u); g.add_edge(u, v)
            a = w[list(side)].sum()
            if best is None or abs(tot - 2 * a) < best[0]:
                best = (abs(tot - 2 * a), side)
        if best is not None and min(len(best[1]), len(heavy) - len(best[1])) >= 1:
            lab_h[list(best[1])] = 1
        else:   # no bridge: cut along the principal axis
            c = ph - ph.mean(0); ax = np.linalg.svd(c, full_matrices=False)[2][0]; t = c @ ax
            lab_h[t > np.median(t)] = 1; kind = "axis"
    lab = np.zeros(len(z), int); lab[heavy] = lab_h
    if len(hyd): lab[hyd] = lab_h[host]
    return lab, kind


def resplit(z, pos, m, cell):
    """Returns (new mol_id, info) or (None, None) if the frame needs no change."""
    z = np.asarray(z); pos = np.asarray(pos, np.float64); m = np.asarray(m).astype(np.int64).copy()
    L = np.asarray(cell, np.float64); Li = np.linalg.inv(L); f = pos @ Li
    info = dict(splits=0, pieces=0, axis=0, unresolved=0)
    changed = False
    for _ in range(MAX_SPLITS):
        G = int(m.max()) + 1
        if G < 2: break
        x = _centroids(pos, m, G)
        C = np.linalg.norm(_mic((x @ Li)[:, None] - (x @ Li)[None]) @ L, axis=-1); np.fill_diagonal(C, np.inf)
        nn = C.min(1)
        cand = np.where(nn >= R_NN)[0]
        if not len(cand): break
        # which candidates touch another grain? (min atom distance < R_TOUCH, minimum image)
        off, touch_of = [], {}
        for g in cand[np.argsort(-nn[cand])]:
            a = m == g
            Dg = np.linalg.norm(_mic(f[a][:, None] - f[~a][None]) @ L, axis=-1)
            close = np.unique(m[~a][(Dg < R_TOUCH).any(0)])
            if len(close): off.append(g); touch_of[g] = close
        if not off: break
        g = off[0]
        ext = {h: np.linalg.norm(pos[m == h] - x[h], axis=1).max() for h in [g, *touch_of[g]]}
        done = False
        for h in sorted(ext, key=lambda h: -ext[h]):
            idx = np.where(m == h)[0]
            lab, kind = _split_two(pos[idx], z[idx])
            if lab is None or lab.max() == 0: continue
            for k in range(1, lab.max() + 1):
                m[idx[lab == k]] = int(m.max()) + 1
            info["splits"] += 1; info[{"bridge": "splits", "pieces": "pieces", "axis": "axis"}[kind]] += kind != "bridge"
            changed = done = True; break
        if not done:
            info["unresolved"] += 1; break
    if not changed:
        return None, info
    _, m = np.unique(m, return_inverse=True)          # contiguous ids, original grains keep their relative order
    return m, info


def _apply(c):
    m, info = resplit(c["z"], c["pos"], c["mol_id"], c["cell"])
    if m is None:
        return False, info
    pos = np.asarray(c["pos"], np.float64); G = int(m.max()) + 1; x = _centroids(pos, m, G)
    if isinstance(c["mol_id"], np.ndarray):
        c["mol_id"] = m.astype(c["mol_id"].dtype); c["centroid"] = x.astype(c["centroid"].dtype)
    else:
        import torch
        c["mol_id"] = torch.as_tensor(m, dtype=c["mol_id"].dtype); c["centroid"] = torch.as_tensor(x, dtype=c["centroid"].dtype)
    c["n_mol"] = G
    return True, info


def process(frames):
    st = dict(frames=len(frames), changed=0, splits=0, pieces=0, axis=0, unresolved=0, grains_before=0, grains_after=0,
              max_grain_before=0, max_grain_after=0)
    ex = []
    for c in frames:
        n0 = int(c["n_mol"]); s0 = int(np.bincount(np.asarray(c["mol_id"])).max())
        ch, info = _apply(c)
        st["grains_before"] += n0; st["grains_after"] += int(c["n_mol"])
        st["max_grain_before"] = max(st["max_grain_before"], s0)
        st["max_grain_after"] = max(st["max_grain_after"], int(np.bincount(np.asarray(c["mol_id"])).max()))
        st["unresolved"] += info["unresolved"]
        if ch:
            st["changed"] += 1
            for k in ("splits", "pieces", "axis"): st[k] += info[k]
            if len(ex) < 5: ex.append(dict(refcode=c["refcode"], natoms=int(c["natoms"]), grains=[n0, int(c["n_mol"])], **info))
    st["examples"] = ex
    return st


def _chunk(args):
    src, dst = args
    import torch
    frames = torch.load(src, weights_only=False)
    st = process(frames)
    tmp = dst + ".tmp"; torch.save(frames, tmp); os.replace(tmp, dst)
    return os.path.basename(src), st


def merge(sts):
    out = {k: 0 for k in sts[0] if k != "examples"}
    for s in sts:
        for k in out:
            out[k] = max(out[k], s[k]) if k.startswith("max_") else out[k] + s[k]
    out["examples"] = [e for s in sts for e in s["examples"]][:20]
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "val":
        import torch
        d = torch.load(sys.argv[2], weights_only=False)
        st = process(d["crystals"]); torch.save(d, sys.argv[3]); print(json.dumps(st, indent=1))
    else:
        src, dst, npr = sys.argv[2], sys.argv[3], int(sys.argv[4])
        os.makedirs(dst, exist_ok=True)
        files = sorted(glob.glob(f"{src}/*.pt"))
        todo = [(f, os.path.join(dst, os.path.basename(f))) for f in files if not os.path.exists(os.path.join(dst, os.path.basename(f)))]
        sts = []
        with Pool(npr) as pool:
            for name, st in pool.imap_unordered(_chunk, todo):
                sts.append(st); print(name, {k: v for k, v in st.items() if k != "examples"}, flush=True)
        if sts:
            json.dump(merge(sts), open(os.path.join(dst, "..", f"resplit_stats_{len(sts)}.json"), "w"), indent=1)
            print(json.dumps(merge(sts), indent=1))
