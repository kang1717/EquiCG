"""Remove every hydrogen atom from a rigid-block MOF data file (2026-11-29; H-free training / validation / test sets).
Per block type: the heavy atoms of the template are kept and re-centred (xyz, feat; chirality flags kept as they are);
every copy's centre moves by the same shift (frac += hand * mean @ rot^T @ cell^-1), so  frac @ cell + hand * xyz @ rot^T  still
places the heavy atoms exactly where they were. Per copy: disp (template-frame deviation, *_rigid_hd.pt) loses its H rows.
A block type with no heavy atom (free H2 / H+) is dropped with its copies. Test files: the reference c["true"] loses its H
atoms too. natoms and meta["v_atom"] (mean volume per remaining atom, the lattice-prior scale) are recomputed.
  python scripts/strip_h.py <in.pt> <out.pt> [--nh]
--nh: each kept atom also gets ty['nh'], the number of hydrogens bonded to it in the template (covalent radii x 1.2),
      the implicit-hydrogen input of the hydrogen-free models (train_diff.py --implicit_h)."""
import sys, os
import numpy as np, torch


NH = False


def h_count(z, X):
    from ase.data import covalent_radii
    z = np.asarray(z).astype(int); X = np.asarray(X, float); r = covalent_radii[z]
    D = np.linalg.norm(X[:, None] - X[None], axis=-1); B = (D < 1.2 * (r[:, None] + r[None])) & ~np.eye(len(z), dtype=bool)
    return (B & (z[None, :] == 1)).sum(1)


def strip(c):
    cell = np.asarray(c["cell"], float); inv = np.linalg.inv(cell)
    keep_t, types = {}, []
    for t, ty in enumerate(c["types"]):
        z = np.asarray(ty["z"]); m = z != 1
        if not m.any():
            continue
        X = np.asarray(ty["xyz"], float)[m]; mu = X.mean(0)
        n = dict(ty, z=z[m].astype(np.asarray(ty["z"]).dtype), xyz=(X - mu).astype(np.asarray(ty["xyz"]).dtype))
        if "feat" in ty and ty["feat"] is not None:
            n["feat"] = np.asarray(ty["feat"])[m]
        if NH:
            n["nh"] = h_count(z, ty["xyz"])[m].astype(np.int64)
        keep_t[t] = (len(types), m, mu); types.append(n)
    ks = [k for k, t in enumerate(c["mtype"]) if int(t) in keep_t]
    out = dict(c, types=types)
    frac = np.asarray(c["frac"], float)[ks].copy(); rot = np.asarray(c["rot"])[ks]; hand = np.asarray(c["hand"])[ks]
    mt = np.array([keep_t[int(c["mtype"][k])][0] for k in ks], dtype=np.asarray(c["mtype"]).dtype)
    for i, k in enumerate(ks):
        _, m, mu = keep_t[int(c["mtype"][k])]
        frac[i] = frac[i] + (float(hand[i]) * mu @ np.asarray(rot[i], float).T) @ inv
    out.update(frac=(frac % 1.0).astype(np.asarray(c["frac"]).dtype), rot=rot, hand=hand, mtype=mt)
    for key in ("kinds", "rmsd"):
        if key in c:
            v = c[key]; out[key] = [v[k] for k in ks] if isinstance(v, list) else np.asarray(v)[ks]
    if "disp" in c:
        out["disp"] = [np.asarray(c["disp"][k])[keep_t[int(c["mtype"][k])][1]] for k in ks]
    for key in ("tors", "res", "tfit"):   # torsion files are rebuilt from the H-free *_hd files, never stripped
        out.pop(key, None)
    if "true" in c:
        T = c["true"]; Z = np.asarray(T["Z"]); blk = np.asarray(T["blk"]); remap = {k: i for i, k in enumerate(ks)}
        m = (Z != 1) & np.isin(blk, ks)
        out["true"] = dict(T, Z=Z[m], pos=np.asarray(T["pos"])[m], blk=np.array([remap[int(b)] for b in blk[m]], dtype=blk.dtype))
    out["natoms"] = int(sum(len(types[t]["z"]) for t in mt))
    return out


def main():
    global NH
    src, dst = sys.argv[1:3]; NH = "--nh" in sys.argv[3:]
    d = torch.load(src, weights_only=False); C = [strip(c) for c in d["crystals"]]
    nat0 = sum(int(c.get("natoms", 0)) for c in d["crystals"]); nat1 = sum(c["natoms"] for c in C)
    v = float(np.mean([abs(np.linalg.det(np.asarray(c["cell"], float))) / max(c["natoms"], 1) for c in C]))
    meta = dict(d.get("meta", {}), v_atom=v, no_hydrogen=True, source_with_h=src, implicit_h=NH)
    meta["elements"] = [e for e in meta.get("elements", []) if int(e) != 1]
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    torch.save(dict(crystals=C, meta=meta), dst + ".tmp"); os.replace(dst + ".tmp", dst)
    print(f"{src}: {len(C)} MOFs, atoms {nat0} -> {nat1} ({100 * (1 - nat1 / max(nat0, 1)):.1f}% hydrogen removed); "
          f"v_atom {d.get('meta', {}).get('v_atom')} -> {v:.2f} A^3 -> {dst}", flush=True)


if __name__ == "__main__":
    main()
