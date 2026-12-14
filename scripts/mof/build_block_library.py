"""Library of representative (averaged) cluster / linker geometries of the training set, for rigid-body denoising
with fixed, training-derived block shapes (no knowledge of the target crystal's block geometry).

Training set: MOFFlow's BW-DB train split as decomposed for our models (data/mof_mf2/mofflow_train_rigid_h.pt: metal-oxo
blocks, rod clusters cut into repeat units, blocks > 15 A cut at non-ring bonds).

  names    : BW-DB name (str_m<cluster>_o<linker>_o<linker>_<topology>_sym.<variant>) of every MOFFlow train entry,
             matched by composition + volume/atom + reduced (Niggli) cell lengths against all BW-DB CIFs
             -> <dir>/mofflow_train_bwdb_names.json
  library  : 1. every block type of every training MOF is one instance (its rigid geometry; copies in one MOF counted)
             2. identity = (kind, formula, Weisfeiler-Lehman hash of the bond graph with element labels): the same
                chemistry and connectivity, so split pieces / rod repeat units are grouped by structure, not by name;
                BW-DB identifiers (m#: clusters, o#: linkers) are attached as labels
             3. per identity: atom correspondence + alignment of each member to the template (per-element Hungarian
                assignment + Kabsch, over the principal-axis sign choices; reflections allowed, like the model's
                handedness flag) -> symmetry-equivalent atoms and atom order do not matter; conformer clusters (RMSD
                > --conf_tol after alignment) get separate templates; each template = mean of its aligned members,
                refined iteratively (re-align to the mean, average again; up to --n_avg members per template)
             4. every instance is assigned to the closest conformer template of its identity (sorted interatomic
                distance fingerprint)
             -> <dir>/block_library.pt  (templates + members), block_library_summary.tsv, block_library.extxyz
usage: build_block_library.py names|library [--dir data/mof_mf2] [--limit N]   (NCPUS processes)"""
import os, sys, io, re, json, gzip, pickle, tarfile, argparse, collections, time, random
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, HERE)
BWDB = os.path.join(os.environ.get("EQUICG_RAW", "data/raw"), "bwdb", "MOF_database.tar.gz")      # BW-DB archive (ref. Boyd et al. 2019)
MFTRAIN = os.path.join(os.environ.get("EQUICG_RAW", "data/raw"), "mofflow", "train_processed.pkl.gz")      # MOFFlow split (Zenodo 15187230)
A = None


def _key(counts, lat):
    p = lat.parameters
    return (tuple(sorted(counts.items())), round(lat.volume / sum(counts.values()), 1), tuple(sorted(np.round(p[:3], 1))))


def _cif_key(item):
    from ase.io import read
    from pymatgen.core.lattice import Lattice
    name, txt = item
    try:
        at = read(io.StringIO(txt), format="cif")
        return name, _key(collections.Counter(at.numbers.tolist()), Lattice(np.array(at.cell)).get_niggli_reduced_lattice())
    except Exception:
        return name, None


def _bwdb_items(limit):
    n = 0
    with tarfile.open(BWDB, "r|gz") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".cif"):
                yield m.name.split("/")[-1][:-4], tf.extractfile(m).read().decode()
                n += 1
                if limit and n >= limit:
                    return


def do_names(a):
    import multiprocessing as mp
    from pymatgen.core.lattice import Lattice
    t0 = time.time(); D = pickle.load(gzip.open(MFTRAIN))
    mf = collections.defaultdict(list)
    for k, e in enumerate(D):
        z = np.asarray(e["atom_types"]).astype(int)
        mf[_key(collections.Counter(z.tolist()), Lattice(np.asarray(e["cell_1"], float)))].append(k)
    print(f"MOFFlow train: {len(D)} entries, {len(mf)} distinct keys ({time.time()-t0:.0f}s)", flush=True)
    names = {}; n = bad = 0; hits = collections.defaultdict(list)
    with mp.get_context("fork").Pool(int(os.environ.get("NCPUS", "1"))) as pool:
        for name, kk in pool.imap(_cif_key, _bwdb_items(a.limit), chunksize=32):
            n += 1
            if kk is None:
                bad += 1; continue
            for k in mf.get(kk, []):
                hits[k].append(name)
            if n % 50000 == 0:
                print(f"  {n} BW-DB CIFs read, {len(hits)} MOFFlow train entries matched ({time.time()-t0:.0f}s)", flush=True)
    amb = 0
    for k in range(len(D)):
        h = hits.get(k, [])
        names[str(k)] = h[0] if len(h) == 1 else (sorted(h) if h else None); amb += len(h) > 1
    json.dump(names, open(f"{a.dir}/mofflow_train_bwdb_names.json", "w"))
    print(f"BW-DB CIFs read {n} (unreadable {bad}); MOFFlow train entries with a unique BW-DB name "
          f"{sum(isinstance(v, str) for v in names.values())}, ambiguous {amb}, unmatched {sum(v is None for v in names.values())}")


# ------------------------------------------------------------------ library
def _bonds(z, X, mult=1.15):
    from ase.data import covalent_radii
    r = covalent_radii[z]; D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    i, j = np.nonzero(np.triu(D < (r[:, None] + r[None]) * mult, 1)); return list(zip(i.tolist(), j.tolist()))


def _wl(z, X):
    import networkx as nx
    from ase.data import chemical_symbols
    G = nx.Graph(); G.add_nodes_from((k, dict(e=chemical_symbols[int(v)])) for k, v in enumerate(z)); G.add_edges_from(_bonds(z, X))
    return nx.weisfeiler_lehman_graph_hash(G, node_attr="e", iterations=4)


def _fp(X):
    """rotation / permutation invariant shape fingerprint: sorted interatomic distances"""
    if len(X) < 2:
        return np.zeros(1)
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); return np.sort(d[np.triu_indices(len(X), 1)])


def _align(ref, zr, X, zx):
    """member X (any atom order / orientation / handedness) onto ref: -> (aligned coords in ref atom order, rmsd, det)"""
    from build_mof_rigid import register, kabsch_any
    if len(X) == 1:
        return X - X.mean(0), 0.0, 1.0
    X = X - X.mean(0); perm, _ = register(ref, zr, X, zx)
    R = kabsch_any(ref, X[perm]); Y = X[perm] @ R
    return Y, float(np.sqrt(((Y - ref) ** 2).sum(1).mean())), float(np.sign(np.linalg.det(R)))


def _principal(X):
    X = X - X.mean(0)
    if len(X) < 2:
        return X
    w, V = np.linalg.eigh(X.T @ X); V = V[:, ::-1]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    return X @ V


def _group(job):
    """one identity: conformer templates (aligned means) from a sample of members"""
    key, insts = job; tol, n_avg = A.conf_tol, A.n_avg        # insts: [(xyz, z)]
    rng = random.Random(0); samp = insts if len(insts) <= n_avg else rng.sample(insts, n_avg)
    conf = []                                        # [ref xyz, ref z, [(aligned, rmsd, det)]]
    for X, z in samp:
        best = None
        for c in conf:
            Y, r, s = _align(c[0], c[1], X, z)
            if r <= tol and (best is None or r < best[1]):
                best = (c, r, Y, s)
        if best is None:
            o = np.lexsort((np.linalg.norm(X - X.mean(0), axis=1), z)); ref = _principal(X[o]); conf.append([ref, z[o], [(ref, 0.0, 1.0)]])
        else:
            best[0][2].append((best[2], best[1], best[3]))
    out = []
    for ref, zr, mem in conf:
        M = np.mean([y for y, _, _ in mem], 0)
        for _ in range(3):                           # generalised Procrustes: re-align the members to the mean
            al = [_align(M, zr, y, zr) for y, _, _ in mem]
            M = _principal(np.mean([y for y, _, _ in al], 0))
        al = [_align(M, zr, y, zr) for y, _, _ in mem]
        rms = np.array([r for _, r, _ in al])
        bonds = _bonds(zr, M); dev = 0.0
        if bonds:   # bond-length change of the mean vs the members (averaging artefacts)
            Lm = np.array([np.linalg.norm(M[i] - M[j]) for i, j in bonds])
            dev = float(np.mean([np.abs(np.array([np.linalg.norm(y[i] - y[j]) for i, j in bonds]) - Lm).max() for y, _, _ in al]))
        out.append(dict(z=zr.astype(np.int16), xyz=M.astype(np.float32), n_sample=len(mem), rmsd_mean=float(rms.mean()),
                        rmsd_max=float(rms.max()), reflected_frac=float(np.mean([s < 0 for _, _, s in mem])), bond_dev=dev, fp=_fp(M)))
    if len(out) > 1:   # every instance -> closest conformer template (sorted interatomic distances)
        assign = [int(np.argmin([np.abs(_fp(X - X.mean(0)) - c["fp"]).mean() for c in out])) for X, _ in insts]
    else:
        assign = [0] * len(insts)
    for c in out:
        del c["fp"]
    return key, out, assign


def do_library(a):
    import multiprocessing as mp
    from equicg.mof_blocks import formula
    global A
    A = a; t0 = time.time()
    pool = mp.get_context("fork").Pool(int(os.environ.get("NCPUS", "1")))   # forked while the process is still small
    d = torch.load(f"{a.dir}/mofflow_train_rigid_h.pt", weights_only=False)["crystals"]
    if a.limit:
        d = d[:a.limit]
    nf = f"{a.dir}/mofflow_train_bwdb_names.json"; names = json.load(open(nf)) if os.path.exists(nf) else {}
    inst = collections.defaultdict(list)            # identity -> [(xyz, z, (mof, type, n_blocks, name))]
    nblk = collections.Counter()
    for c in d:
        idx = c["refcode"].split("_")[-1]; nm = names.get(idx)
        if isinstance(nm, list):   # duplicate structures: keep the label when all candidates agree on cluster and linkers
            ids = {tuple(re.match(r"str_(m\d+)_(o\d+)_(o\d+)", x).groups()) if re.match(r"str_(m\d+)_(o\d+)_(o\d+)", x) else None for x in nm}
            nm = nm[0] if len(ids) == 1 and None not in ids else None
        cnt = collections.Counter(c["mtype"])
        for t, ty in enumerate(c["types"]):
            kinds = {c["kinds"][k] for k, mt in enumerate(c["mtype"]) if mt == t}
            kind = "/".join(sorted(kinds)); z = np.asarray(ty["z"]).astype(int); X = np.asarray(ty["xyz"], float)
            key = (kind, formula(z), _wl(z, X)); inst[key].append((X, z, (c["refcode"], t, cnt[t], nm))); nblk[key] += cnt[t]
    print(f"{len(d)} training MOFs: {sum(len(v) for v in inst.values())} block-type instances, {sum(nblk.values())} blocks, "
          f"{len(inst)} identities ({time.time()-t0:.0f}s)", flush=True)
    order = sorted(inst, key=lambda k: -len(inst[k][0][1]) * min(len(inst[k]), A.n_avg))   # big ones first
    res, asg = {}, {}
    for n, (key, out, assign) in enumerate(pool.imap_unordered(_group, ((k, [(X, z) for X, z, _ in inst[k]]) for k in order), chunksize=4)):
        res[key] = out; asg[key] = assign
        if (n + 1) % 10000 == 0:
            print(f"  {n+1}/{len(order)} identities averaged ({time.time()-t0:.0f}s)", flush=True)
    pool.close(); pool.join()
    templates = []
    for key, insts in inst.items():
        kind, form, h = key; confs = res[key]; assign = asg[key]
        lab = collections.Counter()
        for (X, z, (mof, t, nb, nm)) in insts:
            m = re.match(r"str_m(\d+)_o(\d+)_o(\d+)_([a-z]+)_sym\.(\d+)", nm or "")
            if m:
                if "node" in kind:
                    lab[f"m{m.group(1)}"] += 1
                elif "linker" in kind:
                    for o in {m.group(2), m.group(3)}:
                        lab[f"o{o}"] += 1
        for ci, c in enumerate(confs):
            mem = [(mof, t, nb, nm) for (X, z, (mof, t, nb, nm)), s in zip(insts, assign) if s == ci]
            tid = f"{kind.replace('/', '+')}_{form}_{h[:8]}" + (f"_c{ci}" if len(confs) > 1 else "")
            nm_ok = sum(1 for x in mem if x[3])
            top = lab.most_common(2)
            templates.append(dict(id=tid, kind=kind, formula=form, wl_hash=h, conformer=ci, n_conformers=len(confs),
                                  bwdb_label=(top[0][0] if top else None), bwdb_label_share=(top[0][1] / max(1, len(insts)) if top else 0.0),
                                  bwdb_labels=dict(lab.most_common(5)), z=c["z"], xyz=c["xyz"], n_atoms=int(len(c["z"])),
                                  length=float(_fp(c["xyz"]).max()) if len(c["z"]) > 1 else 0.0,
                                  n_mofs=len({x[0] for x in mem}), n_blocks=int(sum(x[2] for x in mem)), n_named_mofs=nm_ok,
                                  n_sample=c["n_sample"], rmsd_mean=c["rmsd_mean"], rmsd_max=c["rmsd_max"],
                                  reflected_frac=c["reflected_frac"], bond_dev=c["bond_dev"],
                                  members=[(x[0], x[1], x[2]) for x in mem]))
    templates.sort(key=lambda t: (t["kind"], -t["n_blocks"]))
    torch.save(dict(templates=templates, meta=dict(source=f"{a.dir}/mofflow_train_rigid_h.pt", n_mofs=len(d), conf_tol=a.conf_tol,
                                                    n_avg=a.n_avg, note=__doc__)), f"{a.dir}/{a.name}.pt")
    with open(f"{a.dir}/{a.name}_summary.tsv", "w") as f:
        f.write("id\tkind\tformula\tn_atoms\tlength_A\tbwdb_label\tlabel_share\tn_mofs\tn_blocks\tn_conformers\trmsd_mean\trmsd_max\treflected_frac\tbond_dev\n")
        for t in templates:
            f.write(f"{t['id']}\t{t['kind']}\t{t['formula']}\t{t['n_atoms']}\t{t['length']:.2f}\t{t['bwdb_label']}\t{t['bwdb_label_share']:.2f}\t"
                    f"{t['n_mofs']}\t{t['n_blocks']}\t{t['n_conformers']}\t{t['rmsd_mean']:.3f}\t{t['rmsd_max']:.3f}\t{t['reflected_frac']:.2f}\t{t['bond_dev']:.3f}\n")
    from ase import Atoms
    from ase.io import write
    write(f"{a.dir}/{a.name}.extxyz", [Atoms(numbers=t["z"], positions=t["xyz"], info=dict(id=t["id"], label=str(t["bwdb_label"]), n_blocks=t["n_blocks"]))
                                            for t in templates], format="extxyz")
    kc = collections.Counter(t["kind"] for t in templates)
    print(f"library: {len(templates)} templates from {len(inst)} identities ({dict(kc)}); "
          f"{sum(t['n_conformers'] > 1 for t in templates)} templates belong to identities with several conformers; "
          f"member RMSD to its template: median {np.median([t['rmsd_mean'] for t in templates]):.3f} A | {time.time()-t0:.0f}s")
    print(f"saved {a.dir}/{a.name}.pt, _summary.tsv, .extxyz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["names", "library"])
    ap.add_argument("--dir", default="data/mof_mf2"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="block_library", help="output file prefix; with --conf_tol 1e9: ONE averaged template per identity"); ap.add_argument("--conf_tol", type=float, default=0.3); ap.add_argument("--n_avg", type=int, default=100)
    a = ap.parse_args()
    {"names": do_names, "library": do_library}[a.stage](a)
