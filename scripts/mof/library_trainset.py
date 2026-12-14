"""TRAINING / validation set with LIBRARY block geometries (the protocol of the AtomMOF paper for its retrained MOFFlow /
MOF-BFN baselines: "During training, we use matched coordinates obtained by aligning nodes and RDKit linkers to the
ground truth; at inference time, we use node templates ...").

Every cluster / linker type of a crystal is replaced by the library template of its identity, chosen exactly as in the
library TEST sets (scripts/apply_library.py: most common conformer template of (kind, formula, bond-graph hash); else the
most common template with the same kind and formula; free guests without a template keep their own geometry; a MOF with
a cluster / linker that has no template is left out). Then the POSE of every block copy is refitted: the template is
aligned (atom assignment + Kabsch, mirror image allowed) onto the copy's atoms in the crystal, giving the new centre
(frac), rotation (rot) and handedness (hand), so   frac @ cell + hand * template @ rot^T   is the best rigid fit of the
template to the true block. The cell is unchanged. c["rmsd"] = fit RMSD of each block (A).
SevenNet-Nano atom features are computed once per template; chirality flags afterwards with scripts/add_chirality.py.
usage: library_trainset.py --src data/mof_mf2/mofflow_train_rigid.pt --out data/mof_libtrain/train_rigid.pt [--workers N] [--limit N]"""
import os, sys, time, argparse, collections
import multiprocessing as mp
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, HERE)
G = {}


def one(i):
    from build_block_library import _wl
    from build_mof_rigid import register, kabsch_any
    from equicg.mof_blocks import formula
    from mof_eval import to_atoms
    c = G["cr"][i]; by_id, by_form = G["by_id"], G["by_form"]
    try:
        at, blk = to_atoms(c, c["cell"], c["frac"], c["rot"], c["hand"])
        types, lev = [], []
        for t, ty in enumerate(c["types"]):
            kind = "/".join(sorted({c["kinds"][k] for k, mt in enumerate(c["mtype"]) if mt == t}))
            z = np.asarray(ty["z"]).astype(int); X = np.asarray(ty["xyz"], float)
            key = (kind, formula(z), _wl(z, X))
            if G.get("rdk") is not None and kind == "linker":       # AtomMOF protocol: RDKit conformer of the linker's own bond graph
                T = G["rdk"].get(key)
                if T is None: return i, None, "linker without an RDKit conformer", None
                lev.append("RDKit linker"); types.append(dict(z=np.asarray(T["z"]).astype(np.int64), xyz=(T["xyz"] - T["xyz"].mean(0)).astype(np.float32), template=T["id"])); continue
            T = by_id.get(key)
            if T is not None: lev.append("identity")
            elif G.get("strict") and kind != "free": return i, None, f"{kind} not in the library (strict)", None
            else:
                T = by_form.get((kind, formula(z)))
                if T is None and kind == "free": T = dict(xyz=X, z=z, id=f"own_{formula(z)}"); lev.append("free guest, own geometry")
                elif T is None: return i, None, f"no {kind} template with formula {formula(z)}", None
                else: lev.append("same formula, other bond graph")
            Xt = np.asarray(T["xyz"], float); Xt = Xt - Xt.mean(0)
            types.append(dict(z=np.asarray(T["z"]).astype(np.int64), xyz=Xt.astype(np.float32), template=T["id"]))
        cell = np.asarray(c["cell"], float); inv = np.linalg.inv(cell); nb = len(c["frac"])
        frac = np.zeros((nb, 3)); rot = np.zeros((nb, 3, 3)); hand = np.ones(nb, dtype=c["hand"].dtype); rms = np.zeros(nb)
        from equicg.atomdisp import graph_perm
        gok = True
        for k, t in enumerate(c["mtype"]):
            Xk = at.positions[blk == k]; zk = at.numbers[blk == k]; cen = Xk.mean(0); frac[k] = cen @ inv
            Xt = types[t]["xyz"].astype(float); zt = types[t]["z"]
            if len(zk) == 1: rot[k] = np.eye(3); continue
            perm, okk = graph_perm(zt, Xt, zk, Xk - cen)                # bond-graph consistent atom order
            gok = gok and okk
            R = kabsch_any(Xt, (Xk - cen)[perm])                       # Xt @ R^T ~ Xk[perm]
            s = 1.0 if np.linalg.det(R) > 0 else -1.0
            rot[k] = s * R; hand[k] = int(s)
            rms[k] = np.sqrt((((s * Xt) @ rot[k].T - (Xk - cen)[perm]) ** 2).sum(1).mean())
        n = dict(c, types=types, frac=frac.astype(np.asarray(c["frac"]).dtype), rot=rot.astype(np.asarray(c["rot"]).dtype), hand=hand, rmsd=rms.astype(np.float32))
        n.pop("true", None); n["graph_ok"] = bool(gok)
        if G.get("keep_true"):   # for --add_disp after the chirality step
            n["true"] = dict(Z=at.numbers.astype(np.int16), pos=at.positions.astype(np.float32), blk=blk.astype(np.int32))
        return i, n, lev, (float(np.sqrt((rms ** 2 * np.array([len(types[t]["z"]) for t in c["mtype"]])).sum() / len(at))), int((hand < 0).sum()), nb)
    except Exception as e:
        return i, None, f"error {type(e).__name__}: {str(e)[:80]}", None


def disp_one(i):
    """deviation of every true block from its (final, placed) template: c["disp"][k] (n,3) in the block frame, template atom order"""
    from build_mof_rigid import assign
    from equicg.atomdisp import project_rigid
    c = G["cr"][i]; T = c["true"]; cell = np.asarray(c["cell"], float); out = []; r2 = n_at = 0.0; ok = True
    from equicg.atomdisp import graph_perm
    for k, t in enumerate(c["mtype"]):
        ty = c["types"][t]; Xt = ty["xyz"].astype(float); zt = np.asarray(ty["z"]).astype(int)
        m = T["blk"] == k; Xk = T["pos"][m].astype(float); zk = T["Z"][m].astype(int)
        cen = np.asarray(c["frac"][k], float) @ cell; R = np.asarray(c["rot"][k], float); h = float(c["hand"][k])
        P = h * Xt @ R.T
        if len(zt) == 1:
            out.append(np.zeros((1, 3), np.float32)); continue
        perm, okk = graph_perm(zt, Xt, zk, Xk - cen, P=P); ok = ok and okk
        u = project_rigid(h * ((Xk - cen)[perm] - P) @ R, Xt)
        out.append(u.astype(np.float32)); r2 += (u ** 2).sum(); n_at += len(zt)
    return i, out, r2, n_at, ok


def add_disp(a):
    t0 = time.time(); d = torch.load(a.add_disp, weights_only=False); cr = d["crystals"]; G.update(cr=cr); r2 = n = 0.0
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = list(pool.imap(disp_one, range(len(cr)), chunksize=64))
    keep = []
    for i, out, a2, na, ok in res:
        cr[i]["disp"] = out; cr[i].pop("true", None)
        if ok and cr[i].get("graph_ok", True):
            keep.append(cr[i]); r2 += a2; n += na
    d["crystals"] = keep; torch.save(d, a.out)
    print(f"displacements: {len(keep)} of {len(cr)} crystals kept (in the others a template's bonds do not map onto the true block); "
          f"rms |u| per atom {np.sqrt(r2 / max(n, 1)):.3f} A -> {a.out} ({time.time() - t0:.0f}s)", flush=True)


def load_rdkit(path):
    """{(kind, formula, wl hash): dict(z, xyz, id)} of the successfully embedded RDKit linkers"""
    d = np.load(path, allow_pickle=False)   # each d[...] access re-reads the whole array: read every array once
    K, OK, N, Z, X = d["key"], d["ok"], d["n"], d["z"], d["xyz"]; off = np.concatenate([[0], np.cumsum(N)]); out = {}
    for i, k in enumerate(K):
        if not OK[i]: continue
        kind, form, h = str(k).split("|")
        out[(kind, form, h)] = dict(z=Z[off[i]:off[i + 1]].copy(), xyz=X[off[i]:off[i + 1]].astype(float), id=f"rdk_{form}_{h[:8]}")
    print(f"RDKit linker templates: {len(out)} of {len(K)} identities ({path})", flush=True)
    return out


def features(crystals, ckpt, bs=256):
    """SevenNet-Nano per-atom features (as scripts/build_7net_features.py), once per template"""
    from ase import Atoms
    import sevenn.util as su, sevenn._keys as KEY
    from sevenn.atom_graph_data import AtomGraphData
    from sevenn.train.dataload import unlabeled_atoms_to_graph
    from torch_geometric.loader import DataLoader
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = su.model_from_checkpoint(ckpt); model = model.to(dev).eval(); model.set_is_batch_data(True); cutoff = float(cfg["cutoff"])
    uniq = {}
    for c in crystals:
        for t in c["types"]:
            k = t["template"] if not t["template"].startswith("own_") else ("own", t["xyz"].tobytes(), t["z"].tobytes())
            uniq.setdefault(k, t)
    keys = list(uniq); feat = {}; t0 = time.time()
    print(f"features: {len(keys)} distinct templates of {sum(len(c['types']) for c in crystals)} block types, device {dev}", flush=True)
    for i in range(0, len(keys), bs):
        chunk = [uniq[k] for k in keys[i:i + bs]]
        graphs = [AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(Atoms(numbers=t["z"], positions=t["xyz"].astype(np.float64), cell=np.eye(3) * 200.0, pbc=False), cutoff)) for t in chunk]
        batch = next(iter(DataLoader(graphs, batch_size=len(graphs)))).to(dev)
        with torch.enable_grad():
            data = model._preprocess(batch)
            for name, mod in model._modules.items():
                if name == "reduce_input_to_hidden": break
                data = mod(data)
        f = data[KEY.NODE_FEATURE].detach().float().cpu(); assert f.shape[1] == 32; off = 0
        for k, t in zip(keys[i:i + bs], chunk):
            n = len(t["z"]); feat[k] = f[off:off + n].numpy().astype(np.float16); off += n
        if (i // bs) % 50 == 0: print(f"  {i + len(chunk)}/{len(keys)} {time.time() - t0:.0f}s", flush=True)
    for c in crystals:
        for t in c["types"]:
            k = t["template"] if not t["template"].startswith("own_") else ("own", t["xyz"].tobytes(), t["z"].tobytes())
            t["feat"] = feat[k].copy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--keep_true", action="store_true", help="keep the original atoms (c['true']) for --add_disp")
    ap.add_argument("--add_disp", default="", help="<file after add_chirality.py>: add c['disp'] (true block - template, block frame) and drop c['true']")
    ap.add_argument("--lib", default="data/mof_mf2/block_library.pt"); ap.add_argument("--ckpt", default="ext/ckpt/checkpoint_7net_nano_5.5.pth")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NCPUS", 8))); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rdkit", default="", help="npz of scripts/rdkit_linkers.py: linkers get the RDKit conformer of their identity (AtomMOF)")
    ap.add_argument("--strict", action="store_true", help="clusters / other non-free blocks only by exact identity; else the MOF is left out (AtomMOF)")
    a = ap.parse_args(); t0 = time.time()
    G["strict"] = a.strict; G["rdk"] = load_rdkit(a.rdkit) if a.rdkit else None
    if a.add_disp:
        add_disp(a); sys.exit(0)
    G["keep_true"] = a.keep_true
    L = torch.load(a.lib, weights_only=False)["templates"]; by_id, by_form = {}, {}
    for t in L:
        k = (t["kind"], t["formula"], t["wl_hash"]); f = (t["kind"], t["formula"]); t = dict(xyz=t["xyz"], z=t["z"], id=t["id"], n_blocks=t["n_blocks"])
        if k not in by_id or t["n_blocks"] > by_id[k]["n_blocks"]: by_id[k] = t
        if f not in by_form or t["n_blocks"] > by_form[f]["n_blocks"]: by_form[f] = t
    del L
    d = torch.load(a.src, weights_only=False); cr = d["crystals"]; n = min(a.limit, len(cr)) if a.limit else len(cr)
    for c in cr:                       # the old features are not needed (smaller worker results)
        for t in c["types"]: t.pop("feat", None)
    G.update(cr=cr, by_id=by_id, by_form=by_form)
    print(f"{n} crystals of {a.src}; library identities {len(by_id)}; {a.workers} workers; loaded in {time.time() - t0:.0f}s", flush=True)
    out, how, why, rm, nm, nblk = [], collections.Counter(), collections.Counter(), [], 0, 0
    with mp.get_context("fork").Pool(a.workers) as pool:
        for j, (i, c, info, st) in enumerate(pool.imap(one, range(n), chunksize=64)):
            if c is None: why[info] += 1
            else:
                out.append(c); how.update(info); rm.append(st[0]); nm += st[1]; nblk += st[2]
            if j % 20000 == 0: print(f"  {j}/{n} {time.time() - t0:.0f}s", flush=True)
    rm = np.array(rm)
    print(f"{len(out)} of {n} crystals built from library templates; block types matched by {dict(how)}; left out: {dict(why) if why else 'none'}", flush=True)
    print(f"fit of the templates to the true blocks, all-atom RMSD per crystal (A): mean {rm.mean():.3f}, median {np.median(rm):.3f}, 90% {np.percentile(rm, 90):.3f}, "
          f"99% {np.percentile(rm, 99):.3f}, max {rm.max():.3f}; mirror-image blocks {nm} of {nblk}", flush=True)
    features(out, a.ckpt)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(dict(crystals=out, meta=dict(d["meta"], library=a.lib, source=a.src, note=__doc__)), a.out)
    print(f"saved {a.out} in {time.time() - t0:.0f}s", flush=True)
