"""Evaluate a MOF rigid-block diffusion model (structure from given blocks), following MOFFlow / MOFFlow-2 / MOFDiff / ADiT:
  sample : K samples for N test MOFs (GPU sampler, 1000 steps); lattice prior = the target set's mean volume/atom
  eval   : per sample
           - StructureMatcher match + normalised RMS vs the true structure at (stol, ltol, angle) = (0.5, 0.3, 10) and
             (1.0, 0.3, 10) (MOFFlow) and a tighter (0.3, 0.3, 10); match rate for 1 sample and best of K, mean RMSE
           - validity (MOFChecker-style core checks; MOFChecker itself has no aarch64 build): no overlapping atoms,
             no over-coordinated H (>1 bond) or C (>4 bonds), and assembly = re-decomposition gives the same blocks,
             no infinite block, every framework block still bonded to another block (MOFDiff connectivity)
           - volume per atom and density relative to the true structure
  export : true + generated structures of the first --n_relax MOFs for the MLIP relaxation (ts_relax.py --src file:)
  energy : after relaxation, E(best generated) - E(true) per MOF (meV/atom) and match of relaxed generated vs relaxed true
usage: mof_eval.py <stage> --ckpt runs/mof/bwdb/ckpt.pt.best --data data/mof/bwdb_test_rigid_h.pt --out runs/mof_eval/<name>
       [--n 1000 --k 5 --qmof_only]"""
from __future__ import annotations
import os, sys, json, glob, time, argparse, collections
import multiprocessing as mp
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
SETTINGS = {"s0.5": (0.5, 0.3, 10), "s1.0": (1.0, 0.3, 10), "s0.3": (0.3, 0.3, 10)}


def load_set(a):
    d = torch.load(a.data, weights_only=False); cr = d["crystals"]
    idx = list(range(len(cr)))
    if a.qmof_only:      # QMOF entries that are not Boyd-Woo (BW-DB) structures
        import zipfile
        z = zipfile.ZipFile(os.path.join(os.environ.get("EQUICG_RAW", "data/raw"), "qmof", "qmof_database.zip"))
        src = {q["qmof_id"]: q["info"].get("source") for q in json.loads(z.read("qmof_database/qmof.json"))}
        idx = [i for i in idx if src.get(cr[i]["refcode"]) != "BoydWoo"]
    rng = np.random.default_rng(a.seed); rng.shuffle(idx)
    return d, [int(i) for i in idx[:a.n]]


def to_atoms(c, cell, frac, rot, hand):
    from ase import Atoms
    cell = np.asarray(cell, float); P, Z, blk = [], [], []
    for k in range(len(frac)):
        t = c["types"][c["mtype"][k]]
        P.append(np.asarray(frac[k], float) @ cell + float(hand[k]) * t["xyz"].astype(float) @ np.asarray(rot[k], float).T)
        Z.append(t["z"]); blk.append(np.full(len(t["z"]), k))
    return Atoms(numbers=np.concatenate(Z), positions=np.concatenate(P), cell=cell, pbc=True), np.concatenate(blk)


def gen_atoms(c, x):
    """atoms + block index of a sample: rigid-block samples (cell, frac, rot, hand) or, for all-atom models
    (scripts/run_atommof.py), explicit atoms (Z, pos, cell; blocks in the crystal's order, blk given per atom)"""
    if "pos" in x:
        from ase import Atoms
        return Atoms(numbers=np.asarray(x["Z"]).astype(int), positions=np.asarray(x["pos"], float), cell=np.asarray(x["cell"], float), pbc=True), np.asarray(x["blk"])
    return to_atoms(c, x["cell"], x["frac"], x["rot"], x["hand"])


def true_atoms(c):
    """reference structure + block of each atom: the stored original structure when the test set uses library block
    geometries (scripts/apply_library.py), else built from the crystal's own blocks"""
    if "true" in c:
        from ase import Atoms
        T = c["true"]
        return Atoms(numbers=np.asarray(T["Z"]).astype(int), positions=np.asarray(T["pos"], float), cell=np.asarray(T["cell"], float), pbc=True), np.asarray(T["blk"])
    return to_atoms(c, c["cell"], c["frac"], c["rot"], c["hand"])


def do_sample(a):
    import equicg.diffdata as _dd
    from equicg.diffusion import Schedules, RigidDiffusionNet
    from equicg.gpu_sampler import GPUSampler
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); ar = ck["args"]
    cl = tuple(int(x) for x in ar.get("contact_layers", "0,2").split(",") if x != "")
    if ar.get("arch1b"):     # network with the layout of Fig. 1b (equicg/diffusion1b.py), built as in scripts/train_diff.py
        from equicg.diffusion1b import Fig1bDiffusionNet
        net = Fig1bDiffusionNet(C=ar["C"], lmax=ar["lmax"], n_intra=ar["atom_scratch"], n_inter=ar["n_inter"], r_inter=ar["r_inter"], r_atom=ar["r_atom"],
                                atom_rcut=ar["atom_rcut"], sigma_L=Schedules(mattergen=ar.get("mattergen", False)).sigma_L, tors=ar.get("tors", False),
                                feat_extra=1 if ar.get("bind") else 0, node_heads=ar.get("nodes", False)).to(dev)
    else:
        net = RigidDiffusionNet(C=ar["C"], lmax=ar["lmax"], n_inter=ar["n_inter"], r_inter=ar["r_inter"], r_atom=ar.get("r_atom", 0.0),
                                contact_layers=cl, mattergen=ar.get("mattergen", False), train_atom_feat=ar.get("train_atom_feat", False), atom_scratch=ar.get("atom_scratch", 0), implicit_h=ar.get("implicit_h", False), atom_rcut=ar.get("atom_rcut", 5.0), contact_t=ar.get("contact_t", False), lat_in=ar.get("lat_in", False), atom_disp=ar.get("atom_disp", False), atom_rot=ar.get("atom_rot", False), tors=ar.get("tors", False), feat_dim=33 if ar.get("bind") else 32,
                                sigma_L=Schedules(mattergen=ar.get("mattergen", False)).sigma_L).to(dev)
    # e3nn 0.6 stores codegen constants of compiled tensor products in the state dict; they are rebuilt, not trained
    sd = {k: v for k, v in ck["ema"].items() if "._compiled_main" not in k}
    res = net.load_state_dict(sd, strict=False)
    bad = [k for k in list(res.missing_keys) + list(res.unexpected_keys) if "._compiled_main" not in k]
    assert not bad, f"weights do not match the network: {bad[:5]}"
    net.eval(); net.res_small = bool(ar.get("res_small", False))
    if getattr(a, "tp_backend", "flash") == "luna":      # LunaTP for every equivariant operation (same weights)
        from equicg import luna_all
        print("LunaTP:", luna_all.convert(net), flush=True)
    if ar.get("tors"):
        import equicg.tordiff as _TD
        _TD.BIND = torch.load(a.bind or ar["bind"], weights_only=False) if ar.get("bind") else None
        _TD.RES = not ar.get("no_res", False)
    sched = Schedules(mattergen=ar.get("mattergen", False), lat_sched=ar.get("lat_sched", "cosine"), mirror=not ar.get("no_mirror", False),
                      lat_rate=ar.get("lat_rate", 100.0), flow=ar.get("flow", False))
    if a.sel_from:   # reuse an earlier selection (same MOFs), keep part `part` of `nparts` (every nparts-th MOF)
        S0 = json.load(open(a.sel_from)); d = torch.load(S0["data"], weights_only=False); a.data = S0["data"]
        sel = S0["sel"][a.part::a.nparts]
    else:
        d, sel = load_set(a); sel = sel[a.part::a.nparts]   # fixed random selection (seed), then this part
    # lattice prior = the volume per atom of the model's TRAINING set (stored in the checkpoint), never the test set's:
    # a test set (e.g. QMOF) is treated as unseen
    _dd.V_HEAVY = bool(ar.get("v_heavy", False)); _dd.V_ELEM = ar.get("v_elem_table")
    _dd.SHAPE = __import__("equicg.cellshape", fromlist=["ShapePrior"]).ShapePrior(ar["shape_prior"]) if ar.get("shape_prior") else None
    _dd.V_ATOM = a.v_atom or float(ar.get("v_atom") or 10.2)
    print(f"model {a.ckpt} (epoch {ck.get('epoch')}, trained v_atom {ar.get('v_atom')}), data {a.data}: {len(sel)} MOFs x {a.k} "
          f"samples, lattice prior v_atom {_dd.V_ATOM:.2f} A^3", flush=True)
    os.makedirs(f"{a.out}/samples", exist_ok=True)
    json.dump(dict(sel=sel, data=a.data, ckpt=a.ckpt, v_atom=_dd.V_ATOM, k=a.s0 + a.k), open(f"{a.out}/selection.json", "w"))
    if a.copy_samples_from and not os.path.exists(f"{a.out}/samples/c_old.pt"):   # earlier samples of these MOFs
        keep = set(sel); old = [x for f in sorted(glob.glob(f"{a.copy_samples_from}/samples/c*.pt")) for x in torch.load(f, weights_only=False)]
        old = [x for x in old if x["i"] in keep and x["s"] < a.s0]
        torch.save(old, f"{a.out}/samples/c_old.pt"); print(f"copied {len(old)} earlier samples (s < {a.s0}) of these MOFs", flush=True)
    jobs = [(i, s) for s in range(a.s0, a.s0 + a.k) for i in sel]
    t0 = time.time(); nsamp = 0
    for j in (reversed(range(0, len(jobs), a.bs)) if a.reverse else range(0, len(jobs), a.bs)):   # --reverse: a helper job working from the end
        fo = f"{a.out}/samples/c{j // a.bs:05d}.pt"
        if os.path.exists(fo) or (j // a.bs) % a.stride != a.offset:   # --stride N --offset k: one of N parallel jobs
            continue
        if a.claim:   # --claim: several workers share one run; a chunk is taken by creating its lock file (stale after 30 min)
            lk = fo + ".lock"
            try:
                if os.path.exists(lk) and time.time() - os.path.getmtime(lk) > 1800: os.remove(lk)
                os.close(os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except OSError:
                continue
        chunk = jobs[j:j + a.bs]; t1 = time.time()
        cs = [d["crystals"][i] for i, _ in chunk]
        if a.random_hand:   # no target knowledge: each sample draws the handedness of its chiral blocks at random
            cs = []
            for i, s_ in chunk:
                c = d["crystals"][i]; rh = np.random.default_rng(1000003 * s_ + i + a.seed)
                ch = np.array([bool(c["types"][t]["chiral"]) for t in c["mtype"]])
                cs.append(dict(c, hand=np.where(ch, rh.choice([-1, 1], len(ch)), 1).astype(c["hand"].dtype)))
        st = GPUSampler(net, cs, sched, ar["r_inter"], ar.get("r_atom", 0.0), seed=a.seed + j + 1000003 * a.s0).run(steps=a.steps)
        out = [dict(i=i, s=s, cell=x["l"] * x["mu"], frac=x["F"], rot=x["R"], hand=x["h"]) for (i, s), x in zip(chunk, st)]
        if "pos" in st[0]:   # atomic displacement diffusion: explicit atoms (read by gen_atoms)
            for o_, x in zip(out, st):
                o_.update(pos=x["pos"].astype(np.float32), Z=x["Z"].astype(np.int16), blk=x["blk"].astype(np.int32), U=x["U"].astype(np.float32))
        tmp = fo + (f".tmp{os.getpid()}" if a.claim else ".tmp"); torch.save(out, tmp); os.replace(tmp, fo); nsamp += len(chunk)
        if a.claim and os.path.exists(fo + ".lock"): os.remove(fo + ".lock")
        print(f"  chunk {j // a.bs}: {len(chunk)} samples in {time.time()-t1:.0f}s ({(time.time()-t1)/len(chunk):.2f} s/structure)", flush=True)
    print(f"sampling done: {nsamp} new samples in {time.time()-t0:.0f}s", flush=True)


def samples(a):
    out = []
    for f in sorted(glob.glob(f"{a.out}/samples/c*.pt")):
        out += torch.load(f, weights_only=False)
    return out


# ---------------- evaluation (CPU) ----------------
G = {}


def _bonds(at, mult=1.25):
    from ase.neighborlist import natural_cutoffs, neighbor_list
    return neighbor_list("ijd", at, natural_cutoffs(at, mult=mult))


def eval_one(x):
    from pymatgen.io.ase import AseAtomsAdaptor as AA
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from ase.data import covalent_radii
    from equicg.mof_blocks import decompose, formula
    c = G["cr"][x["i"]]
    tru, _ = true_atoms(c)
    gen, blk = gen_atoms(c, x)
    r = dict(i=x["i"], s=x["s"], refcode=c["refcode"], natoms=len(gen), nblocks=len(c["frac"]))
    V0, V1 = abs(np.linalg.det(tru.cell.array)), abs(np.linalg.det(gen.cell.array))
    r["vol_ratio"] = float(V1 / V0) if V0 > 0 else None
    r["v_atom"] = float(V1 / len(gen)); r["density"] = float(gen.get_masses().sum() / max(V1, 1e-9) * 1.66054)  # g/cm^3
    Lg = gen.cell.array
    hts = [V1 / max(np.linalg.norm(np.cross(Lg[(k + 1) % 3], Lg[(k + 2) % 3])), 1e-12) for k in range(3)] if V1 > 0 else [0.0]
    if (not np.isfinite(gen.positions).all() or V1 <= 1e-6 or not 3.0 <= V1 / len(gen) <= 1e3 or min(hts) < 1.5):
        # flat / extreme cells: periodic neighbour searches would need huge image counts (host OOM)
        r.update(valid=False, why="degenerate cell", degenerate=True); return r
    sg, st = AA.get_structure(gen), AA.get_structure(tru)
    for name, (stol, ltol, ang) in SETTINGS.items():
        try:
            m = StructureMatcher(stol=stol, ltol=ltol, angle_tol=ang).get_rms_dist(st, sg)
        except Exception:
            m = None
        r[f"rms_{name}"] = None if m is None else float(m[0])
    # validity (MOFChecker-style core checks)
    from ase.neighborlist import neighbor_list
    i, j, dd = _bonds(gen, 1.25)
    rc = covalent_radii[gen.numbers]
    overl = (blk[i] != blk[j]) & (dd < 0.5 * (rc[i] + rc[j]))
    r["overlap"] = bool(overl.any())
    nb = np.bincount(i, minlength=len(gen))
    r["overcoord_H"] = bool(((gen.numbers == 1) & (nb > 1)).any()); r["overcoord_C"] = bool(((gen.numbers == 6) & (nb > 4)).any())
    try:
        dg = decompose(gen); dt = decompose(tru)
        same = sorted(formula(b["z"]) for b in dg["blocks"]) == sorted(formula(b["z"]) for b in dt["blocks"])
        conn = sum(b["n_cut"] > 0 for b in dg["blocks"]) >= sum(b["n_cut"] > 0 for b in dt["blocks"])
        r["assembly"] = bool(same and conn and dg["n_infinite"] == 0)
        r["n_links_ratio"] = float(sum(b["n_cut"] for b in dg["blocks"]) / max(1, sum(b["n_cut"] for b in dt["blocks"])))
    except Exception:
        r["assembly"] = False; r["n_links_ratio"] = None
    r["valid"] = bool(not r["overlap"] and not r["overcoord_H"] and not r["overcoord_C"] and r["assembly"])
    # plausible raw structure (scripts/classify_samples.py rules): no overlapping blocks (< 1.0 A), shortest inter-block
    # contact >= 80% of the real structure's, blocks intact / framework bonded, volume <= 1.3x the real one
    _, bt = true_atoms(c)
    def _cmin(at, b):
        ii, jj, dd2 = neighbor_list("ijd", at, 4.5); m = b[ii] != b[jj]
        return float(dd2[m].min()) if m.any() else 9.0
    cg_, ct_ = _cmin(gen, blk), _cmin(tru, bt)
    r["contact_min"], r["contact_true"] = cg_, ct_
    r["plausible"] = bool(cg_ >= 1.0 and cg_ >= 0.8 * ct_ and r["assembly"] and (r["vol_ratio"] or 9) <= 1.3)
    return r


def do_eval(a):
    sel = json.load(open(f"{a.out}/selection.json")); d = torch.load(sel["data"], weights_only=False)
    G["cr"] = d["crystals"]; S = samples(a); t0 = time.time()
    with mp.get_context("fork").Pool(int(os.environ.get("NCPUS", "1"))) as pool:
        R = pool.map(eval_one, S, chunksize=4)
    with open(f"{a.out}/eval.jsonl", "w") as f:
        for r in R:
            f.write(json.dumps(r) + "\n")
    print(f"evaluated {len(R)} samples in {time.time()-t0:.0f}s", flush=True)
    summarize(a, R, sel)


def summarize(a, R, sel):
    by = collections.defaultdict(list)
    for r in R:
        by[r["i"]].append(r)
    K = sel["k"]; lines = [f"# {a.out}: {len(by)} MOFs x {K} samples (model {sel['ckpt']}, data {sel['data']}, lattice prior {sel['v_atom']:.2f} A^3/atom)"]
    lines.append("| setting (stol, ltol, angle) | match rate, 1 sample | RMSE (1 sample, matched) | match rate, best of %d | RMSE (best of %d) |" % (K, K))
    lines.append("|---|---|---|---|---|")
    for name, s in SETTINGS.items():
        one = [L[0].get(f"rms_{name}") for L in by.values() if L]
        best = [min([x.get(f"rms_{name}") for x in L if x.get(f"rms_{name}") is not None], default=None) for L in by.values()]
        m1 = [x for x in one if x is not None]; mb = [x for x in best if x is not None]
        lines.append(f"| {s} | {100*len(m1)/len(by):.1f}% | {np.mean(m1) if m1 else float('nan'):.4f} | {100*len(mb)/len(by):.1f}% | {np.mean(mb) if mb else float('nan'):.4f} |")
    v = lambda k: 100 * np.mean([bool(r.get(k)) for r in R])
    lines.append(f"\nPLAUSIBLE raw samples (kept; the rest are discarded): {v('plausible'):.1f}% | structures with >=1 plausible sample "
                 f"{100*np.mean([any(x.get('plausible') for x in L) for L in by.values()]):.1f}%")
    lines.append(f"validity (all samples): valid {v('valid'):.1f}% | assembly (same blocks, connected, no infinite block) {v('assembly'):.1f}% | "
                 f"inter-block atom overlap {v('overlap'):.1f}% | over-coordinated H {v('overcoord_H'):.1f}% | over-coordinated C {v('overcoord_C'):.1f}%")
    vr = np.array([r["vol_ratio"] for r in R if r.get("vol_ratio")]); dn = np.array([r["density"] for r in R if r.get("density")])
    lines.append(f"volume ratio generated/true: median {np.median(vr):.3f}, 10-90% [{np.percentile(vr,10):.3f}, {np.percentile(vr,90):.3f}], "
                 f"|ratio-1|<5%: {100*np.mean(np.abs(vr-1)<0.05):.1f}% | density median {np.median(dn):.3f} g/cm3")
    txt = "\n".join(lines); print(txt); open(f"{a.out}/summary.md", "w").write(txt + "\n")


def _nl_fn():
    """torch_sim alchemiops neighbour list whose per-atom limit doubles on overflow (crushed raw samples)"""
    from torch_sim.neighbors.utils import normalize_inputs
    from nvalchemiops.torch.neighbors import batch_naive_neighbor_list as bnl
    from nvalchemiops.neighbors.neighbor_utils import NeighborOverflowError
    lim = {"max": 144}

    def fn(positions, cell, pbc, cutoff, system_idx, self_interaction=False):
        n_sys = int(system_idx.max().item()) + 1
        cell, pbc = normalize_inputs(cell, pbc, n_sys)
        while True:
            try:
                res = bnl(positions=positions, cutoff=cutoff, batch_idx=system_idx.to(torch.int32), cell=cell,
                          pbc=pbc.to(torch.bool), return_neighbor_list=True, max_neighbors=lim["max"]); break
            except NeighborOverflowError:
                if lim["max"] >= 8192: raise
                lim["max"] *= 2
        mp_ = res[0].to(torch.long)
        sh = res[2].to(cell.dtype) if len(res) == 3 else torch.zeros((mp_.shape[1], 3), dtype=cell.dtype, device=positions.device)
        return mp_, system_idx[mp_[0]], sh
    return fn


def do_sp(a):
    """single-point energies (eV/atom, no relaxation) of every raw sample: SevenNet-Omni mpa + D3 (zero, PBE, default
    cutoffs) in TorchSim; flat / extreme cells (or failures) get +inf. -> {out}/sp.jsonl (resumable)"""
    import torch_sim as ts
    from sevenn.torchsim import SevenNetD3Model
    sel = json.load(open(f"{a.out}/selection.json")); cr = torch.load(sel["data"], weights_only=False)["crystals"]
    done = {}
    if os.path.exists(f"{a.out}/sp.jsonl"):
        for l in open(f"{a.out}/sp.jsonl"):
            r = json.loads(l); done[(r["i"], r["s"])] = r
    todo = [x for x in samples(a) if (x["i"], x["s"]) not in done]
    B = 0.52917721067
    model = SevenNetD3Model("7net-omni", modal="mpa", device="cuda", d3_mode="batch", enable_flash=True, neighbor_list_fn=_nl_fn(),
                            damping_type="damp_zero", functional_name="pbe", vdw_cutoff=(50.2 / B) ** 2, cn_cutoff=(21.17 / B) ** 2)
    fo = open(f"{a.out}/sp.jsonl", "a"); t0 = time.time(); ok, bad = [], 0
    for x in todo:
        c = cr[x["i"]]; at, _ = gen_atoms(c, x)
        V = abs(np.linalg.det(at.cell.array)); L = at.cell.array
        hts = [V / max(np.linalg.norm(np.cross(L[(k + 1) % 3], L[(k + 2) % 3])), 1e-12) for k in range(3)] if V > 0 else [0]
        if not np.isfinite(at.positions).all() or not 3 <= V / len(at) <= 1e3 or min(hts) < 1.5:
            fo.write(json.dumps(dict(i=x["i"], s=x["s"], e=None, why="degenerate cell")) + "\n"); bad += 1
        else:
            ok.append((x, at))
    fo.flush()

    def run(chunk):
        try:
            # no torch.no_grad(): SevenNet computes forces/stress by autograd inside the forward pass
            E = model(ts.initialize_state([at for _, at in chunk], device=torch.device("cuda"), dtype=torch.float32))["energy"].detach().tolist()
            return [e / len(at) for e, (_, at) in zip(E, chunk)]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1: return [None]
            h = len(chunk) // 2; return run(chunk[:h]) + run(chunk[h:])

    for q in range(0, len(ok), a.sp_bs):
        chunk = ok[q:q + a.sp_bs]
        for (x, at), e in zip(chunk, run(chunk)):
            fo.write(json.dumps(dict(i=x["i"], s=x["s"], e=e, natoms=len(at))) + "\n")
        fo.flush()
    print(f"single points: {len(ok)} computed, {bad} degenerate cells, {len(done)} done before, {time.time()-t0:.0f}s", flush=True)


def do_efilter(a):
    """per structure: discard samples whose single-point energy is > --e_window eV/atom above the structure's lowest
    sample; write the kept samples + the reference structures to {out}/to_relax.pt"""
    sel = json.load(open(f"{a.out}/selection.json")); cr = torch.load(sel["data"], weights_only=False)["crystals"]
    E = {}
    for l in open(f"{a.out}/sp.jsonl"):
        r = json.loads(l); E[(r["i"], r["s"])] = r["e"]
    emin = {}
    for (i, s), e in E.items():
        if e is not None and np.isfinite(e): emin[i] = min(emin.get(i, 1e9), e)
    keepS = {k for k, e in E.items() if e is not None and k[0] in emin and e - emin[k[0]] <= a.e_window}
    out = {}; S = [x for x in samples(a) if (x["i"], x["s"]) in keepS]
    for i in {x["i"] for x in S}:
        c = cr[i]; at, _ = true_atoms(c)
        out[f"true_{i}"] = dict(Z=at.numbers.astype(np.int16), pos=at.positions.astype(np.float32), cell=np.array(at.cell), refcode=c["refcode"])
    for x in S:
        c = cr[x["i"]]; at, _ = gen_atoms(c, x)
        out[f"gen_{x['i']}_s{x['s']}"] = dict(Z=at.numbers.astype(np.int16), pos=at.positions.astype(np.float32), cell=np.array(at.cell), refcode=c["refcode"])
    torch.save(out, f"{a.out}/to_relax.pt")
    n = len(E); txt = (f"\n# energy screen (single points, SevenNet-Omni mpa + D3(zero)): kept {len(S)} of {n} samples "
                       f"({100*len(S)/max(n,1):.1f}%) within {a.e_window} eV/atom of each structure's lowest sample; "
                       f"{sum(e is None for e in E.values())} degenerate/failed; {len(emin)} structures")
    print(txt); open(f"{a.out}/summary.md", "a").write(txt + "\n")


def do_export(a):
    sel = json.load(open(f"{a.out}/selection.json")); d = torch.load(sel["data"], weights_only=False); cr = d["crystals"]
    # only the plausible generated structures (eval stage) are relaxed; weird ones are discarded
    ev = {(r["i"], r["s"]): r for r in map(json.loads, open(f"{a.out}/eval.jsonl"))}
    S = [x for x in samples(a) if ev.get((x["i"], x["s"]), {}).get("plausible")]
    keep = {x["i"] for x in S}
    if a.n_relax:
        keep = set([i for i in sel["sel"] if i in keep][:a.n_relax]); S = [x for x in S if x["i"] in keep]
    print(f"plausible samples kept for relaxation: {len(S)} of {len(ev)} ({100*len(S)/max(1,len(ev)):.1f}%), {len(keep)} structures")
    out = {}
    for i in keep:
        c = cr[i]; at, _ = true_atoms(c)
        out[f"true_{i}"] = dict(Z=at.numbers.astype(np.int16), pos=at.positions.astype(np.float32), cell=np.array(at.cell), refcode=c["refcode"])
    for x in S:
        c = cr[x["i"]]; at, _ = gen_atoms(c, x)
        if np.isfinite(at.positions).all() and abs(at.get_volume()) / len(at) < 200:
            out[f"gen_{x['i']}_s{x['s']}"] = dict(Z=at.numbers.astype(np.int16), pos=at.positions.astype(np.float32), cell=np.array(at.cell), refcode=c["refcode"])
    torch.save(out, f"{a.out}/to_relax.pt"); print(f"exported {len(out)} structures ({len(keep)} MOFs) to {a.out}/to_relax.pt")


def do_energy(a):
    """after relaxation: per generated sample, E - E(true) (meV/atom), match to the relaxed true structure, and
    plausibility of the relaxed structure (no flat cell, no overlapping / too-close blocks vs the relaxed true structure,
    same blocks still intact: MOF framework bonded / molecules unbroken). Stable candidate = plausible and
    E <= E(true) + 5 meV/atom; new stable candidate = a stable candidate that does not match the known structure."""
    from ase import Atoms
    from pymatgen.io.ase import AseAtomsAdaptor as AA
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from ase.neighborlist import neighbor_list
    from equicg.mof_blocks import decompose, formula
    sel = json.load(open(f"{a.out}/selection.json")); cr = torch.load(sel["data"], weights_only=False)["crystals"]
    mof = "data/mof" in sel["data"]
    R = {}
    for f in glob.glob(f"{a.out}/relax/res_*.jsonl"):
        for l in open(f):
            r = json.loads(l); R[r["key"]] = r
    ST = {}
    for f in sorted(glob.glob(f"{a.out}/relax/st_*.pt")):
        ST.update(torch.load(f, weights_only=False))
    A = lambda k: Atoms(numbers=ST[k]["Z"].astype(int), positions=ST[k]["pos"].astype(float), cell=ST[k]["cell"], pbc=True)
    sm = StructureMatcher(stol=a.m_stol, ltol=a.m_ltol, angle_tol=a.m_angle)
    mtxt = f"match (stol {a.m_stol}, ltol {a.m_ltol}, angle {a.m_angle})"

    def contact(at, blk):
        ii, jj, dd = neighbor_list("ijd", at, 4.5); m = blk[ii] != blk[jj]
        return float(dd[m].min()) if m.any() else 9.0

    def plausible(G, T, blk):
        V = abs(np.linalg.det(G.cell.array)); L = G.cell.array
        hts = [V / max(np.linalg.norm(np.cross(L[(k + 1) % 3], L[(k + 2) % 3])), 1e-12) for k in range(3)]
        if min(hts) < 1.5 or not 3 < V / len(G) < 1e3:
            return False
        if contact(G, blk) < 0.8 * contact(T, blk):
            return False
        dg, dt = decompose(G), decompose(T)
        if dg["n_infinite"] > dt["n_infinite"]:
            return False
        if sorted(formula(b["z"]) for b in dg["blocks"]) != sorted(formula(b["z"]) for b in dt["blocks"]):
            return False          # a block (cluster, linker or molecule) broke or fused during relaxation
        return (not mof) or sum(b["n_cut"] > 0 for b in dg["blocks"]) >= sum(b["n_cut"] > 0 for b in dt["blocks"])

    rows, samp = [], []
    for k in [k for k in R if k.startswith("true_")]:
        i = int(k.split("_")[1]); gens = [g for g in R if g.startswith(f"gen_{i}_s") and R[g].get("e_full") is not None and g in ST]
        if not gens or R[k].get("e_full") is None or k not in ST:
            continue
        c = cr[i]; _, blk = true_atoms(c)
        T = A(k); TS = AA.get_structure(T)
        for g in gens:
            G = A(g); dE = (R[g]["e_full"] - R[k]["e_full"]) * 1000
            try:
                mt = sm.get_rms_dist(TS, AA.get_structure(G)) is not None
            except Exception:
                mt = False
            pl = plausible(G, T, blk)
            samp.append(dict(key=g, i=i, dE=dE, matched=mt, plausible=pl, converged=bool(R[g].get("converged")),
                             candidate=pl and dE <= 5.0, new_candidate=pl and dE <= 5.0 and not mt))
        ss = [x for x in samp if x["i"] == i]
        rows.append(dict(i=i, refcode=c["refcode"], n=len(ss), best_dE=min(x["dE"] for x in ss),
                         best_plausible_dE=min([x["dE"] for x in ss if x["plausible"]], default=None),
                         matched=sum(x["matched"] for x in ss), candidates=sum(x["candidate"] for x in ss),
                         new_candidates=sum(x["new_candidate"] for x in ss)))
    n = len(samp)
    if not rows:
        txt = "\n# energy test: no plausible samples were relaxed"
        print(txt); open(f"{a.out}/summary.md", "a").write(txt + "\n"); return
    f = lambda key: 100 * np.mean([x[key] for x in samp])
    bp = np.array([r["best_plausible_dE"] for r in rows if r["best_plausible_dE"] is not None])
    txt = (f"\n# energy test ({len(rows)} structures x up to {max(r['n'] for r in rows)} samples = {n} relaxed samples; "
           f"SevenNet-Omni mpa + D3(zero); relaxed generated vs relaxed true; {mtxt})\n"
           f"per sample: plausible after relaxation {f('plausible'):.1f}% | matches the known structure {f('matched'):.1f}% | "
           f"stable candidates (plausible, E <= E_true + 5 meV/atom) {f('candidate'):.1f}% | NEW stable candidates (not the known one) {f('new_candidate'):.1f}%\n"
           f"per structure: >=1 plausible {100*np.mean([r['best_plausible_dE'] is not None for r in rows]):.1f}% | >=1 match {100*np.mean([r['matched']>0 for r in rows]):.1f}% | "
           f">=1 stable candidate {100*np.mean([r['candidates']>0 for r in rows]):.1f}% | >=1 NEW stable candidate {100*np.mean([r['new_candidates']>0 for r in rows]):.1f}%\n"
           f"best plausible sample - true (meV/atom): median {np.median(bp) if len(bp) else float('nan'):.1f} | <=0 {100*np.mean(bp<=0) if len(bp) else 0:.1f}% | <=5 {100*np.mean(bp<=5) if len(bp) else 0:.1f}%")
    print(txt); open(f"{a.out}/summary.md", "a").write(txt + "\n")
    json.dump(dict(per_structure=rows, per_sample=samp, matcher=[a.m_stol, a.m_ltol, a.m_angle]),
              open(f"{a.out}/energy{a.tag}.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "eval", "export", "energy", "sp", "efilter"])
    ap.add_argument("--stride", type=int, default=1); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--claim", action="store_true", help="take chunks through lock files, so that any number of workers can share a run")
    ap.add_argument("--reverse", action="store_true", help="sample the chunks in reverse order (second job helping the same run)")
    ap.add_argument("--random_hand", action="store_true", help="draw the handedness of chiral blocks at random per sample");
    ap.add_argument("--sel_from", default=""); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--s0", type=int, default=0, help="first sample index"); ap.add_argument("--copy_samples_from", default="")
    ap.add_argument("--sp_bs", type=int, default=16); ap.add_argument("--e_window", type=float, default=0.1, help="eV/atom")
    ap.add_argument("--ckpt"); ap.add_argument("--data"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--k", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=200); ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--qmof_only", action="store_true"); ap.add_argument("--v_atom", type=float, default=0.0)
    ap.add_argument("--bind", default="", help="sample: connection-point table to use in place of the checkpoint's (a table that also holds the templates of new test MOFs)")
    ap.add_argument("--m_stol", type=float, default=0.5); ap.add_argument("--m_ltol", type=float, default=0.3)
    ap.add_argument("--m_angle", type=float, default=10.0); ap.add_argument("--tag", default="", help="energy stage: output suffix")
    ap.add_argument("--n_relax", type=int, default=0, help="relax the plausible samples of at most this many structures (0 = all)")
    ap.add_argument("--tp_backend", default="flash", choices=["flash", "luna"], help="sample: GPU kernels of the diffusion network, FlashTP or LunaTP")
    a = ap.parse_args()
    dict(sample=do_sample, eval=do_eval, export=do_export, energy=do_energy, sp=do_sp, efilter=do_efilter)[a.stage](a)
