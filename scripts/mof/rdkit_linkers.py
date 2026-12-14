"""RDKit linker conformers as in AtomMOF (src/utils/mol_utils.py: convert_xyz_to_pybel_mol + compute_3d_conformer):
  OpenBabel: atoms -> ConnectTheDots, ring N set aromatic, PerceiveBondOrders  -> mol2 -> RDKit (atom order kept)
  RDKit:     RemoveAllConformers, EmbedMolecule(ETKDGv3) (on failure once more with useRandomCoords), UFFOptimizeMolecule(maxIters=1000)
AtomMOF's bb_to_rdkit_mols passes is_metal as add_bonds (organic blocks would get no bonds); its released data has bonded,
chemically sensible linkers, so bonds are perceived here (add_bonds=True), which is what its results correspond to.
Difference: a fixed random seed per linker (--seed) instead of RDKit's default random seed, so the templates are reproducible.
Run in envs/atommof (OpenBabel + RDKit):  envs/atommof/bin/python -I scripts/rdkit_linkers.py <in.npz> <out.npz> [--workers N]
Output npz: key, ok (bool), n, z, xyz (the conformer in the input atom order; the input geometry where ok is False), err."""
import sys, argparse, time
import multiprocessing as mp
import numpy as np


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def _limits():
    """worker start: address-space cap per worker (a few linkers make OpenBabel / RDKit run away; 2026-11-29 the first run
    filled the node's 256 GB)"""
    import resource
    cap = int(float(__import__("os").environ.get("RDK_MEM_GB", "4")) * 2 ** 30)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def conf(args):
    import signal
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(int(__import__("os").environ.get("RDK_TMAX", "60")))
    try:
        return _conf(args)
    except _Timeout:
        return False, args[1], "time limit"
    except MemoryError:
        return False, args[1], "memory limit"
    finally:
        signal.alarm(0)


def conf_chunk(c):
    return [conf(x) for x in c]


def _conf(args):
    z, X, seed = args
    from openbabel import openbabel as ob, pybel
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*"); ob.obErrorLog.SetOutputLevel(0)
    try:
        mol = pybel.ob.OBMol()
        for a, p in zip(z, X):
            at = pybel.ob.OBAtom(); at.SetAtomicNum(int(a)); at.SetVector(*[float(v) for v in p]); mol.AddAtom(at)
        mol.ConnectTheDots()
        for at in ob.OBMolAtomIter(mol):
            if "N" in at.GetType() and at.IsInRing():
                at.SetAromatic()
        mol.PerceiveBondOrders()
        pm = pybel.Molecule(mol)
        rd = Chem.MolFromMol2Block(pm.write("mol2"), removeHs=False)
        if rd is None:
            rd = Chem.MolFromMolBlock(pm.write("mol"), removeHs=False)
        if rd is None:
            return False, X, "RDKit could not read the OpenBabel molecule"
        if rd.GetNumAtoms() != len(z) or [a.GetAtomicNum() for a in rd.GetAtoms()] != [int(v) for v in z]:
            return False, X, "atom order changed"
        rd.RemoveAllConformers()
        opt = AllChem.ETKDGv3(); opt.clearConfs = False; opt.randomSeed = int(seed)
        cid = AllChem.EmbedMolecule(rd, opt)
        if cid == -1:
            opt.useRandomCoords = True; cid = AllChem.EmbedMolecule(rd, opt)
        if cid == -1:
            return False, X, "embedding failed"
        try:
            AllChem.UFFOptimizeMolecule(rd, confId=cid, maxIters=1000)
        except Exception:
            pass
        P = rd.GetConformer(cid).GetPositions()
        if not np.isfinite(P).all():
            return False, X, "non-finite coordinates"
        return True, P, ""
    except (_Timeout, MemoryError):
        raise
    except Exception as e:
        return False, X, f"{type(e).__name__}: {str(e)[:80]}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    d = np.load(a.inp, allow_pickle=False)   # each d[...] access re-reads the whole array: read every array once
    keys, n, Zall, Xall = d["key"], d["n"], d["z"], d["xyz"]; off = np.concatenate([[0], np.cumsum(n)])
    jobs = [(Zall[off[i]:off[i + 1]], Xall[off[i]:off[i + 1]], a.seed + i) for i in range(len(keys))]
    ok, P, err = [], [], []
    # chunks via apply_async + get(timeout): a worker killed inside C++ (out of memory) loses only its chunk, which is
    # marked failed, instead of hanging the whole run (Pool.imap would wait for it forever)
    import multiprocessing.pool
    CH = 8; chunks = [jobs[i:i + CH] for i in range(0, len(jobs), CH)]; tch = int(__import__("os").environ.get("RDK_TMAX", "60")) * CH + 60
    with mp.get_context("fork").Pool(a.workers, initializer=_limits, maxtasksperchild=500) as p:
        futs = [p.apply_async(conf_chunk, (c,)) for c in chunks]; lost = 0
        for ci, (f, c) in enumerate(zip(futs, chunks)):
            try:
                res = f.get(timeout=tch)
            except multiprocessing.TimeoutError:
                res = [(False, x[1], "worker lost") for x in c]; lost += 1
            for o, x, e in res:
                ok.append(o); P.append(np.asarray(x, float)); err.append(e)
            if (ci * CH) % 20000 < CH:
                print(f"  {ci * CH}/{len(jobs)} {time.time() - t0:.0f}s (lost chunks {lost})", flush=True)
        p.terminate()
    ok = np.array(ok)
    from collections import Counter
    print(f"{ok.sum()} of {len(ok)} linkers embedded ({100 * ok.mean():.2f}%); failures: {Counter(e for e in err if e).most_common(5)} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(a.out, key=keys, ok=ok, n=n, z=Zall, xyz=np.concatenate(P), err=np.array(err))


if __name__ == "__main__":
    main()
