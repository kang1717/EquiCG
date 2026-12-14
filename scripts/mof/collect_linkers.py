"""Distinct LINKER identities of the train / val / test MOFs (2026-11-29, for RDKit linker templates as in AtomMOF:
every organic building block gets an RDKit conformer generated from its own bond graph, in every split).
Identity = (kind, formula, Weisfeiler-Lehman hash of the bond graph), as in scripts/build_block_library.py. One instance
per identity (its own geometry, used only for bond perception) is written to an npz (no pickles) for the RDKit step
(scripts/rdkit_linkers.py, run in envs/atommof).
  python scripts/collect_linkers.py --src data/mof_mf2/mofflow_train_rigid.pt data/mof_mf2/mofflow_val_rigid.pt \
      data/mof_mf2/mofflow_test_rigid_h.pt --out data/mof_lib2/linkers_in.npz"""
import os, sys, time, argparse
import multiprocessing as mp
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, HERE)
G = {}


def one(i):
    from build_block_library import _wl
    from equicg.mof_blocks import formula
    c = G["cr"][i]; out = []
    for t, ty in enumerate(c["types"]):
        kind = "/".join(sorted({c["kinds"][k] for k, mt in enumerate(c["mtype"]) if mt == t}))
        if kind != "linker":
            continue
        z = np.asarray(ty["z"]).astype(int); X = np.asarray(ty["xyz"], float)
        out.append(((kind, formula(z), _wl(z, X)), z, X))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NCPUS", 8)))
    a = ap.parse_args(); t0 = time.time(); seen = {}
    for s in a.src:
        cr = torch.load(s, weights_only=False)["crystals"]; G["cr"] = cr; n0 = len(seen)
        with mp.get_context("fork").Pool(a.workers) as p:
            for res in p.imap(one, range(len(cr)), chunksize=64):
                for key, z, X in res:
                    if key not in seen:
                        seen[key] = (z, X)
        print(f"{s}: {len(cr)} MOFs, {len(seen) - n0} new linker identities (total {len(seen)}) {time.time() - t0:.0f}s", flush=True)
        del cr
    keys = list(seen); z = [seen[k][0] for k in keys]; X = [seen[k][1] for k in keys]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, key=np.array(["|".join(k) for k in keys]), n=np.array([len(v) for v in z]), z=np.concatenate(z).astype(np.int64),
             xyz=np.concatenate(X).astype(np.float64))
    print(f"saved {len(keys)} linker identities -> {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
