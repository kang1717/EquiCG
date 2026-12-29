"""Energy / force errors of a trained checkpoint on a cache (scripts/extxyz_to_cache.py output).
  python scripts/mlip/evaluate.py --ckpt checkpoints/mlip/rdx.pt --cache data/rdx/val.pt [--out eval_val.json]
Reports MAE and RMSE of the energy per atom (meV/atom) and of the force components (meV/A), overall and per frame size.
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
from torch.utils.data import DataLoader
from equicg.data import load_cache, CGDataset, collate, move_to
from equicg.io import build_mlip, mlip_meta


def build_model(ck, cache, dev, tp_backend=None):
    """CGModel of a checkpoint (equicg.io.build_mlip). cache: training cache, its path, or None (released
    checkpoints carry the needed part of the training cache in ck["meta"])."""
    m, a, _ = build_mlip(ck, cache, dev, tp_backend=tp_backend)
    return m, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--train_cache", default=None, help="cache whose element references the model was trained with "
                    "(default: ck['meta'] of a released checkpoint, else <dir of --cache>/train.pt)")
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--out", default=None)
    ap.add_argument("--tp_backend", default=None, choices=["flash", "luna", "oeq", "e3nn"], help="override the backend (identical results)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    if a.train_cache is None and "meta" not in ck:
        a.train_cache = os.path.join(os.path.dirname(a.cache), "train.pt")
    model, ar, meta = build_mlip(ck, a.train_cache, dev, tp_backend=a.tp_backend)
    c = load_cache(a.cache); c["ref_energy"] = meta["ref_energy"]
    ds = CGDataset(c, split=None, r_intra=ar["r_intra"], r_inter=ar["r_inter"], r_contact=ar.get("r_contact", 0.0))
    dl = DataLoader(ds, batch_size=a.bs, shuffle=False, collate_fn=collate, num_workers=4)
    eE, nA, eF, sizes = [], [], [], []
    for b in dl:
        b = move_to(b, dev)
        e, f = model(b, forces=True)
        eE.append((e.detach() - b["energy"].to(e.dtype)).cpu().numpy()); nA.append(b["natoms"].cpu().numpy())
        eF.append((f.detach() - b["forces"]).cpu().numpy())
        # per-atom crystal index for per-size statistics
        sizes.append(np.repeat(b["natoms"].cpu().numpy(), b["natoms"].cpu().numpy()))
    eE = np.concatenate(eE); nA = np.concatenate(nA); eF = np.concatenate(eF); sz = np.concatenate(sizes)
    pa = eE / nA
    res = dict(ckpt=a.ckpt, cache=a.cache, n_frames=len(pa), epoch=ck.get("epoch"),
               E_MAE_meV_atom=float(np.abs(pa).mean() * 1000), E_RMSE_meV_atom=float(np.sqrt((pa ** 2).mean()) * 1000),
               F_MAE_meV_A=float(np.abs(eF).mean() * 1000), F_RMSE_meV_A=float(np.sqrt((eF ** 2).mean()) * 1000), by_size={})
    for n in np.unique(nA):
        k = nA == n; ka = sz == n
        res["by_size"][int(n)] = dict(frames=int(k.sum()), E_MAE_meV_atom=float(np.abs(pa[k]).mean() * 1000),
                                      F_MAE_meV_A=float(np.abs(eF[ka]).mean() * 1000))
    print(json.dumps(res, indent=1))
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
