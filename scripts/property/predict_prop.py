"""Predictions of a property model (a released checkpoint, checkpoints/property/<task>.pt, or a best.pt written by
train_prop.py) for the crystals of a cache written by prop_build.py.
  python scripts/property/predict_prop.py --ckpt checkpoints/property/LE_T2A.pt --cache data/prop/LE_T2A/cache.pt \
      --split test --out LE_T2A_test.csv
Writes id,prediction,label and prints the MAE and R^2 (if the cache has labels).
"""
import argparse, os, sys
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
from equicg.data import CGDataset, collate, move_to
from equicg.model import CGModel

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--split", default="test", help="train, val, test, or all")
ap.add_argument("--bs", type=int, default=12); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--tp_backend", default="flash", choices=["flash", "luna"], help="GPU kernels: FlashTP or LunaTP (identical results)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); ar = ck["args"]
cache = torch.load(a.cache, weights_only=False)
elements = ck.get("elements", cache["elements"])
assert list(elements) == list(cache["elements"]) or "elements" in ck, "element list of the cache differs from the model's"
model = CGModel(elements, {}, 1.0, C=ar["C"], lmax=ar["lmax"], n_intra=ar["n_intra"], n_inter=ar["n_inter"],
                r_intra=ar["r_intra"], r_inter=ar["r_inter"], r_contact=ar["r_contact"], n_contact=ar["n_contact"],
                geo_eps=0.1, geo_attn=True, geo_iters=1, geo_scaled=True, atom_energy=False, readout="mean").to(dev)
model.load_state_dict(ck["model"]); model.eval()
if a.tp_backend == "luna":
    from equicg import luna_all
    print("LunaTP:", luna_all.convert(model), flush=True)
ds = CGDataset(cache, split=None if a.split == "all" else a.split, r_intra=ar["r_intra"], r_inter=ar["r_inter"], r_contact=ar["r_contact"])
P, Y = [], []
with torch.no_grad():
    for b in DataLoader(ds, batch_size=a.bs, shuffle=False, collate_fn=collate, num_workers=a.workers):
        b = move_to(b, dev)
        P.append((ck["label_mean"] + ck["label_std"] * model(b).double()).cpu()); Y.append(b["energy"].double().cpu())
p, y = torch.cat(P).numpy(), torch.cat(Y).numpy()
with open(a.out, "w") as f:
    f.write("id,prediction,label\n")
    for c, pp, yy in zip(ds.crystals, p, y):
        f.write(f"{c.get('refcode', '')},{pp:.6f},{yy:.6f}\n")
print(f"{len(p)} crystals: MAE {np.abs(p - y).mean():.4f}, R^2 {1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum():.4f} -> {a.out}")
