"""Energy / force errors per OPoly26 polymer category (as Table 3 = energy, Table 9 = force of arXiv:2512.23117) on the
full neutral-singlet OPoly26 validation split (scripts/polymer/build_opoly_val_eval.py), for EquiCG checkpoints.
  E MAE  : total energy, meV (paper's metric); also per atom (meV/atom)
  F MAE  : per force component, meV/A (paper's metric), averaged over all atoms of the category
CG models trained on re-split grains (opoly26_mlip_split) are evaluated on val_eval_split.pt, others on val_eval_orig.pt
(--split_for label,...; the released model was trained on the re-split grains).
  python scripts/polymer/eval_opoly_categories.py --models EquiCG=checkpoints/mlip/opoly26.pt --data data/opoly26_mlip/val_eval
Output: <out>/<label>.json (per category sums) and <out>/table.md (all models in --out)
"""
import argparse, collections, glob, json, os, sys, time, warnings
import numpy as np, torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
CATS = ["High Entropy Copolymers", "Alt. Copolymers", "Lipids", "Peptoids", "Reactivity", "Homopolymers",
        "Solvated Polymers", "Ion-Inserted Polymers"]
SHORT = ["High Ent.", "Alt.", "Lipids", "Peptoids", "Reactivity", "Homo", "Solvated", "Ion-Ins."]
PAPER = {  # Table 3 (energy, meV) and Table 9 (force, meV/A), composition TEST split
    "OPoly26 Only (paper)": ([7.3, 6.7, 20.4, 7.4, 122.7, 5.9, 8.9, 59.6], [2.8, 2.6, 2.7, 2.6, 21.3, 2.4, 2.2, 5.6]),
    "UMA-s-1p2 (paper)": ([9.1, 8.8, 11.1, 8.8, 134.9, 8.2, 9.7, 29.3], [3.0, 2.8, 2.4, 2.9, 20.6, 2.6, 2.3, 4.5]),
}


class Acc:
    def __init__(self):
        self.d = {k: dict(n=0, atoms=0, e_abs=0.0, e_abs_pa=0.0, f_abs=0.0) for k in CATS + ["All", "w/o ions", "w/ ions"]}

    def add(self, cats, e_err, natoms, f_abs_sum):
        for c, de, na, fa in zip(cats, e_err, natoms, f_abs_sum):
            for k in (c, "All", "w/ ions" if c == "Ion-Inserted Polymers" else "w/o ions"):
                s = self.d[k]; s["n"] += 1; s["atoms"] += int(na)
                s["e_abs"] += float(abs(de)); s["e_abs_pa"] += float(abs(de)) / int(na); s["f_abs"] += float(fa)


def eval_cg(path, frames, dev, bs, workers, train_cache=None):
    from equicg.data import build_graph, collate, move_to, _to_torch_crystal
    from equicg.io import build_mlip
    m, a, meta = build_mlip(path, train_cache, dev)
    ref = torch.zeros(max(meta["elements"]) + 1, dtype=torch.float64)
    for z, e in meta["ref_energy"].items():
        ref[int(z)] = e
    ri, re_, rc = a["r_intra"], a["r_inter"], a.get("r_contact", 0.0)

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(frames)
        def __getitem__(self, i):
            c = frames[i]; t = _to_torch_crystal(c); t["forces"] = torch.as_tensor(c["forces"], dtype=torch.float32)
            g = build_graph(t, ref, ri, re_, rc); g["forces"] = t["forces"]; g["_i"] = i
            return g

    def coll(s):
        b = collate(s); b["_i"] = [x["_i"] for x in s]; return b
    acc = Acc()
    for b in torch.utils.data.DataLoader(DS(), batch_size=bs, collate_fn=coll, num_workers=workers):
        idx = b.pop("_i"); b = move_to(b, dev)
        e, f = m(b, forces=True)
        de = (e.detach().double() - b["energy"]).cpu().numpy()
        fa = (f.detach() - b["forces"]).abs().sum(1)
        nat = b["natoms"]
        fs = torch.zeros(len(idx), device=dev).index_add_(0, torch.repeat_interleave(torch.arange(len(idx), device=dev), nat), fa)
        acc.add([frames[i]["category"] for i in idx], de, nat.cpu().numpy(), fs.cpu().numpy())
    return acc


def table(out):
    res = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "*.json")))}
    if not res: return
    any_ = next(iter(res.values()))
    L = ["Energy MAE, total (meV) - as Table 3", "",
         "| Model | " + " | ".join(SHORT) + " | All | w/o ions | w/ ions |", "|---" * (len(SHORT) + 4) + "|",
         "| N evaluated (val, neutral singlet) | " + " | ".join(f"{any_[k]['n']:,}" for k in CATS + ['All', 'w/o ions', 'w/ ions']) + " |"]
    for lab, d in PAPER.items():
        L.append(f"| {lab} | " + " | ".join(f"{v}" for v in d[0]) + " | | | |")
    for lab, r in res.items():
        L.append(f"| {lab} | " + " | ".join(f"{r[k]['e_abs'] / max(r[k]['n'], 1) * 1000:.1f}" for k in CATS + ['All', 'w/o ions', 'w/ ions']) + " |")
    L += ["", "Energy MAE per atom (meV/atom)", "", "| Model | " + " | ".join(SHORT) + " | All | w/o ions | w/ ions |",
          "|---" * (len(SHORT) + 4) + "|"]
    for lab, r in res.items():
        L.append(f"| {lab} | " + " | ".join(f"{r[k]['e_abs_pa'] / max(r[k]['n'], 1) * 1000:.2f}" for k in CATS + ['All', 'w/o ions', 'w/ ions']) + " |")
    L += ["", "Force MAE (meV/A, per component) - as Table 9", "", "| Model | " + " | ".join(SHORT) + " | All | w/o ions | w/ ions |",
          "|---" * (len(SHORT) + 4) + "|"]
    for lab, d in PAPER.items():
        L.append(f"| {lab} | " + " | ".join(f"{v}" for v in d[1]) + " | | | |")
    for lab, r in res.items():
        L.append(f"| {lab} | " + " | ".join(f"{r[k]['f_abs'] / max(3 * r[k]['atoms'], 1) * 1000:.1f}" for k in CATS + ['All', 'w/o ions', 'w/ ions']) + " |")
    open(os.path.join(out, "table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="label=path,... (EquiCG checkpoints)")
    ap.add_argument("--split_for", default="EquiCG", help="labels evaluated on the re-split-grain frames")
    ap.add_argument("--data", default="opoly26_mlip/val_eval")
    ap.add_argument("--train_cache", default=None, help="training cache of a checkpoint without meta data (not needed for "
                    "the released checkpoint)")
    ap.add_argument("--out", default="runs/opoly_val_categories")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = "cuda"
    cache = {}
    for spec in a.models.split(","):
        lab, path = spec.split("=", 1)
        kind = "split" if lab in a.split_for.split(",") else "orig"
        if kind not in cache:
            fr = torch.load(os.path.join(a.data, f"val_eval_{kind}.pt"), weights_only=False)["crystals"]
            cache[kind] = fr[:a.limit] if a.limit else fr
        frames = cache[kind]; t0 = time.time()
        acc = eval_cg(path, frames, dev, a.bs, a.workers, a.train_cache)
        json.dump(dict(acc.d, _path=path, _frames=kind), open(os.path.join(a.out, f"{lab}.json"), "w"), indent=1)
        print(f"{lab}: {len(frames)} frames ({kind}) in {(time.time() - t0) / 60:.1f} min", flush=True)
        torch.cuda.empty_cache()
    table(a.out)
    print("EVAL_DONE")


if __name__ == "__main__":
    main()
