"""Per-category evaluation set from the FULL OPoly26 validation split (as Table 3 / Table 9 of arXiv:2512.23117, which
use the unreleased composition test split; the val split is split by composition the same way).

Category from the official aselmdb `source` path (data/opoly26_official/extract/val):
  fragmented/random_copolymers, fragmented/overflow CHAOS_*          -> High Entropy Copolymers
  fragmented/{trad,nontrad}_copolymers, overflow (2-monomer), unfragmented/copolymers -> Alt. Copolymers
  fragmented/lipids -> Lipids | fragmented/peptoids -> Peptoids | reactivity -> Reactivity
  fragmented/homopolymers -> Homopolymers | fragmented/solvated -> Solvated Polymers
  fragmented/ion_inserted, charged*  -> Ion-Inserted Polymers
Frames: our neutral-singlet val cache (opoly26_mlip/val/chunks, monomer-aware grains; charge/spin != 0/1 frames are
excluded because neither the CG model nor SevenNet has a charge/spin input), joined by sid with the official DFT
forces + category. Writes  <out>/val_eval_orig.pt  (original grains)  and  <out>/val_eval_split.pt  (grains re-split
with scripts/resplit_grains.py, for the *_split CG models), plus <out>/val_categories.json (all 201,865 frames).
  python scripts/build_opoly_val_eval.py --nproc 8      (env cg_uma: needs fairchem for the aselmdb reader)
"""
import argparse, collections, glob, json, os, sys
from multiprocessing import Pool
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CATS = ["High Entropy Copolymers", "Alt. Copolymers", "Lipids", "Peptoids", "Reactivity", "Homopolymers",
        "Solvated Polymers", "Ion-Inserted Polymers"]
PAPER_N = [115866, 36592, 8676, 47595, 18462, 5702, 8878, 6620]


def category(source):
    p = source.split("/")
    top, sub = p[1], (p[2] if len(p) > 2 else "")
    name = p[-2] if len(p) > 3 else ""
    if top == "reactivity": return "Reactivity"
    if top.startswith("charged"): return "Ion-Inserted Polymers"
    if top == "unfragmented": return "Alt. Copolymers"
    m = {"random_copolymers": "High Entropy Copolymers", "trad_copolymers": "Alt. Copolymers",
         "nontrad_copolymers": "Alt. Copolymers", "lipids": "Lipids", "peptoids": "Peptoids",
         "homopolymers": "Homopolymers", "solvated": "Solvated Polymers", "ion_inserted": "Ion-Inserted Polymers"}
    if sub in m: return m[sub]
    if sub == "overflow":
        return "High Entropy Copolymers" if name.startswith("CHAOS_polymers") else "Alt. Copolymers"
    raise ValueError(f"unmapped source {source}")


def _resplit(frames):
    import resplit_grains as R
    st = R.process(frames)
    return frames, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default="data/opoly26_official/extract/val")
    ap.add_argument("--cache", default="opoly26_mlip/val/chunks")
    ap.add_argument("--out", default="opoly26_mlip/val_eval")
    ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from fairchem.core.datasets import AseDBDataset
    ds = AseDBDataset(config=dict(src=os.path.abspath(a.official)))
    info = {}
    allc = collections.Counter(); neut = collections.Counter()
    for i in range(len(ds)):
        at = ds.get_atoms(i); q = at.info
        cat = category(q["source"]); allc[cat] += 1
        ns = (q["charge"], q["spin"]) == (0, 1); neut[cat] += ns
        if ns:
            info[int(q["sid"])] = (cat, at.get_forces().astype(np.float32), at.get_atomic_numbers(), at.get_positions())
        if i % 20000 == 0: print(f"official {i}/{len(ds)}", flush=True)
    json.dump(dict(all=allc, neutral_singlet=neut), open(os.path.join(a.out, "val_categories.json"), "w"), indent=1)
    frames, miss, bad = [], 0, 0
    for f in sorted(glob.glob(os.path.join(a.cache, "*.pt"))):
        for c in torch.load(f, weights_only=False):
            r = info.get(int(c["sid"]))
            if r is None: miss += 1; continue
            cat, fz, z, pos = r
            if not (np.array_equal(np.asarray(c["z"]), z) and np.abs(np.asarray(c["pos"], np.float64) - pos).max() < 1e-3):
                bad += 1; continue
            frames.append(dict(c, forces=fz, category=cat))
    print(f"joined {len(frames)} frames (missing sid {miss}, atom mismatch {bad})", flush=True)
    cnt = collections.Counter(c["category"] for c in frames)
    for k, n in zip(CATS, PAPER_N):
        print(f"  {k:26s} val all {allc[k]:7d}  neutral-singlet {neut[k]:7d}  evaluated {cnt[k]:7d}  (paper test N {n})")
    torch.save(dict(crystals=frames, categories=CATS), os.path.join(a.out, "val_eval_orig.pt"))
    import copy
    parts = [copy.deepcopy(frames[i::a.nproc]) for i in range(a.nproc)]
    with Pool(a.nproc) as p:
        res = p.map(_resplit, parts)
    split = [None] * len(frames)
    for i, (fr, st) in enumerate(res):
        split[i::a.nproc] = fr
        print(f"  resplit part {i}: changed {st['changed']}/{st['frames']} unresolved {st['unresolved']}", flush=True)
    torch.save(dict(crystals=split, categories=CATS), os.path.join(a.out, "val_eval_split.pt"))
    print("BUILD_DONE")


if __name__ == "__main__":
    main()
