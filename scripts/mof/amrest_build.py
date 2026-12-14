"""Decompose the AtomMOF test structures that are not in our MOFFlow test file (scripts/atommof_rest_extract.py npz) with
our block rules (scripts/build_mof_rigid.py, --db mofflow settings: rods cut into repeat units, blocks > 15 A cut).
Reasons for dropping are reported with the standard limits (20 blocks, 200 atoms per block) and the structures are built
with --max_blocks relaxed.   usage: NCPUS=8 python scripts/amrest_build.py <rest.npz> <ours test.pt (meta)> <out.pt> [max_blocks]"""
import sys, os, time, types, collections, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
import build_mof_rigid as B
d = np.load(sys.argv[1]); off = np.concatenate([[0], np.cumsum(d["n"])]); t0 = time.time()
it = [(f"atommof_test_{int(k)}", (d["z"][off[i]:off[i + 1]].astype(int), d["pos"][off[i]:off[i + 1]].astype(float), d["cell"][i].astype(float)), 0.0) for i, k in enumerate(d["key"])]
mb = int(sys.argv[4]) if len(sys.argv) > 4 else 100
for max_blocks in (20, mb):
    a = types.SimpleNamespace(db="mofflow", max_atoms=0, max_blocks=max_blocks, max_block_atoms=200, type_tol=0.3, split_rods=1, max_len=15.0)
    good, why = B.build_all(a, it, t0)
    print(f"max_blocks {max_blocks}: {len(it)} structures, {len(good)} kept; dropped: {dict(why)} ({time.time()-t0:.0f}s)", flush=True)
assert good, "nothing kept"
M = np.array([len(c["frac"]) for c in good]); na = np.array([c["natoms"] for c in good])
print(f"kept: blocks per cell median {int(np.median(M))}, max {M.max()}, > 20 blocks: {int((M > 20).sum())}; atoms median {int(np.median(na))} max {na.max()}")
print("fields:", list(good[0].keys()))
meta = torch.load(sys.argv[2], weights_only=False)["meta"]
torch.save(dict(crystals=good, meta=dict(meta, note="AtomMOF test structures absent from our MOFFlow test file", max_blocks=mb)), sys.argv[3])
print(f"saved {sys.argv[3]}: {len(good)} structures")
