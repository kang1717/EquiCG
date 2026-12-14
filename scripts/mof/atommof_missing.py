"""Why are AtomMOF (arXiv 2602.07351) BW-DB test structures missing from our decomposed MOFFlow test split?
Reads the AtomMOF LMDB with the RESTRICTED unpickler of scripts/atommof_testset.py (no code of the download can run).
For every AtomMOF test structure without an exact fingerprint match in our test file: is there a structure with the same
atom count + composition in our test / val / train files (and how different are cell lengths / volume)?
usage: python -I scripts/atommof_missing.py <lmdb> <pylib with lmdb> <out.json> <test.pt> <val.pt> <train.pt>"""
import sys, io, pickle, json, collections
sys.path.insert(0, sys.argv[2]); import lmdb, numpy as np, torch

class Stub:
    def __init__(self, *a, **k): self.__dict__.update(k)
    def __setstate__(self, s):
        self.__dict__.update(s if isinstance(s, dict) else (s[0] or {}) if isinstance(s, tuple) else {})
class Structure(Stub): pass
class Block(Stub): pass
OK = {("src.data.types", "Structure"): Structure, ("src.data.types", "Block"): Block}
NP = {("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}
class RU(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in OK: return OK[(m, n)]
        if (m, n) in NP:
            import numpy, numpy._core.multiarray as ma
            return {"_reconstruct": ma._reconstruct, "ndarray": numpy.ndarray, "dtype": numpy.dtype}[n]
        if m == "builtins" and n in ("dict", "list", "tuple", "str", "int", "float"): return getattr(__import__("builtins"), n)
        if m == "src.data.types": return type(n, (Stub,), {})
        raise pickle.UnpicklingError(f"blocked {m}.{n}")

def comp(z): return (len(z), tuple(sorted(collections.Counter(int(x) for x in z).items())))
def geo(cell): return np.sort(np.linalg.norm(cell, axis=1)), abs(np.linalg.det(cell))
def fp(z, cell):
    L, V = geo(cell); return comp(z) + (tuple(int(round(x * 100)) for x in L), int(round(V)))

env = lmdb.open(sys.argv[1], subdir=False, readonly=True, lock=False); A = {}; first = None
with env.begin() as t:
    for k, v in t.cursor():
        d = RU(io.BytesIO(v)).load().__dict__
        if first is None:
            first = True
            print("entry fields:", {a: (tuple(getattr(b, "shape", ())) or (b if isinstance(b, (str, int, float)) else type(b).__name__)) for a, b in d.items()})
            print("block fields:", {a: (tuple(getattr(b, "shape", ())) or (b if isinstance(b, (str, int, float)) else type(b).__name__)) for a, b in d["blocks"][0].__dict__.items()})
        z = np.concatenate([np.asarray(b.atomic_numbers) for b in d["blocks"]]); cell = np.asarray(d["cell"], float).reshape(3, 3)
        A[int(k)] = (z, cell, len(d["blocks"]), {a: b for a, b in d.items() if isinstance(b, (str, int))})
print("AtomMOF test structures:", len(A), flush=True)

def ours(p):
    C = torch.load(p, weights_only=False); meta = C.get("meta", {}); C = C["crystals"]; F, G = collections.defaultdict(list), collections.defaultdict(list)
    for i, c in enumerate(C):
        z = np.concatenate([np.asarray(c["types"][int(m)]["z"]) for m in c["mtype"]]); cell = np.asarray(c["cell"], float).reshape(3, 3)
        F[fp(z, cell)].append(i); G[comp(z)].append(geo(cell))
    print(f"{p}: {len(C)} crystals; meta keys {list(meta)[:12]}", flush=True)
    for k in ("dropped", "n_dropped", "reasons", "drop"):
        if k in meta: print("   meta", k, str(meta[k])[:600])
    return F, G
names = ["test", "val", "train"]; res = {}
F, G = ours(sys.argv[4]); miss = [k for k, (z, cell, nb, info) in A.items() if fp(z, cell) not in F]
print(f"exact fingerprint match in our test file: {len(A) - len(miss)}; missing: {len(miss)}", flush=True)
na = np.array([len(A[k][0]) for k in miss]); nall = np.array([len(v[0]) for v in A.values()])
print(f"atoms: missing median {int(np.median(na))}, 10-90% {np.percentile(na, [10, 90]).astype(int).tolist()}, max {na.max()} | all: median {int(np.median(nall))}, 10-90% {np.percentile(nall, [10, 90]).astype(int).tolist()}, max {nall.max()}")
nbm = np.array([A[k][2] for k in miss]); nba = np.array([v[2] for v in A.values()])
print(f"AtomMOF blocks per structure: missing median {int(np.median(nbm))} max {nbm.max()} | all median {int(np.median(nba))} max {nba.max()}")
left = set(miss)
for n, p in zip(names, sys.argv[4:7]):
    if n != "test": F, G = ours(p)
    exact, near, same = [], [], []
    for k in sorted(left):
        z, cell, nb, info = A[k]
        if n != "test" and fp(z, cell) in F: exact.append(k); continue
        g = G.get(comp(z))
        if g:
            L, V = geo(cell); dv = min(abs(V2 / V - 1) for L2, V2 in g); dl = min(float(np.abs(L2 - L).max()) for L2, V2 in g)
            (near if (dv < 0.01 and dl < 0.1) else same).append((k, round(dv, 4), round(dl, 3)))
    print(f"{n}: of {len(left)} missing: exact fingerprint {len(exact)}; same composition and near-equal cell (dV<1%, dL<0.1 A) {len(near)}; "
          f"same composition, different cell {len(same)}; examples near {near[:5]} same {same[:5]}", flush=True)
    res[n] = dict(exact=exact, near=near, same=same); left -= set(exact) | {k for k, _, _ in near}
    del F, G
print(f"not found anywhere (exact or near): {len(left)}; info of the first: {[A[k][3] for k in sorted(left)[:3]]}")
na = np.array([len(A[k][0]) for k in left]) if left else np.zeros(1)
print(f"atoms of those: median {int(np.median(na))}, max {int(na.max())}; > 500 atoms: {int((na > 500).sum())}; > 1000: {int((na > 1000).sum())}")
res["missing"] = miss; res["not_found"] = sorted(left); json.dump(res, open(sys.argv[3], "w"))
