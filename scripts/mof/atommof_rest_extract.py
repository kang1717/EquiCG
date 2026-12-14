"""AtomMOF (arXiv 2602.07351) BW-DB test set -> (1) map of every test structure to our decomposed MOFFlow test file
(exact fingerprint, or same composition with near-equal cell: dV < 1 %, sorted cell lengths within 0.1 A), (2) the atoms
of the structures that are not in our file, as plain arrays (npz, no pickle).  The LMDB is read with the RESTRICTED
unpickler of scripts/atommof_testset.py (no code of the download can run).
usage: python -I scripts/atommof_rest_extract.py <lmdb> <pylib with lmdb> <ours test.pt> <map.json> <rest.npz>"""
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

C = torch.load(sys.argv[3], weights_only=False)["crystals"]; F, G = collections.defaultdict(list), collections.defaultdict(list)
for i, c in enumerate(C):
    z = np.concatenate([np.asarray(c["types"][int(m)]["z"]) for m in c["mtype"]]); cell = np.asarray(c["cell"], float).reshape(3, 3)
    F[fp(z, cell)].append(i); G[comp(z)].append((i,) + geo(cell))
del C
env = lmdb.open(sys.argv[1], subdir=False, readonly=True, lock=False); M = {}; rest = []; cnt = collections.Counter()
with env.begin() as t:
    for k, v in t.cursor():
        d = RU(io.BytesIO(v)).load().__dict__
        z = np.concatenate([np.asarray(b.atomic_numbers) for b in d["blocks"]]).astype(np.int16)
        # ground-truth positions = the structure's cart_coords, in the order of the concatenated blocks (AtomMOF src/data/types.py);
        # a block's own cart_coords are its input conformer in a local frame, not the crystal positions
        X = np.asarray(d["cart_coords"], float).reshape(-1, 3); cell = np.asarray(d["cell"], float).reshape(3, 3)
        assert len(z) == len(X)
        f = fp(z, cell)
        if f in F:
            M[int(k)] = dict(how="exact", i=F[f][0], n_same=len(F[f])); cnt["exact"] += 1; continue
        L, V = geo(cell); near = [i for i, L2, V2 in G.get(comp(z), []) if abs(V2 / V - 1) < 0.01 and np.abs(L2 - L).max() < 0.1]
        if near:
            M[int(k)] = dict(how="near", i=near[0], n_same=len(near)); cnt["near"] += 1; continue
        M[int(k)] = dict(how="new", j=len(rest)); cnt["new"] += 1; rest.append((int(k), z, X, cell))
print(f"AtomMOF test structures {len(M)}: {dict(cnt)}; distinct structures of our file used: {len({m['i'] for m in M.values() if 'i' in m})}")
json.dump(M, open(sys.argv[4], "w"))
np.savez(sys.argv[5], key=np.array([r[0] for r in rest]), n=np.array([len(r[1]) for r in rest]), z=np.concatenate([r[1] for r in rest]),
         pos=np.concatenate([r[2] for r in rest]), cell=np.stack([r[3] for r in rest]))
print(f"atoms of {len(rest)} structures -> {sys.argv[5]}")
