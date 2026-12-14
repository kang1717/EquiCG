"""Identify the AtomMOF (arXiv 2602.07351) BW-DB test structures among our decomposed MOFFlow-split sets.
The AtomMOF LMDB is read with a RESTRICTED unpickler (only numpy arrays + two plain stub classes are allowed; anything
else raises), so no code from the downloaded file can run. Fingerprint: atom count, composition, sorted cell lengths
(0.01 A) and volume. usage: python -I scripts/atommof_testset.py <lmdb> <pylib with lmdb> <out.json> <ours.pt> [<ours.pt> ...]"""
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
        if m == "src.data.types": return type(n, (Stub,), {})          # enums / small containers of that module: inert stubs
        raise pickle.UnpicklingError(f"blocked {m}.{n}")

def fp(z, cell):
    L = np.sort(np.linalg.norm(cell, axis=1)); c = collections.Counter(int(x) for x in z)
    return (len(z), tuple(sorted(c.items())), tuple(int(round(x * 100)) for x in L), int(round(abs(np.linalg.det(cell)))))

env = lmdb.open(sys.argv[1], subdir=False, readonly=True, lock=False); A = {}
with env.begin() as t:
    for k, v in t.cursor():
        s = RU(io.BytesIO(v)).load(); d = s.__dict__
        if not A: print("fields:", {a: (getattr(b, "shape", None) or type(b).__name__) for a, b in d.items()}, "| block:", list(d["blocks"][0].__dict__))
        z = np.concatenate([np.asarray(b.atomic_numbers) for b in d["blocks"]])
        cell = np.asarray(d["cell"], float).reshape(3, 3)
        A[int(k)] = fp(z, cell)
print("AtomMOF test structures:", len(A), "| distinct fingerprints:", len(set(A.values())), "| atoms: median", int(np.median([f[0] for f in A.values()])), "max", max(f[0] for f in A.values()))
out = {}
for p in sys.argv[4:]:
    C = torch.load(p, weights_only=False)["crystals"]
    if p == sys.argv[4]: print("our crystal fields:", list(C[0].keys()) if isinstance(C[0], dict) else type(C[0]))
    F = collections.defaultdict(list)
    for i, c in enumerate(C):
        z = np.concatenate([np.asarray(c["types"][int(m)]["z"]) for m in c["mtype"]]); cell = np.asarray(c["cell"], float).reshape(3, 3)
        F[fp(np.asarray(z), cell)].append(i)
    hit = {k: F[f] for k, f in A.items() if f in F}
    print(f"{p}: {len(C)} crystals; AtomMOF test structures found here: {len(hit)} ({sum(len(v) > 1 for v in hit.values())} ambiguous)")
    out[p] = hit
json.dump(out, open(sys.argv[3], "w"))
