"""Label monomers in one OPoly26 .aselmdb shard (scripts/opoly_monomers.py).
  unfragmented MD cells: frames of one MD system share atoms and atom order -> detect on the first frame seen,
                         copy the labels to the other frames (bond detection on a single frame avoids MD noise)
  fragmented / ions / charged / solvated: per structure, segmented against the learned catalogue (--catalog)
  lipids: head grain + (CH2)4 tail grains; peptoids: one residue per grain (backbone amide rule)
  reactivity (AFIR): per structure, on the reacted geometry (never copied from the parent frame)
  k (number of monomer types) from the source name; peptoids use the backbone amide rule
usage: opoly_label_shard.py SHARD.aselmdb OUT.npz [--n N --seed S]   (N > 0: random sample of N entries)
OUT: labels per entry (concatenated, with offsets), unit kinds, the source name and how the labels were obtained."""
import sys, os, re, json, time, argparse, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opoly_monomers import detect_monomers
from fairchem.core.datasets import AseDBDataset

ap = argparse.ArgumentParser(); ap.add_argument("shard"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--catalog", default="", help="catalogue json (opoly_catalog.py): fragments are segmented against it")
a = ap.parse_args()
PAT = re.compile(r"^(?P<sys>.*_frame_?[A-Za-z]*\d*)_(?P<frame>\d+(?:\.\d+ps)?)_(?P<rest>.*?)_?(?P<q>-?\d+)_(?P<s>\d+)$")


def meta(src):
    parts = src.replace("/orca.tar.zst", "").split("/"); leaf = parts[-1]; cat = parts[1]
    sub = parts[2] if len(parts) > 3 else ""
    if re.search(r"(?:^|_)(?:B_)?monomer\w?\d+_", leaf) and "omopolymer" in leaf: k = 1
    else:
        m = re.search(r"copolymer_((?:[AB]?\d+_)+)", leaf)
        k = len(set(t for t in m.group(1).strip("_").split("_") if t)) if m else 1
    rule = "amide" if "eptoid" in leaf else ("lipid" if sub == "lipids" else None)
    m = PAT.match(leaf)
    group = m["sys"] + "|" + (m["rest"] or "") if (cat == "unfragmented" and m) else None   # frames of one MD cell
    return dict(cat=cat, sub=sub, k=k, rule=rule, group=group, leaf=leaf)


ds = AseDBDataset({"src": a.shard})
CAT = {tuple(w) for w in json.load(open(a.catalog))["words"]} if a.catalog else None
idx = np.arange(len(ds))
if a.n:
    idx = np.sort(np.random.default_rng(a.seed).choice(len(ds), a.n, replace=False))
cache = {}                       # group -> (Z, labels, kinds) from the first frame
rows, labs, t0 = [], [], time.time()
for c, i in enumerate(idx):
    at = ds.get_atoms(int(i)); m = meta(at.info["source"]); how = "detected"
    if m["group"] and m["group"] in cache and np.array_equal(cache[m["group"]][0], at.numbers):
        _, lab, kinds = cache[m["group"]]; how = "copied"
    else:
        use_cat = CAT is not None and m["rule"] is None and m["cat"] not in ("unfragmented", "reactivity")
        try:
            lab, units, _ = detect_monomers(at.numbers, at.positions, m["k"], rule=m["rule"], dictionary=CAT if use_cat else None)
            how = "catalogue" if use_cat else "detected"
        except Exception as ex:                       # never lose a shard: fall back to one grain per connected piece
            import traceback, networkx as nx
            from opoly_monomers import bond_graph
            print(f"FALLBACK entry {int(i)} ({len(at)} atoms, rule {m['rule']}, catalogue {use_cat}): {type(ex).__name__}: {ex}\n"
                  + traceback.format_exc(limit=-3), flush=True)
            lab = np.zeros(len(at), int)
            for u, comp in enumerate(nx.connected_components(bond_graph(at.numbers, at.positions))): lab[list(comp)] = u
            units = [dict(kind="molecule")] * (lab.max() + 1); how = "fallback"
        kinds = [u["kind"] for u in units]
        if m["group"]: cache[m["group"]] = (at.numbers.copy(), lab, kinds)
    frac = collections.Counter(); sizes = []
    for u, kd in enumerate(kinds):
        n_u = int((lab == u).sum()); frac[kd] += n_u; sizes.append((kd, n_u))
    rows.append(dict(i=int(i), n=len(at), cat=m["cat"], sub=m["sub"], k=m["k"], how=how, nunits=len(kinds),
                     atoms_by_kind=dict(frac), grain_sizes=sizes,
                     source=at.info["source"]))
    labs.append(lab.astype(np.int16))
    if (c + 1) % 500 == 0: print(f"  {c+1}/{len(idx)} {time.time()-t0:.0f}s", flush=True)
off = np.cumsum([0] + [len(l) for l in labs])
np.savez_compressed(a.out, labels=np.concatenate(labs), offsets=off, entries=np.array([r["i"] for r in rows]))
json.dump(rows, open(os.path.splitext(a.out)[0] + "_rows.json", "w"))
print(f"done: {len(rows)} entries in {time.time()-t0:.0f}s -> {a.out}", flush=True)
