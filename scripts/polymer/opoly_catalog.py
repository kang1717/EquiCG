"""Learn a repeat-unit catalogue from the whole MD cells (source .../unfragmented/...) of all OPoly26 shards.
One frame per MD system (frames share atoms and order), detect_monomers with k = number of monomer IDs in the name,
no small-grain merging. A word (sequence of backbone letters, canonical direction) is kept when it was found in at least
--min_systems different MD systems, or in a homopolymer (k = 1) system.
usage: opoly_catalog.py OUT.json SHARD.aselmdb [SHARD ...]      (NCPUS processes, one shard each)
OUT: {"words": [[letters...], ...], "info": [{count, systems, homopolymer, libs, formulas}, ...]}"""
import sys, os, re, json, time, collections, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

PAT = re.compile(r"^(?P<sys>.*_frame_?[A-Za-z]*\d*)_(?P<frame>\d+(?:\.\d+ps)?)_(?P<rest>.*?)_?(?P<q>-?\d+)_(?P<s>\d+)$")
LIBS = ["Traditional", "Fluoro", "Optical", "Electrolyte", "CHAOS", "Peptoid"]


def one_shard(path):
    from fairchem.core.datasets import AseDBDataset
    from opoly_monomers import detect_monomers
    ds = AseDBDataset({"src": path}); seen = set(); out = []; t0 = time.time()
    for i in range(len(ds)):
        at = ds.get_atoms(i); src = at.info["source"]
        if "/unfragmented/" not in src: continue
        leaf = src.replace("/orca.tar.zst", "").split("/")[-1]; m = PAT.match(leaf)
        key = (m["sys"] + "|" + m["rest"]) if m else leaf
        if key in seen: continue
        seen.add(key)
        homo = bool(re.search(r"(?:^|_)(?:B_)?monomer\w?\d+_", leaf)) and "omopolymer" in leaf
        mm = re.search(r"copolymer_((?:[AB]?\d+_)+)", leaf)
        k = 1 if homo else (len(set(t for t in mm.group(1).strip("_").split("_") if t)) if mm else 1)
        if "eptoid" in leaf: continue                      # peptoids use the amide rule, no catalogue needed
        lab, units, _ = detect_monomers(at.numbers, at.positions, k, min_grain=0)
        lib = next((l for l in LIBS if l.lower() in leaf.lower()), "other")
        for u in units:
            if u["kind"] == "repeat":
                out.append(dict(word=list(u["word"]), sys=key, homo=homo, lib=lib, formula=at[u["atoms"]].get_chemical_formula()))
    print(f"  {os.path.basename(path)}: {len(seen)} MD systems, {len(out)} repeat units, {time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    out_path, shards = sys.argv[1], sys.argv[2:]
    min_systems = int(os.environ.get("MIN_SYSTEMS", "2"))
    with mp.get_context("spawn").Pool(int(os.environ.get("NCPUS", "1"))) as pool:
        res = pool.map(one_shard, shards, chunksize=1)
    agg = {}
    for r in res:
        for u in r:
            w = tuple(u["word"]); d = agg.setdefault(w, dict(count=0, systems=set(), homopolymer=False, libs=set(), formulas=collections.Counter()))
            d["count"] += 1; d["systems"].add(u["sys"]); d["homopolymer"] |= u["homo"]; d["libs"].add(u["lib"]); d["formulas"][u["formula"]] += 1
    keep = [(w, d) for w, d in agg.items() if d["homopolymer"] or len(d["systems"]) >= min_systems]
    json.dump(dict(words=[list(w) for w, _ in keep],
                   info=[dict(count=d["count"], systems=len(d["systems"]), homopolymer=d["homopolymer"], libs=sorted(d["libs"]),
                              formulas=d["formulas"].most_common(3)) for _, d in keep]), open(out_path, "w"))
    print(f"catalogue: {len(agg)} distinct words, kept {len(keep)} (homopolymer or >= {min_systems} systems) -> {out_path}", flush=True)
