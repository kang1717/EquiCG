"""Test set with LIBRARY block geometries: every cluster / linker of the selected test MOFs is replaced by the averaged
training-set template of its identity (data/mof_mf2/block_library.pt, scripts/build_block_library.py), so denoising
starts from training-derived block shapes, not from the target crystal's own block geometry.

Identity of a test block type = (kind, formula, bond-graph WL hash), as in the library. Template choice uses no target
information: the most common conformer template of that identity (most training blocks); if the identity is not in
the library, the most common template with the same kind and formula; else the MOF cannot be built from the library
and is left out (reported); free guest molecules / ions without a template keep their own geometry (counted). The original structure is kept as c["true"] (atoms, cell, block of each atom) and is the
reference in the evaluation (scripts/mof_eval.py uses it when present). Handedness is taken from the reference crystal:
for every block copy the template is aligned onto the copy's atoms; +1 if that is a rotation, -1 if it needs a mirror
image (the sampler's fixed handedness input, as in the other tests).
Block features and chirality flags of the templates are recomputed afterwards (build_7net_features.py, add_chirality.py).
usage: apply_library.py --sel <selection.json> --out <data file> --sel_out <selection.json> [--lib ...]"""
import os, sys, json, argparse, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True); ap.add_argument("--out", required=True); ap.add_argument("--sel_out", required=True)
    ap.add_argument("--lib", default="data/mof_mf2/block_library.pt")
    ap.add_argument("--rdkit", default="", help="npz of scripts/rdkit_linkers.py: linkers get the RDKit conformer of their identity (AtomMOF)")
    ap.add_argument("--rdkit_missing", action="store_true", help="2026-12-08: RDKit conformer only for linkers whose identity is NOT in the library (library template otherwise); --rdkit may be a comma-separated list of npz files")
    ap.add_argument("--own", default="", help="2026-12-08: last resort for a block without any template: {template id: dict(z, xyz)} file (torch) keyed by own_<kind>_<formula>_<wl hash>, e.g. MLIP-relaxed + noised own geometries")
    ap.add_argument("--strict", action="store_true", help="clusters / other non-free blocks only by exact identity; else the MOF is left out (AtomMOF)")
    a = ap.parse_args()
    from library_trainset import load_rdkit
    rdk = None
    for f in (a.rdkit.split(",") if a.rdkit else []):
        rdk = rdk or {}; rdk.update(load_rdkit(f))
    own = torch.load(a.own, weights_only=False) if a.own else {}; need = {}
    from build_block_library import _wl, _align
    from equicg.mof_blocks import formula
    from mof_eval import to_atoms
    L = torch.load(a.lib, weights_only=False)["templates"]
    by_id, by_form = {}, {}
    for t in L:                                     # most common template per identity / per (kind, formula)
        k = (t["kind"], t["formula"], t["wl_hash"]); f = (t["kind"], t["formula"])
        if k not in by_id or t["n_blocks"] > by_id[k]["n_blocks"]:
            by_id[k] = t
        if f not in by_form or t["n_blocks"] > by_form[f]["n_blocks"]:
            by_form[f] = t
    S = json.load(open(a.sel)); d = torch.load(S["data"], weights_only=False); cr = d["crystals"]
    out, sel, how, why, nmir = [], [], collections.Counter(), collections.Counter(), collections.Counter()
    for i in S["sel"]:
        c = cr[i]; at, blk = to_atoms(c, c["cell"], c["frac"], c["rot"], c["hand"])
        types, ok, lev = [], True, []
        for t, ty in enumerate(c["types"]):
            kinds = {c["kinds"][k] for k, mt in enumerate(c["mtype"]) if mt == t}
            kind = "/".join(sorted(kinds)); z = np.asarray(ty["z"]).astype(int); X = np.asarray(ty["xyz"], float)
            key = (kind, formula(z), _wl(z, X))
            if rdk is not None and kind == "linker" and not (a.rdkit_missing and key in by_id):                 # AtomMOF protocol: RDKit conformer of the linker's own bond graph
                T = rdk.get(key)
                if T is None and f"own_{key[0]}_{key[1]}_{key[2]}" in own:
                    T = dict(own[f"own_{key[0]}_{key[1]}_{key[2]}"], id=f"own_{key[0]}_{key[1]}_{key[2]}"); T["xyz"] = np.asarray(T["xyz"], float)
                    lev.append("own geometry (relaxed + noise), linker")
                    types.append(dict(z=np.asarray(T["z"]).astype(np.int64), xyz=(T["xyz"] - T["xyz"].mean(0)).astype(np.float32), template=T["id"])); continue
                if T is None:
                    ok = False; why["linker without an RDKit conformer"] += 1; need[f"own_{key[0]}_{key[1]}_{key[2]}"] = dict(z=z, xyz=X); break
                lev.append("RDKit linker")
                types.append(dict(z=np.asarray(T["z"]).astype(np.int64), xyz=(T["xyz"] - T["xyz"].mean(0)).astype(np.float32), template=T["id"])); continue
            T = by_id.get(key)
            if T is not None:
                lev.append("identity")
            elif f"own_{key[0]}_{key[1]}_{key[2]}" in own:
                T = dict(own[f"own_{key[0]}_{key[1]}_{key[2]}"], id=f"own_{key[0]}_{key[1]}_{key[2]}"); lev.append(f"own geometry (relaxed + noise), {kind}")
            elif a.strict and kind != "free":
                ok = False; why[f"{kind} not in the library (strict)"] += 1; need[f"own_{key[0]}_{key[1]}_{key[2]}"] = dict(z=z, xyz=X); break
            else:
                T = by_form.get((kind, formula(z)))
                if T is None and kind == "free":   # guest molecule / ion absent from BW-DB (water, nitrate, ...): own geometry
                    T = dict(xyz=X, z=z, id=f"own_{formula(z)}"); lev.append("free guest, own geometry")
                elif T is None:
                    ok = False; why[f"no {kind} template with that formula"] += 1; need[f"own_{key[0]}_{key[1]}_{key[2]}"] = dict(z=z, xyz=X); break
                else:
                    lev.append("same formula, other bond graph")
            Xt = np.asarray(T["xyz"], float); Xt = Xt - Xt.mean(0)
            types.append(dict(z=np.asarray(T["z"]).astype(np.int64), xyz=Xt.astype(np.float32), template=T["id"]))
        if not ok:
            continue
        for l in lev:
            how[l] += 1
        hand = np.ones(len(c["frac"]), dtype=c["hand"].dtype)   # reference handedness in the template frame
        for k, t in enumerate(c["mtype"]):
            Xk = at.positions[blk == k]; zk = at.numbers[blk == k]
            if len(zk) > 2:
                _, _, det = _align(types[t]["xyz"].astype(float), types[t]["z"], Xk, zk)
                hand[k] = 1 if det > 0 else -1
        nmir["mirror"] += int((hand < 0).sum()); nmir["blocks"] += len(hand)
        n = dict(c, types=types, hand=hand, src_i=int(i),
                 true=dict(Z=at.numbers.astype(np.int16), pos=at.positions.astype(np.float32), cell=np.array(at.cell), blk=blk.astype(np.int32)))
        sel.append(len(out)); out.append(n)
    torch.save(dict(crystals=out, meta=dict(d["meta"], library=a.lib, source=S["data"], note=__doc__)), a.out)
    if need:   # first block without a template of every left-out MOF (its own geometry), for --own
        torch.save(need, a.out + ".need.pt"); print(f"{len(need)} distinct block identities without a template -> {a.out}.need.pt")
    json.dump(dict(sel=sel, data=a.out, k=S.get("k", 20), note=f"{S.get('note', '')}; LIBRARY block geometries ({a.lib})"), open(a.sel_out, "w"))
    print(f"{len(out)} of {len(S['sel'])} MOFs built from library templates -> {a.out}; block types matched by {dict(how)}; "
          f"left out: {dict(why) if why else 'none'}; handedness from the reference: {nmir['mirror']} of {nmir['blocks']} blocks are mirror images of their template")


if __name__ == "__main__":
    main()
