"""Results over the WHOLE AtomMOF (arXiv 2602.07351) BW-DB test set (19,792 structures), from a main test run and a run on
the MOFs the main test file lacks (pbs_amrest_test.sh). Every AtomMOF test structure is mapped (runs/mof_eval/am_map.json)
to a structure of our MOFFlow test file (refcode mofflow_test_<i>) or to a newly decomposed one (atommof_test_<key>); a
structure that could not be built counts as not matched / not valid. Two AtomMOF entries that are the same structure
share its samples.   python scripts/am_full_summary.py <main run dir> <rest run dir> [<out.md>]"""
import sys, json, glob, collections, numpy as np, torch
def load(run):
    R = [json.loads(l) for f in sorted(glob.glob(run + "/part*/eval.jsonl") or glob.glob(run + "/eval.jsonl")) for l in open(f)]
    sel = json.load(open((glob.glob(run + "/part*/selection.json") or [run + "/selection.json"])[0]))
    rc = [c["refcode"] for c in torch.load(sel["data"], weights_only=False)["crystals"]]
    by = collections.defaultdict(list)
    for r in R: by[rc[r["i"]]].append(r)
    for L in by.values(): L.sort(key=lambda r: r["s"])
    return by, sel
A, selA = load(sys.argv[1]); B, selB = load(sys.argv[2]); assert not set(A) & set(B), "a MOF is in both runs"
by = dict(A, **B); M = json.load(open("runs/mof_eval/am_map.json")); K = 5
# the map's "i" is the INDEX in our MOFFlow test file; its refcode number is a different (original) numbering
import os
RCF = "runs/mof_eval/mofflow_test_refcodes.json"   # refcodes of data/mof_mf2/mofflow_test_rigid_h.pt, in file order (small copy)
RC = json.load(open(RCF)) if os.path.exists(RCF) else [c["refcode"] for c in torch.load("data/mof_mf2/mofflow_test_rigid_h.pt", weights_only=False)["crystals"]]
ent = [by.get(RC[m["i"]] if "i" in m else f"atommof_test_{k}") for k, m in M.items()]
n = len(ent); miss = sum(e is None for e in ent); short = sum(e is not None and len(e) != K for e in ent)
lines = [f"# AtomMOF BW-DB test set, {n} structures x {K} samples: {sys.argv[1]} ({len(A)} MOFs) + {sys.argv[2]} ({len(B)} MOFs); "
         f"{miss} structures could not be built (counted as failures); {short} with fewer than {K} samples",
         f"model {selA['ckpt']}", "", "| tolerance (stol, ltol, angle) | match rate, 1 sample | RMSE (1 sample) | match rate, best of 5 | RMSE (best of 5) |", "|---|---|---|---|---|"]
for name, s in (("s0.3", "(0.3, 0.3, 10)"), ("s0.5", "(0.5, 0.3, 10)"), ("s1.0", "(1.0, 0.3, 10)")):
    one = [e[0].get("rms_" + name) if e else None for e in ent]
    best = [min([x.get("rms_" + name) for x in e if x.get("rms_" + name) is not None], default=None) if e else None for e in ent]
    m1 = [x for x in one if x is not None]; mb = [x for x in best if x is not None]
    lines.append(f"| {s} | {100*len(m1)/n:.2f}% | {np.mean(m1):.4f} | {100*len(mb)/n:.2f}% | {np.mean(mb):.4f} |")
v = lambda k: 100 * sum(bool(r.get(k)) for e in ent if e for r in e) / (n * K)
lines.append(f"\nall samples (of {n * K}): valid {v('valid'):.2f}% | assembly {v('assembly'):.2f}% | plausible {v('plausible'):.2f}% | "
             f"structures with >= 1 valid sample {100*sum(any(r.get('valid') for r in e) for e in ent if e)/n:.2f}%")
ok = [r for e in ent if e for r in e]
lines.append(f"of the built samples: inter-block atom overlap {100*np.mean([bool(r.get('overlap')) for r in ok]):.2f}% | over-coordinated C {100*np.mean([bool(r.get('overcoord_C')) for r in ok]):.2f}%")
sub = lambda S: [by[k] for k in S]
for lab, S in (("main test file only", A), ("added MOFs only", B)):
    L = sub(S); lines.append(f"{lab}: {len(L)} MOFs | match 0.5, 1 sample {100*np.mean([e[0].get('rms_s0.5') is not None for e in L]):.2f}% | "
                             f"best of 5 {100*np.mean([any(x.get('rms_s0.5') is not None for x in e) for e in L]):.2f}% | valid {100*np.mean([bool(r.get('valid')) for e in L for r in e]):.2f}%")
txt = "\n".join(lines); print(txt)
if len(sys.argv) > 3: open(sys.argv[3], "w").write(txt + "\n")
