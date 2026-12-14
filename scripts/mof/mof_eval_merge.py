"""Summary over all parts of a MOF test run (pbs_mof_test.sh, tests run in parts): the eval.jsonl files of
OUT/part*/ are joined and scripts/mof_eval.py's summary is written to OUT/summary.md.   python scripts/mof_eval_merge.py OUT"""
import sys, os, glob, json, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mof_eval
out = sys.argv[1]; parts = sorted(glob.glob(f"{out}/part*/eval.jsonl")); assert parts, "no evaluated parts"
done = [os.path.exists(os.path.dirname(p) + "/DONE") for p in parts]; assert all(done), f"unfinished parts: {parts} {done}"
R = [json.loads(l) for p in parts for l in open(p)]
sel = json.load(open(os.path.dirname(parts[0]) + "/selection.json"))
assert len({(r["i"], r["s"]) for r in R}) == len(R), "a sample appears in two parts"
print(f"{len(parts)} parts, {len(R)} samples")
mof_eval.summarize(types.SimpleNamespace(out=out), R, sel)
