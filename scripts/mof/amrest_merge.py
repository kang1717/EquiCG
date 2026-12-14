"""Join the library-built files of set A (MOFs of our MOFFlow test file) and set B (newly decomposed AtomMOF test MOFs) into
one test file + selection.   python scripts/amrest_merge.py <A.pt> <B.pt> <out.pt> <sel.json> <note>"""
import sys, json, torch
A = torch.load(sys.argv[1], weights_only=False); B = torch.load(sys.argv[2], weights_only=False)
cr = A["crystals"] + B["crystals"]; assert len({c["refcode"] for c in cr}) == len(cr)
torch.save(dict(crystals=cr, meta=A["meta"]), sys.argv[3])
json.dump(dict(sel=list(range(len(cr))), data=sys.argv[3], k=5, note=sys.argv[5]), open(sys.argv[4], "w"))
print(f"{sys.argv[3]}: {len(A['crystals'])} + {len(B['crystals'])} = {len(cr)} MOFs")
