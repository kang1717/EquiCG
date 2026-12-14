"""Connection-point table = the training run's table + the templates of new test MOFs (scripts/binding_env.py on the new
file). Templates present in both must agree.   python scripts/bind_merge.py <old.pt> <new.pt> <out.pt>"""
import sys, numpy as np, torch
old = torch.load(sys.argv[1], weights_only=False); new = torch.load(sys.argv[2], weights_only=False)
both = [k for k in new if k in old]; bad = [k for k in both if len(old[k]) != len(new[k]) or not np.allclose(old[k], new[k], atol=1e-6)]
print(f"old table {len(old)} templates, new {len(new)}, in both {len(both)}, different {len(bad)}")
assert not bad, f"tables disagree for {bad[:3]}"
torch.save(dict(old, **{k: v for k, v in new.items() if k not in old}), sys.argv[3])
