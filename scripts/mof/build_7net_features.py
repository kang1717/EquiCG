"""Per-atom SevenNet-Nano-5.5 features of every rigid molecule type (isolated, non-periodic molecule),
taken from the last layer right before the energy readout (input of `reduce_input_to_hidden`,
32x0e per atom). These are rotation/parity invariant, so they are computed once per type in the
molecule frame and reused at every diffusion step.

Adds `feat` (n_atoms, 32) float16 to every type dict of data/rigid/*_rigid.pt (written in place
to <out>)."""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
from ase import Atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/rigid/val_rigid.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default="ext/ckpt/checkpoint_7net_nano_5.5.pth")
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    import sevenn.util as su
    import sevenn._keys as KEY
    from sevenn.atom_graph_data import AtomGraphData
    from sevenn.train.dataload import unlabeled_atoms_to_graph
    from torch_geometric.loader import DataLoader
    dev = "cuda"
    model, cfg = su.model_from_checkpoint(a.ckpt)
    model = model.to(dev).eval(); model.set_is_batch_data(True)
    cutoff = float(cfg["cutoff"])
    stop = "reduce_input_to_hidden"
    t0 = time.time()
    d = torch.load(a.src, weights_only=False)
    types = [t for c in d["crystals"] for t in c["types"]]
    print(f"{len(types)} molecule types, {sum(len(t['z']) for t in types)} atoms; cutoff {cutoff}", flush=True)
    for i in range(0, len(types), a.bs):
        chunk = types[i:i + a.bs]
        graphs = []
        for t in chunk:
            at = Atoms(numbers=t["z"], positions=t["xyz"].astype(np.float64), cell=np.eye(3) * 200.0, pbc=False)
            graphs.append(AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(at, cutoff)))
        batch = next(iter(DataLoader(graphs, batch_size=len(graphs)))).to(dev)
        with torch.enable_grad():  # the edge-embedding stage marks edge vectors requires_grad
            data = model._preprocess(batch)
            for name, mod in model._modules.items():
                if name == stop:
                    break
                data = mod(data)
        feat = data[KEY.NODE_FEATURE].detach().float().cpu()
        assert feat.shape[1] == 32, feat.shape
        off = 0
        for t in chunk:
            n = len(t["z"]); t["feat"] = feat[off:off + n].numpy().astype(np.float16); off += n
        assert off == feat.shape[0]
        if (i // a.bs) % 50 == 0:
            print(f"  {i + len(chunk)}/{len(types)}  {time.time()-t0:.0f}s", flush=True)
    out = a.out or a.src
    torch.save(d, out)
    allf = np.concatenate([t["feat"] for t in types[:2000]]).astype(np.float32)
    print(f"saved {out} in {time.time()-t0:.0f}s | feature mean {allf.mean():.3f} std {allf.std():.3f}")


if __name__ == "__main__":
    main()
