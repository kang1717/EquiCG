"""Inference cost of a trained checkpoint: one energy + all-atom forces (-dE/dx, autograd) evaluation per MD step.
For the largest validation frame of the dataset and its n x n x n supercells it reports
  graph   : neighbour-list / graph construction on the CPU (equicg.data.build_graph: intra, inter-grain, contact edges)
  model   : GPU forward + force backward (CUDA-synchronised, mean of --steps after --warmup)
  total   : graph + transfer + model
in ms/step and us/atom/step, plus peak GPU memory. Timing does not depend on the weights.
With --sevennet the same structures are timed with all-atom SevenNet universal potentials through their ASE
calculator (SevenNetCalculator: its own neighbour list + energy + forces per call; positions displaced by 0.01 A
each step so nothing is cached), e.g. --sevennet 7net-0,7net-omni:mpa,7net-nano=/path/checkpoint_7net_nano_5.5.pth
(name[:modal][=checkpoint path]); --sevennet_flash 1 uses their FlashTP backend.
  python scripts/bench_speed.py --ckpt runs/rdx/ckpt.pt.best --cache data/rdx/val.pt --reps 1,2,3
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
from equicg.data import load_cache, build_graph, collate, move_to
from equicg.io import build_mlip


def supercell(c, n):
    if n == 1:
        return c
    L = c["cell"].double()
    sh = torch.tensor([[i, j, k] for i in range(n) for j in range(n) for k in range(n)], dtype=torch.float64) @ L
    R, N, M = len(sh), c["natoms"], c["n_mol"]
    return dict(z=c["z"].repeat(R), mol_id=torch.cat([c["mol_id"] + r * M for r in range(R)]),
                pos=(c["pos"].double()[None] + sh[:, None]).reshape(-1, 3).float(),
                centroid=(c["centroid"].double()[None] + sh[:, None]).reshape(-1, 3).float(),
                cell=(L * n).float(), energy=c["energy"] * R, n_mol=M * R, natoms=N * R)


def load_sevennet(specs, dev, flash):
    out = []
    if not specs:
        return out
    from sevenn.calculator import SevenNetCalculator
    for spec in specs.split(","):
        name, path = (spec.split("=", 1) + [None])[:2]
        name, modal = (name.split(":", 1) + [None])[:2]
        try:
            calc = SevenNetCalculator(model=path or name, device=dev, enable_flash=bool(flash), modal=modal)
        except Exception as ex:
            print(f"SevenNet {name}: could not load ({type(ex).__name__}: {str(ex)[:120]})", flush=True); continue
        label = f"SevenNet {name}{':' + modal if modal else ''}{' (flash)' if flash else ''}"
        out.append((label, calc, sum(p.numel() for p in calc.model.parameters())))
    return out


def time_sevennet(label, calc, npar, c, n, steps):
    from ase import Atoms
    at = Atoms(numbers=c["z"].numpy(), positions=c["pos"].double().numpy(), cell=c["cell"].double().numpy(), pbc=True)
    at.wrap(); at.calc = calc; rng = np.random.default_rng(0); p0 = at.positions.copy(); N = len(at)
    row = dict(model=label, params=npar, rep=n, atoms=N)
    torch.cuda.reset_peak_memory_stats()
    try:
        for k in range(2 + steps):
            if k == 2:
                torch.cuda.synchronize(); t = time.perf_counter()
            at.positions = p0 + 0.01 * rng.standard_normal(p0.shape)
            at.get_potential_energy(); at.get_forces()
        torch.cuda.synchronize(); tt = (time.perf_counter() - t) / steps
        row.update(total_ms=1e3 * tt, total_us_per_atom=1e6 * tt / N, peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
    except torch.cuda.OutOfMemoryError:
        row["total_ms"] = None; row["note"] = "out of GPU memory"
    at.calc = None; torch.cuda.empty_cache()
    return row


def time_md(label, calc, npar, c, n, steps):
    """Constant-velocity (300 K Maxwell-Boltzmann, dt 1 fs) trajectory, positions wrapped every step: realistic
    atom motion between calls, so the Verlet-skin list is rebuilt only when needed (rebuild count reported)."""
    from ase import Atoms, units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    at = Atoms(numbers=c["z"].numpy(), positions=c["pos"].double().numpy(), cell=c["cell"].double().numpy(), pbc=True)
    MaxwellBoltzmannDistribution(at, temperature_K=300, rng=np.random.default_rng(0))
    dx = at.get_velocities() * units.fs
    at.calc = calc; N = len(at)
    row = dict(model=label, params=npar, rep=n, atoms=N)
    torch.cuda.reset_peak_memory_stats()
    try:
        for k in range(5 + steps):
            if k == 5:
                torch.cuda.synchronize(); t = time.perf_counter(); b0, c0 = calc.n_build, calc.n_calls
            at.positions = at.positions + dx; at.wrap()
            at.get_potential_energy(); at.get_forces()
        torch.cuda.synchronize(); tt = (time.perf_counter() - t) / steps
        row.update(total_ms=1e3 * tt, total_us_per_atom=1e6 * tt / N, peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9,
                   list_rebuilds=f"{calc.n_build - b0}/{calc.n_calls - c0}")
    except torch.cuda.OutOfMemoryError:
        row["total_ms"] = None; row["note"] = "out of GPU memory"
    at.calc = None; torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--train_cache", default=None)
    ap.add_argument("--reps", default="1,2,3"); ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=50); ap.add_argument("--out", default=None)
    ap.add_argument("--no_flash", action="store_true", help="time the e3nn fallback instead of FlashTP")
    ap.add_argument("--tp_backend", default=None, choices=["flash", "luna", "oeq", "e3nn"], help="override the backend (luna: LunaTP for every equivariant operation)")
    ap.add_argument("--sevennet", default="", help="comma list of SevenNet models to time on the same structures")
    ap.add_argument("--sevennet_flash", type=int, default=1)
    ap.add_argument("--sevennet_steps", type=int, default=10)
    ap.add_argument("--cg_fast", action="store_true", help="also time equicg.calculator.CGFastCalculator (GPU cell lists): "
                    "skin 0 (rebuilt every call, SevenNet protocol) and skin 0.5 A on a 300 K constant-velocity trajectory")
    ap.add_argument("--cg_ase", action="store_true", help="also time the model through equicg.calculator.CGCalculator "
                    "(ASE neighbour lists, same per-call protocol as the SevenNet calculator)")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    if a.no_flash: ck["args"]["no_flash"] = True
    tcp = a.train_cache or (None if "meta" in ck else os.path.join(os.path.dirname(a.cache), "train.pt"))
    model, ar, tc = build_mlip(ck, tcp, dev, tp_backend=a.tp_backend)
    import equicg.nn as _cgnn
    tpb = _cgnn.TP_BACKEND
    zmax = max(tc["elements"]); ref = torch.zeros(zmax + 1, dtype=torch.float64)
    for z, e in tc["ref_energy"].items(): ref[int(z)] = e
    sevennet = load_sevennet(a.sevennet, dev, a.sevennet_flash)
    cr = load_cache(a.cache)["crystals"]
    c0 = max(cr, key=lambda c: c["natoms"])
    res = dict(ckpt=a.ckpt, gpu=torch.cuda.get_device_name(), flash=not ck["args"].get("no_flash", False), tp_backend=tpb,
               params=sum(p.numel() for p in model.parameters()), rows=[])
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    for n in [int(x) for x in a.reps.split(",")]:
        c = supercell(c0, n)
        tg = []
        for _ in range(3):
            t = time.perf_counter(); g = build_graph(c, ref, ar["r_intra"], ar["r_inter"], ar.get("r_contact", 0.0))
            tg.append(time.perf_counter() - t)
        b = move_to(collate([g]), dev)
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(a.warmup):
                e, f = model(b, forces=True)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(a.steps):
                e, f = model(b, forces=True)
            torch.cuda.synchronize(); tm = (time.perf_counter() - t) / a.steps
        except torch.cuda.OutOfMemoryError:
            print(f"n={n}: out of GPU memory", flush=True); torch.cuda.empty_cache(); break
        torch.cuda.synchronize(); t = time.perf_counter(); _ = move_to(collate([g]), dev); torch.cuda.synchronize()
        tx = time.perf_counter() - t
        N = c["natoms"]
        row = dict(model=f"CG C{ar['C']} ({res['tp_backend']})", params=res["params"], rep=n, atoms=N, grains=c["n_mol"], intra_edges=int(len(g["intra_src"])),
                   inter_edges=int(len(g["inter_src"])), contact_edges=int(len(g.get("contact_src", []))),
                   graph_ms=1e3 * float(np.median(tg)), transfer_ms=1e3 * tx, model_ms=1e3 * tm,
                   total_ms=1e3 * (float(np.median(tg)) + tx + tm), model_us_per_atom=1e6 * tm / N,
                   total_us_per_atom=1e6 * (float(np.median(tg)) + tx + tm) / N,
                   peak_mem_GB=torch.cuda.max_memory_allocated() / 1e9)
        res["rows"].append(row); print(json.dumps(row), flush=True)
        del b, e, f; torch.cuda.empty_cache()
        if a.cg_ase:
            from equicg.calculator import CGCalculator
            calc = CGCalculator(a.ckpt, train_cache=tcp, grain=c["mol_id"].numpy(), device=dev, use_flash=res["flash"], tp_backend=a.tp_backend)
            row = time_sevennet(f"CG C{ar['C']} ASE calculator ({res['tp_backend']})", calc,
                                res["params"], c, n, a.sevennet_steps)
            res["rows"].append(row); print(json.dumps(row), flush=True); del calc
        if a.cg_fast:
            from equicg.calculator import CGFastCalculator
            fl = res['tp_backend']
            calc = CGFastCalculator(a.ckpt, train_cache=tcp, grain=c["mol_id"].numpy(), device=dev, use_flash=res["flash"], skin=0.0, tp_backend=a.tp_backend)
            row = time_sevennet(f"CG C{ar['C']} fast calculator, GPU lists rebuilt every call ({fl})", calc,
                                res["params"], c, n, a.sevennet_steps)
            res["rows"].append(row); print(json.dumps(row), flush=True); del calc
            calc = CGFastCalculator(a.ckpt, train_cache=tcp, grain=c["mol_id"].numpy(), device=dev, use_flash=res["flash"], skin=0.5, tp_backend=a.tp_backend)
            row = time_md(f"CG C{ar['C']} fast calculator, skin 0.5 A, 300 K trajectory dt 1 fs ({fl})", calc,
                          res["params"], c, n, 50)
            res["rows"].append(row); print(json.dumps(row), flush=True); del calc
        for label, calc, npar in sevennet:
            row = time_sevennet(label, calc, npar, c, n, a.sevennet_steps)
            res["rows"].append(row); print(json.dumps(row), flush=True)
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
