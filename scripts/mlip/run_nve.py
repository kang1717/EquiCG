"""NVT equilibration followed by NVE: temperature divergence / energy conservation test with the CG model.

  python scripts/run_nve.py --ckpt runs/rdx_r14_c16_bs8_init/ckpt.pt.best --cache data/rdx/val.pt \
      --reps 3,4,2 --T 300 --dt 0.5 --nvt_ps 10 --nve_ps 100 --out runs/nve_rdx

Start: the largest frame of the cache (index --frame among those), replicated --reps times (grain ids kept per
copy), Maxwell-Boltzmann velocities at T (centre-of-mass motion removed). NVT: Langevin (ASE) at T with
--friction (1/fs). NVE: velocity Verlet. Model: CGFastCalculator (GPU neighbour lists, 0.5 A Verlet skin; exact).
Writes <out>/log.csv (every --log_every steps: phase, t_ps, T_K, Epot, Ekin, Etot [eV], list rebuilds, wall s),
<out>/summary.json (NVE drift: linear fit of Etot [meV/atom/ps] and of T [K/ps], T mean/std in the first and
last 10 ps, max |Etot - Etot(0)|) and snapshots <out>/traj.extxyz every --snap_ps.
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
from ase import Atoms, units
from ase.io import write
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from equicg.data import load_cache
from equicg.calculator import CGFastCalculator


def supercell(c, reps):
    L = c["cell"].double().numpy(); pos = c["pos"].double().numpy(); z = c["z"].numpy(); mol = c["mol_id"].numpy()
    P, Z, G = [], [], []
    r = 0
    for i in range(reps[0]):
        for j in range(reps[1]):
            for k in range(reps[2]):
                P.append(pos + np.array([i, j, k]) @ L); Z.append(z); G.append(mol + r * int(c["n_mol"])); r += 1
    return Atoms(numbers=np.concatenate(Z), positions=np.concatenate(P), cell=L * np.array(reps)[:, None],
                 pbc=True), np.concatenate(G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--train_cache", default=None, help="default: the meta data of a released checkpoint, else train.pt next to --cache")
    ap.add_argument("--reps", default="3,3,3"); ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--T", type=float, default=300.0); ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--nvt_ps", type=float, default=10.0); ap.add_argument("--nve_ps", type=float, default=100.0)
    ap.add_argument("--friction", type=float, default=0.01, help="Langevin friction, 1/fs")
    ap.add_argument("--log_every", type=int, default=100); ap.add_argument("--snap_ps", type=float, default=10.0)
    ap.add_argument("--skin", type=float, default=0.5); ap.add_argument("--tp_backend", default=None, help="flash, luna, oeq or e3nn")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reps = [int(x) for x in a.reps.split(",")]
    cr = load_cache(a.cache)["crystals"]
    big = max(x["natoms"] for x in cr)
    c = [x for x in cr if x["natoms"] == big][a.frame]
    atoms, grain = supercell(c, reps)
    N = len(atoms)
    tc = a.train_cache
    if tc is None and "meta" not in torch.load(a.ckpt, map_location="cpu", weights_only=False):
        tc = os.path.join(os.path.dirname(a.cache), "train.pt")      # checkpoint of scripts/mlip/train.py
    calc = CGFastCalculator(a.ckpt, grain, train_cache=tc, skin=a.skin, tp_backend=a.tp_backend)
    atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=a.T, rng=np.random.default_rng(a.seed)); Stationary(atoms)
    info = dict(ckpt=a.ckpt, natoms=N, n_grains=int(grain.max()) + 1, reps=reps, frame_natoms=big,
                cell=np.asarray(atoms.cell[:]).round(3).tolist(), T=a.T, dt_fs=a.dt, nvt_ps=a.nvt_ps,
                nve_ps=a.nve_ps, friction_per_fs=a.friction, skin=a.skin, gpu=torch.cuda.get_device_name())
    print(json.dumps(info), flush=True)
    log = open(os.path.join(a.out, "log.csv"), "w")
    log.write("phase,step,t_ps,T_K,Epot_eV,Ekin_eV,Etot_eV,rebuilds,wall_s\n")
    t0 = time.time(); rows = []
    state = dict(phase="nvt", step=0, t_ps=0.0)
    snap_every = int(round(a.snap_ps * 1000 / a.dt))
    traj = os.path.join(a.out, "traj.extxyz")
    if os.path.exists(traj):
        os.remove(traj)

    def record():
        ep, ek = atoms.get_potential_energy(), atoms.get_kinetic_energy()
        T = ek / (1.5 * units.kB * N)
        r = (state["phase"], state["step"], state["t_ps"], T, ep, ek, ep + ek, calc.n_build, time.time() - t0)
        rows.append(r)
        log.write("%s,%d,%.4f,%.3f,%.6f,%.6f,%.6f,%d,%.1f\n" % r); log.flush()
        if state["step"] % (20 * a.log_every) == 0:
            print("%s step %d t=%.2f ps T=%.1f K Etot=%.4f eV (%.3f meV/atom from start of phase) %.0f s" % (
                r[0], r[1], r[2], T, ep + ek, 1e3 * (ep + ek - phase_e0[0]) / N, r[-1]), flush=True)
        if state["step"] % snap_every == 0:
            write(traj, atoms, append=True)

    for phase, ps in (("nvt", a.nvt_ps), ("nve", a.nve_ps)):
        nsteps = int(round(ps * 1000 / a.dt))
        if phase == "nvt":
            dyn = Langevin(atoms, a.dt * units.fs, temperature_K=a.T, friction=a.friction / units.fs,
                           rng=np.random.default_rng(a.seed + 1))
        else:
            dyn = VelocityVerlet(atoms, a.dt * units.fs)
        state.update(phase=phase, step=0, t_ps=0.0)
        phase_e0 = [atoms.get_potential_energy() + atoms.get_kinetic_energy()]
        record()
        for s in range(nsteps // a.log_every):
            dyn.run(a.log_every)
            state["step"] += a.log_every; state["t_ps"] = state["step"] * a.dt / 1000
            record()
        if phase == "nvt":
            write(os.path.join(a.out, "after_nvt.extxyz"), atoms)
    write(os.path.join(a.out, "final.extxyz"), atoms)
    # NVE analysis
    nve = np.array([r[2:7] for r in rows if r[0] == "nve"], dtype=float)
    t, T, et = nve[:, 0], nve[:, 1], nve[:, 4]
    win = t <= 10.0; win2 = t >= t[-1] - 10.0
    summ = dict(info, wall_h=(time.time() - t0) / 3600, ms_per_step=1e3 * (time.time() - t0) /
                ((a.nvt_ps + a.nve_ps) * 1000 / a.dt), list_rebuilds=calc.n_build,
                Etot_drift_meV_atom_ps=float(np.polyfit(t, et, 1)[0] * 1e3 / N),
                Etot_max_dev_meV_atom=float(np.abs(et - et[0]).max() * 1e3 / N),
                Etot_std_meV_atom=float(et.std() * 1e3 / N),
                T_drift_K_ps=float(np.polyfit(t, T, 1)[0]),
                T_first10ps_mean=float(T[win].mean()), T_first10ps_std=float(T[win].std()),
                T_last10ps_mean=float(T[win2].mean()), T_last10ps_std=float(T[win2].std()),
                T_nve_min=float(T.min()), T_nve_max=float(T.max()))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("SUMMARY " + json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
