"""Train the rigid-molecule crystal diffusion model (equicg/diffusion.py). DDP via torchrun.

Loss = w_F |s_F_pred - s_F|^2 + w_R |s_R_pred - s_R|^2 + w_L |eps_L_pred - eps_L|^2 (all targets
unit-variance normalised). EMA weights are kept and used for validation / saved for sampling.
Validation: same loss on the val crystals with fixed noise at 8 fixed t values (deterministic)."""
from __future__ import annotations
import argparse, copy, math, os, time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from equicg.diffusion import Schedules, RigidDiffusionNet
from equicg.diffdata import RigidDiffusionDataset, collate_diff, to_dev


NEW_HEADS = ("head_u_n.", "head_t_n.", "tors_scale_n")   # parameters of the cluster heads (--nodes)

def fmask(b):
    """Molecules of crystals with Z > 1 (Z = 1 has no translational degree of freedom)."""
    B, mc = b["n_crystals"], b["mol2crys"]
    nM = torch.zeros(B, device=mc.device).index_add_(0, mc, torch.ones_like(b["chiral"]))
    return (nM > 1).float().index_select(0, mc)


def losses(out, b):
    fm = fmask(b)
    lF = (((out["score_F"] - b["tgt_F"]) ** 2).mean(1) * fm).sum() / fm.sum().clamp(min=1)
    lR = ((out["score_R"] - b["tgt_R"]) ** 2).mean()
    lL = ((out["eps_L"] - b["tgt_L"]) ** 2).mean()
    m = b["chiral"]
    bce = torch.nn.functional.binary_cross_entropy_with_logits(out["flip_logit"], b["tgt_H"], reduction="none")
    lH = (bce * m).sum() / m.sum().clamp(min=1)
    return lF, lR, lL, lH


def loss_u(out, b):
    um = b["umask"]
    return (((out["eps_U"] - b["tgt_U"]) ** 2).mean(1) * um).sum() / um.sum().clamp(min=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/rigid/train_rigid_h.pt")
    ap.add_argument("--val", default="data/rigid/val_rigid_h.pt")
    ap.add_argument("--ckpt", default="runs/diff/ckpt.pt")
    ap.add_argument("--C", type=int, default=64)
    ap.add_argument("--lmax", type=int, default=2)
    ap.add_argument("--n_inter", type=int, default=4)
    ap.add_argument("--r_inter", type=float, default=15.0)
    ap.add_argument("--r_atom", type=float, default=0.0, help="atom-level contact cutoff (A); 0 = off")
    ap.add_argument("--contact_layers", default="0,2")
    ap.add_argument("--lat_sched", default="cosine", choices=["cosine", "loglin"],
                    help="lattice noise schedule (loglin: std = min(1, 0.035*100^t), matched to the other noises)")
    ap.add_argument("--no_mirror", action="store_true",
                    help="no handedness (mirror) noise: handedness is fixed conditioning; the flip loss is off")
    ap.add_argument("--init", default="", help="start from these EMA weights (fresh optimiser/schedule)")
    ap.add_argument("--train_atom_feat", action="store_true", help="fine-tune the SevenNet-Nano atom-feature layers inside the network (equicg/atomfeat.py)")
    ap.add_argument("--atom_rcut", type=float, default=5.0, help="cutoff (A) of the scratch atom-feature network (SevenNet-Nano: 5.5)")
    ap.add_argument("--implicit_h", action="store_true", help="hydrogen-free data: one-hot of each atom's implicit H count (ty['nh']) in the scratch atom network")
    ap.add_argument("--atom_scratch", type=int, default=0, help="n > 0: atom features from an n-layer SevenNet-style network trained from scratch (no SevenNet-Nano)")
    ap.add_argument("--atom_lr", type=float, default=0.0, help="learning rate of the atom-feature layers (0 = lr / 10)")
    ap.add_argument("--flow", action="store_true", help="rigid-body flow matching (straight paths) instead of diffusion")
    ap.add_argument("--lat_rate", type=float, default=100.0, help="loglin lattice std = min(1, 0.035 rate^t); 28.57 reaches 1 exactly at t=1")
    ap.add_argument("--t_focus", default="", help="lo,hi,frac: draw a fraction frac of training noise levels in [lo, hi]")
    ap.add_argument("--v_atom", type=float, default=0.0, help="lattice-prior volume per atom (A^3); 0 = the train set's meta v_atom, else 10.2 (OMC25)")
    ap.add_argument("--lat_in", action="store_true", help="the normalised cell matrix (0e + 2e parts) is an explicit equivariant input of the network")
    ap.add_argument("--contact_t", action="store_true", help="contact blocks see the noise level and are scaled by a learned function of it")
    ap.add_argument("--fix_lattice", action="store_true", help="flow matching with the true cell given at every noise level; no lattice loss")
    ap.add_argument("--shape_prior", default="", help="cell-shape predictor file (scripts/fit_cell_shape.py): flow-matching lattice prior from the molecule (implies --v_elem with its volume table)")
    ap.add_argument("--v_elem", action="store_true", help="lattice-prior volume = sum of per-element atomic volumes fitted (least squares) to the train set's cell volumes")
    ap.add_argument("--v_heavy", action="store_true", help="lattice-prior volume from the number of NON-hydrogen atoms (v_atom = the train set's mean volume per heavy atom)")
    ap.add_argument("--mattergen", action="store_true",
                    help="MatterGen noise/lattice schemes (same network): VP-linear lattice SDE to a cube prior, "
                         "fractional N^-1/3 wrapped VE centroids with sigma*score targets")
    ap.add_argument("--bs", type=int, default=64, help="per GPU")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--wF", type=float, default=1.0)
    ap.add_argument("--wR", type=float, default=1.0)
    ap.add_argument("--wL", type=float, default=1.0)
    ap.add_argument("--wR_low", type=float, default=0.0, help="> 0: rotation weight at low noise (t < wR_t0), falling smoothly to wR at t > wR_t1")
    ap.add_argument("--wR_t0", type=float, default=0.3); ap.add_argument("--wR_t1", type=float, default=0.5)
    ap.add_argument("--wH", type=float, default=1.0)
    ap.add_argument("--atom_rot", action="store_true", help="with --atom_disp: no rotation head; the rotation score is the rigid-rotation part of the per-atom vector output")
    ap.add_argument("--atom_disp", action="store_true", help="atomic displacement diffusion inside the blocks (equicg/atomdisp.py); the data need c['disp'] (scripts/library_trainset.py)")
    ap.add_argument("--wU", type=float, default=1.0)
    ap.add_argument("--nodes", action="store_true", help="torsion model: metal clusters also get torsion + residual noise, with their own new heads")
    ap.add_argument("--train_new_only", action="store_true", help="train only the new cluster heads (head_u_n, head_t_n, tors_scale_n); the rest is frozen")
    ap.add_argument("--no_res", action="store_true", help="torsion model without any residual (no residual noise, clean = torsion-fitted template)")
    ap.add_argument("--tors", action="store_true", help="torsion + small-residual diffusion inside the blocks (equicg/tordiff.py); data from scripts/torsion_trainset.py")
    ap.add_argument("--wT", type=float, default=1.0)
    ap.add_argument("--bind", default="", help="connection-point table (scripts/binding_sites.py): an extra atom-feature column")
    ap.add_argument("--arch1b", action="store_true", help="network with the layout of Fig. 1b (equicg/diffusion1b.py): tensor atom features, contact interaction block on the atoms before the pooling, tensor-input atom-level head; needs --atom_scratch n (intra-grain blocks) and --r_atom")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--res_small", action="store_true", help="residual noise also on linkers with 2-3 atoms")
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--max_minutes", type=float, default=2820)
    ap.add_argument("--tp_backend", default="flash", choices=["flash", "luna"], help="GPU kernels: FlashTP or LunaTP (identical results)")
    a = ap.parse_args()

    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda")
    main_p = rank == 0
    T0 = time.time()
    sched = Schedules(mattergen=a.mattergen, lat_sched=a.lat_sched, mirror=not a.no_mirror, lat_rate=a.lat_rate, flow=a.flow)
    if a.no_mirror:
        a.wH = 0.0
    TV = np.linspace(0.02, 0.98, 8)
    import equicg.diffdata as _dd
    _dd.V_HEAVY = a.v_heavy
    import equicg.atomdisp as _AD
    _AD.ON = bool(a.atom_disp)
    import equicg.tordiff as _TD
    _TD.ON = bool(a.tors)
    _TD.RES = not a.no_res
    _TD.NODES = bool(a.nodes); _TD.RES_SMALL = bool(a.res_small)
    assert not a.nodes or (a.tors and a.arch1b), "--nodes is an option of the arch1b torsion model"
    if a.no_res:
        assert a.tors, '--no_res is a torsion-model option'; a.wU = 0.0
    if a.bind:
        _TD.BIND = torch.load(a.bind, weights_only=False)
        assert a.tors, "--bind is used by the torsion model"
    if a.atom_disp:
        assert not a.flow and not a.mattergen, '--atom_disp: diffusion models only'
    if a.fix_lattice:
        assert a.flow, '--fix_lattice needs --flow'
        _dd.FIX_LAT = True; a.wL = 0.0
    if a.shape_prior:
        from equicg.cellshape import ShapePrior
        assert a.flow, '--shape_prior needs --flow'
        _dd.SHAPE = ShapePrior(a.shape_prior); a.v_elem = True; a.v_elem_table = _dd.SHAPE.ve; _dd.V_ELEM = _dd.SHAPE.ve; a.v_atom = 1.0
        if main_p:
            print('lattice prior: shape predictor', a.shape_prior, 'residual', np.round(_dd.SHAPE.res, 3), flush=True)
    elif a.v_elem:   # fit once; stored in the checkpoint args as v_elem_table (resume and sampling reuse it)
        ck0 = torch.load(a.ckpt, map_location="cpu", weights_only=False)["args"].get("v_elem_table") if os.path.exists(a.ckpt) else None
        if ck0 is None:
            crs = torch.load(a.train, weights_only=False)["crystals"]
            zc = [np.bincount(np.concatenate([np.asarray(c["types"][k]["z"]) for k in c["mtype"]]), minlength=119) for c in crs]
            zc = np.array(zc, float); vol = np.array([abs(np.linalg.det(np.asarray(c["cell"], float))) for c in crs])
            own = [z for z in range(1, 119) if (zc[:, z] > 0).sum() >= 200]      # rarer elements share one volume (key 0)
            A = np.concatenate([zc[:, own], zc[:, [z for z in range(1, 119) if z not in own]].sum(1, keepdims=True)], 1)
            w = np.linalg.lstsq(A, vol, rcond=None)[0]
            ck0 = {int(z): float(v) for z, v in zip(own, w[:-1])}; ck0[0] = float(w[-1]) if A[:, -1].sum() > 0 else float(np.mean(w[:-1]))
            assert min(ck0.values()) > 0, ck0
            if main_p:
                r = np.log(vol / (A @ w)); print(f"per-element volume fit: rms volume error {100 * np.sqrt((r ** 2).mean()):.1f} %", flush=True)
        a.v_elem_table = ck0; _dd.V_ELEM = ck0; a.v_atom = 1.0
        if main_p:
            print("lattice prior: per-element volumes (A^3)", {k: round(v, 1) for k, v in ck0.items()}, flush=True)
    if a.v_heavy and not a.v_atom:
        a.v_atom = float(np.mean([abs(np.linalg.det(np.asarray(c["cell"], float))) / _dd.n_vol(c) for c in torch.load(a.train, weights_only=False)["crystals"]]))
    if not a.v_atom:
        a.v_atom = float(torch.load(a.train, weights_only=False).get("meta", {}).get("v_atom", 10.2))
    _dd.V_ATOM = a.v_atom   # set before the loader workers fork
    if main_p:
        print(f"lattice prior: volume per {'heavy ' if a.v_heavy else ''}atom {a.v_atom:.2f} A^3", flush=True)
    tf = tuple(float(x) for x in __import__("re").split("[,:]", a.t_focus)) if a.t_focus else None   # ":" also (sbatch --export)
    tr = RigidDiffusionDataset(a.train, sched, r_inter=a.r_inter, r_atom=a.r_atom, t_focus=tf)
    va = RigidDiffusionDataset(a.val, sched, r_inter=a.r_inter, fixed_t=TV, r_atom=a.r_atom)
    if a.tors:   # rotatable bonds of every template, once, before the loader workers fork
        t_ = time.time(); nt_ = _TD.prefill(tr.cr + va.cr[:a.n_val], workers=max(1, a.workers))
        if main_p: print(f"torsion definitions of {nt_} templates in {time.time()-t_:.0f}s", flush=True)
    va = torch.utils.data.Subset(va, list(range(min(a.n_val, len(va)))))
    samp = torch.utils.data.DistributedSampler(tr, world, rank, shuffle=True) if ddp else None
    dl = torch.utils.data.DataLoader(tr, batch_size=a.bs, sampler=samp, shuffle=samp is None,
                                     num_workers=a.workers, collate_fn=collate_diff, drop_last=True,
                                     persistent_workers=True, prefetch_factor=4)
    vsamp = torch.utils.data.DistributedSampler(va, world, rank, shuffle=False) if ddp else None
    vdl = torch.utils.data.DataLoader(va, batch_size=a.bs, sampler=vsamp, num_workers=2, collate_fn=collate_diff)

    cl = tuple(int(x) for x in a.contact_layers.split(",") if x != "")
    if a.arch1b:
        from equicg.diffusion1b import Fig1bDiffusionNet
        assert a.atom_scratch > 0 and a.r_atom > 0 and not (a.mattergen or a.atom_disp or a.lat_in or a.train_atom_feat or a.implicit_h)
        net = Fig1bDiffusionNet(C=a.C, lmax=a.lmax, n_intra=a.atom_scratch, n_inter=a.n_inter, r_inter=a.r_inter, r_atom=a.r_atom,
                                atom_rcut=a.atom_rcut, sigma_L=sched.sigma_L, tors=a.tors, feat_extra=1 if a.bind else 0,
                                node_heads=a.nodes).to(dev)
    else:
        net = RigidDiffusionNet(C=a.C, lmax=a.lmax, n_inter=a.n_inter, r_inter=a.r_inter, r_atom=a.r_atom,
                                contact_layers=cl, sigma_L=sched.sigma_L, mattergen=a.mattergen,
                                train_atom_feat=a.train_atom_feat, atom_scratch=a.atom_scratch, implicit_h=a.implicit_h, atom_rcut=a.atom_rcut, contact_t=a.contact_t, lat_in=a.lat_in, atom_disp=a.atom_disp, atom_rot=a.atom_rot,
                                tors=a.tors, feat_dim=33 if a.bind else 32).to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    if a.train_atom_feat and not a.atom_scratch:   # pretrained feature layers: smaller learning rate (same schedule shape)
        ap_ = [p for n, p in net.named_parameters() if n.startswith("atom_net.")]
        mp_ = [p for n, p in net.named_parameters() if not n.startswith("atom_net.")]
        opt = torch.optim.AdamW([dict(params=mp_, lr=a.lr), dict(params=ap_, lr=a.atom_lr or a.lr / 10)], weight_decay=0.0)
    elif a.train_new_only:   # stage 1 of the cluster model: only the new heads learn
        assert a.nodes
        for n_, p in net.named_parameters():
            p.requires_grad_(n_.startswith(NEW_HEADS))
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    steps_ep = len(dl)
    total = a.epochs * steps_ep
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (a.warmup * steps_ep))
                                            * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    start, best = 0, float("inf")
    if os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck.get("best", best)
    elif a.init:
        w = torch.load(a.init, map_location=dev, weights_only=False)["ema"]
        w = {k: v for k, v in w.items() if "._compiled_main" not in k}
        own = net.state_dict(); skip = [k for k, v in w.items() if k in own and own[k].shape != v.shape]
        w = {k: v for k, v in w.items() if k not in skip}   # e.g. atom_in when the atom features change size (frozen 32 -> learned 128)
        if skip: print(f"--init: {len(skip)} tensors of another shape start fresh: {skip[:6]}", flush=True)
        for mdl in (net, ema):   # a frozen-feature checkpoint has no atom_net.* keys: those stay at their pretrained / fresh values
            r = mdl.load_state_dict(w, strict=False)
            bad = [k for k in list(r.missing_keys) + list(r.unexpected_keys) if "._compiled_main" not in k and not k.startswith("atom_net.") and k not in skip
                   and not (a.nodes and k in r.missing_keys and k.startswith(NEW_HEADS))]          # new cluster heads start fresh
            assert not bad, f"--init weights do not match the network: {bad[:5]}"
    if a.tp_backend == "luna":      # after the weights are loaded; parameter names and checkpoints do not change
        from equicg import luna_all
        print("LunaTP:", luna_all.convert(net), luna_all.convert(ema), flush=True)
    model = DDP(net, device_ids=[dev.index], find_unused_parameters=True) if ddp else net
    logf = open(a.ckpt + ".log", "a") if main_p else None

    def log(s):
        if main_p:
            print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if start == 0:
        log(f"# params={sum(p.numel() for p in net.parameters())} C={a.C} lmax={a.lmax} n_inter={a.n_inter} "
            f"{'arch1b ' if a.arch1b else ''}r_inter={a.r_inter} mattergen={a.mattergen} lat_sched={a.lat_sched} mirror={not a.no_mirror} init={a.init or '-'} r_atom={a.r_atom} contact_layers={a.contact_layers} bs={a.bs}x{world} lr={a.lr} ema={a.ema} train={len(tr)} val={len(va)} "
            f"steps/epoch={steps_ep} weights F/R/L/H={a.wF}/{a.wR}/{a.wL}/{a.wH}" + (f" atom_disp wU={a.wU}" if a.atom_disp else "") + (f" tors wU={a.wU} wT={a.wT} bind={a.bind or '-'}" if a.tors else ""))
    log(f"# start epoch {start}")

    for ep in range(start, a.epochs):
        if samp is not None:
            samp.set_epoch(ep)
        model.train()
        te = time.time(); acc = np.zeros(7); n = 0
        for it, b in enumerate(dl):
            b = to_dev(b, dev)
            out = model(b)
            lF, lR, lL, lH = losses(out, b)
            lRw = lR
            if a.wR_low > 0:   # noise-dependent rotation weight (relative to wR): wR_low/wR below wR_t0 -> 1 above wR_t1
                u = ((b["t"] - a.wR_t0) / (a.wR_t1 - a.wR_t0)).clamp(0, 1); u = u * u * (3 - 2 * u)
                wt = (a.wR_low / a.wR + (1 - a.wR_low / a.wR) * u).index_select(0, b["mol2crys"])
                lRw = (((out["score_R"] - b["tgt_R"]) ** 2).mean(1) * wt).mean()
            loss = a.wF * lF + a.wR * lRw + a.wL * lL + a.wH * lH
            lU = loss_u(out, b) if (a.atom_disp or a.tors) else torch.zeros((), device=dev)
            lT = ((out["score_T"] - b["tgt_T"]) ** 2).mean() if (a.tors and len(b["tgt_T"])) else torch.zeros((), device=dev)
            loss = loss + a.wU * lU + a.wT * lT
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 10.0)
            opt.step(); sch.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.mul_(a.ema).add_(p.detach(), alpha=1 - a.ema)
            acc += np.array([loss.item(), lF.item(), lR.item(), lL.item(), lH.item(), lU.item(), lT.item()]); n += 1
            if main_p and (it + 1) % a.log_every == 0:
                m = acc / n
                log(f"  ep {ep} it {it+1}/{steps_ep} loss {m[0]:.4f} F {m[1]:.4f} R {m[2]:.4f} L {m[3]:.4f} H {m[4]:.4f} U {m[5]:.4f} T {m[6]:.4f} "
                    f"gn {gn.item():.2f} lr {sch.get_last_lr()[0]:.2e} {(time.time()-te)/(it+1):.3f}s/it")
        m = acc / max(n, 1)
        # validation (EMA weights), also broken down by the fixed t values
        v = torch.zeros(len(TV), 11, device=dev)  # per t: sums of F, R, L, H, n_crystals, n_chiral, n_crystals(Z>1)
        with torch.no_grad():
            for b in vdl:
                b = to_dev(b, dev)
                o = ema(b)
                B, mc = b["n_crystals"], b["mol2crys"]
                ti = torch.as_tensor(np.abs(b["t"].cpu().numpy()[:, None] - TV[None]).argmin(1), device=dev)
                per_mol = lambda e: torch.zeros(B, device=dev).index_add_(0, mc, e)
                nM = per_mol(torch.ones_like(b["chiral"]))
                eF = per_mol(((o["score_F"] - b["tgt_F"]) ** 2).mean(1)) / nM
                eR = per_mol(((o["score_R"] - b["tgt_R"]) ** 2).mean(1)) / nM
                eL = ((o["eps_L"] - b["tgt_L"]) ** 2).mean((1, 2))
                bce = torch.nn.functional.binary_cross_entropy_with_logits(o["flip_logit"], b["tgt_H"], reduction="none")
                eH = per_mol(bce * b["chiral"]); nH = per_mol(b["chiral"])
                hasF = (nM > 1).float()
                if a.atom_disp or a.tors:   # per crystal: summed atom errors and number of atoms with a degree of freedom
                    ac = mc.index_select(0, b["amol"]); um = b["umask"]
                    eU = torch.zeros(B, device=dev).index_add_(0, ac, ((o["eps_U"] - b["tgt_U"]) ** 2).mean(1) * um)
                    nU = torch.zeros(B, device=dev).index_add_(0, ac, um)
                else:
                    eU = torch.zeros_like(eF); nU = torch.zeros_like(eF)
                if a.tors and len(b["tgt_T"]):   # per crystal: summed torsion errors and number of rotatable bonds
                    bc = mc.index_select(0, b["tb_mol"])
                    eT = torch.zeros(B, device=dev).index_add_(0, bc, (o["score_T"] - b["tgt_T"]) ** 2)
                    nT = torch.zeros(B, device=dev).index_add_(0, bc, torch.ones_like(b["tgt_T"]))
                else:
                    eT = torch.zeros_like(eF); nT = torch.zeros_like(eF)
                rows = torch.stack([eF * hasF, eR, eL, eH, torch.ones_like(eF), nH, hasF, eU, nU, eT, nT], 1)   # (B, 11)
                v.index_add_(0, ti, rows)
        if ddp:
            dist.all_reduce(v)
        pt = torch.stack([v[:, 0] / v[:, 6].clamp(min=1), v[:, 1] / v[:, 4], v[:, 2] / v[:, 4],
                          v[:, 3] / v[:, 5].clamp(min=1), v[:, 7] / v[:, 8].clamp(min=1), v[:, 9] / v[:, 10].clamp(min=1)], 1)
        tot = v.sum(0)
        vF = (tot[0] / tot[6].clamp(min=1)).item()
        vR, vL = (tot[1:3] / tot[4]).tolist()
        vH = (tot[3] / tot[5].clamp(min=1)).item()
        vU = (tot[7] / tot[8].clamp(min=1)).item(); vT = (tot[9] / tot[10].clamp(min=1)).item()
        vtot = (a.wF > 0) * vF + (a.wR > 0) * vR + (a.wL > 0) * vL + (a.wH > 0) * vH + ((a.atom_disp or a.tors) and a.wU > 0) * vU + (a.tors and a.wT > 0) * vT   # unweighted sum of the active terms (comparable across loss weights)
        is_best = vtot < best
        best = min(best, vtot)
        log(f"epoch {ep} train {m[0]:.4f} (F {m[1]:.4f} R {m[2]:.4f} L {m[3]:.4f} H {m[4]:.4f} U {m[5]:.4f} T {m[6]:.4f}) | val {vtot:.4f} "
            f"(F {vF:.4f} R {vR:.4f} L {vL:.4f} H {vH:.4f} U {vU:.4f} T {vT:.4f}){' *' if is_best else ''} | {time.time()-te:.0f}s")
        log("    per-t val (t: F R L H U T) " + " | ".join(f"{t:.2f}: " + " ".join(f"{x:.3f}" for x in row)
                                                    for t, row in zip(TV, pt.tolist())))
        if main_p:
            ck = dict(model=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sch.state_dict(),
                      epoch=ep, best=best, args=vars(a))
            torch.save(ck, a.ckpt + ".tmp"); os.replace(a.ckpt + ".tmp", a.ckpt)
            if is_best:
                torch.save(dict(ema=ema.state_dict(), epoch=ep, args=vars(a), val=vtot), a.ckpt + ".best")
        if (time.time() - T0) / 60 > a.max_minutes:
            log("# time limit, stopping (resubmit to resume)")
            break
    else:
        log("# done")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
