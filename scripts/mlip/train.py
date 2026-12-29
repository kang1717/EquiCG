"""Train the coarse-grained (grain) energy + force model (equicg.model.CGModel) on caches written by
scripts/extxyz_to_cache.py. Training script of the interatomic potentials, with in-memory force training enabled
(--force_weight without streaming) and a wall-time guard (--max_minutes) for 1-hour queues.

Supports multi-GPU via torchrun (DistributedDataParallel) and single-GPU. Writes a clean,
real-time log (one flushed line per epoch) to <ckpt>.log in addition to stdout.

Single GPU:
  python scripts/train.py --cache train_final.pt --val_cache val_final.pt --ckpt runs/x/ckpt.pt ...
Two GPUs:
  torchrun --standalone --nproc_per_node=2 scripts/train.py --cache ... (same args)
"""
from __future__ import annotations
import argparse, os, time, json, logging, datetime
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
from equicg.data import load_cache, CGDataset, ChunkStreamDataset, collate, move_to
from equicg.model import CGModel

logging.getLogger().setLevel(logging.WARNING)  # quiet e3nn/flashTP INFO/DEBUG


PREP = move_to   # batch -> device; replaced by the GPU graph builder with --gpu_graph


def per_atom_mae(model, loader, dev):
    model.eval()
    tot_abs = tot_atoms = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = PREP(batch, dev)
            e = model(batch)
            tot_abs += (e - batch["energy"].to(e.dtype)).abs().sum().item()
            tot_atoms += batch["natoms"].sum().item()
    return tot_abs / max(tot_atoms, 1)


def energy_force_mae(model, loader, dev):
    """(energy MAE eV/atom, force MAE eV/A per component) on a cache that stores forces."""
    model.eval()
    e_abs = n_atoms = f_abs = 0.0
    for batch in loader:
        batch = PREP(batch, dev)
        e, f = model(batch, forces=True)  # eval mode: first-order grad only
        e_abs += (e.detach() - batch["energy"].to(e.dtype)).abs().sum().item()
        f_abs += (f - batch["forces"]).abs().sum().item()
        n_atoms += batch["natoms"].sum().item()
    return e_abs / max(n_atoms, 1), f_abs / max(3 * n_atoms, 1)


def energy_force_rmse(model, loader, dev):
    """(E MAE, F MAE, E RMSE, F RMSE). Energy per atom, statistics over frames for the RMSE (same definition as
    scripts/evaluate.py) and atom-weighted for the MAE (same as energy_force_mae); forces per component."""
    model.eval()
    e_abs = n_atoms = f_abs = f_sq = e_sq = n_fr = 0.0
    for batch in loader:
        batch = PREP(batch, dev)
        e, f = model(batch, forces=True)
        de = e.detach() - batch["energy"].to(e.dtype); df = f - batch["forces"]
        e_abs += de.abs().sum().item(); f_abs += df.abs().sum().item(); f_sq += (df ** 2).sum().item()
        e_sq += ((de / batch["natoms"].to(e.dtype)) ** 2).sum().item(); n_fr += de.numel()
        n_atoms += batch["natoms"].sum().item()
    return (e_abs / max(n_atoms, 1), f_abs / max(3 * n_atoms, 1),
            (e_sq / max(n_fr, 1)) ** 0.5, (f_sq / max(3 * n_atoms, 1)) ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", default="mae", choices=["mae", "rmse"],
                    help="rmse: loss = sqrt(mean((dE/N)^2)) + force_weight*sqrt(mean(dF^2)) per batch; "
                         "best checkpoint chosen by validation E_RMSE + force_weight*F_RMSE")
    ap.add_argument("--cache", default="data/cache/train_final.pt")
    ap.add_argument("--val_cache", default=None)
    ap.add_argument("--ckpt", default="runs/run/ckpt.pt")
    ap.add_argument("--logfile", default=None, help="default: <ckpt>.log")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--C", type=int, default=64)
    ap.add_argument("--lmax", type=int, default=1)
    ap.add_argument("--lmax_intra", type=int, default=None)
    ap.add_argument("--lmax_inter", type=int, default=None)
    ap.add_argument("--n_intra", type=int, default=3)
    ap.add_argument("--n_inter", type=int, default=3)
    ap.add_argument("--r_intra", type=float, default=5.0)
    ap.add_argument("--r_inter", type=float, default=8.0)
    ap.add_argument("--r_contact", type=float, default=0.0, help="atom-level inter-molecular contact cutoff (A); 0=off")
    ap.add_argument("--n_contact", type=int, default=1)
    ap.add_argument("--contact_delta", action="store_true",
                    help="contact layers add only their message-driven change (E_contact = 0 without contacts)")
    ap.add_argument("--contact_energy", action="store_true",
                    help="three energy terms: intra (atoms before contact) + contact (contact-layer part) + inter (grains)")
    ap.add_argument("--warmup", type=int, default=0, help="linear LR warmup epochs before cosine")
    ap.add_argument("--stream_dir", default=None,
                    help="if set, stream training graphs from preconverted chunk .pt files here "
                         "(all-frames training). --cache still provides elements/ref_energy.")
    ap.add_argument("--steps_per_epoch", type=int, default=2000, help="batches per epoch when streaming")
    ap.add_argument("--chunks_per_epoch", type=int, default=0,
                    help="streaming full-pass mode: each epoch fully consumes one slice of this many "
                         "chunk files, so one pass sees every frame exactly once (0 = sample "
                         "--steps_per_epoch)")
    ap.add_argument("--slices", type=int, default=1,
                    help="full-pass mode: slices per chunk (epochs/pass = n_chunk_groups * slices)")
    ap.add_argument("--passes", type=int, default=1,
                    help="full-pass mode: number of passes over all chunks (overrides --epochs)")
    ap.add_argument("--log_every", type=int, default=5000, help="full-pass mode: progress line every N steps")
    ap.add_argument("--force_weight", type=float, default=0.0,
                    help="if >0, also train forces: loss = E_MAE/atom + force_weight * F_MAE (eV/A). "
                         "Needs --forces_dir (streaming full-pass mode)")
    ap.add_argument("--forces_dir", default=None, help="force sidecars for --stream_dir (extract_forces.py)")
    ap.add_argument("--exclude_refcodes", default=None,
                    help="JSON with a 'test' list of CSD refcodes held out of training (build_test_split.py)")
    ap.add_argument("--val_force_cache", default=None,
                    help="extra validation cache WITH forces (build_val_frames.py); with --force_weight "
                         "the best checkpoint is chosen on its E + force_weight*F error")
    ap.add_argument("--init", default=None, help="start from these model weights (when not resuming)")
    ap.add_argument("--legacy_centroid", action="store_true",
                    help="reproduce pre-2026-11-06 checkpoints (geo-pool from the wrapped centroid)")
    ap.add_argument("--geo_eps", type=float, default=0.1,
                    help="smoothing length (A) of the atom->centroid direction in the geo-pool; 0 = legacy "
                         "(predicted forces diverge for atoms at the centroid)")
    ap.add_argument("--lmax_geo", type=int, default=None, help="SH degree of the geo-pool (default lmax_intra)")
    ap.add_argument("--geo_attn", action="store_true", help="geo-pool: learned per-atom weights")
    ap.add_argument("--geo_iters", type=int, default=1, help="geo-pool: rounds of atom<->grain message passing")
    ap.add_argument("--geo_scaled", action="store_true",
                    help="geo-pool radial form in s = r / R_mol (outer atoms at s~1 for any molecule size, "
                         "envelope s^q) instead of Bessel(r) with the intra cutoff")
    ap.add_argument("--atom_energy", action="store_true",
                    help="intra network also predicts per-atom energies; E = atomic + grain energies")
    ap.add_argument("--train_ref", action="store_true",
                    help="learn per-element energy offsets on top of the fixed least-squares element references")
    ap.add_argument("--energy_scale", type=float, default=0.0, help="override cache energy_scale if >0")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_minutes", type=float, default=1e9)
    ap.add_argument("--no_flash", action="store_true", help="plain e3nn tensor products (same as --tp_backend e3nn)")
    ap.add_argument("--irreps", default="all",
                    help='irreps the network carries: "all" (0e,0o,1e,1o for lmax 1) or e.g. "0e,1o" (SevenNet-style)')
    ap.add_argument("--gpu_graph", action="store_true",
                    help="build the batch graphs on the GPU (equicg.graph_gpu; same edges as the CPU path)")
    ap.add_argument("--tp_backend", default="flash", choices=["flash", "luna", "oeq", "e3nn"],
                    help="GPU kernels: FlashTP (tensor-product convolutions), LunaTP (every equivariant operation), "
                         "OpenEquivariance or plain e3nn (identical results; a checkpoint trained with one runs with any other)")
    args = ap.parse_args()

    # ---- distributed setup ----
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank = int(os.environ["RANK"]); local_rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank); dev = torch.device(f"cuda:{local_rank}")
    else:
        rank, local_rank, world = 0, 0, 1
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0
    torch.set_default_dtype(torch.float32)

    logf = None
    if is_main:
        os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
        logf = open(args.logfile or (args.ckpt + ".log"), "a", buffering=1)  # line-buffered

    def log(msg):
        if is_main:
            print(msg, flush=True)
            logf.write(msg + "\n"); logf.flush()

    # ---- data ----
    cache = load_cache(args.cache)

    def load_val(path):
        """A validation cache, with energies referenced to the TRAIN element fit (what the model was
        trained against) instead of the cache's own refit on validation labels."""
        vc = load_cache(path)
        vc["ref_energy"] = cache["ref_energy"]
        return vc

    # validation set (always map-style; eval on rank 0)
    global PREP
    if args.gpu_graph:
        assert not args.stream_dir, "--gpu_graph is for in-memory caches"
        from equicg.graph_gpu import RawDataset, collate_raw, GPUGraphBuilder
        PREP = GPUGraphBuilder(args.r_intra, args.r_inter, args.r_contact)
        globals()["CGDataset"] = lambda c, split=None, **kw: RawDataset(c, split=split)
        globals()["collate"] = collate_raw
    if args.val_cache:
        val_ds = CGDataset(load_val(args.val_cache), split=None, r_intra=args.r_intra, r_inter=args.r_inter, r_contact=args.r_contact)
    else:
        val_ds = CGDataset(cache, split="val", r_intra=args.r_intra, r_inter=args.r_inter, r_contact=args.r_contact)
    vw = args.workers if is_main else 0
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, collate_fn=collate,
                            num_workers=vw, persistent_workers=vw > 0)

    vf_loader = None
    if args.val_force_cache and is_main:
        vf_ds = CGDataset(load_val(args.val_force_cache), split=None, r_intra=args.r_intra, r_inter=args.r_inter, r_contact=args.r_contact)
        vf_loader = DataLoader(vf_ds, batch_size=args.bs, shuffle=False, collate_fn=collate,
                               num_workers=vw, persistent_workers=vw > 0)
    train_forces = args.force_weight > 0
    if train_forces and args.stream_dir:
        assert args.chunks_per_epoch > 0 and args.forces_dir, \
            "streaming force training needs --chunks_per_epoch and --forces_dir"
    if train_forces and vf_loader is None and is_main:
        # in-memory force training: the validation cache carries forces -> select on its E + w*F error
        vf_ds, vf_loader = val_ds, val_loader

    sampler = None
    stream_ds = None
    if args.stream_dir:
        # all-frames streaming training; ref tensor from cache for graph reference energies
        zmax = max(cache["elements"])
        ref = torch.zeros(zmax + 1, dtype=torch.float64)
        for z, e in cache["ref_energy"].items():
            ref[int(z)] = e
        excl = json.load(open(args.exclude_refcodes))["test"] if args.exclude_refcodes else None
        if excl:
            log(f"# held-out test molecules excluded from training: {len(excl)} ({args.exclude_refcodes})")
        stream_ds = ChunkStreamDataset(args.stream_dir, ref, r_intra=args.r_intra, r_inter=args.r_inter, r_contact=args.r_contact,
                                       chunks_per_epoch=args.chunks_per_epoch, slices=args.slices,
                                       forces_dir=args.forces_dir, exclude_refcodes=excl)
        if args.chunks_per_epoch > 0:
            args.epochs = args.passes * stream_ds.epochs_per_pass()
        train_loader = DataLoader(stream_ds, batch_size=args.bs, collate_fn=collate,
                                  num_workers=args.workers, persistent_workers=False)
    else:
        if args.val_cache:
            train_ds = CGDataset(cache, split=None, r_intra=args.r_intra, r_inter=args.r_inter, r_contact=args.r_contact)
        else:
            train_ds = CGDataset(cache, split="train", r_intra=args.r_intra, r_inter=args.r_inter, r_contact=args.r_contact)
        if args.overfit > 0:
            train_ds.crystals = train_ds.crystals[: args.overfit]; val_ds = train_ds
        elif args.limit_train > 0:
            train_ds.crystals = train_ds.crystals[: args.limit_train]
        if ddp:
            sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
            train_loader = DataLoader(train_ds, batch_size=args.bs, sampler=sampler, collate_fn=collate,
                                      num_workers=args.workers, persistent_workers=args.workers > 0)
        else:
            train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate,
                                      num_workers=args.workers, persistent_workers=args.workers > 0)

    # ---- model ----
    escale = args.energy_scale if args.energy_scale > 0 else cache["energy_scale"]
    import equicg.nn as _cgnn
    _cgnn.TP_BACKEND = "e3nn" if args.no_flash else ("flash" if args.tp_backend == "luna" else args.tp_backend)      # LunaTP: built with FlashTP, converted below
    _cgnn.KEEP_IRREPS = _cgnn.parse_irreps_keep(args.irreps)
    model = CGModel(cache["elements"], cache["ref_energy"], escale,
                    C=args.C, lmax=args.lmax, lmax_intra=args.lmax_intra, lmax_inter=args.lmax_inter,
                    n_intra=args.n_intra, n_inter=args.n_inter,
                    r_intra=args.r_intra, r_inter=args.r_inter, r_contact=args.r_contact, n_contact=args.n_contact, contact_energy=args.contact_energy, contact_delta=args.contact_delta, use_flash=not args.no_flash,
                    legacy_centroid=args.legacy_centroid, geo_eps=args.geo_eps,
                    lmax_geo=args.lmax_geo, geo_attn=args.geo_attn, geo_iters=args.geo_iters,
                    geo_scaled=args.geo_scaled, atom_energy=args.atom_energy, train_ref=args.train_ref).to(dev)
    if args.tp_backend == "luna" and not args.no_flash:
        from equicg import luna_all      # LunaTP for every equivariant operation, in training too (same parameters)
        print("LunaTP:", luna_all.convert(model), flush=True)
    core = model
    fwd = model
    if ddp:
        fwd = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        core = fwd.module
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.warmup > 0:
        import math
        def lr_lambda(ep):
            if ep < args.warmup:
                return float(ep + 1) / args.warmup
            t = (ep - args.warmup) / max(1, args.epochs - args.warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    full_pass = stream_ds is not None and args.chunks_per_epoch > 0
    start_epoch, best, seen = 0, float("inf"), 0  # seen = training frames consumed so far (all ranks)
    if ddp:
        dist.barrier()
    if os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        core.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1; best = ck.get("best", best); seen = ck.get("seen", 0)
        log(f"# resumed from epoch {start_epoch} (best {best*1000:.2f}m)")
    elif args.init:
        miss, unexp = core.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)["model"], strict=False)
        assert not unexp and set(miss) <= {"ref_delta"}, (miss, unexp)
        log(f"# initialised model weights from {args.init}")

    nparams = sum(p.numel() for p in model.parameters())
    if full_pass:
        train_desc = (f"stream-full-pass({len(stream_ds.files)} chunks, 1/{args.slices} of "
                      f"{args.chunks_per_epoch} chunks per epoch, {stream_ds.epochs_per_pass()} ep/pass, "
                      f"{args.passes} pass)")
    elif stream_ds is not None:
        train_desc = f"stream({len(stream_ds.files)} chunks, {args.steps_per_epoch} steps/ep)"
    else:
        train_desc = str(len(train_ds))
    log(f"# === cg training === {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"# train={train_desc} val={len(val_ds)} gpus={world} params={nparams} scale={escale:.4f}")
    log(f"# lmax_intra={core.lmax_intra} lmax_inter={core.lmax_inter} n_intra={args.n_intra} "
        f"n_inter={args.n_inter} C={args.C} r_intra={args.r_intra} r_inter={args.r_inter} "
        f"r_contact={args.r_contact} n_contact={args.n_contact} contact_energy={args.contact_energy} contact_delta={args.contact_delta} "
        f"bs={args.bs}x{world} lr={args.lr}")
    log(f"# geo-pool: lmax_geo={core.lmax_geo} attn={args.geo_attn} iters={args.geo_iters} "
        f"scaled_radial={args.geo_scaled} | atom_energy={args.atom_energy}")
    log(f"# grain descriptor irreps: {core.inter.convs[0].irreps_in}")
    log(f"# baseline (per-element ref) RMSE/atom = {cache['energy_scale']*1000:.1f} meV/atom")
    log("# validation uses the TRAIN element reference energies (runs before 2026-11-06 used refs "
        "refitted on the validation set, so their val_MAE is not comparable)")
    if train_forces:
        log(f"# force training: loss = E_{args.loss.upper()}/atom + {args.force_weight} * F_{args.loss.upper()} | centroid fix "
            f"{'OFF (legacy)' if args.legacy_centroid else 'ON'} | geo_eps={args.geo_eps} A")
    if vf_loader is not None:
        log(f"# units: m = meV/atom (energy), mA = meV/A (force, per component). val_MAE = relaxed val "
            f"structures ({len(val_ds)}); vfE/vfF = {len(vf_ds)} val trajectory frames"
            + ("; best = lowest validation score (MAE loss: vfE + w*vfF; RMSE loss: vE_RMSE + w*vF_RMSE)" if train_forces else ""))
    log(f"# {'time':>8} {'epoch':>5} {'train_loss':>11} {'val_MAE':>10} {'best':>9} {'lr':>9} {'sec/ep':>7}"
        + (f" {'frames_seen':>12}" if full_pass else "")
        + (f" {'trainE':>8} {'trainF':>9}" if train_forces else "")
        + (f" {'vfE':>8} {'vfF':>9} {'vE_RMSE':>8} {'vF_RMSE':>9}" if vf_loader is not None else ""))

    t0 = time.time()
    logbuf = []
    stopped_early = False
    for epoch in range(start_epoch, args.epochs):
        fwd.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        if stream_ds is not None:
            stream_ds.set_epoch(epoch)
        te = time.time(); ep_loss = ep_e = ep_f = 0.0; nb = skipped = 0
        for batch in train_loader:
            batch = PREP(batch, dev)
            if train_forces:
                e, f = fwd(batch, forces=True)
                if args.loss == "rmse":
                    loss_e = (((e - batch["energy"].to(e.dtype)) / batch["natoms"].to(e.dtype)) ** 2).mean().add(1e-12).sqrt()
                    loss_f = ((f - batch["forces"]) ** 2).mean().add(1e-12).sqrt()
                else:
                    loss_e = ((e - batch["energy"].to(e.dtype)).abs() / batch["natoms"].to(e.dtype)).mean()
                    loss_f = (f - batch["forces"]).abs().mean()
                loss = loss_e + args.force_weight * loss_f
            else:
                e = fwd(batch)
                loss = ((e - batch["energy"].to(e.dtype)).abs() / batch["natoms"].to(e.dtype)).mean()
            opt.zero_grad(); loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            seen += batch["n_crystals"] * world  # ranks get equal counts
            if not torch.isfinite(gnorm):  # never let a NaN/inf batch into the weights
                skipped += 1
                continue
            opt.step(); ep_loss += loss.item(); nb += 1
            if train_forces:
                ep_e += loss_e.item(); ep_f += loss_f.item()
            if full_pass:  # epoch ends only when its chunks are exhausted
                if nb % args.log_every == 0:
                    log(f"#   {datetime.datetime.now():%H:%M:%S} epoch {epoch} step {nb} "
                        f"loss {ep_loss/nb:.5f} "
                        + (f"E {ep_e/nb*1000:.2f}m F {ep_f/nb*1000:.1f}mA " if train_forces else "")
                        + f"frames_seen {seen} ({nb/(time.time()-te):.1f} steps/s)")
            elif stream_ds is not None and nb >= args.steps_per_epoch:
                break  # one streaming "epoch" = steps_per_epoch batches
        sched.step()
        if is_main:
            vfe = vff = None
            if vf_loader is not None:
                vfe, vff, vre, vrf = energy_force_rmse(core, vf_loader, dev)
            vmae = vfe if (vf_loader is val_loader and vfe is not None) else per_atom_mae(core, val_loader, dev)
            # model-selection score: relaxed-val energy MAE, or the force-validation loss when training forces
            score = vfe + args.force_weight * vff if (train_forces and vfe is not None) else vmae
            if args.loss == "rmse" and train_forces and vfe is not None:
                score = vre + args.force_weight * vrf
            improved = score < best
            best = min(best, score)
            now = datetime.datetime.now().strftime("%H:%M:%S")
            log(f"  {now} {epoch:5d} {ep_loss/max(nb,1):11.5f} {vmae*1000:9.2f}m {best*1000:8.2f}m "
                f"{sched.get_last_lr()[0]:9.2e} {time.time()-te:7.0f}"
                + (f" {seen:12d}" if full_pass else "")
                + (f" {ep_e/max(nb,1)*1000:7.2f}m {ep_f/max(nb,1)*1000:7.1f}mA" if train_forces else "")
                + (f" {vfe*1000:7.2f}m {vff*1000:7.1f}mA" if vfe is not None else "")
                + (f" {vre*1000:7.3f}m {vrf*1000:7.2f}mA" if vfe is not None else "")
                + ("  *" if improved else "") + (f"  skipped_batches={skipped}" if skipped else ""))
            # write-then-rename so a kill mid-save cannot corrupt the resume checkpoint
            torch.save(dict(model=core.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            epoch=epoch, best=best, seen=seen, args=vars(args)), args.ckpt + ".tmp")
            os.replace(args.ckpt + ".tmp", args.ckpt)
            if improved:  # keep the best model separately (latest ckpt is for resume)
                torch.save(dict(model=core.state_dict(), epoch=epoch, val_mae=vmae, val_frames_e=vfe,
                                val_frames_f=vff, val_rmse_e=vre if vfe is not None else None,
                                val_rmse_f=vrf if vfe is not None else None, args=vars(args)), args.ckpt + ".best")
            logbuf.append(dict(epoch=epoch, train_loss=ep_loss/max(nb,1), val_mae=vmae,
                               val_frames_e=vfe, val_frames_f=vff))
        if ddp:
            dist.barrier()
        ep_min = (time.time() - te) / 60.0
        if (time.time() - t0) / 60.0 + 1.1 * ep_min > args.max_minutes and epoch + 1 < args.epochs:
            log(f"# paused at epoch {epoch} (max_minutes={args.max_minutes}); resubmit to continue")
            stopped_early = True
            break

    if is_main:
        with open(args.ckpt + ".log.json", "w") as f:
            json.dump(logbuf, f)
        # "# done" only on TRUE completion (all epochs); a max_minutes pause is NOT done
        if not stopped_early:
            log(f"# done. best {'score' if train_forces else 'val MAE'} {best*1000:.2f} "
                f"{'m' if train_forces else 'meV/atom'} (epochs={args.epochs})")
        logf.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
