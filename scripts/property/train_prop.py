"""Train the CG model as a property predictor (one property per run), from scratch.

Model: the CGModel of the OMC25 MLIP (intra net + 3 A atom contacts + geo-pool + inter net over grains), but with
no intramolecular (atom) energy and no element references; the crystal's prediction is the MEAN of its grain
energies, y_hat = label_mean + label_std * mean_grain(e_mol). Loss: L1 on the standardised label (= MAE, the
paper's metric). Split: the dataset's own train/val/test. Best epoch by val MAE; test MAE of the best model and
test predictions (csv) at the end. Resumable (ckpt), --max_minutes pauses cleanly before the wall-clock limit.
"""
import os, sys, json, time, math, argparse, datetime
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root (equicg package)
from equicg.data import CGDataset, collate, move_to
from equicg.model import CGModel

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=300); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--wd", type=float, default=0.0)
ap.add_argument("--C", type=int, default=64); ap.add_argument("--lmax", type=int, default=1)
ap.add_argument("--n_intra", type=int, default=3); ap.add_argument("--n_inter", type=int, default=2)
ap.add_argument("--r_intra", type=float, default=5.0); ap.add_argument("--r_inter", type=float, default=15.0)
ap.add_argument("--r_contact", type=float, default=3.0); ap.add_argument("--n_contact", type=int, default=1)
ap.add_argument("--workers", type=int, default=16); ap.add_argument("--max_minutes", type=float, default=1e9)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tp_backend", default="flash", choices=["flash", "luna"], help="GPU kernels: FlashTP or LunaTP (identical results)")
ap.add_argument("--wall_minutes", type=float, default=0, help="pause before an epoch that would not finish within this many minutes from the start (short queue)")
ap.add_argument("--log_every", type=int, default=0)
ap.add_argument("--sched", default="cosine", choices=["cosine", "sgdr", "swa"],
                help="cosine: warm-up + one cosine decay; sgdr: cosine restarts every --cycle epochs; "
                     "swa: constant lr, weights averaged per epoch from --swa_start (the average is the model)")
ap.add_argument("--cycle", type=int, default=30); ap.add_argument("--swa_start", type=int, default=0)
ap.add_argument("--init", default="", help="start from these weights (a best.pt; '{task}' is replaced by the cache's "
                "task), with a fresh optimiser and lr schedule; the starting model counts as epoch -1 for best.pt")
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
# several GPUs (2026-11-27): start with `torchrun --nproc_per_node N`; the batch (--bs) is split over the N processes
# (bs / N crystals each, gradients averaged by DDP = the same batch-mean loss as on one GPU); rank 0 evaluates and saves
RANK = int(os.environ.get("LOCAL_RANK", 0)); WORLD = int(os.environ.get("WORLD_SIZE", 1)); T_START = time.time()
if WORLD > 1:
    import torch.distributed as dist
    torch.cuda.set_device(RANK); dist.init_process_group("nccl")
    assert a.bs % WORLD == 0 and a.sched == "cosine"
dev = torch.device("cuda")
os.makedirs(a.out, exist_ok=True)
logf = open(f"{a.out}/train.log", "a", buffering=1) if RANK == 0 else None


def log(m):
    if RANK == 0:
        print(m, flush=True); logf.write(m + "\n")


cache = torch.load(a.cache, weights_only=False)
mu, sd = cache["label_mean"], cache["label_std"]
kw = dict(r_intra=a.r_intra, r_inter=a.r_inter, r_contact=a.r_contact)
ds = {s: CGDataset(cache, split=s, **kw) for s in ("train", "val", "test")}
ld = {s: DataLoader(ds[s], batch_size=a.bs, shuffle=(s == "train"), collate_fn=collate, num_workers=a.workers,
                    persistent_workers=True, drop_last=(s == "train" and len(ds[s]) > a.bs)) for s in ds}
tsamp = None
if WORLD > 1:
    tsamp = torch.utils.data.distributed.DistributedSampler(ds["train"], shuffle=True, seed=a.seed, drop_last=True)
    ld["train"] = DataLoader(ds["train"], batch_size=a.bs // WORLD, sampler=tsamp, collate_fn=collate, num_workers=max(1, a.workers // WORLD),
                             persistent_workers=True, drop_last=True)
model = CGModel(cache["elements"], {}, 1.0, C=a.C, lmax=a.lmax, n_intra=a.n_intra, n_inter=a.n_inter,
                r_intra=a.r_intra, r_inter=a.r_inter, r_contact=a.r_contact, n_contact=a.n_contact,
                geo_eps=0.1, geo_attn=True, geo_iters=1, geo_scaled=True, atom_energy=False, readout="mean").to(dev)
if a.tp_backend == "luna":
    from equicg import luna_all      # LunaTP for every equivariant operation, in training too (same parameters)
    print("LunaTP:", luna_all.convert(model), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
def lam(ep):
    if ep < a.warmup:
        return (ep + 1) / a.warmup
    t = ep - a.warmup
    if a.sched == "swa":       # constant lr; the weights are averaged (see swa below)
        return 1.0
    if a.sched == "sgdr":      # cosine with warm restarts every --cycle epochs
        return 0.5 * (1 + math.cos(math.pi * (t % a.cycle) / a.cycle))
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t / max(1, a.epochs - a.warmup))))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
# swa: running average of the weights after every epoch from --swa_start on; the AVERAGED model is evaluated and
# saved as best.pt (the model has no batch norm, so no statistics need updating)
swa = torch.optim.swa_utils.AveragedModel(model) if a.sched == "swa" else None
ck_path = f"{a.out}/ckpt.pt"; start, best = 0, float("inf")
init_path = a.init.replace("{task}", str(cache.get("task"))) if a.init else ""
if init_path and not os.path.exists(ck_path):
    w = torch.load(init_path, map_location=dev, weights_only=False)
    assert abs(w["label_mean"] - mu) < 1e-9 and abs(w["label_std"] - sd) < 1e-9, "init model has other label scaling"
    model.load_state_dict(w["model"])
if os.path.exists(ck_path):
    ck = torch.load(ck_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    if swa is not None and "swa" in ck:
        swa.load_state_dict(ck["swa"])
    start, best = ck["epoch"] + 1, ck["best"]
    log(f"# resumed at epoch {start} (best val MAE {best:.4f})")


fmodel = torch.nn.parallel.DistributedDataParallel(model, device_ids=[RANK]) if WORLD > 1 else model


def _epoch_end(ep, te, tot, n):
    """multi-GPU: validation, log, best / checkpoint (rank 0); returns True when the run has to pause"""
    global best
    p, y = predict(ld["val"]); vmae = float(np.abs(p - y).mean()); imp = vmae < best; best = min(best, vmae)
    dur = time.time() - te
    log(f"  {datetime.datetime.now():%H:%M:%S} {ep:5d} {tot / max(n, 1) * sd:10.4f} {vmae:10.4f} {best:10.4f} "
        f"{sched.get_last_lr()[0]:9.2e} {dur:6.0f}" + ("  *" if imp else ""))
    if imp:
        torch.save(dict(model=model.state_dict(), epoch=ep, val_mae=vmae, args=vars(a), label_mean=mu, label_std=sd), f"{a.out}/best.pt")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best), ck_path + ".tmp")
    os.replace(ck_path + ".tmp", ck_path)
    if ep + 1 < a.epochs and ((time.time() - t0) / 60 > a.max_minutes or (a.wall_minutes and (time.time() - T_START + 1.2 * dur) / 60 > a.wall_minutes)):
        log(f"# paused after epoch {ep}; resubmit the same job to continue"); return True
    return False


def predict(loader, net=None):
    net = model if net is None else net
    net.eval(); P, Y = [], []
    with torch.no_grad():
        for b in loader:
            b = move_to(b, dev)
            P.append((mu + sd * net(b).double()).cpu()); Y.append(b["energy"].cpu())
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


if start == 0 and RANK == 0:
    log(f"# === property model {cache.get('task')} === {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"# train/val/test = {len(ds['train'])}/{len(ds['val'])}/{len(ds['test'])}, label mean {mu:.4f} std {sd:.4f}, "
        f"params {sum(p.numel() for p in model.parameters())}, elements {cache['elements']}")
    log(f"# {vars(a)}")
    log(f"# baseline: predict the train mean -> val MAE {np.abs(predict(ld['val'])[1] - mu).mean():.4f}")
    if init_path:
        p, y = predict(ld["val"]); best = float(np.abs(p - y).mean())
        log(f"# init from {init_path} (its epoch {w['epoch']}): val MAE {best:.4f}")
        torch.save(dict(model=model.state_dict(), epoch=-1, val_mae=best, args=vars(a), label_mean=mu, label_std=sd), f"{a.out}/best.pt")
    log(f"# {'time':>8} {'epoch':>5} {'train_MAE':>10} {'val_MAE':>10} {'best':>10} {'lr':>9} {'s/ep':>6}")
t0 = time.time()
for ep in range(start, a.epochs):
    model.train(); te = time.time(); tot = n = 0.0
    if tsamp is not None:
        tsamp.set_epoch(ep)
    for it, b in enumerate(ld["train"]):
        b = move_to(b, dev)
        loss = (fmodel(b) - (b["energy"].to(torch.float32) - mu) / sd).abs().mean()
        opt.zero_grad(); loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)):
            opt.step(); tot += loss.item() * b["n_crystals"]; n += b["n_crystals"]
        if a.log_every and RANK == 0 and (it + 1) % a.log_every == 0:
            print(f"    ep {ep} it {it + 1}/{len(ld['train'])} MAE {tot / max(n, 1) * sd:.4f} {(time.time() - te) / (it + 1):.3f}s/it", flush=True)
    sched.step()
    if WORLD > 1:   # rank 0 evaluates, saves and decides whether to pause; the others wait for its decision
        if RANK == 0:
            stop = _epoch_end(ep, te, tot, n)
        flag = torch.tensor([float(stop) if RANK == 0 else 0.0], device=dev); dist.all_reduce(flag)
        if flag.item() > 0:
            dist.destroy_process_group(); sys.exit(3)
        continue
    net = model
    if swa is not None and ep >= a.swa_start:   # evaluate (and keep) the weight average, not the last weights
        swa.update_parameters(model); net = swa.module
    p, y = predict(ld["val"], net); vmae = float(np.abs(p - y).mean()); imp = vmae < best; best = min(best, vmae)
    log(f"  {datetime.datetime.now():%H:%M:%S} {ep:5d} {tot / max(n, 1) * sd:10.4f} {vmae:10.4f} {best:10.4f} "
        f"{sched.get_last_lr()[0]:9.2e} {time.time() - te:6.0f}" + ("  *" if imp else ""))
    if imp:
        torch.save(dict(model=net.state_dict(), epoch=ep, val_mae=vmae, args=vars(a), label_mean=mu, label_std=sd), f"{a.out}/best.pt")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best,
                    **({"swa": swa.state_dict()} if swa is not None else {})), ck_path + ".tmp")
    os.replace(ck_path + ".tmp", ck_path)
    if (time.time() - t0) / 60 > a.max_minutes and ep + 1 < a.epochs:
        log(f"# paused after epoch {ep} (max_minutes); resubmit the same job to continue"); sys.exit(3)
if WORLD > 1:
    dist.destroy_process_group()
    if RANK > 0:
        sys.exit(0)
bk = torch.load(f"{a.out}/best.pt", map_location=dev, weights_only=False); model.load_state_dict(bk["model"])
ids = [c["refcode"] for c in ds["test"].crystals]
p, y = predict(ld["test"]); tmae = float(np.abs(p - y).mean())
with open(f"{a.out}/test_predictions.csv", "w") as f:
    f.write("id,prediction,label\n"); [f.write(f"{i},{pp:.6f},{yy:.6f}\n") for i, pp, yy in zip(ids, p, y)]
json.dump(dict(task=cache.get("task"), test_mae=tmae, val_mae=bk["val_mae"], best_epoch=bk["epoch"], n_test=len(y),
               test_r2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())), open(f"{a.out}/result.json", "w"), indent=1)
log(f"# done: best epoch {bk['epoch']} val MAE {bk['val_mae']:.4f} | TEST MAE {tmae:.4f} (n={len(y)})")
