"""Loading of EquiCG interatomic-potential checkpoints.

A checkpoint is a dict with
    "args":  the training arguments (dict; architecture settings such as C, lmax, n_intra, r_inter, ...),
    "model": the state dict,
    "meta":  {"elements", "ref_energy", "energy_scale"} of the training cache (released checkpoints only).
Checkpoints written by scripts/mlip/train.py have no "meta"; pass the training cache (or its path) instead.
"""
import torch

from . import nn as _nn
from .data import load_cache
from .model import CGModel


def mlip_meta(cache):
    """The part of a training cache that a model needs at construction time."""
    return {"elements": list(cache["elements"]), "ref_energy": {int(k): float(v) for k, v in cache["ref_energy"].items()},
            "energy_scale": float(cache["energy_scale"])}


def build_mlip(ck, cache=None, device="cpu", tp_backend=None):
    """CGModel of a potential checkpoint, in eval mode. ck: dict or path; cache: training cache, its path, or None
    (then ck["meta"] is used). tp_backend overrides the backend ("flash", "luna", "oeq", "e3nn"); "luna" runs every equivariant operation with LunaTP."""
    if isinstance(ck, str):
        ck = torch.load(ck, map_location=device, weights_only=False)
    a = ck["args"]
    if cache is None:
        meta = ck["meta"]
    else:
        meta = mlip_meta(load_cache(cache) if isinstance(cache, str) else cache)
    _nn.TP_BACKEND = tp_backend or ("e3nn" if a.get("no_flash") else a.get("tp_backend", "flash"))
    if _nn.TP_BACKEND == "luna": _nn.TP_BACKEND = "flash"      # trained with LunaTP: built with FlashTP; equicg.luna_all.convert(model) for LunaTP
    _nn.KEEP_IRREPS = _nn.parse_irreps_keep(a.get("irreps", "all"))
    scale = a["energy_scale"] if a.get("energy_scale", 0) > 0 else meta["energy_scale"]
    m = CGModel(meta["elements"], meta["ref_energy"], scale,
                C=a["C"], lmax=a["lmax"], lmax_intra=a.get("lmax_intra"), lmax_inter=a.get("lmax_inter"),
                n_intra=a["n_intra"], n_inter=a["n_inter"], r_intra=a["r_intra"], r_inter=a["r_inter"],
                r_contact=a.get("r_contact", 0.0), n_contact=a.get("n_contact", 1),
                contact_energy=a.get("contact_energy", False), contact_delta=a.get("contact_delta", False),
                use_flash=not a.get("no_flash", False), legacy_centroid=a.get("legacy_centroid", False),
                geo_eps=a.get("geo_eps", 0.1), lmax_geo=a.get("lmax_geo"), geo_attn=a.get("geo_attn", False),
                geo_iters=a.get("geo_iters", 1), geo_scaled=a.get("geo_scaled", False),
                atom_energy=a.get("atom_energy", False), train_ref=a.get("train_ref", False)).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    if tp_backend == "luna":
        from . import luna_all
        luna_all.convert(m)
    return m, a, meta
