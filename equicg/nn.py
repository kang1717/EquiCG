"""Equivariant building blocks: radial basis, gate, and a FlashTP-backed uvu convolution
with an exact e3nn fallback (used for CPU / equivariance cross-checks)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
from e3nn import o3
from e3nn.nn import Gate, FullyConnectedNet

try:
    import flashTP_e3nn
    _HAS_FLASH = True
except Exception:
    _HAS_FLASH = False
try:
    from openequivariance import TensorProductConv as _OEQConv, TPProblem as _OEQProblem, torch_to_oeq_dtype
    _HAS_OEQ = True
except Exception:
    _HAS_OEQ = False

# Tensor-product backend of every FlashConv built from now on (GPU only; CPU always uses e3nn):
#   "flash" = FlashTP (flashTP_e3nn.uvu_TP), "oeq" = OpenEquivariance (TensorProductConv), "e3nn" = plain e3nn.
# Set it before building the model (scripts/train.py --tp_backend). All three give the same numbers; the weight
# layout is e3nn's, so a checkpoint trained with one backend loads with any other.
TP_BACKEND = "flash"
# Irreps the network may carry (set before building the model; scripts/train.py --irreps). None = every
# (l <= lmax, parity) the tensor products produce (0e, 0o, 1e, 1o for lmax 1); {(0, 1), (1, -1)} = only 0e + 1o
# (SevenNet-style: no pseudoscalars / pseudovectors), which drops the TP paths into 0o / 1e.
KEEP_IRREPS = None


def parse_irreps_keep(spec):
    """"0e,1o" -> {(0, 1), (1, -1)}; "" / None / "all" -> None."""
    if not spec or spec == "all":
        return None
    return {(o3.Irrep(x).l, o3.Irrep(x).p) for x in spec.split(",")}


def _kept(ir):
    return KEEP_IRREPS is None or (ir.l, ir.p) in KEEP_IRREPS


def bessel_basis(r, r_cut, n=8):
    """NequIP radial Bessel basis. r: (E,) -> (E, n)."""
    n_idx = torch.arange(1, n + 1, device=r.device, dtype=r.dtype)
    rr = r.clamp(min=1e-6).unsqueeze(-1)
    return math.sqrt(2.0 / r_cut) * torch.sin(n_idx * math.pi * rr / r_cut) / rr


def poly_cutoff(r, r_cut, p=6):
    """Polynomial envelope, 1 at r=0 -> 0 at r=r_cut (smooth). r: (E,) -> (E,)."""
    x = (r / r_cut).clamp(max=1.0)
    env = 1.0 - ((p + 1) * (p + 2) / 2) * x**p + p * (p + 2) * x**(p + 1) - (p * (p + 1) / 2) * x**(p + 2)
    return env * (r < r_cut).to(r.dtype)


def build_uvu(irreps_in: o3.Irreps, irreps_sh: o3.Irreps, lmax: int):
    """Channelwise (uvu) instructions for irreps_in (x) irreps_sh, keeping outputs up to lmax
    (both parities). Output multiplicity follows irreps_in (NequIP convention)."""
    out, instr = [], []
    for i, (mul, ir_in) in enumerate(irreps_in):
        for j, (_, ir_sh) in enumerate(irreps_sh):
            for ir in ir_in * ir_sh:
                if ir.l <= lmax and _kept(ir):
                    k = len(out)
                    out.append((mul, ir))
                    instr.append((i, j, k, "uvu", True))
    return o3.Irreps(out), instr


def reachable_hidden(tp_out: o3.Irreps, C: int, lmax: int) -> o3.Irreps:
    """Hidden irreps = C copies of every (l<=lmax, parity) actually present in tp_out."""
    have = {(ir.l, ir.p) for _, ir in tp_out}
    irs = []
    for l in range(lmax + 1):
        for p in (1, -1):
            if (l, p) in have and _kept(o3.Irrep(l, p)):
                irs.append((C, (l, p)))
    return o3.Irreps(irs)


def make_gate(hidden: o3.Irreps) -> Gate:
    """Standard NequIP gate for `hidden` irreps (silu/tanh on scalars, sigmoid gates on l>0)."""
    scalars = o3.Irreps([(m, ir) for m, ir in hidden if ir.l == 0])
    gated = o3.Irreps([(m, ir) for m, ir in hidden if ir.l > 0])
    gates = o3.Irreps([(m, o3.Irrep(0, 1)) for m, _ in gated])
    act_scalars = [torch.nn.functional.silu if ir.p == 1 else torch.tanh for _, ir in scalars]
    act_gates = [torch.sigmoid for _ in gates]
    return Gate(scalars, act_scalars, gates, act_gates, gated)


class FlashConv(nn.Module):
    """One NequIP-style interaction: radial-weighted channelwise TP message (FlashTP) +
    self-connection + gate, with optional residual. Falls back to e3nn if flash disabled."""

    def __init__(self, irreps_in, irreps_sh, C, lmax, n_radial, use_flash=True, radial_hidden=64):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_sh = o3.Irreps(irreps_sh)
        tp_out, instr = build_uvu(self.irreps_in, self.irreps_sh, lmax)
        self.tp_out = tp_out
        gate = make_gate(reachable_hidden(tp_out, C, lmax))
        self.gate = gate
        self.irreps_out = gate.irreps_out

        # e3nn TP: source of weight_numel + exact fallback / reference
        self.e3tp = o3.TensorProduct(self.irreps_in, self.irreps_sh, tp_out, instr,
                                     shared_weights=False, internal_weights=False)
        self.weight_numel = self.e3tp.weight_numel
        self.backend = TP_BACKEND if use_flash else "e3nn"
        if self.backend == "flash" and not _HAS_FLASH:
            self.backend = "e3nn"
        if self.backend == "flash" and any(mul % 32 for mul, _ in list(self.irreps_in) + list(tp_out)):
            raise ValueError(f"FlashTP needs every multiplicity to be a multiple of 32 (warp size), got {self.irreps_in}"
                             f" -> {tp_out}; use --tp_backend oeq or e3nn for this width")
        if self.backend == "oeq" and not _HAS_OEQ:
            raise ImportError("tp backend 'oeq' requested but openequivariance is not installed")
        self.use_flash = self.backend == "flash"   # kept for old code that toggles conv.use_flash
        self._flash = None  # built lazily on cuda (kernels are device/dtype specific)
        self._oeq = None
        self._instr = instr

        self.radial = FullyConnectedNet([n_radial, radial_hidden, radial_hidden, self.weight_numel],
                                        torch.nn.functional.silu)
        self.lin = o3.Linear(tp_out, gate.irreps_in)
        self.sc = o3.Linear(self.irreps_in, gate.irreps_in)
        self.residual = (self.irreps_out == self.irreps_in)

    def _get_flash(self, device, dtype):
        if self._flash is None:
            self._flash = flashTP_e3nn.uvu_TP(self.irreps_in, self.irreps_sh, self.tp_out,
                                              self._instr, device=device, dtype=dtype)
        return self._flash

    def _get_oeq(self, dtype):
        if self._oeq is None:
            tpp = _OEQProblem(self.irreps_in, self.irreps_sh, self.tp_out, self._instr,
                              irrep_dtype=torch_to_oeq_dtype(dtype), weight_dtype=torch_to_oeq_dtype(dtype),
                              shared_weights=False, internal_weights=False)
            self._oeq = _OEQConv(tpp, torch_op=True, deterministic=False)
        return self._oeq

    def message_aggregate(self, x, edge_src, edge_dst, sh, weight, n_out):
        """Gather -> channelwise TP -> scatter-add to nodes. Returns (n_out, tp_out.dim)."""
        if edge_src.numel() == 0:
            return torch.zeros(n_out, self.tp_out.dim, device=x.device, dtype=x.dtype)
        if self.backend == "oeq" and x.is_cuda:
            # OpenEquivariance: rows = receiving node (dst), cols = sending node (src); int64 indices
            return self._get_oeq(x.dtype)(x, sh, weight, edge_dst.to(torch.int64), edge_src.to(torch.int64))
        if self.use_flash and x.is_cuda:
            ftp = self._get_flash(x.device, x.dtype)
            return ftp(x, sh, weight, edge_src.to(torch.int32), edge_dst.to(torch.int32))
        m = self.e3tp(x[edge_src], sh, weight)
        out = torch.zeros(n_out, m.shape[1], device=x.device, dtype=x.dtype)
        out.scatter_add_(0, edge_dst[:, None].expand(-1, m.shape[1]), m)
        return out

    def forward(self, x, edge_src, edge_dst, sh, radial):
        weight = self.radial(radial)
        msg = self.message_aggregate(x, edge_src, edge_dst, sh, weight, x.shape[0])
        out = self.gate(self.lin(msg) + self.sc(x))
        if self.residual:
            out = out + x
        return out

    def delta(self, x, edge_src, edge_dst, sh, radial):
        """Message-driven part of the update only: gate(lin(msg) + sc(x)) - gate(sc(x)).
        Exactly zero for a node without edges (no self-connection-only change)."""
        weight = self.radial(radial)
        msg = self.message_aggregate(x, edge_src, edge_dst, sh, weight, x.shape[0])
        z = self.sc(x)
        return self.gate(self.lin(msg) + z) - self.gate(z)
