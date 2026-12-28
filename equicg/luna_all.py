"""Every equivariant operation of a built model computed by LunaEquivariance (LunaTP) on the GPU. The speeds in the paper were measured this way.
  luna_all.convert(net) -> counts;  luna_all.revert(net).   Needs LunaEquivariance 0.3.0 (https://github.com/HPC-AI-Team/LunaEquivariance).
Only the class of the submodules is swapped: parameters, their names, buffers and checkpoints are untouched, CPU tensors use the original code.
  FlashConv  message + sum over edges          -> fused uvu convolution
  AtomMsg    (w_l s_b) Y_l summed over edges   -> the same thing as a uvu convolution of C x 0e with Y; fused (was plain PyTorch)
  GeoPool    TP(atom, Y) summed over the block -> fused uvu convolution atom -> block (attention and envelope go into the weights)
  o3.Linear, Gate, other o3.TensorProduct, spherical harmonics -> the Luna versions
Not equivariant tensor operations, so no Luna version: radial MLPs, Wigner rotation of the atom features, sum pooling, scalar layers."""
import sys
import torch
from e3nn import o3
from e3nn.nn import Gate
import LunaEquivariance.lunatp as L
from LunaEquivariance.modules.gate import LunaEqGate
from LunaEquivariance.modules.spherical_harmonics import LunaEqSphericalHarmonics
from LunaEquivariance.nn.gate.interface import gate as _gate
from LunaEquivariance.o3.linear.interface import linear as _linear
from LunaEquivariance.o3.linear.metadata import LinearKernelConfig
from .nn import build_uvu

_OPS, _GRAPHS = {}, []   # prepared LunaTP paths (shared by all layers with the same irreps); last graphs (src, dst, versions, n, order, graph)


def luna_op(irreps_in, irreps_sh, irreps_out, instr, dtype):
    key = (str(irreps_in), str(irreps_sh), str(irreps_out), tuple(tuple(i) for i in instr), dtype)
    if key not in _OPS:
        _OPS[key] = L.prepare_tensor_product(irreps_in, irreps_sh, irreps_out, instr, shared_weights=False, dtype=dtype, convolution=True)
    return _OPS[key]


def luna_graph(src, dst, n):
    """LunaTP topology of an edge list (cached by tensor identity and version) -> (order or None, graph); order sorts by dst"""
    for g in _GRAPHS:
        if g[0] is src and g[1] is dst and g[2] == (src._version, dst._version) and g[3] == n:
            return g[4], g[5]
    with torch.no_grad():
        order = torch.argsort(dst, stable=True) if bool((dst[1:] < dst[:-1]).any()) else None
        s, d = (src, dst) if order is None else (src[order], dst[order])
        graph = L.make_graph(s.contiguous(), d.contiguous(), n)
    _GRAPHS.append((src, dst, (src._version, dst._version), n, order, graph))
    if len(_GRAPHS) > 4:
        _GRAPHS.pop(0)
    return order, graph

_C = {}                # prepared kernels, shared by all modules with the same layout
_SUB, _STOCK_SH = {}, {}


def _get(key, make):
    if key not in _C: _C[key] = make()
    return _C[key]


def conv(ir_in, ir_sh, ir_out, instr, x, sh, w, src, dst, n):
    op = luna_op(ir_in, ir_sh, ir_out, [tuple(i)[:5] for i in instr], x.dtype)
    order, g = luna_graph(src, dst, n)
    if order is not None: sh, w = sh.index_select(0, order), w.index_select(0, order)
    return L.tensor_product_conv(x.contiguous(), sh.contiguous(), w.contiguous(), graph=g, config=op)


def f_linear(self, features, weight=None, bias=None):
    if not features.is_cuda or weight is not None or bias is not None or not self.internal_weights: return self._base.forward(self, features, weight, bias)
    k = ("lin", str(self.irreps_in), str(self.irreps_out), tuple(tuple(i) for i in self.instructions), self.weight.dtype)
    return _linear(features, self.weight, self.bias, config=_get(k, lambda: LinearKernelConfig(self, dtype=self.weight.dtype)))


def f_gate(self, features):
    if not features.is_cuda: return self._base.forward(self, features)
    g = _get(("gate", str(self.irreps_in), str(self.irreps_out), features.dtype), lambda: LunaEqGate(gate=self, dtype=features.dtype))
    return _gate(features, layout=g.meta, kernel_cache=g.kernel_cache)


def f_tp(self, x, y, weight=None):
    if not x.is_cuda: return self._base.forward(self, x, y, weight)
    k = ("tp", str(self.irreps_in1), str(self.irreps_in2), str(self.irreps_out), tuple(tuple(i)[:5] for i in self.instructions), self.shared_weights, x.dtype)
    op = _get(k, lambda: L.prepare_tensor_product(self.irreps_in1, self.irreps_in2, self.irreps_out, [tuple(i)[:5] for i in self.instructions],
                                                  shared_weights=self.shared_weights, dtype=x.dtype))
    return L.tensor_product(x.contiguous(), y.contiguous(), self.weight if weight is None else weight, config=op)


def f_message(self, x, src, dst, sh, weight, n):
    if not x.is_cuda or src.numel() == 0: return self._base.message_aggregate(self, x, src, dst, sh, weight, n)
    return conv(self.irreps_in, self.irreps_sh, self.tp_out, self.e3tp.instructions, x, sh, weight, src, dst, n)


def f_atommsg(self, s, src, dst, vec):
    if not s.is_cuda or src.numel() == 0: return self._base.forward(self, s, src, dst, vec)
    m = sys.modules[self._base.__module__]
    Na, C = s.shape[0], self.C; r = vec.norm(dim=-1)
    Y = m.sh_of(self.irreps_sh, vec, self.eps)
    w = self.radial(m.bessel_basis(r, self.r, self.n_radial) * m.poly_cutoff(r, self.r)[:, None])       # (E, (lmax+1) C): l, then channel = uvu weights
    ir = o3.Irreps(f"{C}x0e"); out, instr = build_uvu(ir, self.irreps_sh, self.lmax)
    a = conv(ir, self.irreps_sh, out, instr, s, Y.to(s.dtype), w.to(s.dtype), src, dst, Na) * self.norm
    return [a[:, C * l * l:C * (l + 1) ** 2].reshape(Na, C, 2 * l + 1) for l in range(self.lmax + 1)]


def f_geopool(self, x, atom2mol, rel_vec, M):
    if not x.is_cuda or self.iters != 1: return self._base.forward(self, x, atom2mol, rel_vec, M)
    sh = sys.modules[self._base.__module__].sh_of(self.irreps_sh, rel_vec, self.eps)
    radial, env = self.radial_features(rel_vec, atom2mol, M); w = self.radial(radial)
    if self.attn: w = w * torch.sigmoid(self.attn_mlps[0](torch.cat([self.attn_lin(x), radial], dim=-1)))
    if env is not None: w = w * env[:, None]
    Na = x.shape[0]; n = max(Na, M)
    return conv(self.irreps_in, self.irreps_sh, self.tp.irreps_out, self.tp.instructions, x, sh, w, torch.arange(Na, device=x.device), atom2mol, n)[:M]


def luna_sh(stock):
    def sh_of(irreps_sh, vec, eps=0.0):
        if not vec.is_cuda: return stock(irreps_sh, vec, eps)
        if eps > 0: vec = vec / torch.sqrt((vec * vec).sum(-1, keepdim=True) + eps * eps)
        f = _get(("sh", str(irreps_sh), eps > 0, vec.dtype), lambda: LunaEqSphericalHarmonics(o3.Irreps(irreps_sh), normalize=not eps > 0, normalization="component", dtype=vec.dtype))
        return f(vec.contiguous())
    return sh_of


def _swap(m, **methods):
    base = type(m)
    if base not in _SUB: _SUB[base] = type("Luna" + base.__name__, (base,), dict(methods, _base=base, __module__=__name__))
    m.__class__ = _SUB[base]


def set_sh(on):
    """the spherical harmonics are a module-level function: switched for all loaded cg.* / equicg.* modules"""
    for name, mod in list(sys.modules.items()):
        if name.split(".")[0] in ("cg", "equicg") and name != __name__ and hasattr(mod, "sh_of"):
            s = _STOCK_SH.setdefault(name, mod.sh_of); mod.sh_of = luna_sh(s) if on else s


def convert(net, sh=True):
    n = {}; inner = set(); mods = dict(net.named_modules())
    for k, m in mods.items():              # tensor products that the fused convolutions replace
        if type(m).__name__ == "FlashConv": inner.add(id(m.e3tp))
        if type(m).__name__ == "GeoPool" and m.iters == 1: inner.add(id(m.tp))
        if isinstance(m, Gate): inner.update(id(q) for q in m.modules() if q is not m)
    for k, m in mods.items():
        t = type(m).__name__
        if hasattr(m, "_base") or id(m) in inner: continue
        if t == "FlashConv": _swap(m, message_aggregate=f_message)
        elif t == "AtomMsg": _swap(m, forward=f_atommsg)
        elif t == "GeoPool": _swap(m, forward=f_geopool)
        elif type(m) is o3.Linear: _swap(m, forward=f_linear)
        elif type(m) is Gate: _swap(m, forward=f_gate)
        elif type(m) is o3.TensorProduct: _swap(m, forward=f_tp)
        else: continue
        n[t] = n.get(t, 0) + 1
    if sh: set_sh(True)
    return n


def revert(net):
    for m in net.modules():
        if hasattr(m, "_base"): m.__class__ = m._base
    set_sh(False)
