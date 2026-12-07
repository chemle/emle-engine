# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""
EnergyEMLEMACE models evaluated with the CUDA kernels of Symmetrix
(https://github.com/wcwitt/symmetrix): the file it needs is extracted here
from the model and kept in the torch hub cache.

The kernels are compiled the first time they are needed, from emle/_csrc and
the sources of Symmetrix. These are downloaded to the torch hub cache, at the
commit _SYMMETRIX_COMMIT and checked against their SHA-256, unless the
environment variable SYMMETRIX_SOURCE points to a copy of them. The kernels support non-periodic configurations of
real atoms (no padding), every pair of which is a candidate neighbour.
"""

__all__ = ["SymmetrixEMLEMACE"]

import copy as _copy
import glob as _glob
import hashlib as _hashlib
import importlib.util as _importlib
import io as _io
import json as _json
import os as _os
import tempfile as _tempfile

import numpy as _np
import torch as _torch

from torch import Tensor
from typing import Dict, List, Optional

# Until Symmetrix can keep the second layer's L > 0, a commit of the branch
# mace-custom-shapes of a fork.
_SYMMETRIX = "https://github.com/kzinovjev/symmetrix"
_SYMMETRIX_COMMIT = "b69a2d4ef7bd59b6ecac431215783ab55bfc7e3b"
_SYMMETRIX_SHA256 = "1ed54ef6bd53039a6b285be58445ae475a5a4c639c16214be7d6b740c9229982"
_JSON_COMMIT = "55f93686c01528224f448c19128836e7df245f72"
_JSON_SHA256 = "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63"

_loaded = None


def _symmetrix_source():
    """The sources of Symmetrix to build against."""
    source = _os.environ.get("SYMMETRIX_SOURCE")
    if source is None:
        import tarfile as _tarfile
        import urllib.request as _request

        directory = _os.path.join(_torch.hub.get_dir(), "emle_symmetrix")
        source = _os.path.join(directory, "symmetrix-" + _SYMMETRIX_COMMIT)
        # Its submodule nlohmann/json, of which this file is needed, is not in
        # the archive of the repository.
        json = _os.path.join(
            source, "libsymmetrix/external/json/single_include/nlohmann/json.hpp"
        )
        urls = (
            f"{_SYMMETRIX}/archive/{_SYMMETRIX_COMMIT}.tar.gz",
            f"https://raw.githubusercontent.com/nlohmann/json/{_JSON_COMMIT}/"
            "single_include/nlohmann/json.hpp",
        )

        def download(url, sha256):
            with _request.urlopen(url, timeout=30) as response:
                data = response.read()
            if _hashlib.sha256(data).hexdigest() != sha256:
                raise RuntimeError(f"{url} does not have the SHA-256 {sha256}")
            return data

        try:
            # Under other names first: other processes may be doing the same.
            if not _os.path.isdir(source):
                _os.makedirs(directory, exist_ok=True)
                data = download(urls[0], _SYMMETRIX_SHA256)
                with _tempfile.TemporaryDirectory(dir=directory) as tmp:
                    with _tarfile.open(fileobj=_io.BytesIO(data)) as tar:
                        tar.extractall(tmp, filter="data")
                    if not _os.path.isdir(source):
                        _os.rename(_os.path.join(tmp, _os.listdir(tmp)[0]), source)
            if not _os.path.isfile(json):
                _os.makedirs(_os.path.dirname(json), exist_ok=True)
                data = download(urls[1], _JSON_SHA256)
                with open(f"{json}.{_os.getpid()}", "wb") as f:
                    f.write(data)
                _os.replace(f"{json}.{_os.getpid()}", json)
        except OSError as e:
            raise RuntimeError(
                f"Could not download the sources of Symmetrix ({e}). On a machine "
                f"with internet access, download\n  {urls[0]}\n  {urls[1]}\n"
                f"Unpack the first in {directory}, which gives\n  {source}\n"
                f"and store the second as\n  {json}"
            ) from e
    tables = _os.path.join(
        source, "libsymmetrix", "source", "mace_foundation_tables.hpp"
    )
    # L_out: what the kernels of upstream Symmetrix lack.
    if not _os.path.isfile(tables) or "L_out" not in open(tables).read():
        raise RuntimeError(
            f"SYMMETRIX_SOURCE must point to the sources of {_SYMMETRIX} at "
            f"{_SYMMETRIX_COMMIT}, not to those of upstream Symmetrix"
        )
    return source


def _load_ops(shape):
    # shortcut: the kernels are compiled for one model shape, so a process can
    # use one shape; give each shape its own operator name to lift this.
    global _loaded
    if _loaded is not None:
        if _loaded != shape:
            raise RuntimeError(
                f"Symmetrix is already loaded for Shape<{_loaded}>, not Shape<{shape}>"
            )
        return
    from torch.utils import cpp_extension as _cpp_extension

    if _cpp_extension.CUDA_HOME is None:
        raise RuntimeError(
            "The kernels of Symmetrix need a CUDA toolkit matching PyTorch's: "
            "set CUDA_HOME to its location."
        )
    source = _symmetrix_source()
    here = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "_csrc")
    archs = sorted(
        "%d%d" % _torch.cuda.get_device_capability(i)
        for i in range(_torch.cuda.device_count())
    )
    _cpp_extension.load(
        name="emle_symmetrix_cuda_"
        + "_".join(archs + shape.replace("false", "0").split(",")),
        sources=[
            _os.path.join(here, "symmetrix_ops.cpp"),
            _os.path.join(here, "symmetrix.cu"),
        ],
        extra_include_paths=[
            _os.path.join(source, "libsymmetrix", "source"),
            _os.path.join(source, "symmetrix", "source", "cpp", "mace_foundation"),
        ]
        + _glob.glob(
            _os.path.join(_cpp_extension.CUDA_HOME, "targets", "*", "include")
        ),
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "--use_fast_math",
            *("-DEMLE_SHAPE_%s=%s" % kv for kv in zip("ABCDE", shape.split(","))),
        ],
        extra_ldflags=["-lcublas"],
        is_python_module=False,
    )
    _loaded = shape


def _offsets(irreps):
    """l -> (offset, multiplicity) for irreps in which each l appears once"""
    out, offset = {}, 0
    for mul, ir in irreps:
        if ir.l in out:
            raise RuntimeError(f"Irreps {irreps} repeat l={ir.l}.")
        out[ir.l] = (offset, mul)
        offset += mul * ir.dim
    return out


def _blocks(f, irreps_in, irreps_out):
    """Matrices W[l][k_in, k_out] of the equivariant linear map f, read off its
    action on the m=0 component of each input channel, so that no assumption is
    made about e3nn's normalizations."""
    off_in, off_out = _offsets(irreps_in), _offsets(irreps_out)
    rows = [(l, k) for l, (_, mul) in off_in.items() for k in range(mul)]
    x = _torch.zeros(len(rows) + 1, irreps_in.dim, dtype=_torch.float64)
    for row, (l, k) in enumerate(rows):
        x[row, off_in[l][0] + k * (2 * l + 1)] = 1.0
    with _torch.no_grad():
        y = f(x).numpy(force=True)
    if _np.abs(y[-1]).max() > 0:
        raise RuntimeError("Linear maps with a bias are not supported.")
    blocks, row = {}, 0
    for l, (_, mul) in off_in.items():
        if l in off_out:
            o, mul_out = off_out[l]
            blocks[l] = y[row : row + mul, o : o + mul_out * (2 * l + 1) : 2 * l + 1]
        row += mul
    return blocks


def _current_emle_model(model):
    """Rebuild an EnergyEMLEMACE model saved by an older emle-mace with the
    installed one, as MACEEMLEJoint does, so that it has all attributes."""
    attributes = ("_col_q_core", "use_fixed_q_core", "use_s_cap", "k_alpha_cap_hi")
    if all(hasattr(model, a) for a in attributes):
        return model
    from emle_mace.models import EnergyEMLEMACE
    from emle_mace.tools.model_utils import extract_config_emle_mace_model

    config = extract_config_emle_mace_model(model)
    if "error" in config:
        raise RuntimeError(f"Failed to extract model config: {config['error']}")
    current = EnergyEMLEMACE(**config).double()
    current.load_state_dict(model.state_dict(), strict=False)
    return current.eval()


def _extract_emle_readouts(model, elements):
    """The part of an EnergyEMLEMACE model after the second-layer product M1:

        H2[l]  = M1[l] @ H2_weights_for_M1[l] + M0[l] @ H2_weights_for_M0[a][l]
        out    = M0[l] @ readout_1_weights[l]  +  gated readout of H2,

    where a is the element, each product acts on the channel index for every m,
    and the gated readout is, with s = H2[0] @ readout_2_weights_1[0] holding
    the hidden scalars followed by the gates of l = 1, 2, ...,

        out[0] += c_s silu(s_scalars) @ readout_2_weights_2[0]
        out[l] += (H2[l] @ readout_2_weights_1[l] * c_g silu(s_gates_l)) @ readout_2_weights_2[l].

    out is the sum of the readouts for each atom, [scalars, 1o, 2e] in e3nn's
    component order; out[0] has the columns listed in "columns", the first
    being the energy without the atomic energies (the model's "interaction_energy").
    The per-element caps, the total-charge correction and the k_alpha mapping
    that turn these columns into the model's outputs are not applied; their
    parameters are stored alongside.
    """
    inter_1 = model.interactions[1]
    prod_0, prod_1 = model.products
    readout_2 = model.readouts[-1]
    gate = readout_2.equivariant_nonlin
    irreps_hidden = prod_0.linear.irreps_out
    irreps_last = prod_1.linear.irreps_out
    L_out = irreps_last.lmax
    num_types = len(model.atomic_numbers)
    eye = _torch.eye(num_types, dtype=_torch.float64)

    def matrices(blocks):
        return [blocks[l].tolist() for l in range(L_out + 1)]

    w0 = _blocks(prod_0.linear, prod_0.linear.irreps_in, irreps_hidden)
    H2_for_M1 = _blocks(prod_1.linear, prod_1.linear.irreps_in, irreps_last)
    H2_for_M0 = []
    for i in elements:
        skip = _blocks(
            lambda x, i=i: inter_1.skip_tp(x, eye[i].expand(len(x), -1)),
            irreps_hidden,
            irreps_last,
        )
        H2_for_M0.append(matrices({l: w0[l] @ skip[l] for l in skip}))

    num_out = {l: mul for l, (_, mul) in _offsets(readout_2.irreps_out).items()}
    if len(model.readouts) == 2:
        linear = model.readouts[0].linear
        r1 = _blocks(linear, linear.irreps_in, linear.irreps_out)
        readout_1 = matrices({l: w0[l] @ r1[l] for l in r1})
    else:  # use_last_readout_only
        readout_1 = [
            _np.zeros((irreps_hidden[0].mul, num_out[l])).tolist()
            for l in range(L_out + 1)
        ]

    for acts in (gate.act_scalars, gate.act_gates):
        if any(act.f is not _torch.nn.functional.silu for act in acts.acts if act):
            raise RuntimeError("Only SiLU readout activations are supported.")
    lin_1, lin_2 = readout_2.linear_1, readout_2.linear_2
    weights_1 = _blocks(lin_1, lin_1.irreps_in, lin_1.irreps_out)
    weights_2 = _blocks(lin_2, lin_2.irreps_in, lin_2.irreps_out)
    num_hidden = [gate.irreps_scalars.dim] + [mul for mul, _ in gate.irreps_gated]
    if [ir.l for _, ir in gate.irreps_gated] != list(range(1, L_out + 1)):
        raise RuntimeError(f"Unsupported gated irreps {gate.irreps_gated}.")

    def per_element(name):
        return getattr(model, name).double()[elements].tolist()

    def cap(name):
        if not getattr(model, f"use_{name}"):
            return None
        return [per_element(f"{name}_lo"), per_element(f"{name}_hi")]

    columns = {
        "energy": 0,
        "valence_widths": 1,
        "core_charges": model._col_q_core,
        "charges": model._col_charges,
        "k_alpha": model._col_k_alpha,
    }
    return {
        "L_out": L_out,
        "num_out": [num_out[l] for l in range(L_out + 1)],
        "columns": columns,
        "H2_weights_for_M0": H2_for_M0,
        "H2_weights_for_M1": matrices(H2_for_M1),
        "readout_1_weights": readout_1,
        "readout_2_num_hidden": num_hidden,
        "readout_2_weights_1": matrices(weights_1),
        "readout_2_weights_2": matrices(weights_2),
        "readout_2_scale_factor": gate.act_scalars.acts[0].cst,
        "readout_2_gate_scale_factor": (
            gate.act_gates.acts[0].cst if L_out > 0 else 1.0
        ),
        "core_charges_fixed": (
            per_element("q_core_fixed") if model.use_fixed_q_core else None
        ),
        "valence_widths_cap": cap("s_cap"),
        "core_charges_cap": None if model.use_fixed_q_core else cap("q_core_cap"),
        "charges_cap": cap("q_cap"),
        "k_alpha_cap": (
            [
                model.k_alpha_cap_lo,
                model.k_alpha_cap_hi,
                model.k_alpha_cap_a,
                model.k_alpha_cap_z0,
            ]
            if model.use_flexible_alpha and model.k_alpha_cap_hi > 0
            else None
        ),
        "a_Thole": model.a_Thole.item(),
        "alpha_v_ratios": per_element("elements_alpha_v_ratios"),
        "quadrupole_to_cartesian": model.quad_to_cartesian.double().tolist(),
    }


def _extract_symmetrix(model_file):
    """Symmetrix model data of the EnergyEMLEMACE model in model_file: the keys
    of a standard MACE, whose readouts give the energy, and all the readouts
    under "emle" (see _extract_emle_readouts)."""
    from e3nn import o3
    from mace.modules.blocks import (
        LinearReadoutBlock,
        NonLinearReadoutBlock,
        RealAgnosticResidualInteractionBlock,
        ScaleShiftBlock,
    )

    # Symmetrix's extractor, from its sources: the package need not be installed.
    spec = _importlib.spec_from_file_location(
        "extract_mace_data",
        _os.path.join(
            _symmetrix_source(),
            "symmetrix",
            "source",
            "symmetrix",
            "extract_mace_data.py",
        ),
    )
    extract_mace_data = _importlib.module_from_spec(spec)
    spec.loader.exec_module(extract_mace_data)
    extract_mace_data = extract_mace_data.extract_mace_data

    model = _torch.load(model_file, map_location="cpu", weights_only=False).double()
    model = _current_emle_model(model)
    if isinstance(model.interactions[0], RealAgnosticResidualInteractionBlock):
        raise RuntimeError("A residual first interaction is not supported.")

    # Symmetrix expects scale_shift and the scalar readouts of a standard MACE:
    # give it a copy that has them, holding the scalar part of the model's
    # readouts that gives the energy (the first output).
    readout = model.readouts[-1]
    if readout.equivariant_nonlin.irreps_scalars.dim != 16:
        raise RuntimeError("Symmetrix supports readouts with 16 hidden scalars only.")
    scalars = o3.Irreps([(model.products[0].linear.irreps_out[0].mul, (0, 1))])

    def scalar_weights(linear, columns):
        return linear.weight_view_for_instruction(0)[:, columns].flatten()

    standard = _copy.copy(model)
    standard._modules = dict(model._modules)
    standard.scale_shift = ScaleShiftBlock(scale=1.0, shift=0.0)
    product = _copy.copy(model.products[1])
    product._modules = dict(product._modules)
    product.linear = o3.Linear(scalars, scalars)
    readout_1 = LinearReadoutBlock(scalars)
    readout_2 = NonLinearReadoutBlock(
        scalars, o3.Irreps("16x0e"), _torch.nn.functional.silu
    )
    with _torch.no_grad():
        product.linear.weight.copy_(
            scalar_weights(model.products[1].linear, slice(None))
        )
        readout_1.linear.weight.zero_()  # use_last_readout_only
        if len(model.readouts) == 2:
            readout_1.linear.weight.copy_(
                scalar_weights(model.readouts[0].linear, 0)
            )
        readout_2.linear_1.weight.copy_(scalar_weights(readout.linear_1, slice(16)))
        readout_2.linear_2.weight.copy_(scalar_weights(readout.linear_2, 0))
    standard.products = _torch.nn.ModuleList([model.products[0], product])
    standard.readouts = _torch.nn.ModuleList([readout_1, readout_2])
    with _tempfile.TemporaryDirectory() as tmp:
        _torch.save(standard, f"{tmp}/model")
        # 256 spline points: errors below those of float32 at a quarter of the size.
        output = extract_mace_data(f"{tmp}/model", None, num_spline_points=256)
    zs = model.atomic_numbers.tolist()
    output["emle"] = _extract_emle_readouts(
        model, [zs.index(a) for a in output["atomic_numbers"]]
    )
    return output


def _extracted(model):
    """The Symmetrix file of a torch model, in the torch hub cache."""
    with open(model, "rb") as f:
        digest = _hashlib.file_digest(f, "sha256").hexdigest()
    directory = _os.path.join(_torch.hub.get_dir(), "emle_symmetrix")
    # v1: to be raised when the extracted data change.
    path = _os.path.join(directory, digest + "_v1.json")
    if not _os.path.isfile(path):
        _os.makedirs(directory, exist_ok=True)
        # Under another name first: other processes may start with this model.
        with open(f"{path}.{_os.getpid()}", "w") as f:
            _json.dump(_extract_symmetrix(model), f)
        _os.replace(f"{path}.{_os.getpid()}", path)
    return path


def _unpickle(state):
    _load_ops(state["_shape"])
    model = SymmetrixEMLEMACE.__new__(SymmetrixEMLEMACE)
    model.__setstate__(state)
    model._backbones = _torch.classes.emle_symmetrix.Backbones(state["_file"])
    return model


class SymmetrixEMLEMACE(_torch.nn.Module):
    """
    Stand-in for an EnergyEMLEMACE model: the features of the two layers come
    from torch.classes.emle_symmetrix.Backbones and the readouts are applied here.
    """

    def __init__(self, file, dtype=_torch.float32):
        super().__init__()
        file = _extracted(file)
        with open(file) as f:
            js = _json.load(f)
        emle = js["emle"]
        C = js["num_channels"]
        # Compile the kernels of Symmetrix for the shape of this model.
        CN = js.get("num_channels_node", C)
        self._shape = f"{C},{js['L_max']},{CN},false,{emle['L_out']}"
        _load_ops(self._shape)
        num_out: List[int] = emle["num_out"]
        if any(n != 1 for n in num_out[1:]):
            raise ValueError("Expected one output channel for each L > 0")

        self._file = _os.path.abspath(file)
        # Its own backbones: they keep the intermediates of the last call.
        self._backbones = _torch.classes.emle_symmetrix.Backbones(self._file)
        self._L: int = emle["L_out"]
        self.max_static_L: int = emle["L_out"]
        self._num_hidden: List[int] = emle["readout_2_num_hidden"]
        self._c_scalars: float = emle["readout_2_scale_factor"]
        self._c_gates: float = emle["readout_2_gate_scale_factor"]
        columns = emle["columns"]
        self._col_s: int = columns["valence_widths"]
        self._col_q_core: int = columns["core_charges"]
        self._col_q: int = columns["charges"]
        self._col_k_alpha: int = columns["k_alpha"]
        self.use_flexible_alpha: bool = columns["k_alpha"] >= 0

        def buffer(name, value, dt=dtype):
            self.register_buffer(name, _torch.tensor(value, dtype=dt))

        buffer("atomic_numbers", js["atomic_numbers"], _torch.int64)
        buffer("r_max", js["r_cut"], _torch.float64)
        buffer("a_Thole", emle["a_Thole"])
        buffer("elements_alpha_v_ratios", emle["alpha_v_ratios"])
        buffer("_quad_to_cartesian", emle["quadrupole_to_cartesian"])

        # Weights for each (L, M) component, padded with zeros to a common shape.
        L = self._L
        l_of_lm = [l for l in range(L + 1) for _ in range(2 * l + 1)]

        def padded(key, shape):
            out = _torch.zeros(len(l_of_lm), *shape, dtype=dtype)
            for lm, l in enumerate(l_of_lm):
                w = _torch.tensor(emle[key][l], dtype=dtype)
                out[lm, : w.shape[0], : w.shape[1]] = w
            return out

        # Symmetrix uses the vector from an atom to its neighbour, MACE the
        # opposite one, so that features of odd L have the opposite sign.
        buffer("_sign", [[[(-1.0) ** l] for l in l_of_lm]])
        n_hidden = sum(self._num_hidden)
        self.register_buffer(
            "_H2_M0",
            _torch.tensor(emle["H2_weights_for_M0"], dtype=dtype)[:, l_of_lm],
        )
        self.register_buffer("_H2_M1", padded("H2_weights_for_M1", (C, C)))
        self.register_buffer("_readout_1", padded("readout_1_weights", (C, num_out[0])))
        self.register_buffer("_weights_1", padded("readout_2_weights_1", (C, n_hidden)))
        self.register_buffer(
            "_weights_2",
            padded("readout_2_weights_2", (max(self._num_hidden), num_out[0])),
        )

        # Per-element caps [2, T] (lo, hi); hi = lo = 0 where there is no cap.
        T = len(js["atomic_numbers"])
        for name in ("valence_widths", "core_charges", "charges"):
            cap = emle[name + "_cap"]
            buffer("_cap_" + name, [[0.0] * T] * 2 if cap is None else cap)
        self._has_cap: Dict[str, bool] = {
            name: emle[name + "_cap"] is not None
            for name in ("valence_widths", "core_charges", "charges")
        }
        fixed = emle["core_charges_fixed"]
        self._fixed_q_core: bool = fixed is not None
        buffer("_q_core_fixed", [0.0] * T if fixed is None else fixed)
        k_cap = emle["k_alpha_cap"]
        self._k_alpha_cap: List[float] = [] if k_cap is None else k_cap

    def __reduce__(self):
        # Not __getstate__, which TorchScript would compile. A copy gets its
        # own backbones, once the kernels are loaded.
        state = self.__dict__.copy()
        del state["_backbones"]
        return _unpickle, (state,)

    def _capped(self, x: Tensor, name: str, cap: Tensor, types: Tensor) -> Tensor:
        if not self._has_cap[name]:
            return x
        lo = cap[0][types]
        w = cap[1][types] - lo
        return lo + w * _torch.sigmoid(4.0 * x / w)

    def forward(
        self, data: Dict[str, Tensor], compute_force: bool = False
    ) -> Dict[str, Optional[Tensor]]:
        positions = data["positions"]
        types = data["node_attrs"].argmax(dim=1)
        n = positions.shape[0]
        # Padding atoms, with no element, get -1, which the backbones reject.
        numbers = self.atomic_numbers[types].masked_fill(
            data["node_attrs"].sum(dim=1) == 0, -1
        )
        # "state" is the index of the configuration in its batch: there is a
        # backbone for each one, which keeps its atoms, since it can't read
        # them during CUDA graph capture.
        M0, M1, rows = self._backbones.forward(
            int(data["state"]), numbers, positions
        )

        # [n, (L+1)^2, C] in the order of the atoms
        C = M0.shape[1]
        blocks_0: List[Tensor] = []
        blocks_1: List[Tensor] = []
        for l in range(self._L + 1):
            a, b = n * l * l, n * (l + 1) * (l + 1)
            blocks_0.append(M0[a:b].view(n, 2 * l + 1, C))
            blocks_1.append(M1[a:b].view(n, 2 * l + 1, C))
        M0 = _torch.cat(blocks_0, dim=1)[rows] * self._sign
        M1 = _torch.cat(blocks_1, dim=1)[rows] * self._sign

        # See _extract_emle_readouts.
        H2 = _torch.einsum("nmc,mcd->nmd", M1, self._H2_M1) + _torch.einsum(
            "nmc,nmcd->nmd", M0, self._H2_M0[types]
        )
        out = _torch.einsum("nmc,mco->nmo", M0, self._readout_1)
        hidden = _torch.einsum("nmc,mch->nmh", H2, self._weights_1)
        nh = self._num_hidden
        scalars = out[:, 0] + (
            self._c_scalars * _torch.nn.functional.silu(hidden[:, 0, : nh[0]])
        ) @ self._weights_2[0, : nh[0]]
        vectors: List[Tensor] = []
        offset = nh[0]
        for l in range(1, self._L + 1):
            gates = self._c_gates * _torch.nn.functional.silu(
                hidden[:, 0, offset : offset + nh[l]]
            )
            offset += nh[l]
            lm = _torch.arange(l * l, (l + 1) * (l + 1), device=positions.device)
            gated = hidden[:, l * l : (l + 1) * (l + 1), : nh[l]] * gates[:, None, :]
            vectors.append(
                out[:, l * l : (l + 1) * (l + 1), 0]
                + _torch.einsum("nmh,mh->nm", gated, self._weights_2[lm, : nh[l], 0])
            )

        s = self._capped(
            scalars[:, self._col_s], "valence_widths", self._cap_valence_widths, types
        )
        if self._fixed_q_core:
            q_core = self._q_core_fixed[types]
        else:
            q_core = self._capped(
                scalars[:, self._col_q_core],
                "core_charges",
                self._cap_core_charges,
                types,
            )
        q = self._capped(scalars[:, self._col_q], "charges", self._cap_charges, types)
        q = q - (q.sum() - data["total_charge"]) / n
        if self._col_k_alpha < 0:
            k_alpha = _torch.ones_like(s)
        elif len(self._k_alpha_cap) == 0:
            k_alpha = (1.0 + scalars[:, self._col_k_alpha]) ** 2
        else:
            lo, hi, a, z0 = self._k_alpha_cap
            k_alpha = lo + (hi - lo) * _torch.sigmoid(
                a * scalars[:, self._col_k_alpha] + z0
            )

        mu: Optional[Tensor] = None
        theta: Optional[Tensor] = None
        if self._L >= 1:
            mu = vectors[0]
        if self._L >= 2:
            theta = _torch.einsum("kij,nk->nij", self._quad_to_cartesian, vectors[1])
        return {
            "interaction_energy": scalars[:, 0].sum().view(1),
            "valence_widths": s,
            "core_charges": q_core,
            "charges": q,
            "atomic_dipoles": mu,
            "atomic_quadrupoles": theta,
            "k_alpha": k_alpha,
        }
