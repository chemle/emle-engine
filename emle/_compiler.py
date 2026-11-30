# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""
JIT-compilation of EMLE composite models (backend + embedding) into a
self-contained TorchScript `.pt` file conforming to the torchani-amber
custom ML/MM contract (``compute_mlmm`` method).
"""

from typing import List, Optional, Tuple, Union

import torch as _torch
from torch import Tensor as _Tensor

from .models._utils import _sanitize_alpha_mode, _sanitize_max_static_L


class _CustomMLMMWrapper(_torch.nn.Module):
    """Adapts an EMLE composite (ANI2xEMLE / MACEEMLE) to the torchani-amber
    ``compute_mlmm`` contract.

    The composite returns ``(E_vac, E_static, E_induced)`` in Hartree; this
    wrapper sums them into a scalar total energy and unpacks the
    ``species_coords`` tuple used by torchani-amber.

    ``atomic``, ``ensemble_values`` and ``molecule_idxs`` mirror the TorchANI
    ``forward`` signature required by the contract. Only their defaults
    (``False``, ``False``, ``None``) are supported; any other value raises.
    """

    def __init__(self, composite: _torch.nn.Module):
        super().__init__()
        self._composite = composite

    @_torch.jit.export
    def compute_mlmm(
        self,
        species_coords: Tuple[_Tensor, _Tensor],
        mm_coords: _Tensor,
        mm_charges: _Tensor,
        cell: Optional[_Tensor],
        pbc: Optional[_Tensor],
        charge: int,
        atomic: bool = False,
        ensemble_values: bool = False,
        molecule_idxs: Optional[_Tensor] = None,
    ) -> _Tensor:
        if atomic:
            raise ValueError("compute_mlmm does not support 'atomic=True'")
        if ensemble_values:
            raise ValueError("compute_mlmm does not support 'ensemble_values=True'")
        if molecule_idxs is not None:
            raise ValueError("compute_mlmm does not support 'molecule_idxs'")
        atomic_numbers, xyz_qm = species_coords
        # torch.jit.load(map_location=...) moves tensors but does not rewrite
        # stored torch.device attributes.  Sync EMLE's _device from the actual
        # tensor device so the model is device-agnostic at load time.
        d = xyz_qm.device
        self._composite._emle._device = d
        self._composite._emle._emle_base._device = d
        energies = self._composite(
            atomic_numbers, mm_charges, xyz_qm, mm_coords, cell, charge
        )
        return energies.sum()

    def forward(
        self,
        species_coords: Tuple[_Tensor, _Tensor],
        mm_coords: _Tensor,
        mm_charges: _Tensor,
        cell: Optional[_Tensor],
        pbc: Optional[_Tensor],
        charge: int,
        atomic: bool = False,
        ensemble_values: bool = False,
        molecule_idxs: Optional[_Tensor] = None,
    ) -> _Tensor:
        return self.compute_mlmm(
            species_coords,
            mm_coords,
            mm_charges,
            cell,
            pbc,
            charge,
            atomic,
            ensemble_values,
            molecule_idxs,
        )


class EMLECompiler:
    """Builds and JIT-compiles an EMLE composite model (in-vacuo backend +
    EMLE embedding head) into a TorchScript ``.pt`` file conforming to the
    torchani-amber custom ML/MM contract.

    Three in-vacuo backends are scriptable: ``torchani``, ``mace``, and
    ``deepmd`` (DeePMD-kit v3 PyTorch backend, ``.pth`` TorchScript models
    only). Runtime-only backends (ACE, SQM, ORCA, XTB, Sander,
    external, and DeePMD TensorFlow ``.pb`` models) cannot be compiled to a
    self-contained ``.pt`` and are rejected.
    """

    _supported_backends = ("torchani", "mace", "emle-mace", "deepmd")

    def __init__(
        self,
        *,
        backend: str = "torchani",
        model: Optional[str] = None,
        method: str = "electrostatic",
        alpha_mode: Optional[str] = None,
        mm_charges: Optional[Union[List[float], Tuple[float, ...]]] = None,
        qm_charge: int = 0,
        ani2x_model_index: Optional[int] = None,
        mace_model: Optional[str] = None,
        deepmd_model: Optional[str] = None,
        max_static_L: int = 0,
        use_dipoles: Optional[bool] = None,
        device: Optional[str] = None,
    ):
        """
        Parameters
        ----------
        backend : str
            In-vacuo ML backend. One of ``"torchani"``, ``"mace"``, or
            ``"deepmd"``.

        model : str, optional
            Path to a custom EMLE model parameter file. If ``None``, the
            default model for the chosen ``alpha_mode`` is used.

        method : str
            EMLE embedding method: ``"electrostatic"``, ``"mechanical"``,
            ``"nonpol"``, or ``"mm"``.

        alpha_mode : str, optional
            Polarizability mode: ``"fixed"`` or ``"flexible"``. Defaults
            to ``"fixed"`` when omitted. For the ``"emle-mace"`` backend,
            ``"flexible"`` requires a MACE model with the ``k_alpha`` head.

        mm_charges : list of float, optional
            Per-atom MM charges for the ML region (only used when
            ``method="mm"``). These are NOT the runtime MM point-charges;
            those are fed through ``compute_mlmm`` every step.

        qm_charge : int
            ML system net charge.

        ani2x_model_index : int, optional
            Index into the ANI-2x ensemble (0-7). ``None`` uses the full
            ensemble. Only relevant for ``backend="torchani"``.

        mace_model : str, optional
            MACE model name (``"mace-off23-small"`` etc.) or path to a
            local MACE model file. Relevant for ``backend="mace"`` and
            ``backend="emle-mace"``. For ``"emle-mace"`` this must be a
            path to an ``EnergyEMLEMACE`` checkpoint (i.e. a MACE model
            that also predicts EMLE properties — valence widths, core
            charges, total charges, atomic dipoles). Vanilla MACE-OFF23
            checkpoints are not valid inputs for ``"emle-mace"``.

        deepmd_model : str, optional
            Path to a DeePMD-kit v3 PyTorch-backend ``.pth`` (TorchScript)
            model file. Only relevant for ``backend="deepmd"``. TensorFlow
            ``.pb`` models are not scriptable and must be used through the
            runtime DeePMD backend.

        max_static_L : int
            Only relevant for ``backend="emle-mace"``. Highest static
            multipole order included in the electrostatic energy: 0 =
            charges only, 1 = +dipoles, 2 = +quadrupoles. Must be 0 for any
            other backend.

        use_dipoles : bool, optional
            Deprecated, use ``max_static_L=1`` instead. When ``True``,
            ``max_static_L`` is raised to at least 1.

        device : str, optional
            ``"cpu"`` or ``"cuda"``. Defaults to CPU.
        """
        if backend not in self._supported_backends:
            raise ValueError(
                f"backend={backend!r} is not scriptable. "
                f"Supported backends for compilation: {self._supported_backends}"
            )

        max_static_L = _sanitize_max_static_L(max_static_L, use_dipoles)
        if max_static_L > 0 and backend != "emle-mace":
            raise ValueError("'max_static_L' > 0 is only valid for backend='emle-mace'.")

        alpha_mode = _sanitize_alpha_mode(alpha_mode)

        self._device = _torch.device(device) if device else _torch.device("cpu")
        self._composite = self._build_composite(
            backend=backend,
            model=model,
            method=method,
            alpha_mode=alpha_mode,
            mm_charges=mm_charges,
            qm_charge=qm_charge,
            ani2x_model_index=ani2x_model_index,
            mace_model=mace_model,
            deepmd_model=deepmd_model,
            max_static_L=max_static_L,
        )

    def _build_composite(
        self,
        *,
        backend,
        model,
        method,
        alpha_mode,
        mm_charges,
        qm_charge,
        ani2x_model_index,
        mace_model,
        deepmd_model,
        max_static_L,
    ):
        if backend == "torchani":
            from .models import ANI2xEMLE

            return ANI2xEMLE(
                emle_model=model,
                emle_method=method,
                alpha_mode=alpha_mode,
                mm_charges=mm_charges,
                qm_charge=qm_charge,
                model_index=ani2x_model_index,
                device=self._device,
            )

        if backend == "mace":
            from .models import MACEEMLE

            return MACEEMLE(
                emle_model=model,
                emle_method=method,
                alpha_mode=alpha_mode,
                mm_charges=mm_charges,
                qm_charge=qm_charge,
                mace_model=mace_model,
                device=self._device,
            )

        if backend == "emle-mace":
            from .models import MACEEMLEJoint

            return MACEEMLEJoint(
                emle_model=model,
                emle_method=method,
                alpha_mode=alpha_mode,
                mm_charges=mm_charges,
                qm_charge=qm_charge,
                mace_model=mace_model,
                max_static_L=max_static_L,
                device=self._device,
            )

        from .models import DeePMDEMLE

        return DeePMDEMLE(
            emle_model=model,
            emle_method=method,
            alpha_mode=alpha_mode,
            mm_charges=mm_charges,
            qm_charge=qm_charge,
            deepmd_model=deepmd_model,
            device=self._device,
        )

    def compile(self, output_path: str) -> None:
        """Script the wrapped model and save it to ``output_path``."""
        wrapper = _CustomMLMMWrapper(self._composite).eval()
        scripted = _torch.jit.script(wrapper)
        scripted.save(output_path)
