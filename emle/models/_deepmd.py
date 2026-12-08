# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""DeePMDEMLE model implementation."""

__all__ = ["DeePMDEMLE"]

import os as _os

import ase as _ase
import torch as _torch

from typing import Final, List, Optional, Tuple, Union

from torch import Tensor

from ._emle import EMLE as _EMLE
from ._utils import _apply_cutoff


class DeePMDEMLE(_torch.nn.Module):
    """
    Combined DeePMD and EMLE model. Predicts the in vacuo DeePMD energy along
    with the static and induced EMLE energy components.

    Only DeePMD-kit v3 PyTorch-backend models (saved as TorchScript ``.pth``
    files via ``dp --pt freeze``) are supported, since the in-vacuo model is
    embedded as a submodule of a TorchScript-scripted composite. TensorFlow
    ``.pb`` models cannot be embedded this way and must be used through the
    runtime DeePMD backend (``emle._backends.DeePMD``).
    """

    # A flag for type inference. TorchScript doesn't support inheritance, so
    # we need to check for an object of type torch.nn.Module, and that it has
    # the required _is_emle attribute.
    _is_emle: Final[bool] = True

    # The properties are only available before the model is scripted.
    __jit_unused_properties__ = [
        "cutoff",
        "switch_width",
        "pme_overflow",
        "pme_capacity",
    ]

    def __init__(
        self,
        emle_model=None,
        emle_method="electrostatic",
        alpha_mode="fixed",
        mm_charges=None,
        qm_charge=0,
        deepmd_model=None,
        cutoff=None,
        switch_width=0.2,
        electrostatics="cutoff",
        pme_cutoff=12.0,
        pme_spacing=None,
        pme_order=None,
        pme_tolerance=2e-5,
        qm_images=False,
        device=None,
        dtype=None,
    ):
        """
        Constructor.

        Parameters
        ----------

        emle_model: str
            Path to a custom EMLE model parameter file. If None, then the
            default model for the specified 'alpha_mode' will be used.

        emle_method: str
            The desired embedding method. See :class:`emle.models.EMLE`.

        alpha_mode: str
            How atomic polarizabilities are calculated. See
            :class:`emle.models.EMLE`.

        mm_charges: List[float], Tuple[Float], numpy.ndarray, torch.Tensor
            List of MM charges for atoms in the QM region in units of mod
            electron charge. Required when ``emle_method="mm"``.

        qm_charge: int
            The charge on the QM region. Can also be passed via the forward
            method; the non-default value takes precedence.

        deepmd_model: str or list/tuple of str
            Path to a DeePMD-kit v3 PyTorch-backend ``.pth`` (TorchScript)
            model file. ``.pb`` (TensorFlow) models are not supported by this
            wrapper; use the runtime DeePMD backend instead. If a list (or
            tuple) of paths is given, the first one is used for the returned
            in-vacuo energy and the full ensemble drives query-by-committee
            force/energy deviation monitoring (exposed as ``_E_vac_qbc`` /
            ``_grads_qbc``).

        cutoff: float
            The QM/MM cutoff distance in Angstrom. This is only used when
            'preprocess' or 'use_switching_function' is requested when
            calling the forward method, in which case it is required. MM
            atoms further than this distance from the nearest QM atom will
            not contribute to the embedding.

        switch_width: float
            The fraction of 'cutoff' over which the switching function (if
            requested) scales the MM charges smoothly to zero, i.e. the
            switching region is [(1 - switch_width) * cutoff, cutoff].

        electrostatics: str
            How the QM/MM electrostatics are summed: "cutoff" (the default) or
            "pme", over all periodic images of the MM charges. See
            :class:`emle.models.EMLE`.

        pme_cutoff: float
            Real-space cutoff in Angstrom for "pme".

        pme_spacing: float
            Grid spacing in Angstrom for "pme". If None, it is set from
            'pme_tolerance'.

        pme_order: int
            B-spline order for "pme". If None, 4 (see emle.models.EMLE).

        pme_tolerance: float
            Ewald error tolerance for "pme".

        qm_images: bool
            With "pme", whether the QM multipoles also interact with the
            periodic images of the QM region.

        device: torch.device
            The device on which to run the model.

        dtype: torch.dtype
            The data type to use for the model's floating-point tensors.
        """

        super().__init__()

        if device is not None:
            if not isinstance(device, _torch.device):
                raise TypeError("'device' must be of type 'torch.device'")
        else:
            device = _torch.get_default_device()
        self._device = device

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
            self._dtype = dtype
        else:
            self._dtype = _torch.get_default_dtype()

        # Create the EMLE submodule. We always create our own AEV calculator
        # since DeePMD descriptors are not interchangeable with EMLE's
        # ANI-style symmetry functions.
        self._emle = _EMLE(
            model=emle_model,
            method=emle_method,
            alpha_mode=alpha_mode,
            mm_charges=mm_charges,
            qm_charge=qm_charge,
            cutoff=cutoff,
            switch_width=switch_width,
            electrostatics=electrostatics,
            pme_cutoff=pme_cutoff,
            pme_spacing=pme_spacing,
            pme_order=pme_order,
            pme_tolerance=pme_tolerance,
            qm_images=qm_images,
            device=device,
            dtype=dtype,
            create_aev_calculator=True,
        )

        # Normalise deepmd_model to a list of paths. A single str path keeps
        # backward compatibility with the compile-path (single-model only);
        # a list/tuple enables QbC ensemble support at the constructor API.
        if deepmd_model is None:
            raise ValueError(
                "'deepmd_model' must be a path (or list of paths) to a "
                "DeePMD-kit v3 PyTorch-backend '.pth' (TorchScript) model file"
            )
        if isinstance(deepmd_model, (list, tuple)):
            deepmd_model_list = list(deepmd_model)
        else:
            deepmd_model_list = [deepmd_model]
        if not deepmd_model_list or any(
            not isinstance(m, str) for m in deepmd_model_list
        ):
            raise TypeError(
                "'deepmd_model' must be a str or a non-empty list/tuple of str"
            )

        # Load each model; first one is the primary used for the returned
        # in-vacuo energy.
        self._deepmd_models = _torch.nn.ModuleList()
        for path in deepmd_model_list:
            self._deepmd_models.append(
                self._load_deepmd_model(path, device).to(self._dtype)
            )
        self._deepmd = self._deepmd_models[0]

        # Build the atomic-number -> DeePMD-type-index lookup tensor from
        # the primary model.
        z_to_type = self._build_z_to_type(self._deepmd)
        self.register_buffer("_z_to_type", z_to_type.to(device))

        # Cross-check: every additional model must share the primary's type
        # map so the same atype tensor is valid for all of them. Otherwise
        # we'd silently feed wrong indices to the secondaries.
        primary_type_map = self._deepmd.get_type_map()
        for i, m in enumerate(self._deepmd_models[1:], start=1):
            other = m.get_type_map()
            if list(other) != list(primary_type_map):
                raise ValueError(
                    f"DeePMD model {i} has type_map {list(other)} which does "
                    f"not match the primary model's type_map "
                    f"{list(primary_type_map)}; all ensemble members must "
                    f"share the same type map."
                )

        # QbC scratch tensors. Allocated empty here and re-shaped in forward
        # the first time an ensemble call is made (mirrors MACEEMLE).
        self._E_vac_qbc = _torch.empty(0, dtype=self._dtype, device=device)
        self._grads_qbc = _torch.empty(0, dtype=self._dtype, device=device)

    @staticmethod
    def _load_deepmd_model(deepmd_model, device: _torch.device):
        """
        Load a DeePMD-kit v3 PyTorch-backend ``.pth`` (TorchScript) model.
        """
        if deepmd_model is None:
            raise ValueError(
                "'deepmd_model' must be a path to a DeePMD-kit v3 PyTorch-backend "
                "'.pth' (TorchScript) model file"
            )
        if not isinstance(deepmd_model, str):
            raise TypeError("'deepmd_model' must be of type 'str'")
        if not _os.path.isfile(deepmd_model):
            raise FileNotFoundError(f"DeePMD model file not found: '{deepmd_model}'")

        suffix = _os.path.splitext(deepmd_model)[1].lower()
        if suffix == ".pb":
            raise ValueError(
                f"DeePMDEMLE only supports DeePMD-kit v3 PyTorch-backend '.pth' "
                f"(TorchScript) models. The file '{deepmd_model}' is a TensorFlow "
                f"'.pb' model; use the runtime DeePMD backend instead."
            )
        if suffix not in (".pth", ".pt"):
            raise ValueError(
                f"Unexpected DeePMD model suffix '{suffix}'. Expected '.pth' or '.pt'."
            )

        try:
            import deepmd.pt  # noqa: F401  (registers torch.ops.deepmd.*)
        except ImportError as e:
            raise RuntimeError(
                "deepmd-kit (PyTorch backend) is required to load DeePMD TorchScript "
                "models; install with `pip install deepmd-kit`."
            ) from e

        try:
            model = _torch.jit.load(deepmd_model, map_location=device)
        except Exception as e:
            raise RuntimeError(
                f"Unable to load DeePMD TorchScript model '{deepmd_model}': {e}"
            ) from e
        return model

    @staticmethod
    def _build_z_to_type(deepmd_model) -> _torch.Tensor:
        """
        Build a 119-element lookup tensor mapping atomic numbers to DeePMD
        type indices. Unsupported species are mapped to -1.
        """
        try:
            type_map = deepmd_model.get_type_map()
        except Exception as e:
            raise RuntimeError(
                "DeePMD model does not expose 'get_type_map()'. A DeePMD-kit v3 "
                "PyTorch-backend model is required."
            ) from e

        if not isinstance(type_map, (list, tuple)) or not all(
            isinstance(s, str) for s in type_map
        ):
            raise RuntimeError(
                "DeePMD 'get_type_map()' did not return a list of element symbols."
            )

        z_to_type = _torch.full((119,), -1, dtype=_torch.int64)
        for type_idx, symbol in enumerate(type_map):
            try:
                z = _ase.Atom(symbol).number
            except Exception as e:
                raise RuntimeError(
                    f"DeePMD type-map entry '{symbol}' is not a valid element "
                    f"symbol: {e}"
                ) from e
            z_to_type[z] = type_idx
        return z_to_type

    @property
    def cutoff(self):
        """
        The QM/MM cutoff distance in Angstrom, or None if there is no cutoff.
        """
        return self._emle.cutoff

    @property
    def switch_width(self):
        """
        The fraction of the cutoff over which the switching function is
        applied.
        """
        return self._emle.switch_width

    @property
    def pme_overflow(self):
        """
        Whether the real-space PME sum has left out any MM atoms within
        'pme_cutoff' (see emle.models.EMLE.pme_overflow).
        """
        return self._emle.pme_overflow

    @property
    def pme_capacity(self):
        """
        The number of MM atoms in the real-space PME sum, or 0 if it has not
        been set yet (see emle.models.EMLE.pme_capacity).
        """
        return self._emle.pme_capacity

    @_torch.jit.export
    def reset_pme(self, capacity: int = 0):
        """
        Forget the PME grid and the capacity of the real-space sum, and clear
        pme_overflow (see emle.models.EMLE.reset_pme).

        Parameters
        ----------

        capacity: int
            The number of MM atoms in the real-space sum. If 0, it is set
            on the next call.
        """
        self._emle.reset_pme(capacity)

    @_torch.jit.unused
    def set_cutoff(self, cutoff, switch_width=None):
        """
        Set the QM/MM cutoff and, optionally, the width of the switching
        function. This should be called before the model is scripted.

        Parameters
        ----------

        cutoff: float
            The QM/MM cutoff distance in Angstrom, or None for no cutoff.

        switch_width: float
            The fraction of 'cutoff' over which the switching function (if
            requested) scales the MM charges smoothly to zero. If None, the
            current value is kept.
        """
        self._emle.set_cutoff(cutoff, switch_width)

    def to(self, *args, **kwargs):
        """
        Performs Tensor dtype and/or device conversion on the model.
        """
        # super().to() handles directly-registered buffers and recurses
        # into the _deepmd_models ModuleList. The explicit _emle hop is
        # still needed to refresh EMLE's cached _device attribute.
        super().to(*args, **kwargs)
        self._emle = self._emle.to(*args, **kwargs)
        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        super().cpu(**kwargs)
        self._emle = self._emle.cpu(**kwargs)
        self._device = _torch.device("cpu")
        return self

    def cuda(self, **kwargs):
        """
        Move all model parameters and buffers to CUDA memory.
        """
        super().cuda(**kwargs)
        self._emle = self._emle.cuda(**kwargs)
        self._device = _torch.device("cuda")
        return self

    def double(self):
        """
        Cast all floating point model parameters and buffers to float64.
        """
        super().double()
        self._emle = self._emle.double()
        self._dtype = _torch.float64
        return self

    def float(self):
        """
        Cast all floating point model parameters and buffers to float32.
        """
        super().float()
        self._emle = self._emle.float()
        self._dtype = _torch.float32
        return self

    def forward(
        self,
        atomic_numbers: Tensor,
        charges_mm: Tensor,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        cell: Optional[Tensor] = None,
        qm_charge: int = 0,
        preprocess: bool = False,
        use_switching_function: bool = False,
        mm_charges_qm: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute the DeePMD in-vacuo energy together with the static and
        induced EMLE energy components.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
            Atomic numbers of QM atoms.

        charges_mm: torch.Tensor (max_mm_atoms,) or (BATCH, max_mm_atoms)
            MM point charges in atomic units.

        xyz_qm: torch.Tensor (N_QM_ATOMS, 3) or (BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Angstrom.

        xyz_mm: torch.Tensor (N_MM_ATOMS, 3) or (BATCH, N_MM_ATOMS, 3)
            Positions of MM atoms in Angstrom.

        cell: torch.Tensor (3, 3) or (BATCH, 3, 3), optional
            The simulation cell vectors in Angstrom.

        qm_charge: int
            The charge on the QM region.

        preprocess: bool
            Whether to pre-process the input coordinates. This makes whole
            the QM region, re-images the MM atoms to their minimum image
            position with respect to the QM region centre, and applies a hard
            distance cutoff, zeroing the charges of MM atoms further than
            'cutoff' (set in the constructor) from the nearest QM atom. The
            processed coordinates are used by both the in vacuo and EMLE
            models. Requires 'cutoff' to have been set when the model was
            created.

        use_switching_function: bool
            Whether to scale the MM charges using a smooth switching
            function. Requires 'cutoff' to have been set when the model was
            created.

        mm_charges_qm: Optional[torch.Tensor] (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
            With electrostatics="pme" only: the MM charges of the QM atoms,
            whose Coulomb energy with every periodic image of the MM charges
            is subtracted from the static EMLE energy, for a subtractive
            embedding (see emle.models.EMLE.forward).

        Returns
        -------

        result: torch.Tensor (3,) or (3, BATCH)
            The DeePMD and static and induced EMLE energy components in
            Hartree.
        """
        device = xyz_qm.device

        # Batch the inputs if necessary.
        if atomic_numbers.ndim == 1:
            atomic_numbers = atomic_numbers.unsqueeze(0)
            xyz_qm = xyz_qm.unsqueeze(0)
            xyz_mm = xyz_mm.unsqueeze(0)
            charges_mm = charges_mm.unsqueeze(0)
            if cell is not None and cell.ndim == 2:
                cell = cell.unsqueeze(0)

        # Check the options, and batch the MM charges of the QM atoms.
        self._emle._check_pme_options(preprocess, use_switching_function, mm_charges_qm)
        if mm_charges_qm is not None:
            if mm_charges_qm.ndim == 1:
                mm_charges_qm = mm_charges_qm.unsqueeze(0)
            mm_charges_qm = mm_charges_qm.expand(atomic_numbers.shape[0], -1)

        # Pre-process the coordinates and apply the switching function.
        xyz_qm, xyz_mm, charges_mm = _apply_cutoff(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell,
            self._emle._cutoff,
            self._emle._switch_width,
            preprocess,
            use_switching_function,
        )
        if preprocess:
            self._emle._check_box(atomic_numbers, xyz_qm, cell)

        num_batches = atomic_numbers.shape[0]

        # Map atomic numbers to DeePMD-internal type indices. Unsupported
        # species produce -1; raise a clear error so we don't silently feed
        # garbage to DeePMD.
        atype = self._z_to_type[atomic_numbers]
        if bool((atype < 0).any()):
            raise ValueError(
                "atomic_numbers contain species that are not in the DeePMD "
                "model's type map."
            )

        coord = xyz_qm.to(self._dtype)
        box: Optional[Tensor] = None
        if cell is not None:
            box = cell.to(self._dtype).to(device)

        # In-vacuo DeePMD energy. The DeePMD v3 PyTorch model returns a dict
        # keyed on output names; 'energy' is energy_redu of shape (nf, 1)
        # and is unconditionally cast to float64 (REDU precision) inside
        # DeePMD, so we cast it back to self._dtype to keep the row dtypes
        # of the returned stack consistent.
        EV_TO_HARTREE = 0.0367492929
        out = self._deepmd(coord, atype, box)
        E_vac = (out["energy"].reshape(num_batches) * EV_TO_HARTREE).to(self._dtype)

        # Query-by-committee: run every ensemble member and store per-model
        # energies and gradients. DeePMD natively returns forces, so we use
        # them directly rather than reconstructing via autograd as MACEEMLE
        # does. grads = -force matches MACE's autograd-of-energy convention.
        num_models = len(self._deepmd_models)
        if num_models > 1:
            n_qm = atomic_numbers.shape[1]
            self._E_vac_qbc = _torch.empty(
                num_models, num_batches, dtype=self._dtype, device=device
            )
            self._grads_qbc = _torch.empty(
                num_models,
                num_batches,
                n_qm,
                3,
                dtype=self._dtype,
                device=device,
            )
            # Iterate over the full ModuleList so TorchScript can unroll the
            # loop; reuse the primary call's output for slot 0 instead of
            # slicing (`self._deepmd_models[1:]`), which TorchScript rejects.
            for j, dp in enumerate(self._deepmd_models):
                if j == 0:
                    out_j = out
                else:
                    out_j = dp(coord, atype, box)
                self._E_vac_qbc[j] = (
                    out_j["energy"].reshape(num_batches) * EV_TO_HARTREE
                ).to(self._dtype)
                self._grads_qbc[j] = (-out_j["force"] * EV_TO_HARTREE).to(self._dtype)

        # Static and induced EMLE components for the whole batch.
        if xyz_mm.shape[1] == 0:
            zeros = _torch.zeros(num_batches, dtype=self._dtype, device=device)
            return _torch.stack((E_vac, zeros, zeros))

        E_emle = self._emle(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell,
            qm_charge,
            mm_charges_qm=mm_charges_qm,
        )

        return _torch.stack((E_vac, E_emle[0], E_emle[1]))
