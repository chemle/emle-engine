# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""EMLE model implementation."""

__author__ = "Lester Hedges"
__email__ = "lester.hedges@gmail.com"

__all__ = ["EMLE"]

import os as _os
import warnings as _warnings
from typing import Dict, Final, Optional, Union

import numpy as _np
import scipy.io as _scipy_io
import torch as _torch
import torchani as _torchani
from torch import Tensor

from ._emle_base import EMLEBase as _EMLEBase
from ._utils import (
    _apply_cutoff,
    _box_too_small,
    _make_whole,
    _sanitize_alpha_mode,
    _warn_box_too_small,
)


class _PMEWrapper:
    """
    The PME methods of the models that wrap an EMLE model as 'self._emle'.
    These models must list "pme_overflow" in __jit_unused_properties__.
    """

    @property
    def pme_overflow(self):
        """
        Whether the real-space PME sum has left out MM atoms within
        'pme_cutoff' (see EMLE.pme_overflow).
        """
        return self._emle.pme_overflow

    @_torch.jit.export
    def pme_state(self) -> Dict[str, int]:
        """
        The PME shapes that a CUDA graph captures, and how close they are to
        being too small (see EMLE.pme_state).
        """
        return self._emle.pme_state()

    @_torch.jit.export
    def pme_shapes(self) -> Dict[str, int]:
        """
        The PME shapes that a CUDA graph captures, without a host sync (see
        EMLE.pme_shapes).
        """
        return self._emle.pme_shapes()

    @_torch.jit.export
    def reset_pme(self, capacity: int = 0):
        """
        Forget the PME grid and the number of MM atoms in the real-space sum,
        and clear pme_overflow (see EMLE.reset_pme).

        Parameters
        ----------

        capacity: int
            The least number of MM atoms in the real-space sum, or 0 to set
            it from the next call alone.
        """
        self._emle.reset_pme(capacity)


class EMLE(_torch.nn.Module):
    """
    Torch model for predicting static and induced EMLE energy components.
    """

    # Class attributes.

    # A flag for type inference. TorchScript doesn't support inheritance, so
    # we need to check for an object of type torch.nn.Module, and that it has
    # the required _is_emle attribute.
    _is_emle: Final[bool] = True

    # Store the list of supported species.
    _species = [1, 6, 7, 8, 16]

    # TorchScript constants, so that the fused operator and periodic branches
    # of forward are only compiled when they are used.
    __constants__ = [
        "_use_fused_ops",
        "_use_pme",
        "_qm_images",
        "_smeared_multipoles",
    ]

    # The properties are only available before the model is scripted.
    __jit_unused_properties__ = [
        "cutoff",
        "switch_width",
        "pme_overflow",
    ]

    def __init__(
        self,
        model=None,
        method="electrostatic",
        alpha_mode="fixed",
        qm_charge=0,
        mm_charges=None,
        cutoff=None,
        switch_width=0.2,
        device=None,
        dtype=None,
        create_aev_calculator=True,
        dense_aev=False,
        use_fused_ops=False,
        electrostatics="cutoff",
        pme_cutoff=12.0,
        pme_spacing=None,
        pme_order=None,
        pme_tolerance=2e-5,
        qm_images=False,
        smeared_multipoles=False,
    ):
        """
        Constructor.

        Parameters
        ----------

        model: str
            Path to a custom EMLE model parameter file. If None, then the
            default model for the specified 'alpha_mode' will be used.

        method: str
            The desired embedding method. Options are:
                "electrostatic":
                    Full ML electrostatic embedding.
                "mechanical":
                    ML predicted charges for the core, but zero valence charge.
                "nonpol":
                    Non-polarisable ML embedding. Here the induced component of
                    the potential is zeroed.
                "mm":
                    MM charges are used for the core charge and valence charges
                    are set to zero. If this option is specified then the user
                    should also specify the MM charges for atoms in the QM
                    region.

        alpha_mode: str
            How atomic polarizabilities are calculated.
                "fixed":
                    one volume scaling factor is used for each species
                "flexible":
                    scaling factors are obtained with GPR using the values learned
                    for each reference environment

        qm_charge: int
            The charge on the QM region. This can also be passed when calling
            the forward method. The non-default value will take precendence.

        mm_charges: List[float], Tuple[Float], numpy.ndarray, torch.Tensor
            List of MM charges for atoms in the QM region in units of mod
            electron charge. This is required if the 'mm' method is specified.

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

        device: torch.device
            The device on which to run the model.

        dtype: torch.dtype
            The data type to use for the models floating point tensors.

        create_aev_calculator: bool
            Whether to create an AEV calculator instance. This can be set
            to False for derived classes that already have an AEV calculator,
            e.g. ANI2xEMLE. In that case, it's possible to hook the AEV
            calculator to avoid duplicating the computation.

        dense_aev: bool
            Whether to compute the AEVs with a dense implementation (all atom
            pairs and triples) instead of TorchANI. This gives the same
            results and allows the model to be captured in a CUDA graph (for
            example with OpenMM-Torch's 'useCUDAGraphs' property), which
            removes almost all of the per-call overhead on GPUs. Its cost and
            memory grow with the cube of the number of QM atoms, so it is
            intended for small QM regions (up to ~60 atoms). For batched
            inputs, PyTorch may solve some batched linear systems with MAGMA,
            which cannot be captured; calling
            torch.backends.cuda.preferred_linalg_library("cusolver") before
            capturing avoids this.

        use_fused_ops: bool
            Whether to use the fused C++/CUDA operators (see emle._ops) for the
            QM/MM electrostatics (with "pme", for spreading the MM charges on
            the grid) and, on CUDA devices, the AEVs. They give the
            same results (and finite gradients for zero-padded batches), are
            several times faster, use much less memory and can be captured in
            a CUDA graph. They are compiled on first use, which requires a C++
            compiler and, for CUDA, a CUDA toolkit (CUDA_HOME). Only first
            derivatives are supported. A scripted model that uses them can
            only be loaded in a Python process that has loaded them. On CUDA,
            the AEVs, their gradients and the PME charge grid are summed with
            atomic additions, so results can differ between runs by rounding.

        electrostatics: str
            How the QM/MM electrostatics are summed. Options are:
                "cutoff":
                    The MM charges passed to forward, within 'cutoff' of the
                    QM region if it is set (the default).
                "pme":
                    All periodic images of the MM charges, by particle mesh
                    Ewald with tin-foil (conducting) boundary conditions (see
                    emle.models._pme). The static energy (including any
                    static dipoles and quadrupoles) and the field inducing the
                    QM dipoles include every image. forward then needs the
                    cell and every MM atom. 'cutoff', 'preprocess' and the
                    switching function are not used, and setting them is an
                    error.

        pme_cutoff: float
            Real-space cutoff in Angstrom for "pme". Only the QM/MM pairs are
            summed in real space, so a long cutoff is cheap and allows a
            coarse grid. 'pme_cutoff' plus the radius of the QM region (the
            largest distance of a QM atom from its centre) must be shorter
            than half the smallest perpendicular width of the cell, with or
            without 'qm_images', and forward raises an error if it is not
            (except inside a CUDA graph, and for TorchScript models on CUDA,
            where it cannot be checked).

        pme_spacing: float
            Grid spacing in Angstrom for "pme". If None, it is set from
            'pme_tolerance', as in OpenMM.

        pme_order: int
            B-spline order for "pme", at least 4. The cost is in spreading the
            MM charges, pme_order^3 grid points each, rather than in the size
            of the grid, so a low order on a fine grid is the fastest for a
            given accuracy. Forces on static quadrupoles need continuous third
            derivatives of the B-splines, so they need 5 or more. If None, 4.
            Models that predict quadrupoles must pass 5: the model warns if
            quadrupoles reach the PME sum with a lower order.

        pme_tolerance: float
            Ewald error tolerance for "pme", which sets the splitting
            parameter and the default grid spacing. The default gives relative
            errors of about 1e-4 in the QM and MM forces.

        qm_images: bool
            With "pme", whether the QM charges and static multipoles also
            interact with the periodic images of the QM region, and polarise
            the induced dipoles. Interactions within the central copy are
            those of the vacuum model and are not included. The induced
            dipoles of the images do not act back on the QM region. This
            changes the induction energy by a fraction of about
            4 pi alpha / (3 V), for alpha the polarizability of the QM region
            and V the cell volume.

        smeared_multipoles: bool
            Whether static dipoles and quadrupoles (passed in
            'external_params', for example by MACEEMLEJoint) are smeared over
            the Slater valence densities of their atoms, rather than point
            multipoles. MBIS gives the multipoles as moments of the atomic
            densities, but not how they are spread, so this is a model
            choice. The smearing changes the interactions with MM charges
            close to the QM atoms only. The trace of a smeared quadrupole
            has a short-range potential, so the quadrupoles are used as they
            are given, traced or traceless.
        """

        # Call the base class constructor.
        super().__init__()

        if method is None:
            method = "electrostatic"
        if not isinstance(method, str):
            raise TypeError("'method' must be of type 'str'")
        method = method.lower().replace(" ", "")
        if method not in ["electrostatic", "mechanical", "nonpol", "mm"]:
            raise ValueError(
                "'method' must be 'electrostatic', 'mechanical', 'nonpol', or 'mm'"
            )
        self._method = method

        self._alpha_mode = _sanitize_alpha_mode(alpha_mode)

        if not isinstance(qm_charge, int):
            raise TypeError("'qm_charge' must be of type 'int'")
        self._qm_charge = qm_charge

        if method == "mm":
            if mm_charges is None:
                raise ValueError("MM charges must be provided for the 'mm' method")
            if isinstance(mm_charges, (list, tuple)):
                mm_charges = _np.array(mm_charges)
            elif isinstance(mm_charges, _torch.Tensor):
                mm_charges = mm_charges.cpu().numpy()
            if not isinstance(mm_charges, _np.ndarray):
                raise TypeError("'mm_charges' must be of type 'numpy.ndarray'")
            if mm_charges.dtype != _np.float64:
                raise ValueError("'mm_charges' must be of type 'numpy.float64'")
            if mm_charges.ndim != 1:
                raise ValueError("'mm_charges' must be a 1D array")

        if not isinstance(electrostatics, str):
            raise TypeError("'electrostatics' must be of type 'str'")
        electrostatics = electrostatics.lower().replace(" ", "")
        if electrostatics not in ["cutoff", "pme"]:
            raise ValueError("'electrostatics' must be 'cutoff' or 'pme'")
        self._use_pme = electrostatics == "pme"

        if switch_width is None:
            raise TypeError("'switch_width' must be of type 'float'")
        self.set_cutoff(cutoff, switch_width)

        if model is not None:
            if not isinstance(model, str):
                raise TypeError("'model' must be of type 'str'")

            # Convert to an absolute path.
            abs_model = _os.path.abspath(model)

            if not _os.path.isfile(abs_model):
                raise IOError(f"Unable to locate EMLE embedding model file: '{model}'")
            self._model = abs_model
        else:
            # Set to None as this will be used in any calculator configuration.
            self._model = None

            from .._resources import _fetch_default_model

            try:
                model = _fetch_default_model()
            except Exception as e:
                raise IOError(
                    f"Unable to download the default EMLE embedding model: {e}"
                ) from e

        if device is not None:
            if not isinstance(device, _torch.device):
                raise TypeError("'device' must be of type 'torch.device'")
        else:
            device = _torch.get_default_device()

        if not isinstance(use_fused_ops, bool):
            raise TypeError("'use_fused_ops' must be of type 'bool'")
        if use_fused_ops:
            from .._ops import load_ops

            with_cuda = load_ops()
            if device.type == "cuda" and not with_cuda:
                raise RuntimeError(
                    "The fused EMLE operators were built without CUDA support. "
                    "Set CUDA_HOME to a CUDA toolkit matching PyTorch's to use "
                    "them on CUDA devices."
                )
        self._use_fused_ops = use_fused_ops

        if not isinstance(qm_images, bool):
            raise TypeError("'qm_images' must be of type 'bool'")
        if qm_images and not self._use_pme:
            raise ValueError("'qm_images' requires electrostatics='pme'")
        self._qm_images = qm_images

        if not isinstance(smeared_multipoles, bool):
            raise TypeError("'smeared_multipoles' must be of type 'bool'")
        self._smeared_multipoles = smeared_multipoles

        if self._use_pme:
            from ._pme import PMEElectrostatics

            if not isinstance(pme_cutoff, (int, float)) or pme_cutoff <= 0:
                raise ValueError("'pme_cutoff' must be a positive number")
            if pme_spacing is not None and (
                not isinstance(pme_spacing, (int, float)) or pme_spacing <= 0
            ):
                raise ValueError("'pme_spacing' must be None or a positive number")
            if pme_order is None:
                pme_order = 4
            if not isinstance(pme_order, int) or pme_order < 4:
                raise ValueError("'pme_order' must be an integer of at least 4")
            if not isinstance(pme_tolerance, (int, float)) or not (
                0 < pme_tolerance < 0.5
            ):
                raise ValueError("'pme_tolerance' must be between 0 and 0.5")

            # The mesh works in bohr.
            ANGSTROM_TO_BOHR = 1.8897261258369282
            self._pme_cutoff = float(pme_cutoff)
            self._pme_order = pme_order
            self._pme = PMEElectrostatics(
                cutoff=pme_cutoff * ANGSTROM_TO_BOHR,
                order=pme_order,
                spacing=0.0 if pme_spacing is None else pme_spacing * ANGSTROM_TO_BOHR,
                tolerance=pme_tolerance,
                use_fused_ops=use_fused_ops,
            ).to(device)
        else:
            self._pme = None
            self._pme_cutoff = 0.0
            self._pme_order = 0
        self._order_warned = False

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
        else:
            dtype = _torch.get_default_dtype()

        # Load the model parameters.
        try:
            params = _scipy_io.loadmat(model, squeeze_me=True)
        except:
            raise IOError(f"Unable to load model parameters from: '{model}'")

        q_core = _torch.tensor(params["q_core"], dtype=dtype, device=device)
        aev_mask = _torch.tensor(params["aev_mask"], dtype=_torch.bool, device=device)
        n_ref = _torch.tensor(params["n_ref"], dtype=_torch.int64, device=device)
        ref_features = _torch.tensor(params["ref_aev"], dtype=dtype, device=device)

        emle_params = {
            "a_QEq": _torch.tensor(params["a_QEq"], dtype=dtype, device=device),
            "a_Thole": _torch.tensor(params["a_Thole"], dtype=dtype, device=device),
            "ref_values_s": _torch.tensor(params["s_ref"], dtype=dtype, device=device),
            "ref_values_chi": _torch.tensor(
                params["chi_ref"], dtype=dtype, device=device
            ),
            "k_Z": _torch.tensor(params["k_Z"], dtype=dtype, device=device),
            "sqrtk_ref": (
                _torch.tensor(params["sqrtk_ref"], dtype=dtype, device=device)
                if "sqrtk_ref" in params
                else None
            ),
        }

        if method == "mm":
            q_core_mm = _torch.tensor(mm_charges, dtype=dtype, device=device)
        else:
            q_core_mm = _torch.empty(0, dtype=dtype, device=device)

        # Store the current device.
        self._device = device

        # Register constants as buffers.
        self.register_buffer("_q_core_mm", q_core_mm)

        if not isinstance(create_aev_calculator, bool):
            raise TypeError("'create_aev_calculator' must be of type 'bool'")

        # Create an AEV calculator to perform the feature calculations.
        from ._emle_aev_computer import EMLEAEVComputer

        num_species = int(params.get("computer_n_species", len(n_ref)))
        if create_aev_calculator:
            if not isinstance(dense_aev, bool):
                raise TypeError("'dense_aev' must be of type 'bool'")
            emle_aev_computer = EMLEAEVComputer(
                mask=aev_mask,
                num_species=num_species,
                zid_map=params.get("zid_map"),
                device=device,
                dtype=dtype,
                dense=dense_aev,
                fused=use_fused_ops,
            )
        else:
            emle_aev_computer = EMLEAEVComputer(
                is_external=True,
                num_species=num_species,
                mask=aev_mask,
                zid_map=params.get("zid_map"),
                device=device,
            )

        # Create empty attributes to store the inputs to the forward method.
        self._atomic_numbers = _torch.empty(0, dtype=_torch.int64, device=device)
        self._charges_mm = _torch.empty(0, dtype=dtype, device=device)
        self._xyz_qm = _torch.empty(0, 3, dtype=dtype, device=device)
        self._xyz_mm = _torch.empty(0, 3, dtype=dtype, device=device)

        # Create the base EMLE model.
        self._emle_base = _EMLEBase(
            emle_params,
            n_ref,
            ref_features,
            q_core,
            emle_aev_computer=emle_aev_computer,
            alpha_mode=self._alpha_mode,
            species=params.get("species", self._species),
            device=device,
            dtype=dtype,
        )

    @property
    def cutoff(self):
        """
        The QM/MM cutoff distance in Angstrom, or None if there is no cutoff.
        """
        return self._cutoff

    @property
    def switch_width(self):
        """
        The fraction of the cutoff over which the switching function is
        applied.
        """
        return self._switch_width

    @property
    def pme_overflow(self):
        """
        Whether, since the model was created or reset_pme was called, the
        real-space PME sum has left out MM atoms within 'pme_cutoff', or the
        cell has become too small for 'pme_cutoff' and the QM region. Both
        can only happen inside a CUDA graph, or for TorchScript models on
        CUDA, where the sum cannot grow and the cell cannot be checked with
        a host sync. Until reset_pme is called, the energies and forces are
        then NaN, so that a simulation stops. Reading this needs a host
        sync. For a TorchScript model, read 'model._pme.overflow'.
        """
        return self._pme is not None and bool(self._pme.overflow)

    @_torch.jit.export
    def pme_state(self) -> Dict[str, int]:
        """
        The PME shapes that a CUDA graph captures, and how close they are to
        being too small, empty without PME (see
        emle.models._pme.PMEElectrostatics.state). Reading it needs a host
        sync, so read it occasionally, e.g. every 100 calls: if
        "max_within" nears "capacity", call reset_pme with a larger
        capacity, or if "grid_too_coarse" is set, call reset_pme, then run
        the model once outside the graph and capture it again. A captured
        graph is stale if the grid or the capacity has changed.

        Returns
        -------

        state: Dict[str, int]
            "grid_a", "grid_b", "grid_c", "capacity", "max_within",
            "grid_too_coarse" and "overflow".
        """
        if self._use_pme:
            assert self._pme is not None
            return self._pme.state()
        state: Dict[str, int] = {}
        return state

    @_torch.jit.export
    def pme_shapes(self) -> Dict[str, int]:
        """
        The PME shapes that a CUDA graph captures, empty without PME (see
        emle.models._pme.PMEElectrostatics.shapes). Unlike pme_state, this
        needs no host sync, so it can be read before every replay to check
        whether a captured graph is stale.

        Returns
        -------

        shapes: Dict[str, int]
            "grid_a", "grid_b", "grid_c" and "capacity".
        """
        if self._use_pme:
            assert self._pme is not None
            return self._pme.shapes()
        shapes: Dict[str, int] = {}
        return shapes

    @_torch.jit.export
    def reset_pme(self, capacity: int = 0):
        """
        Forget the PME grid and the number of MM atoms in the real-space sum,
        so that the next call sets them again, and clear pme_overflow and
        the records of pme_state (see
        emle.models._pme.PMEElectrostatics.reset).

        Parameters
        ----------

        capacity: int
            The least number of MM atoms in the real-space sum, or 0 to set
            it from the next call alone.
        """
        if self._use_pme:
            assert self._pme is not None
            self._pme.reset(capacity)

    @_torch.jit.unused
    def _warn_pme_order(self):
        """
        Warn once that static quadrupoles need a B-spline order of 5 or more
        for continuous forces.
        """
        if self._pme_order < 5 and not self._order_warned:
            _warnings.warn(
                "Forces on static quadrupoles need 'pme_order' of 5 or more "
                f"for continuous forces, but it is {self._pme_order}"
            )
            self._order_warned = True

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
        if self._use_pme and cutoff is not None:
            raise ValueError(
                "'cutoff' is not used with electrostatics='pme', which sums "
                "every MM charge: set the real-space cutoff with 'pme_cutoff'"
            )
        if cutoff is not None:
            if not isinstance(cutoff, (int, float)):
                raise TypeError("'cutoff' must be of type 'float'")
            if cutoff <= 0.0:
                raise ValueError("'cutoff' must be greater than zero")
            cutoff = float(cutoff)

        if switch_width is not None:
            if not isinstance(switch_width, (int, float)):
                raise TypeError("'switch_width' must be of type 'float'")
            if not 0.0 < switch_width <= 1.0:
                raise ValueError("'switch_width' must be in the range (0, 1]")
            self._switch_width = float(switch_width)

        self._cutoff = cutoff
        self._box_warned = False

    def _check_box(
        self, atomic_numbers: Tensor, xyz_qm: Tensor, cell: Optional[Tensor]
    ):
        """
        Warn once if the cell is too small for the cutoff and the QM region,
        which must be whole.
        """
        cutoff = self._cutoff
        if cutoff is not None and not self._box_warned:
            if _box_too_small(atomic_numbers, xyz_qm, cell, cutoff):
                _warn_box_too_small()
                self._box_warned = True

    def _check_pme_options(
        self,
        preprocess: bool,
        use_switching_function: bool,
        mm_charges_qm: Optional[Tensor],
    ):
        """
        Raise an error for forward options that do not apply to the chosen
        electrostatics.
        """
        if self._use_pme:
            if preprocess or use_switching_function:
                raise ValueError(
                    "'preprocess' and 'use_switching_function' are not used "
                    "with electrostatics='pme', which needs every MM atom, "
                    "unswitched"
                )
        elif mm_charges_qm is not None:
            raise ValueError("'mm_charges_qm' requires electrostatics='pme'")

    def to(self, *args, **kwargs):
        """
        Performs Tensor dtype and/or device conversion on the model.
        """
        self._q_core_mm = self._q_core_mm.to(*args, **kwargs)
        self._emle_base = self._emle_base.to(*args, **kwargs)
        if self._pme is not None:
            self._pme = self._pme.to(self._q_core_mm.device)

        # Check for a device type in args and update the device attribute.
        for arg in args:
            if isinstance(arg, _torch.device):
                self._device = arg
                break

        return self

    def cuda(self, **kwargs):
        """
        Move all model parameters and buffers to CUDA memory.
        """
        self._q_core_mm = self._q_core_mm.cuda(**kwargs)
        self._emle_base = self._emle_base.cuda(**kwargs)
        if self._pme is not None:
            self._pme = self._pme.cuda(**kwargs)

        # Update the device attribute.
        self._device = self._q_core_mm.device

        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        self._q_core_mm = self._q_core_mm.cpu(**kwargs)
        self._emle_base = self._emle_base.cpu()
        if self._pme is not None:
            self._pme = self._pme.cpu()

        # Update the device attribute.
        self._device = self._q_core_mm.device

        return self

    def double(self):
        """
        Casts all floating point model parameters and buffers to float64 precision.
        """
        self._q_core_mm = self._q_core_mm.double()
        self._emle_base = self._emle_base.double()
        return self

    def float(self):
        """
        Casts all floating point model parameters and buffers to float32 precision.
        """
        self._q_core_mm = self._q_core_mm.float()
        self._emle_base = self._emle_base.float()
        return self

    def _pme_energy(
        self,
        q_core: Tensor,
        q_val: Tensor,
        s: Tensor,
        mu: Optional[Tensor],
        theta: Optional[Tensor],
        A_thole: Tensor,
        cell: Tensor,
        mm_charges_qm: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Internal method to calculate the static and induced energies with
        every periodic image of the MM charges, from the potential phi of the
        MM charges, its gradient and its Hessian at the QM atoms (see
        emle.models._pme). In atomic units,

            E_static = sum_i [q_core_i phi_i + q_val_i phi_val_i
                              + mu_i . grad(phi_i)
                              + 1/2 theta_i : grad grad(phi_i)]
                       - Q_QM Q_MM pi / (V beta^2)

            E_ind = 1/2 sum_i mu_ind_i . grad(phi_i)

        where phi_val is the potential on the Slater valence density, the
        last term of E_static is the energy of the neutralising background,
        and the induced dipoles mu_ind = A_thole^-1 E_damp are those of the
        damped field of the MM charges. With 'smeared_multipoles', grad(phi)
        and grad grad(phi) in E_static are those on the smeared multipoles
        (see EMLEBase.get_static_energy). With 'qm_images', the QM multipoles
        and the field of their images (phi_img) add

            E_img = 1/2 sum_i [q_i phi_img_i + mu_i . grad(phi_img_i)
                               + 1/2 theta_i : grad grad(phi_img_i)]
                    - Q_QM^2 pi / (2 V beta^2)

        to the static energy, and -grad(phi_img) to the field inducing the
        dipoles. With the MM charges of the QM atoms, q_mm_i, their energy
        in the field of the MM charges,

            sum_i q_mm_i phi_i - Q_QM,MM Q_MM pi / (V beta^2),

        is subtracted from the static energy.

        Parameters
        ----------

        q_core: torch.Tensor (N_BATCH, N_QM_ATOMS)
            QM core charges.

        q_val: torch.Tensor (N_BATCH, N_QM_ATOMS)
            QM valence charges.

        s: torch.Tensor (N_BATCH, N_QM_ATOMS)
            MBIS valence widths in bohr.

        mu: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3)
            QM static atomic dipoles.

        theta: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3, 3)
            QM static atomic quadrupoles (second moments, traced or
            traceless).

        A_thole: torch.Tensor (N_BATCH, MAX_QM_ATOMS * 3, MAX_QM_ATOMS * 3)
            The A matrix for induced dipoles prediction.

        cell: torch.Tensor (N_BATCH, 3, 3)
            The cell vectors in bohr.

        mm_charges_qm: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS)
            The MM charges of the QM atoms, whose energy with the MM charges
            is subtracted from the static energy.

        Returns
        -------

        result: torch.Tensor (2, N_BATCH)
            The static and induced energy components in Hartree.
        """
        assert self._pme is not None
        batch_size = q_core.shape[0]
        mask = self._atomic_numbers > 0
        q = q_core + q_val

        # Only the traceless part of a point quadrupole has a potential, as in
        # EMLEBase.get_static_energy.
        smeared = self._smeared_multipoles and (mu is not None or theta is not None)
        if theta is not None and not smeared:
            trace = theta.diagonal(dim1=-2, dim2=-1).sum(-1)
            eye = _torch.eye(3, dtype=theta.dtype, device=theta.device)
            theta = theta - trace[..., None, None] * eye / 3.0

        # The MM charges of the QM atoms, for a subtractive embedding.
        q_mm_qm: Optional[Tensor] = None
        if mm_charges_qm is not None:
            q_mm_qm = mm_charges_qm * mask.to(mm_charges_qm.dtype)

        ANGSTROM_TO_BOHR = 1.8897261258369282
        fields = self._pme(
            self._xyz_qm * ANGSTROM_TO_BOHR,
            mask,
            s,
            self._xyz_mm * ANGSTROM_TO_BOHR,
            self._charges_mm,
            cell,
            theta is not None,
            q if self._qm_images else None,
            mu,
            theta,
            smeared,
            q_mm_qm if self._qm_images else None,
        )

        Q_qm = q.sum(1)
        background = fields["background"]
        grad_static = fields["grad"]
        hessian_static = fields["hessian"]
        if smeared:
            grad_static = fields["grad_smeared"]
            if theta is not None:
                hessian_static = fields["hessian_smeared"]
        E_static = self._multipole_energy(
            q, mu, theta, fields["phi"], grad_static, hessian_static
        )
        E_static = E_static + (q_val * (fields["phi_val"] - fields["phi"])).sum(1)
        E_static = E_static - Q_qm * self._charges_mm.sum(1) * background
        if q_mm_qm is not None:
            E_static = E_static - (
                (q_mm_qm * fields["phi"]).sum(1)
                - q_mm_qm.sum(1) * self._charges_mm.sum(1) * background
            )

        grad = fields["grad"]
        field = fields["field_damped"]
        if self._qm_images:
            E_img = self._multipole_energy(
                q,
                mu,
                theta,
                fields["phi_img"],
                fields["grad_img"],
                fields["hessian_img"],
            )
            E_static = E_static + 0.5 * E_img - 0.5 * Q_qm**2 * background
            grad = grad + fields["grad_img"]
            field = field - fields["grad_img"]
            if q_mm_qm is not None:
                # The MM force field's PME also has the MM charges of the QM
                # atoms interacting with their own images: subtract them.
                E_img_mm = (q_mm_qm * fields["phi_img_mm"]).sum(1)
                Q_mm_qm = q_mm_qm.sum(1)
                E_static = E_static - 0.5 * E_img_mm + 0.5 * Q_mm_qm**2 * background

        if self._method == "electrostatic":
            mu_ind = self._emle_base._solve(A_thole, field.reshape(batch_size, -1))
            E_ind = 0.5 * (mu_ind.reshape(batch_size, -1, 3) * grad).sum((1, 2))
        else:
            E_ind = _torch.zeros_like(E_static)

        # After an overflow (see pme_overflow), make the energies and their
        # gradients NaN, which needs no host sync, so that a simulation stops
        # rather than going on with wrong forces.
        nan = _torch.full_like(E_static, float("nan"))
        scale = _torch.where(fields["overflow"], nan, _torch.ones_like(E_static))
        return _torch.stack((E_static, E_ind), dim=0) * scale

    @staticmethod
    def _multipole_energy(
        q: Tensor,
        mu: Optional[Tensor],
        theta: Optional[Tensor],
        phi: Tensor,
        grad: Tensor,
        hessian: Tensor,
    ) -> Tensor:
        """
        Internal method to calculate the energy of point multipoles in a
        potential, sum_i q_i phi_i + mu_i . grad(phi_i)
        + 1/2 theta_i : grad grad(phi_i).
        """
        energy = (q * phi).sum(1)
        if mu is not None:
            energy = energy + (mu * grad).sum((1, 2))
        if theta is not None:
            energy = energy + 0.5 * (theta * hessian).sum((1, 2, 3))
        return energy

    def forward(
        self,
        atomic_numbers: Tensor,
        charges_mm: Tensor,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        cell: Optional[Tensor] = None,
        qm_charge: Union[int, Tensor] = 0,
        external_params: Optional[Dict[str, Tensor]] = None,
        preprocess: bool = False,
        use_switching_function: bool = False,
        mm_charges_qm: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Computes the static and induced EMLE energy components.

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
            The simulation cell vectors in Angstrom. Required with
            electrostatics="pme".

        qm_charge: int or torch.Tensor (BATCH,)
            The charge on the QM region.

        external_params: Optional[Dict[str, torch.Tensor]]
            Pre-computed EMLE parameters supplied by an external model (for
            example MACEEMLEJoint, where MACE predicts these quantities). When
            provided, they replace the values that EMLEBase would otherwise
            predict internally. Required keys and shapes:

                's': torch.Tensor (1, N_QM_ATOMS)
                    Valence widths.
                'q_core': torch.Tensor (1, N_QM_ATOMS)
                    Core charges.
                'q_val': torch.Tensor (1, N_QM_ATOMS)
                    Valence charges.
                'a_Thole': torch.Tensor (scalar)
                    Thole damping parameter.
                'k_Z': torch.Tensor (N_SPECIES,)
                    Per-species alpha/volume ratios.
                'mu': Optional[torch.Tensor] (1, N_QM_ATOMS, 3)
                    Static atomic dipoles (optional; included in the static
                    energy when present).
                'theta': Optional[torch.Tensor] (1, N_QM_ATOMS, 3, 3)
                    Static atomic quadrupoles (optional; symmetric traceless
                    Cartesian, included in the static energy when present).
                'k_alpha': Optional[torch.Tensor] (1, N_QM_ATOMS)
                    Per-atom polarizability correction (optional; multiplies the
                    per-species 'k_Z' ratio in the induced/Thole energy when
                    present, enabling environment-dependent polarizability).

            When None, 's', 'q_core', 'q_val', and the Thole tensor are
            predicted by EMLEBase (original behaviour).

        preprocess: bool
            Whether to pre-process the input coordinates.
            This makes whole the QM region, re-images the MM atoms
            to their minimum image position with respect to the QM region
            centre, and applies a hard distance cutoff, zeroing the charges
            of MM atoms further than 'cutoff' (set in the constructor) from
            the nearest QM atom. Requires 'cutoff' to have been set when the
            model was created. If 'cell' is None the system is treated as
            non-periodic: the QM region is assumed to already be whole, no
            re-imaging is performed, and only the cutoff is applied.

        use_switching_function: bool
            Whether to scale the MM charges using a smooth switching
            function.
            Requires 'cutoff' to have been set when the model was created.

        mm_charges_qm: Optional[torch.Tensor] (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
            With electrostatics="pme" only: the MM charges of the QM atoms.
            If given, the Coulomb energy between them and every periodic
            image of the MM charges, from the same Ewald sum as the
            embedding, is subtracted from the static energy. This is for a
            subtractive embedding, where the MM force field's PME also
            includes the MM charges of the QM atoms (e.g. Sire). With
            'qm_images', their interactions with their own periodic images
            are also subtracted, as the images of the QM region are then
            those of the embedding.

        Returns
        -------

        result: torch.Tensor (2,) or (2, BATCH)
            The static and induced EMLE energy components in Hartree.
        """
        # Store the inputs as internal attributes.
        self._atomic_numbers = atomic_numbers
        self._charges_mm = charges_mm
        self._xyz_qm = xyz_qm
        self._xyz_mm = xyz_mm

        # Batch the inputs if necessary.
        if self._atomic_numbers.ndim == 1:
            self._atomic_numbers = self._atomic_numbers.unsqueeze(0)
            self._charges_mm = self._charges_mm.unsqueeze(0)
            self._xyz_qm = self._xyz_qm.unsqueeze(0)
            self._xyz_mm = self._xyz_mm.unsqueeze(0)

        batch_size = self._atomic_numbers.shape[0]

        # Ensure cell is a tensor and expand it to the batch size.
        if cell is not None:
            if isinstance(cell, _torch.Tensor):
                cell = cell.to(dtype=self._xyz_qm.dtype, device=self._xyz_qm.device)
                if cell.ndim == 2:
                    cell = cell.unsqueeze(0)
                cell = cell.expand(batch_size, 3, 3)
            else:
                raise TypeError("'cell' must be of type 'torch.Tensor'")

        self._check_pme_options(preprocess, use_switching_function, mm_charges_qm)
        if self._use_pme:
            # Every MM charge is kept, and any image will do: only the QM
            # region needs to be whole.
            if cell is None:
                raise ValueError("A cell is required with electrostatics='pme'")
            self._xyz_qm = _make_whole(self._xyz_qm, cell)
            if mm_charges_qm is not None:
                if mm_charges_qm.ndim == 1:
                    mm_charges_qm = mm_charges_qm.unsqueeze(0)
                mm_charges_qm = mm_charges_qm.to(
                    dtype=self._xyz_qm.dtype, device=self._xyz_qm.device
                ).expand(batch_size, -1)
        else:
            # Pre-process the coordinates and apply the switching function.
            self._xyz_qm, self._xyz_mm, self._charges_mm = _apply_cutoff(
                self._atomic_numbers,
                self._charges_mm,
                self._xyz_qm,
                self._xyz_mm,
                cell,
                self._cutoff,
                self._switch_width,
                preprocess,
                use_switching_function,
            )
            if preprocess:
                self._check_box(self._atomic_numbers, self._xyz_qm, cell)

        # Ensure qm_charge is a tensor and repeat for batch size if necessary
        if isinstance(qm_charge, int):
            qm_charge = _torch.full(
                (batch_size,),
                qm_charge if qm_charge != 0 else self._qm_charge,
                dtype=_torch.int64,
                device=self._device,
            )
        elif isinstance(qm_charge, _torch.Tensor):
            if qm_charge.ndim == 0:
                qm_charge = qm_charge.repeat(batch_size).to(self._device)
            elif qm_charge.shape[0] != batch_size:
                raise ValueError("'qm_charge' must have one charge per batch element")

        # If there are no point charges, return zeros.
        if xyz_mm.shape[1] == 0:
            return _torch.zeros(
                2, batch_size, dtype=self._xyz_qm.dtype, device=self._xyz_qm.device
            )

        ANGSTROM_TO_BOHR = 1.8897261258369282
        # Get the parameters from the base model:
        #    valence widths, core charges, valence charges, A_thole tensor
        # These are returned as batched tensors, so we need to extract the
        # first element of each.
        if external_params is not None:
            s = external_params["s"]
            q_core = external_params["q_core"]
            q_val = external_params["q_val"]
            mu = external_params.get("mu")
            theta = external_params.get("theta")

            xyz_qm_bohr = self._xyz_qm * ANGSTROM_TO_BOHR
            mask = atomic_numbers > 0

            species_id = self._emle_base._species_map[atomic_numbers]
            k = external_params["k_Z"][species_id]

            # Flexible alpha: per-atom correction to the per-species ratio.
            k_alpha = external_params.get("k_alpha")
            if k_alpha is not None:
                k = k * k_alpha

            r_data = self._emle_base._get_r_data(xyz_qm_bohr, mask)
            A_thole = self._emle_base._get_A_thole(
                r_data, s, q_val, k, external_params["a_Thole"]
            )
        else:
            s, q_core, q_val, A_thole = self._emle_base(
                self._atomic_numbers,
                self._xyz_qm,
                qm_charge,
            )
            mu = None
            theta = None

        # Convert coordinates to Bohr.
        xyz_qm_bohr = self._xyz_qm * ANGSTROM_TO_BOHR
        xyz_mm_bohr = self._xyz_mm * ANGSTROM_TO_BOHR

        # Compute the static energy.
        if self._method == "mm":
            q_core = self._q_core_mm.expand(batch_size, -1)
            q_val = _torch.zeros_like(
                q_core, dtype=self._charges_mm.dtype, device=self._device
            )

        mask = (self._atomic_numbers > 0).unsqueeze(-1)

        if self._method == "mechanical":
            q_core = q_core + q_val
            q_val = _torch.zeros_like(
                q_core, dtype=self._charges_mm.dtype, device=self._device
            )

        if self._use_pme:
            assert cell is not None
            energy = self._pme_energy(
                q_core,
                q_val,
                s,
                mu,
                theta,
                A_thole,
                cell * ANGSTROM_TO_BOHR,
                mm_charges_qm,
            )
            if theta is not None and not _torch.jit.is_scripting():
                self._warn_pme_order()
            return energy

        if self._use_fused_ops:
            if mu is None and theta is None:
                # Static energy, induced fields and the field of the MM charges
                # from one fused pass over the QM/MM pairs; the induced energy
                # is -0.5 mu . F0, with mu = A_thole^-1 fields.
                E_static, fields, F0 = _torch.ops.emle.electrostatics(
                    xyz_qm_bohr,
                    xyz_mm_bohr,
                    self._charges_mm,
                    s,
                    q_core,
                    q_val,
                    self._atomic_numbers > 0,
                )
                if self._method == "electrostatic":
                    mu_ind = self._emle_base._solve(
                        A_thole, fields.reshape(batch_size, -1)
                    )
                    E_ind = -0.5 * _torch.sum(
                        mu_ind * F0.reshape(batch_size, -1), dim=1
                    )
                else:
                    E_ind = _torch.zeros_like(E_static)
                return _torch.stack((E_static, E_ind), dim=0)

        mesh_data = self._emle_base._get_mesh_data(xyz_qm_bohr, xyz_mm_bohr, s, mask)
        E_static = self._emle_base.get_static_energy(
            q_core,
            q_val,
            self._charges_mm,
            mesh_data,
            mu,
            theta,
            s if self._smeared_multipoles else None,
        )

        # Compute the induced energy.
        if self._method == "electrostatic":
            E_ind = self._emle_base.get_induced_energy(
                A_thole, self._charges_mm, s, mesh_data, mask
            )
        else:
            E_ind = _torch.zeros_like(
                E_static, dtype=self._charges_mm.dtype, device=self._device
            )

        return _torch.stack((E_static, E_ind), dim=0)
