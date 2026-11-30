# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""EMLE model implementation."""

__author__ = "Lester Hedges"
__email__ = "lester.hedges@gmail.com"

__all__ = ["EMLE"]

import os as _os
from typing import Dict, Optional, Union

import numpy as _np
import scipy.io as _scipy_io
import torch as _torch
import torchani as _torchani
from torch import Tensor

from ._emle_base import EMLEBase as _EMLEBase
from ._utils import _apply_cutoff, _cell_and_inverse, _sanitize_alpha_mode


class EMLE(_torch.nn.Module):
    """
    Torch model for predicting static and induced EMLE energy components.
    """

    # Class attributes.

    # A flag for type inference. TorchScript doesn't support inheritance, so
    # we need to check for an object of type torch.nn.Module, and that it has
    # the required _is_emle attribute.
    _is_emle = True

    # Store the list of supported species.
    _species = [1, 6, 7, 8, 16]

    # TorchScript constant, so that the fused operator branch of forward is
    # only compiled when the operators are used.
    __constants__ = ["_use_fused_ops"]

    # The properties are only available before the model is scripted.
    __jit_unused_properties__ = ["cutoff", "switch_width"]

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
            requested) scales each QM/MM interaction smoothly to zero, i.e.
            the switching region is [(1 - switch_width) * cutoff, cutoff].
            If zero, interactions beyond the cutoff are zeroed.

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
            QM/MM electrostatics and, on CUDA devices, the AEVs. They give the
            same results (and finite gradients for zero-padded batches), are
            several times faster, use much less memory and can be captured in
            a CUDA graph. They are compiled on first use, which requires a C++
            compiler and, for CUDA, a CUDA toolkit (CUDA_HOME). Only first
            derivatives are supported, and no gradient is returned with
            respect to the cell, e.g. for a virial. A scripted model that uses
            them can only be loaded in a Python process that has loaded them.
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

        if create_aev_calculator:
            num_species = params.get("computer_n_species", len(n_ref))
            if not isinstance(dense_aev, bool):
                raise TypeError("'dense_aev' must be of type 'bool'")
            emle_aev_computer = EMLEAEVComputer(
                mask=aev_mask,
                num_species=num_species,
                device=device,
                dtype=dtype,
                dense=dense_aev,
                fused=use_fused_ops,
            )
        else:
            emle_aev_computer = EMLEAEVComputer(
                is_external=True,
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
            requested) scales each QM/MM interaction smoothly to zero. If
            zero, interactions beyond the cutoff are zeroed. If None, the
            current value is kept.
        """
        if cutoff is not None:
            if not isinstance(cutoff, (int, float)):
                raise TypeError("'cutoff' must be of type 'float'")
            if cutoff <= 0.0:
                raise ValueError("'cutoff' must be greater than zero")
            cutoff = float(cutoff)

        if switch_width is not None:
            if not isinstance(switch_width, (int, float)):
                raise TypeError("'switch_width' must be of type 'float'")
            if not 0.0 <= switch_width <= 1.0:
                raise ValueError("'switch_width' must be in the range [0, 1]")
            self._switch_width = float(switch_width)

        self._cutoff = cutoff

    def to(self, *args, **kwargs):
        """
        Performs Tensor dtype and/or device conversion on the model.
        """
        self._q_core_mm = self._q_core_mm.to(*args, **kwargs)
        self._emle_base = self._emle_base.to(*args, **kwargs)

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

        # Update the device attribute.
        self._device = self._q_core_mm.device

        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        self._q_core_mm = self._q_core_mm.cpu(**kwargs)
        self._emle_base = self._emle_base.cpu()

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
            The simulation cell vectors in Angstrom.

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

            When None, 's', 'q_core', 'q_val', and the Thole tensor are
            predicted by EMLEBase (original behaviour).

        preprocess: bool
            Whether to pre-process the input coordinates.
            This makes whole the QM region, re-images the MM atoms
            to their minimum image position with respect to the QM region
            centre, and zeroes the interaction of each QM/MM pair further
            apart than 'cutoff' (set in the constructor). Requires 'cutoff'
            to have been set when the model was created. If 'cell' is None
            the system is treated as non-periodic: the QM region is assumed
            to already be whole, no re-imaging is performed, and only the
            cutoff is applied.

        use_switching_function: bool
            Whether to scale each QM/MM interaction by a smooth switching
            function of the distance between the pair. Requires 'cutoff' to
            have been set when the model was created.

        Returns
        -------

        result: torch.Tensor (2,) or (2, BATCH)
            The static and induced EMLE energy components in Hartree.
        """
        return self._forward(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell,
            qm_charge,
            external_params,
            preprocess,
            use_switching_function,
            preprocess or use_switching_function,
            True,
        )

    def _forward(
        self,
        atomic_numbers: Tensor,
        charges_mm: Tensor,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        cell: Optional[Tensor],
        qm_charge: Union[int, Tensor],
        external_params: Optional[Dict[str, Tensor]],
        preprocess: bool,
        use_switching_function: bool,
        pair_cutoff: bool,
        check_cell: bool,
    ) -> Tensor:
        """
        Computes the static and induced EMLE energy components. See forward
        for the parameters. If 'pair_cutoff' is True, each QM/MM interaction
        beyond the cutoff is zeroed, or switched off smoothly if
        'use_switching_function' is True. This allows models that have
        already pre-processed the coordinates, and checked the cell if
        'check_cell' is False, to apply the cutoff.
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

        # Pre-process the coordinates and check the cell.
        self._xyz_qm, self._xyz_mm, self._charges_mm = _apply_cutoff(
            self._atomic_numbers,
            self._charges_mm,
            self._xyz_qm,
            self._xyz_mm,
            cell,
            self._cutoff,
            preprocess,
            use_switching_function and check_cell,
        )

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

            xyz_qm_bohr = self._xyz_qm * ANGSTROM_TO_BOHR
            mask = atomic_numbers > 0

            species_id = self._emle_base._species_map[atomic_numbers]
            k = external_params["k_Z"][species_id]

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

        # Convert coordinates to Bohr.
        xyz_qm_bohr = self._xyz_qm * ANGSTROM_TO_BOHR
        xyz_mm_bohr = self._xyz_mm * ANGSTROM_TO_BOHR
        cell_bohr = None if cell is None else cell * ANGSTROM_TO_BOHR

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

        cutoff_bohr: Optional[float] = None
        if pair_cutoff and self._cutoff is not None:
            cutoff_bohr = self._cutoff * ANGSTROM_TO_BOHR
        switch_width = self._switch_width if use_switching_function else 0.0

        if self._use_fused_ops:
            if mu is None:
                # Static energy, induced fields and the field of the MM charges
                # from one fused pass over the QM/MM pairs; the induced energy
                # is -0.5 mu . F0, with mu = A_thole^-1 fields.
                # A zero cell and inverse disable the minimum image.
                if cell_bohr is None:
                    cell_fused = _torch.zeros(
                        (batch_size, 3, 3),
                        dtype=xyz_qm_bohr.dtype,
                        device=xyz_qm_bohr.device,
                    )
                    inv_cell_fused = cell_fused
                else:
                    cell_fused, inv_cell_fused = _cell_and_inverse(cell_bohr)
                E_static, fields, F0 = _torch.ops.emle.electrostatics(
                    xyz_qm_bohr,
                    xyz_mm_bohr,
                    self._charges_mm,
                    s,
                    q_core,
                    q_val,
                    self._atomic_numbers > 0,
                    cell_fused,
                    inv_cell_fused,
                    -1.0 if cutoff_bohr is None else cutoff_bohr,
                    switch_width,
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

        mesh_data = self._emle_base._get_mesh_data(
            xyz_qm_bohr,
            xyz_mm_bohr,
            s,
            mask,
            cell_bohr,
            cutoff_bohr,
            switch_width,
        )
        E_static = self._emle_base.get_static_energy(
            q_core, q_val, self._charges_mm, mesh_data, mu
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
