# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""MACEEMLE model implementation."""

__author__ = "Joao Morado"
__email__ = "joaomorado@gmail.com"

__all__ = ["MACEEMLE", "MACEEMLEJoint"]

import io as _io
import os as _os
import torch as _torch
import warnings as _warnings

from typing import Dict, Final, List, Optional, Tuple, Union

from ._emle import EMLE as _EMLE
from ._utils import _apply_cutoff, _check_elements, _get_neighbor_pairs
from ._utils import _STATIC_MULTIPOLES
from ._utils import _sanitize_alpha_mode, _sanitize_static_multipoles

from torch import Tensor

try:
    from mace.calculators.foundations_models import mace_off as _mace_off

    _has_mace = True
except:
    _has_mace = False

try:
    from e3nn.util import jit as _e3nn_jit

    _has_e3nn = True
except:
    _has_e3nn = False

# Inject EnergyEMLEMACE into mace.modules.models so that torch.load() can
# deserialize saved EnergyEMLEMACE checkpoints.  Pickle records the class at
# its original location (mace.modules.models.EnergyEMLEMACE); we restore that
# binding here without modifying the mace package itself.
#
# e3nn loads constants.pt at import time via torch.load.  Under PyTorch >= 2.6
# the default weights_only=True rejects the slice object stored in that file.
# Allow slice globally so that e3nn (and therefore emle_mace) can be imported
# without requiring the TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD environment variable.
try:
    _torch.serialization.add_safe_globals([slice])
    from emle_mace.models import EnergyEMLEMACE as EnergyEMLEMACE  # noqa: F401
    import mace.modules.models as _mace_models_module

    if not hasattr(_mace_models_module, "EnergyEMLEMACE"):
        _mace_models_module.EnergyEMLEMACE = EnergyEMLEMACE
except Exception:
    # emle-mace not installed; torch.load() will fail for EnergyEMLEMACE checkpoints
    pass


def _is_energy_emle_mace(model) -> bool:
    # TorchScript-compiled models expose the source class name via
    # 'original_name'; plain nn.Modules expose it via __class__.__name__.
    name = getattr(model, "original_name", model.__class__.__name__)
    return name == "EnergyEMLEMACE"


def _get_mace_state(model) -> dict:
    # Compiled MACE models are ScriptModules, which can't be pickled, so
    # serialise them to bytes with torch.jit.save.
    state = model.__dict__.copy()
    modules = model._modules.copy()
    del modules["_mace"]
    mace_models = []
    for mace in modules.pop("_mace_models"):
        buffer = _io.BytesIO()
        _torch.jit.save(mace, buffer)
        mace_models.append(buffer.getvalue())
    state["_modules"] = modules
    state["_mace_model_bytes"] = mace_models
    return state


def _set_mace_state(model, state: dict) -> None:
    mace_models = state.pop("_mace_model_bytes")
    _torch.nn.Module.__setstate__(model, state)
    model._mace_models = _torch.nn.ModuleList(
        [_torch.jit.load(_io.BytesIO(b)) for b in mace_models]
    )
    model._mace = model._mace_models[0]


def _get_all_pairs(
    num_atoms: int, dtype: _torch.dtype, device: _torch.device
) -> Tuple[Tensor, Tensor]:
    """
    Get the edge indices and zero shifts for all pairs of atoms.

    Parameters
    ----------

    num_atoms: int
        The number of atoms.

    dtype: torch.dtype
        The data type of the shifts.

    device: torch.device
        The device of the tensors.

    Returns
    -------

    edge_index: torch.Tensor (2, N_EDGES)
        The edge indices.

    shifts: torch.Tensor (N_EDGES, 3)
        The edge shifts.
    """
    pairs = _torch.triu_indices(num_atoms, num_atoms, 1, device=device)
    i = pairs[0]
    j = pairs[1]
    edge_index = _torch.stack((_torch.cat((i, j)), _torch.cat((j, i))))
    shifts = _torch.zeros((edge_index.shape[1], 3), dtype=dtype, device=device)
    return edge_index, shifts


def _get_node_attrs(
    atomic_numbers: Tensor,
    z_to_index: Tensor,
    num_elements: int,
    dtype: _torch.dtype,
    capturable: bool,
) -> Tensor:
    """
    Get the one-hot node attributes for the MACE model, on the device.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (N_ATOMS,)
        Atomic numbers of the QM atoms.

    z_to_index: torch.Tensor (119,)
        The index of each element in the MACE model, -1 if unsupported.

    num_elements: int
        The number of elements in the MACE model.

    dtype: torch.dtype
        The data type of the node attributes.

    capturable: bool
        Whether the model can be captured in a CUDA graph, in which case the
        check for unsupported elements is skipped where it needs a host sync.

    Returns
    -------

    node_attrs: torch.Tensor (N_ATOMS, N_ELEMENTS)
        The node attributes.
    """
    index = z_to_index[atomic_numbers]
    _check_elements(index, atomic_numbers, capturable)

    elements = _torch.arange(num_elements, device=index.device)
    return (index.unsqueeze(-1) == elements).to(dtype)


def _batch_charge(
    qm_charge: Union[int, Tensor], i: int, num_batches: int
) -> Union[int, Tensor]:
    """
    Get the charge on the QM region of batch element 'i', as a tensor of
    shape (1,) if a charge is given for each batch element.
    """
    if isinstance(qm_charge, int):
        return qm_charge
    elif qm_charge.ndim == 0:
        return qm_charge
    elif qm_charge.shape[0] != num_batches:
        raise ValueError("'qm_charge' must have one charge per batch element")
    else:
        return qm_charge[i : i + 1]


def _charge_tensor(
    charge: Union[int, Tensor], dtype: _torch.dtype, device: _torch.device
) -> Tensor:
    """
    Convert a QM charge to a tensor of shape (1,). A separate function so that
    TorchScript refines the Union here, not in the caller: refining a Union
    that stays live after the branch serializes to code that fails to reload.
    """
    if isinstance(charge, int):
        return _torch.full((1,), charge, dtype=dtype, device=device)
    return charge.reshape(1).to(dtype=dtype, device=device)


class MACEEMLE(_torch.nn.Module):
    """
    Combined MACE and EMLE model. Predicts the in vacuo MACE energy along with
    static and induced EMLE energy components.
    """

    # Class attributes.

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
        mace_model=None,
        cutoff=None,
        switch_width=0.2,
        dense_graph=False,
        dense_aev=False,
        use_fused_ops=False,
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
                    are set to zero.

        alpha_mode: str
            How atomic polarizabilities are calculated.
                "fixed":
                    one volume scaling factor is used for each species
                "flexible":
                    scaling factors are obtained with GPR using the values learned
                    for each reference environmentw

        mm_charges: List[float], Tuple[Float], numpy.ndarray, torch.Tensor
            List of MM charges for atoms in the QM region in units of mod
            electron charge. This is required if the 'mm' method is specified.

        qm_charge: int
            The charge on the QM region. This can also be passed when calling
            the forward method. The non-default value will take precendence.

        mace_model: List[str], Tuple[str], str
            Name of the MACE model(s) to use.
            Available pre-trained models are 'mace-off23-small', 'mace-off23-medium', 'mace-off23-large'.
            To use a locally trained MACE model, provide the path to the model file.
            If None, the MACE-OFF23(S) model will be used by default.
            If more than one model is provided, only the energy from the first model will be returned
            in the forward pass, but the energy and forces from all models will be stored.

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

        dense_graph: bool
            Whether to pass all pairs of QM atoms to the MACE model, rather
            than only those within its cutoff. This gives the same results,
            since MACE zeroes the contributions of pairs beyond its cutoff,
            and allows the model to be captured in a CUDA graph. Query by
            committee, i.e. passing more than one MACE model, isn't supported
            in a CUDA graph.

        dense_aev: bool
            Whether to compute the AEVs with a dense implementation (all atom
            pairs and triples), which allows the model to be captured in a
            CUDA graph. See :class:`emle.models.EMLE` for the limitations.

        use_fused_ops: bool
            Whether to use the fused C++/CUDA operators (see emle._ops) for the
            EMLE model. See :class:`emle.models.EMLE` for the requirements.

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
            The data type to use for the models floating point tensors.
        """

        # Call the base class constructor.
        super().__init__()

        if not _has_mace:
            raise ImportError(
                'mace is required to use the MACEEMLE model. Install it with "pip install mace-torch"'
            )
        if not _has_e3nn:
            raise ImportError("e3nn is required to compile the MACEmodel.")

        if device is not None:
            if not isinstance(device, _torch.device):
                raise TypeError("'device' must be of type 'torch.device'")
        else:
            device = _torch.get_default_device()

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
        else:
            dtype = _torch.get_default_dtype()
        self._dtype = dtype

        if not isinstance(dense_graph, bool):
            raise TypeError("'dense_graph' must be of type 'bool'")
        self._dense_graph = dense_graph

        # Create an instance of the EMLE model.
        self._emle = _EMLE(
            model=emle_model,
            method=emle_method,
            alpha_mode=alpha_mode,
            mm_charges=mm_charges,
            qm_charge=qm_charge,
            cutoff=cutoff,
            switch_width=switch_width,
            dense_aev=dense_aev,
            use_fused_ops=use_fused_ops,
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

        if not isinstance(mace_model, (list, tuple)):
            mace_model = (
                [mace_model]
                if mace_model is None or isinstance(mace_model, str)
                else None
            )

        if mace_model is None or any(
            not isinstance(i, (str, type(None))) for i in mace_model
        ):
            raise TypeError(
                "'mace_model' must be a list, tuple, or str, with elements of type str or None"
            )

        from mace.tools.scripts_utils import extract_config_mace_model

        self._mace_models = _torch.nn.ModuleList()
        for model in mace_model:
            source_model = self._load_mace_model(model, device)

            # Already-compiled models (RecursiveScriptModule) cannot have their
            # config extracted via attribute introspection (ModuleList indexing
            # is not supported).  Reuse them directly after dtype conversion.
            if source_model.__class__.__name__ == "RecursiveScriptModule":
                self._mace_models.append(source_model.to(self._dtype))
                continue

            # Dispatch to the appropriate config extractor.
            if _is_energy_emle_mace(source_model):
                try:
                    from emle_mace.tools.model_utils import (
                        extract_config_emle_mace_model,
                    )

                    config = extract_config_emle_mace_model(source_model)
                except ImportError as e:
                    raise ImportError(
                        "emle-mace package is required to load EnergyEMLEMACE models. "
                        "Install it with: pip install emle-mace"
                    ) from e
            else:
                config = extract_config_mace_model(source_model)

            if "error" in config:
                raise ValueError(f"Failed to extract model config: {config['error']}")

            # Create the target model.
            if _is_energy_emle_mace(source_model):
                from emle_mace.models import EnergyEMLEMACE as _EnergyEMLEMACE

                _model_cls = _EnergyEMLEMACE
            else:
                _model_cls = source_model.__class__
            target_model = _model_cls(**config).to(device)

            # Load the state dict.
            target_model.load_state_dict(source_model.state_dict(), strict=False)

            # Compile the model.
            self._mace_models.append(_e3nn_jit.compile(target_model).to(self._dtype))

        # Set the MACE model to the first model.
        self._mace = self._mace_models[0]

        self._E_vac_qbc = _torch.empty(0, dtype=self._dtype)
        self._grads_qbc = _torch.empty(0, dtype=self._dtype)

        # Create the z_table of the MACE model.
        self._z_table = [int(z.item()) for z in self._mace.atomic_numbers]
        self._r_max = self._mace.r_max.item()

        # Map atomic numbers to their index in the z_table.
        z_to_index = _torch.full((119,), -1, dtype=_torch.long)
        for index, z in enumerate(self._z_table):
            z_to_index[z] = index
        self.register_buffer("_z_to_index", z_to_index.to(device))
        self._num_elements = len(self._z_table)

        # No PBCs for now.
        self.register_buffer(
            "_pbc",
            _torch.tensor(
                [False, False, False], dtype=_torch.bool, requires_grad=False
            ),
        )
        self.register_buffer(
            "_cell", _torch.zeros((3, 3), dtype=self._dtype, requires_grad=False)
        )

        # Set the _get_neighbor_pairs method on the instance.
        self._get_neighbor_pairs = _get_neighbor_pairs

    @staticmethod
    def _load_mace_model(mace_model: str, device: _torch.device):
        """
        Load a MACE model.

        Parameters
        ----------
        mace_model: str
            Path to the MACE model file or the name of the pre-trained MACE model.
        device: torch.device
            Device on which to load the model.

        Returns
        -------
        source_model: torch.nn.Module
            The MACE model.
        """
        # Load the MACE model.
        if mace_model is not None:
            if not isinstance(mace_model, str):
                raise TypeError("'mace_model' must be of type 'str'")
            # Convert to lower case and remove whitespace.
            formatted_mace_model = mace_model.lower().replace(" ", "")
            if formatted_mace_model.startswith("mace-off23"):
                size = formatted_mace_model.split("-")[-1]
                if not size in ["small", "medium", "large"]:
                    raise ValueError(
                        f"Unsupported MACE model: '{mace_model}'. Available MACE-OFF23 models are "
                        "'mace-off23-small', 'mace-off23-medium', 'mace-off23-large'"
                    )
                source_model = _mace_off(
                    model=size, device=device, return_raw_model=True
                )
            else:
                # Assuming that the model is a local model.
                if _os.path.exists(mace_model):
                    source_model = _torch.load(
                        mace_model, map_location=device, weights_only=False
                    )
                else:
                    raise FileNotFoundError(f"MACE model file not found: {mace_model}")
        else:
            # If no MACE model is provided, use the default MACE-OFF23(S) model.
            source_model = _mace_off(
                model="small", device=device, return_raw_model=True
            )

        return source_model

    def __getstate__(self):
        return _get_mace_state(self)

    def __setstate__(self, state):
        _set_mace_state(self, state)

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
        self._emle = self._emle.to(*args, **kwargs)
        self._mace = self._mace.to(*args, **kwargs)
        device = _torch._C._nn._parse_to(*args, **kwargs)[0]
        if device is not None:
            self._z_to_index = self._z_to_index.to(device)
        self._mace_models = _torch.nn.ModuleList(
            [model.to(*args, **kwargs) for model in self._mace_models]
        )
        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        self._emle = self._emle.cpu(**kwargs)
        self._mace = self._mace.cpu(**kwargs)
        self._z_to_index = self._z_to_index.cpu(**kwargs)
        self._mace_models = _torch.nn.ModuleList(
            [model.cpu(**kwargs) for model in self._mace_models]
        )
        return self

    def cuda(self, **kwargs):
        """
        Move all model parameters and buffers to CUDA memory.
        """
        self._emle = self._emle.cuda(**kwargs)
        self._mace = self._mace.cuda(**kwargs)
        self._z_to_index = self._z_to_index.cuda(**kwargs)
        self._mace_models = _torch.nn.ModuleList(
            [model.cuda(**kwargs) for model in self._mace_models]
        )
        return self

    def double(self):
        """
        Cast all floating point model parameters and buffers to float64 precision.
        """
        self._emle = self._emle.double()
        self._mace = self._mace.double()
        self._mace_models = _torch.nn.ModuleList(
            [model.double() for model in self._mace_models]
        )
        return self

    def float(self):
        """
        Cast all floating point model parameters and buffers to float32 precision.
        """
        self._emle = self._emle.float()
        self._mace = self._mace.float()
        self._mace_models = _torch.nn.ModuleList(
            [model.float() for model in self._mace_models]
        )
        return self

    def forward(
        self,
        atomic_numbers: Tensor,
        charges_mm: Tensor,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        cell: Optional[Tensor] = None,
        qm_charge: Union[int, Tensor] = 0,
        preprocess: bool = False,
        use_switching_function: bool = False,
        mm_charges_qm: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute the the MACE and static and induced EMLE energy components.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
            Atomic numbers of QM atoms.

        charges_mm: torch.Tensor (max_mm_atoms,) or (BATCH, max_mm_atoms)
            MM point charges in atomic units.

        xyz_qm: torch.Tensor (N_QM_ATOMS, 3), or (BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Angstrom.

        xyz_mm: torch.Tensor (N_MM_ATOMS, 3) or (BATCH, N_MM_ATOMS, 3)
            Positions of MM atoms in Angstrom.

        cell: torch.Tensor (3, 3) or (BATCH, 3, 3), optional
            The simulation cell vectors in Angstrom.

        qm_charge: int or torch.Tensor (BATCH,)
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
            The MACE and static and induced EMLE energy components in Hartree.
        """
        # TorchScript requires constants to be local variables.
        EV_TO_HARTREE = 0.0367492929

        # Get the device.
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

        # Store the number of batches.
        num_batches = atomic_numbers.shape[0]

        # Store the number of models.
        num_models = len(self._mace_models)

        # Create tensors to store the data for QbC.
        self._E_vac_qbc = _torch.empty(
            num_models, num_batches, dtype=self._dtype, device=device
        )
        self._grads_qbc = _torch.empty(
            num_models,
            num_batches,
            xyz_qm.shape[1],
            3,
            dtype=self._dtype,
            device=device,
        )

        # Create tensors to store the results.
        results_E_vac = _torch.empty(num_batches, dtype=self._dtype, device=device)
        results_E_emle_static = _torch.empty(
            num_batches, dtype=self._dtype, device=device
        )
        results_E_emle_induced = _torch.empty(
            num_batches, dtype=self._dtype, device=device
        )

        # The graph inputs for a single configuration, created on the device.
        num_atoms = atomic_numbers.shape[1]
        ptr = _torch.arange(2, device=device) * num_atoms
        batch = _torch.zeros(num_atoms, dtype=_torch.long, device=device)

        # Loop over the batches.
        for i in range(num_batches):
            # Get the edge index and shifts for this configuration.
            if self._dense_graph:
                edge_index, shifts = _get_all_pairs(num_atoms, self._dtype, device)
            else:
                edge_index, shifts = self._get_neighbor_pairs(
                    xyz_qm[i], None, self._r_max, self._dtype, device
                )

            # Get the cell for this configuration.
            cell_i: Optional[Tensor] = None
            if cell is not None:
                cell_i = cell if cell.ndim == 2 else cell[i]
                cell_i = cell_i.to(self._dtype).to(device)

            node_attrs = _get_node_attrs(
                atomic_numbers[i],
                self._z_to_index,
                self._num_elements,
                self._dtype,
                self._dense_graph,
            )

            positions = xyz_qm[i].to(self._dtype)

            # Create the input dictionary
            input_dict = {
                "ptr": ptr,
                "node_attrs": node_attrs,
                "batch": batch,
                "pbc": self._pbc,
                "positions": positions,
                "edge_index": edge_index,
                "shifts": shifts,
                "cell": self._cell if cell_i is None else cell_i,
            }

            E_vac = self._mace(input_dict, compute_force=False)["interaction_energy"]

            assert (
                E_vac is not None
            ), "The model did not return any energy. Please check the input."

            results_E_vac[i] = E_vac[0] * EV_TO_HARTREE

            # Hold a handle to the upstream-graph-bearing positions before
            # the detach below, so slot 0 of the QbC loop can reuse the
            # primary forward via autograd.grad against this tensor.
            primary_positions = input_dict["positions"]

            # Decouple the positions from the computation graph for the next models.
            input_dict["positions"] = (
                input_dict["positions"].clone().detach().requires_grad_(True)
            )

            # Do inference for the other models. Iterate over the full
            # ModuleList (TorchScript can't slice it) and branch on j == 0
            # to reuse the primary forward instead of recomputing it. The
            # autograd.grad call is hoisted out of the if/else so the
            # grads_qbc assignment site is unconditional within the loop
            # body — TorchScript's loop-carried type analysis requires this
            # to keep the variable typed as Optional[Tensor] across
            # iterations (otherwise the post-assert narrowing to Tensor
            # leaks into the next iteration's entry type).
            if len(self._mace_models) > 1:
                for j, mace in enumerate(self._mace_models):
                    if j == 0:
                        # Reuse the primary call's E_vac. retain_graph=True
                        # keeps the xyz_qm -> results_E_vac graph alive for
                        # upstream backward.
                        E_vac_qbc = E_vac
                        target_positions = primary_positions
                        retain = True
                    else:
                        E_vac_qbc_opt = mace(input_dict, compute_force=False)[
                            "interaction_energy"
                        ]
                        assert (
                            E_vac_qbc_opt is not None
                        ), "The model did not return any energy. Please check the input."
                        E_vac_qbc = E_vac_qbc_opt
                        target_positions = input_dict["positions"]
                        retain = False
                    grads_qbc = _torch.autograd.grad(
                        [E_vac_qbc], [target_positions], retain_graph=retain
                    )[0]
                    assert grads_qbc is not None, "Gradient computation failed"

                    # Store the results.
                    self._E_vac_qbc[j, i] = E_vac_qbc[0] * EV_TO_HARTREE
                    self._grads_qbc[j, i] = grads_qbc * EV_TO_HARTREE

            # If there are no point charges, return the in vacuo energy and zeros
            # for the static and induced terms.
            if len(xyz_mm[i]) == 0:
                zero = _torch.tensor(0.0, dtype=xyz_qm.dtype, device=device)
                results_E_emle_static[i] = zero
                results_E_emle_induced[i] = zero
            else:
                # Get the EMLE energy components. Pass only batch element i so
                # that the coordinate tensors inside EMLE.forward are batch=1
                # and consistent with the per-element loop here.
                E_emle = self._emle(
                    atomic_numbers[i : i + 1],
                    charges_mm[i : i + 1],
                    xyz_qm[i : i + 1],
                    xyz_mm[i : i + 1],
                    cell_i,
                    _batch_charge(qm_charge, i, num_batches),
                    mm_charges_qm=(
                        None if mm_charges_qm is None else mm_charges_qm[i : i + 1]
                    ),
                )
                results_E_emle_static[i] = E_emle[0][0]
                results_E_emle_induced[i] = E_emle[1][0]

        # Return the MACE and EMLE energy components.
        return _torch.stack(
            [results_E_vac, results_E_emle_static, results_E_emle_induced]
        )


class MACEEMLEJoint(_torch.nn.Module):
    """
    Combined MACE and EMLE model. Predicts the in vacuo MACE energy along with
    static and induced EMLE energy components from a single MACE EqGNN.
    """

    # Class attributes.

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
        mm_charges=None,
        qm_charge=0,
        mace_model=None,
        static_multipoles=None,
        cutoff=None,
        switch_width=0.2,
        dense_graph=False,
        use_fused_ops=False,
        electrostatics="cutoff",
        pme_cutoff=12.0,
        pme_spacing=None,
        pme_order=None,
        pme_tolerance=2e-5,
        qm_images=False,
        smeared_multipoles=False,
        device=None,
        dtype=None,
        alpha_mode="fixed",
    ):
        """
        Constructor.

        Parameters
        ----------

        emle_model: str
            Path to a custom EMLE model parameter file. If None, the default
            model will be used.

        emle_method: str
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
                    are set to zero.

        mm_charges: List[float], Tuple[Float], numpy.ndarray, torch.Tensor
            List of MM charges for atoms in the QM region in units of mod
            electron charge. This is required if the 'mm' method is specified.

        qm_charge: int
            The charge on the QM region. This can also be passed when calling
            the forward method. The non-default value will take precendence.

        mace_model: List[str], Tuple[str], str
            Name of the MACE model(s) to use.
            Available pre-trained models are 'mace-off23-small', 'mace-off23-medium', 'mace-off23-large'.
            To use a locally trained MACE model, provide the path to the model file.
            If None, the MACE-OFF23(S) model will be used by default.
            If more than one model is provided, only the energy from the first model will be returned
            in the forward pass, but the energy and forces from all models will be stored.

        static_multipoles: str
            The MACE-predicted static atomic multipoles in the electrostatic
            embedding: "charges", "dipoles" (charges and dipoles) or
            "quadrupoles" (charges, dipoles and quadrupoles). None uses
            everything the model predicts.

        alpha_mode: str
            How atomic polarizabilities are calculated.
                "fixed":
                    atomic polarizabilities are proportional to the MBIS
                    volumes (per-element ratio k_Z only).
                "flexible":
                    the per-element ratio k_Z is additionally multiplied by
                    the MACE-predicted per-atom correction 'k_alpha', making
                    the atomic polarizabilities environment dependent.
                    Requires a MACE model trained with the k_alpha head.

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

        dense_graph: bool
            Whether to pass all pairs of QM atoms to the MACE model, rather
            than only those within its cutoff. This gives the same results,
            since MACE zeroes the contributions of pairs beyond its cutoff,
            and allows the model to be captured in a CUDA graph. Query by
            committee, i.e. passing more than one MACE model, isn't supported
            in a CUDA graph.

        use_fused_ops: bool
            Whether to use the fused C++/CUDA operators (see emle._ops) for the
            EMLE model. See :class:`emle.models.EMLE` for the requirements.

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
            B-spline order for "pme". Forces on static quadrupoles need 5 or
            more. If None, 5 with static quadrupoles and 4 without. A lower
            order with quadrupoles gives a warning.

        pme_tolerance: float
            Ewald error tolerance for "pme".

        qm_images: bool
            With "pme", whether the QM multipoles also interact with the
            periodic images of the QM region.

        smeared_multipoles: bool
            Whether the static dipoles and quadrupoles are smeared over the
            Slater valence densities, rather than point multipoles. See
            emle.models.EMLE.

        device: torch.device
            The device on which to run the model.

        dtype: torch.dtype
            The data type to use for the models floating point tensors.
        """

        # Call the base class constructor.
        super().__init__()

        if not _has_mace:
            raise ImportError(
                'mace is required to use the MACEEMLE model. Install it with "pip install mace-torch"'
            )
        if not _has_e3nn:
            raise ImportError("e3nn is required to compile the MACEmodel.")

        if device is not None:
            if not isinstance(device, _torch.device):
                raise TypeError("'device' must be of type 'torch.device'")
        else:
            device = _torch.get_default_device()

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
        else:
            dtype = _torch.get_default_dtype()
        self._dtype = dtype

        if not isinstance(dense_graph, bool):
            raise TypeError("'dense_graph' must be of type 'bool'")
        self._dense_graph = dense_graph

        if not isinstance(mace_model, (list, tuple)):
            mace_model = (
                [mace_model]
                if mace_model is None or isinstance(mace_model, str)
                else None
            )

        if mace_model is None or any(
            not isinstance(i, (str, type(None))) for i in mace_model
        ):
            raise TypeError(
                "'mace_model' must be a list, tuple, or str, with elements "
                "of type str or None"
            )

        from mace.tools.scripts_utils import extract_config_mace_model

        self._mace_models = _torch.nn.ModuleList()
        for model in mace_model:
            source_model = self._load_mace_model(model, device)

            # Already-compiled models (RecursiveScriptModule) cannot have their
            # config extracted via attribute introspection (ModuleList indexing
            # is not supported).  Reuse them directly after dtype conversion.
            if source_model.__class__.__name__ == "RecursiveScriptModule":
                self._mace_models.append(source_model.to(self._dtype))
                continue

            # Dispatch to the appropriate config extractor.
            if _is_energy_emle_mace(source_model):
                try:
                    from emle_mace.tools.model_utils import (
                        extract_config_emle_mace_model,
                    )

                    config = extract_config_emle_mace_model(source_model)
                except ImportError as e:
                    raise ImportError(
                        "emle-mace package is required to load EnergyEMLEMACE models. "
                        "Install it with: pip install emle-mace"
                    ) from e
            else:
                config = extract_config_mace_model(source_model)

            if "error" in config:
                raise ValueError(f"Failed to extract model config: {config['error']}")

            # Create the target model.
            if _is_energy_emle_mace(source_model):
                from emle_mace.models import EnergyEMLEMACE as _EnergyEMLEMACE

                _model_cls = _EnergyEMLEMACE
            else:
                _model_cls = source_model.__class__
            target_model = _model_cls(**config).to(device)

            # Load the state dict.
            target_model.load_state_dict(source_model.state_dict(), strict=False)

            # Compile the model.
            self._mace_models.append(_e3nn_jit.compile(target_model).to(self._dtype))

        # Set the MACE model to the first model.
        self._mace = self._mace_models[0]

        self._E_vac_qbc = _torch.empty(0, dtype=self._dtype)
        self._grads_qbc = _torch.empty(0, dtype=self._dtype)

        # Per-batch-element EMLE quantities predicted by the MACE model,
        # exposed here so the EMLECalculator can write them into the QM xyz
        # trajectory (see emle/calculator.py) and the EMLEAnalyzer can
        # recompute polarisabilities / energies from them. Keys:
        #   's'      - valence widths
        #   'q_core' - core charges
        #   'q_val'  - valence charges (= total MACE charges minus q_core);
        #              name matches EMLE.forward's `external_params`
        #   'q'      - total charges (= q_core + q_val); kept for parity with
        #              the training-data extXYZ produced by tarball-to-extxyz
        #   'mu'     - static atomic dipoles (3-vectors)
        #   'theta'  - static atomic quadrupoles (3x3 symmetric traceless)
        # Cleared by reset_emle() at the start of each forward() call, then
        # one tensor is appended per batch element inside forward().
        self.emle_values: Dict[str, List[Tensor]] = {
            "s": [_torch.empty(0, dtype=self._dtype)],
            "q_core": [_torch.empty(0, dtype=self._dtype)],
            "q_val": [_torch.empty(0, dtype=self._dtype)],
            "q": [_torch.empty(0, dtype=self._dtype)],
            "mu": [_torch.empty(0, dtype=self._dtype)],
            "theta": [_torch.empty(0, dtype=self._dtype)],
            "k_alpha": [_torch.empty(0, dtype=self._dtype)],
        }

        # Create the z_table of the MACE model.
        self._z_table = [int(z.item()) for z in self._mace.atomic_numbers]
        self._r_max = self._mace.r_max.item()

        # Map atomic numbers to their index in the z_table.
        z_to_index = _torch.full((119,), -1, dtype=_torch.long)
        for index, z in enumerate(self._z_table):
            z_to_index[z] = index
        self.register_buffer("_z_to_index", z_to_index.to(device))
        self._num_elements = len(self._z_table)

        # No PBCs for now.
        self.register_buffer(
            "_pbc",
            _torch.tensor(
                [False, False, False], dtype=_torch.bool, requires_grad=False
            ),
        )
        self.register_buffer(
            "_cell", _torch.zeros((3, 3), dtype=self._dtype, requires_grad=False)
        )

        # Set the _get_neighbor_pairs method on the instance.
        self._get_neighbor_pairs = _get_neighbor_pairs

        model_L = getattr(self._mace, "max_static_L", None)
        if model_L is None:
            # Models from before max_static_L: use_quadrupoles=True predicts
            # dipoles and quadrupoles, older models dipoles only.
            model_L = 2 if getattr(self._mace, "use_quadrupoles", False) else 1
        max_static_L = _sanitize_static_multipoles(static_multipoles)
        if max_static_L is None:
            max_static_L = model_L
        elif max_static_L > model_L:
            raise ValueError(
                f"static_multipoles='{static_multipoles}' requested, but the "
                f"model only predicts {_STATIC_MULTIPOLES[model_L]}"
            )
        self.max_static_L: int = int(max_static_L)
        self._flexible_alpha = _sanitize_alpha_mode(alpha_mode) == "flexible"
        # Models without the k_alpha head return k_alpha = 1, which would
        # silently give fixed polarizabilities.
        if self._flexible_alpha and not getattr(
            self._mace, "use_flexible_alpha", False
        ):
            raise ValueError(
                "alpha_mode='flexible' requires a MACE model trained with the "
                "k_alpha head (emle-mace-train --use_flexible_alpha)."
            )

        # The static multipoles are known only now, so EMLE is created last.
        # Forces on static quadrupoles need continuous third derivatives of
        # the PME B-splines.
        if pme_order is None:
            pme_order = 5 if self.max_static_L >= 2 else 4
        warn_order = (
            isinstance(electrostatics, str)
            and electrostatics.lower().replace(" ", "") == "pme"
            and self.max_static_L >= 2
            and isinstance(pme_order, int)
            and pme_order < 5
        )
        if warn_order:
            _warnings.warn(
                "Forces on static quadrupoles need 'pme_order' of 5 or more for "
                f"continuous forces, but it is {pme_order}"
            )

        # Create an instance of the EMLE model.
        # a_Thole, k_Z and k_alpha come from the MACE model, so EMLE is fixed.
        self._emle = _EMLE(
            model=emle_model,
            method=emle_method,
            alpha_mode="fixed",
            mm_charges=mm_charges,
            qm_charge=qm_charge,
            cutoff=cutoff,
            switch_width=switch_width,
            use_fused_ops=use_fused_ops,
            electrostatics=electrostatics,
            pme_cutoff=pme_cutoff,
            pme_spacing=pme_spacing,
            pme_order=pme_order,
            pme_tolerance=pme_tolerance,
            qm_images=qm_images,
            smeared_multipoles=smeared_multipoles,
            device=device,
            dtype=dtype,
            create_aev_calculator=True,
        )
        # Already warned about the order, so EMLE need not warn again.
        self._emle._order_warned = warn_order

    @staticmethod
    def _load_mace_model(mace_model: str, device: _torch.device):
        """
        Load a MACE model.

        Parameters
        ----------
        mace_model: str
            Path to the MACE model file or the name of the pre-trained MACE model.
        device: torch.device
            Device on which to load the model.

        Returns
        -------
        source_model: torch.nn.Module
            The MACE model.
        """
        # Load the MACE model.
        if mace_model is not None:
            if not isinstance(mace_model, str):
                raise TypeError("'mace_model' must be of type 'str'")
            # Convert to lower case and remove whitespace.
            formatted_mace_model = mace_model.lower().replace(" ", "")
            if formatted_mace_model.startswith("mace-off23"):
                size = formatted_mace_model.split("-")[-1]
                if not size in ["small", "medium", "large"]:
                    raise ValueError(
                        f"Unsupported MACE model: '{mace_model}'. Available MACE-OFF23 models are "
                        "'mace-off23-small', 'mace-off23-medium', 'mace-off23-large'"
                    )
                source_model = _mace_off(
                    model=size, device=device, return_raw_model=True
                )
            else:
                # Assuming that the model is a local model.
                if _os.path.exists(mace_model):
                    source_model = _torch.load(
                        mace_model, map_location=device, weights_only=False
                    )
                else:
                    raise FileNotFoundError(f"MACE model file not found: {mace_model}")
        else:
            # If no MACE model is provided, use the default MACE-OFF23(S) model.
            source_model = _mace_off(
                model="small", device=device, return_raw_model=True
            )

        return source_model

    def __getstate__(self):
        return _get_mace_state(self)

    def __setstate__(self, state):
        _set_mace_state(self, state)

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
        self._emle = self._emle.to(*args, **kwargs)
        self._mace = self._mace.to(*args, **kwargs)
        device = _torch._C._nn._parse_to(*args, **kwargs)[0]
        if device is not None:
            self._z_to_index = self._z_to_index.to(device)
        self._mace_models = _torch.nn.ModuleList(
            [model.to(*args, **kwargs) for model in self._mace_models]
        )
        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        self._emle = self._emle.cpu(**kwargs)
        self._mace = self._mace.cpu(**kwargs)
        self._z_to_index = self._z_to_index.cpu(**kwargs)
        self._mace_models = _torch.nn.ModuleList(
            [model.cpu(**kwargs) for model in self._mace_models]
        )
        return self

    def cuda(self, **kwargs):
        """
        Move all model parameters and buffers to CUDA memory.
        """
        self._emle = self._emle.cuda(**kwargs)
        self._mace = self._mace.cuda(**kwargs)
        self._z_to_index = self._z_to_index.cuda(**kwargs)
        self._mace_models = _torch.nn.ModuleList(
            [model.cuda(**kwargs) for model in self._mace_models]
        )
        return self

    def double(self):
        """
        Cast all floating point model parameters and buffers to float64 precision.
        """
        self._emle = self._emle.double()
        self._mace = self._mace.double()
        self._mace_models = _torch.nn.ModuleList(
            [model.double() for model in self._mace_models]
        )
        return self

    def float(self):
        """
        Cast all floating point model parameters and buffers to float32 precision.
        """
        self._emle = self._emle.float()
        self._mace = self._mace.float()
        self._mace_models = _torch.nn.ModuleList(
            [model.float() for model in self._mace_models]
        )
        return self

    def forward(
        self,
        atomic_numbers: Tensor,
        charges_mm: Tensor,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        cell: Optional[Tensor] = None,
        qm_charge: Union[int, Tensor] = 0,
        preprocess: bool = False,
        use_switching_function: bool = False,
        mm_charges_qm: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute the MACE and static and induced EMLE energy components.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
            Atomic numbers of QM atoms.

        charges_mm: torch.Tensor (max_mm_atoms,) or (BATCH, max_mm_atoms)
            MM point charges in atomic units.

        xyz_qm: torch.Tensor (N_QM_ATOMS, 3), or (BATCH, N_QM_ATOMS, 3)
            Positions of QM atoms in Angstrom.

        xyz_mm: torch.Tensor (N_MM_ATOMS, 3) or (BATCH, N_MM_ATOMS, 3)
            Positions of MM atoms in Angstrom.

        cell: torch.Tensor (3, 3) or (BATCH, 3, 3), optional
            The simulation cell vectors in Angstrom.

        qm_charge: int or torch.Tensor (BATCH,)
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
            The MACE and static and induced EMLE energy components in Hartree.
        """
        # TorchScript requires constants to be local variables.
        EV_TO_HARTREE = 0.0367492929

        # Get the device.
        device = xyz_qm.device

        self.reset_emle()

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

        # Store the number of batches.
        num_batches = atomic_numbers.shape[0]

        # Store the number of models.
        num_models = len(self._mace_models)

        # Fixed model parameters, pulled out of the per-batch loop.
        a_Thole = self._mace.a_Thole
        k_Z = self._mace.elements_alpha_v_ratios

        # Create tensors to store the data for QbC.
        self._E_vac_qbc = _torch.empty(
            num_models, num_batches, dtype=self._dtype, device=device
        )
        self._grads_qbc = _torch.empty(
            num_models,
            num_batches,
            xyz_qm.shape[1],
            3,
            dtype=self._dtype,
            device=device,
        )

        # Create tensors to store the results.
        results_E_vac = _torch.empty(num_batches, dtype=self._dtype, device=device)
        results_E_emle_static = _torch.empty(
            num_batches, dtype=self._dtype, device=device
        )
        results_E_emle_induced = _torch.empty(
            num_batches, dtype=self._dtype, device=device
        )

        # The graph inputs for a single configuration, created on the device.
        num_atoms = atomic_numbers.shape[1]
        ptr = _torch.arange(2, device=device) * num_atoms
        batch = _torch.zeros(num_atoms, dtype=_torch.long, device=device)

        # Loop over the batches.
        for i in range(num_batches):
            # Get the edge index and shifts for this configuration.
            if self._dense_graph:
                edge_index, shifts = _get_all_pairs(num_atoms, self._dtype, device)
            else:
                edge_index, shifts = self._get_neighbor_pairs(
                    xyz_qm[i], None, self._r_max, self._dtype, device
                )

            # Get the cell for this configuration.
            cell_i: Optional[Tensor] = None
            if cell is not None:
                cell_i = cell if cell.ndim == 2 else cell[i]
                cell_i = cell_i.to(self._dtype).to(device)

            node_attrs = _get_node_attrs(
                atomic_numbers[i],
                self._z_to_index,
                self._num_elements,
                self._dtype,
                self._dense_graph,
            )

            positions = xyz_qm[i].to(self._dtype)

            charge_i = _batch_charge(qm_charge, i, num_batches)
            total_charge = _charge_tensor(charge_i, self._dtype, device)

            # Create the input dictionary
            input_dict = {
                "ptr": ptr,
                "node_attrs": node_attrs,
                "batch": batch,
                "head": _torch.zeros(1, dtype=_torch.int, device=device),
                "pbc": self._pbc,
                "positions": positions,
                "edge_index": edge_index,
                "shifts": shifts,
                "cell": self._cell if cell_i is None else cell_i,
                "total_charge": total_charge,
            }

            # Run MACE once, reusing its output to feed EMLE via external_params.
            output = self._mace(input_dict, compute_force=False)

            E_vac = output["interaction_energy"]
            s = output["valence_widths"]
            q_core = output["core_charges"]
            q = output["charges"]
            mu_out = output["atomic_dipoles"]
            theta_out = output.get("atomic_quadrupoles")

            assert s is not None
            assert q_core is not None
            assert q is not None

            q_val = q - q_core

            # Store per-batch-element tensors so the calculator can write them
            # into the QM xyz trajectory. Both q_val (EMLE.forward convention)
            # and q (total, for parity with the training-data extXYZ written
            # by tarball-to-extxyz) are stored.
            self.emle_values["s"].append(s)
            self.emle_values["q_core"].append(q_core)
            self.emle_values["q_val"].append(q_val)
            self.emle_values["q"].append(q)
            if mu_out is not None:
                self.emle_values["mu"].append(mu_out)
            if theta_out is not None:
                self.emle_values["theta"].append(theta_out)

            s = s.view(1, -1)
            q_core = q_core.view(1, -1)
            q_val = q_val.view(1, -1)
            mu: Optional[Tensor] = None
            if self.max_static_L >= 1:
                assert mu_out is not None
                mu = mu_out.view(1, -1, 3)
            theta: Optional[Tensor] = None
            if self.max_static_L >= 2:
                assert theta_out is not None
                theta = theta_out.view(1, -1, 3, 3)

            # Per-atom flexible polarizability correction (optional).
            k_alpha: Optional[Tensor] = None
            if self._flexible_alpha:
                k_alpha_out = output.get("k_alpha")
                assert (
                    k_alpha_out is not None
                ), "alpha_mode='flexible' but the MACE model did not return 'k_alpha'."
                k_alpha = k_alpha_out.view(1, -1)

            # Stored for EMLEAnalyzer.
            if k_alpha is not None:
                self.emle_values["k_alpha"].append(k_alpha.view(-1))
            else:
                self.emle_values["k_alpha"].append(_torch.ones_like(s.view(-1)))

            assert (
                E_vac is not None
            ), "The model did not return any energy. Please check the input."

            results_E_vac[i] = E_vac[0] * EV_TO_HARTREE

            # Hold a handle to the upstream-graph-bearing positions before
            # the detach below, so slot 0 of the QbC loop can reuse the
            # primary forward via autograd.grad against this tensor.
            primary_positions = input_dict["positions"]

            # Decouple the positions from the computation graph for the next models.
            input_dict["positions"] = (
                input_dict["positions"].clone().detach().requires_grad_(True)
            )

            # Do inference for the other models. Iterate over the full
            # ModuleList (TorchScript can't slice it) and branch on j == 0
            # to reuse the primary forward instead of recomputing it. The
            # autograd.grad call is hoisted out of the if/else so the
            # grads_qbc assignment site is unconditional within the loop
            # body — TorchScript's loop-carried type analysis requires this
            # to keep the variable typed as Optional[Tensor] across
            # iterations (otherwise the post-assert narrowing to Tensor
            # leaks into the next iteration's entry type).
            if len(self._mace_models) > 1:
                for j, mace in enumerate(self._mace_models):
                    if j == 0:
                        # Reuse the primary call's E_vac. retain_graph=True
                        # keeps the xyz_qm -> results_E_vac graph alive for
                        # upstream backward.
                        E_vac_qbc = E_vac
                        target_positions = primary_positions
                        retain = True
                    else:
                        E_vac_qbc_opt = mace(input_dict, compute_force=False)[
                            "interaction_energy"
                        ]
                        assert (
                            E_vac_qbc_opt is not None
                        ), "The model did not return any energy. Please check the input."
                        E_vac_qbc = E_vac_qbc_opt
                        target_positions = input_dict["positions"]
                        retain = False
                    grads_qbc = _torch.autograd.grad(
                        [E_vac_qbc], [target_positions], retain_graph=retain
                    )[0]
                    assert grads_qbc is not None, "Gradient computation failed"

                    # Store the results.
                    self._E_vac_qbc[j, i] = E_vac_qbc[0] * EV_TO_HARTREE
                    self._grads_qbc[j, i] = grads_qbc * EV_TO_HARTREE

            # If there are no point charges, return the in vacuo energy and zeros
            # for the static and induced terms.
            if len(xyz_mm[i]) == 0:
                zero = _torch.tensor(0.0, dtype=xyz_qm.dtype, device=device)
                results_E_emle_static[i] = zero
                results_E_emle_induced[i] = zero
            else:
                external_params = {
                    "s": s,
                    "q_core": q_core,
                    "q_val": q_val,
                    "a_Thole": a_Thole,
                    "k_Z": k_Z,
                }
                if mu is not None:
                    external_params["mu"] = mu
                if theta is not None:
                    external_params["theta"] = theta
                if k_alpha is not None:
                    external_params["k_alpha"] = k_alpha
                # Get the EMLE energy components. Pass only batch element i so
                # that external_params (batch=1) and the coordinate tensors are
                # consistent inside EMLE's forward.
                E_emle = self._emle(
                    atomic_numbers[i : i + 1],
                    charges_mm[i : i + 1],
                    xyz_qm[i : i + 1],
                    xyz_mm[i : i + 1],
                    cell_i,
                    charge_i,
                    external_params,
                    mm_charges_qm=(
                        None if mm_charges_qm is None else mm_charges_qm[i : i + 1]
                    ),
                )
                results_E_emle_static[i] = E_emle[0][0]
                results_E_emle_induced[i] = E_emle[1][0]

        # Return the MACE and EMLE energy components.
        return _torch.stack(
            [results_E_vac, results_E_emle_static, results_E_emle_induced]
        )

    def reset_emle(self) -> None:
        """
        Clear the per-frame EMLE output buffers.

        Called at the start of each forward() so emle_values exposes only the
        quantities produced by the current call (one tensor per batch element,
        per key). The calculator reads these values to write QM xyz trajectory
        frames; see emle/calculator.py.
        """
        self.emle_values["s"] = []
        self.emle_values["q_core"] = []
        self.emle_values["q_val"] = []
        self.emle_values["q"] = []
        self.emle_values["mu"] = []
        self.emle_values["theta"] = []
        self.emle_values["k_alpha"] = []
