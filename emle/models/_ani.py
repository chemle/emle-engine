# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""ANI2xEMLE model implementation."""

__author__ = "Lester Hedges"
__email__ = "lester.hedges@gmail.com"

__all__ = ["ANI2xEMLE"]

import torch as _torch
import torchani as _torchani

from torch import Tensor
from typing import Final, Optional, Tuple, Union

from ._emle import EMLE as _EMLE
from ._utils import _apply_cutoff, _check_elements
from . import _patches
from ._emle_aev_computer import _cuaev_available


# Module-level hook so TorchScript can access its source during compilation.
# TorchANI >= 2.7.9: AEVComputer.forward(elem_idxs, coords, cell, pbc) -> Tensor.
def _aev_hook(
    module,
    input: Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor]],
    output: Tensor,
):
    module._aev = output


class _StackedLayer(_torch.nn.Module):
    """
    A linear layer of every species network of every ensemble member, with
    the weights zero-padded to a common size and stacked.
    """

    def __init__(self, layers):
        """
        Constructor.

        Parameters
        ----------

        layers: List[List[torch.nn.Linear]]
            The layers, indexed by ensemble member then species.
        """
        super().__init__()

        in_dim = max(layer.in_features for member in layers for layer in member)
        out_dim = max(layer.out_features for member in layers for layer in member)
        first = layers[0][0].weight
        weight = _torch.zeros(
            len(layers),
            len(layers[0]),
            in_dim,
            out_dim,
            dtype=first.dtype,
            device=first.device,
        )
        bias = _torch.zeros(
            len(layers),
            len(layers[0]),
            1,
            out_dim,
            dtype=first.dtype,
            device=first.device,
        )
        with _torch.no_grad():
            for i, member in enumerate(layers):
                for j, layer in enumerate(member):
                    weight[i, j, : layer.in_features, : layer.out_features] = (
                        layer.weight.T
                    )
                    if layer.bias is not None:
                        bias[i, j, 0, : layer.out_features] = layer.bias
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.register_buffer("_weight", weight.new_empty(0), persistent=False)
        self.register_buffer("_bias", bias.new_empty(0), persistent=False)
        self._restricted = False

    def restrict(self, idx: Optional[Tensor]):
        """
        Restrict the layer to the given species indices, or None for all.
        """
        if idx is None:
            self._weight = self.weight.new_empty(0)
            self._bias = self.bias.new_empty(0)
            self._restricted = False
        else:
            idx = idx.to(self.weight.device)
            self._weight = self.weight.index_select(1, idx).contiguous()
            self._bias = self.bias.index_select(1, idx).contiguous()
            self._restricted = True

    def forward(self, x: Tensor) -> Tensor:
        if self._restricted:
            return _torch.matmul(x, self._weight) + self._bias
        return _torch.matmul(x, self.weight) + self.bias


class _StackedANINetworks(_torch.nn.Module):
    """
    Evaluate TorchANI's atomic networks without data-dependent shapes, so that
    they can be captured in a CUDA graph. Every species network is evaluated
    for every atom, and each atom's energy is then selected by its species.
    """

    def __init__(self, networks):
        """
        Constructor.

        Parameters
        ----------

        networks: torchani.nn.Ensemble or torchani.nn.ANINetworks
            The atomic networks of an ANI model.
        """
        super().__init__()

        if hasattr(networks, "members"):
            members = [networks.members[i] for i in networks.active_members_idxs]
        else:
            members = [networks]

        nets = [list(member.atomics.values()) for member in members]
        for member in nets:
            for net in member:
                if type(net.activation).__name__ != "TightCELU":
                    raise ValueError(
                        "Only ANI networks with CELU activations are supported"
                    )
                if len(net.layers) != len(nets[0][0].layers):
                    raise ValueError(
                        "All ANI networks must have the same number of layers"
                    )

        self._num_species = len(nets[0])
        self._layers = _torch.nn.ModuleList(
            [
                _StackedLayer([[net.layers[i] for net in member] for member in nets])
                for i in range(len(nets[0][0].layers))
            ]
            + [_StackedLayer([[net.final_layer for net in member] for member in nets])]
        )

        # Maps species indices to the stacked species, with -1 (padding) last.
        self.register_buffer(
            "_species_map",
            self._create_species_map(None),
            persistent=False,
        )

    def _create_species_map(self, idx: Optional[Tensor]) -> Tensor:
        device = self._layers[0].weight.device
        n = self._num_species
        if idx is None:
            return _torch.cat(
                (_torch.arange(n, device=device), _torch.tensor([-1], device=device))
            )
        species_map = _torch.full((n + 1,), -1, dtype=_torch.long, device=device)
        species_map[idx.to(device)] = _torch.arange(len(idx), device=device)
        return species_map

    def set_species(self, idx: Optional[Tensor]):
        """
        Only evaluate the networks of the given species indices, or all if None.
        """
        for layer in self._layers:
            layer.restrict(idx)
        self._species_map = self._create_species_map(idx)

    def forward(self, elem_idxs: Tensor, aev: Tensor) -> Tensor:
        """
        Compute the ensemble averaged energy.

        Parameters
        ----------

        elem_idxs: torch.Tensor (N_BATCH, MAX_N_ATOMS)
            The element indices (-1 for padding).

        aev: torch.Tensor (N_BATCH, MAX_N_ATOMS, N_AEV_COMPONENTS)
            The atomic environment vectors.

        Returns
        -------

        energies: torch.Tensor (N_BATCH,)
            The energies in Hartree.
        """
        n_batch, n_atoms = elem_idxs.shape
        x = aev.reshape(1, 1, n_batch * n_atoms, aev.shape[-1])
        n_layers = len(self._layers)
        for i, layer in enumerate(self._layers):
            x = layer(x)
            if i < n_layers - 1:
                x = _torch.nn.functional.celu(x, alpha=0.1)

        species = self._species_map[elem_idxs.reshape(-1)]
        onehot = (
            species.reshape(-1, 1) == _torch.arange(x.shape[1], device=elem_idxs.device)
        ).to(x.dtype)
        atomic = _torch.einsum("msn,ns->mn", x.squeeze(-1), onehot)

        # Atoms of species that aren't evaluated give NaN, rather than no energy.
        missing = (species < 0) & (elem_idxs.reshape(-1) >= 0)
        atomic = atomic.masked_fill(missing.unsqueeze(0), float("nan"))

        return atomic.reshape(-1, n_batch, n_atoms).sum(dim=2).mean(dim=0)


class ANI2xEMLE(_torch.nn.Module):
    """
    Combined ANI2x and EMLE model. Predicts the in vacuo ANI2x energy along with
    static and induced EMLE energy components.
    """

    # TorchScript constants, so that the cuAEV strategy selection and the
    # capturable in vacuo path in forward are only compiled when used.
    __constants__ = ["_cuaev", "_capturable"]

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
        model_index=None,
        ani2x_model=None,
        cutoff=None,
        switch_width=0.2,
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
                    for each reference environment

        mm_charges: List[float], Tuple[Float], numpy.ndarray, torch.Tensor
            List of MM charges for atoms in the QM region in units of mod
            electron charge. This is required if the 'mm' method is specified.

        qm_charge: int
            The charge on the QM region. This can also be passed when calling
            the forward method. The non-default value will take precendence.

        model_index: int
            The index of the ANI2x model to use. If None, then the full 8 model
            ensemble will be used.

        ani2x_model: torchani.models.ANI2x
            An existing ANI2x model to use. If None, a new ANI2x model will be
            created. Please ensure that the model was created using
            periodic_table_index=True.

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

        dense_aev: bool
            Whether to compute the AEVs with a dense implementation (all atom
            pairs and triples) instead of TorchANI, and evaluate the ANI2x
            networks with fixed shapes. This gives the same results and
            allows the model to be captured in a CUDA graph. See
            :class:`emle.models.EMLE` for the limitations of the dense AEVs.

        use_fused_ops: bool
            Whether to use the fused C++/CUDA operators (see emle._ops) for the
            QM/MM electrostatics and, on CUDA devices, the AEVs, and evaluate
            the ANI2x networks with fixed shapes. This gives the same results
            and allows the model to be captured in a CUDA graph. See
            :class:`emle.models.EMLE` for the requirements.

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

        if not isinstance(dense_aev, bool):
            raise TypeError("'dense_aev' must be of type 'bool'")
        self._dense_aev = dense_aev

        if not isinstance(use_fused_ops, bool):
            raise TypeError("'use_fused_ops' must be of type 'bool'")
        self._use_fused_ops = use_fused_ops

        self._capturable = dense_aev or use_fused_ops
        self._species = None

        if model_index is not None:
            if not isinstance(model_index, int):
                raise TypeError("'model_index' must be of type 'int'")
            if model_index < 0 or model_index > 7:
                raise ValueError("'model_index' must be in the range [0, 7]")
        self._model_index = model_index

        if device is not None:
            if not isinstance(device, _torch.device):
                raise TypeError("'device' must be of type 'torch.device'")
        else:
            device = _torch.get_default_device()
        self._device = device

        if dtype is not None:
            if not isinstance(dtype, _torch.dtype):
                raise TypeError("'dtype' must be of type 'torch.dtype'")
        else:
            dtype = _torch.get_default_dtype()

        # Create an instance of the EMLE model.
        self._emle = _EMLE(
            model=emle_model,
            method=emle_method,
            alpha_mode=alpha_mode,
            mm_charges=mm_charges,
            qm_charge=qm_charge,
            cutoff=cutoff,
            switch_width=switch_width,
            device=device,
            dtype=dtype,
            create_aev_calculator=False,
            use_fused_ops=use_fused_ops,
            electrostatics=electrostatics,
            pme_cutoff=pme_cutoff,
            pme_spacing=pme_spacing,
            pme_order=pme_order,
            pme_tolerance=pme_tolerance,
            qm_images=qm_images,
        )

        if ani2x_model is not None:
            if not isinstance(ani2x_model, _torch.nn.Module):
                raise TypeError("'ani2x_model' must be a torch.nn.Module")

            if (
                hasattr(ani2x_model, "periodic_table_index")
                and not ani2x_model.periodic_table_index
            ):
                raise ValueError(
                    "The ANI2x model must be created with 'periodic_table_index=True'"
                )

            raw_ani2x = ani2x_model.to(device)
            if dtype == _torch.float64:
                raw_ani2x = raw_ani2x.double()
        else:
            # Create the ANI2x model.
            raw_ani2x = _torchani.models.ANI2x(
                periodic_table_index=True, model_index=model_index
            ).to(device)
            if dtype == _torch.float64:
                raw_ani2x = raw_ani2x.double()

        # Wrap in PatchedANI2x so that aev_computer is a direct attribute
        # (not a property) — this gives TorchScript a single unambiguous path
        # and allows forward hooks to be shared correctly.
        self._ani2x = _patches.PatchedANI2x(raw_ani2x)

        # Whether to use cuAEV for CUDA inputs, only for ANI2x models created
        # here.
        self._cuaev = ani2x_model is None and _cuaev_available(
            self._ani2x.aev_computer
        )

        # Register a forward hook on aev_computer to capture AEVs.
        self._ani2x.aev_computer._aev = _torch.empty(0, device=self._device)
        self._aev_hook = self._ani2x.aev_computer.register_forward_hook(_aev_hook)

        if self._capturable:
            self._create_capturable()

    def _create_capturable(self):
        """
        Create the AEV computer and atomic networks for the capturable in
        vacuo path, using the terms and weights of the ANI2x model.
        """
        from ._emle_aev_computer import EMLEAEVComputer

        aev_computer = self._ani2x.aev_computer
        radial = aev_computer.radial
        angular = aev_computer.angular
        hypers = {
            "EtaR": radial.eta,
            "ShfR": radial.shifts.flatten(),
            "Rcr": radial.cutoff,
            "EtaA": angular.eta,
            "Zeta": angular.zeta,
            "ShfA": angular.shifts.flatten(),
            "ShfZ": angular.sections.flatten(),
            "Rca": angular.cutoff,
        }
        self._aev_computer = EMLEAEVComputer(
            num_species=aev_computer.num_species,
            hypers=hypers,
            device=self._device,
            dtype=radial.shifts.dtype,
            dense=self._dense_aev,
            fused=self._use_fused_ops,
        )
        self._networks = _StackedANINetworks(self._ani2x._neural_networks)
        self.register_buffer(
            "_elem_idx_map",
            self._ani2x._species_converter.conv_tensor.to(
                device=self._device, dtype=_torch.long
            ),
            persistent=False,
        )
        self.set_species(self._species)

    @property
    def species(self):
        """
        The atomic numbers of the elements that the in vacuo networks are
        restricted to, or None if all elements are evaluated.
        """
        return None if self._species is None else list(self._species)

    def set_species(self, atomic_numbers=None):
        """
        Restrict the in vacuo networks to the given elements, which speeds up
        the capturable path (dense_aev or use_fused_ops) by only evaluating the
        networks of elements that are present. Atoms of other elements then
        give a NaN energy. Call this before capturing the model in a CUDA graph,
        since it replaces the network weights.

        Parameters
        ----------

        atomic_numbers: List[int], torch.Tensor, or None
            The atomic numbers of the elements to evaluate, or None for all.
        """
        if atomic_numbers is None:
            self._species = None
        else:
            numbers = sorted(
                set(int(z) for z in _torch.as_tensor(atomic_numbers).flatten().tolist())
            )
            conv = self._ani2x._species_converter.conv_tensor.cpu()
            if any(z < 0 or z >= len(conv) or conv[z] < 0 for z in numbers):
                raise ValueError(f"Unsupported element in {numbers}")
            self._species = numbers

        if self._capturable and hasattr(self, "_networks"):
            idx = None
            if self._species is not None:
                conv = self._ani2x._species_converter.conv_tensor.cpu()
                idx = conv[self._species].to(_torch.long)
            self._networks.set_species(idx)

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
        self._ani2x = self._ani2x.to(*args, **kwargs)
        if self._capturable:
            self._aev_computer = self._aev_computer.to(*args, **kwargs)
            self._networks = self._networks.to(*args, **kwargs)
            self._elem_idx_map = self._elem_idx_map.to(
                self._networks._layers[0].weight.device
            )

        # Check for a device type in args and update the device attribute.
        for arg in args:
            if isinstance(arg, _torch.device):
                self._device = arg
                break

        return self

    def cpu(self, **kwargs):
        """
        Move all model parameters and buffers to CPU memory.
        """
        self._emle = self._emle.cpu(**kwargs)
        self._ani2x = self._ani2x.cpu(**kwargs)
        if self._capturable:
            self._aev_computer = self._aev_computer.cpu(**kwargs)
            self._networks = self._networks.cpu(**kwargs)
            self._elem_idx_map = self._elem_idx_map.cpu()
        self._device = _torch.device("cpu")
        return self

    def cuda(self, **kwargs):
        """
        Move all model parameters and buffers to CUDA memory.
        """
        self._emle = self._emle.cuda(**kwargs)
        self._ani2x = self._ani2x.cuda(**kwargs)
        if self._capturable:
            self._aev_computer = self._aev_computer.cuda(**kwargs)
            self._networks = self._networks.cuda(**kwargs)
            self._elem_idx_map = self._elem_idx_map.cuda(**kwargs)
        self._device = _torch.device("cuda")
        return self

    def double(self):
        """
        Casts all model parameters and buffers to float64 precision.
        """
        self._emle = self._emle.double()
        self._ani2x = self._ani2x.double()
        if self._capturable:
            self._create_capturable()
        return self

    def float(self):
        """
        Casts all model parameters and buffers to float32 precision.
        """
        self._emle = self._emle.float()
        # Using .float() or .to(torch.float32) is broken for ANI2x models.
        raw_ani2x = _torchani.models.ANI2x(
            periodic_table_index=True,
            model_index=self._model_index,
        ).to(self._device)

        self._ani2x = _patches.PatchedANI2x(raw_ani2x)
        self._cuaev = _cuaev_available(self._ani2x.aev_computer)
        self._ani2x.aev_computer._aev = _torch.empty(0, device=self._device)
        self._aev_hook = self._ani2x.aev_computer.register_forward_hook(_aev_hook)

        if self._capturable:
            self._create_capturable()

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
        Compute the the ANI2x and static and induced EMLE energy components.

        Parameters
        ----------

        atomic_numbers: torch.Tensor (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
            Atomic numbers of QM atoms. A non-existent atom is represented by -1.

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
            The ANI2x and static and induced EMLE energy components in Hartree.
        """
        # Batch the inputs if necessary.
        if atomic_numbers.ndim == 1:
            atomic_numbers = atomic_numbers.unsqueeze(0)
            xyz_qm = xyz_qm.unsqueeze(0)
            xyz_mm = xyz_mm.unsqueeze(0)
            charges_mm = charges_mm.unsqueeze(0)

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

        # Get the in vacuo energy and the AEVs.
        if self._capturable:
            elem_idxs = self._elem_idx_map[atomic_numbers]
            _check_elements(elem_idxs, atomic_numbers, True)
            aev = self._aev_computer._compute_aev(elem_idxs, xyz_qm)
            E_vac = self._networks(elem_idxs, aev) + self._ani2x._energy_shifter(
                elem_idxs, False
            )
        else:
            if self._cuaev:
                self._ani2x.aev_computer._strategy = (
                    "cuaev" if xyz_qm.is_cuda else "pyaev"
                )
            E_vac = self._ani2x((atomic_numbers, xyz_qm)).energies
            aev = self._ani2x.aev_computer._aev

        # If there are no point charges, return the in vacuo energy and zeros
        # for the static and induced terms.
        if xyz_mm.shape[1] == 0:
            zero = _torch.zeros(
                atomic_numbers.shape[0], dtype=xyz_qm.dtype, device=xyz_qm.device
            )
            return _torch.stack((E_vac, zero, zero))

        # Pass the AEVs to the EMLE AEVComputer instance.
        self._emle._emle_base._emle_aev_computer._aev = aev

        # Get the EMLE energy components.
        E_emle = self._emle(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cell,
            qm_charge,
            mm_charges_qm=mm_charges_qm,
        )

        # Return the ANI2x and EMLE energy components.
        return _torch.stack((E_vac, E_emle[0], E_emle[1]))
