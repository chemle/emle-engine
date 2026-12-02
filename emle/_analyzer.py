# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""
Analyser for EMLE simulation output.
"""

__all__ = ["EMLEAnalyzer"]


import ase.io as _ase_io
import numpy as _np
import torch as _torch

from ._units import _HARTREE_TO_KCAL_MOL, _ANGSTROM_TO_BOHR
from ._utils import pad_to_max as _pad_to_max
from .models import MACEEMLEJoint as _MACEEMLEJoint
from .models._utils import _sanitize_max_static_L


class EMLEAnalyzer:
    """
    Class for analyzing the output of an EMLE simulation.
    """

    def __init__(
        self,
        qm_xyz_filename,
        pc_xyz_filename,
        emle_base,
        backend=None,
        parser=None,
        q_total=None,
        max_static_L=0,
        start=None,
        end=None,
        use_dipoles=None,
    ):
        """
        Constructor.

        Parameters
        ----------

        qm_xyz_filename: str
            The path to the xyz trajectory file for the QM region.

        pc_xyz_filename: str
            The path to the xyz trajectory file for the point charges.

        emle_base: :class:`EMLEBase <emle.models.EMLEBase>`
            An EMLEBase model instance.

        backend: :class:`torch.nn.Module`, :class:`Backend <emle._backends._backend.Backend>`
            The backend for in vacuo calculations.

        parser: :class:`ORCAParser <emle._orca_parser.ORCAParser>`
            An ORCA parser instance.

        q_total: int, float
            The total charge of the QM region.

        max_static_L: int
            Highest static multipole order to report: 0 = charges only,
            1 = also the dipole-inclusive static energy (E_static_mu) and
            predicted dipoles, 2 = also the quadrupole-inclusive static
            energy (E_static_theta) and predicted quadrupoles. Orders above
            0 are only meaningful with the MACEEMLEJoint backend.

        start: int
            Structure index to start parsing

        end: int
            Structure index to end parsing

        use_dipoles: bool
            Deprecated, use max_static_L=1 instead. When True, max_static_L is
            raised to at least 1.
        """

        max_static_L = _sanitize_max_static_L(max_static_L, use_dipoles)

        if start is not None and end is not None:
            mask = slice(start, end)
        elif start is None and end is None:
            mask = slice(None)
        else:
            raise ValueError("Both start and end must be provided")

        if not isinstance(qm_xyz_filename, str):
            raise ValueError("Invalid qm_xyz_filename type. Must be a string.")

        if not isinstance(pc_xyz_filename, str):
            raise ValueError("Invalid pc_xyz_filename type. Must be a string.")

        if q_total is not None and not isinstance(q_total, (int, float)):
            raise ValueError("Invalid q_total type. Must be a number.")

        if q_total is None and parser is None:
            raise ValueError("Either parser or q_total must be provided")

        from .models._emle_base import EMLEBase

        if not isinstance(emle_base, EMLEBase):
            raise ValueError("Invalid emle_base type. Must be an EMLEBase object.")

        dtype = emle_base._dtype
        device = emle_base._device

        # All the structures are parsed (not only start:end) to ensure the
        # same padding for all the slices (then can be trivially concatenated)
        try:
            atomic_numbers, qm_xyz = self._parse_qm_xyz(qm_xyz_filename)
        except Exception as e:
            raise RuntimeError(f"Unable to parse QM xyz file: {e}")

        try:
            pc_charges, pc_xyz = self._parse_pc_xyz(pc_xyz_filename)
        except Exception as e:
            raise RuntimeError(f"Unable to parse PC xyz file: {e}")

        if parser:
            self.q_total = _torch.sum(
                _torch.tensor(
                    parser.mbis["q_core"] + parser.mbis["q_val"],
                    device=device,
                    dtype=dtype,
                ),
                dim=1,
            )
        else:
            self.q_total = (
                _torch.ones(len(qm_xyz), device=device, dtype=dtype) * q_total
            )

        atomic_numbers = atomic_numbers[mask]
        qm_xyz = qm_xyz[mask]
        pc_charges = pc_charges[mask]
        pc_xyz = pc_xyz[mask]

        # Store the in vacuo energies if a backend is provided.
        if backend:
            if isinstance(backend, _torch.nn.Module):
                backend = backend.to(device).to(dtype)
                atomic_numbers = _torch.tensor(atomic_numbers, device=device)
                qm_xyz = _torch.tensor(
                    qm_xyz, dtype=dtype, device=device, requires_grad=True
                )
                charges_mm = _torch.empty((len(qm_xyz), 0), dtype=dtype, device=device)
                mm_xyz = _torch.empty((len(qm_xyz), 0, 3), dtype=dtype, device=device)
                self.e_backend = (
                    backend(
                        atomic_numbers, charges_mm, qm_xyz, mm_xyz, qm_charge=q_total
                    ).T
                    * _HARTREE_TO_KCAL_MOL
                )
                self.grad_backend = _torch.autograd.grad(
                    self.e_backend.T[0].sum(), qm_xyz
                )[0]
            else:
                # Non-torch backend (no autograd): gradient = -forces.
                e, f = backend(atomic_numbers, qm_xyz)
                self.e_backend = _torch.from_numpy(e * _HARTREE_TO_KCAL_MOL)[:, None]
                self.grad_backend = _torch.from_numpy(
                    -f * _ANGSTROM_TO_BOHR * _HARTREE_TO_KCAL_MOL
                )

        self.atomic_numbers = _torch.tensor(
            atomic_numbers, dtype=_torch.int, device=device
        )
        self.qm_xyz = _torch.tensor(qm_xyz, dtype=dtype, device=device)
        self.pc_charges = _torch.tensor(pc_charges, dtype=dtype, device=device)
        self.pc_xyz = _torch.tensor(pc_xyz, dtype=dtype, device=device)

        qm_xyz_bohr = self.qm_xyz * _ANGSTROM_TO_BOHR
        pc_xyz_bohr = self.pc_xyz * _ANGSTROM_TO_BOHR

        if isinstance(backend, _MACEEMLEJoint):
            self.s = _torch.stack(backend.emle_values["s"])
            self.q_core = _torch.stack(backend.emle_values["q_core"])
            self.q_val = _torch.stack(backend.emle_values["q_val"])
            if max_static_L >= 1:
                self.mu = _torch.stack(backend.emle_values["mu"])
            if max_static_L >= 2:
                self.theta = _torch.stack(backend.emle_values["theta"])

            a_Thole = backend._mace.a_Thole
            species_id = emle_base._species_map[self.atomic_numbers]
            k = backend._mace.elements_alpha_v_ratios[species_id]
            # Flexible-alpha models scale k_Z by a per-atom k_alpha in the
            # production induced path (models/_emle.py). Reproduce that here,
            # otherwise atomic_alpha/alpha are reference values that ignore the
            # flexible head (and any cap applied to it).
            _ka_list = backend.emle_values.get("k_alpha", [])
            if len(_ka_list) > 0 and _ka_list[0].numel() > 0:
                k = k * _torch.stack(_ka_list)
            r_data = emle_base._get_r_data(qm_xyz_bohr, atomic_numbers > 0)
            self.A_thole = emle_base._get_A_thole(
                r_data, self.s, self.q_val, k, a_Thole
            )
        else:
            self.s, self.q_core, self.q_val, self.A_thole = emle_base(
                self.atomic_numbers,
                self.qm_xyz,
                self.q_total,
            )
        self.atomic_alpha = 1.0 / _torch.diagonal(self.A_thole, dim1=1, dim2=2)[:, ::3]
        self.alpha = self._get_mol_alpha(self.A_thole, self.atomic_numbers)

        self.mu_vac = _torch.sum(
            (self.q_core + self.q_val)[:, :, None] * qm_xyz_bohr, dim=1
        )
        if max_static_L >= 1:
            self.mu_vac = self.mu_vac + _torch.sum(self.mu, dim=1)

        mask = (self.atomic_numbers > 0).unsqueeze(-1)
        mesh_data = emle_base._get_mesh_data(
            qm_xyz_bohr, pc_xyz_bohr, self.s, mask, with_T2=max_static_L >= 2
        )
        self.e_static = (
            emle_base.get_static_energy(
                self.q_core, self.q_val, self.pc_charges, mesh_data
            )
            * _HARTREE_TO_KCAL_MOL
        )
        if max_static_L >= 1:
            self.e_static_mu = (
                emle_base.get_static_energy(
                    self.q_core, self.q_val, self.pc_charges, mesh_data, self.mu
                )
                * _HARTREE_TO_KCAL_MOL
            )
        if max_static_L >= 2:
            self.e_static_theta = (
                emle_base.get_static_energy(
                    self.q_core,
                    self.q_val,
                    self.pc_charges,
                    mesh_data,
                    self.mu,
                    self.theta,
                )
                * _HARTREE_TO_KCAL_MOL
            )
        self.e_induced = (
            emle_base.get_induced_energy(
                self.A_thole, self.pc_charges, self.s, mesh_data, mask
            )
            * _HARTREE_TO_KCAL_MOL
        )
        mu_ind = EMLEBase._get_mu_ind(
            self.A_thole, mesh_data, self.pc_charges, self.s, mask
        )
        self.mu_induced = _torch.sum(mu_ind, dim=1)

        if parser:
            mbis_q_core = _torch.tensor(
                parser.mbis["q_core"], dtype=dtype, device=device
            )
            mbis_q_val = _torch.tensor(
                parser.mbis["q_val"], dtype=dtype, device=device
            )
            self.e_static_mbis = (
                emle_base.get_static_energy(
                    mbis_q_core, mbis_q_val, self.pc_charges, mesh_data
                )
                * _HARTREE_TO_KCAL_MOL
            )
            # Reference (MBIS) static energy with dipoles/quadrupoles, mirroring
            # the predicted e_static_mu / e_static_theta.
            if max_static_L >= 1 and "mu" in parser.mbis:
                mbis_mu = _torch.tensor(
                    parser.mbis["mu"], dtype=dtype, device=device
                )
                self.e_static_mbis_mu = (
                    emle_base.get_static_energy(
                        mbis_q_core, mbis_q_val, self.pc_charges, mesh_data, mbis_mu
                    )
                    * _HARTREE_TO_KCAL_MOL
                )
                if max_static_L >= 2 and "theta" in parser.mbis:
                    mbis_theta = self._theta6_to_3x3(
                        _torch.tensor(parser.mbis["theta"], dtype=dtype, device=device)
                    )
                    self.e_static_mbis_theta = (
                        emle_base.get_static_energy(
                            mbis_q_core,
                            mbis_q_val,
                            self.pc_charges,
                            mesh_data,
                            mbis_mu,
                            mbis_theta,
                        )
                        * _HARTREE_TO_KCAL_MOL
                    )

        for attr in (
            "atomic_numbers",
            "qm_xyz",
            "s",
            "q_core",
            "q_val",
            "q",
            "mu",
            "theta",
            "q_total",
            "atomic_alpha",
            "alpha",
            "mu_vac",
            "mu_induced",
            "e_backend",
            "e_static",
            "e_static_mu",
            "e_static_theta",
            "e_induced",
            "e_static_mbis",
            "e_static_mbis_mu",
            "e_static_mbis_theta",
            "grad_backend",
        ):
            if attr in self.__dict__:
                setattr(self, attr, getattr(self, attr).detach().cpu().numpy())

    @staticmethod
    def _theta6_to_3x3(theta6):
        """
        Expand the 6 upper-triangle quadrupole components [xx, xy, xz, yy, yz, zz]
        (HORTON/MBIS Cartesian order) into a symmetric (..., 3, 3) tensor.

        Parameters
        ----------

        theta6: torch.Tensor (..., 6)
            Quadrupole components in [xx, xy, xz, yy, yz, zz] order.

        Returns
        -------

        result: torch.Tensor (..., 3, 3)
            Symmetric quadrupole tensors.
        """
        tri = _torch.triu_indices(3, 3, offset=0)
        out = _torch.zeros(
            theta6.shape[:-1] + (3, 3), dtype=theta6.dtype, device=theta6.device
        )
        out[..., tri[0], tri[1]] = theta6
        out[..., tri[1], tri[0]] = theta6
        return out

    @staticmethod
    def _parse_qm_xyz(filename):
        """
        Parse the QM xyz file.

        Parameters
        ----------

        filename: str
            The path to the QM xyz file.

        Returns
        -------

        atomic_numbers: np.ndarray (N_BATCH, N_QM_ATOMS)
            The atomic numbers of the atoms.

        xyz: np.ndarray (N_BATCH, N_QM_ATOMS, 3)
            The positions of the atoms.
        """

        atoms = _ase_io.read(filename, index=":")
        atomic_numbers = _pad_to_max([_.get_atomic_numbers() for _ in atoms], 0)
        xyz = _np.array([_.get_positions() for _ in atoms])
        return atomic_numbers, xyz

    @staticmethod
    def _parse_pc_xyz(filename):
        """
        Parse the PC xyz file.

        Parameters
        ----------

        filename: str
            The path to the PC xyz file.

        Returns
        -------

        charges: np.ndarray (N_BATCH, MAX_N_PC)
            The charges of the point charges.

        xyz: np.ndarray (N_BATCH, MAX_N_PC, 3)
            The positions of the point charges.
        """
        frames = []
        with open(filename, "r") as file:
            # Frames written by EMLECalculator end with a blank line.
            for line in iter(file.readline, ""):
                if line.strip():
                    frames.append(_np.loadtxt(file, max_rows=int(line), ndmin=2))
        padded_frames = _pad_to_max(frames)
        return padded_frames[:, :, 0], padded_frames[:, :, 1:]

    @staticmethod
    def _get_mol_alpha(A_thole, atomic_numbers):
        """
        Calculate the molecular polarizability tensor.

        Parameters
        ----------

        A_thole: torch.Tensor (N_BATCH, N_ATOMS * 3, N_ATOMS * 3)
            The Thole tensor.

        atomic_numbers: torch.Tensor (N_BATCH, N_ATOMS)
            The atomic numbers of the atoms.

        Returns
        -------

        alpha: torch.Tensor (N_BATCH, 3, 3)
            The molecular polarizability tensor.
        """
        mask = atomic_numbers > 0
        mask_mat = mask[:, :, None] * mask[:, None, :]
        mask_mat = mask_mat.repeat_interleave(3, dim=1)
        mask_mat = mask_mat.repeat_interleave(3, dim=2)

        n_mols = A_thole.shape[0]
        n_atoms = A_thole.shape[1] // 3
        Ainv = _torch.linalg.inv(A_thole) * mask_mat
        return _torch.sum(Ainv.reshape(n_mols, n_atoms, 3, n_atoms, 3), dim=(1, 3))
