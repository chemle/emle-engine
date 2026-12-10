# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

r"""Periodic QM/MM electrostatics by particle mesh Ewald.

What is computed
----------------
EMLE's electrostatic energy is linear in a few fields at the QM atoms. For
the MM charges :math:`q_m`, summed over all their periodic images, with
:math:`\mathbf r = R_m - R_i`:

.. math::

    \phi_i = \sum_m \frac{q_m}{r},\quad
    \phi^\mathrm{val}_i = \sum_m q_m\, T_0^\mathrm{Slater}(r, s_i),\quad
    \nabla\phi_i,\quad \nabla\nabla\phi_i,\quad
    E^\mathrm{damp}_i = -\sum_m q_m f_1(r, 2 s_i) \frac{\mathbf r}{r^3}

The QM atoms carry core charges (points), valence charges (Slater densities
of width :math:`s_i`), optional static dipoles :math:`\mu_i` and traceless
quadrupoles :math:`\Theta_i`, and dipoles induced by :math:`E^\mathrm{damp}`:

.. math::

    E_\mathrm{static} = \sum_i \Big[ q^\mathrm{core}_i \phi_i
        + q^\mathrm{val}_i \phi^\mathrm{val}_i + \mu_i\cdot\nabla\phi_i
        + \tfrac12 \Theta_i : \nabla\nabla\phi_i \Big],
    \qquad
    E_\mathrm{ind} = \tfrac12 \sum_i \mu^\mathrm{ind}_i\cdot\nabla\phi_i

Optionally, the QM multipoles also interact with all periodic images of the
QM region (but not with the rest of the central copy, which is the vacuum
model's). Their fields :math:`\phi^\mathrm{img}` at the QM atoms add

.. math::

    E_\mathrm{img} = \tfrac12 \sum_i \Big[ q_i \phi^\mathrm{img}_i
        + \mu_i\cdot\nabla\phi^\mathrm{img}_i
        + \tfrac12 \Theta_i : \nabla\nabla\phi^\mathrm{img}_i \Big]

and :math:`-\nabla\phi^\mathrm{img}` to the field on the induced dipoles.

Ewald splitting
---------------
:math:`1/r = \operatorname{erfc}(\beta r)/r + \operatorname{erf}(\beta r)/r`.
For a radial kernel :math:`g(r)`, let :math:`B_0 = g` and
:math:`B_{n+1} = -B_n'/r`. The fields of a source with charge q, dipole
:math:`\mu` and traceless quadrupole :math:`\Theta`, at :math:`\mathbf x`
from it, are then

.. math::

    \phi = q B_0 + B_1\,\mu\cdot\mathbf x
           + \tfrac12 B_2\,\mathbf x\cdot\Theta\cdot\mathbf x,
    \qquad \nabla B_n = -B_{n+1}\mathbf x

*Near part* (:math:`\operatorname{erfc}`): MM charges within the cutoff
:math:`r_c` (minimum image), with the recursion

.. math::

    B_n = \Big[(2n-1) B_{n-1}
          + \frac{(2\beta^2)^n}{\beta\sqrt\pi} e^{-\beta^2 r^2}\Big] / r^2

The Slater densities and the field damping differ from points only at short
range, so they are near-part corrections too:
:math:`T_0^\mathrm{Slater} - 1/r` and :math:`(f_1 - 1)\,\mathbf r / r^3`.

*Far part* (:math:`\operatorname{erf}`), smooth PME (Essmann et al., J.
Chem. Phys. 103, 8577 (1995)): sources are spread on a grid with cardinal
B-splines :math:`M_p` of order p (dipoles and quadrupoles with their first
and second derivatives), convolved with

.. math::

    \frac{4\pi}{V k^2} \frac{e^{-k^2/4\beta^2}}{|b(k)|^2}

by FFT, and interpolated at the QM atoms with the same B-splines. The k = 0
term is dropped (tin-foil boundary conditions, neutralising background),
which adds :math:`-\pi Q_\mathrm{QM} Q_\mathrm{MM} / V\beta^2` (and
:math:`-\pi Q_\mathrm{QM}^2 / 2 V\beta^2` with the QM images).

The QM images are the far part of the QM sources minus that of the central
copy (every pair, including each source with itself). With :math:`r_c`
plus the diameter of the QM region shorter than the smallest perpendicular
width of the cell, no image is within the cutoff, so the images have no
near part. This follows from the condition for the MM atoms (see
:meth:`PMEElectrostatics.forward`). The fields of all the
multipoles of the central copy come from the Cartesian interaction tensors
:math:`T^{(n)} = \nabla^n B_0` of :math:`\operatorname{erf}(\beta r)/r`
(see :func:`_interaction_tensors`), whose kernels are smooth at r = 0:

.. math::

    B_n = \frac{2^{n+1}\beta^{2n+1}}{\sqrt\pi}
          \sum_{k \ge 0} \frac{(-\beta^2 r^2)^k}{k!\,(2n + 2k + 1)}

Implementation
--------------
Plain PyTorch, so that the model can be scripted, except that the MM charges
can optionally be spread on the grid by a fused operator (emle::pme_spread,
with 'use_fused_ops'). Forces on the MM atoms (through the spreading) and on
the QM atoms come from autograd. The shapes
depend only on the grid and on the number of MM atoms in the near part (its
capacity), so the whole calculation can be captured in a CUDA graph. Both
are set on the first call. Whenever a host sync is allowed (outside graph
capture, and not for TorchScript on CUDA), they grow if the cell needs a
finer grid than 'spacing' allows, or if more MM atoms are within the cutoff
than the capacity holds, and a cell too small for the cutoff is an error.
Otherwise they are fixed, and 'overflow' records, without a host sync,
whether MM atoms within the cutoff were left out or the cell was too small.
To grow them before that happens, 'max_within' records the most MM atoms
seen within the cutoff and 'grid_too_coarse' whether the cell has needed a
finer grid, which a caller can read occasionally (see state) to reset and
capture again.

On a GPU the cost is in spreading the MM charges, p^3 grid points each,
and in the number of kernels, not in the FFT: a low order on a fine grid is
the fastest for a given accuracy, and the B-splines, the Ewald kernel and the
interaction tensors are evaluated as a few contractions with constant
tables rather than as recursions.

Units: bohr and atomic units throughout.
"""

__all__ = ["PMEElectrostatics"]

import math as _math
from typing import Dict, List, Optional, Tuple

import torch as _torch
from torch import Tensor

from ._utils import _can_sync, _cell_and_inverse, _det

# Up to this many MM atoms, the near part takes them all, so that it can never
# leave any out. Measured on an RTX 3090 (22 QM atoms, float32, pme_cutoff of
# 9 Angstrom), this costs no more than the nearest atoms only up to about
# 6,000 MM atoms, but 1.7 times as much in total at 24,000.
_ALL_MM_ATOMS = 4096


def _replace(old: Tensor, new: Tensor) -> Tensor:
    """
    Write a new value of a buffer into its memory if it has the same shape,
    dtype and device, so that CUDA graphs captured with it stay valid.

    Parameters
    ----------

    old: torch.Tensor
        The buffer.

    new: torch.Tensor
        Its new value.

    Returns
    -------

    buffer: torch.Tensor
        'old', holding the values of 'new', or 'new' itself.
    """
    if old.shape == new.shape and old.dtype == new.dtype and old.device == new.device:
        old.copy_(new)
        return old
    return new


def _fft_size(n: int) -> int:
    """
    The smallest size >= n whose only prime factors are 2, 3, 5 and 7, for
    which FFTs are fast.
    """
    smooth = False
    while not smooth:
        m = n
        for p in [2, 3, 5, 7]:
            while m % p == 0:
                m = m // p
        smooth = m == 1
        if not smooth:
            n += 1
    return n


def _bspline_coefficients(order: int) -> List[List[float]]:
    r"""
    Polynomial pieces of the cardinal B-spline :math:`M_p` of order p:
    :math:`M_p(w + k) = \sum_j C_{kj} w^j` for :math:`w \in [0, 1)` and
    k = 0, ..., p - 1, from :math:`M_1 = 1` on [0, 1) and

    .. math::
        M_n(x) = \frac{x}{n-1} M_{n-1}(x) + \frac{n-x}{n-1} M_{n-1}(x-1)
    """
    pieces = [[1.0]]
    for n in range(2, order + 1):
        new = []
        for k in range(n):
            here = pieces[k] + [0.0] if k < n - 1 else [0.0] * n
            left = pieces[k - 1] + [0.0] if k > 0 else [0.0] * n
            # (w + k) M_{n-1}(w + k) + (n - k - w) M_{n-1}(w + k - 1)
            piece = [k * here[j] + (n - k) * left[j] for j in range(n)]
            for j in range(1, n):
                piece[j] += here[j - 1] - left[j - 1]
            new.append([c / (n - 1) for c in piece])
        pieces = new
    return pieces


def _apply_cell(xyz: Tensor, matrix: Tensor) -> Tensor:
    """
    xyz @ matrix for (BATCH, N, 3) and (BATCH, 3, 3), as a broadcast sum,
    which is faster than a batched matrix product for 3 x 3.
    """
    return (xyz.unsqueeze(-1) * matrix.unsqueeze(1)).sum(-2)


def _interaction_tensors() -> Tuple[
    List[List[int]], List[List[float]], List[List[int]]
]:
    r"""
    The Cartesian interaction tensors of a radial kernel, :math:`T^{(n)} =
    \nabla^n B_0(|\mathbf x|)` for n = 0, ..., 4 (all 3^n components, in
    order: 1 + 3 + 9 + 27 + 81 = 121), as a linear map of the features
    :math:`B_k x^a y^b z^c` (k = 0, ..., 4, a + b + c <= 4). Each component
    is a sum over the ways to pair up m of its indices,

    .. math::
        T_{a_1 \ldots a_n} = \sum_\mathrm{pairings} (-1)^{n-m} B_{n-m}
            \delta_{a_i a_j} \cdots x_{a_k} \cdots

    Returns the monomial exponents (35, 3), the map (5 * 35, 121), and the
    indices of each component (an empty list, [a], [a, b], ...).
    """
    monomials = [
        [a, b, c]
        for a in range(5)
        for b in range(5)
        for c in range(5)
        if a + b + c <= 4
    ]
    components: List[List[int]] = []
    for n in range(5):
        for flat in range(3**n):
            components.append([(flat // 3 ** (n - 1 - i)) % 3 for i in range(n)])

    def pairings(indices: List[int]) -> List[Tuple[int, List[int]]]:
        """(number of pairs, unpaired indices) of each pairing with all
        paired indices equal (the others give delta = 0)."""
        if len(indices) == 0:
            return [(0, [])]
        first, rest = indices[0], indices[1:]
        result = [(m, [first] + unpaired) for m, unpaired in pairings(rest)]
        for i in range(len(rest)):
            if rest[i] == first:
                others = rest[:i] + rest[i + 1 :]
                result += [(m + 1, unpaired) for m, unpaired in pairings(others)]
        return result

    linear_map = [[0.0] * len(components) for _ in range(5 * len(monomials))]
    for column, indices in enumerate(components):
        n = len(indices)
        for m, unpaired in pairings(indices):
            exponents = [unpaired.count(c) for c in range(3)]
            row = (n - m) * len(monomials) + monomials.index(exponents)
            linear_map[row][column] += (-1.0) ** (n - m)
    return monomials, linear_map, components


def _double_factorial(n: int) -> float:
    """
    The double factorial (2n - 1)!!, which is 1 for n = 0.
    """
    result = 1.0
    for k in range(1, 2 * n, 2):
        result *= k
    return result


class PMEElectrostatics(_torch.nn.Module):
    """
    Fields of periodic MM charges (and, optionally, of the periodic images
    of the QM multipoles) at the QM atoms, by particle mesh Ewald.
    """

    __constants__ = [
        "_order",
        "_cutoff",
        "_beta",
        "_headroom",
        "_all_mm_atoms",
        "_use_fused_ops",
    ]

    def __init__(
        self,
        cutoff: float,
        order: int = 4,
        spacing: float = 0.0,
        tolerance: float = 2e-5,
        headroom: float = 2.0,
        use_fused_ops: bool = False,
    ):
        """
        Constructor.

        Parameters
        ----------

        cutoff: float
            Real-space cutoff in bohr.

        order: int
            B-spline order: at least 5 for continuous forces with
            quadrupoles, whose forces use third derivatives of the splines.

        spacing: float
            Grid spacing in bohr. If 0, it is set from 'tolerance', as in
            OpenMM.

        tolerance: float
            Ewald error tolerance, which sets the splitting parameter,
            beta = sqrt(-ln(2 tol)) / r_c, and the default grid spacing.

        headroom: float
            The near part uses a fixed number of MM atoms (its capacity),
            the nearest to the QM region, so that shapes are static: this
            factor times the number within the cutoff when it is set, or all
            of them if there are at most _ALL_MM_ATOMS.

        use_fused_ops: bool
            Whether to spread the MM charges on the grid, and gather the
            forces on them back, with the fused operator emle::pme_spread
            (see emle._ops), which must be loaded. It is not used when the
            cell needs a gradient.
        """
        super().__init__()
        if order < 4:
            raise ValueError("'order' must be at least 4")
        self._order = int(order)
        self._cutoff = float(cutoff)
        self._beta = _math.sqrt(-_math.log(2.0 * tolerance)) / self._cutoff
        self._headroom = float(headroom)
        self._all_mm_atoms = _ALL_MM_ATOMS
        self._use_fused_ops = use_fused_ops
        if spacing <= 0.0:
            # OpenMM: K = 2 beta L / (3 tol^(1/5))
            spacing = 3.0 * tolerance**0.2 / (2.0 * self._beta)
        self._spacing = float(spacing)

        # B-splines: M_p, M_p' and M_p'' on each piece, as polynomials in w,
        # (derivative order, piece k, power j).
        pieces = _bspline_coefficients(self._order)
        coefficients = [pieces]
        for _ in range(2):
            pieces = [
                [(j + 1) * piece[j + 1] for j in range(self._order - 1)] + [0.0]
                for piece in pieces
            ]
            coefficients.append(pieces)
        self.register_buffer(
            "_coefficients", _torch.tensor(coefficients, dtype=_torch.float64)
        )

        # Stencil components: phi, d_x, d_y, d_z, d_xx, d_yy, d_zz, d_xy,
        # d_xz, d_yz. Their derivative orders along x, y and z; d_xx, ...,
        # d_yz as a symmetric 3 x 3; and the components of a quadrupole,
        # 1/2 Theta'_aa and Theta'_ab (a < b), from the flattened Theta'.
        self.register_buffer(
            "_derivatives",
            _torch.tensor(
                [
                    [0, 1, 0, 0, 2, 0, 0, 1, 1, 0],
                    [0, 0, 1, 0, 0, 2, 0, 1, 0, 1],
                    [0, 0, 0, 1, 0, 0, 2, 0, 1, 1],
                ]
            ),
        )
        self.register_buffer(
            "_hessian_components", _torch.tensor([4, 7, 8, 7, 5, 9, 8, 9, 6])
        )
        self.register_buffer(
            "_quadrupole_components", _torch.tensor([0, 4, 8, 1, 2, 5])
        )
        self.register_buffer(
            "_quadrupole_factors", _torch.tensor([0.5, 0.5, 0.5, 1.0, 1.0, 1.0])
        )

        # Grid, set on the first call (see _update): its size, the integer
        # wave vectors along each axis of the rfft grid, and 1 / |b(m)|^2,
        # zero at m = 0.
        self._grid: List[int] = [0, 0, 0]
        self.register_buffer("_grid_size", _torch.zeros(3, dtype=_torch.long))
        self.register_buffer("_m0", _torch.zeros(0))
        self.register_buffer("_m1", _torch.zeros(0))
        self.register_buffer("_m2", _torch.zeros(0))
        self.register_buffer("_inverse_moduli", _torch.zeros(0))

        # Near part: the number of MM atoms, set on the first call (see
        # _update), and whether, on a call that could not grow it or check
        # the cell, the nearest 'capacity' MM atoms were all within the
        # cutoff, so that some may have been left out, or the cell was too
        # small (recorded without a host sync).
        self._capacity = 0
        self.register_buffer("overflow", _torch.zeros((), dtype=_torch.bool))

        # Recorded on every call without a host sync, for callers to grow the
        # capacity or the grid before they are too small (see state): the
        # most MM atoms within the cutoff, and whether, on a call that could
        # not grow it, the cell needed a finer grid than 'spacing' allows.
        self.register_buffer("max_within", _torch.zeros((), dtype=_torch.long))
        self.register_buffer("grid_too_coarse", _torch.zeros((), dtype=_torch.bool))

        # QM images. The erf(beta r) / r kernels B_0, ..., B_4 (see
        # _erf_kernels): the series coefficients, C_kn = 2^(n+1) beta^(2n+1)
        # (-1)^k / (sqrt(pi) k! (2n + 2k + 1)) for k < 12 (the first term
        # left out is below 1e-8 at x = 1), and the closed form's terms,
        # 2^m / (sqrt(pi) (2m - 1)!!).
        beta = self._beta
        n_terms = 12
        series = [
            [
                2.0 ** (n + 1)
                * beta ** (2 * n + 1)
                * (-1.0) ** k
                / (_math.sqrt(_math.pi) * _math.factorial(k) * (2 * n + 2 * k + 1))
                for n in range(5)
            ]
            for k in range(n_terms)
        ]
        erf_terms = [
            2.0**m / (_math.sqrt(_math.pi) * _double_factorial(m)) for m in range(1, 5)
        ]
        double_factorials = [_double_factorial(n) for n in range(5)]
        float64 = _torch.float64
        self.register_buffer("_series", _torch.tensor(series, dtype=float64))
        self.register_buffer("_series_powers", _torch.arange(1, n_terms, dtype=float64))
        self.register_buffer("_erf_terms", _torch.tensor(erf_terms, dtype=float64))
        self.register_buffer("_odd_powers", _torch.arange(1, 8, 2, dtype=float64))
        self.register_buffer("_even_powers", _torch.arange(5, dtype=float64))
        self.register_buffer(
            "_double_factorials", _torch.tensor(double_factorials, dtype=float64)
        )

        # The interaction tensors as a map of the features B_k x^a y^b z^c,
        # and, for each (field, source) pair of the 13 components of
        # (phi, grad, Hessian) and (charge, dipole, quadrupole), the
        # component of T^(n + n') that couples them.
        monomials, linear_map, components = _interaction_tensors()
        low = [c for c in components if len(c) <= 2]
        field_source = [components.index(a + b) for a in low for b in low]
        self.register_buffer("_monomials", _torch.tensor(monomials).t().contiguous())
        self.register_buffer("_linear_map", _torch.tensor(linear_map, dtype=float64))
        self.register_buffer("_field_source", _torch.tensor(field_source))

    def forward(
        self,
        xyz_qm: Tensor,
        mask: Tensor,
        s: Tensor,
        xyz_mm: Tensor,
        charges_mm: Tensor,
        cell: Tensor,
        need_hessian: bool = True,
        qm_charges: Optional[Tensor] = None,
        qm_dipoles: Optional[Tensor] = None,
        qm_quadrupoles: Optional[Tensor] = None,
        smeared_multipoles: bool = False,
        mm_charges_qm: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Fields at the QM atoms.

        Parameters
        ----------

        xyz_qm: torch.Tensor (N_BATCH, N_QM_ATOMS, 3)
            QM positions in bohr. The QM region must be whole.

        mask: torch.Tensor (N_BATCH, N_QM_ATOMS)
            Whether each QM atom is real (not padding).

        s: torch.Tensor (N_BATCH, N_QM_ATOMS)
            MBIS valence widths in bohr.

        xyz_mm: torch.Tensor (N_BATCH, N_MM_ATOMS, 3)
            MM positions in bohr (any image).

        charges_mm: torch.Tensor (N_BATCH, N_MM_ATOMS)
            MM charges.

        cell: torch.Tensor (N_BATCH, 3, 3)
            Cell vectors (rows) in bohr. The cutoff plus the radius of the
            QM region (the largest distance of a QM atom from its centre)
            must be shorter than half the smallest perpendicular width of
            the cell, or the image of an MM atom within the cutoff can be
            missed (the MM atoms are imaged about the QM centre). This also
            keeps the QM images beyond the cutoff. It is an error, checked
            whenever a host sync is allowed.

        need_hessian: bool
            Whether to compute the Hessian of the potentials (for
            quadrupoles).

        qm_charges: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS)
            QM charges. If given, the fields of the periodic images of the
            QM multipoles are also computed.

        qm_dipoles: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3)
            QM static dipoles, for the QM images.

        qm_quadrupoles: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS, 3, 3)
            QM static traceless quadrupoles, for the QM images.

        smeared_multipoles: bool
            Whether to also compute the fields on static dipoles and
            quadrupoles smeared over the Slater valence densities.

        mm_charges_qm: Optional[torch.Tensor] (N_BATCH, N_QM_ATOMS)
            Point charges at the QM atoms (the MM charges of the QM atoms,
            for a subtractive embedding). If given, the potential of their
            periodic images at the QM atoms is also computed.

        Returns
        -------

        result: Dict[str, torch.Tensor]
            At each QM atom, for the MM charges: "phi" (point-charge
            potential) and "phi_val" (potential on the Slater valence
            density) (N_BATCH, N_QM_ATOMS); "grad" (gradient of phi, minus
            the field) and "field_damped" (N_BATCH, N_QM_ATOMS, 3); "hessian"
            (N_BATCH, N_QM_ATOMS, 3, 3), empty unless 'need_hessian'. With
            QM images, "phi_img", "grad_img" and "hessian_img" for them.
            With 'mm_charges_qm', "phi_img_mm", the potential of their images.
            With 'smeared_multipoles', "grad_smeared" and (with
            'need_hessian') "hessian_smeared", the gradient and Hessian of
            the potential on the smeared multipoles. Also "background"
            (N_BATCH,), pi / (V beta^2), the energy of the neutralising
            background per product of total charges.
        """
        cell, inv_cell = _cell_and_inverse(cell)
        volume = _det(cell).abs()
        m = mask.to(xyz_qm.dtype)

        # MM atoms imaged about the QM centre, and their distances from the
        # nearest QM atom.
        centre = (xyz_qm * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        shift = _torch.round(_apply_cell(xyz_mm - centre.unsqueeze(1), inv_cell))
        xyz_mm_near = xyz_mm - _apply_cell(shift.detach(), cell)
        distance = _torch.cdist(xyz_qm.detach(), xyz_mm_near.detach())
        distance = distance.masked_fill(~mask.unsqueeze(-1), float("inf")).min(1).values

        radius = _torch.linalg.norm((xyz_qm - centre.unsqueeze(1)).detach(), dim=-1)
        self._track(cell, (radius * m).max(1).values, distance, _can_sync(xyz_qm))

        near = self._near(
            xyz_qm,
            mask,
            s,
            xyz_mm_near,
            charges_mm,
            distance,
            need_hessian,
            smeared_multipoles,
        )
        far = self._far(
            xyz_qm,
            xyz_mm,
            charges_mm,
            inv_cell,
            volume,
            need_hessian,
            qm_charges,
            qm_dipoles,
            qm_quadrupoles,
            mm_charges_qm,
        )

        phi = (near["phi"] + far["phi"]) * m
        grad = (near["grad"] + far["grad"]) * m.unsqueeze(-1)
        result: Dict[str, Tensor] = {
            "phi": phi,
            "phi_val": phi + near["phi_val"] * m,
            "grad": grad,
            "field_damped": -grad + near["field_damping"] * m.unsqueeze(-1),
            "hessian": far["hessian"],
            "background": _math.pi / (volume * self._beta**2),
            "overflow": self.overflow.clone(),
        }
        if need_hessian:
            result["hessian"] = (near["hessian"] + far["hessian"]) * m[..., None, None]
        if smeared_multipoles:
            result["grad_smeared"] = grad + near["grad_smearing"] * m.unsqueeze(-1)
            if need_hessian:
                result["hessian_smeared"] = (
                    result["hessian"] + near["hessian_smearing"] * m[..., None, None]
                )

        if qm_charges is not None:
            central = self._central_copy(xyz_qm, qm_charges, qm_dipoles, qm_quadrupoles)
            result["phi_img"] = (far["phi_img"] - central[..., 0]) * m
            result["grad_img"] = (far["grad_img"] - central[..., 1:4]) * m.unsqueeze(-1)
            result["hessian_img"] = far["hessian_img"]
            if need_hessian:
                hessian = central[..., 4:].unflatten(-1, (3, 3))
                result["hessian_img"] = (far["hessian_img"] - hessian) * m[
                    ..., None, None
                ]
        if mm_charges_qm is not None:
            central = self._central_copy(xyz_qm, mm_charges_qm, None, None)
            result["phi_img_mm"] = (far["phi_img_mm"] - central[..., 0]) * m
        return result

    def _near(
        self,
        xyz_qm: Tensor,
        mask: Tensor,
        s: Tensor,
        xyz_mm: Tensor,
        charges_mm: Tensor,
        distance: Tensor,
        need_hessian: bool,
        smeared_multipoles: bool = False,
    ) -> Dict[str, Tensor]:
        """
        Near part, over a fixed number of MM atoms: those nearest to the QM
        region, given imaged next to it with their distances from the
        nearest QM atom. Atoms beyond the cutoff get no weight.

        With 'smeared_multipoles', also the short-range corrections that
        turn the gradient and Hessian of the point-charge potential into
        those on multipoles smeared over the Slater valence densities,
        exp(-r/s) / (8 pi s^3): with u = r / s,

            grad:       (lambda_3 - 1) r / r^3
            Hessian:    3 (lambda_5 - 1) r r / r^5 - (lambda_3 - 1) / r^3

            lambda_3 = 1 - (1 + u + u^2/2) exp(-u)
            lambda_5 = 1 - (1 + u + u^2/2 + u^3/6) exp(-u).
        """
        n_near = min(self._capacity, xyz_mm.shape[1])
        if n_near < xyz_mm.shape[1]:
            nearest, index = _torch.topk(
                distance, n_near, dim=1, largest=False, sorted=False
            )
            self.overflow |= (nearest.max() < self._cutoff).detach()
            xyz_near = _torch.gather(xyz_mm, 1, index.unsqueeze(-1).expand(-1, -1, 3))
            charges_near = _torch.gather(charges_mm, 1, index)
        else:
            xyz_near, charges_near = xyz_mm, charges_mm

        # Pairs, r = R_m - R_i: (N_BATCH, N_QM_ATOMS, N_NEAR, 3).
        rr = xyz_near.unsqueeze(1) - xyz_qm.unsqueeze(2)
        r2 = (rr * rr).sum(-1)
        pair = mask.unsqueeze(-1) & (r2 > 0.0) & (r2 < self._cutoff**2)
        r = _torch.where(pair, r2, _torch.ones_like(r2)).sqrt()
        q = charges_near.unsqueeze(1) * pair.to(r.dtype)

        # erfc kernels, B_0, B_1 and B_2.
        beta = self._beta
        x = beta * r
        g = _torch.exp(-x * x) / (beta * _math.sqrt(_math.pi))
        r_inv2 = 1.0 / (r * r)
        b0 = _torch.erfc(x) / r
        b1 = (b0 + 2.0 * beta**2 * g) * r_inv2

        # Slater valence densities, T0 - 1/r, and field damping,
        # (f1 - 1) r / r^3, with y = r / 2s.
        s = _torch.where(mask, s, _torch.ones_like(s)).unsqueeze(-1)
        y = 0.5 * r / s
        exp_y = _torch.exp(-y)
        slater = -(1.0 + y) * exp_y * exp_y / r
        damping = -(1.0 + y * (1.0 + 0.5 * y)) * exp_y * r_inv2 / r

        # Smeared multipoles, with u = r / s = 2y: (lambda_3 - 1) / r^3 and
        # 3 (lambda_5 - 1) / r^5.
        u = 2.0 * y
        exp_u = exp_y * exp_y
        p3 = 1.0 + u * (1.0 + 0.5 * u)
        smearing3 = -p3 * exp_u * r_inv2 / r

        # phi and the valence correction; grad(phi), minus the damping
        # correction to the field, and the smearing correction to grad(phi).
        scalars = (q.unsqueeze(-1) * _torch.stack([b0, slater], -1)).sum(2)
        radial = [b1, -damping]
        if smeared_multipoles:
            radial.append(smearing3)
        vectors = (q.unsqueeze(-1) * _torch.stack(radial, -1)).unsqueeze(-1)
        vectors = (vectors * rr.unsqueeze(-2)).sum(2)
        result = {
            "phi": scalars[..., 0],
            "phi_val": scalars[..., 1],
            "grad": vectors[..., 0, :],
            "field_damping": vectors[..., 1, :],
            "hessian": _torch.zeros(0, dtype=r.dtype, device=r.device),
        }
        if smeared_multipoles:
            result["grad_smearing"] = vectors[..., 2, :]
        if need_hessian:
            eye = _torch.eye(3, dtype=r.dtype, device=r.device)
            b2 = (3.0 * b1 + 4.0 * beta**4 * g) * r_inv2
            result["hessian"] = self._hessian(q, rr, b2, b1, eye)
            if smeared_multipoles:
                p5 = p3 + u * u * u / 6.0
                smearing5 = -3.0 * p5 * exp_u * r_inv2 * r_inv2 / r
                result["hessian_smearing"] = self._hessian(
                    q, rr, smearing5, smearing3, eye
                )
        return result

    @staticmethod
    def _hessian(q: Tensor, rr: Tensor, f2: Tensor, f1: Tensor, eye: Tensor) -> Tensor:
        """
        sum_m q_m (f2 r r - f1 1), for a radial kernel with derivatives
        grad grad = f2 r r - f1 1, over the MM atoms.
        """
        qf2r = (q * f2).unsqueeze(-1) * rr
        hessian = (qf2r.unsqueeze(-1) * rr.unsqueeze(-2)).sum(2)
        return hessian - (q * f1).sum(-1)[..., None, None] * eye

    @_torch.jit.export
    def reset(self, capacity: int = 0):
        """
        Forget the grid and the number of MM atoms in the near part (its
        capacity), so that the next call sets them again, and clear
        'overflow', 'max_within' and 'grid_too_coarse'. Both are set on the
        first call and grow whenever a host sync is allowed, but never
        shrink, and they are saved with a scripted model. Reset before using
        the model for another system or a much smaller cell, before saving
        it, when 'state' shows that they are nearly too small, or after
        'overflow'. Then call it once outside a CUDA graph before capturing
        it again. A grid of the same size is set in the same memory.

        Parameters
        ----------

        capacity: int
            The least capacity, or 0 to set it from the next call alone.
        """
        if capacity < 0:
            raise ValueError("'capacity' must not be negative")
        self._grid = [0, 0, 0]
        self._capacity = capacity
        self.overflow.zero_()
        self.max_within.zero_()
        self.grid_too_coarse.zero_()

    @_torch.jit.export
    def shapes(self) -> Dict[str, int]:
        """
        The shapes that a CUDA graph captures, without a host sync, so that a
        caller can check before every replay whether a captured graph is
        stale (see state).

        Returns
        -------

        shapes: Dict[str, int]
            "grid_a", "grid_b" and "grid_c": the grid size along each cell
            vector. "capacity": the number of MM atoms in the near part.
        """
        return {
            "grid_a": self._grid[0],
            "grid_b": self._grid[1],
            "grid_c": self._grid[2],
            "capacity": self._capacity,
        }

    @_torch.jit.export
    def state(self) -> Dict[str, int]:
        """
        The shapes that a CUDA graph captures, and how close they are to
        being too small. Reading it needs a host sync, so read it
        occasionally, e.g. every 100 calls. A captured graph is stale if the
        grid or the capacity has changed since it was captured.

        Returns
        -------

        state: Dict[str, int]
            "grid_a", "grid_b" and "grid_c": the grid size along each cell
            vector. "capacity": the number of MM atoms in the near part.
            "max_within": the most MM atoms within the cutoff on any call
            since the last reset (grow the capacity, with reset(capacity),
            before it reaches it). "grid_too_coarse": 1 if the cell has
            needed a finer grid. "overflow": 1 if MM atoms within the cutoff
            have been left out or the cell has been too small, so that the
            energies are NaN.
        """
        flags: List[int] = _torch.stack(
            [self.max_within, self.grid_too_coarse.long(), self.overflow.long()]
        ).tolist()
        return {
            "grid_a": self._grid[0],
            "grid_b": self._grid[1],
            "grid_c": self._grid[2],
            "capacity": self._capacity,
            "max_within": flags[0],
            "grid_too_coarse": flags[1],
            "overflow": flags[2],
        }

    def _track(self, cell: Tensor, radius: Tensor, distance: Tensor, can_sync: bool):
        """
        Set or grow the grid and the capacity (see _update) on the first call
        and whenever a host sync is allowed. Otherwise record, without one,
        whether the cell is too small (in 'overflow') or needs a finer grid
        (in 'grid_too_coarse'). Either way, update 'max_within'.

        Parameters
        ----------

        cell: torch.Tensor (N_BATCH, 3, 3)
            Cell vectors (rows) in bohr.

        radius: torch.Tensor (N_BATCH,)
            The largest distance of a QM atom from the centre of the QM
            region, in bohr.

        distance: torch.Tensor (N_BATCH, N_MM_ATOMS)
            The distance of each MM atom from the nearest QM atom, in bohr.

        can_sync: bool
            Whether a host sync is allowed.
        """
        too_small = self._too_small(cell, radius)
        n_within = (distance < self._cutoff).sum(1).max()
        self.max_within.copy_(_torch.maximum(self.max_within, n_within))
        lengths = (cell.detach() ** 2).sum(-1).sqrt().max(0).values
        if self._grid[0] == 0 or self._capacity == 0 or can_sync:
            self._update(cell, lengths, too_small, n_within, distance.shape[1])
        else:
            self.overflow |= too_small
            needed = lengths / self._spacing
            self.grid_too_coarse |= (needed > self._grid_size.to(needed.dtype)).any()

    def _too_small(self, cell: Tensor, radius: Tensor) -> Tensor:
        """
        Whether the cell is too small for the cutoff and the QM region (see
        forward), without a host sync.

        Parameters
        ----------

        cell: torch.Tensor (N_BATCH, 3, 3)
            Cell vectors (rows) in bohr.

        radius: torch.Tensor (N_BATCH,)
            The largest distance of a QM atom from the centre of the QM
            region, in bohr.

        Returns
        -------

        too_small: torch.Tensor ()
            Whether the cell of any batch element is too small.
        """
        cell = cell.detach()
        a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
        areas = _torch.stack(
            [
                _torch.linalg.norm(_torch.linalg.cross(b, c), dim=-1),
                _torch.linalg.norm(_torch.linalg.cross(c, a), dim=-1),
                _torch.linalg.norm(_torch.linalg.cross(a, b), dim=-1),
            ]
        )
        half_width = 0.5 * _det(cell).abs() / areas.max(0).values
        # Written so that a singular cell (NaN width) is too small.
        return (~(self._cutoff + radius < half_width)).any()

    def _update(
        self,
        cell: Tensor,
        lengths: Tensor,
        too_small: Tensor,
        n_within: Tensor,
        n_mm: int,
    ):
        """
        Check that the cell is large enough for the cutoff and the QM region
        (see forward), then set the grid and the capacity, or grow them: the
        grid if the cell needs a finer one than 'spacing' allows along any
        axis, and the capacity if as many MM atoms are within the cutoff as
        it holds. Neither shrinks, so that a slowly changing cell or
        environment does not keep changing the shapes. This needs one host
        sync.

        Parameters
        ----------

        cell: torch.Tensor (N_BATCH, 3, 3)
            Cell vectors (rows) in bohr.

        lengths: torch.Tensor (3,)
            The longest length of each cell vector in the batch, in bohr.

        too_small: torch.Tensor ()
            Whether the cell is too small (see _too_small).

        n_within: torch.Tensor ()
            The most MM atoms within the cutoff in the batch.

        n_mm: int
            The number of MM atoms.
        """
        on_host: List[float] = _torch.cat(
            [lengths, _torch.stack([n_within, too_small]).to(lengths.dtype)]
        ).tolist()

        if on_host[4] != 0.0:
            raise ValueError(
                "The cell is too small for 'pme_cutoff': half its smallest "
                "perpendicular width must be longer than 'pme_cutoff' plus the "
                "radius of the QM region, or MM atoms within the cutoff can be "
                "missed. Use a shorter 'pme_cutoff' (the grid then gets finer) "
                "or a larger cell."
            )

        grid: List[int] = []
        for axis in range(3):
            n = int(_math.ceil(on_host[axis] / self._spacing))
            size = _fft_size(max(n, 2 * self._order))
            grid.append(max(size, self._grid[axis]))
        if grid != self._grid:
            self._set_grid(grid, cell.device, cell.dtype)

        count = int(on_host[3])
        if self._capacity == 0 or (count >= self._capacity and self._capacity < n_mm):
            if n_mm <= self._all_mm_atoms:
                self._capacity = n_mm
            else:
                capacity = int(_math.ceil(self._headroom * count))
                self._capacity = min(n_mm, max(1, capacity))

    def _set_grid(
        self, grid: List[int], device: _torch.device, cell_dtype: _torch.dtype
    ):
        """
        Set the grid size, its integer wave vectors and the inverse B-spline
        moduli, 1 / |b(m)|^2. Buffers whose shape does not change are
        updated in place, so that CUDA graphs captured with them (for
        example by another OpenMM context sharing the model) stay valid.

        Parameters
        ----------

        grid: List[int]
            The number of grid points along each cell vector.

        device: torch.device
            The device of the grid tensors.

        cell_dtype: torch.dtype
            The floating point type of the cell.
        """
        self._grid = grid
        self._grid_size = _replace(
            self._grid_size, _torch.tensor(grid, dtype=_torch.long, device=device)
        )

        # |b(m)|^-2 = |sum_{k=0}^{p-2} M_p(k + 1) exp(2 pi i m k / K)|^2
        dtype = _torch.float64
        values = self._coefficients[0, 1:, 0].to(device)  # M_p(k + 1)
        k = _torch.arange(values.shape[0], dtype=dtype, device=device)
        moduli: List[Tensor] = []
        for size in grid:
            m = _torch.arange(size, dtype=dtype, device=device)
            angle = (2.0 * _math.pi / size) * m.unsqueeze(1) * k
            modulus = (values * _torch.cos(angle)).sum(1) ** 2 + (
                values * _torch.sin(angle)
            ).sum(1) ** 2
            # Odd orders vanish at K / 2: use the neighbours.
            modulus = _torch.where(
                modulus < 1e-7, 0.5 * (modulus.roll(1) + modulus.roll(-1)), modulus
            )
            moduli.append(modulus)

        # Integer wave vectors m on the rfft grid (the last axis halved).
        K0, K1, K2 = grid[0], grid[1], grid[2]
        m0 = _torch.fft.fftfreq(K0, 1.0 / K0, dtype=dtype, device=device)
        m1 = _torch.fft.fftfreq(K1, 1.0 / K1, dtype=dtype, device=device)
        m2 = _torch.arange(K2 // 2 + 1, dtype=dtype, device=device)
        b2 = (
            moduli[0][:, None, None]
            * moduli[1][None, :, None]
            * moduli[2][None, None, : K2 // 2 + 1]
        )
        inverse = 1.0 / b2
        inverse[0, 0, 0] = 0.0  # tin-foil: no k = 0 term
        self._m0 = _replace(self._m0, m0.view(1, -1, 1, 1).to(cell_dtype))
        self._m1 = _replace(self._m1, m1.view(1, 1, -1, 1).to(cell_dtype))
        self._m2 = _replace(self._m2, m2.view(1, 1, 1, -1).to(cell_dtype))
        self._inverse_moduli = _replace(self._inverse_moduli, inverse.to(cell_dtype))

    def _kernel(self, inv_cell: Tensor, volume: Tensor) -> Tensor:
        r"""
        :math:`4\pi e^{-k^2/4\beta^2} / (V k^2 |b(k)|^2)` on the rfft grid,
        with :math:`k = 2\pi\, C^{-1} m` for the integer vectors m, so that
        :math:`k^2 = 4\pi^2 \sum_{ab} G_{ab} m_a m_b`,
        :math:`G = C^{-T} C^{-1}` (C has the cell vectors as rows).
        """
        G = (inv_cell.unsqueeze(-1) * inv_cell.unsqueeze(-2)).sum(1)
        G = (4.0 * _math.pi**2) * G[:, :, :, None, None, None]
        m0, m1, m2 = self._m0, self._m1, self._m2
        # Grouped so that only the last sum is the size of the grid.
        k2 = ((G[:, 0, 0] * m0 + 2.0 * G[:, 0, 1] * m1) * m0 + G[:, 1, 1] * m1 * m1) + (
            2.0 * (G[:, 0, 2] * m0 + G[:, 1, 2] * m1) + G[:, 2, 2] * m2
        ) * m2
        # k = 0 has no weight; adding 1 there avoids 0 / 0.
        k2 = k2 + (self._inverse_moduli == 0.0).to(k2.dtype)
        kernel = _torch.exp(k2 * (-0.25 / self._beta**2)) / k2 * self._inverse_moduli
        return kernel * ((4.0 * _math.pi) / volume)[:, None, None, None]

    def _stencil(
        self, xyz: Tensor, inv_cell: Tensor, n_derivatives: int
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""
        The p^3 grid points around each position, as flat indices
        (N_BATCH, N, p, p, p), and the B-spline factors of their weights
        along each axis, (N_BATCH, N, n_derivatives, p): the weight of
        stencil component c is :math:`M_p^{(d_x)}(u_x - g_x)
        M_p^{(d_y)}(u_y - g_y) M_p^{(d_z)}(u_z - g_z)`, with the derivative
        orders d of the first 'n_derivatives' components (1, 4 or 10) of
        phi, d_x, d_y, d_z, d_xx, d_yy, d_zz, d_xy, d_xz, d_yz.
        """
        K0, K1, K2 = self._grid[0], self._grid[1], self._grid[2]
        p = self._order
        frac = _apply_cell(xyz, inv_cell)
        u = (frac - _torch.floor(frac)) * self._grid_size.to(xyz.dtype)
        u0 = _torch.floor(u)
        w = u - u0

        # Grid points u0 - k, k = 0, ..., p - 1, with weights M_p(w + k).
        k = _torch.arange(p, device=xyz.device)
        index = (u0.long().unsqueeze(-1) - k) % self._grid_size.unsqueeze(-1)
        batch = _torch.arange(xyz.shape[0], device=xyz.device) * (K0 * K1 * K2)
        flat = (
            (index[..., 0, :] * (K1 * K2) + batch.view(-1, 1, 1))[..., :, None, None]
            + (index[..., 1, :] * K2)[..., None, :, None]
            + index[..., 2, None, None, :]
        )

        # M_p(w + k) and its derivatives from the polynomial pieces:
        # (N_BATCH, N, axis, derivative order, k).
        n_orders = 1 if n_derivatives == 1 else (2 if n_derivatives == 4 else 3)
        powers = _torch.cat(
            [
                _torch.ones_like(w).unsqueeze(-1),
                w.unsqueeze(-1) ** _torch.arange(1, p, dtype=w.dtype, device=w.device),
            ],
            -1,
        )
        C = self._coefficients[:n_orders].to(w.dtype)
        M = (powers[..., None, None, :] * C).sum(-1)
        orders = self._derivatives[:, :n_derivatives]
        X = M[:, :, 0].index_select(2, orders[0])
        Y = M[:, :, 1].index_select(2, orders[1])
        Z = M[:, :, 2].index_select(2, orders[2])
        return flat, X, Y, Z

    def _spread(self, xyz: Tensor, charges: Tensor, inv_cell: Tensor) -> Tensor:
        """
        The point charges spread on the grid, Q(g) = sum_m q_m M_p(u_m - g),
        flattened (N_BATCH * K0 * K1 * K2), with the fused operator if it is
        enabled and the cell needs no gradient.
        """
        if self._use_fused_ops and not inv_cell.requires_grad:
            Q = _torch.ops.emle.pme_spread(
                xyz, charges, inv_cell, self._grid, self._order
            )
            return Q.flatten()
        index, X, Y, Z = self._stencil(xyz, inv_cell, 1)
        qX = charges.unsqueeze(-1) * X[:, :, 0]
        values = (qX[..., :, None] * Y[:, :, 0, None, :])[..., None] * Z[
            :, :, 0, None, None, :
        ]
        size = xyz.shape[0] * self._grid[0] * self._grid[1] * self._grid[2]
        Q = _torch.zeros(size, dtype=xyz.dtype, device=xyz.device)
        return Q.index_add(0, index.flatten(), values.flatten())

    def _far(
        self,
        xyz_qm: Tensor,
        xyz_mm: Tensor,
        charges_mm: Tensor,
        inv_cell: Tensor,
        volume: Tensor,
        need_hessian: bool,
        qm_charges: Optional[Tensor],
        qm_dipoles: Optional[Tensor],
        qm_quadrupoles: Optional[Tensor],
        mm_charges_qm: Optional[Tensor],
    ) -> Dict[str, Tensor]:
        """
        Far part: the MM charges (and the QM multipoles and the charges at
        the QM atoms, for their images) spread on grids of their own,
        convolved by FFT, and interpolated at the QM atoms with first and
        second derivatives.
        """
        n_batch = xyz_qm.shape[0]
        K0, K1, K2 = self._grid[0], self._grid[1], self._grid[2]
        size = n_batch * K0 * K1 * K2
        dtype, device = xyz_qm.dtype, xyz_qm.device
        images = qm_charges is not None
        n_channels = 1 + int(images) + int(mm_charges_qm is not None)
        n_derivatives = 10 if need_hessian else 4

        # du_a / dR_c = K_a inv_cell[c, a]
        J = inv_cell * self._grid_size.to(dtype)
        index_qm, X, Y, Z = self._stencil(xyz_qm, inv_cell, n_derivatives)
        weights_qm = (
            X[..., :, None, None] * Y[..., None, :, None] * Z[..., None, None, :]
        )

        # The grids of the MM charges, then of the QM images and of the
        # charges at the QM atoms, spread with offsets into one flat tensor.
        Q = self._spread(xyz_mm, charges_mm, inv_cell)
        if n_channels > 1:
            zeros = _torch.zeros((n_channels - 1) * size, dtype=dtype, device=device)
            Q = _torch.cat([Q, zeros])

        if images:
            assert qm_charges is not None
            # A dipole spreads as mu . grad_R M, a quadrupole as
            # 1/2 Theta : grad_R grad_R M: in grid coordinates, with
            # mu' = J^T mu and Theta' = J^T Theta J, the coefficients of the
            # stencil components.
            coefficients = [qm_charges.unsqueeze(-1)]
            if qm_dipoles is not None:
                coefficients.append(_apply_cell(qm_dipoles, J))
            else:
                coefficients.append(_torch.zeros_like(xyz_qm))
            if need_hessian:
                if qm_quadrupoles is not None:
                    # (J^T Theta)_ad, then (J^T Theta J)_ae
                    T = (J[:, None, :, :, None] * qm_quadrupoles.unsqueeze(-2)).sum(2)
                    T = (T.unsqueeze(-1) * J[:, None, None, :, :]).sum(-2)
                    T = T.flatten(-2).index_select(-1, self._quadrupole_components)
                    coefficients.append(T * self._quadrupole_factors.to(dtype))
                else:
                    coefficients.append(_torch.zeros_like(xyz_qm).repeat(1, 1, 2))
            c = _torch.cat(coefficients, -1)
            values = (c[..., None, None, None] * weights_qm).sum(2)
            Q = Q.index_add(0, index_qm.flatten() + size, values.flatten())

        if mm_charges_qm is not None:
            values = mm_charges_qm[..., None, None, None] * weights_qm[:, :, 0]
            offset = (n_channels - 1) * size
            Q = Q.index_add(0, index_qm.flatten() + offset, values.flatten())

        # Convolve all the grids at once: (channel, N_BATCH, K0, K1, K2).
        Q = Q.view(n_channels, n_batch, K0, K1, K2)
        potential = _torch.fft.irfftn(
            _torch.fft.rfftn(Q, dim=(2, 3, 4)) * self._kernel(inv_cell, volume),
            s=[K0, K1, K2],
            dim=(2, 3, 4),
            norm="forward",
        )

        # Interpolate: (channel, N_BATCH, N_QM_ATOMS, component).
        values = potential.reshape(n_channels, -1)[:, index_qm]
        values = (values.unsqueeze(3) * weights_qm).sum((-3, -2, -1))
        phi, grad, hessian = self._to_cartesian(values, J, need_hessian)
        result: Dict[str, Tensor] = {"phi": phi[0], "grad": grad[0], "hessian": hessian}
        if need_hessian:
            result["hessian"] = hessian[0]
        if images:
            result["phi_img"] = phi[1]
            result["grad_img"] = grad[1]
            result["hessian_img"] = hessian[1] if need_hessian else hessian
        if mm_charges_qm is not None:
            result["phi_img_mm"] = phi[n_channels - 1]
        return result

    def _to_cartesian(
        self, values: Tensor, J: Tensor, need_hessian: bool
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Potential, gradient and Hessian from the stencil components in grid
        coordinates, (..., N_BATCH, N, component): grad = J du and
        Hessian = J duu J^T.
        """
        phi = values[..., 0]
        grad = (J.unsqueeze(-3) * values[..., None, 1:4]).sum(-1)
        if not need_hessian:
            return phi, grad, _torch.zeros(0, dtype=values.dtype, device=values.device)
        duu = values.index_select(-1, self._hessian_components)
        duu = duu.unflatten(-1, (3, 3))
        Jduu = (J[:, None, :, :, None] * duu.unsqueeze(-3)).sum(-2)
        hessian = (Jduu.unsqueeze(-2) * J[:, None, None, :, :]).sum(-1)
        return phi, grad, hessian

    def _central_copy(
        self,
        xyz: Tensor,
        q: Tensor,
        mu: Optional[Tensor],
        theta: Optional[Tensor],
    ) -> Tensor:
        r"""
        Far-part (erf) fields at the QM atoms of the QM multipoles of the
        central copy, each atom with itself included: what the mesh includes
        but the images exclude. Returns (N_BATCH, N_QM_ATOMS, 13): phi, its
        gradient and its Hessian (flattened).

        With :math:`\mathbf x = R_i - R_j` and the moments of source j,
        :math:`(q, -\mu, \tfrac12\Theta)`, field component o at i is
        :math:`\sum_{js} T^{(o + s)}(\mathbf x)\, m_{js}` (derivatives with
        respect to the source position are minus those with respect to x).
        In double precision, as the far kernels nearly cancel
        :math:`1/r^{2n+1}` at short range.
        """
        dtype = xyz.dtype
        xyz = xyz.double()
        x = xyz.unsqueeze(2) - xyz.unsqueeze(1)
        B = self._erf_kernels((x * x).sum(-1))

        # T^(0..4) from the features B_k x^a y^b z^c.
        powers = _torch.cat(
            [
                _torch.ones_like(x).unsqueeze(-1),
                x.unsqueeze(-1) ** _torch.arange(1, 5, dtype=x.dtype, device=x.device),
            ],
            -1,
        )
        monomials = (
            powers[..., 0, :].index_select(-1, self._monomials[0])
            * powers[..., 1, :].index_select(-1, self._monomials[1])
            * powers[..., 2, :].index_select(-1, self._monomials[2])
        )
        features = (B.unsqueeze(-1) * monomials.unsqueeze(-2)).flatten(-2)
        T = _torch.matmul(features, self._linear_map)

        moments = [q.double().unsqueeze(-1)]
        moments.append(_torch.zeros_like(xyz) if mu is None else -mu.double())
        moments.append(
            _torch.zeros_like(xyz).repeat(1, 1, 3)
            if theta is None
            else 0.5 * theta.double().flatten(-2)
        )
        m = _torch.cat(moments, -1)  # (N_BATCH, N, 13)

        n = xyz.shape[1]
        T = T.index_select(-1, self._field_source).view(-1, n, n, 13, 13)
        fields = (T * m[:, None, :, None, :]).sum((2, 4))
        return fields.to(dtype)

    def _erf_kernels(self, r2: Tensor) -> Tensor:
        r"""
        :math:`B_0, \ldots, B_4` of :math:`\operatorname{erf}(\beta r)/r`,
        stacked along a new last axis, with x = beta r,

        .. math::
            B_n = \frac{(2n-1)!!}{r^{2n+1}} \Big[\operatorname{erf}(x)
                  - \frac{e^{-x^2}}{\sqrt\pi} \sum_{m=1}^n
                    \frac{2^m x^{2m-1}}{(2m-1)!!}\Big],

        and below x = 1, where the bracket cancels, from the series.
        """
        x2 = self._beta**2 * r2
        small = x2 < 1.0

        # Series, sum_k C_kn x^2k.
        x2_small = _torch.where(small, x2, _torch.zeros_like(x2)).unsqueeze(-1)
        powers = _torch.cat(
            [_torch.ones_like(x2_small), x2_small ** self._series_powers.to(x2.dtype)],
            -1,
        )
        series = (powers.unsqueeze(-1) * self._series.to(x2.dtype)).sum(-2)

        # Closed form.
        r2 = _torch.where(small, _torch.ones_like(r2), r2).unsqueeze(-1)
        r = r2.sqrt()
        x = self._beta * r
        terms = x ** self._odd_powers.to(x.dtype) * self._erf_terms.to(x.dtype)
        bracket = _torch.erf(x) - _torch.exp(-x * x) * _torch.cat(
            [_torch.zeros_like(x), terms.cumsum(-1)], -1
        )
        r_powers = r * r2 ** self._even_powers.to(x.dtype)
        direct = self._double_factorials.to(x.dtype) * bracket / r_powers

        return _torch.where(small.unsqueeze(-1), series, direct)
