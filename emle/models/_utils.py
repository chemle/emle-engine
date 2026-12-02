# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""Utility functions."""

__author__ = "Lester Hedges"
__email__ = "lester.hedges@gmail.com"

import warnings as _warnings
from typing import Optional, Tuple

import torch as _torch
from loguru import logger as _logger

_DEPRECATED_ALPHA_MODES = {"species": "fixed", "reference": "flexible"}


def _sanitize_alpha_mode(alpha_mode, default="fixed"):
    if alpha_mode is None:
        return default
    if not isinstance(alpha_mode, str):
        raise TypeError("'alpha_mode' must be of type 'str'")
    alpha_mode = alpha_mode.lower().replace(" ", "")
    if alpha_mode in _DEPRECATED_ALPHA_MODES:
        new_mode = _DEPRECATED_ALPHA_MODES[alpha_mode]
        _logger.warning(
            f"alpha_mode='{alpha_mode}' is deprecated; use '{new_mode}' instead."
        )
        alpha_mode = new_mode
    if alpha_mode not in ("fixed", "flexible"):
        raise ValueError("'alpha_mode' must be 'fixed' or 'flexible'")
    return alpha_mode


def _sanitize_max_static_L(max_static_L, use_dipoles=None):
    # max_static_L took the place of use_dipoles, so a bool here is a
    # positional use_dipoles from the old signature.
    if isinstance(max_static_L, bool):
        use_dipoles, max_static_L = max_static_L, 0
    if max_static_L not in (0, 1, 2):
        raise ValueError(
            "'max_static_L' must be 0 (charges), 1 (+dipoles) or 2 (+quadrupoles)"
        )
    if use_dipoles is not None:
        _logger.warning("'use_dipoles' is deprecated; use 'max_static_L=1' instead.")
        if use_dipoles and max_static_L == 0:
            max_static_L = 1
    return int(max_static_L)


def _get_neighbor_pairs(
    positions: _torch.Tensor,
    cell: Optional[_torch.Tensor],
    cutoff: float,
    dtype: _torch.dtype,
    device: _torch.device,
) -> Tuple[_torch.Tensor, _torch.Tensor]:
    """
    Get the edge indices and shifts for all atom pairs within the cutoff.
    """
    num_atoms = positions.shape[0]
    pairs = _torch.triu_indices(num_atoms, num_atoms, 1, device=positions.device)
    i = pairs[0]
    j = pairs[1]
    deltas = positions[i] - positions[j]
    wrapped_deltas = _minimum_image(deltas, cell)
    mask = _torch.linalg.norm(wrapped_deltas, dim=1) < cutoff
    i = i[mask]
    j = j[mask]

    edge_index = _torch.stack((_torch.cat((i, j)), _torch.cat((j, i)))).to(
        _torch.int64
    )
    if cell is not None:
        shifts = deltas[mask] - wrapped_deltas[mask]
        shifts = _torch.vstack((shifts, -shifts))
    else:
        shifts = _torch.zeros((edge_index.shape[1], 3), dtype=dtype, device=device)

    return edge_index, shifts


def _cell_and_inverse(cell: _torch.Tensor) -> Tuple[_torch.Tensor, _torch.Tensor]:
    """
    Get the cell and its inverse, both zeroed for a singular cell, which
    disables the minimum image without a host sync.

    Parameters
    ----------

    cell: torch.Tensor (..., 3, 3)
        The simulation cell vectors.

    Returns
    -------

    cell: torch.Tensor (..., 3, 3)
        The cell vectors, or zero if the cell is singular.

    inv_cell: torch.Tensor (..., 3, 3)
        The inverse of the cell, or zero if the cell is singular.
    """
    # Released versions of Sire pass a near-zero cell of subnormal values, so
    # a singular cell is treated as non-periodic.
    a, b, c = cell[..., 0, :], cell[..., 1, :], cell[..., 2, :]
    bc = _torch.linalg.cross(b, c, dim=-1)
    det = (a * bc).sum(dim=-1)
    periodic = (_torch.isfinite(det) & (det.abs() > 1e-6)).unsqueeze(-1).unsqueeze(-1)
    # Closed-form inverse: LU routines are slow for 3x3 matrices.
    adj = _torch.stack(
        (bc, _torch.linalg.cross(c, a, dim=-1), _torch.linalg.cross(a, b, dim=-1)),
        dim=-1,
    )
    inv_cell = adj / _torch.where(periodic, det.unsqueeze(-1).unsqueeze(-1), 1.0)
    zero = _torch.zeros_like(cell)
    return _torch.where(periodic, cell, zero), _torch.where(periodic, inv_cell, zero)


def _is_periodic(cell: _torch.Tensor) -> _torch.Tensor:
    """
    Whether each cell is periodic, i.e. has a non-negligible volume.

    Parameters
    ----------

    cell: torch.Tensor (..., 3, 3)
        The simulation cell vectors.

    Returns
    -------

    torch.Tensor (...)
        Whether each cell is periodic.
    """
    volume = _det(cell).abs()
    return _torch.isfinite(volume) & (volume > 1e-6)


def _det(cell: _torch.Tensor) -> _torch.Tensor:
    """
    The determinant of each 3x3 cell, in closed form.
    """
    a, b, c = cell[..., 0, :], cell[..., 1, :], cell[..., 2, :]
    return (a * _torch.linalg.cross(b, c, dim=-1)).sum(dim=-1)


def _minimum_image(
    delta: _torch.Tensor, cell: Optional[_torch.Tensor]
) -> _torch.Tensor:
    """
    Apply the minimum image convention to a batch of displacement vectors.

    Parameters
    ----------

    delta: torch.Tensor (BATCH, N, 3)
        Displacement vectors.

    cell: Optional[torch.Tensor] (BATCH, 3, 3)
        The simulation cell vectors. Rows are the lattice vectors. If None
        or singular, the system is treated as non-periodic and 'delta' is
        returned unchanged.

    Returns
    -------

    torch.Tensor (BATCH, N, 3)
        The displacement vectors re-imaged so that each lies within half
        a cell width of the origin along each lattice direction.
    """
    if cell is None:
        return delta
    cell, inv_cell = _cell_and_inverse(cell)
    shift = _torch.round(_torch.matmul(delta, inv_cell)).detach()
    return delta - _torch.matmul(shift, cell)


def _make_whole(xyz_qm: _torch.Tensor, cell: Optional[_torch.Tensor]) -> _torch.Tensor:
    """
    Unwrap the QM region so that it isn't split across periodic boundaries.

    Parameters
    ----------

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        The (possibly wrapped) positions of the QM atoms in Angstrom.

    cell: Optional[torch.Tensor] (BATCH, 3, 3)
        The simulation cell vectors in Angstrom. If None, the system is
        treated as non-periodic and 'xyz_qm' is returned unchanged.

    Returns
    -------

    torch.Tensor (BATCH, N_QM_ATOMS, 3)
        The unwrapped ("whole") positions of the QM atoms.
    """
    if cell is None:
        return xyz_qm
    # The first atom in each batch is used as the reference.
    # This follows the approach used by Sire.
    reference = xyz_qm[:, :1, :]
    return reference + _minimum_image(xyz_qm - reference, cell)


def _nearest_qm_distance(
    atomic_numbers: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    xyz_mm: _torch.Tensor,
    mm_groups: Optional[_torch.Tensor] = None,
    cell: Optional[_torch.Tensor] = None,
) -> _torch.Tensor:
    """
    The distance from each MM atom, or the centroid of its group if
    'mm_groups' is given, to the nearest QM atom. Each group is made whole
    about its first atom before taking its centroid.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (BATCH, N_QM_ATOMS)
        Atomic numbers of the QM atoms. Padding atoms are indicated using
        a value of zero or less.

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        Positions of the QM atoms in Angstrom.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        Positions of the MM atoms in Angstrom.

    mm_groups: Optional[torch.Tensor] (BATCH, N_MM_ATOMS)
        The group index of each MM atom, in the range [0, N_MM_ATOMS).

    cell: Optional[torch.Tensor] (BATCH, 3, 3)
        The simulation cell vectors in Angstrom, or None for non-periodic
        systems.

    Returns
    -------

    torch.Tensor (BATCH, N_MM_ATOMS)
        The distances in Angstrom.
    """
    points = xyz_mm
    if mm_groups is not None:
        num_mm = xyz_mm.shape[1]
        atoms = _torch.arange(num_mm, device=mm_groups.device).expand_as(mm_groups)
        first = _torch.full_like(mm_groups, num_mm).scatter_reduce(
            1, mm_groups, atoms, "amin", include_self=True
        )
        index = mm_groups.unsqueeze(-1).expand_as(xyz_mm)
        reference = xyz_mm.gather(1, first.gather(1, mm_groups).unsqueeze(-1).expand_as(xyz_mm))
        whole = reference + _minimum_image(xyz_mm - reference, cell)

        sums = _torch.zeros_like(xyz_mm).scatter_add(1, index, whole)
        counts = _torch.zeros_like(xyz_mm[..., 0]).scatter_add(
            1, mm_groups, _torch.ones_like(xyz_mm[..., 0])
        )
        centroids = sums / counts.clamp(min=1.0).unsqueeze(-1)
        points = centroids.gather(1, index)

    dist = _torch.cdist(points, xyz_qm)
    dist = dist.masked_fill(~(atomic_numbers > 0).unsqueeze(1), float("inf"))
    return dist.min(dim=2).values


def _switching_function(
    r: _torch.Tensor, cutoff: float, switch_width: float
) -> _torch.Tensor:
    """
    Define a quintic switching function.

    Parameters
    ----------

    r: torch.Tensor
        Distances in Angstrom.

    cutoff: float
        The cutoff distance in Angstrom.

    switch_width: float
        The fraction of the cutoff over which the switching function is
        applied, i.e. the switching region is [(1 - switch_width) * cutoff,
        cutoff].

    Returns
    -------

    torch.Tensor
        The switching function values, in the range [0, 1].
    """
    r_switch = (1.0 - switch_width) * cutoff
    if not cutoff > r_switch:
        return (r <= cutoff).to(r.dtype)
    x = _torch.clamp((r - r_switch) / (cutoff - r_switch), min=0.0, max=1.0)
    return 1.0 - x * x * x * (6.0 * x * x - 15.0 * x + 10.0)


def _box_too_small(
    atomic_numbers: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    cell: Optional[_torch.Tensor],
    cutoff: float,
) -> bool:
    """
    Whether half the smallest perpendicular width of any periodic cell is
    within the cutoff plus the radius of the QM region, in which case
    re-imaging the MM atoms about the QM region centre can miss MM atoms that
    are within the cutoff. A cell of zero, or near-zero, vectors is treated as
    non-periodic, but any other singular cell is an error. The check needs a
    host sync, so it is skipped inside a CUDA graph and for TorchScript models
    on CUDA.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (BATCH, N_QM_ATOMS)
        Atomic numbers of the QM atoms. Padding atoms are indicated using
        a value of zero or less.

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        Positions of the QM atoms in Angstrom, with the QM region whole.

    cell: Optional[torch.Tensor] (3, 3) or (BATCH, 3, 3)
        The simulation cell vectors in Angstrom.

    cutoff: float
        The QM/MM cutoff distance in Angstrom.

    Returns
    -------

    bool
        Whether the cell is too small.
    """
    if cell is None:
        return False
    if not _torch.jit.is_scripting():
        if xyz_qm.is_cuda and _torch.cuda.is_current_stream_capturing():
            return False
    elif xyz_qm.is_cuda:
        return False

    cell = cell.to(dtype=xyz_qm.dtype, device=xyz_qm.device)
    if cell.ndim == 2:
        cell = cell.unsqueeze(0).expand(xyz_qm.shape[0], 3, 3)

    periodic = _is_periodic(cell)
    zero = cell.abs().flatten(-2).amax(dim=-1) < 1e-6
    if bool((~periodic & ~zero).any()):
        raise ValueError("The cell vectors must not be singular")

    a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
    areas = _torch.stack(
        (
            _torch.linalg.norm(_torch.linalg.cross(b, c), dim=-1),
            _torch.linalg.norm(_torch.linalg.cross(c, a), dim=-1),
            _torch.linalg.norm(_torch.linalg.cross(a, b), dim=-1),
        )
    )
    half_width = 0.5 * _det(cell).abs() / areas.max(dim=0).values

    # The largest distance of a QM atom from the centre of the QM region.
    mask = atomic_numbers > 0
    weights = mask.unsqueeze(-1).to(xyz_qm.dtype)
    center = (xyz_qm * weights).sum(dim=1, keepdim=True) / weights.sum(
        dim=1, keepdim=True
    )
    distance = _torch.linalg.norm(xyz_qm - center, dim=-1)
    radius = _torch.where(mask, distance, 0.0).max(dim=1).values

    return bool((periodic & (half_width <= cutoff + radius)).any())


def _warn_box_too_small():
    """
    Warn that the cell is too small for the cutoff and the QM region.
    """
    _warnings.warn(
        "Half the smallest perpendicular width of the cell is within the "
        "cutoff plus the radius of the QM region, so some MM atoms within the "
        "cutoff may be missed"
    )


def _raise_unsupported(index: _torch.Tensor, atomic_numbers: _torch.Tensor):
    """
    Raise an error if any of the QM elements are unsupported.

    Parameters
    ----------

    index: torch.Tensor
        The index of each QM element in the model, -1 if unsupported.

    atomic_numbers: torch.Tensor
        Atomic numbers of the QM atoms, with padding atoms indicated by a value
        of zero or less.
    """
    if bool(((atomic_numbers > 0) & (index < 0)).any()):
        raise ValueError("The model does not support all of the QM elements")


def _check_elements(
    index: _torch.Tensor, atomic_numbers: _torch.Tensor, capturable: bool
):
    """
    Raise an error if any of the QM elements are unsupported. For a model that
    can be captured in a CUDA graph, the check is skipped where it would need
    a host sync, i.e. during capture, or for TorchScript models on CUDA.

    Parameters
    ----------

    index: torch.Tensor
        The index of each QM element in the model, -1 if unsupported.

    atomic_numbers: torch.Tensor
        Atomic numbers of the QM atoms, with padding atoms indicated by a value
        of zero or less.

    capturable: bool
        Whether the model can be captured in a CUDA graph.
    """
    if not capturable:
        _raise_unsupported(index, atomic_numbers)
    elif not _torch.jit.is_scripting():
        if not (index.is_cuda and _torch.cuda.is_current_stream_capturing()):
            _raise_unsupported(index, atomic_numbers)
    elif not index.is_cuda:
        _raise_unsupported(index, atomic_numbers)


def _preprocess_coordinates(
    atomic_numbers: _torch.Tensor,
    charges_mm: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    xyz_mm: _torch.Tensor,
    cell: Optional[_torch.Tensor],
    cutoff: float,
    mm_groups: Optional[_torch.Tensor] = None,
) -> Tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """
    Pre-process the coordinates.

    This makes whole the QM region, re-images the MM atoms to
    their minimum image position with respect to the QM region centre (both
    skipped if 'cell' is None, i.e. for non-periodic systems), and
    applies a hard distance cutoff, zeroing the charges of MM atoms further
    than 'cutoff' from the nearest QM atom, or of whole groups by their
    centroids if 'mm_groups' is given.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (BATCH, N_QM_ATOMS)
        Atomic numbers of the QM atoms. Padding atoms are indicated using
        a value of zero or less.

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        MM point charges in atomic units.

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        Positions of the QM atoms in Angstrom.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        Positions of the MM atoms in Angstrom.

    cell: Optional[torch.Tensor] (BATCH, 3, 3)
        The simulation cell vectors in Angstrom. Can be None for
        non-periodic systems, in which case no minimum-image wrapping is
        performed.

    cutoff: float
        The QM/MM cutoff distance in Angstrom.

    mm_groups: Optional[torch.Tensor] (BATCH, N_MM_ATOMS)
        The group index of each MM atom, in the range [0, N_MM_ATOMS). If
        given, the distance from each group's centroid is used rather than
        from each atom.

    Returns
    -------

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        The unwrapped positions of the QM atoms.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        The re-imaged positions of the MM atoms.

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        The MM charges, with atoms beyond the cutoff zeroed.

    min_dist: torch.Tensor (BATCH, N_MM_ATOMS)
        The distance from each MM atom, or its group, to the nearest QM atom.
    """
    # Make the QM region whole and find its centre, ignoring padding atoms.
    xyz_qm = _make_whole(xyz_qm, cell)

    qm_mask = (atomic_numbers > 0).unsqueeze(-1).to(dtype=xyz_qm.dtype)
    center = (xyz_qm * qm_mask).sum(dim=1, keepdim=True) / qm_mask.sum(
        dim=1, keepdim=True
    )

    # Re-image the MM atoms with respect to the QM region centre.
    xyz_mm = center + _minimum_image(xyz_mm - center, cell)

    # Apply a hard cutoff to the distance from each MM atom, or its group, to the
    # nearest QM atom.
    min_dist = _nearest_qm_distance(atomic_numbers, xyz_qm, xyz_mm, mm_groups, cell)
    charges_mm = _torch.where(
        min_dist <= cutoff, charges_mm, _torch.zeros_like(charges_mm)
    )

    return xyz_qm, xyz_mm, charges_mm, min_dist


def _apply_switching_function(
    atomic_numbers: _torch.Tensor,
    charges_mm: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    xyz_mm: _torch.Tensor,
    cutoff: float,
    switch_width: float,
    mm_groups: Optional[_torch.Tensor] = None,
    cell: Optional[_torch.Tensor] = None,
    min_dist: Optional[_torch.Tensor] = None,
) -> _torch.Tensor:
    """
    Scale the MM charges using a smooth switching function based on the
    distance to the nearest QM atom, from each MM atom or, if 'mm_groups' is
    given, from the centroid of its group, so that neutral groups such as
    water molecules remain neutral.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (BATCH, N_QM_ATOMS)
        Atomic numbers of the QM atoms. Padding atoms are indicated using
        a value of zero or less.

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        MM point charges in atomic units.

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        Positions of the QM atoms in Angstrom.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        Positions of the MM atoms in Angstrom.

    cutoff: float
        The QM/MM cutoff distance in Angstrom.

    switch_width: float
        The fraction of the cutoff over which the switching function is
        applied.

    mm_groups: Optional[torch.Tensor] (BATCH, N_MM_ATOMS)
        The group index of each MM atom, in the range [0, N_MM_ATOMS). If
        given, the distance from each group's centroid is used rather than
        from each atom.

    cell: Optional[torch.Tensor] (BATCH, 3, 3)
        The simulation cell vectors in Angstrom, used to make each group
        whole, or None for non-periodic systems.

    min_dist: Optional[torch.Tensor] (BATCH, N_MM_ATOMS)
        The distances from _preprocess_coordinates, if already computed.

    Returns
    -------

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        The MM charges, scaled by the switching function.
    """
    if min_dist is None:
        min_dist = _nearest_qm_distance(atomic_numbers, xyz_qm, xyz_mm, mm_groups, cell)
    return charges_mm * _switching_function(min_dist, cutoff, switch_width)


def _apply_cutoff(
    atomic_numbers: _torch.Tensor,
    charges_mm: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    xyz_mm: _torch.Tensor,
    cell: Optional[_torch.Tensor],
    cutoff: Optional[float],
    switch_width: float,
    preprocess: bool,
    use_switching_function: bool,
    mm_groups: Optional[_torch.Tensor] = None,
) -> Tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """
    Optionally pre-process the coordinates and apply the switching function.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (BATCH, N_QM_ATOMS)
        Atomic numbers of the QM atoms. Padding atoms are indicated using
        a value of zero or less.

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        MM point charges in atomic units.

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        Positions of the QM atoms in Angstrom.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        Positions of the MM atoms in Angstrom.

    cell: Optional[torch.Tensor] (3, 3) or (BATCH, 3, 3)
        The simulation cell vectors in Angstrom.

    cutoff: Optional[float]
        The QM/MM cutoff distance in Angstrom. Required if either
        'preprocess' or 'use_switching_function' is True.

    switch_width: float
        The fraction of the cutoff over which the switching function is
        applied.

    preprocess: bool
        Whether to pre-process the coordinates. See _preprocess_coordinates.

    use_switching_function: bool
        Whether to scale the MM charges using a smooth switching function.

    mm_groups: Optional[torch.Tensor] (BATCH, N_MM_ATOMS)
        The group index of each MM atom, in the range [0, N_MM_ATOMS). If
        given, the cutoff and switching function use the distance from each
        group's centroid rather than from each atom.

    Returns
    -------

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        The positions of the QM atoms.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        The positions of the MM atoms.

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        The MM charges.
    """
    if cell is not None:
        cell = cell.to(dtype=xyz_qm.dtype, device=xyz_qm.device)
        if cell.ndim == 2:
            cell = cell.unsqueeze(0).expand(xyz_qm.shape[0], 3, 3)

    # The distances to the nearest QM atom, shared by the cutoff and switching function.
    min_dist: Optional[_torch.Tensor] = None

    if preprocess:
        if cutoff is None:
            raise ValueError(
                "'cutoff' must be specified when creating the model "
                "in order to use 'preprocess'"
            )
        xyz_qm, xyz_mm, charges_mm, min_dist = _preprocess_coordinates(
            atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, cutoff, mm_groups
        )

    if use_switching_function:
        if cutoff is None:
            raise ValueError(
                "'cutoff' must be specified when creating the model "
                "in order to use 'use_switching_function'"
            )
        charges_mm = _apply_switching_function(
            atomic_numbers,
            charges_mm,
            xyz_qm,
            xyz_mm,
            cutoff,
            switch_width,
            mm_groups,
            cell,
            min_dist,
        )

    return xyz_qm, xyz_mm, charges_mm


def preprocess(
    atomic_numbers: _torch.Tensor,
    charges_mm: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    xyz_mm: _torch.Tensor,
    cell: Optional[_torch.Tensor],
    cutoff: float,
    switch_width: float = 0.2,
    use_switching_function: bool = True,
    mm_groups: Optional[_torch.Tensor] = None,
) -> Tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """
    Pre-process the coordinates and charges, as done by the EMLE models
    when called with 'preprocess=True'.

    This makes the QM region whole, re-images the MM atoms to their minimum
    image position with respect to the QM region centre (both skipped if
    'cell' is None), zeroes the charges of MM atoms further than 'cutoff'
    from the nearest QM atom and, optionally, scales the remaining charges
    with a switching function. All QM atoms passed in, including any link
    atoms, are used for the centre and the cutoff. The result can be passed
    to any EMLE model called with 'preprocess=False' and
    'use_switching_function=False'. This function can be captured in a CUDA
    graph.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (N_QM_ATOMS,) or (BATCH, N_QM_ATOMS)
        Atomic numbers of the QM atoms. Padding atoms are indicated using
        a value of zero or less.

    charges_mm: torch.Tensor (N_MM_ATOMS,) or (BATCH, N_MM_ATOMS)
        MM point charges in atomic units.

    xyz_qm: torch.Tensor (N_QM_ATOMS, 3) or (BATCH, N_QM_ATOMS, 3)
        Positions of the QM atoms in Angstrom.

    xyz_mm: torch.Tensor (N_MM_ATOMS, 3) or (BATCH, N_MM_ATOMS, 3)
        Positions of the MM atoms in Angstrom.

    cell: Optional[torch.Tensor] (3, 3) or (BATCH, 3, 3)
        The simulation cell vectors in Angstrom, or None for non-periodic
        systems.

    cutoff: float
        The QM/MM cutoff distance in Angstrom.

    switch_width: float
        The fraction of 'cutoff' over which the switching function is
        applied, i.e. the switching region is [(1 - switch_width) * cutoff,
        cutoff].

    use_switching_function: bool
        Whether to scale the MM charges using the switching function.

    mm_groups: Optional[torch.Tensor] (N_MM_ATOMS,) or (BATCH, N_MM_ATOMS)
        The group index of each MM atom, e.g. its residue, in the range
        [0, N_MM_ATOMS). If given, whole groups are included or excluded by
        the cutoff, and all of a group's charges are scaled by the switching
        function at the distance of its centroid, so that neutral groups
        remain neutral. Otherwise each atom uses its own distance.

    Returns
    -------

    xyz_qm: torch.Tensor (N_QM_ATOMS, 3) or (BATCH, N_QM_ATOMS, 3)
        The unwrapped positions of the QM atoms.

    xyz_mm: torch.Tensor (N_MM_ATOMS, 3) or (BATCH, N_MM_ATOMS, 3)
        The re-imaged positions of the MM atoms.

    charges_mm: torch.Tensor (N_MM_ATOMS,) or (BATCH, N_MM_ATOMS)
        The MM charges, zeroed beyond the cutoff and optionally scaled by
        the switching function.
    """
    if cutoff <= 0.0:
        raise ValueError("'cutoff' must be greater than zero")
    if not 0.0 < switch_width <= 1.0:
        raise ValueError("'switch_width' must be in the range (0, 1]")

    is_batched = atomic_numbers.ndim == 2
    if not is_batched:
        atomic_numbers = atomic_numbers.unsqueeze(0)
        charges_mm = charges_mm.unsqueeze(0)
        xyz_qm = xyz_qm.unsqueeze(0)
        xyz_mm = xyz_mm.unsqueeze(0)
        if mm_groups is not None:
            mm_groups = mm_groups.unsqueeze(0)

    if mm_groups is not None:
        mm_groups = mm_groups.to(device=xyz_mm.device, dtype=_torch.long)

    xyz_qm, xyz_mm, charges_mm = _apply_cutoff(
        atomic_numbers,
        charges_mm,
        xyz_qm,
        xyz_mm,
        cell,
        cutoff,
        switch_width,
        True,
        use_switching_function,
        mm_groups,
    )
    if _box_too_small(atomic_numbers, xyz_qm, cell, cutoff):
        _warn_box_too_small()

    if not is_batched:
        xyz_qm = xyz_qm.squeeze(0)
        xyz_mm = xyz_mm.squeeze(0)
        charges_mm = charges_mm.squeeze(0)

    return xyz_qm, xyz_mm, charges_mm
