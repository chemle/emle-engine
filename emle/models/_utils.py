# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""Utility functions."""

__author__ = "Lester Hedges"
__email__ = "lester.hedges@gmail.com"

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
        The simulation cell vectors. Rows are the lattice vectors. If None,
        the system is treated as non-periodic and 'delta' is returned
        unchanged.

    Returns
    -------

    torch.Tensor (BATCH, N, 3)
        The displacement vectors re-imaged so that each lies within half
        a cell width of the origin along each lattice direction.
    """
    if cell is None:
        return delta
    # inv_ex avoids a host sync, so the model can be captured in a CUDA graph.
    frac = _torch.matmul(delta, _torch.linalg.inv_ex(cell)[0])
    frac = frac - _torch.round(frac)
    return _torch.matmul(frac, cell)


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
    x = _torch.clamp((r - r_switch) / (cutoff - r_switch), min=0.0, max=1.0)
    return 1.0 - x * x * x * (6.0 * x * x - 15.0 * x + 10.0)


def _qm_mm_distances(
    atomic_numbers: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    xyz_mm: _torch.Tensor,
    cell: Optional[_torch.Tensor],
) -> _torch.Tensor:
    """
    Compute the QM-MM distances, using the minimum image for each pair if
    'cell' is not None.

    Parameters
    ----------

    atomic_numbers: torch.Tensor (BATCH, N_QM_ATOMS)
        Atomic numbers of the QM atoms. Padding atoms are indicated using
        a value of zero or less.

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        Positions of the QM atoms in Angstrom.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        Positions of the MM atoms in Angstrom.

    cell: Optional[torch.Tensor] (BATCH, 3, 3)
        The simulation cell vectors in Angstrom.

    Returns
    -------

    torch.Tensor (BATCH, N_MM_ATOMS, N_QM_ATOMS)
        The distances, set to infinity for padding atoms.
    """
    mask = (atomic_numbers > 0).unsqueeze(1)
    if cell is None:
        dist = _torch.cdist(xyz_mm, xyz_qm)
    else:
        batch_size, n_mm, n_qm = xyz_mm.shape[0], xyz_mm.shape[1], xyz_qm.shape[1]
        delta = xyz_mm.unsqueeze(2) - xyz_qm.unsqueeze(1)
        delta = _minimum_image(delta.reshape(batch_size, n_mm * n_qm, 3), cell)
        dist2 = (delta * delta).sum(-1).reshape(batch_size, n_mm, n_qm)
        # Padding atoms can coincide with MM atoms, giving NaN gradients.
        dist = _torch.where(mask, dist2, 1.0).sqrt()
    return dist.masked_fill(~mask, float("inf"))


def _check_cell(cell: _torch.Tensor, cutoff: float):
    """
    Check that the cell isn't singular and that half its smallest
    perpendicular width exceeds the cutoff, so that the minimum image
    convention is valid.

    Parameters
    ----------

    cell: torch.Tensor (BATCH, 3, 3)
        The simulation cell vectors in Angstrom.

    cutoff: float
        The QM/MM cutoff distance in Angstrom.
    """
    a, b, c = cell[:, 0], cell[:, 1], cell[:, 2]
    areas = _torch.stack(
        (
            _torch.linalg.norm(_torch.linalg.cross(b, c), dim=-1),
            _torch.linalg.norm(_torch.linalg.cross(c, a), dim=-1),
            _torch.linalg.norm(_torch.linalg.cross(a, b), dim=-1),
        )
    )
    half_width = 0.5 * _torch.linalg.det(cell).abs() / areas.max(dim=0).values
    if not bool((_torch.isfinite(half_width) & (half_width > 0.0)).all()):
        raise ValueError("The cell vectors must not be singular")
    if bool((half_width <= cutoff).any()):
        raise ValueError(
            "Half the smallest perpendicular width of the cell must exceed "
            "the cutoff"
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
) -> Tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """
    Pre-process the coordinates.

    This makes whole the QM region, re-images the MM atoms to
    their minimum image position with respect to the QM region centre (both
    skipped if 'cell' is None, i.e. for non-periodic systems), and
    applies a hard distance cutoff, zeroing the charges of MM atoms further
    than 'cutoff' from the nearest QM atom.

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

    Returns
    -------

    xyz_qm: torch.Tensor (BATCH, N_QM_ATOMS, 3)
        The unwrapped positions of the QM atoms.

    xyz_mm: torch.Tensor (BATCH, N_MM_ATOMS, 3)
        The re-imaged positions of the MM atoms.

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        The MM charges, with atoms beyond the cutoff zeroed.
    """
    # Make the QM region whole and find its centre, ignoring padding atoms.
    xyz_qm = _make_whole(xyz_qm, cell)

    qm_mask = (atomic_numbers > 0).unsqueeze(-1).to(dtype=xyz_qm.dtype)
    center = (xyz_qm * qm_mask).sum(dim=1, keepdim=True) / qm_mask.sum(
        dim=1, keepdim=True
    )

    # Re-image the MM atoms with respect to the QM region centre.
    xyz_mm = center + _minimum_image(xyz_mm - center, cell)

    # Find the distance from each MM atom to the nearest QM atom.
    min_dist = _qm_mm_distances(atomic_numbers, xyz_qm, xyz_mm, cell).min(dim=2).values

    # Apply a hard cutoff.
    charges_mm = _torch.where(
        min_dist <= cutoff, charges_mm, _torch.zeros_like(charges_mm)
    )

    return xyz_qm, xyz_mm, charges_mm


def _apply_switching_function(
    atomic_numbers: _torch.Tensor,
    charges_mm: _torch.Tensor,
    xyz_qm: _torch.Tensor,
    xyz_mm: _torch.Tensor,
    cell: Optional[_torch.Tensor],
    cutoff: float,
    switch_width: float,
) -> _torch.Tensor:
    """
    Scale the MM charges using a smooth switching function based on the
    distance to the nearest QM atom.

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
        The simulation cell vectors in Angstrom. If not None, the minimum
        image distances are used.

    cutoff: float
        The QM/MM cutoff distance in Angstrom.

    switch_width: float
        The fraction of the cutoff over which the switching function is
        applied.

    Returns
    -------

    charges_mm: torch.Tensor (BATCH, N_MM_ATOMS)
        The MM charges, scaled by the switching function.
    """
    # Find the distance from each MM atom to the nearest QM atom.
    min_dist = _qm_mm_distances(atomic_numbers, xyz_qm, xyz_mm, cell).min(dim=2).values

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

    if (
        cell is not None
        and cutoff is not None
        and (preprocess or use_switching_function)
    ):
        # Raising needs a host sync, which isn't allowed in a CUDA graph.
        if not _torch.jit.is_scripting():
            if not (cell.is_cuda and _torch.cuda.is_current_stream_capturing()):
                _check_cell(cell, cutoff)
        elif not cell.is_cuda:
            _check_cell(cell, cutoff)

    if preprocess:
        if cutoff is None:
            raise ValueError(
                "'cutoff' must be specified when creating the model "
                "in order to use 'preprocess'"
            )
        xyz_qm, xyz_mm, charges_mm = _preprocess_coordinates(
            atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, cutoff
        )

    if use_switching_function:
        if cutoff is None:
            raise ValueError(
                "'cutoff' must be specified when creating the model "
                "in order to use 'use_switching_function'"
            )
        charges_mm = _apply_switching_function(
            atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, cutoff, switch_width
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
    )

    if not is_batched:
        xyz_qm = xyz_qm.squeeze(0)
        xyz_mm = xyz_mm.squeeze(0)
        charges_mm = charges_mm.squeeze(0)

    return xyz_qm, xyz_mm, charges_mm
