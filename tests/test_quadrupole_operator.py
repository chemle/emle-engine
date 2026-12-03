"""Tests for the static atomic-quadrupole operator in EMLEBase."""

import numpy as np
import torch

from emle.models._emle_base import EMLEBase


def _static_energy(xyz_qm, xyz_mm, q, charges_mm, mu=None, theta=None):
    A = xyz_qm.shape[0]

    def t(x):
        return None if x is None else torch.tensor(x)[None]

    mesh = EMLEBase._get_mesh_data(
        t(xyz_qm), t(xyz_mm), torch.ones(1, A, dtype=torch.float64),
        torch.ones(1, A, 1, dtype=torch.bool),
    )
    return EMLEBase.get_static_energy(
        t(q), torch.zeros(1, A, dtype=torch.float64), t(charges_mm), mesh,
        t(mu), t(theta),
    ).item()


def _cluster_error(seed, scale):
    """
    Error of the charge+dipole+quadrupole energy against the exact Coulomb
    energy of point-charge clusters, with the MM sites at `scale` times their
    base distance.
    """
    rng = np.random.default_rng(seed)
    A, N, M = 2, 5, 4
    centres = rng.normal(0, 1.0, (A, 3))
    q_i = rng.normal(0, 1.0, (A, N))
    d_i = rng.normal(0, 0.3, (A, N, 3))
    dirs = rng.normal(0, 1.0, (M, 3))
    xyz_mm = 20.0 * scale * dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    charges_mm = rng.normal(0, 0.5, M)

    # Primitive Cartesian moments about each centre.
    q = q_i.sum(1)
    mu = np.einsum("an,anx->ax", q_i, d_i)
    theta = np.einsum("an,anx,any->axy", q_i, d_i, d_i)

    pos = centres[:, None, :] + d_i
    dist = np.linalg.norm(xyz_mm[:, None, None, :] - pos[None], axis=-1)
    exact = np.sum(charges_mm[:, None, None] * q_i[None] / dist)

    return abs(_static_energy(centres, xyz_mm, q, charges_mm, mu, theta) - exact)


def test_quadrupole_matches_point_charge_cluster():
    # With the quadrupole term right, the error is the octupole term (R^-4), so
    # doubling R divides it by 16. Any quadrupole error would leave R^-3 (8).
    for seed in range(4):
        ratio = _cluster_error(seed, 1.0) / _cluster_error(seed, 2.0)
        assert 14.0 < ratio < 19.0, f"seed {seed}: {ratio}"


def test_kernel_invariant_to_trace():
    # The (3 rr rr - r^2 I) / (2 r^5) kernel gives the same energy for a
    # primitive (traced) quadrupole and its detraced counterpart.
    rng = np.random.default_rng(0)
    xyz_qm = rng.normal(0, 1.0, (3, 3))
    xyz_mm = rng.normal(0, 1.0, (6, 3)) + rng.choice([-6, 6], (6, 1))
    q = rng.normal(0, 0.5, 3)
    mu = rng.normal(0, 0.3, (3, 3))
    theta = rng.normal(0, 0.3, (3, 3, 3))
    theta = theta + theta.transpose(0, 2, 1)
    charges_mm = rng.normal(0, 0.5, 6)
    tr = np.trace(theta, axis1=1, axis2=2)
    theta_detr = theta - (tr[:, None, None] / 3.0) * np.eye(3)
    e_raw = _static_energy(xyz_qm, xyz_mm, q, charges_mm, mu, theta)
    e_detr = _static_energy(xyz_qm, xyz_mm, q, charges_mm, mu, theta_detr)
    assert abs(e_raw - e_detr) < 1e-12
