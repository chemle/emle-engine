"""Tests for the periodic QM/MM electrostatics (electrostatics="pme")."""

import math

import numpy
import pytest
import torch

from emle.models import EMLE
from emle.models._pme import PMEElectrostatics

ANGSTROM_TO_BOHR = 1.8897261258369282


def _ewald_reference(xyz_qm, xyz_mm, q_mm, L, beta=0.35, n_images=3, k_max=14):
    """
    Potential, gradient and Hessian of periodic point charges at the QM
    points, by an explicit Ewald sum (no mesh), with tin-foil boundary
    conditions. Charges at a QM point itself (r = 0) are left out of the
    real-space sum, but not their images.
    """
    dtype = xyz_qm.dtype
    V = L.prod()
    rng = torch.arange(-n_images, n_images + 1, dtype=dtype)
    shifts = (
        torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3) * L
    )
    rr = xyz_mm[None, :, None] + shifts[None, None] - xyz_qm[:, None, None]
    r = rr.norm(dim=-1)
    self = r < 1e-9
    r = torch.where(self, torch.ones_like(r), r)
    g = 2 * beta / math.sqrt(math.pi) * torch.exp(-((beta * r) ** 2))
    b0 = torch.erfc(beta * r) / r
    b1 = (b0 + g) / r**2
    b2 = (3 * b1 + 2 * beta**2 * g) / r**2
    q = q_mm[None, :, None] * ~self
    phi = (q * b0).sum((1, 2))
    grad = (q[..., None] * b1[..., None] * rr).sum((1, 2))
    hess = torch.einsum("nms,nmsa,nmsc->nac", q * b2, rr, rr)
    hess = hess - (q * b1).sum((1, 2))[:, None, None] * torch.eye(3, dtype=dtype)

    m = torch.arange(-k_max, k_max + 1, dtype=dtype)
    mm = torch.stack(torch.meshgrid(m, m, m, indexing="ij"), -1).reshape(-1, 3)
    k = 2 * math.pi * mm[(mm != 0).any(1)] / L
    k2 = (k * k).sum(1)
    A = 4 * math.pi / (V * k2) * torch.exp(-k2 / (4 * beta**2))
    phase = torch.einsum("kc,nmc->nkm", k, xyz_qm[:, None] - xyz_mm[None])
    c = (q_mm * torch.cos(phase)).sum(-1)
    s = (q_mm * torch.sin(phase)).sum(-1)
    # The reciprocal sum includes each self term, erf(beta r) / r at r = 0.
    q_self = (q_mm[None, :, None] * self).sum((1, 2))
    phi = phi + (A * c).sum(1) - math.pi * q_mm.sum() / (V * beta**2)
    phi = phi - 2 * beta / math.sqrt(math.pi) * q_self
    eye = torch.eye(3, dtype=dtype)
    hess = hess + 4 * beta**3 / (3 * math.sqrt(math.pi)) * q_self[:, None, None] * eye
    grad = grad - (A[None, :, None] * s[..., None] * k).sum(1)
    hess = hess - torch.einsum("k,nk,ka,kc->nac", A, c, k, k)
    return phi, grad, hess


def _random_box(seed=1, n_qm=6, n_mm=300):
    torch.manual_seed(seed)
    dtype = torch.float64
    L = torch.tensor([22.0, 24.0, 26.0], dtype=dtype)
    xyz_mm = torch.rand(n_mm, 3, dtype=dtype) * L
    q_mm = torch.randn(n_mm, dtype=dtype)
    q_mm = q_mm - q_mm.mean() + 0.001  # slightly charged: background term
    xyz_qm = L / 2 + torch.randn(n_qm, 3, dtype=dtype)
    return L, xyz_qm, xyz_mm, q_mm


def _fields(mesh, xyz_qm, xyz_mm, q_mm, L, **kwargs):
    """The fields, for box lengths L or cell vectors (rows) L."""
    n = xyz_qm.shape[0]
    return mesh(
        xyz_qm[None],
        torch.ones(1, n, dtype=torch.bool),
        torch.full((1, n), 0.4, dtype=xyz_qm.dtype),
        xyz_mm[None],
        q_mm[None],
        (torch.diag(L) if L.ndim == 1 else L)[None],
        **kwargs,
    )


def test_pme_fields():
    """Potential, gradient and Hessian at the QM atoms match an explicit
    Ewald sum."""
    L, xyz_qm, xyz_mm, q_mm = _random_box()
    mesh = PMEElectrostatics(cutoff=9.0, order=6, tolerance=1e-6).double()
    out = _fields(mesh, xyz_qm, xyz_mm, q_mm, L)
    phi = out["phi"][0] - q_mm.sum() * out["background"][0]
    reference = _ewald_reference(xyz_qm, xyz_mm, q_mm, L)
    for value, ref in zip([phi, out["grad"][0], out["hessian"][0]], reference):
        assert (value - ref).abs().max() < 2e-6 * ref.abs().max()


@pytest.mark.parametrize("box", ["cubic", "triclinic"])
def test_pme_openmm(box):
    """
    The QM/MM energy of point charges, and the forces on the QM atoms, match
    the PME of OpenMM, in a rectangular and a triclinic cell. The inputs and
    OpenMM's values are in tests/input/pme_openmm.npz, made with OpenMM 8.6.1
    by tests/input/pme_openmm.py, which describes them.
    """
    data = numpy.load("tests/input/pme_openmm.npz")
    cell, xyz_qm, xyz_mm, q_qm, q_mm, E_ref, F_ref = [
        torch.tensor(data[f"{box}_{name}"])
        for name in ["cell", "xyz_qm", "xyz_mm", "q_qm", "q_mm", "energy", "forces"]
    ]

    mesh = PMEElectrostatics(cutoff=9.0, order=6, tolerance=1e-6).double()
    out = _fields(mesh, xyz_qm, xyz_mm, q_mm, cell)
    background = q_qm.sum() * q_mm.sum() * out["background"][0]
    E = (q_qm * out["phi"][0]).sum() - background
    F = -q_qm[:, None] * out["grad"][0]

    assert abs(E - E_ref) < 1e-7 * abs(E_ref)
    assert (F - F_ref).abs().max() < 1e-5 * F_ref.abs().max()


def test_pme_smeared_fields():
    """The gradient and Hessian on multipoles smeared over the Slater
    valence densities are those of the point charges plus the short-range
    smearing corrections (lambda_n - 1) of the nearest images, also with an
    MM charge right next to a QM atom."""
    from emle.models import EMLEBase

    L, xyz_qm, xyz_mm, q_mm = _random_box()
    xyz_mm = torch.cat(
        [
            xyz_mm,
            xyz_qm[:2]
            + torch.tensor([[0.3, 0.2, -0.1], [-0.6, 0.4, 0.5]], dtype=xyz_qm.dtype),
        ]
    )
    q_mm = torch.cat([q_mm, torch.tensor([0.8, -0.5], dtype=q_mm.dtype)])
    mesh = PMEElectrostatics(cutoff=9.0, order=6, tolerance=1e-6).double()
    out = _fields(mesh, xyz_qm, xyz_mm, q_mm, L, smeared_multipoles=True)

    rr = xyz_mm[None] - xyz_qm[:, None]
    rr = rr - torch.round(rr / L) * L
    r = rr.norm(dim=-1)
    s = torch.full_like(r, 0.4)
    smearing3 = (EMLEBase._get_f1_slater(r, s) - 1.0) / r**3
    smearing5 = 3.0 * (EMLEBase._get_f2_slater(r, s) - 1.0) / r**5
    grad = torch.einsum("m,nm,nma->na", q_mm, smearing3, rr)
    hessian = torch.einsum("m,nm,nma,nmc->nac", q_mm, smearing5, rr, rr)
    hessian = hessian - torch.einsum("m,nm->n", q_mm, smearing3)[
        :, None, None
    ] * torch.eye(3, dtype=r.dtype)

    assert grad.abs().max() > 0.1  # the close charges matter
    assert torch.allclose(out["grad_smeared"][0] - out["grad"][0], grad, atol=1e-10)
    assert torch.allclose(
        out["hessian_smeared"][0] - out["hessian"][0], hessian, atol=1e-10
    )


def test_pme_qm_images_charges():
    """Fields of the periodic images of QM charges match an explicit Ewald
    sum without the central copy, and so does the potential of the images
    of other charges at the QM atoms (mm_charges_qm), on a grid of their
    own."""
    L, xyz_qm, xyz_mm, q_mm = _random_box()
    q_qm = torch.randn(xyz_qm.shape[0], dtype=xyz_qm.dtype)
    q_other = torch.randn(xyz_qm.shape[0], dtype=xyz_qm.dtype)
    mesh = PMEElectrostatics(cutoff=9.0, order=6, tolerance=1e-7).double()
    out = _fields(
        mesh,
        xyz_qm,
        xyz_mm,
        q_mm,
        L,
        qm_charges=q_qm[None],
        mm_charges_qm=q_other[None],
    )
    background = out["background"][0]
    phi = out["phi_img_mm"][0] - q_other.sum() * background
    phi_ref = _ewald_reference(xyz_qm, xyz_qm, q_other, L)[0]
    phi_ref = phi_ref - _central_coulomb(xyz_qm, q_other)
    assert (phi - phi_ref).abs().max() < 5e-6 * phi_ref.abs().max()

    phi = out["phi_img"][0] - q_qm.sum() * background

    phi_ref, grad_ref, hessian_ref = _ewald_reference(xyz_qm, xyz_qm, q_qm, L)
    rr = xyz_qm[None] - xyz_qm[:, None]  # R_j - R_i
    r = rr.norm(dim=-1) + torch.eye(xyz_qm.shape[0], dtype=rr.dtype)
    q = q_qm[None] * (1 - torch.eye(xyz_qm.shape[0], dtype=rr.dtype))
    phi_ref = phi_ref - (q / r).sum(1)
    grad_ref = grad_ref - (q[..., None] * rr / r[..., None] ** 3).sum(1)
    eye = torch.eye(3, dtype=rr.dtype)
    hessian_ref = hessian_ref - (
        q[..., None, None]
        * (
            3 * rr[..., None] * rr[..., None, :] / r[..., None, None] ** 5
            - eye / r[..., None, None] ** 3
        )
    ).sum(1)
    # The image Hessian is a small remainder of the mesh Hessian of each
    # charge's own smooth density, 4 beta^3 / 3 sqrt(pi) ~ 0.03, so its
    # relative error is larger.
    for value, ref, tolerance in zip(
        [phi, out["grad_img"][0], out["hessian_img"][0]],
        [phi_ref, grad_ref, hessian_ref],
        [5e-6, 5e-6, 2e-4],
    ):
        assert (value - ref).abs().max() < tolerance * ref.abs().max()


def _central_coulomb(xyz, q):
    """The potential at each point of the charges q at the other points."""
    eye = torch.eye(xyz.shape[0], dtype=xyz.dtype)
    r = (xyz[None] - xyz[:, None]).norm(dim=-1) + eye
    return (q[None] * (1 - eye) / r).sum(1)


def _image_green(L, beta=0.25, n_images=2, k_max=12):
    """
    G(x, R): potential at x of the periodic images of a unit charge at R,
    without the central copy (and with the neutralising background), by an
    explicit Ewald sum. Smooth everywhere, so it can be differentiated.
    """
    dtype = L.dtype
    V = L.prod()
    n = torch.arange(-n_images, n_images + 1, dtype=dtype)
    shifts = torch.stack(torch.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3)
    shifts = shifts[(shifts != 0).any(1)] * L
    m = torch.arange(-k_max, k_max + 1, dtype=dtype)
    k = torch.stack(torch.meshgrid(m, m, m, indexing="ij"), -1).reshape(-1, 3)
    k = 2 * math.pi * k[(k != 0).any(1)] / L
    k2 = (k * k).sum(1)
    A = 4 * math.pi / (V * k2) * torch.exp(-k2 / (4 * beta**2))
    # erf(beta r) / r = 2 beta / sqrt(pi) sum_n (-beta^2 r^2)^n / (n! (2n + 1))
    series = [
        2
        * beta
        / math.sqrt(math.pi)
        * (-(beta**2)) ** n
        / (math.factorial(n) * (2 * n + 1))
        for n in range(60)
    ]

    def green(z):
        d = z[:3] - z[3:]
        r = (d + shifts).norm(dim=-1)
        real = (torch.erfc(beta * r) / r).sum()
        reciprocal = (A * torch.cos(k @ d)).sum()
        d2 = (d * d).sum()
        central = sum(c * d2**n for n, c in enumerate(series))
        return real + reciprocal - central - math.pi / (V * beta**2)

    return green


def test_pme_qm_images_multipoles():
    """The image energy of QM charges, dipoles and quadrupoles matches an
    explicit Ewald sum: E = 1/2 sum_ij D_i D_j G(R_i, R_j), with D the
    multipole operators q + mu . grad + 1/2 Theta : grad grad."""
    from torch.func import jacfwd

    L, xyz_qm, xyz_mm, q_mm = _random_box(n_qm=2)
    xyz_qm = L / 2 + 0.6 * (xyz_qm - L / 2)
    dtype = xyz_qm.dtype
    q = torch.randn(2, dtype=dtype)
    mu = torch.randn(2, 3, dtype=dtype)
    theta = torch.randn(2, 3, 3, dtype=dtype)
    theta = theta + theta.transpose(-1, -2)
    trace = theta.diagonal(dim1=-2, dim2=-1).sum(-1)
    theta = theta - trace[:, None, None] * torch.eye(3, dtype=dtype) / 3

    mesh = PMEElectrostatics(cutoff=9.0, order=6, tolerance=1e-8).double()
    out = _fields(
        mesh,
        xyz_qm,
        xyz_mm,
        q_mm,
        L,
        qm_charges=q[None],
        qm_dipoles=mu[None],
        qm_quadrupoles=theta[None],
    )
    E = 0.5 * (
        (q * out["phi_img"][0]).sum()
        + (mu * out["grad_img"][0]).sum()
        + 0.5 * (theta * out["hessian_img"][0]).sum()
        - q.sum() ** 2 * out["background"][0]
    )

    # Derivatives of G(x, R) of orders 0 to 4 in z = (x, R).
    derivatives = [_image_green(L)]
    for _ in range(4):
        derivatives.append(jacfwd(derivatives[-1]))
    E_ref = 0.0
    for i in range(2):
        for j in range(2):
            z = torch.cat([xyz_qm[i], xyz_qm[j]])
            D = [derivative(z) for derivative in derivatives]
            for a, field in enumerate([q[i], mu[i], 0.5 * theta[i]]):
                for b, source in enumerate([q[j], mu[j], 0.5 * theta[j]]):
                    block = D[a + b][(slice(0, 3),) * a + (slice(3, 6),) * b]
                    E_ref = (
                        E_ref + 0.5 * (torch.tensordot(field, source, 0) * block).sum()
                    )
    assert abs(E - E_ref) < 1e-6 * abs(E_ref)


def test_pme_rotation():
    """Rotating everything, cell included (so that it is no longer diagonal),
    leaves the fractional coordinates and so the mesh unchanged: phi is
    invariant, and gradients and Hessians, of the MM charges and of the QM
    images, rotate with the system."""
    L, xyz_qm, xyz_mm, q_mm = _random_box(n_qm=3)
    dtype = xyz_qm.dtype
    q = torch.randn(1, 3, dtype=dtype)
    mu = torch.randn(1, 3, 3, dtype=dtype)
    theta = torch.randn(1, 3, 3, 3, dtype=dtype)
    theta = theta + theta.transpose(-1, -2)
    trace = theta.diagonal(dim1=-2, dim2=-1).sum(-1)
    theta = theta - trace[..., None, None] * torch.eye(3, dtype=dtype) / 3
    R = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))[0]

    def fields(R):
        mesh = PMEElectrostatics(cutoff=9.0, order=5).double()
        n = xyz_qm.shape[0]
        return mesh(
            (xyz_qm @ R.T)[None],
            torch.ones(1, n, dtype=torch.bool),
            torch.full((1, n), 0.4, dtype=dtype),
            (xyz_mm @ R.T)[None],
            q_mm[None],
            (torch.diag(L) @ R.T)[None],
            True,
            q,
            mu @ R.T,
            R @ theta @ R.T,
        )

    out, rotated = fields(torch.eye(3, dtype=dtype)), fields(R)
    for name in ["phi", "phi_val", "phi_img"]:
        assert torch.allclose(rotated[name], out[name], rtol=1e-9, atol=1e-12)
    for name in ["grad", "field_damped", "grad_img"]:
        assert torch.allclose(rotated[name], out[name] @ R.T, rtol=1e-9, atol=1e-12)
    for name in ["hessian", "hessian_img"]:
        assert torch.allclose(rotated[name], R @ out[name] @ R.T, rtol=1e-9, atol=1e-12)


def _inputs(dtype=torch.float64):
    z = torch.tensor(numpy.load("tests/input/atomic_numbers.npy"))
    q_mm = torch.tensor(numpy.load("tests/input/charges_mm.npy"), dtype=dtype)
    xyz_qm = torch.tensor(numpy.load("tests/input/xyz_qm.npy"), dtype=dtype)
    xyz_mm = torch.tensor(numpy.load("tests/input/xyz_mm.npy"), dtype=dtype)
    return z, q_mm - q_mm.mean(), xyz_qm, xyz_mm


def test_pme_large_box():
    """In a large box, the periodic energy is the non-periodic one plus the
    tin-foil surface term, (4 pi / 3 V) mu_QM . mu_MM."""
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    L = 120.0
    reference = EMLE(dtype=torch.float64, method="mechanical")
    E_ref = reference(z, q_mm, xyz_qm, xyz_mm)[0]
    model = EMLE(
        dtype=torch.float64,
        method="mechanical",
        electrostatics="pme",
        pme_tolerance=1e-6,
        pme_spacing=0.5,
        pme_order=6,
    )
    E = model(z, q_mm, xyz_qm, xyz_mm, cell=torch.eye(3, dtype=torch.float64) * L)[0]

    s, q_core, q_val, _ = reference._emle_base(
        z[None], xyz_qm[None], torch.zeros(1, dtype=torch.float64)
    )
    mu_qm = ((q_core + q_val)[0, :, None] * xyz_qm).sum(0) * ANGSTROM_TO_BOHR
    mu_mm = (q_mm[:, None] * xyz_mm).sum(0) * ANGSTROM_TO_BOHR
    surface = 4 * math.pi / (3 * (L * ANGSTROM_TO_BOHR) ** 3) * (mu_qm @ mu_mm)
    assert abs((E - E_ref + surface).item()) < 0.05 * abs(surface.item())


def test_pme_static_multipoles():
    """
    With static dipoles and quadrupoles from an external model, the periodic
    energy in a large box is the non-periodic one plus the tin-foil surface
    term, now with the QM dipole moment including the atomic dipoles, and
    a quadrupole gives the same energy traced or traceless.
    """
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    L = 120.0
    cell = torch.eye(3, dtype=torch.float64) * L
    kwargs = dict(dtype=torch.float64, method="mechanical")
    reference = EMLE(**kwargs)
    model = EMLE(
        **kwargs,
        electrostatics="pme",
        pme_tolerance=1e-6,
        pme_spacing=0.5,
        pme_order=6,
    )

    torch.manual_seed(0)
    n = len(z)
    s, q_core, q_val, _ = reference._emle_base(
        z[None], xyz_qm[None], torch.zeros(1, dtype=torch.float64)
    )
    mu = 0.1 * torch.randn(1, n, 3, dtype=torch.float64)
    theta = 0.2 * torch.randn(1, n, 3, 3, dtype=torch.float64)
    theta = theta + theta.transpose(-1, -2)
    params = {
        "s": s,
        "q_core": q_core,
        "q_val": q_val,
        "a_Thole": reference._emle_base.a_Thole,
        "k_Z": reference._emle_base.k_Z,
        "mu": mu,
        "theta": theta,
    }
    inputs = (z[None], q_mm[None], xyz_qm[None], xyz_mm[None])
    E_ref = reference(*inputs, external_params=params)[0]
    E = model(*inputs, cell=cell, external_params=params)[0]

    mu_qm = ((q_core + q_val)[0, :, None] * xyz_qm).sum(0) * ANGSTROM_TO_BOHR
    mu_qm = mu_qm + mu[0].sum(0)
    mu_mm = (q_mm[:, None] * xyz_mm).sum(0) * ANGSTROM_TO_BOHR
    surface = 4 * math.pi / (3 * (L * ANGSTROM_TO_BOHR) ** 3) * (mu_qm @ mu_mm)
    assert abs((E - E_ref + surface).item()) < 0.05 * abs(surface.item())

    trace = theta.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    traceless = theta - trace * torch.eye(3, dtype=torch.float64) / 3
    E_traceless = model(
        *inputs, cell=cell, external_params=dict(params, theta=traceless)
    )[0]
    assert torch.allclose(E, E_traceless)


def _external_params(model, z, xyz_qm, seed=0):
    """EMLE parameters with random static dipoles and quadrupoles."""
    torch.manual_seed(seed)
    n = len(z)
    s, q_core, q_val, _ = model._emle_base(
        z[None], xyz_qm[None], torch.zeros(1, dtype=torch.float64)
    )
    theta = 0.2 * torch.randn(1, n, 3, 3, dtype=torch.float64)
    return {
        "s": s,
        "q_core": q_core,
        "q_val": q_val,
        "a_Thole": model._emle_base.a_Thole,
        "k_Z": model._emle_base.k_Z,
        "mu": 0.1 * torch.randn(1, n, 3, dtype=torch.float64),
        "theta": theta + theta.transpose(-1, -2),
    }


def test_pme_smeared_multipoles():
    """
    Smearing the static multipoles changes only short-range interactions,
    so in a large box it changes the periodic energy as much as the
    non-periodic one, and the forces with smeared quadrupoles match finite
    differences.
    """
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    kwargs = dict(dtype=torch.float64, method="mechanical")
    pme = dict(electrostatics="pme", pme_tolerance=1e-6, pme_order=6)
    params = _external_params(EMLE(**kwargs), z, xyz_qm)
    inputs = (z[None], q_mm[None], xyz_qm[None], xyz_mm[None])

    def smearing(cell, **options):
        point, smeared = [
            EMLE(**kwargs, **options, smeared_multipoles=smear)(
                *inputs, cell=cell, external_params=params
            )[0]
            for smear in [False, True]
        ]
        return smeared - point

    cell = torch.eye(3, dtype=torch.float64) * 120.0
    reference = smearing(None)
    assert abs(reference.item()) > 1e-5
    # The trace of the smeared quadrupoles picks up the mesh error in the
    # trace of the Hessian, about 1e-8 here.
    assert torch.allclose(smearing(cell, **pme), reference, rtol=0.0, atol=3e-8)

    cell = torch.eye(3, dtype=torch.float64) * 30.0
    model = EMLE(**kwargs, **pme, pme_cutoff=9.0, smeared_multipoles=True)
    a = xyz_qm.clone().requires_grad_()
    E = model(
        z[None], q_mm[None], a[None], xyz_mm[None], cell=cell, external_params=params
    ).sum()
    (g,) = torch.autograd.grad(E, a)

    def energy(x):
        return model(
            z[None],
            q_mm[None],
            x[None],
            xyz_mm[None],
            cell=cell,
            external_params=params,
        ).sum()

    h = 1e-5
    plus, minus = xyz_qm.clone(), xyz_qm.clone()
    plus[2, 0] += h
    minus[2, 0] -= h
    fd = (energy(plus) - energy(minus)) / (2 * h)
    assert torch.isclose(g[2, 0], fd, rtol=1e-6, atol=1e-10)


def test_pme_order_quadrupoles():
    """The default order is 4, and quadrupoles with an order below 5 give a
    warning, once."""
    import warnings

    z, q_mm, xyz_qm, xyz_mm = _inputs()
    cell = torch.eye(3, dtype=torch.float64) * 30.0
    model = EMLE(dtype=torch.float64, electrostatics="pme", pme_cutoff=9.0)
    assert model._pme_order == 4
    params = _external_params(model, z, xyz_qm)
    inputs = (z[None], q_mm[None], xyz_qm[None], xyz_mm[None])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model(*inputs, cell=cell, external_params=dict(params, theta=None))
    with pytest.warns(UserWarning, match="pme_order"):
        model(*inputs, cell=cell, external_params=params)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model(*inputs, cell=cell, external_params=params)


def _require_fused_ops(device):
    """Build the fused operators, and skip if the CUDA kernels are needed but
    there is no CUDA toolkit."""
    from emle._ops import load_ops

    if not load_ops() and device == "cuda":
        pytest.skip("fused CUDA operators need a CUDA toolkit")


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_pme_fused_ops(device, dtype):
    """
    With the fused operators, which spread the MM charges on the grid, the
    energies and forces of a scripted model are those without, in a
    triclinic cell, with the QM images, mm_charges_qm and a batch of two.
    """
    _require_fused_ops(device)
    z, q_mm, xyz_qm, xyz_mm = _inputs(dtype)
    cell = torch.tensor(
        [[30.0, 0.0, 0.0], [9.0, 29.0, 0.0], [-8.0, 7.0, 31.0]], dtype=dtype
    )
    q_qm = torch.linspace(-0.3, 0.2, len(z), dtype=dtype)
    inputs = [z, q_mm, xyz_qm, xyz_mm, cell, q_qm]
    z, q_mm, xyz_qm, xyz_mm, cell, q_qm = [
        torch.stack([x, x]).to(device) for x in inputs
    ]
    xyz_mm[1] += 0.5
    results = []
    for fused in [False, True]:
        model = EMLE(
            device=torch.device(device),
            dtype=dtype,
            electrostatics="pme",
            pme_cutoff=9.0,
            qm_images=True,
            use_fused_ops=fused,
        )
        if fused:
            model = torch.jit.script(model)
        xq = xyz_qm.clone().requires_grad_()
        xm = xyz_mm.clone().requires_grad_()
        E = model(z, q_mm, xq, xm, cell=cell, mm_charges_qm=q_qm)
        results.append((E,) + torch.autograd.grad(E.sum(), (xq, xm)))
    rtol = 1e-10 if dtype == torch.float64 else 1e-4
    for a, b in zip(*results):
        assert torch.allclose(a, b, rtol=rtol, atol=rtol * b.abs().max().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_fused_ops", [False, True])
def test_pme_cuda_graph(use_fused_ops):
    """The energy and forces captured in a CUDA graph, replayed for new
    positions, are those of the eager model, and replayed for a cell that
    has become too small, NaN."""
    if use_fused_ops:
        _require_fused_ops("cuda")
    device = torch.device("cuda")
    z, q_mm, xyz_qm, xyz_mm = [x.to(device) for x in _inputs(torch.float32)]
    cell = torch.eye(3, device=device) * 30.0
    model = EMLE(
        device=device,
        dense_aev=not use_fused_ops,
        use_fused_ops=use_fused_ops,
        electrostatics="pme",
        pme_cutoff=9.0,
    )
    xq = xyz_qm.clone().requires_grad_()
    xm = xyz_mm.clone().requires_grad_()

    def step():
        E = model(z, q_mm, xq, xm, cell=cell).sum()
        return (E,) + torch.autograd.grad(E, (xq, xm))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = step()

    torch.manual_seed(0)
    new_qm = xyz_qm + 0.05 * torch.randn_like(xyz_qm)
    new_mm = xyz_mm + 0.05 * torch.randn_like(xyz_mm)
    with torch.no_grad():
        xq.copy_(new_qm)
        xm.copy_(new_mm)
    graph.replay()
    replayed = [x.clone() for x in outputs]

    xq = new_qm.clone().requires_grad_()
    xm = new_mm.clone().requires_grad_()
    for a, b in zip(replayed, step()):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6)

    with torch.no_grad():
        cell.mul_(20.0 / 30.0)
    graph.replay()
    assert all(torch.isnan(x).all() for x in outputs)
    assert model.pme_overflow


@pytest.mark.parametrize("qm_images", [False, True])
def test_pme_forces(qm_images):
    """Forces on the QM and MM atoms (induced energy included) match finite
    differences, and the scripted model gives the same energies."""
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    cell = torch.eye(3, dtype=torch.float64) * 30.0
    model = EMLE(
        dtype=torch.float64, electrostatics="pme", pme_cutoff=9.0, qm_images=qm_images
    )
    a = xyz_qm.clone().requires_grad_()
    b = xyz_mm.clone().requires_grad_()
    E = model(z, q_mm, a, b, cell=cell)
    ga, gb = torch.autograd.grad(E.sum(), (a, b))

    def energy(xq, xm):
        return model(z, q_mm, xq, xm, cell=cell).sum()

    h = 1e-5
    for x, g, index, is_qm in [
        (xyz_qm, ga, (3, 1), True),
        (xyz_mm, gb, (10, 2), False),
    ]:
        plus, minus = x.clone(), x.clone()
        plus[index] += h
        minus[index] -= h
        if is_qm:
            fd = (energy(plus, xyz_mm) - energy(minus, xyz_mm)) / (2 * h)
        else:
            fd = (energy(xyz_qm, plus) - energy(xyz_qm, minus)) / (2 * h)
        assert torch.isclose(g[index], fd, rtol=1e-6, atol=1e-10)

    scripted = torch.jit.script(
        EMLE(
            dtype=torch.float64,
            electrostatics="pme",
            pme_cutoff=9.0,
            qm_images=qm_images,
        )
    )
    assert torch.allclose(scripted(z, q_mm, xyz_qm, xyz_mm, cell=cell), E)


def test_pme_requires_cell():
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    with pytest.raises(Exception):
        EMLE(dtype=torch.float64, electrostatics="pme")(z, q_mm, xyz_qm, xyz_mm)
    with pytest.raises(ValueError):
        EMLE(electrostatics="ewald")
    with pytest.raises(ValueError):
        EMLE(qm_images=True)


def _no_sync(monkeypatch):
    """Run the PME sum as inside a CUDA graph, without host syncs, so that
    its grid and capacity stay fixed once set."""
    import emle.models._pme as pme_module

    monkeypatch.setattr(pme_module, "_can_sync", lambda x: False)


def test_pme_capacity(monkeypatch):
    """
    The capacity of the real-space sum is all MM atoms for a small system,
    and otherwise twice the number within the cutoff. It grows when more
    MM atoms come within the cutoff than on the first call, including when
    none were, and a call with fewer MM atoms than the capacity works.
    Without host syncs it stays fixed: pme_overflow is then True, the
    energies are NaN, and reset_pme recovers.
    """
    import emle.models._pme as pme_module

    z, q_mm, xyz_qm, xyz_mm = _inputs()
    cell = torch.eye(3, dtype=torch.float64) * 30.0
    kwargs = dict(dtype=torch.float64, electrostatics="pme", pme_cutoff=9.0)
    model = EMLE(**kwargs)
    model(z, q_mm, xyz_qm, xyz_mm, cell=cell)
    assert model._pme._capacity == len(q_mm)

    # Below, the capacity is set from the number within the cutoff, as for a
    # large system (with a shorter cutoff here, which not all are within).
    monkeypatch.setattr(pme_module, "_ALL_MM_ATOMS", 0)
    model = EMLE(**{**kwargs, "pme_cutoff": 5.0})
    model(z, q_mm, xyz_qm, xyz_mm, cell=cell)
    distance = torch.cdist(xyz_mm, xyz_qm).min(1).values
    count = int((distance < 5.0).sum())
    assert model._pme._capacity == 2 * count < len(q_mm)

    inputs = (z, q_mm, xyz_qm, xyz_mm)
    fresh = EMLE(**kwargs)(*inputs, cell=cell)

    def assert_fresh(E):
        assert torch.allclose(E, fresh, rtol=1e-10, atol=0.0)

    model = EMLE(**kwargs)
    model(z, q_mm[:50], xyz_qm, xyz_mm[:50], cell=cell)
    first = model._pme._capacity
    assert_fresh(model(*inputs, cell=cell))
    assert model._pme._capacity > first
    assert not model.pme_overflow

    E = model(z, q_mm[:50], xyz_qm, xyz_mm[:50], cell=cell)
    reference = EMLE(**kwargs)(z, q_mm[:50], xyz_qm, xyz_mm[:50], cell=cell)
    assert torch.allclose(E, reference, rtol=1e-10, atol=0.0)

    # A single MM atom, 14 Angstrom from the QM centre, so further than the
    # cutoff from every QM atom.
    model = EMLE(**kwargs)
    far = xyz_qm.mean(0) + torch.tensor([14.0, 0.0, 0.0], dtype=torch.float64)
    model(z, q_mm[:1], xyz_qm, far[None], cell=cell)
    assert model._pme._capacity == 1
    assert_fresh(model(*inputs, cell=cell))

    # Without host syncs, the capacity set by the first call is kept.
    model = EMLE(**kwargs)
    model(z, q_mm[:50], xyz_qm, xyz_mm[:50], cell=cell)
    _no_sync(monkeypatch)
    E = model(*inputs, cell=cell)
    assert model.pme_overflow
    assert torch.isnan(E).all()
    monkeypatch.undo()
    monkeypatch.setattr(pme_module, "_ALL_MM_ATOMS", 0)
    model.reset_pme()
    assert model._pme._capacity == 0
    assert not model.pme_overflow
    assert_fresh(model(*inputs, cell=cell))


def test_pme_state(monkeypatch):
    """
    pme_state records, without host syncs, the most MM atoms within the
    cutoff and whether the cell has needed a finer grid, so that a caller
    can grow the capacity before it overflows, and reset_pme clears them.
    """
    import emle.models._pme as pme_module

    z, q_mm, xyz_qm, xyz_mm = _inputs()
    cell = torch.eye(3, dtype=torch.float64) * 30.0
    kwargs = dict(dtype=torch.float64, electrostatics="pme", pme_cutoff=9.0)
    inputs = (z, q_mm, xyz_qm, xyz_mm)
    distance = torch.cdist(xyz_mm, xyz_qm).min(1).values
    count = int((distance < 9.0).sum())
    count_50 = int((distance[:50] < 9.0).sum())
    assert count_50 < count

    # The capacity is set from the number within the cutoff, as for a large
    # system.
    monkeypatch.setattr(pme_module, "_ALL_MM_ATOMS", 0)
    shape_keys = ["grid_a", "grid_b", "grid_c", "capacity"]
    model = EMLE(**kwargs)
    model(z, q_mm[:50], xyz_qm, xyz_mm[:50], cell=cell)
    state = model.pme_state()
    assert [state[key] for key in ["grid_a", "grid_b", "grid_c"]] == model._pme._grid
    assert state["capacity"] == model._pme._capacity
    assert model.pme_shapes() == {key: state[key] for key in shape_keys}
    assert state["max_within"] == count_50
    assert state["grid_too_coarse"] == state["overflow"] == 0

    # Without host syncs, more MM atoms within the cutoff are recorded, and a
    # caller that sees it grows the capacity.
    _no_sync(monkeypatch)
    model(*inputs, cell=cell)
    state = model.pme_state()
    assert state["max_within"] == count > state["capacity"]
    model.reset_pme(math.ceil(1.25 * state["max_within"]))
    assert model.pme_state()["max_within"] == 0
    monkeypatch.setattr(pme_module, "_can_sync", lambda x: True)
    model(*inputs, cell=cell)
    _no_sync(monkeypatch)
    model(*inputs, cell=cell)
    state = model.pme_state()
    assert state["capacity"] == math.ceil(1.25 * count)
    assert model.pme_shapes() == {key: state[key] for key in shape_keys}
    assert state["max_within"] == count and state["overflow"] == 0

    # A cell that has grown to need a finer grid is recorded, and the
    # energies stay finite.
    E = model(*inputs, cell=torch.eye(3, dtype=torch.float64) * 45.0)
    state = model.pme_state()
    assert state["grid_too_coarse"] == 1 and state["overflow"] == 0
    assert torch.isfinite(E).all()
    model.reset_pme()
    assert model.pme_state()["grid_too_coarse"] == 0


GRID_BUFFERS = ["_grid_size", "_m0", "_m1", "_m2", "_inverse_moduli"]


def test_pme_grid():
    """The grid grows when the cell needs a finer one than on the first
    call, but does not shrink, and is set in place if its size is
    unchanged."""
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    kwargs = dict(dtype=torch.float64, electrostatics="pme", pme_cutoff=6.0)
    inputs = (z, q_mm, xyz_qm, xyz_mm)
    small = torch.eye(3, dtype=torch.float64) * 25.0
    large = torch.eye(3, dtype=torch.float64) * 60.0

    model = EMLE(**kwargs)
    E_small = model(*inputs, cell=small)
    grid = list(model._pme._grid)
    E_large = model(*inputs, cell=large)
    assert all(a > b for a, b in zip(model._pme._grid, grid))
    reference = EMLE(**kwargs)(*inputs, cell=large)
    assert torch.allclose(E_large, reference, rtol=1e-10, atol=0.0)

    # Back in the small cell, the finer grid is kept, and the energy is
    # within the mesh error of the first.
    assert torch.allclose(model(*inputs, cell=small), E_small, rtol=1e-4, atol=0.0)

    model.reset_pme()
    assert torch.allclose(model(*inputs, cell=small), E_small, rtol=1e-10, atol=0.0)

    # A grid of the same size is set in place, so that CUDA graphs captured
    # with it (for example by another context sharing the model) stay valid.
    buffers = {name: getattr(model._pme, name).data_ptr() for name in GRID_BUFFERS}
    model.reset_pme()
    model(*inputs, cell=small)
    assert buffers == {
        name: getattr(model._pme, name).data_ptr() for name in GRID_BUFFERS
    }


def test_pme_reset_scripted():
    """The grid and capacity are saved with a scripted model that has been
    called, and reset_pme clears them."""
    import io

    z, q_mm, xyz_qm, xyz_mm = _inputs()
    cell = torch.eye(3, dtype=torch.float64) * 30.0
    model = torch.jit.script(
        EMLE(dtype=torch.float64, electrostatics="pme", pme_cutoff=9.0)
    )
    E = model(z, q_mm, xyz_qm, xyz_mm, cell=cell)

    buffer = io.BytesIO()
    torch.jit.save(model, buffer)
    buffer.seek(0)
    loaded = torch.jit.load(buffer)
    assert loaded._pme._capacity == model._pme._capacity > 0
    assert loaded.pme_state() == model.pme_state()
    assert loaded.pme_shapes() == model.pme_shapes()
    loaded.reset_pme()
    assert loaded._pme._capacity == 0
    assert loaded._pme._grid == [0, 0, 0]
    assert torch.allclose(loaded(z, q_mm, xyz_qm, xyz_mm, cell=cell), E)


@pytest.mark.parametrize("qm_images", [False, True])
def test_pme_small_box(qm_images):
    """A cell too small for pme_cutoff and the QM region (radius 4.5
    Angstrom) is an error, with or without the QM images."""
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    cell = torch.eye(3, dtype=torch.float64) * 20.0
    kwargs = dict(dtype=torch.float64, electrostatics="pme", qm_images=qm_images)
    with pytest.raises(ValueError, match="pme_cutoff"):
        EMLE(**kwargs, pme_cutoff=6.0)(z, q_mm, xyz_qm, xyz_mm, cell=cell)
    EMLE(**kwargs, pme_cutoff=5.0)(z, q_mm, xyz_qm, xyz_mm, cell=cell)


def test_pme_small_box_no_sync(monkeypatch):
    """Without host syncs, a cell that has become too small sets
    pme_overflow and makes the energies and forces NaN, until reset_pme."""
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    model = EMLE(dtype=torch.float64, electrostatics="pme", pme_cutoff=6.0)
    model(z, q_mm, xyz_qm, xyz_mm, cell=torch.eye(3, dtype=torch.float64) * 30.0)
    _no_sync(monkeypatch)
    xyz_qm = xyz_qm.clone().requires_grad_(True)
    E = model(z, q_mm, xyz_qm, xyz_mm, cell=torch.eye(3, dtype=torch.float64) * 20.0)
    (force,) = torch.autograd.grad(E.sum(), xyz_qm)
    assert model.pme_overflow
    assert torch.isnan(E).all() and torch.isnan(force).all()
    monkeypatch.undo()
    model.reset_pme()
    with pytest.raises(ValueError, match="pme_cutoff"):
        model(z, q_mm, xyz_qm, xyz_mm, cell=torch.eye(3, dtype=torch.float64) * 20.0)


def test_pme_options():
    """Options that "pme" does not use are errors, and so is mm_charges_qm
    without "pme"."""
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    cell = torch.eye(3, dtype=torch.float64) * 30.0
    with pytest.raises(ValueError, match="pme_cutoff"):
        EMLE(dtype=torch.float64, electrostatics="pme", cutoff=12.0)
    model = EMLE(dtype=torch.float64, electrostatics="pme", pme_cutoff=9.0)
    with pytest.raises(ValueError, match="cutoff"):
        model.set_cutoff(12.0)
    for option in ["preprocess", "use_switching_function"]:
        with pytest.raises(ValueError, match=option):
            model(z, q_mm, xyz_qm, xyz_mm, cell=cell, **{option: True})
    with pytest.raises(ValueError, match="mm_charges_qm"):
        EMLE(dtype=torch.float64)(
            z, q_mm, xyz_qm, xyz_mm, mm_charges_qm=torch.zeros_like(xyz_qm[:, 0])
        )


def test_pme_batch_triclinic():
    """
    A batch of two systems, in a cubic cell and in a rhombic dodecahedron
    with the same vector lengths (so the same grid), gives the energies of
    each alone, the energy in the triclinic cell is invariant to rotating
    everything, and float32 agrees with float64.
    """
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    dtype = torch.float64
    d = 32.0
    cubic = torch.eye(3, dtype=dtype) * d
    dodecahedron = torch.tensor(
        [[d, 0.0, 0.0], [0.0, d, 0.0], [0.5 * d, 0.5 * d, 0.5 * math.sqrt(2.0) * d]],
        dtype=dtype,
    )
    torch.manual_seed(1)
    xyz_qm_2 = xyz_qm + 0.1 * torch.randn_like(xyz_qm)
    xyz_mm_2 = xyz_mm + 0.1 * torch.randn_like(xyz_mm)
    kwargs = dict(electrostatics="pme", pme_cutoff=6.0)

    batch = EMLE(dtype=dtype, **kwargs)(
        torch.stack([z, z]),
        torch.stack([q_mm, q_mm]),
        torch.stack([xyz_qm, xyz_qm_2]),
        torch.stack([xyz_mm, xyz_mm_2]),
        cell=torch.stack([cubic, dodecahedron]),
    )
    singles = torch.cat(
        [
            EMLE(dtype=dtype, **kwargs)(z, q_mm, xq, xm, cell=cell)
            for xq, xm, cell in [
                (xyz_qm, xyz_mm, cubic),
                (xyz_qm_2, xyz_mm_2, dodecahedron),
            ]
        ],
        dim=1,
    )
    assert torch.allclose(batch, singles, rtol=1e-10, atol=0.0)

    R = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))[0]
    rotated = EMLE(dtype=dtype, **kwargs)(
        z, q_mm, xyz_qm_2 @ R.T, xyz_mm_2 @ R.T, cell=dodecahedron @ R.T
    )
    assert torch.allclose(rotated, singles[:, 1:], rtol=1e-8, atol=0.0)

    single = EMLE(dtype=torch.float32, **kwargs)(
        z,
        q_mm.float(),
        xyz_qm_2.float(),
        xyz_mm_2.float(),
        cell=dodecahedron.float(),
    )
    assert torch.allclose(single.double(), singles[:, 1:], rtol=0.0, atol=2e-6)


def _neutral_dipole_free(q, xyz):
    """The charges q, minimally changed to have no net charge or dipole."""
    X = torch.cat([torch.ones_like(q)[:, None], xyz], 1)
    return q - X @ torch.linalg.lstsq(X, q[:, None]).solution[:, 0]


def test_pme_large_box_induced():
    """
    For MM charges with no net charge or dipole, there is no surface term,
    so in a large box the static and induced energies of the default
    (electrostatic) model match those of the non-periodic model, which
    checks the damped field and the induction against the cutoff code.
    The images contribute through the MM quadrupole, which falls off as
    1 / L^5.
    """
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    q_mm = _neutral_dipole_free(q_mm, xyz_mm)
    E_ref = EMLE(dtype=torch.float64)(z, q_mm, xyz_qm, xyz_mm)
    model = EMLE(
        dtype=torch.float64,
        electrostatics="pme",
        pme_tolerance=1e-6,
        pme_spacing=0.5,
        pme_order=6,
    )
    E = model(z, q_mm, xyz_qm, xyz_mm, cell=torch.eye(3, dtype=torch.float64) * 120.0)
    assert abs(E_ref[1].item()) > 1e-3
    assert torch.allclose(E, E_ref, rtol=5e-5, atol=0.0)


def test_pme_mm_charges_qm():
    """
    mm_charges_qm subtracts the Coulomb energy of the MM charges of the QM
    atoms with every image of the MM charges: in a large box, the
    non-periodic one (no surface term, as above). It is the static energy
    of method="mm" with those charges, forces included, and leaves the
    induced energy unchanged.
    """
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    q_mm = _neutral_dipole_free(q_mm, xyz_mm)
    torch.manual_seed(0)
    q_qm = 0.3 * torch.randn(len(z), dtype=torch.float64)
    q_qm = q_qm - q_qm.mean()
    cell = torch.eye(3, dtype=torch.float64) * 120.0
    kwargs = dict(
        dtype=torch.float64,
        electrostatics="pme",
        pme_tolerance=1e-6,
        pme_spacing=0.5,
        pme_order=6,
    )
    model = EMLE(**kwargs)
    xm = xyz_mm.clone().requires_grad_()
    E = model(z, q_mm, xyz_qm, xm, cell=cell)
    E_sub = model(z, q_mm, xyz_qm, xm, cell=cell, mm_charges_qm=q_qm)
    difference = E - E_sub
    assert difference[1] == 0.0

    r = (xyz_qm[:, None] - xyz_mm[None]).norm(dim=-1) * ANGSTROM_TO_BOHR
    coulomb = (q_qm[:, None] * q_mm[None] / r).sum()
    assert abs((difference[0] - coulomb).item()) < 5e-5 * abs(coulomb.item())

    mm = EMLE(method="mm", mm_charges=q_qm.numpy(), **kwargs)
    E_mm = mm(z, q_mm, xyz_qm, xm, cell=cell)[0]
    assert torch.allclose(difference[0], E_mm, rtol=1e-12, atol=0.0)
    (g,) = torch.autograd.grad(difference[0].sum(), xm)
    (g_mm,) = torch.autograd.grad(E_mm.sum(), xm)
    assert torch.allclose(g, g_mm, rtol=1e-10, atol=1e-14)


def test_pme_mm_charges_qm_images():
    """
    With qm_images, mm_charges_qm also subtracts the energy of those charges
    with their own periodic images, as an explicit Ewald sum gives it, and
    its forces, for a charged QM region.
    """
    z, q_mm, xyz_qm, xyz_mm = _inputs()
    torch.manual_seed(0)
    q_qm = 0.3 * torch.randn(len(z), dtype=torch.float64)
    q_qm = q_qm - q_qm.mean() - 1.0 / len(z)
    cell = torch.eye(3, dtype=torch.float64) * 30.0
    kwargs = dict(
        dtype=torch.float64,
        electrostatics="pme",
        pme_cutoff=9.0,
        pme_tolerance=1e-7,
        pme_order=6,
    )

    def subtracted(xyz, qm_images):
        model = EMLE(qm_images=qm_images, **kwargs)
        E = model(z, q_mm, xyz, xyz_mm, cell=cell)
        return E - model(z, q_mm, xyz, xyz_mm, cell=cell, mm_charges_qm=q_qm)

    def image_energy(xyz):
        """The subtracted energy of the charges with their own images."""
        return (subtracted(xyz, True) - subtracted(xyz, False))[0]

    x = (xyz_qm * ANGSTROM_TO_BOHR).double()
    L = torch.full((3,), 30.0 * ANGSTROM_TO_BOHR, dtype=torch.float64)
    phi = _ewald_reference(x, x, q_qm, L, beta=0.15, n_images=1)[0]
    reference = 0.5 * (q_qm * (phi - _central_coulomb(x, q_qm))).sum()
    xyz = xyz_qm.clone().requires_grad_()
    E = image_energy(xyz)
    assert abs((E - reference).item()) < 1e-6 * abs(reference.item())
    assert (subtracted(xyz_qm, True) - subtracted(xyz_qm, False))[1] == 0.0

    (grad,) = torch.autograd.grad(E.sum(), xyz)
    h = 1e-4
    shift = torch.zeros_like(xyz_qm)
    shift[0, 0] = h
    numerical = (image_energy(xyz_qm + shift) - image_energy(xyz_qm - shift)) / (2 * h)
    assert abs((grad[0, 0] - numerical).item()) < 1e-6


def test_pme_ani2x():
    """
    ANI2xEMLE passes the cell and mm_charges_qm to EMLE with "pme": in a
    large box it gives the non-periodic energies for MM charges with no
    net charge or dipole, and mm_charges_qm subtracts what it does for EMLE.
    """
    from emle.models import ANI2xEMLE

    z, q_mm, xyz_qm, xyz_mm = _inputs()
    q_mm = _neutral_dipole_free(q_mm, xyz_mm)
    cell = torch.eye(3, dtype=torch.float64) * 120.0
    pme = dict(electrostatics="pme", pme_tolerance=1e-6, pme_spacing=0.5, pme_order=6)
    reference = ANI2xEMLE(dtype=torch.float64)(z, q_mm, xyz_qm, xyz_mm)
    model = ANI2xEMLE(dtype=torch.float64, **pme)
    E = model(z, q_mm, xyz_qm, xyz_mm, cell=cell)
    assert torch.allclose(E, reference, rtol=5e-5, atol=0.0)

    with pytest.raises(ValueError, match="pme_cutoff"):
        ANI2xEMLE(dtype=torch.float64, cutoff=12.0, **pme)
    with pytest.raises(ValueError, match="preprocess"):
        model(z, q_mm, xyz_qm, xyz_mm, cell=cell, preprocess=True)

    q_qm = torch.linspace(-0.3, 0.3, len(z), dtype=torch.float64)
    E_sub = model(z, q_mm, xyz_qm, xyz_mm, cell=cell, mm_charges_qm=q_qm)
    emle = EMLE(dtype=torch.float64, **pme)
    E_emle = emle(z, q_mm, xyz_qm, xyz_mm, cell=cell)
    E_emle_sub = emle(z, q_mm, xyz_qm, xyz_mm, cell=cell, mm_charges_qm=q_qm)
    assert (E - E_sub)[0] == 0.0
    assert torch.allclose((E - E_sub)[1:], E_emle - E_emle_sub, rtol=1e-10, atol=0.0)
    assert model.pme_state() == emle.pme_state()
    assert model.pme_shapes() == emle.pme_shapes()
    assert ANI2xEMLE(dtype=torch.float64).pme_state() == {}
    assert ANI2xEMLE(dtype=torch.float64).pme_shapes() == {}
