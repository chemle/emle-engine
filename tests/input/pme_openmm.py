"""
Generate the OpenMM reference values for tests/test_pme.py::test_pme_openmm.

The QM/MM energy of point charges, and the forces on the QM atoms, from the
PME of OpenMM (Reference platform), in a rectangular and a triclinic cell.
The QM/MM energy is that of all the charges minus those of the QM and MM
charges alone, which removes the QM-QM and MM-MM terms. Everything is in
atomic units (bohr, Hartree).

Run from the repository root, with OpenMM installed:

    python tests/input/pme_openmm.py

which writes tests/input/pme_openmm.npz.
"""

import numpy as np
import openmm

BOHR_TO_NM = 0.052917721090380
HARTREE_TO_KJ_MOL = 2625.4996394799

# The settings that the test uses for PMEElectrostatics.
CUTOFF = 9.0
TOLERANCE = 1e-6

# Cells (rows) in bohr, the triclinic one in OpenMM's reduced form.
CELLS = {
    "cubic": np.diag([22.0, 24.0, 26.0]),
    "triclinic": np.array([[26.0, 0.0, 0.0], [8.0, 25.0, 0.0], [-9.0, 7.0, 27.0]]),
}


def inputs(cell, rng, n_qm=6, n_mm=300):
    """
    Random MM charges in the cell, slightly charged so that the background
    term contributes, and QM charges around its centre, close enough that
    CUTOFF plus the radius of the QM region is shorter than half the
    smallest perpendicular width of the cell.
    """
    xyz_mm = rng.random((n_mm, 3)) @ cell
    q_mm = rng.standard_normal(n_mm)
    q_mm = q_mm - q_mm.mean() + 0.001
    xyz_qm = cell.sum(0) / 2 + 0.5 * rng.standard_normal((n_qm, 3))
    q_qm = rng.standard_normal(n_qm) + 0.1

    radius = np.linalg.norm(xyz_qm - xyz_qm.mean(0), axis=1).max()
    a, b, c = cell
    areas = [np.linalg.norm(np.cross(*pair)) for pair in [(b, c), (c, a), (a, b)]]
    half_width = 0.5 * abs(np.linalg.det(cell)) / max(areas)
    assert CUTOFF + radius < half_width, "The cell is too small"
    return xyz_qm, xyz_mm, q_qm, q_mm


def reference(cell, xyz_qm, xyz_mm, q_qm, q_mm):
    """
    The QM/MM energy in Hartree, and the forces on the QM atoms in
    Hartree / bohr, from OpenMM.
    """
    n_qm = len(q_qm)
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        *[openmm.Vec3(*row) for row in (cell * BOHR_TO_NM).tolist()]
    )
    force = openmm.NonbondedForce()
    force.setNonbondedMethod(openmm.NonbondedForce.PME)
    force.setCutoffDistance(CUTOFF * BOHR_TO_NM)
    force.setEwaldErrorTolerance(TOLERANCE)
    for q in np.concatenate([q_qm, q_mm]):
        system.addParticle(1.0)
        force.addParticle(q, 1.0, 0.0)
    system.addForce(force)
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(1.0),
        openmm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions((np.concatenate([xyz_qm, xyz_mm]) * BOHR_TO_NM).tolist())

    def energy_and_qm_forces(charges):
        for i, q in enumerate(charges):
            force.setParticleParameters(i, q, 1.0, 0.0)
        force.updateParametersInContext(context)
        state = context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy()._value / HARTREE_TO_KJ_MOL
        forces = state.getForces(asNumpy=True)._value[:n_qm]
        return energy, forces * BOHR_TO_NM / HARTREE_TO_KJ_MOL

    zero_qm, zero_mm = np.zeros_like(q_qm), np.zeros_like(q_mm)
    E_all, F_all = energy_and_qm_forces(np.concatenate([q_qm, q_mm]))
    E_qm, F_qm = energy_and_qm_forces(np.concatenate([q_qm, zero_mm]))
    E_mm, _ = energy_and_qm_forces(np.concatenate([zero_qm, q_mm]))
    return E_all - E_qm - E_mm, F_all - F_qm


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    data = {}
    for name, cell in CELLS.items():
        xyz_qm, xyz_mm, q_qm, q_mm = inputs(cell, rng)
        energy, forces = reference(cell, xyz_qm, xyz_mm, q_qm, q_mm)
        data.update(
            {
                f"{name}_cell": cell,
                f"{name}_xyz_qm": xyz_qm,
                f"{name}_xyz_mm": xyz_mm,
                f"{name}_q_qm": q_qm,
                f"{name}_q_mm": q_mm,
                f"{name}_energy": np.array(energy),
                f"{name}_forces": forces,
            }
        )
    np.savez("tests/input/pme_openmm.npz", **data)
    print(f"OpenMM {openmm.__version__}: wrote tests/input/pme_openmm.npz")
