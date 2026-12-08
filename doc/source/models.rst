.. _ref-models-guide:

Models
======

The :ref:`emle.models <ref-models>` module contains the PyTorch models used by
``emle-engine``. ``EMLE`` computes the static and induced embedding energies.
``ANI2xEMLE``, ``MACEEMLE``, ``MACEEMLEJoint`` and ``DeePMDEMLE`` also compute
the in vacuo energy of the QM region. The models are used by the calculation
server and the OpenMM interface, but they can also be used directly. All of
them can be compiled with TorchScript.

.. code-block:: python

    import torch
    from emle.models import ANI2xEMLE

    model = ANI2xEMLE(device=torch.device("cuda"))

    # Positions in Angstrom and MM charges in units of the electron charge.
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)

The composite models return the in vacuo, static and induced energy
components in Hartree, with shape (3,), or (3, BATCH) for batched inputs.
``EMLE`` returns only the static and induced components. Forces are obtained
with ``torch.autograd``.

Cutoff and switching function
-----------------------------

The models can apply a QM/MM cutoff themselves. Set ``cutoff`` (in Angstrom)
when creating the model, and pass ``preprocess=True`` when calling it:

.. code-block:: python

    model = ANI2xEMLE(cutoff=12.0, switch_width=0.2)

    energy = model(
        atomic_numbers,
        charges_mm,
        xyz_qm,
        xyz_mm,
        cell=cell,
        preprocess=True,
        use_switching_function=True,
    )

The pre-processing makes the QM region whole, re-images the MM atoms about
the centre of the QM region, and zeroes the charges of MM atoms further than
``cutoff`` from the nearest QM atom. The same coordinates are used by the in
vacuo and embedding models. With ``use_switching_function=True``, the
remaining MM charges are also scaled smoothly to zero over the last
``switch_width`` fraction of the cutoff, using the distance to the nearest
QM atom.

The cutoff and switching width can be read with the ``cutoff`` and
``switch_width`` properties, and changed after the model is created, but
before it is scripted, with ``set_cutoff``:

.. code-block:: python

    if model.cutoff != 10.0:
        model.set_cutoff(10.0, switch_width=0.1)

``cell`` holds the cell vectors as rows, in Angstrom, with shape (3, 3) or
(BATCH, 3, 3). If it is ``None``, or zero, the system is treated as
non-periodic. Since the MM atoms are re-imaged about the centre of the QM
region, half the smallest perpendicular width of the cell should exceed the
cutoff plus the radius of the QM region, i.e. the largest distance of a QM
atom from its centre. Otherwise some MM atoms within the cutoff may be
missed, and a warning is given, once. The check is skipped for TorchScript
models on GPUs, and inside a CUDA graph.

To use your own cutoff, e.g. one set by the simulation engine, apply the same
pre-processing and switching function with :func:`emle.models.preprocess` and
call the model with ``preprocess=False``. The model then doesn't need to be
created with a cutoff:

.. code-block:: python

    from emle.models import ANI2xEMLE, preprocess

    model = ANI2xEMLE()

    xyz_qm, xyz_mm, charges_mm = preprocess(
        atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, cutoff=12.0
    )
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm)

The embedding energy is truncated at the cutoff, so it changes abruptly, or
over the short switching region, when net charge enters or leaves it. This
gives artefacts in the energy and forces for a charged QM region, and for
charged MM molecules crossing the cutoff. `Sire <https://sire.openbiosim.org>`__
avoids this with a subtractive embedding. The MM force field computes the
electrostatics between the MM charges of the QM atoms and all MM atoms, and
Sire adds the embedding energy minus the Coulomb energy between the MM
charges of the QM atoms and the switched MM charges. Only the short-range
interactions are replaced, so the net charges cancel.


Periodic electrostatics
-----------------------

Instead of truncating the embedding at a cutoff, the models can sum the QM/MM
electrostatics over all periodic images of the MM charges by particle mesh
Ewald (PME), with tin-foil (conducting) boundary conditions. Create the model with
``electrostatics="pme"``, and pass every MM atom and the cell when calling it:

.. code-block:: python

    model = ANI2xEMLE(electrostatics="pme", pme_cutoff=12.0)

    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell=cell)

The MM atoms can be in any image, and the QM region is made whole. The
static energy, including any static dipoles and quadrupoles, and the field
that induces the QM dipoles then include every image of the MM charges, and
a net charge entering or leaving the region around the QM atoms gives no
artefacts. ``cutoff``, ``preprocess`` and the switching function are not
used, and setting them is an error.

``pme_cutoff`` (in Angstrom) is the real-space cutoff. Only the QM/MM pairs
are summed in real space, so a long cutoff is cheap, and it sets the
splitting of the Ewald sum with ``pme_tolerance``. ``pme_cutoff`` plus the
radius of the QM region (the largest distance of a QM atom from its centre)
must be shorter than half the smallest perpendicular width of the cell, with
or without ``qm_images``. Otherwise the MM atoms, which are re-imaged about
the centre of the QM region, can be missed within the cutoff, so the model
raises an error (except inside a CUDA graph, and for TorchScript models on
CUDA, where it cannot check). In a small cell, use a shorter ``pme_cutoff``:
the grid is then finer, for the same accuracy. ``pme_order`` is the order of the B-splines, which must be 5 or
more with static quadrupoles. By default it is 4, and 5 for
``MACEEMLEJoint`` when it predicts quadrupoles. The model warns if
quadrupoles reach the PME sum with a lower order. ``pme_spacing`` is the
grid spacing, set from ``pme_tolerance`` by default.
With the defaults, the relative errors in the forces are about 1e-4.

With ``qm_images=True``, the QM charges and static multipoles also interact
with the periodic images of the QM region, which also polarise the induced
dipoles. The interactions within the central copy of the QM region are those
of the in vacuo model, and are not included. The induced dipoles of the
images do not act back on the QM region, which changes the induction energy
by a fraction of about 4 pi alpha / (3 V), for alpha the polarizability of
the QM region and V the cell volume.

PME keeps the shapes of all tensors fixed between calls, so it can be
captured in a CUDA graph. They depend on the grid and on the number of MM
atoms in the real-space sum, both set on the first call. The real-space sum
holds twice the number of MM atoms within ``pme_cutoff`` of the QM region,
or all of them when there are at most 4096, where that costs no more.
Whenever a host sync is allowed, i.e. outside a CUDA graph and other than
for TorchScript models on CUDA, they grow if the cell needs a finer grid or
more MM atoms come within ``pme_cutoff``, but never shrink, and a cell too
small for ``pme_cutoff`` is an error. Otherwise they are fixed: if more MM
atoms come within ``pme_cutoff`` than the sum holds, or the cell becomes
too small, ``pme_overflow`` becomes ``True`` and the energies and forces
NaN, so that a simulation stops instead of going on with wrong forces. Then
call ``reset_pme()``, run the model once outside the graph and capture it
again (or use a larger cell or a shorter ``pme_cutoff``).

To grow them before that happens, read ``pme_state()`` occasionally, e.g.
every 100 calls (it needs a host sync). It gives the grid size
(``grid_a``, ``grid_b``, ``grid_c``), the ``capacity`` of the real-space
sum, ``max_within``, the most MM atoms within ``pme_cutoff`` on any call
since the last reset, ``grid_too_coarse``, whether the cell has grown to
need a finer grid (as under NPT; the energies stay finite but less
accurate), and ``overflow``. If ``max_within`` nears the capacity, call
``reset_pme(capacity)`` with a larger one, e.g. 1.25 times ``max_within``,
and if ``grid_too_coarse`` is set, call ``reset_pme()``; then run the model
once outside the graph and capture it again. A captured graph is stale if
the grid or the capacity has changed. A grid of the same size keeps its
memory, so several graphs can share one model. The grid and the
number of MM atoms are saved with a scripted model, so also call
``reset_pme()`` before using a model for another system, or before saving
one that has been called.

For a subtractive embedding, in which the MM force field's PME also
includes the MM charges of the QM atoms (as in Sire), pass those charges
as ``mm_charges_qm``. The model then subtracts their Coulomb energy with
every image of the MM charges, from the same Ewald sum as the embedding,
from the static energy. With ``qm_images``, their interactions with their
own periodic images are also subtracted, since the model then computes the
interactions of the QM region with its images itself. For a charged QM
region these are large (of order 100 kJ/mol for a charge of -2 in a cell of
80 Angstrom), and would otherwise be counted twice.

Static multipoles
-----------------

Static dipoles and quadrupoles, such as those of ``MACEEMLEJoint``, are point
multipoles by default. With ``smeared_multipoles=True``, they are smeared
over the Slater valence density of their atom, which damps their
interaction with MM charges close to the QM atoms. MBIS gives the multipoles
as moments of the atomic densities, but not how they are spread, so this is
a model choice. It works with the cutoff and with PME.


CUDA graphs
-----------

On GPUs, much of the cost of a small QM region is the overhead of launching
many small kernels. Capturing the model in a CUDA graph removes this, e.g.
with the ``useCUDAGraphs`` property of OpenMM-Torch. This needs the model to
use tensors of a fixed shape, without synchronising with the host, which is
enabled with the following options:

.. list-table::
   :header-rows: 1

   * - Model
     - Options
   * - ``EMLE``, ``ANI2xEMLE``
     - ``dense_aev=True`` or ``use_fused_ops=True``
   * - ``MACEEMLE``
     - ``dense_graph=True``, and ``dense_aev=True`` or ``use_fused_ops=True``
   * - ``MACEEMLEJoint``
     - ``dense_graph=True``, and optionally ``use_fused_ops=True``

``dense_aev`` computes the AEVs over all pairs and triples of QM atoms. Its
cost grows with the cube of the number of QM atoms, so it is intended for
small QM regions, up to around 60 atoms. ``use_fused_ops`` uses the fused
C++/CUDA operators instead, which are faster and use much less memory (see
:ref:`ref_install` for the requirements). ``dense_graph`` passes all pairs of
QM atoms to MACE, rather than only those within its cutoff. All of these
options give the same results as the default models.

CUDA graphs aren't supported for ``DeePMDEMLE``, or for the MACE models when
more than one MACE model is used for query by committee.

The graph is replayed with the same shapes, so the numbers of QM and MM atoms
must not change. A changing set of MM atoms can be padded with zero charges.
For batched inputs, PyTorch may solve the linear systems with MAGMA, which
can't be captured. Calling
``torch.backends.cuda.preferred_linalg_library("cusolver")`` before capture
avoids this.

A model can be captured with PyTorch directly, after warming it up on a side
stream:

.. code-block:: python

    model = ANI2xEMLE(device=device, dense_aev=True)

    xyz_qm.requires_grad_(True)

    def step():
        energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm).sum()
        return energy, torch.autograd.grad(energy, xyz_qm)[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        energy, grad_qm = step()

    # Update the inputs in place, then replay the graph.
    with torch.no_grad():
        xyz_qm.copy_(new_xyz_qm)
    graph.replay()

Compiling models for TorchANI-Amber
-----------------------------------

The ``emle-compile`` script compiles a composite model into a self-contained
TorchScript file for the
`TorchANI-Amber <https://github.com/roitberg-group/torchani-amber>`__
interface in ``sander``, which runs the model without an ``emle-server``:

.. code-block:: bash

    emle-compile --backend torchani --output emle.pt

The ``torchani``, ``mace``, ``emle-mace`` and ``deepmd`` (PyTorch ``.pth``
models only) backends are supported. Other options set the EMLE model,
embedding method, alpha mode, QM charge and the in vacuo model to use, and can
also be read from a YAML file with ``--config``. Run ``emle-compile --help``
for details. The same can be done in Python with
:class:`emle._compiler.EMLECompiler`:

.. code-block:: python

    from emle._compiler import EMLECompiler

    EMLECompiler(backend="mace", mace_model="mace-off23-small").compile("emle.pt")

Compiled models can't use the fused operators, since they need to be loaded
by Python.
