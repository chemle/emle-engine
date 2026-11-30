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

The pre-processing makes the QM region whole and re-images the MM atoms
about the centre of the QM region. The same coordinates are used by the in
vacuo and embedding models. The cutoff is then applied to each QM/MM pair,
using the distance between them. With ``use_switching_function=True``, each
interaction is scaled smoothly to zero over the last ``switch_width``
fraction of the cutoff, which keeps the energy continuous when an MM atom
moves across the cutoff of any QM atom. Without it, interactions beyond the
cutoff are zeroed, which is the same as a ``switch_width`` of zero.

The cutoff and switching width can be read with the ``cutoff`` and
``switch_width`` properties, and changed after the model is created, but
before it is scripted, with ``set_cutoff``:

.. code-block:: python

    if model.cutoff != 10.0:
        model.set_cutoff(10.0, switch_width=0.1)

``cell`` holds the cell vectors as rows, in Angstrom, with shape (3, 3) or
(BATCH, 3, 3). If it is ``None`` the system is treated as non-periodic. For
periodic systems the QM/MM interactions use the minimum image of each QM/MM
pair, so half the smallest perpendicular width of the cell must exceed the
cutoff. An error is raised if it doesn't, although this check is skipped
for TorchScript models on GPUs, and inside a CUDA graph.

To use your own cutoff, e.g. one set by the simulation engine, apply the same
pre-processing with :func:`emle.models.preprocess` and call the model with
``preprocess=False``. This also zeroes the charges of MM atoms that are
beyond the cutoff of every QM atom:

.. code-block:: python

    from emle.models import ANI2xEMLE, preprocess

    model = ANI2xEMLE()

    xyz_qm, xyz_mm, charges_mm = preprocess(
        atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell, cutoff=12.0
    )
    energy = model(atomic_numbers, charges_mm, xyz_qm, xyz_mm, cell=cell)

Pass ``cell`` to the model as well, so that it uses the minimum image. To
apply the cutoff to each pair, create the model with the same ``cutoff`` and
call it with ``use_switching_function=True``, using ``switch_width=0`` for a
hard cutoff.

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
