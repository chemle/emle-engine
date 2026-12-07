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

``MACEEMLEJoint`` can also evaluate the MACE of an EMLE-MACE model with the
CUDA kernels of `Symmetrix <https://github.com/wcwitt/symmetrix>`__, with or
without a CUDA graph: pass ``use_symmetrix=True`` (see :ref:`ref_install` for
the requirements). The results differ slightly from those of the PyTorch
model, since the radial functions are interpolated. The configurations of a
batch must have the same number of QM atoms: zero-padded ones raise an error.
The kernels are compiled for the shape of the model (its numbers of channels
and largest L), and a process can use models of one shape only.

Such a model keeps the intermediates of its last evaluation, so the gradients
must be computed before it is evaluated again (it raises an error otherwise),
and it can't be used from several threads at once. A CUDA graph is valid for
the molecule it was captured with: once the model has been evaluated with
another one, replaying the graph gives NaN, or is undefined if that molecule
has more atoms.
A scripted model refers to the file extracted for Symmetrix in the torch hub
cache, so once saved it can be loaded on the machine it was created on only,
and after the kernels were loaded by creating a model with
``use_symmetrix=True``.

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
