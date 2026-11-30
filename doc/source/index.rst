EMLE-Engine
===========

.. image:: https://github.com/chemle/emle-engine/actions/workflows/main.yaml/badge.svg
   :target: https://github.com/chemle/emle-engine/actions?query=workflow%3ABuild-and-test
   :alt: Build status

.. image:: https://img.shields.io/badge/License-MIT-blue.svg
   :target: https://opensource.org/licenses/MIT
   :alt: License

An engine for electrostatic embedding of machine learning potentials.
Based on `code <https://github.com/emedio/embedding>`__ by Kirill Zinovjev.
Technical details can be found in our paper, available `here <https://pubs.acs.org/doi/10.1021/acs.jctc.4c00248>`__.
Please cite this work if you use ``emle-engine`` in your research. Supplementary
information and data can be found `here <https://github.com/chemle/emle-engine-paper>`__.
For the original theory behind ``EMLE``, please refer to `this <https://pubs.acs.org/doi/10.1021/acs.jctc.2c00914>`__
publication.

The general purpose embedding model currently supports HCNOS elements. We plan
to add support for further elements in the near future.

We thank EPSRC for funding (grant code EP/V011421/1).

Citation
========

.. code-block:: bibtex

    @article{doi:10.1021/acs.jctc.4c00248,
      author = {Zinovjev, Kirill and Hedges, Lester and Montagud Andreu, Rub{\'e}n and Woods, Christopher and Tu{\~n}ón, I{\~n}aki and van der Kamp, Marc W.},
      title = {emle-engine: A Flexible Electrostatic Machine Learning Embedding Package for Multiscale Molecular Dynamics Simulations},
      journal = {Journal of Chemical Theory and Computation},
      volume = {20},
      number = {11},
      pages = {4514-4522},
      year = {2024},
      doi = {10.1021/acs.jctc.4c00248},
      note ={PMID: 38804055},
      url = {https://doi.org/10.1021/acs.jctc.4c00248},
      eprint = {https://doi.org/10.1021/acs.jctc.4c00248}
    }

Installation
============

.. toctree::
   :maxdepth: 2

   install

Dynamics
========

.. toctree::
   :maxdepth: 2

   dynamics

Models
======

.. toctree::
   :maxdepth: 2

   models

Error Analysis
==============

.. toctree::
   :maxdepth: 2

   analysis

Training
========

.. toctree::
   :maxdepth: 2

   training

API
===

.. toctree::
   :maxdepth: 2

   api/index

Contributing
============

.. toctree::
   :maxdepth: 2

   contributing

Changelog
=========

.. toctree::
   :maxdepth: 2

   changelog

Issues
======

.. toctree::
   :maxdepth: 2

   issues

.. |cc-by| image:: https://licensebuttons.net/l/by/3.0/80x15.png
   :height: 2ex
   :target: https://creativecommons.org/licenses/by/3.0/

.. note::

    Mascot courtesy `Nictrain123 <https://www.deviantart.com/nictrain123/art/Simply-Emily-774815887>`__ |cc-by|.
