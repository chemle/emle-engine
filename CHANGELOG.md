Changelog
=========

[2.3.0](https://github.com/chemle/emle-engine/compare/v2.2.1...v2.3.0) - XXXX
-----------------------------------------------------------------------------

* Please add an item to this CHANGELOG for any new features or bug fixes when creating a PR.

[2.3.0](https://github.com/chemle/emle-engine/compare/v2.2.1...v2.3.0) - XXXX
-----------------------------------------------------------------------------

* Please add an item to this CHANGELOG for any new features or bug fixes when creating a PR.
<<<<<<< HEAD
* `MACEEMLEJoint` can evaluate the MACE of an EMLE-MACE model with the CUDA kernels of [Symmetrix](https://github.com/wcwitt/symmetrix): pass `use_symmetrix=True`. On first use the kernels are compiled from the sources of Symmetrix, and the file Symmetrix needs is extracted from the model into the torch hub cache. The sources are downloaded at a fixed commit (for now of the branch `mace-custom-shapes` of https://github.com/kzinovjev/symmetrix, not upstream) unless `SYMMETRIX_SOURCE` points to a copy of them; Symmetrix need not be installed [#134](https://github.com/chemle/emle-engine/pull/134).
* Fixed the check of TorchANI's cuAEV breaking the CUDA context, so that no model could be created, for EMLE models whose AEVs use fewer than four species [#134](https://github.com/chemle/emle-engine/pull/134).
* Fixed `MACEEMLEJoint` failing for inputs of a dtype other than the model's, e.g. a double precision model used through Sire without `gpu_resident` [#134](https://github.com/chemle/emle-engine/pull/134).
* `MACEEMLEJoint` no longer needs an EMLE model file, and `emle_model` must be `None`: the per-element polarisability ratios are those of the elements of the MACE model. Before, they were looked up with the species of the EMLE model, which failed or gave the ratios of other elements unless these were the elements of the MACE model in the same order [#134](https://github.com/chemle/emle-engine/pull/134).
* `external_params["k_Z"]` of `EMLE.forward` is now the ratio of the species of each atom, of shape `(1, N_QM_ATOMS)`, rather than one ratio for each species of the EMLE model [#134](https://github.com/chemle/emle-engine/pull/134).
=======
* Fixed `ANI2xEMLE` giving wrong embedding energies for EMLE models whose AEVs don't use the 7 species of ANI2x, e.g. custom models trained on fewer elements. The ANI2x AEVs are now mapped to the feature layout of the model, and models that ANI2x AEVs can't represent are rejected. Standalone `EMLE` now also uses the `zid_map` of the model when computing AEVs [#136](https://github.com/chemle/emle-engine/pull/136).
* Fixed `ANI2xEMLE.float()` replacing a user-supplied `ani2x_model` with the default ANI2x model [#138](https://github.com/chemle/emle-engine/pull/138).
* Fixed `MACEEMLE` and `MACEEMLEJoint` with `dense_graph=True` failing to be captured in a CUDA graph when called with no MM atoms (the in vacuo energy only). The zero static and induced energies were made by copying from the CPU, which CUDA graphs don't allow [#139](https://github.com/chemle/emle-engine/pull/139).

[2.2.1](https://github.com/chemle/emle-engine/compare/v2.2.0...v2.2.1) - Dec 2026
-----------------------------------------------------------------------------

* Removed the `mm_groups` argument of `emle.models.preprocess` and the models' `forward`. Sire now uses a subtractive embedding, so the cutoff and switching function are again applied per atom [#130](https://github.com/chemle/emle-engine/pull/130).
* Fixed a scripted `MACEEMLEJoint` failing to load after being saved, e.g. when used through OpenMM-Torch [#131](https://github.com/chemle/emle-engine/pull/131).

[2.2.0](https://github.com/chemle/emle-engine/compare/v2.1.0...v2.2.0) - Dec 2026
-----------------------------------------------------------------------------

* Use a closed-form determinant and inverse for the 3x3 cell, rather than LU-based `torch.linalg` routines, which are slow for small matrices. This speeds up preprocessing in CUDA graph replays by ~0.07 ms per call [#120](https://github.com/chemle/emle-engine/pull/120).
* Added `ANI2xEMLE.set_species` to restrict the capturable in vacuo networks to the elements present, avoiding evaluating every element's network for every atom. This speeds up the in vacuo model by ~1.5x for alanine dipeptide [#120](https://github.com/chemle/emle-engine/pull/120).
* Added an optional ``mm_groups`` argument to ``emle.models.preprocess`` and the models' ``forward``, giving the group (e.g. residue) of each MM atom. Whole groups are then included or excluded by the cutoff, and all of a group's charges are scaled by the switching function at the distance of its centroid, with each group made whole first, so that neutral molecules at the cutoff stay neutral. The default is unchanged [#122](https://github.com/chemle/emle-engine/pull/122).
* Fixed `use_fused_ops` failing for EMLE models whose AEVs don't use 7 species, e.g. custom models trained on fewer elements, and report AEV hyperparameters that `use_fused_ops` doesn't support when the model is created [#124](https://github.com/chemle/emle-engine/pull/124).
* Add support for EMLE-MACE models with static atomic quadrupoles. The static multipoles are chosen with `static_multipoles` (`"charges"`, `"dipoles"` or `"quadrupoles"`) on `MACEEMLEJoint`, `EMLECalculator` and `EMLECompiler`, and with `--static-multipoles` or `EMLE_STATIC_MULTIPOLES` on the command line. The default, `None`, uses everything the model predicts, and `EMLEAnalyzer` uses those of its `MACEEMLEJoint` backend. This replaces `use_dipoles`, `--use-dipoles` and `EMLE_USE_DIPOLES`, which have been removed. Existing models now include their predicted dipoles by default, so use `static_multipoles="charges"` to recover the previous behaviour [#121](https://github.com/chemle/emle-engine/pull/121).
* Support `alpha_mode="flexible"` for the `emle-mace` backend and `MACEEMLEJoint`, which multiplies the per-species polarisability scaling by the per-atom `k_alpha` predicted by EMLE-MACE models trained with the `k_alpha` head [#121](https://github.com/chemle/emle-engine/pull/121).
* Write the MBIS quadrupoles to the extXYZ output of `tarball-to-extxyz` when present [#121](https://github.com/chemle/emle-engine/pull/121).
* Fixed `emle-analyze` crashing with `--alpha` when no ORCA tarball is given [#121](https://github.com/chemle/emle-engine/pull/121).
* Fixed the models losing their `_is_emle` flag when scripted, so that callers can recognise TorchScript EMLE models. `ANI2xEMLE`, `MACEEMLE` and `MACEEMLEJoint` now accept a tensor `qm_charge`, with a charge for each batch element, when scripted, and `MACEEMLE` and `MACEEMLEJoint` no longer fail when passed one [#127](https://github.com/chemle/emle-engine/pull/127).

[2.1.0](https://github.com/chemle/emle-engine/compare/v2.0.3...v2.1.0) - Nov 2026
-----------------------------------------------------------------------------

* Allow `EMLE` and `ANI2xEMLE` to be captured in a CUDA graph with pre-processing enabled, and add `dense_aev` and `use_fused_ops` options to `ANI2xEMLE`, which evaluate the ANI2x model with fixed shapes [#118](https://github.com/chemle/emle-engine/pull/118).
* Allow `MACEEMLE` and `MACEEMLEJoint` to be captured in a CUDA graph, with a `dense_graph` option that passes all pairs of QM atoms to MACE. Add `dense_aev` and `use_fused_ops` options to `MACEEMLE`, and `use_fused_ops` to `MACEEMLEJoint` [#118](https://github.com/chemle/emle-engine/pull/118).
* Fixed NaN gradients for zero-padded batches [#118](https://github.com/chemle/emle-engine/pull/118).
* Fixed NaN energies and gradients when an MM atom is on top of a QM atom, e.g. zero-charge padding at the origin [#118](https://github.com/chemle/emle-engine/pull/118).
* Add `emle.models.preprocess`, which applies the coordinate pre-processing, cutoff and switching function of the EMLE models, so that callers can use their own cutoff and call any model with `preprocess=False` [#118](https://github.com/chemle/emle-engine/pull/118).
* Add `cutoff` and `switch_width` properties and a `set_cutoff` method to the models, so that the cutoff and switching width can be changed after a model is created [#118](https://github.com/chemle/emle-engine/pull/118).
* Warn, once, when half the smallest perpendicular box width doesn't exceed the cutoff plus the radius of the QM region, in which case pre-processing can miss MM atoms within the cutoff. A singular cell of zero, or near-zero, vectors is treated as non-periodic, and other singular cells are an error [#118](https://github.com/chemle/emle-engine/pull/118).
* Fixed `MACEEMLE` and `MACEEMLEJoint` failing when created with a `dtype` [#118](https://github.com/chemle/emle-engine/pull/118).

[2.0.3](https://github.com/chemle/emle-engine/compare/v2.0.2...v2.0.3) - Nov 2026
-----------------------------------------------------------------------------

* Expose the cutoff and switching function options on the composite models, applying the pre-processing to both the in vacuo and EMLE components [#113](https://github.com/chemle/emle-engine/pull/113).
* Fixed `MACEEMLE` and `MACEEMLEJoint` passing the wrong cell to the per-configuration models for batched inputs [#113](https://github.com/chemle/emle-engine/pull/113).

[2.0.2](https://github.com/chemle/emle-engine/compare/v2.0.1...v2.0.2) - Nov 2026
-----------------------------------------------------------------------------

* Fix the Sire callback when there are no MM atoms [#109](https://github.com/chemle/emle-engine/pull/109).

[2.0.1](https://github.com/chemle/emle-engine/compare/v2.0.0...v2.0.1) - Nov 2026
-----------------------------------------------------------------------------

* Update the package metadata [#108](https://github.com/chemle/emle-engine/pull/108).

[2.0.0](https://github.com/chemle/emle-engine/compare/v1.0.0...v2.0.0) - Nov 2026
-----------------------------------------------------------------------------

* Switch to AEV based EMLE models, with fully TorchScript compatible models in the new `emle.models` module, including `ANI2xEMLE`, which computes the in vacuo and embedding energies in one pass re-using the same AEV features. The SOAP based models used in the original paper, which need `librascal`, are only supported by the 1.0.0 release [#26](https://github.com/chemle/emle-engine/pull/26).
* Encode the supported species in the model file, removing the species related options and environment variables. Existing custom models need a `species` key [#30](https://github.com/chemle/emle-engine/pull/30), [#31](https://github.com/chemle/emle-engine/pull/31).
* Add an optional `aev_mean` model parameter, used to centre the AEV features before the GPR [#32](https://github.com/chemle/emle-engine/pull/32).
* Update `emle-analyze` to use the new Torch models [#34](https://github.com/chemle/emle-engine/pull/34).
* Add support for training custom EMLE models with `emle-train` and `EMLETrainer` [#36](https://github.com/chemle/emle-engine/pull/36).
* Add a `qm_charge` option for the total charge of the QM region, set either on construction or per call [#38](https://github.com/chemle/emle-engine/pull/38).
* Separate the in vacuo backends from the calculator, adding batch support and an optional ACE backend. Delta-learning corrections can now be applied with any pair of backends, rather than only Rascal [#40](https://github.com/chemle/emle-engine/pull/40).
* Fixed minor bugs in `emle-analyze` [#41](https://github.com/chemle/emle-engine/pull/41).
* Add a documentation website [#42](https://github.com/chemle/emle-engine/pull/42).
* Make the `--emle-model` argument of `emle-analyze` optional [#43](https://github.com/chemle/emle-engine/pull/43).
* Fixed the `MACEEMLE` atomic numbers not being placed on the model's device [#45](https://github.com/chemle/emle-engine/pull/45).
* Fixed energy logging and the QM and point charge xyz output silently failing [#46](https://github.com/chemle/emle-engine/pull/46).
* Fixed single point calculations with sander using `imin=6`, which expects a dipole moment in the ORCA output [#48](https://github.com/chemle/emle-engine/pull/48).
* Fixed parsing of polarisabilities from ORCA 6 output [#49](https://github.com/chemle/emle-engine/pull/49).
* Fixed `emle-analyze` crashing with the MACE backend [#50](https://github.com/chemle/emle-engine/pull/50).
* Add an `--alpha-mode` option to `emle-analyze`, which was previously fixed to `species` [#51](https://github.com/chemle/emle-engine/pull/51).
* Fixed the import of the DeePMD backend [#53](https://github.com/chemle/emle-engine/pull/53).
* Add query-by-committee for the MACE backend, which reports the largest standard deviation of the force components over several models and stops the simulation when it exceeds a threshold [#54](https://github.com/chemle/emle-engine/pull/54).
* Add support for full ML simulations with sander, and fixed the units and force sign of the DeePMD backend [#55](https://github.com/chemle/emle-engine/pull/55).
* Fixed `EMLECalculator` failing with `backend=None`, as used by the OpenMM-ML interface [#57](https://github.com/chemle/emle-engine/pull/57).
* Add support for writing the QM and point charge xyz files with the OpenMM interface, via `qm_xyz_frequency` [#58](https://github.com/chemle/emle-engine/pull/58).
* Fixed loading MACE models created with an older version of MACE [#62](https://github.com/chemle/emle-engine/pull/62).
* Allow `emle-analyze` to be run without an ORCA tarball, giving only the model predictions. The total QM charge must then be given [#64](https://github.com/chemle/emle-engine/pull/64).
* Add support for fitting atomic polarisabilities and for fine-tuning an existing EMLE model with `EMLETrainer` [#66](https://github.com/chemle/emle-engine/pull/66).
* Add support for passing the cell vectors to the EMLE models, e.g. for NPT simulations with Sire [#67](https://github.com/chemle/emle-engine/pull/67).
* Fixed the trainer's plot data and the species written to trained model files [#70](https://github.com/chemle/emle-engine/pull/70).
* Fixed lambda interpolation in `EMLECalculator` [#72](https://github.com/chemle/emle-engine/pull/72).
* Fixed the QM charge not being used with the Sire interface [#74](https://github.com/chemle/emle-engine/pull/74).
* Add the `emle-mace` backend and `MACEEMLEJoint` model, which computes the in vacuo and embedding energies from a single EMLE-MACE model, with optional static atomic dipoles (`use_dipoles`). Also add `tarball-to-extxyz` for converting ORCA training data [#75](https://github.com/chemle/emle-engine/pull/75).
* Add `emle-compile` and `EMLECompiler` for exporting compiled models for use with TorchANI-Amber, and a DeePMD-kit v3 backend with query-by-committee. TorchANI 2.7 or later is now required [#76](https://github.com/chemle/emle-engine/pull/76).
* Add support for a switching function with the Sire-OpenMM interface [#78](https://github.com/chemle/emle-engine/pull/78).
* Fixed `emle-analyze` with non-Torch backends, e.g. DeePMD [#79](https://github.com/chemle/emle-engine/pull/79).
* Rename the `species` and `reference` alpha modes to `fixed` and `flexible`. The old names are deprecated, but still accepted with a warning [#81](https://github.com/chemle/emle-engine/pull/81).
* Fixed the ORCA parser's in vacuo energy missing the dispersion correction [#85](https://github.com/chemle/emle-engine/pull/85).
* Add the predicted molecular and induced dipoles to the `emle-analyze` output [#87](https://github.com/chemle/emle-engine/pull/87).
* Add coordinate preprocessing and a switching function to the EMLE models, for periodic and non-periodic systems [#90](https://github.com/chemle/emle-engine/pull/90), [#91](https://github.com/chemle/emle-engine/pull/91).
* Fixed pickling of `EMLE` and `MACEEMLE` models, needed by OpenMM-ML [#93](https://github.com/chemle/emle-engine/pull/93).
* Replace `setup.py` with `pyproject.toml` and add pixi environments for the optional backends. The Rascal backend has been removed [#95](https://github.com/chemle/emle-engine/pull/95).
* Python 3.10 or later is now required [#95](https://github.com/chemle/emle-engine/pull/95).
* Remove NNPOps support and the `atomic_numbers` argument of the models, `EMLECalculator` and `EMLECompiler`, and the `--atomic-numbers` option and `EMLE_ATOMIC_NUMBERS` variable of `emle-server`. MACE models use a pure PyTorch neighbour list [#97](https://github.com/chemle/emle-engine/pull/97).
* Add AIMNet2 and OMNI-P2x in vacuo backends, and an electronic state option for multistate models [#98](https://github.com/chemle/emle-engine/pull/98).
* Pass the QM charge, spin multiplicity and electronic state to the in vacuo backends on every call, taking them from the ORCA input with sander. Backends raise an error for values their model doesn't support. Models without these inputs, e.g. `torchani`, `mace` and `deepmd`, are assumed to be for a neutral singlet ground state, so other values must be declared with `model_charges`, `model_mults` and `model_states`. This also fixes SQM ignoring the per step charge with sander, and xtb ignoring the charge and multiplicity [#98](https://github.com/chemle/emle-engine/pull/98).
* Allow `emle-train` to read training data from extXYZ and add a `--device` option [#98](https://github.com/chemle/emle-engine/pull/98).
* Support the extra arguments of the TorchANI-Amber interface in compiled models (defaults only) [#99](https://github.com/chemle/emle-engine/pull/99), [#101](https://github.com/chemle/emle-engine/pull/101).
* Add conda and PyPI packages [#102](https://github.com/chemle/emle-engine/pull/102).
* Use the versioned `emle-1.0` default model, downloaded on first use and cached in the torch hub directory, rather than cloning the `emle-models` repository with `pygit2` [#103](https://github.com/chemle/emle-engine/pull/103).
* Relicense under MIT, with SPDX headers in the source files [#104](https://github.com/chemle/emle-engine/pull/104).
* Speed up the EMLE models on CPU and GPU, using TorchANI's cuAEV implementation on GPUs that support it. Add optional dense AEVs (`dense_aev`), so that models can be captured in a CUDA graph, and optional fused C++/CUDA operators (`use_fused_ops`), which are compiled on first use. On CUDA, a singular matrix in the linear solves now gives non-finite results rather than an error [#106](https://github.com/chemle/emle-engine/pull/106).
* Require Python 3.11 or later, and support Python 3.14.

[1.0.0](https://github.com/chemle/emle-engine/releases/tag/v1.0.0) - Oct 2024
-----------------------------------------------------------------------------

* Initial public release.
