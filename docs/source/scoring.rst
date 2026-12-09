Scoring
=============

This module consists of several built in scoring functions as well as helper functions to setup scoring. In
addition to the built in scoring functions, users can also define their own scoring functions. The only
requirements are that the scoring function accepts a RotamerEnsemble or SpinLabel object and outputs an energy score
for each rotamer in the ensemble. The energy score should be in kcal/mol.

What the energy function returns
--------------------------------

An ensemble stores the result of ``energy_func`` as its ``external_energy``: the interaction of each rotamer with its
environment, i.e. with everything except the label residues and their backbone. The weights of the rotamers are the
prior weights (e.g. those of the rotamer library) times the Boltzmann factors of the energies, so any per-rotamer
energy in kcal/mol works for the weights.

``log_partition``, the logarithm of the ratio of the partition function of the label at its site to that of the free
label, compares the ensemble with and without its external energies. It is only meaningful if the energy function
returns the interaction with the environment, i.e. 0 for an isolated label. Two examples that do not:

* The OpenMM energy function of example 13 returns the potential energy of the whole system. This shifts
  ``log_partition`` by the energy of the rest of the system, and brings the label's own energy, which the prior
  weights already describe, into ``external_energy``. Subtracting the energies of the protein without the label and
  of the isolated label makes it an interaction energy.
* The custom energy function of example 07 adds a term proportional to the solvent accessible surface area (SASA),
  which is nonzero for the free label.

An offset that is the same for all rotamers, such as the energy of the rest of the system, does not change the
weights; one that differs between rotamers, such as the label's own energy, does.

.. automodule:: chilife.scoring
    :members:
