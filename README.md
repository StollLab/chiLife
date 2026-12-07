<p align="center">
   <a href="https://stolllab.github.io/chiLife/">
      <img src="https://github.com/StollLab/chiLife/raw/main/img/chiLife_logo.svg" width="300" alt="chiLife">
   </a>
</p>

<p align="center">
   <a href="https://pypi.org/project/chilife/"><img src="https://img.shields.io/pypi/v/chilife" alt="PyPI version"></a>
   <a href="https://pypi.org/project/chilife/"><img src="https://img.shields.io/pypi/pyversions/chilife" alt="Python versions"></a>
   <a href="https://github.com/StollLab/chiLife/actions/workflows/PR_test.yml"><img src="https://img.shields.io/github/actions/workflow/status/StollLab/chiLife/PR_test.yml?branch=main&label=tests" alt="Tests"></a>
   <a href="https://stolllab.github.io/chiLife/"><img src="https://img.shields.io/badge/docs-latest-brightgreen" alt="Docs"></a>
   <a href="https://github.com/StollLab/chiLife/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/chilife" alt="License"></a>
   <a href="https://doi.org/10.1371/journal.pcbi.1010834"><img src="https://img.shields.io/badge/DOI-10.1371%2Fjournal.pcbi.1010834-blue" alt="DOI"></a>
</p>

# chiLife

chiLife is a Python package for modeling side chain ensembles of non-canonical amino acids, nucleotide labels and
ligands, and for using those ensembles to predict experimental observables. Its primary focus is site-directed spin
labels (SDSLs).

The goal of chiLife is to provide a simple, versatile, flexible, and interoperable Python interface to side chain
ensemble modeling, enabling rapid development of custom analysis and modeling pipelines:

- **Simple:** All supported label types and modeling methods share a common, consistent interface.
- **Versatile:** Rotamer libraries for nitroxide, trityl, and Cu(II) spin labels, including bifunctional labels, are
  included, and more are available from the curated [chiLife_rotlibs](https://github.com/StollLab/chiLife_rotlibs)
  repository.
- **Flexible:** Users can create custom labels, rotamer libraries, and side chain modeling methods.
- **Interoperable:** chiLife works with other Python-based molecular modeling packages, such as MDAnalysis and OpenMM.
  This allows experimental data, such as double electron-electron resonance (DEER) distance distributions, to be used
  as restraints in protein modeling applications like PyRosetta and Xplor-NIH.

chiLife and its modeling methods are described in several peer-reviewed publications. If you use chiLife in your
work, please cite the relevant papers listed under [References](#references).

## News

| Date | Update |
|---|---|
| 2026‑04‑11 | **chiLife 1.2 released!** Check out the new [`LigandEnsemble`](https://stolllab.github.io/chiLife/rotamer_ensemble.html#ligandensemble) and [`SpinLigand`](https://stolllab.github.io/chiLife/rotamer_ensemble.html#spinligand) objects and [Example 14](https://stolllab.github.io/chiLife/gallery/14-LigandEnsemble.html). [`MolSys`](https://stolllab.github.io/chiLife/molsys.html#the-molsys-object) has also been significantly updated: it now supports CIF and SDF files and can infer bonds for biomolecules in the RCSB CCD. |
| 2025‑07‑10 | chiLife now supports Python 3.13. |
| 2025‑02‑17 | New examples for trajectory analysis ([Example 12](https://stolllab.github.io/chiLife/gallery/12-Analyzing_MD_Simulations.html)) and repacking with OpenMM ([Example 13](https://stolllab.github.io/chiLife/gallery/13-OpenMM_Score_Function.html)). |
| 2025‑02‑07 | **chiLife 1.1 released!** |
| 2024‑12‑26 | Changes to the energy function backend: force field, forgive factors, etc. are now part of the energy function rather than the rotamer library. See [Example 7](https://stolllab.github.io/chiLife/gallery/07-Custom_Energy_Function.html). |

<details>
<summary>Older news</summary>

| Date | Update |
|---|---|
| 2024‑08‑15 | **chiLife 1.0 released!** |
| 2024‑08‑15 | chiLife can now create arbitrary peptides with natural and non-canonical amino acids. Check out the `make_peptide` function. |
| 2024‑08‑15 | chiLife can make NCAA structures from SMILES. Check out `smiles2residue` (requires RDKit). |
| 2024‑06‑12 | **chiLife 0.4.0 released!** chiLife now supports arbitrary backbone attachments, including DNA and RNA labels. |

</details>

## Installation

Stable releases of chiLife can be installed using `pip`.

```bash
pip install chilife
```

The development version can be installed by downloading and unpacking the GitHub repository or using `git clone`,
followed by an editable installation with `--group dev` (requires pip ≥ 25.1). This installs additional dependencies,
such as `pytest`, that are needed for testing. The test suite can then be run with `pytest`.

```bash
git clone https://github.com/StollLab/chiLife.git
cd chiLife
python -m pip install --upgrade pip
pip install -e . --group dev  # Install as editable and update using `git pull origin main`
pytest                        # Run the test suite
```

## Usage

The central entity of chiLife is the `SpinLabel` object, which inherits from the more abstract `RotamerEnsemble`
object. While most users will primarily work with `SpinLabel` objects, most properties and functions
discussed here also work with `RotamerEnsemble` objects. `SpinLabel` objects can be created and "attached" to
protein models easily and quickly, allowing for scriptable analysis or on-the-fly simulation of distance distributions
while modeling. Attaching a `SpinLabel` to a protein does not alter the protein in any way, allowing the protein model to retain the
native amino acid.

### Simple rotamer-library-based SpinLabel modeling

```python
import numpy as np
import matplotlib.pyplot as plt
import chilife as xl

# Download protein structure from PDB
MBP = xl.fetch('1omp', save=True)

# Create spin labels
SL1 = xl.SpinLabel('R1M', site=20, chain='A', protein=MBP)
SL2 = xl.SpinLabel('R1M', site=238, chain='A', protein=MBP)

# Calculate distribution
r = np.linspace(0, 100, 256)
P = xl.distance_distribution(SL1, SL2, r=r)

# Plot distribution
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(r, P)
ax.set_yticks([])
ax.set_xlabel(r'Distance ($\AA$)')
for spine in ['left', 'top', 'right']:
    ax.spines[spine].set_visible(False)
plt.show()
```

![MBP L20R1 S238R1](https://github.com/StollLab/chiLife/raw/main/img/L20R1_S238R1_Pr.png)

The side chain ensembles can then be saved using a simple `save` function that accepts an arbitrary number of
`RotamerEnsemble`, `SpinLabel`, `MDAnalysis.Universe` and `MDAnalysis.AtomGroup` objects. Because
`RotamerEnsemble`/`SpinLabel` objects do not mutate the underlying protein, they are saved as separate multi-state
objects and can be visualized with applications like PyMOL. If you do wish to permanently alter the underlying protein
structure, you can use the [`mutate`](#mutating-protein-structures) function described below.

```python
# Save structure
xl.save('MBP_L20R1_S238R1.pdb', SL1, SL2, MBP)
```

![MBP L20R1 S238R1 Structure](https://github.com/StollLab/chiLife/raw/main/img/L20R1_S238R1_Structure.png)

### Off-rotamer sampling and local repacking

One of the benefits of chiLife is the variety and customizability of its spin label modeling methods. This includes
methods to sample side chain conformations that deviate from canonical dihedral angles and fixed rotamer libraries
(off-rotamer sampling) and methods to repack a `SpinLabel` and its neighboring amino acids.

```python
import chilife as xl

MBP = xl.fetch('1omp')

# Create a SpinLabel object using the MTSSLWizard 'Accessible Volume' approach
SL1 = xl.SpinLabel.from_wizard('R1M', site=20, chain='A', protein=MBP)

# Create a SpinLabel object by sampling off-rotamer dihedral conformations using the rotamer library as a prior
SL2 = xl.SpinLabel('R1M', site=238, chain='A', sample=2000, protein=MBP)

# Repack SL1, SL2 and their neighboring side chains
traj, de = xl.repack(SL1, SL2, protein=MBP)
```

The `repack` function performs a Markov chain Monte Carlo (MCMC) repack of the spin labels `SL1` and `SL2` and their
neighboring side chains, returning an `MDAnalysis.Universe` object containing all accepted structures of the MCMC
trajectory, the energy function changes at each acceptance step and new SpinLabel objects attached to the lowest-energy
structure of the trajectory.

`SpinLabel` objects and neighboring side chains can be repacked with off-rotamer sampling by setting `off_rotamer=True`.
When off-rotamer sampling is used for repacking, the desired `SpinLabel` object is likely not the default rotamer
ensemble attached to the lowest-energy structure, but the ensemble of side chains generated in the MCMC trajectory.
This ensemble can be created using the `from_trajectory` class method.

```python
# Create a SpinLabel object from an xl.repack trajectory with off-rotamer sampling
traj, de = xl.repack(SL1, SL2, protein=MBP, off_rotamer=True)
SL1 = xl.SpinLabel.from_trajectory(traj, site=238)
```

> Note: If you create a `SpinLabel` object from a label that is unknown to chiLife, you must specify the atoms on
> which the spin density primarily resides using the `spin_atoms` keyword argument, e.g.:
> ```python
> SL1 = xl.SpinLabel.from_trajectory(traj, site=238, spin_atoms=['N1', 'O1'])
> ```

When repacking, off-rotamer sampling can be controlled for each dihedral angle separately by passing a list of booleans to
the `off_rotamer` keyword. For example, `off_rotamer=[False, False, False, True, True]` allows off-rotamer
sampling of only &chi;<sub>4</sub> and &chi;<sub>5</sub>.

### Mutating protein structures

Sometimes you don't want an entire rotamer ensemble, but just a protein structure mutated at a particular site with
the most probable spin label conformer. This can be done easily with the `mutate` function.

```python
import chilife as xl

MBP = xl.fetch('1omp')
SL = xl.SpinLabel('R1M', 238, protein=MBP)
MBP_S238R1 = xl.mutate(MBP, SL)
xl.save('MBP_S238R1.pdb', MBP_S238R1)
```

chiLife can mutate several sites at once, and it can mutate canonical amino acids as well.

```python
SL1 = xl.SpinLabel('R1M', 20, protein=MBP)
SL2 = xl.SpinLabel('R1M', 238, protein=MBP)
L284V = xl.RotamerEnsemble('VAL', 284, protein=MBP)
```

Mutating adjacent sites is best done with the `repack` function to avoid clashes between
`SpinLabel` and `RotamerEnsemble` objects. `repack` returns a trajectory from which the last or lowest-energy frame
can be picked as the mutated protein.

```python
MBP_L284V_L20R1_S238R1, _, _ = xl.repack(SL1, SL2, L284V, protein=MBP)
```

### Adding user-defined spin labels

Site-directed spin labels, and other non-canonical amino acids, are constantly being developed. Additionally, rotamer
libraries for existing labels continuously undergo incremental improvements or modifications to suit particular needs,
e.g., a rotamer library specifically for transmembrane residues. In fact, chiLife itself can be used to develop
new, improved, or application-specific rotamer libraries. To this end, chiLife makes it easy to create user-defined
spin labels and custom rotamer libraries. To create a custom rotamer library, all that is needed is (1) a PDB file of
the spin label, (2) a list of the rotatable dihedral angles, and (3) a list of the atoms that carry spin density.

```python
xl.create_library(name='TRT_1.0',
                  resname='TRT',
                  pdb='test_data/trt.pdb',
                  dihedral_atoms=[['N', 'CA', 'CB', 'SG'],
                                  ['CA', 'CB', 'SG', 'SD'],
                                  ['CB', 'SG', 'SD', 'CAD'],
                                  ['SG', 'SD', 'CAD', 'CAE'],
                                  ['SD', 'CAD', 'CAE', 'OAC']],
                  spin_atoms='CAQ')
```

This function creates a portable `TRT_1.0_rotlib.npz` file that can be provided when creating a `SpinLabel` object.

```python
xl.SpinLabel('TRT', site=238, protein=MBP, rotlib='TRT_1.0', sample=5000)
```

The file can easily be shared with coworkers, collaborators, or other chiLife users.

> NOTE: In the above example, the `rotlib` keyword is only used for demonstration purposes. chiLife always searches the
> current working directory for rotamer library files first. If there is an `XYZ_rotlib.npz` in the working directory
> and you specify `xl.SpinLabel('XYZ', ...)`, chiLife will assume you want to use the `XYZ_rotlib.npz` rotamer library.

User-defined labels can be constructed from a single-state PDB file or a multi-state PDB file. If constructed from a
single-state PDB file, a list of dihedral angles and weights can be passed via the `dihedrals` and `weights` keyword
arguments. For each set of dihedral angles, chiLife creates a rotamer and stores the whole library using the specified
name. Alternatively, a multi-state PDB file can provide additional information, such as isomeric heterogeneity of
the rotamer library.

For more information on how to use chiLife, see the [examples](https://stolllab.github.io/chiLife/examples.html) and the
[workshop](https://github.com/mtessmer/chilife_workshop) repository.

## Acknowledgements

The development of chiLife has been generously supported by the National Institutes of Health and by Genesis Molecular
AI.

## References

If you use chiLife in your work, please cite:

> Tessmer, M.H.; Stoll, S. chiLife: An open-source Python package for in silico spin labeling and integrative
> protein modeling. PLOS Comput. Biol. 2023, 19, e1010834. https://doi.org/10.1371/journal.pcbi.1010834

If you use off-rotamer sampling, please also cite:

> Tessmer, M.H.; Canarie, E.R.; Stoll, S. Comparative evaluation of spin label modeling methods for protein
> structural studies. Biophys. J. 2022, 121, 3508–3519. https://doi.org/10.1016/j.bpj.2022.08.002

If you use bifunctional label modeling, please also cite:

> Tessmer, M.H.; Stoll, S. A Rotamer Library Approach to Modeling Side Chain Ensembles of the Bifunctional
> Spin Label RX. Appl. Magn. Reson. 2024, 55, 127–140. https://doi.org/10.1007/s00723-023-01576-1
>
> Hasanbasri, Z.; Tessmer, M.H.; Stoll, S.; Saxena, S. Modeling of Cu(II)-based protein spin labels
> using rotamer libraries. Phys. Chem. Chem. Phys. 2024, 26, 6806–6816. https://doi.org/10.1039/D3CP05951K

Many rotamer libraries have their own references. Use the `chilife.rotlib_info()` function to check whether a
rotamer library has additional citations.
