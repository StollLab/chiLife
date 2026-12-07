import pickle

import numpy as np
import pytest
import MDAnalysis
import chilife as xl
from chilife.Topology import *

try:  # MDAnalysis >= 2.8
    from MDAnalysis.guesser import DefaultGuesser

    def guess_angles(bonds):
        return DefaultGuesser(None).guess_angles(bonds)

    def guess_dihedrals(angles):
        return DefaultGuesser(None).guess_dihedrals(angles)

except ImportError:  # older MDAnalysis
    from MDAnalysis.topology.guessers import guess_angles, guess_dihedrals

ubq = xl.MolSys.from_pdb('test_data/1ubq.pdb', sort_atoms=True)
mbp = MDAnalysis.Universe("test_data/2klf.pdb", in_memory=True)
ubqu = MDAnalysis.Universe('test_data/1ubq.pdb')


def _reference_non_bonded(graph, n_atoms, exclude_nb_interactions):
    """Original all-shortest-paths implementation of RotamerEnsemble.non_bonded"""
    pairs = {v.index: [path for path in graph.get_all_shortest_paths(v)
                       if len(path) <= exclude_nb_interactions] for v in graph.vs}
    pairs = {(a, c) for a in pairs for b in pairs[a] for c in b if a < c}
    return set(combinations(range(n_atoms), 2)) - pairs


@pytest.mark.parametrize('exclude', [0, 1, 2, 3, 4, 5])
def test_get_non_bonded_pairs_matches_reference(exclude):
    sel = ubqu.select_atoms('resid 1-15')
    bonds = xl.guess_bonds(sel.positions, sel.types)
    graph = ig.Graph(edges=bonds)
    n_atoms = len(sel) + 2  # trailing atoms absent from the graph are treated as unbonded

    ans = _reference_non_bonded(graph, n_atoms, exclude)
    assert get_non_bonded_pairs(graph, n_atoms, exclude) == ans


@pytest.mark.parametrize('label', ['R1M', 'TRP', 'ALA', 'GLY'])
def test_ensemble_non_bonded_default_excludes_1_3(label):
    RE = xl.RotamerEnsemble(label)
    ans = _reference_non_bonded(RE._graph, len(RE.atom_names), 3)
    assert set(RE.non_bonded) == ans


def test_guess_bonds():
    bonds = xl.guess_bonds(mbp.atoms.positions, mbp.atoms.types)
    dist = np.linalg.norm(mbp.atoms.positions[bonds[:, 0]] - mbp.atoms.positions[bonds[:, 1]], axis=1)

    ans = np.load('test_data/bonds.npy')
    ans_dist = np.load('test_data/bond_dist.npy')
    sorted_args = np.lexsort((ans[:, 0], ans[:, 1]))

    np.testing.assert_equal(bonds, ans[sorted_args])
    np.testing.assert_allclose(dist, ans_dist[sorted_args])


@pytest.mark.parametrize('prot', [ubqu, mbp])
def test_get_angle_defs(prot):
    bonds = xl.guess_bonds(prot.atoms.positions, prot.atoms.types)
    prot.add_bonds(bonds)
    graph1 = ig.Graph(n=len(prot.atoms), edges=bonds)
    angle_defs = get_angle_defs(graph1)
    angles = set(tuple(x) for x in angle_defs)

    angles2 = set(guess_angles(prot.bonds))

    assert angles == angles2


@pytest.mark.parametrize('prot', [ubqu, mbp])
def test_get_dihedral_defs(prot):
    bonds = xl.guess_bonds(prot.atoms.positions, prot.atoms.types)
    prot.add_bonds(bonds)

    graph1 = ig.Graph(n=len(prot.atoms), edges=bonds)
    ddefs = get_dihedral_defs(graph1)
    dihedrals = set(tuple(x) for x in ddefs)

    prot.add_angles(guess_angles(prot.bonds))
    dihedrals2 = set(guess_dihedrals(prot.angles))

    assert dihedrals == dihedrals2


def test_construction():
    bonds = xl.guess_bonds(ubq.coords, ubq.atypes)
    top = Topology(ubq, bonds)
    for key, val in top.dihedrals_by_resnum.items():

        names = tuple(ubq.atoms[idx].name for idx in val)
        assert names == key[2:]

        resnum = ubq.atoms[val[-2]].resnum
        assert resnum == key[1]

        chain = ubq.atoms[val[-1]].segid
        assert chain == key[0]


def test_get_z_matrix():
    mbp_bonds = xl.guess_bonds(mbp.atoms.positions, mbp.atoms.types)
    top = Topology(mbp, mbp_bonds)

    test_idxs = top.get_zmatrix_dihedrals()

    with open('test_data/top_idxs.pkl', 'rb') as f:
        ans_idxs = pickle.load(f)

    for a, b in zip(test_idxs, ans_idxs):
        np.testing.assert_equal(a, b)


def test_dihedrals_by_atom():
    mbp_bonds = xl.guess_bonds(mbp.atoms.positions, mbp.atoms.types)
    top = Topology(mbp, mbp_bonds)


    with open('test_data/mbp_dihedrals.pkl', 'rb') as f:
        ans = pickle.load(f)

    np.testing.assert_equal(top.dihedrals, np.array(ans))

    with open('test_data/dihedrals_by_atom.pkl', 'rb') as f:
        ans = pickle.load(f)
    test = {k:[tuple(x) for x in v] for k, v in top.dihedrals_by_atoms.items()}
    
    assert  test == ans


def test_has_rings():
    Y59 = ubq.select_atoms('resnum 59')
    N60 = ubq.select_atoms('resnum 60')
    Y59_top = Topology(Y59, xl.guess_bonds(Y59.positions, Y59.types))
    N60_top = Topology(N60, xl.guess_bonds(N60.positions, N60.types))

    assert Y59_top.has_rings
    assert not N60_top.has_rings


def test_cycle_idx():
    Y59 = ubq.select_atoms('resnum 59')
    N60 = ubq.select_atoms('resnum 60')
    Y59_top = Topology(Y59, xl.guess_bonds(Y59.positions, Y59.types))
    N60_top = Topology(N60, xl.guess_bonds(N60.positions, N60.types))

    np.testing.assert_equal(Y59_top.ring_idxs, [[5, 6, 7, 8, 9, 10]])
    assert N60_top.ring_idxs == []
