import os
import hashlib
import pickle
import numpy as np
import pytest
import chilife
from chilife.MolSys import (
    MolSys,
    parse_paren,
    Residue,
    ResidueSelection,
    res_to_ccd,
    concat_molsys,
)
import MDAnalysis as mda


@pytest.fixture
def prot(scope="module"):
    return MolSys.from_pdb("test_data/1omp_H.pdb")


@pytest.fixture
def mda_prot(scope="module"):
    return mda.Universe("test_data/1omp_H.pdb")


def test_from_pdb(prot):
    ans = np.array(
        [
            [-1.924, -20.646, -23.898],
            [-1.825, -19.383, -24.623],
            [-1.514, -19.5, -26.1],
            [-2.237, -20.211, -26.799],
            [-0.696, -18.586, -23.89],
        ]
    )

    np.testing.assert_almost_equal(prot.coords[21:26], ans)


def test_from_multistate_pdb():
    prot = MolSys.from_pdb("test_data/DHC.pdb")


def test_parse_paren1():
    P = parse_paren("(name CA or name CB)")
    assert P == ["name CA or name CB"]


def test_parse_paren2():
    P = parse_paren("(resnum 32 and name CA) or (resnum 33 and name CB)")
    assert len(P) == 3


def test_parse_paren3():
    P = parse_paren("resnum 32 and name CA or (resnum 33 and name CB)")
    assert len(P) == 2


def test_parse_paren4():
    P = parse_paren(
        "resname LYS ARG PRO and (name CA or (name CB and resname PRO)) or resnum 5"
    )
    assert len(P) == 3


def test_parse_paren5():
    P = parse_paren("(name CA or (name CB and resname PRO) or name CD)")
    assert len(P) == 3


def test_select_or(prot):
    m1 = prot.select_atoms("name CA or name CB")
    ans_mask = (prot.names == "CA") + (prot.names == "CB")

    np.testing.assert_allclose(m1.mask, np.argwhere(ans_mask).T[0])
    assert np.all(np.isin(m1.names, ["CA", "CB"]))
    mm = np.ones(prot.n_atoms, dtype=bool)
    mm[m1.mask] = False
    assert not np.any(np.isin(prot.names[mm], ["CA", "CB"]))


def test_select_and_or_and(prot):
    m1 = prot.select_atoms("(resnum 32 and name CA) or (resnum 33 and name CB)")
    ans_mask = (prot.resnums == 32) * (prot.names == "CA") + (prot.resnums == 33) * (
        prot.names == "CB"
    )

    np.testing.assert_almost_equal(m1.mask, np.argwhere(ans_mask).T[0])
    assert np.all(np.isin(m1.names, ["CA", "CB"]))
    assert np.all(np.isin(m1.resnums, [32, 33]))


def test_select_and_not(prot):
    m1 = prot.select_atoms("resnum 32 and not name CA")
    ans_mask = (prot.resnums == 32) * (prot.names != "CA")

    np.testing.assert_almost_equal(m1.mask, np.argwhere(ans_mask).T[0])
    assert not np.any(np.isin(m1.names, ["CA"]))
    assert np.all(np.isin(m1.resnums, [32]))


def test_select_name_and_resname(prot):
    m1 = prot.select_atoms("name CB and resname PRO")
    ans_mask = (prot.names == "CB") * (prot.resnames == "PRO")

    np.testing.assert_almost_equal(m1.mask, np.argwhere(ans_mask).T[0])
    assert np.all(np.isin(m1.names, ["CB"]))
    assert np.all(np.isin(m1.resnames, ["PRO"]))


def test_select_complex(prot):
    m1 = prot.select_atoms(
        "resname LYS ARG PRO and (name CA or (type C and resname PRO)) or resnum 5"
    )

    resnames = np.isin(prot.resnames, ["LYS", "ARG", "PRO"])
    ca_or_c_pro = (prot.names == "CA") + (
        (prot.atypes == "C") * (prot.resnames == "PRO")
    )
    resnum5 = prot.resnums == 5
    ans_mask = resnames * ca_or_c_pro + resnum5

    np.testing.assert_almost_equal(m1.mask, np.argwhere(ans_mask).T[0])
    assert not np.any(np.isin(prot.resnums[~m1.mask], 5))


def test_select_range(prot):
    m1 = prot.select_atoms("resnum 5-15")
    m2 = prot.select_atoms("resnum 5:15")
    ans_mask = np.isin(prot.resnums, list(range(5, 16)))
    np.testing.assert_almost_equal(m1.mask, np.argwhere(ans_mask).T[0])
    np.testing.assert_almost_equal(m2.mask, np.argwhere(ans_mask).T[0])


features = (
    "atomids",
    "names",
    "altlocs",
    "resnames",
    "chains",
    "resnums",
    "occupancies",
    "bs",
    "atypes",
    "charges",
    "entity_ids",
)


@pytest.mark.parametrize("feature", features)
def test_AtomSelection_features(feature, prot):
    m1 = prot.select_atoms(
        "resname LYS ARG PRO and (name CA or (type C and resname PRO)) or resnum 5"
    )
    A = prot.__getattr__(feature)[m1.mask]
    B = m1.__getattr__(feature)

    assert np.all(A == B)


def test_byres(prot):
    waters = prot.select_atoms("byres name OH2 or resname HOH")
    assert np.all(np.unique(waters.resixs) == np.arange(370, 443, dtype=int))


def test_unary_not(prot):
    asel = prot.select_atoms("not resid 5")
    ans = prot.resnums != 5
    assert np.all(asel.mask == np.argwhere(ans).T[0])


def test_around(prot, mda_prot):
    asel = prot.select_atoms("around 5 resnum 5")
    mdasel = mda_prot.select_atoms("around 5 resnum 5")

    assert np.all(np.sort(asel.atoms.names) == np.sort(mdasel.atoms.names))
    assert np.all(asel.atoms.residues.resnums == mdasel.atoms.residues.resnums)


def test_subsel(prot):
    asel = prot.select_atoms("point 0 0 0 5")
    mdasel = mda_prot.select_atoms("point 0 0 0 5")

    assert np.all(np.sort(asel.atoms.names) == np.sort(mdasel.atoms.names))
    assert np.all(asel.atoms.residues.resnums == mdasel.atoms.residues.resnums)


def test_invalid_selction(prot):
    with pytest.raises(ValueError):
        prot.select_atoms("pointx 0 0 0 5")


def test_subsel(prot):
    asel = prot.select_atoms("around 5 resnum 5")
    bsel = prot.select_atoms("resname LEU around 5 resnum 5")
    a2sel = asel.select_atoms("resname LEU")
    np.testing.assert_almost_equal(bsel.coords, a2sel.coords)


def test_SL_Protein():
    omp = chilife.MolSys.from_pdb("test_data/1omp.pdb")
    ompmda = mda.Universe("test_data/1omp.pdb")

    SL1 = chilife.SpinLabel("R1M", 20, omp)
    SL2 = chilife.SpinLabel("R1M", 20, ompmda)

    assert SL1 == SL2


def test_trajectory():
    p = chilife.MolSys.from_pdb("test_data/2klf.pdb")
    ans = np.array(
        [
            [41.068, 2.309, 0.296],
            [39.431, 5.673, 2.669],
            [39.041, 6.607, 2.738],
            [39.385, 5.41, 3.503],
            [35.887, 7.796, 3.6],
            [34.155, 6.464, 8.545],
            [39.874, 3.395, 2.951],
            [35.945, 5.486, 1.808],
            [39.028, 4.272, 1.541],
            [40.395, 3.852, 9.391],
        ]
    )
    test = []
    for _ in p.trajectory:
        test.append(p.coords[0])
    test = np.array(test)

    np.testing.assert_allclose(test, ans)


def test_trajectory_set():
    p = chilife.MolSys.from_pdb("test_data/2klf.pdb")
    p.trajectory[5]
    np.testing.assert_allclose([34.155, 6.464, 8.545], p.coords[0])


def test_selection_traj():
    p = chilife.MolSys.from_pdb("test_data/2klf.pdb")
    s = p.select_atoms("resi 10 and name CB")
    np.testing.assert_allclose(s.coords, [[16.569, -1.406, 11.158]])
    p.trajectory[5]
    np.testing.assert_allclose(s.coords, [[16.195, -1.233, 11.306]])


def test_AtomSelection():
    p = chilife.MolSys.from_pdb("test_data/1omp.pdb")
    atoms = []
    for at in p:
        assert isinstance(at, chilife.Atom)
        atoms.append(at)

    for at1, at2 in zip(p, atoms):
        assert at1 is at2


def test_ResidueSelection():
    p = chilife.MolSys.from_pdb("test_data/1omp.pdb")
    r = p.residues[10:12]
    assert isinstance(r, ResidueSelection)
    assert len(r) == 2
    assert np.all(r.resnums == [11, 12])

    r2 = p.residues[10]
    assert isinstance(r2, Residue)
    assert r2.resname == "ILE"
    assert r2.resnum == 11


def test_SegmentSelection():
    p = chilife.MolSys.from_pdb("test_data/1omp.pdb")
    segs = []
    for seg in p.segments:
        assert isinstance(seg, chilife.Segment)
        segs.append(seg)

    for seg1, seg2 in zip(p.segments, segs):
        assert seg1 is seg2


def test_save_Protein():
    p = chilife.MolSys.from_pdb("test_data/1omp.pdb", sort_atoms=True)
    p._fname = "my_protein"
    chilife.save("my_protein.pdb", p)

    with open("test_data/test_save_xlprotein.pdb", "r") as f:
        ans = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    with open("my_protein.pdb", "r") as f:
        test = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    os.remove("my_protein.pdb")
    assert test == ans


def test_bool_index_atomsel(prot):
    bindex = prot.resnames == "LYS"
    x = prot.atoms[bindex]
    assert len(x) == 769
    assert np.all(x.resnames == "LYS")


def test_save_trajectory():
    traj = chilife.MolSys.from_pdb("test_data/xlsavetraj.pdb")
    traj._fname = "xlsavetraj"
    chilife.save("xlsavetraj.pdb", traj)

    with open("test_data/xlsavetraj.pdb", "r") as f:
        ans = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    with open("xlsavetraj.pdb", "r") as f:
        test = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    os.remove("xlsavetraj.pdb")
    assert test == ans


def test_trajectory_iter():
    traj = chilife.MolSys.from_pdb("test_data/test_traj_iter.pdb")
    assert not np.all(traj.trajectory.coords[0] == traj.trajectory.coords[1])

    prev_coords = np.zeros_like(traj.coords)
    for ts in traj.trajectory:
        this_coords = traj.coords
        assert not np.all(this_coords == prev_coords)
        prev_coords = this_coords.copy()


def test_xl_protein_repack():
    np.random.seed(2)
    protein = chilife.MolSys.from_pdb("test_data/1ubq.pdb").select_atoms("protein")
    SL = chilife.SpinLabel("R1M", site=28, protein=protein)

    traj1, deltaE1 = chilife.repack(protein, SL, repetitions=10, repack_radius=10)
    traj2, deltaE2 = chilife.repack(
        protein, SL, repetitions=10, off_rotamer=True, repack_radius=10
    )

    t1coords = traj1.universe.trajectory.coordinate_array
    t2coords = traj2.universe.trajectory.coordinate_array

    with np.load("test_data/repack_ans.npz") as f:
        t1ans = f["traj1"]
        t2ans = f["traj2"]

    np.testing.assert_almost_equal(t1coords, t1ans, decimal=4)
    np.testing.assert_almost_equal(t2coords, t2ans, decimal=4)


def test_same_as_mda(prot, mda_prot):
    RE1 = chilife.RotamerEnsemble("ILE", 116, mda_prot)
    RE2 = chilife.RotamerEnsemble("ILE", 116, prot)

    np.testing.assert_almost_equal(RE1.coords, RE2.coords, decimal=5)
    np.testing.assert_almost_equal(RE1.weights, RE2.weights, decimal=5)

    SL1 = chilife.SpinLabel("R1M", 238, mda_prot)
    SL2 = chilife.SpinLabel("R1M", 238, prot)

    np.testing.assert_almost_equal(SL1.coords, SL2.coords, decimal=5)
    np.testing.assert_almost_equal(SL1.weights, SL2.weights, decimal=5)


def test_xl_protein_mutate():
    p = chilife.MolSys.from_pdb("test_data/1omp.pdb", sort_atoms=True)
    SL = chilife.SpinLabel("R1M", 238, p)
    pSL = chilife.mutate(p, SL)
    pSL._fname = "test_mutate"
    chilife.save("mutate_xlprotein.pdb", pSL)

    with open("test_data/mutate_xlprotein.pdb", "r") as f:
        ans = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    with open("mutate_xlprotein.pdb", "r") as f:
        test = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    os.remove("mutate_xlprotein.pdb")
    assert ans == test


def test_re_form_xl_traj():
    traj = MolSys.from_pdb("test_data/xlsavetraj.pdb")
    SL = chilife.RotamerEnsemble.from_trajectory(traj, 236, burn_in=0)
    ans_dihedrals = np.array(
        [
            [-175.57682647, -23.12323366],
            [-175.57682647, 5.02763709],
            [-175.57682647, 63.16005353],
            [-175.57682647, 63.65448686],
            [-175.57682647, 89.75074833],
        ]
    )

    assert len(SL) == 5
    np.testing.assert_almost_equal(SL.dihedrals, ans_dihedrals)


def test_backbone_selection(prot):
    PhiSel = prot.residues[40].phi_selection()
    PsiSel = prot.residues[40].psi_selection()
    phi = np.rad2deg(chilife.get_dihedral(PhiSel.positions))
    psi = np.rad2deg(chilife.get_dihedral(PsiSel.positions))

    assert phi == -67.45821389595835
    assert psi == 135.37370203341246


# def test_xl_protein_from_pose():
#     assert False


def test_atom_sel_getitem(prot):
    res = prot.residues[10].atoms[0:4]
    assert np.all(res.resnums == 11)
    np.testing.assert_equal(res.names, ["N", "CA", "C", "O"])


def test_residue_sel_getitem(prot):
    res = prot.residues[10:20]
    res10 = res.residues[0]

    assert res10.resid == 11
    assert np.all(res10.atoms.ix == np.arange(147, 166))
    assert np.all(res.residues[3:5].resnums == [14, 15])


def test_copy(prot):
    prot2 = prot.copy()
    np.testing.assert_equal(prot2.coords, prot.coords)
    assert prot2.coords is not prot


def test_setattr1(prot):
    prot2 = prot.copy()
    prot2.names = "test"
    assert np.all(prot2.names == "test")


def test_setattr2(prot):
    prot2 = prot.copy()

    asel = prot2.select_atoms("resname ARG")
    mask = np.argwhere(prot2.resnames == "ARG").flatten()

    asel.resnames = "TES"
    assert np.all(asel.resnames == "TES")
    assert np.all(prot2.resnames[mask] == "TES")


def test_set_residue_bs():
    prot2 = MolSys.from_pdb("test_data/1omp_H.pdb")
    print(prot2.bs.max())
    asel = prot2.select_atoms("resname ARG").residues[0]
    asel.bs = 2
    mask = asel.mask
    assert np.all(asel.bs == 2)
    assert np.all(prot2.bs[mask] == 2)
    print(prot2.bs.max())


def test_pickle():
    mol = MolSys.from_pdb("test_data/PPII_Capped.pdb")
    with open("tmp.pkl", "wb") as f:
        pickle.dump(mol, f)

    del mol
    with open("tmp.pkl", "rb") as f:
        mol = pickle.load(f)

    ans = MolSys.from_pdb("test_data/PPII_Capped.pdb")

    assert mol is not ans

    np.testing.assert_equal(mol.names, ans.names)
    np.testing.assert_equal(mol.resnames, ans.resnames)
    np.testing.assert_equal(mol.coords, ans.coords)


def test_pickle_selection():
    mol = MolSys.from_pdb("test_data/PPII_Capped.pdb").atoms
    with open("tmp.pkl", "wb") as f:
        pickle.dump(mol, f)

    del mol
    with open("tmp.pkl", "rb") as f:
        mol = pickle.load(f)

    ans = MolSys.from_pdb("test_data/PPII_Capped.pdb").atoms

    assert mol is not ans

    np.testing.assert_equal(mol.names, ans.names)
    np.testing.assert_equal(mol.resnames, ans.resnames)
    np.testing.assert_equal(mol.coords, ans.coords)


def test_from_atomsel(mda_prot, prot):
    # MDAnalysis test
    atomsel = mda_prot.select_atoms("resnum 30-150")
    new_prot = MolSys.from_atomsel(atomsel)

    np.testing.assert_equal(new_prot.positions, atomsel.positions)
    np.testing.assert_equal(new_prot.ix + 435, atomsel.ix)
    assert len(new_prot.trajectory) == len(atomsel.universe.trajectory)

    # chiLife MolSys test
    atomsel = prot.select_atoms("resnum 30-150")
    new_prot = MolSys.from_atomsel(atomsel)

    np.testing.assert_equal(new_prot.positions, atomsel.positions)
    np.testing.assert_equal(new_prot.ix + 435, atomsel.ix)
    assert len(new_prot.trajectory) == len(atomsel.universe.trajectory)


def test_from_atomsel_without_internal_bonds(prot):
    prot.add_bonds(np.array([[0, 1]]))
    selection = MolSys.from_atomsel(prot.atoms[1:3])

    assert selection.bonds.shape == (0, 2)


def test_ResidueSelection_iter():
    prot = MolSys.from_pdb("test_data/1a2w.pdb")
    chain_B = prot.select_atoms("chain B")
    for res in chain_B.residues:
        assert res.chain == "B"
        assert np.all(res.atoms.chains == "B")


def test_ResidueSelection_iter2():
    protein = chilife.MolSys.from_pdb("test_data/1ubq.pdb").select_atoms("protein")
    ids = [res.resid for res in protein.residues]
    np.testing.assert_equal(ids, np.arange(1, 77))


@pytest.mark.parametrize(
    ("molsys", "slice1", "slice2"),
    (
        ("prot", slice(0, 10), slice(10, 20)),
        ("prot", slice(10, 20), slice(0, 10)),
    ),
)
def test_add_molsys(molsys, slice1, slice2, request):
    molsys = request.getfixturevalue(molsys)

    tasel1 = molsys.atoms[:10]
    tasel2 = molsys.atoms[10:20]

    # combined = tasel1 + tasel2

    combined = concat_molsys(tasel1, tasel2)

    np.testing.assert_equal(
        combined.positions, np.concatenate((tasel1.positions, tasel2.positions))
    )

    np.testing.assert_equal(
        combined.names, np.concatenate((tasel1.names, tasel2.names))
    )


def test_add_molsys_bonds():
    msys1 = MolSys.from_sdf("test_data/dAdo1.sdf")
    msys1.chain = "X"
    msys2 = MolSys.from_cif("test_data/7o1o.cif")
    msys2 = msys2.select_atoms("not resname SAH")

    molsys = msys2 + msys1

    np.testing.assert_equal(
        molsys.positions, np.concatenate((msys2.positions, msys1.positions))
    )

    np.testing.assert_equal(molsys.names, np.concatenate((msys2.names, msys1.names)))

    ans = np.concatenate((msys2.bond_atom_names, msys1.bond_atom_names))
    np.testing.assert_equal(molsys.bond_atom_names, ans)

    ans = np.concatenate((msys2.bond_types, msys1.bond_types))
    np.testing.assert_equal(molsys.bond_types, ans)


def test_res_to_ccd():
    prot = MolSys.from_cif("test_data/2jvc.cif")
    res = prot.residues[2]

    ccd = res_to_ccd(res)
    official_ccd = chilife.bio_ccd["LEU"]

    for k, v in ccd["chem_comp_atom"].items():
        if k == "pdbx_aromatic_flag":
            continue
        ans = official_ccd["chem_comp_atom"][k]
        assert all(vi in ans for vi in v)

    for k, v in ccd["chem_comp_bond"].items():
        if k == "pdbx_aromatic_flag":
            continue

        ans = official_ccd["chem_comp_bond"][k]
        if k == "value_order":
            ans = [a.lower() for a in ans]

        assert all(vi in ans for vi in v)


def test_add_bonds(prot):
    bonds = chilife.guess_bonds(prot.coords, prot.atypes)
    prot.add_bonds(bonds)

    assert np.all(prot.bonds == bonds)


def test_bonds_from_atomsel():
    ans = chilife.bio_ccd["PRO"]["chem_comp_bond"]
    ans = {(a, b) for a, b in zip(ans["atom_id_1"], ans["atom_id_2"])}

    mol = MolSys.from_cif("test_data/2jvc.cif")
    res = mol.residues[42]

    ba_names = res.bond_atom_names
    for a1, a2 in ba_names:
        assert (a1, a2) in ans or (a2, a1) in ans


def test_from_cif():
    mol = MolSys.from_cif("test_data/2jvc.cif")

    with np.load("test_data/from_cif_ans.npz") as f:
        ans = dict(f)

    np.testing.assert_almost_equal(mol.trajectory.coordinate_array, ans["coords"])
    np.testing.assert_equal(mol.names, ans["anames"])
    np.testing.assert_equal(mol.resnames, ans["resnames"])
    np.testing.assert_equal(mol.segids, ans["segids"])
    np.testing.assert_equal(mol.entity_ids, ans["entity_ids"])
    np.testing.assert_almost_equal(mol.charges, ans["charges"])
    np.testing.assert_equal(mol.chiral, ans["chiral"])


def test_from_sdf():
    mol = MolSys.from_sdf("test_data/dAdo.sdf")

    with np.load("test_data/from_sdf_ans.npz") as f:
        ans = dict(f)

    np.testing.assert_almost_equal(mol.trajectory.coordinate_array, ans["coords"])
    np.testing.assert_equal(mol.names, ans["anames"])
    np.testing.assert_equal(mol.resnames, ans["resnames"])
    np.testing.assert_equal(mol.segids, ans["segids"])
    np.testing.assert_equal(mol.entity_ids, ans["entity_ids"])
    np.testing.assert_almost_equal(mol.charges, ans["charges"])
    np.testing.assert_equal(mol.chiral, ans["chiral"])


def test_write_cif():
    mysys = MolSys.from_cif("test_data/2jvc.cif")
    mysys.write_cif("test_cif.cif")

    with open("test_data/write_cif.cif", "r") as f:
        lines = [
            line for line in f.readlines() if not line.startswith("_software.version")
        ]
        ans = hashlib.md5("".join(lines).encode("utf-8")).hexdigest()

    with open("test_cif.cif", "r") as f:
        lines = [
            line for line in f.readlines() if not line.startswith("_software.version")
        ]
        test = hashlib.md5("".join(lines).encode("utf-8")).hexdigest()

    assert ans == test
    os.remove("test_cif.cif")


def test_write_cif2():
    mysys = MolSys.from_cif("test_data/7o1o.cif")
    mysys.write_cif("test_cif.cif")

    with open("test_data/write_cif2.cif", "r") as f:
        lines = [
            line for line in f.readlines() if not line.startswith("_software.version")
        ]
        ans = hashlib.md5("".join(lines).encode("utf-8")).hexdigest()

    with open("test_cif.cif", "r") as f:
        lines = [
            line for line in f.readlines() if not line.startswith("_software.version")
        ]
        test = hashlib.md5("".join(lines).encode("utf-8")).hexdigest()

    assert ans == test
    os.remove("test_cif.cif")


def test_write_sdf():
    mol = MolSys.from_sdf("test_data/dAdo.sdf")
    mol.write_sdf("test_sdf.sdf")

    with open("test_data/write_sdf.sdf", "r") as f:
        ans_str = f.read()
        ans_str = ans_str.replace("1.2.2", "version")
        ans = hashlib.md5(ans_str.encode("utf-8")).hexdigest()

    with open("test_sdf.sdf", "r") as f:
        test_str = f.read()
        test_str = test_str.replace(chilife.__version__, "version")
        test = hashlib.md5(test_str.encode("utf-8")).hexdigest()

    assert ans == test
    os.remove("test_sdf.sdf")


def test_use_ccd():
    mol = MolSys.from_pdb("test_data/7o1o.pdb", use_ccd=chilife.bio_ccd)
    assert len(mol.bonds) == 5863
    assert chilife.BondType.DOUBLE in mol.bond_types


def test_from_cif_struct_conn():
    """Inter-residue bonds recorded in `_struct_conn` (metalc in 7o1o) should land on MolSys."""
    mol = MolSys.from_cif("test_data/7o1o.cif")

    def _atom_idx(chain, resnum, atom_name):
        matches = np.argwhere(
            (mol.chains == chain)
            & (mol.resnums == resnum)
            & (np.char.strip(mol.names.astype(str)) == atom_name)
        ).flatten()
        assert len(matches) == 1, f"ambiguous/missing atom {chain} {resnum} {atom_name}"
        return int(matches[0])

    # Expected metalc bonds from tests/test_data/7o1o.cif (ptnr1 -> ptnr2).
    expected = [
        (_atom_idx("A", 63, "SG"), _atom_idx("A", 415, "FE2")),
        (_atom_idx("A", 67, "SG"), _atom_idx("A", 415, "FE3")),
        (_atom_idx("A", 70, "SG"), _atom_idx("A", 415, "FE1")),
        (_atom_idx("A", 401, "N"), _atom_idx("A", 402, "FE")),
        (_atom_idx("A", 401, "SG"), _atom_idx("A", 402, "FE")),
        (_atom_idx("A", 401, "OXT"), _atom_idx("A", 402, "FE")),
        (_atom_idx("A", 408, "N"), _atom_idx("A", 415, "FE4")),
        (_atom_idx("A", 408, "OXT"), _atom_idx("A", 415, "FE4")),
    ]

    bond_set = {tuple(b) for b in mol.bonds.tolist()}
    for i1, i2 in expected:
        assert tuple((i1, i2)) in bond_set


def test_write_cif_emits_struct_conn():
    """An explicit cross-residue bond added to a MolSys shows up in the written _struct_conn loop."""
    mol = MolSys.from_cif("test_data/2jvc.cif")

    i1 = int(np.argwhere(mol.names == "N").flatten()[0])
    i2 = int(np.argwhere(mol.names == "C").flatten()[-1])
    expected_conn = "covale"

    assert mol.resindices[i1] != mol.resindices[i2]
    mol.add_bond([i1, i2], bond_type=chilife.BondType.SINGLE)

    mol.write_cif("test_cif_sc.cif")

    with open("test_cif_sc.cif", "r") as f:
        content = f.read()

    assert "_struct_conn.id" in content
    # Verify the expected conn_type_id shows up on a data line (not a key line).
    data_lines = [
        ln
        for ln in content.splitlines()
        if ln.startswith(expected_conn) and "_struct_conn" not in ln
    ]
    assert len(data_lines) == 1
    assert (
        data_lines[0]
        == "covale1 covale ? ? A GLY 1 N ? ? ? 1_555 A GLY 1 A VAL 82 C ? ? 1_555 A VAL 82 ? ? ? ? ? ? ? ? sing ?"
    )
    os.remove("test_cif_sc.cif")


def test_struct_conn_skips_polymer_link():
    """The auto-inferred polymer peptide C-N bond must not be emitted into _struct_conn."""
    mol = MolSys.from_cif("test_data/2jvc.cif")
    mol.write_cif("test_cif_poly.cif")
    try:
        with open("test_cif_poly.cif", "r") as f:
            content = f.read()
        # If there are no struct_conn rows at all, the loop should be absent entirely (the
        # write_cif `del_list` path drops empty entries).
        if "_struct_conn.id" in content:
            data_lines = [
                ln
                for ln in content.splitlines()
                if (
                    ln.startswith("covale")
                    or ln.startswith("disulf")
                    or ln.startswith("metalc")
                )
                and "_struct_conn" not in ln
            ]
            # Each data line must not be a simple backbone C-N pair between consecutive residues.
            for ln in data_lines:
                parts = ln.split()
                # columns: id conn_type flag pdbxid asym1 comp1 seq1 atom1 alt1 icode1 std sym1
                #          asym2 comp2 seq2 atom2 alt2 icode2 auth_a1 auth_c1 auth_s1
                #          auth_a2 auth_c2 auth_s2 sym2 ...
                atom1, atom2 = parts[7], parts[15]
                auth_s1, auth_s2 = int(parts[20]), int(parts[23])
                is_backbone = {atom1, atom2} == {"C", "N"}
                is_consecutive = abs(auth_s1 - auth_s2) == 1
                assert not (is_backbone and is_consecutive), (
                    f"polymer peptide link leaked into struct_conn: {ln}"
                )
    finally:
        os.remove("test_cif_poly.cif")


def test_roundtrip():
    struct = MolSys.from_cif("test_data/1hvr.cif")
    struct.write_cif("1hvr_xl.cif")
    xl_struct = MolSys.from_cif("1hvr_xl.cif")

    assert len(xl_struct.atoms) == len(struct.atoms)

    np.testing.assert_equal(struct.names, xl_struct.names)
    np.testing.assert_equal(struct.atypes, xl_struct.atypes)
    np.testing.assert_equal(struct.resnums, xl_struct.resnums)
    np.testing.assert_equal(struct.resnames, xl_struct.resnames)
    np.testing.assert_equal(struct.chains, xl_struct.chains)
    np.testing.assert_equal(struct.segids, xl_struct.segids)
    np.testing.assert_almost_equal(struct.coords, xl_struct.coords)

    assert len(xl_struct.bonds) == len(struct.bonds)
    np.testing.assert_equal(xl_struct.bonds, struct.bonds)
    np.testing.assert_equal(xl_struct.bond_types, struct.bond_types)

    os.remove("1hvr_xl.cif")
