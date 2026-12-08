import hashlib, os, pickle
from functools import partial
import numpy as np
import chilife
import pytest
import MDAnalysis as mda

ubq = mda.Universe("test_data/1ubq.pdb", in_memory=True)
U = mda.Universe("test_data/1omp.pdb", in_memory=True)
exou = mda.Universe("test_data/3tu3.pdb", in_memory=True)
traj = mda.Universe('test_data/xlsavetraj.pdb', in_memory=True)


def test_from_mda():
    res16 = U.residues[16]
    ensemble = chilife.RotamerEnsemble.from_mda(res16, eval_clash=False)
    ensemble.save_pdb("test_data/test_from_MDA.pdb")

    with open("test_data/ans_from_MDA.pdb", "r") as f:
        ans = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    with open("test_data/test_from_MDA.pdb", "r") as f:
        test = hashlib.md5(f.read().encode("utf-8")).hexdigest()

    os.remove("test_data/test_from_MDA.pdb")
    assert ans == test


def test_with_sample():
    np.random.seed(200)

    SL = chilife.SpinLabel("R1C", 28, ubq, sample=2000)

    with np.load('test_data/withsample.npz') as f:
        ans = {key: f[key] for key in f}
    
    np.testing.assert_almost_equal(SL._coords, ans['coords'])
    np.testing.assert_almost_equal(SL.weights, ans['weights'])
    np.testing.assert_almost_equal(SL.dihedrals, ans['dihedrals'])

    assert len(SL._coords) == len(SL.internal_coords)


def test_sample_partial():
    np.random.seed(200)
    SL = chilife.RotamerEnsemble("R1M", 28, ubq, sample=200, dihedral_sigmas=[0, 0, 0, np.inf, np.inf])


def test_update():
    SL1= chilife.RotamerEnsemble('R1M', 28, ubq, eval_clash=True)
    SL2 = chilife.RotamerEnsemble('R1M', 28, U, eval_clash=True)
    maxdiff = np.linalg.norm(SL1.origin - SL2.origin).max()
    assert maxdiff > 1

    SL1.protein = U
    SL1.update()

    np.testing.assert_allclose(SL1.coords, SL2.coords, rtol=1e-5)
    np.testing.assert_allclose(SL1.dihedrals, SL2.dihedrals, rtol=1e-5)
    np.testing.assert_allclose(SL1.weights, SL2.weights, rtol=1e-5)


def test_user_label():
    SL = chilife.SpinLabel("TRT", 28, ubq, "A")
    chilife.save("28TRT.pdb", SL, KDE=False)

    with open("test_data/28TRT.pdb", "r") as f:
        nohstring1 = "".join((line for line in f.readlines() if line[76:79].strip() != 'H'))
        ans = hashlib.md5(nohstring1.encode('utf-8')).hexdigest()

    with open("28TRT.pdb", "r") as f:
        nohstring2 = "".join((line for line in f.readlines() if line[76:79].strip() != 'H'))
        test = hashlib.md5(nohstring2.encode('utf-8')).hexdigest()

    os.remove("28TRT.pdb")

    assert test == ans


def test_save_pkl():
    Lys = chilife.RotamerEnsemble("LYS")

    with open("test_data/Lys.pkl", "wb") as f:
        pickle.dump(Lys, f)

    with open("test_data/Lys.pkl", "rb") as f:
        reload = pickle.load(f)

    os.remove("test_data/Lys.pkl")

    assert Lys == reload


def test_save_pkl_2():
    res16 = U.residues[16]
    ensemble = chilife.RotamerEnsemble.from_mda(res16)
    with open("test_data/res16.pkl", "wb") as f:
        pickle.dump(ensemble, f)

    with open("test_data/res16.pkl", "rb") as f:
        reload = pickle.load(f)

    assert ensemble == reload
    os.remove("test_data/res16.pkl")


def test_sample():
    np.random.seed(200)
    K48 = chilife.RotamerEnsemble.from_mda(ubq.residues[47])
    coords, weight = K48.sample(off_rotamer=True)

    wans = 0.0037019925960148086
    cans = np.array([[20.77616997, 27.91837091, 22.58570111],
                     [21.54999924, 26.79599953, 23.13299942],
                     [23.0206485, 27.0550092, 22.93078193],
                     [23.37644897, 27.58812968, 21.8904905],
                     [21.15629518, 25.50497174, 22.4126503],
                     [21.34521519, 25.68632661, 20.90442573],
                     [21.22299621, 24.32818375, 20.20894974],
                     [22.27437294, 23.37093058, 20.77334076],
                     [22.37505255, 22.18807536, 19.90671122]])

    np.testing.assert_almost_equal(coords, cans, decimal=6)
    assert weight == wans


def test_multisample():
    R1M = chilife.SpinLabel.from_wizard("R1M", site=48, protein=ubq, to_find=10000)


@pytest.mark.parametrize("res", chilife.SUPPORTED_RESIDUES)
def test_lib_distribution_persists(res):
    if res in chilife.USER_dLIBRARIES:
        return None
    elif res in chilife.USER_LIBRARIES:
        L1 = chilife.SpinLabel(res)
        L2 = chilife.SpinLabel(res, sample=100)
    else:
        L1 = chilife.RotamerEnsemble(res)
        L2 = chilife.RotamerEnsemble(res, sample=100)

    np.testing.assert_almost_equal(L1._rdihedrals, L2._rdihedrals)
    np.testing.assert_almost_equal(L1._rsigmas, L2._rsigmas)
    np.testing.assert_almost_equal(L1._weights, L2._weights)


methods = {"rosetta": np.array([[37.48119755, 25.73845177, 14.58725025],
                                [38.79399872, 25.76099968, 13.88000011],
                                [38.72872968, 26.58183116, 12.62501783],
                                [39.70399857, 27.34600067, 12.27700043]]),
           "bisect": np.array([[37.47976073, 25.7405822 , 14.58464153],
                               [38.79399872, 25.76099968, 13.88000011],
                               [38.73227959, 26.58109478, 12.62435692],
                               [39.70399857, 27.34600067, 12.27700043]]),
           "mmm": np.array([[37.47833189, 25.74271275, 14.5820287 ],
                            [38.79399872, 25.76099968, 13.88000011],
                            [38.73583004, 26.5803534 , 12.62370364],
                            [39.70399857, 27.34600067, 12.27700043]]),
           "fit": None}


@pytest.mark.parametrize(("method"), methods)
def test_alignment_method(method):
    if method == "fit":
        with pytest.raises(NotImplementedError) as e_info:
            SL = chilife.SpinLabel("R1C", site=28, protein=ubq, alignment_method=method, eval_clash=False)

    else:
        SL = chilife.SpinLabel("R1C", site=28, protein=ubq, alignment_method=method)
        np.testing.assert_allclose(SL.backbone, methods[method])


def test_catch_unused_kwargs():
    with pytest.raises(TypeError) as e_info:
        SL = chilife.SpinLabel("R1C", site=28, protein=ubq, fake_keyword="mmm")
    assert (
            str(e_info.value) == "Got unexpected keyword argument(s): fake_keyword"
    )


def test_guess_chain():
    anf = mda.Universe("test_data/1anf.pdb", in_memory=True)
    SL = chilife.SpinLabel.from_mmm("R1M", 20, energy_func=chilife.ljEnergyFunc(forgive=0.9))


@pytest.mark.parametrize(("resi", "ans"), ((20, "A"), (206, "B")))
def test_guess_chain2(resi, ans):
    SL = chilife.SpinLabel("R1C", resi, exou)
    assert SL.chain == ans


@pytest.mark.parametrize("resi", (100, 344))
def test_guess_chain_fail(resi):
    with pytest.raises(ValueError) as e_info:
        SL = chilife.SpinLabel("R1C", resi, exou)


def test_mem_sample():
    SL1 = chilife.SpinLabel('R1M', 28, ubq, sample=10000)
    print('booger')


def test_label_as_library():
    R1C = chilife.RotamerEnsemble("R1C", site=28, protein=ubq, eval_clash=False)
    R1C_SL = chilife.SpinLabel("R1C", site=28, protein=ubq, eval_clash=False)
    np.testing.assert_equal(R1C.coords, R1C_SL.coords)
    np.testing.assert_equal(R1C.weights, R1C_SL.weights)
    np.testing.assert_equal(R1C.internal_coords.trajectory.coords, R1C_SL.internal_coords.trajectory.coords)


def test_coord_setter():
    R1C1 = chilife.RotamerEnsemble("R1C", site=28, protein=ubq)
    R1C2 = chilife.RotamerEnsemble("R1C", site=29, protein=ubq)

    R1C1.coords = R1C2.coords

    np.testing.assert_allclose(R1C1.coords, R1C2.coords)
    np.testing.assert_allclose(R1C1.dihedrals, R1C2.dihedrals, rtol=1e-6)

    for ic1, ic2 in zip(R1C1.internal_coords, R1C2.internal_coords):
        assert np.max(np.abs(np.cos(ic1.z_matrix[R1C1.ic_mask]) - np.cos(ic2.z_matrix[R1C2.ic_mask]))) < 0.03

    for ic1, ic2 in zip(R1C1.internal_coords, R1C2.internal_coords):
        assert np.max(np.abs(ic1.coords[R1C1.ic_mask] - ic2.coords[R1C2.ic_mask])) < 0.11

    for key in 'ori', 'mx':
        np.testing.assert_almost_equal(R1C1.internal_coords.chain_operators[0][key],
                                       R1C2.internal_coords.chain_operators[0][key])


def test_coord_setter2():
    R1C1 = chilife.RotamerEnsemble("R1C", site=28, protein=ubq, sample=100)
    R1C2 = chilife.RotamerEnsemble("R1C", site=28, protein=ubq, sample=100)
    R1C1.coords = R1C2.coords[:, R1C2.side_chain_idx]

    np.testing.assert_allclose(R1C1.coords, R1C2.coords)
    np.testing.assert_allclose(R1C1.dihedrals, R1C2.dihedrals)


def test_dihedral_setter():
    R1C1 = chilife.RotamerEnsemble("R1C", site=28, protein=ubq, sample=100)
    R1C2 = chilife.RotamerEnsemble("R1C", site=28, protein=ubq, sample=100)

    R1C1.dihedrals = R1C2.dihedrals

    np.testing.assert_allclose(R1C1.coords, R1C2.coords)
    np.testing.assert_allclose(R1C1.dihedrals, R1C2.dihedrals)


def test_H_dihedral_setter():
    R1M = chilife.SpinLabel('R1M', 28, ubq, use_H=True)
    R1M2 = chilife.SpinLabel('R1M', 28, ubq, use_H=True)

    R1M.dihedrals = R1M.dihedrals + [180, 0, 0, 0, 0]

    Hidx = np.argwhere(R1M.atom_names == 'HA').flatten()

    np.testing.assert_allclose(R1M.coords[:, Hidx], R1M2.coords[:, Hidx])


def test_dihedral_setter_no_protein():
    R1M = chilife.SpinLabel('R1M', use_H=True)
    R1M2 = chilife.SpinLabel('R1M', use_H=True)
    R1M2.name += '2'

    R1M.dihedrals = R1M.dihedrals + [180, 0, 0, 0, 0]
    sorted_idxs = np.argsort(R1M.weights)[::-1]

    # Assert that the backbone does not move when
    np.testing.assert_allclose(R1M.aln, R1M2.aln)
    ic = R1M.internal_coords
    ic_angles = np.rad2deg([ic.get_dihedral(1, ['N', 'CA', 'CB', 'SG']) for ts in ic.trajectory])
    assert np.max(np.abs((ic_angles - R1M.dihedrals[:, 0])) % 360) < 1e-6
    assert np.max(np.abs(np.abs(ic_angles - R1M2.dihedrals[:, 0]) % 360  - 180)) < 1e-6


def test_get_sasa():
    R1C = chilife.RotamerEnsemble("R1C")
    sasas = R1C.get_sasa()
    sasans = np.load('test_data/sasas.npy')
    np.testing.assert_allclose(sasas, sasans)


def test_default_dihedral_sigmas():
    rotlib = chilife.read_bbdep('R1C', -60, -50)
    SL = chilife.SpinLabel('R1C')
    np.testing.assert_allclose(rotlib['sigmas'][rotlib['sigmas'] != 0], SL.sigmas[SL.sigmas != 35.])


def test_construct_with_dihedral_sigmas():
    SL = chilife.SpinLabel('R1C', dihedral_sigmas=25)
    assert np.all(SL.sigmas == 25.)
    assert SL.sigmas.shape == (len(SL), len(SL.dihedral_atoms))


def test_construct_with_array_of_dihedral_sigmas():
    set_sigmas = [10, 20, 30, 40, 50]
    SL = chilife.SpinLabel('R1C', dihedral_sigmas=set_sigmas)
    for i in range(5):
        assert np.all(SL.sigmas[:, i] == set_sigmas[i])

    assert SL.sigmas.shape == (len(SL), len(SL.dihedral_atoms))


def test_construct_with_full_array_of_dihedral_sigmas():
    set_sigmas = np.random.rand(148, 5)
    SL = chilife.SpinLabel('R1C', dihedral_sigmas=set_sigmas)
    np.testing.assert_allclose(set_sigmas, SL.sigmas)


def test_dihedral_sigmas_fail():
    with pytest.raises(ValueError):
        SL = chilife.SpinLabel('R1C', dihedral_sigmas=[5, 2, 1])


def test_set_dihedral_sigmas():
    SL = chilife.SpinLabel('R1M')
    assert np.all(SL.sigmas == 35.)

    SL.set_dihedral_sampling_sigmas(25)
    assert np.all(SL.sigmas == 25.)


def test_clash_radius():
    RL = chilife.SpinLabel('TRT')
    assert RL.clash_radius == np.linalg.norm(RL.coords - RL.clash_ori, axis=-1).max() + 5


def test_nataa():
    SL = chilife.SpinLabel('R1M', 28, ubq)
    assert SL.nataa == 'A'


def test_from_trajectory():
    RE1 = chilife.RotamerEnsemble.from_trajectory(traj, 232, burn_in=0)
    RE2 = chilife.RotamerEnsemble.from_trajectory(traj, 231, burn_in=0)
    RE3 = chilife.RotamerEnsemble.from_trajectory(traj, 230, burn_in=0)

    assert len(RE1) == 1
    assert len(RE2) == 1
    assert len(RE3) == 10

    assert RE1.res == 'TRP'
    assert RE2.res == 'ALA'
    assert RE3.res == 'TRP'

    np.testing.assert_almost_equal(RE1.dihedrals, np.array([[-72.49934635, 164.56177856]]), decimal=5)
    np.testing.assert_almost_equal(RE2.dihedrals, np.array([[]]))
    np.testing.assert_almost_equal(RE3.dihedrals, np.array([[-176.38805 ,  -20.152264],
                                                            [-176.38805 ,  -52.83812 ],
                                                            [-176.38805 , -111.394165],
                                                            [-176.38805 ,   73.81698 ],
                                                            [-176.38805 , -134.54898 ],
                                                            [-176.38805 ,  118.280266],
                                                            [-176.38805 ,  164.5945  ],
                                                            [  62.16344 ,  -93.79344 ],
                                                            [ -69.9084  ,  -39.25944 ],
                                                            [ -69.9084  ,  161.67407 ]]), decimal=4)

    SL1 = chilife.SpinLabel.from_trajectory(traj, 238, burn_in=0, spin_atoms=['N1', 'O1'])
    assert np.all(SL1.spin_atoms == np.array(['N1', 'O1']))


def test_spin_from_traj():
    SL1 = chilife.RotamerEnsemble.from_trajectory(traj, 238, burn_in=0)
    np.testing.assert_equal(SL1.spin_atoms, ['N1', 'O1'])
    np.testing.assert_equal(SL1.spin_weights, [0.5, 0.5])


def test_from_traj_to_rotlib():
    U = chilife.load_protein('test_data/traj_io.pdb', 'test_data/traj_io.xtc')
    SL1 = chilife.RotamerEnsemble.from_trajectory(U, 2, chain='A')
    SL1.to_rotlib('___')
    SL2 = chilife.RotamerEnsemble('CYR', rotlib='___')
    os.remove('____rotlib.npz')

    # Ensure there is a rotamer for each frame
    assert len(SL2) == len(U.trajectory)

    # Ensure the rotamer backbones are aligned to the CA atom
    np.testing.assert_allclose(SL2.coords[:, 1], 0)

    # Ensure the dihedrals have not changed
    np.testing.assert_allclose(SL1.dihedrals, SL2.dihedrals)


def test_from_traj_dihedrals():
    SL1 = chilife.RotamerEnsemble.from_trajectory(traj, 238, burn_in=0)
    np.testing.assert_equal(SL1.dihedral_atoms, [['N', 'CA', 'CB', 'SG'],
                                                 ['CA', 'CB', 'SG', 'SD'],
                                                 ['CB', 'SG', 'SD', 'CE'],
                                                 ['SG', 'SD', 'CE', 'C3'],
                                                 ['SD', 'CE', 'C3', 'C4']])

def test_from_traj_user_dihedrals():
    U = chilife.load_protein('test_data/traj_io.pdb', 'test_data/traj_io.xtc')
    dihedral_atoms = [['N', 'CA', 'CB', 'SG'],
                      ['CA', 'CB', 'SG', 'S1L'],
                      ['CB', 'SG', 'S1L', 'C1L'],
                      ['SG', 'S1L', 'C1L', 'C1R'],
                      ['S1L', 'C1L', 'C1R', 'C1']]
    RL1 = chilife.RotamerEnsemble.from_trajectory(U, 2, chain='A', dihedral_atoms=dihedral_atoms)
    np.testing.assert_equal(RL1.dihedral_atoms, dihedral_atoms)

def test_from_traj_guess_dihedrals():
    U = chilife.load_protein('test_data/traj_io.pdb', 'test_data/traj_io.xtc')
    dihedral_atoms = [['N', 'CA', 'CB', 'SG'],
                      ['CA', 'CB', 'SG', 'S1L'],
                      ['CB', 'SG', 'S1L', 'C1L'],
                      ['SG', 'S1L', 'C1L', 'C1R'],
                      ['S1L', 'C1L', 'C1R', 'C2R']]
    RL1 = chilife.RotamerEnsemble.from_trajectory(U, 2, chain='A')
    np.testing.assert_equal(RL1.dihedral_atoms, dihedral_atoms)


def test_from_traj_mobile_bb():
    U = chilife.load_protein('test_data/traj_io.pdb', 'test_data/traj_io.xtc')
    RL1 = chilife.RotamerEnsemble.from_trajectory(U, 2, chain='A')
    test = np.squeeze(RL1.coords[:, RL1.aln_idx])
    ans = np.load('test_data/from_traj_mobile_bb.npy')
    np.testing.assert_almost_equal(test, ans)


def test_intra_fit():
    U = chilife.load_protein('test_data/traj_io.pdb', 'test_data/traj_io.xtc')
    RL1 = chilife.RotamerEnsemble.from_trajectory(U, 2, chain='A')
    RL1.intra_fit()
    bbs = np.squeeze(RL1.coords[:, RL1.aln_idx])
    bbref = RL1.aln

    assert np.all(np.linalg.norm(bbs - bbref, axis=(1, 2)) < 0.2)


def test_to_rotlib():

    # Generate rotamer library from trajectory
    RE = chilife.RotamerEnsemble.from_trajectory(traj, 230, burn_in=0)
    RE.to_rotlib('Test')
    
    # Build rotamer ensemble from new rotamer library
    RE2 = chilife.RotamerEnsemble('TRP', rotlib='Test')

    # Load new rotamer libary, then delete file
    with np.load(f"Test_rotlib.npz", allow_pickle=True) as f:
        rotlib_test = dict(f)

    os.remove('Test_rotlib.npz')

    # Load previously saved reference rotamer libary
    with np.load(f"test_data/Test_rotlib.npz", allow_pickle=True) as f:
        rotlib_reference = dict(f)

    assert RE2.res == 'TRP'
    assert len(RE2) == 10

    np.testing.assert_almost_equal(RE2.dihedrals, np.array([[-176.38805 ,  -20.152264],
                                                            [-176.38805 ,  -52.83812 ],
                                                            [-176.38805 , -111.394165],
                                                            [-176.38805 ,   73.81698 ],
                                                            [-176.38805 , -134.54898 ],
                                                            [-176.38805 ,  118.280266],
                                                            [-176.38805 ,  164.5945  ],
                                                            [  62.16344 ,  -93.79344 ],
                                                            [ -69.9084  ,  -39.25944 ],
                                                            [ -69.9084  ,  161.67407 ]]), decimal=4)

    np.testing.assert_almost_equal(rotlib_test['coords'], rotlib_reference['coords'], decimal=5)
    np.testing.assert_almost_equal(rotlib_test['weights'], rotlib_reference['weights'], decimal=5)
    np.testing.assert_almost_equal(rotlib_test['dihedrals'], rotlib_reference['dihedrals'], decimal=4)


def test_sample_persists():
    rot1 = chilife.RotamerEnsemble('ARG', 28, ubq)
    rot2 = chilife.RotamerEnsemble('ARG', 28, ubq, eval_clash=True)

    np.random.seed(10)
    x = rot1.sample()

    np.random.seed(10)
    y = rot2.sample()

    np.testing.assert_allclose(x[0], y[0])
    assert x[1] == y[1]


def test_trim_false():
    rot1 = chilife.RotamerEnsemble('ARG', 28, ubq)
    rot2 = chilife.RotamerEnsemble('ARG', 28, ubq, trim=False)
    rot3 = chilife.RotamerEnsemble('ARG', 28, ubq, eval_clash=False)

    assert len(rot2) == len(rot3)
    most_probable = np.sort(rot2.weights)[::-1][:len(rot1)]
    most_probable /= most_probable.sum()
    np.testing.assert_almost_equal(rot1.weights, most_probable)
    assert np.any(np.not_equal(rot2.weights, rot3.weights))

def test_min_callback():
    vals = []
    ivals = []
    def my_callback(val, i):
        vals.append(val)
        ivals.append(i)

    SL1 = chilife.RotamerEnsemble('ARG', 28, ubq)
    SL1.minimize(callback=my_callback)

    assert len(vals) > 0
    assert len(ivals) > 0


def test_copy_custom_lib():
    XYZ41 = chilife.SpinLabel('XYZ', 28, ubq, rotlib='test_data/usr_rtlb/XYZ_rotlib.npz')
    x2 = XYZ41.copy()

    assert x2 is not XYZ41
    assert x2.coords is not XYZ41.coords
    assert x2.internal_coords is not XYZ41.internal_coords
    assert x2.weights is not XYZ41.weights


def test_from_wizard_custom_rotlib():
    np.random.seed(0)
    A28NBA = chilife.SpinLabel.from_wizard('TES', 28, ubq, rotlib='test_data/usr_rtlb/NBA_rotlib.npz')
    ans = np.load('test_data/from_wiz_cust.npy')
    np.testing.assert_almost_equal(A28NBA.coords, ans, decimal=5)


def test_name():
    ubqs = ubq.select_atoms('resnum 8-70')
    SL1 = chilife.SpinLabel('R1M', 28, ubqs)
    assert SL1.name == 'A28R1M'


def test_ignore_waters():
    ub = chilife.fetch('1ubq')
    RL1 = chilife.RotamerEnsemble('ARG', 28, ub)
    RL2 = chilife.RotamerEnsemble('ARG', 28, ub, ignore_waters=False)

    assert len(RL1) != len(RL2)

    ans = np.load('test_data/ignore_waters.npy')
    np.testing.assert_almost_equal(RL2.coords, ans, decimal=5)


@pytest.mark.parametrize(('resn', 'ans'), (('HID', 17), ('HIP', 18), ('HIE', 17), ('ASH', 13),
                                           ('GLH', 16), ('CYM', 10), ('LYN', 21), ('TYM', 20)))
def test_alt_prot(resn, ans):
    RL = chilife.RotamerEnsemble(resn, 28, ubq, use_H=True)
    assert len(RL.atom_names) == ans
    assert RL.res == resn

@pytest.mark.parametrize('res', ('HID', 'HIE', 'ASH', 'GLH', 'CYM', 'LYN', 'HIP', 'TYM'))
def test_from_mda_alt_prot(res):
    mda_residue = mda.Universe(f'test_data/{res.lower()}.pdb').residues[0]
    assert mda_residue.resname != res
    RL = chilife.RotamerEnsemble.from_mda(mda_residue, use_H=True)
    assert RL.res == res


def test_partition_matches_reweighting():
    # Same ensemble without clash evaluation gives the free-label weights and the external energies
    free = chilife.SpinLabel('R1M', 28, ubq, eval_clash=False, trim=False)
    assert free.partition is None
    energies = free.energy_func(free)

    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    boltzmann = np.exp(-energies / (chilife.scoring.GAS_CONST * SL.temp))
    ans = np.sum(free.weights * boltzmann) / np.sum(free.weights)

    assert isinstance(SL.partition, float)
    np.testing.assert_allclose(SL.partition, ans, rtol=1e-10)
    np.testing.assert_allclose(SL.log_partition, np.log(ans), rtol=1e-10)


def test_reevaluation_does_not_double_count():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    log_z, weights = SL.log_partition, SL.weights.copy()

    SL.evaluate()
    np.testing.assert_allclose(SL.log_partition, log_z, rtol=1e-12)
    np.testing.assert_allclose(SL.weights, weights, rtol=1e-12)

    # update() places the coordinates again, which changes the energies at single (float32) precision
    SL.update(no_lib=True)
    np.testing.assert_allclose(SL.log_partition, log_z, rtol=1e-4)
    np.testing.assert_allclose(SL.weights, weights, rtol=1e-4)

    # Without clash evaluation, update() resets the weights to the library and leaves no partition function
    SL.eval_clash = False
    SL.update()
    assert SL.log_partition is None
    assert SL.partition is None


def test_reevaluation_after_trim():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    z, weights = SL.partition, SL.weights.copy()
    keep_idx = np.argsort(weights)[::-1][:10]

    # Trimming does not change Z: trimmed rotamers keep contributing with the energies they had when trimmed
    SL.trim_rotamers(keep_idx=keep_idx)
    np.testing.assert_allclose(SL.partition, z, rtol=1e-10)
    SL.evaluate()
    np.testing.assert_allclose(SL.partition, z, rtol=1e-10)
    np.testing.assert_allclose(SL.weights, weights[keep_idx] / weights[keep_idx].sum(), rtol=1e-10)

    # Rotamers trimmed before clashes were evaluated contribute to the free label only
    SL.eval_clash = False
    SL.update()
    assert SL.partition is None
    SL.trim_rotamers(keep_idx=keep_idx)
    SL.evaluate()
    np.testing.assert_allclose(SL.partition, z * weights[keep_idx].sum(), rtol=1e-4)


def test_partition_buried_vs_exposed():
    buried = chilife.SpinLabel('R1M', 20, U)
    exposed = chilife.SpinLabel('R1M', 238, U)
    assert buried.partition < exposed.partition


def test_partition_none_without_clash_evaluation():
    assert chilife.SpinLabel('R1M').partition is None

    SL = chilife.SpinLabel('R1M', 28, ubq)
    assert SL.partition is not None

    # Minimization changes the weights without computing a partition function
    SL.minimize()
    assert SL.partition is None


def _log_partition(weights, energies, temp):
    return np.log(np.sum(weights * np.exp(-energies / (chilife.scoring.GAS_CONST * temp))) / np.sum(weights))


def test_minimize_starts_from_free_label():
    # Minimizing an evaluated ensemble gives the same weights as minimizing one that was never evaluated
    free = chilife.SpinLabel('R1M', 28, ubq, eval_clash=False, trim=False)
    lib_weights = free.weights.copy()
    free.minimize()

    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    SL.minimize()
    assert SL.partition is None
    np.testing.assert_allclose(SL.weights, free.weights, rtol=1e-6)

    # A later evaluation is relative to the library weights, with the energies of the minimized rotamers
    SL.evaluate()
    energies = SL.energy_func(SL)
    np.testing.assert_allclose(SL.log_partition, _log_partition(lib_weights, energies, SL.temp), rtol=1e-10)


def test_coords_setter_resets_free_label():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    n = len(SL)

    # Same number of rotamers: the new uniform weights, not the library weights, are those of the free label
    SL.coords = SL.coords.copy()
    assert SL.partition is None
    SL.evaluate()
    energies = SL.energy_func(SL)
    np.testing.assert_allclose(SL.log_partition, _log_partition(np.ones(n), energies, SL.temp), rtol=1e-10)

    SL.coords = SL.coords[:5].copy()
    SL.evaluate()
    energies = SL.energy_func(SL)
    np.testing.assert_allclose(SL.log_partition, _log_partition(np.ones(5), energies, SL.temp), rtol=1e-10)


def test_dihedrals_setter_partition():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    log_z = SL.log_partition

    # Same rotamers keep the free-label weights; the partition function is stale until the next evaluation
    SL.dihedrals = SL.dihedrals.copy()
    assert SL.partition is None
    SL.evaluate()
    np.testing.assert_allclose(SL.log_partition, log_z, rtol=1e-4)

    # A different number of rotamers gives uniform free-label weights
    with pytest.warns(UserWarning):
        SL.dihedrals = SL.dihedrals[:5].copy()
    assert SL.partition is None
    SL.evaluate()
    energies = SL.energy_func(SL)
    np.testing.assert_allclose(SL.log_partition, _log_partition(np.ones(5), energies, SL.temp), rtol=1e-10)


def test_trim_after_rotamers_replaced():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    SL.trim_rotamers(keep_idx=np.arange(10))
    SL.evaluate()

    with pytest.warns(UserWarning):
        SL.dihedrals = np.tile(SL.dihedrals[:1], (50, 1))
    SL.trim_rotamers(keep_idx=np.arange(40, 50))
    assert len(SL) == 10


def test_moving_to_site_clears_external_energies():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    log_z = SL.log_partition

    # Clash energies of the previous placement do not apply once the rotamers are moved
    SL.set_site(28)
    assert 'clash' not in SL.energies
    assert SL.partition is None
    SL.evaluate()
    np.testing.assert_allclose(SL.log_partition, log_z, rtol=1e-4)


def test_assigned_prior_weights_become_free_label():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    assert SL.partition is not None

    # Prior weights assigned after an evaluation remove the energy terms and are the reference for the next evaluation
    weights = np.random.default_rng(0).uniform(0.1, 1, len(SL))
    SL.prior_weights = weights
    assert SL.energies == {}
    assert SL.partition is None
    np.testing.assert_allclose(SL.weights, weights / weights.sum(), rtol=1e-12)

    SL.evaluate()
    energies = SL.energy_func(SL)
    expected, _ = chilife.scoring.reweight_rotamers(energies, SL.temp, weights / weights.sum())
    np.testing.assert_allclose(SL.weights, expected, rtol=1e-10)
    np.testing.assert_allclose(SL.log_partition, _log_partition(weights, energies, SL.temp), rtol=1e-10)

    # Prior weights that do not match the rotamers are reported as such
    SL.prior_weights = np.ones(len(SL) + 1)
    with pytest.raises(ValueError, match='rotamers but'):
        SL.evaluate()

    with pytest.raises(ValueError, match='non-negative'):
        SL.prior_weights = -np.ones(len(SL))


def test_assigning_weights_is_deprecated():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    weights = np.random.default_rng(0).uniform(0.1, 1, len(SL))
    with pytest.warns(DeprecationWarning, match='prior_weights'):
        SL.weights = weights
    np.testing.assert_array_equal(SL.prior_weights, weights)
    assert SL.energies == {}


def test_weights_are_read_only():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    with pytest.raises(ValueError, match='read-only'):
        SL.weights[0] = 1
    with pytest.raises(ValueError, match='read-only'):
        SL.weights /= 2
    with pytest.raises(ValueError, match='read-only'):
        SL.prior_weights[0] = 1
    with pytest.raises(ValueError, match='read-only'):
        SL.energies['clash'][0] = 1


def test_weights_follow_temperature():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    energies = SL.energies['clash']
    SL.temp = 350
    expected, log_z = chilife.scoring.reweight_rotamers(energies, 350, SL.prior_weights, log_partition=True)
    np.testing.assert_allclose(SL.weights, expected, rtol=1e-10)
    np.testing.assert_allclose(SL.log_partition, log_z, rtol=1e-10)


def test_infinite_energies_raise():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    weights = SL.weights.copy()
    with pytest.raises(ValueError, match='nonzero weight'):
        SL._set_energy('clash', np.full(len(SL), np.inf), chilife.base_classes.EXTERNAL)
    # The previous term is kept
    np.testing.assert_array_equal(SL.weights, weights)


def test_empty_ensemble():
    # Ensembles without rotamers, e.g. from from_wizard when no rotamer fits, are allowed
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    SL.prior_weights = np.ones(0)
    assert len(SL.weights) == 0
    SL._set_energy('clash', np.ones(0), chilife.base_classes.EXTERNAL)
    assert len(SL.weights) == 0
    assert SL.log_partition is None

    # Rotamers without any weight are not
    with pytest.raises(ValueError, match='non-negative'):
        SL.prior_weights = np.zeros(3)


def test_shallow_copy_does_not_share_energies():
    import copy

    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    log_z, weights, energies = SL.log_partition, SL.weights.copy(), SL.energies

    SL2 = copy.copy(SL)
    SL2._set_energy('minimization', np.linspace(0, 1, len(SL)), chilife.base_classes.MIXED)

    assert SL.energies.keys() == energies.keys()
    assert SL.log_partition == log_z
    np.testing.assert_array_equal(SL.weights, weights)


def test_trim_under_mixed_term_leaves_partition_undefined():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    # A mixed term replaces the clash term
    SL._set_energy('minimization', np.linspace(0, 10, len(SL)), chilife.base_classes.MIXED)
    assert set(SL.energies) == {'minimization'}
    SL.trim_rotamers(keep_idx=np.arange(10))

    # The trimmed rotamers have no known external energy, so evaluating does not give a partition function
    SL.evaluate()
    assert 'clash' in SL.energies
    assert SL.log_partition is None

    # New prior weights start a new ensemble description
    SL.prior_weights = np.ones(len(SL))
    SL.evaluate()
    energies = SL.energy_func(SL)
    np.testing.assert_allclose(SL.log_partition, _log_partition(np.ones(len(SL)), energies, SL.temp), rtol=1e-10)


def test_trim_keeps_prior_and_energies():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    prior, energies, log_z = SL.prior_weights.copy(), SL.energies['clash'].copy(), SL.log_partition
    keep_idx = np.argsort(SL.weights)[::-1][:5]
    SL.trim_rotamers(keep_idx=keep_idx)

    np.testing.assert_array_equal(SL.prior_weights, prior[keep_idx])
    np.testing.assert_array_equal(SL.energies['clash'], energies[keep_idx])
    expected, _ = chilife.scoring.reweight_rotamers(energies[keep_idx], SL.temp, prior[keep_idx])
    np.testing.assert_allclose(SL.weights, expected, rtol=1e-10)

    # The trimmed rotamers keep contributing, so log_partition does not change
    np.testing.assert_allclose(SL.log_partition, log_z, rtol=1e-12)


def test_legacy_pickle_state():
    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)

    # State as pickled before the weights were derived from prior weights and energy terms
    new_names = ('_prior_weights', '_energies', '_trimmed_prior', '_trimmed_internal', '_trimmed_external')
    state = {k: v for k, v in SL.__dict__.items() if k not in new_names}
    state['weights'] = SL.weights.copy()
    state['partition'] = 1
    old = chilife.SpinLabel.__new__(chilife.SpinLabel)
    old.__setstate__(state)

    # The stored weights become the prior weights; the energies they include cannot be separated anymore
    np.testing.assert_allclose(old.weights, SL.weights, rtol=1e-12)
    np.testing.assert_array_equal(old.prior_weights, SL.weights)
    assert old.energies == {}
    assert old.partition is None
    assert 'weights' not in old.__dict__ and 'partition' not in old.__dict__


def test_pickle_round_trip():
    import pickle

    SL = chilife.SpinLabel('R1M', 28, ubq, trim=False)
    SL.trim_rotamers(keep_idx=np.arange(10))
    new = pickle.loads(pickle.dumps(SL))
    np.testing.assert_array_equal(new.weights, SL.weights)
    assert new.log_partition == SL.log_partition
