from os.path import exists
from os.path import join as join_path

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read

from calorine.nep import read_nepfile, setup_training, setup_fine_tuning_nep89


@pytest.fixture
def nep_parameters():
    return dict(version=4,
                type=[2, 'Au', 'Cu'],
                cutoff=[8, 4],
                n_max=[8, 6],
                l_max=[4, 0],
                lambda_1=0.1,
                lambda_2=0.2,
                lambda_e=1,
                lambda_f=5,
                lambda_v=0.2,
                neuron=50,
                generation=200000)


@pytest.fixture
def structures():
    structures = []
    for i, alat in enumerate(np.arange(3, 6, 0.1)):
        structure = bulk('AuCu', crystalstructure='rocksalt', a=alat)
        structure.calc = EMT()
        structure.info['index'] = i
        structures.append(structure)
    return structures


@pytest.fixture
def setup_parameters(request, tmp_path):
    if request.param == 'kfold':
        return dict(mode='kfold',
                    rootdir=f'{tmp_path}/test_dir',
                    seed=42,
                    n_splits=3,
                    overwrite=True,
                    train_fraction=None)
    elif request.param == 'bagging':
        return dict(mode='bagging',
                    rootdir=f'{tmp_path}/test_dir',
                    train_fraction=0.8,
                    seed=42,
                    n_splits=3,
                    overwrite=True)


@pytest.fixture
def finetuning_parameters():
    return dict(
        type=[2, 'Au', 'Cu'],
        lambda_1=0.1,
        lambda_2=0.2,
        lambda_e=1,
        lambda_f=5,
        lambda_v=0.2,
        generation=1000,
        population=50,
        batch=10,
    )


@pytest.fixture
def dummy_nep_files(tmp_path):
    nep = tmp_path / 'nep.txt'
    restart = tmp_path / 'nep.restart'
    nep.write_text('dummy nep file')
    restart.write_text('dummy restart file')
    return nep, restart


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_training(nep_parameters, structures, setup_parameters):
    setup_training(nep_parameters, structures, **setup_parameters)
    rootdir = setup_parameters['rootdir']
    n_splits = setup_parameters['n_splits']
    mode = setup_parameters['mode']
    train_fraction = setup_parameters['train_fraction']
    assert exists(rootdir), 'Root directory not created'

    path = join_path(rootdir, 'nepmodel_full')
    assert exists(path), 'nepmodel_full subdirectory not created'
    assert exists(join_path(path, 'train.xyz')), 'Training structures not written'
    assert not exists(join_path(path, 'test.xyz')), \
        'test.xyz should not be written for nepmodel_full'
    assert exists(join_path(path, 'nep.in')), 'nep.in not written'

    train_structures = read(join_path(path, 'train.xyz'), ':')
    assert len(train_structures) == len(structures), \
        'Incorrect number of training structures generated'

    all_test_structures = []
    for k in range(1, n_splits + 1):
        path = join_path(rootdir, f'nepmodel_split{k}')
        assert exists(path), f'nepmodel_split{k} subdirectory not created'
        assert exists(join_path(path, 'train.xyz')), 'Training structures not written'
        assert exists(join_path(path, 'test.xyz')), 'Testing structures not written'
        assert exists(join_path(path, 'nep.in')), 'nep.in not written'

        train_structures = read(join_path(path, 'train.xyz'), ':')
        test_structures = read(join_path(path, 'test.xyz'), ':')
        if mode == 'kfold':
            test_size = int((1/n_splits) * len(structures))
            train_size = len(structures) - test_size
            assert len(train_structures) == train_size, \
                'Incorrect number of training structures generated'
            assert len(test_structures) == test_size, \
                'Incorrect number of test structures generated'
            all_test_structures.extend(test_structures)
        elif mode == 'bagging':
            train_size = int(train_fraction * len(structures))
            assert len(train_structures) == train_size, \
                'Incorrect number of training structures generated'
            assert len(test_structures) == len(structures) - train_size, \
                'Incorrect number of test structures generated'

    # make sure that all structures have been in the test set exactly once if kfold is used
    if mode == 'kfold':
        assert len(all_test_structures) == len(structures)
        indices = [s.info['index'] for s in structures]
        test_indices = [ts.info['index'] for ts in all_test_structures]
        assert len(set(test_indices)) == len(structures)
        assert set(indices) == set(test_indices)


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_training_existing_dir_no_overwrite(nep_parameters, structures, setup_parameters):
    setup_training(nep_parameters, structures, **setup_parameters)
    setup_parameters['overwrite'] = False
    with pytest.raises(FileExistsError) as excinfo:
        setup_training(nep_parameters, structures, **setup_parameters)
    assert 'Output directory exists. Set overwrite=True in' \
        ' order to override this behavior.' in str(excinfo.value), \
        'Incorrect error message for existing directory with no overwrite'


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_training_invalid_n_splits(nep_parameters, structures, setup_parameters):
    setup_parameters['n_splits'] = 31
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters, structures, **setup_parameters)
    assert 'n_splits (31) must be positive and must not exceed' in str(excinfo.value), \
        'Incorrect error message for invalid value for n_splits'


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_training_n_splits_is_none(nep_parameters, structures, setup_parameters):
    setup_parameters['n_splits'] = None
    setup_training(nep_parameters, structures, **setup_parameters)
    path = join_path(setup_parameters['rootdir'], 'nepmodel_full')
    assert not exists(join_path(path, 'test.xyz')), \
        'test.xyz should not be written for nepmodel_full'
    train_structures = read(join_path(path, 'train.xyz'), ':')
    assert len(train_structures) == len(structures), \
        'Incorrect number of training structures generated'


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_training_nep_parameters(nep_parameters, structures, setup_parameters):
    setup_parameters['n_splits'] = None
    setup_training(nep_parameters, structures, **setup_parameters)
    path = join_path(setup_parameters['rootdir'], 'nepmodel_full')
    rec = read_nepfile(join_path(path, 'nep.in'))
    for key, val_ref in nep_parameters.items():
        assert key in rec, f'{key} missing from nep.in'
        val_read = rec[key]
        assert np.all(val_read == val_ref), f'{key} incorrectly written'


@pytest.mark.parametrize('setup_parameters', [('bagging')], indirect=['setup_parameters'])
def test_setup_training_invalid_train_fraction_bagging(nep_parameters, structures,
                                                       setup_parameters):
    setup_parameters['train_fraction'] = 1.5
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters, structures, **setup_parameters)
    assert 'train_fraction (1.5) must be in (0,1]' in str(excinfo.value), \
        'Incorrect error message for train_fraction outside of interval'


@pytest.mark.parametrize('setup_parameters', [('kfold')], indirect=['setup_parameters'])
def test_setup_training_invalid_train_fraction_kfold(nep_parameters, structures,
                                                     setup_parameters):
    setup_parameters['train_fraction'] = 1.5
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters, structures, **setup_parameters)
    assert 'train_fraction cannot be set when mode kfold is used' in str(excinfo.value), \
        'Incorrect error message for train_fraction set while kfold mode is used'


@pytest.mark.parametrize('setup_parameters', [('kfold')], indirect=['setup_parameters'])
def test_setup_training_unknown_mode(nep_parameters, structures, setup_parameters):
    setup_parameters['mode'] = 'some-string'
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters, structures, **setup_parameters)
    assert 'Unknown value for mode: some-string.' in \
        str(excinfo.value), 'Incorrect error message for unknwon mode'


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_training_with_enforced(nep_parameters, structures, setup_parameters):
    """Assert that the enforced structures appear in all the training sets"""
    enforced_structures = [0, 1, 2, 3]
    setup_training(nep_parameters, structures,
                   enforced_structures=enforced_structures,
                   **setup_parameters)

    rootdir = setup_parameters['rootdir']
    n_splits = setup_parameters['n_splits']
    model_directories = [f'nepmodel_split{k}' for k in range(1, n_splits + 1)]
    model_directories.append('nepmodel_full')
    for model_dir in model_directories:
        path = join_path(rootdir, 'nepmodel_full')
        train_structures = read(join_path(path, 'train.xyz'), ':')
        for enforced_index in enforced_structures:
            # Assert that the structure appears exactly once
            # in the training set
            assert np.sum([s.info['index'] == enforced_index for s in train_structures]) == 1


# --- Fixed train/test split ---
def test_setup_training_fixed_split_basic(nep_parameters, structures, tmp_path):
    train_structures = structures[:6]
    test_structures = structures[6:]
    rootdir = f'{tmp_path}/test_dir'

    setup_training(nep_parameters,
                   mode='fixed',
                   train_structures=train_structures,
                   test_structures=test_structures,
                   rootdir=rootdir,
                   overwrite=True)

    path = join_path(rootdir, 'nepmodel')
    assert exists(path), 'nepmodel subdirectory not created'
    assert exists(join_path(path, 'train.xyz')), 'Training structures not written'
    assert exists(join_path(path, 'test.xyz')), 'Testing structures not written'
    assert exists(join_path(path, 'nep.in')), 'nep.in not written'

    read_train_structures = read(join_path(path, 'train.xyz'), ':')
    read_test_structures = read(join_path(path, 'test.xyz'), ':')
    assert [s.info['index'] for s in read_train_structures] == \
        [s.info['index'] for s in train_structures]
    assert [s.info['index'] for s in read_test_structures] == \
        [s.info['index'] for s in test_structures]

    assert not exists(join_path(rootdir, 'nepmodel_full')), \
        'nepmodel_full should not be created in fixed mode'
    assert not exists(join_path(rootdir, 'nepmodel_split1')), \
        'nepmodel_split* should not be created in fixed mode'


def test_setup_training_fixed_split_warns_on_overlap(nep_parameters, structures, tmp_path):
    train_structures = structures[:6]
    test_structures = structures[4:]  # overlaps with train_structures[4:6]

    with pytest.warns(UserWarning, match='appear in both train_structures and test_structures'):
        setup_training(nep_parameters,
                       mode='fixed',
                       train_structures=train_structures,
                       test_structures=test_structures,
                       rootdir=f'{tmp_path}/test_dir',
                       overwrite=True)


def test_setup_training_fixed_split_rejects_structures(nep_parameters, structures, tmp_path):
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters,
                       structures=structures,
                       mode='fixed',
                       train_structures=structures[:6],
                       test_structures=structures[6:],
                       rootdir=f'{tmp_path}/test_dir',
                       overwrite=True)
    assert "structures cannot be set when mode='fixed'" in str(excinfo.value)


@pytest.mark.parametrize('missing', ['train_structures', 'test_structures'])
def test_setup_training_fixed_split_requires_both_lists(nep_parameters, structures,
                                                        tmp_path, missing):
    kwargs = dict(train_structures=structures[:6], test_structures=structures[6:])
    kwargs[missing] = None
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters,
                       mode='fixed',
                       rootdir=f'{tmp_path}/test_dir',
                       overwrite=True,
                       **kwargs)
    assert 'Both train_structures and test_structures must be provided' in str(excinfo.value)


@pytest.mark.parametrize('kwarg,value,message', [
    ('n_splits', 3, "n_splits cannot be set when mode='fixed'."),
    ('train_fraction', 0.8, "train_fraction cannot be set when mode='fixed'."),
    ('enforced_structures', [0, 1], "enforced_structures cannot be set when mode='fixed'."),
])
def test_setup_training_fixed_split_rejects_incompatible_kwargs(
        nep_parameters, structures, tmp_path, kwarg, value, message):
    kwargs = {kwarg: value}
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters,
                       mode='fixed',
                       train_structures=structures[:6],
                       test_structures=structures[6:],
                       rootdir=f'{tmp_path}/test_dir',
                       overwrite=True,
                       **kwargs)
    assert message in str(excinfo.value)


@pytest.mark.parametrize('mode', ['kfold', 'bagging'])
def test_setup_training_requires_structures_for_kfold_and_bagging(
        nep_parameters, tmp_path, mode):
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters,
                       structures=None,
                       mode=mode,
                       rootdir=f'{tmp_path}/test_dir',
                       overwrite=True)
    assert f"structures must be provided when mode='{mode}'." in str(excinfo.value)


def test_setup_training_kfold_rejects_train_structures(nep_parameters, structures, tmp_path):
    with pytest.raises(ValueError) as excinfo:
        setup_training(nep_parameters,
                       structures=structures,
                       mode='kfold',
                       n_splits=3,
                       train_structures=structures[:6],
                       rootdir=f'{tmp_path}/test_dir',
                       overwrite=True)
    assert "train_structures/test_structures cannot be set when mode='kfold'" \
        in str(excinfo.value)


def test_setup_training_writes_temperatures_of_temperature_model(
        nep_parameters, structures, tmp_path):
    """The temperature of each structure reaches train.xyz and test.xyz."""
    for k, structure in enumerate(structures):
        structure.info['temperature'] = 100.0 * (k + 1)
    rootdir = f'{tmp_path}/test_dir'
    setup_training({**nep_parameters, 'model': 'nep_temperature'}, mode='fixed',
                   train_structures=structures[:6], test_structures=structures[6:],
                   rootdir=rootdir, overwrite=True)
    path = join_path(rootdir, 'nepmodel')
    written = read(join_path(path, 'train.xyz'), ':') + read(join_path(path, 'test.xyz'), ':')
    assert [s.info['temperature'] for s in written] == \
        [s.info['temperature'] for s in structures]
    assert read_nepfile(join_path(path, 'nep.in'))['model'] == 'nep_temperature'


@pytest.mark.parametrize('mode', ['kfold', 'fixed'])
def test_setup_training_temperature_model_refuses_structure_without_temperature(
        nep_parameters, structures, tmp_path, mode):
    """nep refuses a frame without temperature= when training a temperature model."""
    for structure in structures[:-1]:
        structure.info['temperature'] = 300.0
    if mode == 'fixed':
        arguments = dict(train_structures=structures[:6], test_structures=structures[6:])
        missing = rf'test_structures\[{len(structures) - 7}\]'
    else:
        arguments = dict(structures=structures)
        missing = rf'structures\[{len(structures) - 1}\]'
    rootdir = f'{tmp_path}/test_dir'
    with pytest.raises(ValueError, match=f'{missing} has none'):
        setup_training({**nep_parameters, 'model': 'nep_temperature'}, mode=mode, rootdir=rootdir,
                       **arguments)
    assert not exists(rootdir)


@pytest.mark.parametrize('keyword, value', [
    ('model_type', 3), ('mode', 3), ('charge_mode', 1), ('vdw', 1), ('charge_vdw', 1)])
def test_setup_training_refuses_model_selection_keywords(
        nep_parameters, structures, tmp_path, keyword, value):
    """nep selects the model through model and rejects the other keywords that select one."""
    rootdir = f'{tmp_path}/test_dir'
    with pytest.raises(ValueError, match=f'nep rejects {keyword}'):
        setup_training({**nep_parameters, keyword: value}, structures=structures, mode='kfold',
                       n_splits=3, rootdir=rootdir)
    assert not exists(rootdir)


# --- Setup fine tuning ---
@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_fine_tuning_nep89_success(finetuning_parameters,
                                         dummy_nep_files,
                                         structures,
                                         setup_parameters):
    nep, restart = dummy_nep_files
    rootdir = setup_parameters['rootdir']
    setup_fine_tuning_nep89(
        nep=nep,
        restart=restart,
        parameters=finetuning_parameters,
        structures=structures,
        **setup_parameters
    )

    path = join_path(rootdir, 'nepmodel_full')
    read_parameters = read_nepfile(join_path(path, 'nep.in'))

    # Check that fine_tune flag is written
    assert 'fine_tune' in read_parameters
    assert 'nep.txt' in read_parameters['fine_tune']
    assert 'nep.restart' in read_parameters['fine_tune']

    # Assert that the paths for nep.txt and nep.restart are correct
    assert read_parameters['fine_tune'].split(' ')[0] == '../../nep.txt'
    assert read_parameters['fine_tune'].split(' ')[1] == '../../nep.restart'

    for key, val in finetuning_parameters.items():
        assert key in read_parameters.keys()
        assert np.all(read_parameters[key] == val)

    # Ensure NEP89 parameters are set
    nep89_defaults = dict(
        version=4,
        zbl=2,
        cutoff=[6, 5],
        n_max=[4, 4],
        basis_size=[8, 8],
        l_max=[4, 2, 1],
        neuron=80,
    )

    for key, val in nep89_defaults.items():
        assert key in read_parameters.keys()
        assert np.all(read_parameters[key] == val)


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_fine_tuning_nep89_valid_parameter(dummy_nep_files,
                                                 structures,
                                                 setup_parameters):
    nep, restart = dummy_nep_files
    valid_parameters = dict(save_potential=[100, 0, 1])
    # Should not raise
    setup_fine_tuning_nep89(
        nep=nep,
        restart=restart,
        parameters=valid_parameters,
        structures=structures,
        **setup_parameters
    )


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_fine_tuning_nep89_invalid_parameter(dummy_nep_files,
                                                   structures,
                                                   setup_parameters):
    nep, restart = dummy_nep_files

    invalid_parameters = dict(cutoff=[8, 4])

    with pytest.raises(ValueError) as e:
        setup_fine_tuning_nep89(
            nep=nep,
            restart=restart,
            parameters=invalid_parameters,
            structures=structures,
            **setup_parameters
        )

    assert 'not allowed when fine-tuning' in str(e.value)


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_fine_tuning_nep89_missing_nep_file(dummy_nep_files,
                                                  structures,
                                                  setup_parameters):
    nep, restart = dummy_nep_files
    nep.unlink()  # remove file

    with pytest.raises(FileNotFoundError):
        setup_fine_tuning_nep89(
            nep=nep,
            restart=restart,
            parameters=dict(),
            structures=structures,
            **setup_parameters
        )


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_fine_tuning_nep89_missing_restart_file(dummy_nep_files,
                                                      structures,
                                                      setup_parameters):
    nep, restart = dummy_nep_files
    restart.unlink()  # remove file

    with pytest.raises(FileNotFoundError):
        setup_fine_tuning_nep89(
            nep=nep,
            restart=restart,
            parameters=dict(),
            structures=structures,
            **setup_parameters
        )


@pytest.mark.parametrize('setup_parameters', [('kfold'), ('bagging')],
                         indirect=['setup_parameters'])
def test_setup_fine_tuning_nep89_missing_rootdir(dummy_nep_files,
                                                 structures,
                                                 setup_parameters):
    nep, restart = dummy_nep_files
    setup_parameters['rootdir'] = None
    with pytest.raises(ValueError, match='rootdir'):
        setup_fine_tuning_nep89(
            nep=nep,
            restart=restart,
            parameters=dict(),
            structures=structures,
            **setup_parameters
        )
