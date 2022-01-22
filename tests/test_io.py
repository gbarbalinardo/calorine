import numpy as np
import tempfile
from ase.build import bulk
from calorine.io import read_xyz, write_xyz


def test_write_read_xyz():
    f = tempfile.NamedTemporaryFile()
    structure_orig = bulk('C').repeat(3)
    write_xyz(f.name, structure_orig)
    res = read_xyz(f.name)
    assert isinstance(res, tuple)

    structure_read, settings_read = res
    assert len(structure_orig) == len(structure_read)
    assert np.allclose(structure_orig.cell, structure_read.cell)
    assert np.allclose(structure_orig.positions, structure_read.positions)
    assert isinstance(settings_read, dict)

    cutoff = 9.0
    maximum_neighbors = 99
    use_triclinic = True
    write_xyz(f.name, structure_orig, cutoff=cutoff, maximum_neighbors=maximum_neighbors, use_triclinic=use_triclinic)
    res = read_xyz(f.name)
    structure_read, settings_read = res

    assert np.isclose(settings_read['cutoff'], cutoff)
    assert settings_read['maximum_neighbors'] == maximum_neighbors
    assert settings_read['use_triclinic'] == use_triclinic
    assert settings_read['has_velocity'] == False

    cutoff = 9.0
    write_xyz(f.name, structure_orig, cutoff=cutoff)
    res = read_xyz(f.name)
    structure_read, settings_read = res
    print(settings_read)

    assert np.isclose(settings_read['cutoff'], cutoff)
    assert settings_read['maximum_neighbors'] == 1024
    assert settings_read['use_triclinic'] == True
    assert settings_read['has_velocity'] == False
