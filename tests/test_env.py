import pytest
from calorine.env import calorine_getenv


def test_unknown_variable_raises():
    with pytest.raises(ValueError, match='CALORINE_UNKNOWN'):
        calorine_getenv('UNKNOWN')


def test_gpumd_command_default(monkeypatch):
    monkeypatch.delenv('CALORINE_GPUMD_COMMAND', raising=False)
    assert calorine_getenv('GPUMD_COMMAND') == 'gpumd'


def test_gpumd_command_from_environment(monkeypatch):
    monkeypatch.setenv('CALORINE_GPUMD_COMMAND', 'my_gpumd')
    assert calorine_getenv('GPUMD_COMMAND') == 'my_gpumd'
