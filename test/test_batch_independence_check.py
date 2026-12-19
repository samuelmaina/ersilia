import logging

import pytest

from ersilia.publish.test.services import constants
from ersilia.publish.test.services.checks import CheckService
from ersilia.publish.test.services.constants import STATUS_CONFIGS, Options

PASSED = str(STATUS_CONFIGS.PASSED)
FAILED = str(STATUS_CONFIGS.FAILED)
SKIPPED = str(STATUS_CONFIGS.SKIPPED)

INPUT_CSV = "smiles\nCCO\nCCN\nc1ccccc1\n"


@pytest.fixture(autouse=True)
def _isolated_eos_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "EOS_TMP", str(tmp_path))
    yield
    assert Options.BATCH_OUTPUT_CSV.value.startswith(str(tmp_path))


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "model/framework/examples").mkdir(parents=True)
    (repo / "model/framework/examples/run_input.csv").write_text(INPUT_CSV)
    return repo


def _service(repo):
    service = CheckService.__new__(CheckService)
    service.logger = logging.getLogger("test_batch_independence_check")
    service.dir = str(repo)
    return service


def _read_inputs(path):
    with open(path) as f:
        return [r for r in f.read().splitlines()[1:] if r]


def test_model_independent_of_batch_passes(repo):
    def run_model(inputs, output, batch):
        with open(output, "w") as f:
            f.write("key,input,score\n")
            for i, mol in enumerate(_read_inputs(inputs)):
                f.write(f"k{i},{mol},0.5\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == PASSED


def test_model_using_batch_mean_fails(repo):
    def run_model(inputs, output, batch):
        molecules = _read_inputs(inputs)
        value = "0.9" if len(molecules) > 1 else "0.1"
        with open(output, "w") as f:
            f.write("key,input,score\n")
            for i, mol in enumerate(molecules):
                f.write(f"k{i},{mol},{value}\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == FAILED
    assert "change with the batch" in result[0][1]


def test_empty_cells_in_both_runs_match(repo):
    def run_model(inputs, output, batch):
        with open(output, "w") as f:
            f.write("key,input,score\n")
            for i, mol in enumerate(_read_inputs(inputs)):
                f.write(f"k{i},{mol},\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == PASSED


def test_missing_solo_output_fails(repo):
    def run_model(inputs, output, batch):
        if len(_read_inputs(inputs)) == 1:
            return
        with open(output, "w") as f:
            f.write("key,input,score\n")
            for i, mol in enumerate(_read_inputs(inputs)):
                f.write(f"k{i},{mol},0.5\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == FAILED


def test_single_molecule_input_is_skipped(repo):
    (repo / "model/framework/examples/run_input.csv").write_text("smiles\nCCO\n")

    result = _service(repo).check_batch_independence(None, lambda **_: None)
    assert result[0][2] == SKIPPED
