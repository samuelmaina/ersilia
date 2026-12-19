import logging

import pytest

from ersilia.publish.test.services.checks import CheckService
from ersilia.publish.test.services.constants import STATUS_CONFIGS

PASSED = str(STATUS_CONFIGS.PASSED)
FAILED = str(STATUS_CONFIGS.FAILED)
SKIPPED = str(STATUS_CONFIGS.SKIPPED)

INPUT_CSV = "smiles\nCCO\nCCN\nc1ccccc1\n"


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


def test_output_columns_must_match_between_runs(repo):
    def run_model(inputs, output, batch):
        molecules = _read_inputs(inputs)
        header = "key,input,score\n" if len(molecules) > 1 else "key,input,score,extra\n"
        with open(output, "w") as f:
            f.write(header)
            for i, mol in enumerate(molecules):
                cells = f"k{i},{mol},0.5"
                f.write(f"{cells}\n" if len(molecules) > 1 else f"{cells},\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == FAILED
    assert "output columns differ" in result[0][1]


def test_duplicate_molecule_rows_are_all_compared(repo):
    (repo / "model/framework/examples/run_input.csv").write_text(
        "smiles\nCCO\nCCO\nCCN\n"
    )

    def run_model(inputs, output, batch):
        molecules = _read_inputs(inputs)
        with open(output, "w") as f:
            f.write("key,input,score\n")
            if len(molecules) == 1:
                f.write(f"k0,{molecules[0]},0.5\n")
                return
            for i, mol in enumerate(molecules):
                value = "0.9" if i == 1 else "0.5"
                f.write(f"k{i},{mol},{value}\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == FAILED


def test_smiles_identifier_column_is_ignored(repo):
    def run_model(inputs, output, batch):
        molecules = _read_inputs(inputs)
        with open(output, "w") as f:
            f.write("key,smiles,score\n")
            for i, mol in enumerate(molecules):
                smiles = "OCC" if len(molecules) == 1 else mol
                f.write(f"k{i},{smiles},0.5\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == PASSED


def test_missing_identifier_does_not_fall_back_to_row_index(repo):
    (repo / "model/framework/examples/run_input.csv").write_text("smiles\nCCO\nCCN\n")

    def run_model(inputs, output, batch):
        molecules = _read_inputs(inputs)
        with open(output, "w") as f:
            f.write("key,input,score\n")
            if len(molecules) == 1:
                f.write(f"k0,{molecules[0]},0.5\n")
                return
            f.write(f"k0,OCC,0.5\n")
            f.write(f"k1,{molecules[1]},0.5\n")

    result = _service(repo).check_batch_independence(None, run_model)
    assert result[0][2] == FAILED
    assert "missing output row" in result[0][1]
