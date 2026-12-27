import csv
from pathlib import Path
import subprocess
import sys
import pytest
from fastapi.testclient import TestClient
from evaluator import TASKS, Run, app, score
from comparison import compare, agreement


def load(i):
    return Run.model_validate_json(Path(f"examples/v{i}.json").read_text())


def test_regression_hidden_by_average():
    report = compare(load(1), load(2), TASKS, score)
    assert report["task_macro_delta"] == pytest.approx(1 / 6)
    assert report["task_delta"]["py-state"] == -0.5
    assert report["candidate_errors"]["shared_state"]["missed"] == 1
    assert report["bootstrap_95"][0] == 0


def test_order_independent():
    a = load(1)
    a.reviews.reverse()
    assert compare(a, load(1), TASKS, score)["bootstrap_95"] == [0, 0]


@pytest.mark.parametrize("field", ["ids", "k"])
def test_incompatible(field):
    a, b = load(1), load(2)
    if field == "ids":
        b.reviews.pop()
    else:
        b.k = 2
    assert (
        TestClient(app)
        .post("/compare", json=dict(baseline=a.model_dump(), candidate=b.model_dump()))
        .status_code
        == 422
    )


def grades():
    return list(
        csv.DictReader(Path("examples/calibration.csv").read_text().splitlines())
    )


def test_grading():
    g = agreement(grades())
    assert g["agreement"] == pytest.approx(2 / 3)
    assert g["kappa"] == pytest.approx(0.4)
    assert len(g["adjudicate"]) == 2


def test_constant():
    assert agreement(grades()[:2])["kappa"] is None


@pytest.mark.parametrize("case", ["missing", "duplicate", "invalid"])
def test_grade_errors(case):
    rows = grades()
    if case == "missing":
        rows.pop()
    if case == "duplicate":
        rows.append(rows[0])
    if case == "invalid":
        rows[0]["repair"] = "3"
    with pytest.raises(ValueError):
        agreement(rows)


@pytest.mark.parametrize("candidate,expected", [(1, 0), (2, 1)])
def test_gate(candidate, expected):
    p = subprocess.run(
        [
            sys.executable,
            "audit.py",
            "examples/v1.json",
            f"examples/v{candidate}.json",
            "--gate",
        ]
    )
    assert p.returncode == expected
