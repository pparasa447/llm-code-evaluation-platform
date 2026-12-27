from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from evaluator import Run, score, pass_k, app, equal
from review import run

client = TestClient(app)


@pytest.fixture
def demo():
    return Run.model_validate_json(Path("examples/v1.json").read_text())


@pytest.mark.parametrize(
    "n,c,k,p", [(4, 2, 2, 5 / 6), (2, 1, 1, 0.5), (5, 0, 4, 0), (5, 5, 2, 1)]
)
def test_estimator(n, c, k, p):
    assert pass_k(n, c, k) == pytest.approx(p)


def test_demo(demo):
    result = score(demo)
    assert result["exact_match"] == result["pass_at_k"] == 0.75
    assert result["recall"] == pytest.approx(11 / 18) and result["precision"] == 1


def test_insufficient(demo):
    demo.k = 3
    assert score(demo)["pass_at_k"] is None


def test_unknown(demo):
    demo.reviews[0].task = "absent"
    assert client.post("/evaluate", json=demo.model_dump()).status_code == 422


def test_duplicate(demo):
    demo.reviews.append(demo.reviews[0])
    with pytest.raises(ValueError):
        score(demo)


def test_false_claim(demo):
    demo.reviews[0].issues = ["nonexistent"]
    demo.reviews[0].evidence = [0, 82]
    r = score(demo)["rows"][0]
    assert r["unsupported"] == ["nonexistent"] and r["invalid_lines"] == [0, 82]


def test_no_boolean_confusion():
    assert not equal([True], [1])


def test_model():
    def fake(prompt, model):
        assert '"reference"' not in prompt and '"outputs"' not in prompt
        return dict(issues=[], evidence=[], rationale="Needs review")

    r = score(run("fake", "v2", fake))
    assert r["pass_at_k"] is None and r["precision"] is None


def test_ui(demo):
    assert "Compare runs" in client.get("/").text
    assert client.post("/evaluate", json=demo.model_dump()).json()["coverage"] == 1
