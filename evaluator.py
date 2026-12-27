"""Grade structured reviews and externally observed outputs. Never execute submissions."""

import json
import math
from pathlib import Path
from statistics import mean
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict, JsonValue

TASKS = {
    t["id"]: t for t in json.loads(Path(__file__).with_name("tasks.json").read_text())
}
LABELS = sorted({s for t in TASKS.values() for s in t["issues"]})
app = FastAPI(title="Code review evaluation", version="0.1.0")


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str
    sample: str = Field(min_length=1, max_length=80)
    issues: list[str] = Field(max_length=20)
    evidence: list[int] = Field(max_length=20, strict=True)
    rationale: str = Field(min_length=1, max_length=2000)
    outputs: list[JsonValue] | None = Field(default=None, max_length=50)


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, max_length=100)
    prompt_version: str = Field(min_length=1, max_length=80)
    reviews: list[Review] = Field(min_length=1, max_length=500)
    k: int = Field(default=1, ge=1, le=100)


def pass_k(n, c, k):
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("Invalid sample counts")
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def equal(a, b):
    if isinstance(b, list):
        return (
            isinstance(a, list)
            and len(a) == len(b)
            and all(equal(x, y) for x, y in zip(a, b))
        )
    return type(a) in (int, float) and a == b


def score(run):
    tp = fp = fn = 0
    seen, rows, attempts = set(), [], {}
    for r in run.reviews:
        pair = (r.task, r.sample)
        if r.task not in TASKS or pair in seen:
            raise ValueError("Unknown task or duplicate task/sample")
        seen.add(pair)
        t = TASKS[r.task]
        actual, gold = set(r.issues), set(t["issues"])
        tp += len(actual & gold)
        fp += len(actual - gold)
        fn += len(gold - actual)
        invalid = sorted(
            {v for v in r.evidence if not 1 <= v <= len(t["code"].splitlines())}
        )
        passed = None
        if r.outputs is not None:
            passed = equal(r.outputs, t["outputs"])
            attempts.setdefault(r.task, []).append(passed)
        rows.append(
            dict(
                task=r.task,
                sample=r.sample,
                exact=actual == gold,
                unsupported=sorted(actual - gold),
                missed=sorted(gold - actual),
                invalid_lines=invalid,
                missing_evidence=bool(actual and not r.evidence),
                output_pass=passed,
                reference=t["reference"],
            )
        )
    rates = {
        t: pass_k(len(a), sum(a), run.k) for t, a in attempts.items() if len(a) >= run.k
    }

    def ratio(a, b):
        return a / b if b else None

    return dict(
        model=run.model,
        prompt=run.prompt_version,
        reviews=len(rows),
        exact_match=mean(r["exact"] for r in rows),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        coverage=len({r.task for r in run.reviews}) / len(TASKS),
        k=run.k,
        pass_at_k=mean(rates.values()) if rates else None,
        eligible_tasks=sorted(rates),
        excluded_tasks=sorted(TASKS.keys() - rates.keys()),
        rows=rows,
    )


@app.get("/tasks")
def tasks():
    return {
        "labels": LABELS,
        "tasks": [
            {k: t[k] for k in ("id", "language", "spec", "code", "cases")}
            for t in TASKS.values()
        ],
    }


@app.post("/evaluate")
def evaluate(run: Run):
    try:
        return score(run)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/")
def dashboard():
    from fastapi.responses import HTMLResponse

    return HTMLResponse(Path(__file__).with_name("index.html").read_text())


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        print(json.dumps(score(Run.model_validate_json(Path(path).read_text()))))


@app.post("/compare")
def comparison(baseline: Run, candidate: Run):
    from comparison import compare

    try:
        return compare(baseline, candidate, TASKS, score)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
