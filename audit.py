"""Fail a release on a new label regression or missing/invalid evidence."""

import csv
import argparse
import json
from pathlib import Path
from evaluator import TASKS, Run, score
from comparison import compare, agreement


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--grades", type=Path)
    p.add_argument("--gate", action="store_true")
    args = p.parse_args()
    runs = [
        Run.model_validate_json(path.read_text())
        for path in (args.baseline, args.candidate)
    ]
    report = compare(*runs, TASKS, score)
    if args.grades:
        with args.grades.open(newline="") as stream:
            grades = list(csv.DictReader(stream))
        valid = {(r.task, r.sample) for r in runs[1].reviews}
        if any((r["task"], r["sample"]) not in valid for r in grades):
            p.error("Unknown graded sample")
        report["human"] = agreement(grades)
    blocked = any(c["change"] == "regression" for c in report["changes"]) or bool(
        report["candidate_invalid_evidence"]
    )
    report["gate"] = "review" if blocked else "clear"
    print(json.dumps(report, indent=2))
    return int(args.gate and blocked)


if __name__ == "__main__":
    raise SystemExit(main())
