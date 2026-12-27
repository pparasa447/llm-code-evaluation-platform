"""Pair by sample identity and resample whole tasks rather than correlated rows."""

import hashlib
import json
from collections import defaultdict, Counter
from statistics import mean
from random import Random


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def compare(base, candidate, bank, score):
    if base.k != candidate.k:
        raise ValueError("Both runs must use the same k")

    def index(run):
        return {(r["task"], r["sample"]): r for r in score(run)["rows"]}

    left, right = index(base), index(candidate)
    if left.keys() != right.keys():
        raise ValueError("Unmatched task/sample IDs")
    changes, groups, issues = [], defaultdict(list), defaultdict(Counter)
    for key in sorted(left):
        old, new = left[key], right[key]
        delta = int(new["exact"]) - int(old["exact"])
        groups[key[0]].append(delta)
        for field in ("missed", "unsupported"):
            for tag in new[field]:
                issues[tag][field] += 1
        if delta:
            changes.append(
                dict(
                    task=key[0],
                    sample=key[1],
                    change="gain" if delta > 0 else "regression",
                    missed=new["missed"],
                    unsupported=new["unsupported"],
                )
            )
    effects = {k: mean(v) for k, v in groups.items()}
    rng = Random(42)
    values = list(effects.values())
    dist = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    langs = defaultdict(list)
    for task, value in effects.items():
        langs[bank[task]["language"]].append(value)
    return dict(
        bank_sha256=fingerprint(bank),
        runs=[fingerprint(r.model_dump()) for r in (base, candidate)],
        task_macro_delta=mean(values),
        bootstrap_95=[dist[49], dist[1949]],
        language_delta={k: mean(v) for k, v in langs.items()},
        task_delta=effects,
        changes=changes,
        candidate_errors=dict(issues),
        candidate_invalid_evidence=sum(
            bool(r["missing_evidence"] or r["invalid_lines"]) for r in right.values()
        ),
        warnings=[
            "Small synthetic bank. Inspect regressions even when average improves."
        ],
    )


def agreement(rows):
    """Two independent graders per sample. Correctness >= 1 and total >= 6 defines accept."""
    dimensions = ("correctness", "evidence", "counterexample", "repair")
    pairs = defaultdict(dict)
    names = set()
    for row in rows:
        key = (row["task"], row["sample"])
        name = row["reviewer"].strip()
        if not all(key) or not name or name in pairs[key]:
            raise ValueError("Incomplete or duplicate grader record")
        scores = [int(row[k]) for k in dimensions]
        if any(x not in range(3) for x in scores):
            raise ValueError("Scores must be 0, 1 or 2")
        names.add(name)
        pairs[key][name] = (scores[0] > 0 and sum(scores) >= 6, scores[0] == 0)
    if len(names) != 2 or any(set(p) != names for p in pairs.values()):
        raise ValueError("Exactly two consistent reviewers per sample required")
    a, b = sorted(names)
    n = len(pairs)
    pa, pb = [mean(p[name][0] for p in pairs.values()) for name in (a, b)]
    observed = mean(p[a][0] == p[b][0] for p in pairs.values())
    expected = pa * pb + (1 - pa) * (1 - pb)
    return dict(
        samples=n,
        agreement=observed,
        kappa=(observed - expected) / (1 - expected) if expected < 1 else None,
        adjudicate=[
            dict(task=t, sample=s)
            for (t, s), p in pairs.items()
            if p[a][0] != p[b][0] or p[a][1] or p[b][1]
        ],
    )
